//! # komainu-av-proto wire
//!
//! Message contracts for the two local IPC channels of Phase 2 (spec §10,
//! ADR-0003):
//!
//! 1. **Daemon ↔ scanner worker** ([`WorkerRequest`], [`WorkerResponse`]`):
//!    the daemon passes the file descriptor out-of-band via `SCM_RIGHTS`
//!    and the request body carries the metadata the daemon measured, so the
//!    worker can detect a changed file (TOCTOU) before and after its
//!    snapshot. The worker answers with structured evidence only — never a
//!    command (spec §4: the policy decision belongs to the daemon).
//! 2. **Clients ↔ daemon** ([`ClientRequest`], [`DaemonResponse`]):
//!    read-only queries backing `komainu-av status`, `komainu-av doctor` and
//!    `komainu-av events`. No client message can trigger an arbitrary action.
//!
//! Every message is length-prefixed JSON framed by [`frame`] with the
//! [`MAX_MESSAGE_BYTES`] cap and validated semantically after parsing.

use komainu_av_core::{
    Decision, DegradationCause, PolicyAction, ProtectionMode, ProtectionState, ReasonCode,
    RetroChange, ScanEvidence, SecurityProfile,
};
use serde::{Deserialize, Serialize};

use crate::{ModelDigest, ProtoError, SCHEMA_VERSION};

/// File metadata the daemon measures with `fstat` before handing the fd to
/// the worker (spec §4: verify the fd and its metadata around the snapshot).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct FileMeta {
    /// Device holding the file (`st_dev`).
    pub dev: u64,
    /// Inode number (`st_ino`).
    pub ino: u64,
    /// Size in bytes (`st_size`).
    pub size: u64,
    /// Last modification time in nanoseconds since the Unix epoch
    /// (`st_mtim`; nanosecond resolution catches fast rewrites).
    pub mtime_ns: i64,
    /// Inode change time in nanoseconds since the Unix epoch (`st_ctim`).
    /// The kernel sets it on every data or metadata change and it cannot be
    /// rewound with `utimensatime` without `CAP_SYS_TIME`, so an attacker
    /// rewriting a file and forging its `mtime` back still produces a
    /// different `FileMeta` — part of the `meta_hash_cache` key identity.
    pub ctime_ns: i64,
}

/// A scan job for the worker; the file descriptor travels via `SCM_RIGHTS`
/// in the same `sendmsg` call as this frame.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WorkerRequest {
    /// Wire schema version; must equal [`SCHEMA_VERSION`].
    pub schema_version: u32,
    /// Daemon-assigned identifier echoed back in the response.
    pub request_id: String,
    /// Snapshot size cap; a larger file is refused, not truncated silently.
    pub max_snapshot_bytes: u64,
    /// Cooperative deadline for the whole job in milliseconds.
    pub deadline_ms: u64,
    /// Metadata measured by the daemon right before sending the fd.
    pub expected_meta: FileMeta,
}

impl WorkerRequest {
    /// Validates version, identifier and limits.
    ///
    /// # Errors
    ///
    /// Returns the first violated rule as a [`ProtoError`].
    pub fn validate(&self) -> Result<(), ProtoError> {
        if self.schema_version != SCHEMA_VERSION {
            return Err(ProtoError::UnsupportedSchemaVersion(self.schema_version));
        }
        if self.request_id.is_empty() || self.request_id.len() > crate::MAX_REQUEST_ID_LEN {
            return Err(ProtoError::InvalidRequestId);
        }
        if self.max_snapshot_bytes == 0 {
            return Err(ProtoError::InvalidWorkerRequest(
                "max_snapshot_bytes must be greater than 0",
            ));
        }
        if self.deadline_ms == 0 {
            return Err(ProtoError::InvalidWorkerRequest(
                "deadline_ms must be greater than 0",
            ));
        }
        Ok(())
    }
}

/// Most digests one [`DigestClassifyRequest`] may carry.
pub const MAX_CLASSIFY_DIGESTS: usize = 128;

/// Upper bound of [`DigestClassifyRequest::budget_ms`]: a retro batch must
/// never hold the worker long enough to starve live execution scans.
pub const MAX_CLASSIFY_BUDGET_MS: u64 = 1_000;

/// Most neighbors the worker returns per digest in a
/// [`WorkerResponse::Classified`] answer (keeps the frame far below the cap).
pub const MAX_CLASSIFY_NEIGHBORS: usize = 5;

/// One file of a retro batch: its digest and what the daemon's journal
/// knows about it, so the worker can apply the retro rule of the bundle.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RetroItem {
    /// ssdeep digest (`block:hash1:hash2`) the worker computed at the scan.
    pub ssdeep: String,
    /// The file has an outstanding alarm (scan or earlier retro detection).
    pub alarmed: bool,
    /// Store meta model probability at the first scan, when known.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub first_score: Option<f64>,
}

/// Re-classification of digests the daemon recorded at earlier scans
/// (retro rescan after a reference store update).
///
/// The request carries only ssdeep digest strings the worker produced
/// itself plus the journal's alarm state and first score: no path, no
/// descriptor, no content (spec §4). The worker classifies them in order
/// against its current view until `budget_ms` elapses and answers for that
/// prefix ([`WorkerResponse::Classified`]), always at least one item so
/// every batch makes progress.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DigestClassifyRequest {
    /// Wire schema version; must equal [`SCHEMA_VERSION`].
    pub schema_version: u32,
    /// Daemon-assigned identifier echoed back in the response.
    pub request_id: String,
    /// Files to re-classify, `1..=MAX_CLASSIFY_DIGESTS`.
    pub items: Vec<RetroItem>,
    /// Model the items' `first_score` values belong to; the worker uses
    /// them only when that is its own model (a bundle swapped mid-pass
    /// must not compare probabilities of two models).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub score_model: Option<crate::ModelDigest>,
    /// Time budget for the batch in milliseconds, `1..=MAX_CLASSIFY_BUDGET_MS`.
    pub budget_ms: u64,
}

impl DigestClassifyRequest {
    /// Validates version, identifier, batch size, budget and the coarse
    /// digest shape (the worker parses each digest fully).
    ///
    /// # Errors
    ///
    /// Returns the first violated rule as a [`ProtoError`].
    pub fn validate(&self) -> Result<(), ProtoError> {
        if self.schema_version != SCHEMA_VERSION {
            return Err(ProtoError::UnsupportedSchemaVersion(self.schema_version));
        }
        if self.request_id.is_empty() || self.request_id.len() > crate::MAX_REQUEST_ID_LEN {
            return Err(ProtoError::InvalidRequestId);
        }
        if self.items.is_empty() || self.items.len() > MAX_CLASSIFY_DIGESTS {
            return Err(ProtoError::InvalidWorkerRequest(
                "items must hold 1..=MAX_CLASSIFY_DIGESTS entries",
            ));
        }
        if !(1..=MAX_CLASSIFY_BUDGET_MS).contains(&self.budget_ms) {
            return Err(ProtoError::InvalidWorkerRequest(
                "budget_ms must be 1..=MAX_CLASSIFY_BUDGET_MS",
            ));
        }
        // ssdeep: decimal block size and two base64 hashes of at most 64
        // characters each; anything longer or with other bytes is not a
        // digest this worker produced.
        let shaped = |d: &String| {
            d.len() <= 160
                && d.split(':').count() == 3
                && d.bytes()
                    .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'+' | b'/' | b':'))
        };
        if !self.items.iter().all(|item| shaped(&item.ssdeep)) {
            return Err(ProtoError::InvalidWorkerRequest(
                "items must carry ssdeep strings block:hash1:hash2",
            ));
        }
        if !self
            .items
            .iter()
            .filter_map(|item| item.first_score)
            .all(valid_probability)
        {
            return Err(ProtoError::InvalidWorkerRequest(
                "first_score must be a probability in 0.0..=1.0",
            ));
        }
        Ok(())
    }
}

fn valid_probability(p: f64) -> bool {
    p.is_finite() && (0.0..=1.0).contains(&p)
}

/// Any message the scanner worker accepts on its socket.
#[derive(Debug, Clone, PartialEq)]
pub enum WorkerInbound {
    /// A scan job; the descriptor travels via `SCM_RIGHTS`.
    Scan(WorkerRequest),
    /// A digest re-classification batch; no descriptor.
    Classify(DigestClassifyRequest),
}

impl WorkerInbound {
    /// Parses a frame payload: a JSON object with an `items` member is a
    /// [`DigestClassifyRequest`], anything else a [`WorkerRequest`].
    ///
    /// # Errors
    ///
    /// Returns the JSON error of the matching message type.
    pub fn from_json(payload: &[u8]) -> Result<Self, serde_json::Error> {
        let value: serde_json::Value = serde_json::from_slice(payload)?;
        if value.get("items").is_some() {
            serde_json::from_value(value).map(Self::Classify)
        } else {
            serde_json::from_value(value).map(Self::Scan)
        }
    }

    /// The request identifier, for error answers.
    pub fn request_id(&self) -> &str {
        match self {
            Self::Scan(request) => &request.request_id,
            Self::Classify(request) => &request.request_id,
        }
    }
}

/// The worker's answer for one [`RetroItem`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RetroVerdict {
    /// Live classification against the current store, with at most
    /// [`MAX_CLASSIFY_NEIGHBORS`] neighbors.
    pub evidence: ScanEvidence,
    /// Store meta model probability, when the bundle has one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub store_score: Option<f64>,
    /// The bundle's retro rule applied to the item's alarm state.
    pub change: RetroChange,
}

/// Worker answer: structured evidence or an explicit error.
///
/// Errors are deliberate policy inputs (spec §5 error row): the daemon turns
/// them into a degraded verdict or a fail-safe action, never into a silent
/// allow.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum WorkerResponse {
    /// The snapshot was hashed and classified.
    Scanned {
        /// Wire schema version.
        schema_version: u32,
        /// Identifier from the request.
        request_id: String,
        /// `sha256:` + 64 hex digits of the snapshot content; cache and
        /// deduplication key only, never an ML feature (spec §4, §6).
        sha256: String,
        /// The ssdeep digest string produced by the worker.
        ssdeep: String,
        /// Snapshot size in bytes actually read.
        size: u64,
        /// Classification evidence without any policy decision attached.
        evidence: ScanEvidence,
        /// Reference index epoch the evidence is bound to.
        index_epoch: u64,
        /// Digest of the model (threshold set) that classified the digest.
        model_digest: ModelDigest,
        /// Feature schema tag of the retrieval (part of the daemon cache
        /// key; the daemon itself never links against the ML crate).
        feature_schema: String,
        /// Whether the classifying model bundle declares a calibrated
        /// model. `None` when the worker runs the baseline without any
        /// bundle installed.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        calibrated: Option<bool>,
        /// Whether the classifying bundle is cryptographically eligible
        /// to drive blocking (verified signature + calibrated policy).
        /// `None` when no bundle is installed.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        enforce_eligible: Option<bool>,
        /// Store meta model probability, when the bundle has one; the
        /// daemon journals it as the file's first score for the retro rule.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        store_score: Option<f64>,
    },
    /// A prefix of a [`DigestClassifyRequest`] was classified: `results[i]`
    /// belongs to `items[i]`; the daemon resends the rest.
    Classified {
        /// Wire schema version.
        schema_version: u32,
        /// Identifier from the request.
        request_id: String,
        /// One result per classified item, in request order.
        results: Vec<RetroVerdict>,
        /// Reference index epoch every evidence is bound to.
        index_epoch: u64,
        /// Digest of the model that classified the batch.
        model_digest: ModelDigest,
        /// Feature schema tag of the retrieval.
        feature_schema: String,
    },
    /// The job failed; the daemon must not treat this as "clean".
    Error {
        /// Wire schema version.
        schema_version: u32,
        /// Identifier from the request.
        request_id: String,
        /// Machine-readable failure class.
        code: WorkerErrorCode,
        /// Human-readable detail for the audit trail.
        detail: String,
    },
}

impl WorkerResponse {
    /// The request identifier the answer belongs to.
    pub fn request_id(&self) -> &str {
        match self {
            WorkerResponse::Scanned { request_id, .. }
            | WorkerResponse::Classified { request_id, .. }
            | WorkerResponse::Error { request_id, .. } => request_id,
        }
    }

    /// Semantic validation after JSON parsing.
    ///
    /// # Errors
    ///
    /// Returns the first violated rule as a [`ProtoError`].
    pub fn validate(&self) -> Result<(), ProtoError> {
        match self {
            WorkerResponse::Scanned {
                schema_version,
                request_id,
                sha256,
                ssdeep,
                evidence,
                model_digest,
                ..
            } => {
                if *schema_version != SCHEMA_VERSION {
                    return Err(ProtoError::UnsupportedSchemaVersion(*schema_version));
                }
                if request_id.is_empty() || request_id.len() > crate::MAX_REQUEST_ID_LEN {
                    return Err(ProtoError::InvalidRequestId);
                }
                validate_sha256_hex(sha256)?;
                if ssdeep.is_empty() {
                    return Err(ProtoError::InvalidWorkerRequest(
                        "ssdeep digest must not be empty",
                    ));
                }
                if evidence.degraded && !evidence.reason_codes.iter().any(|code| code.is_degraded())
                {
                    return Err(ProtoError::DegradedWithoutReason);
                }
                validate_shadow(evidence)?;
                let _ = model_digest;
                Ok(())
            }
            WorkerResponse::Classified {
                schema_version,
                request_id,
                results,
                ..
            } => {
                if *schema_version != SCHEMA_VERSION {
                    return Err(ProtoError::UnsupportedSchemaVersion(*schema_version));
                }
                if request_id.is_empty() || request_id.len() > crate::MAX_REQUEST_ID_LEN {
                    return Err(ProtoError::InvalidRequestId);
                }
                if results.is_empty() || results.len() > MAX_CLASSIFY_DIGESTS {
                    return Err(ProtoError::InvalidWorkerRequest(
                        "classified results must hold 1..=MAX_CLASSIFY_DIGESTS entries",
                    ));
                }
                if !results
                    .iter()
                    .filter_map(|r| r.store_score)
                    .all(valid_probability)
                {
                    return Err(ProtoError::InvalidWorkerRequest(
                        "store_score must be a probability in 0.0..=1.0",
                    ));
                }
                for item in results.iter().map(|r| &r.evidence) {
                    validate_shadow(item)?;
                    if item.neighbors.len() > MAX_CLASSIFY_NEIGHBORS {
                        return Err(ProtoError::InvalidWorkerRequest(
                            "classified evidence carries more than MAX_CLASSIFY_NEIGHBORS neighbors",
                        ));
                    }
                    if item.degraded && !item.reason_codes.iter().any(|code| code.is_degraded()) {
                        return Err(ProtoError::DegradedWithoutReason);
                    }
                }
                Ok(())
            }
            WorkerResponse::Error {
                schema_version,
                request_id,
                detail,
                ..
            } => {
                if *schema_version != SCHEMA_VERSION {
                    return Err(ProtoError::UnsupportedSchemaVersion(*schema_version));
                }
                if request_id.is_empty() || request_id.len() > crate::MAX_REQUEST_ID_LEN {
                    return Err(ProtoError::InvalidRequestId);
                }
                if detail.len() > 4096 {
                    return Err(ProtoError::InvalidWorkerRequest(
                        "error detail longer than 4096 characters",
                    ));
                }
                Ok(())
            }
        }
    }
}

/// Machine-readable worker failure classes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum WorkerErrorCode {
    /// The fd metadata did not match the daemon measurement or changed
    /// during the snapshot (TOCTOU defence, spec §4).
    SnapshotInconsistent,
    /// The file exceeds `max_snapshot_bytes`.
    SnapshotTooLarge,
    /// Reading the descriptor failed.
    ReadFailed,
    /// The cooperative deadline expired before the job finished.
    DeadlineExceeded,
    /// The request failed validation.
    InvalidRequest,
    /// An internal worker error; the daemon treats it as degraded input.
    InternalError,
}

/// Read-only queries accepted from CLI/UI clients (spec §3, §10).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "method", rename_all = "snake_case")]
pub enum ClientRequest {
    /// Report the current protection status.
    Status,
    /// Run the self-checks and report every result.
    Doctor,
    /// Return the newest audit events.
    Events {
        /// Maximum number of events to return, `1..=1000`.
        limit: u32,
    },
    /// Explain one audit event by identifier (spec §3 `explain`).
    Explain {
        /// Audit event identifier, e.g. `ev_000042`.
        event_id: String,
    },
    /// Describe the active policy (spec §3 `policy show`).
    PolicyShow,
}

impl ClientRequest {
    /// Validates the request fields.
    ///
    /// # Errors
    ///
    /// Returns [`ProtoError::InvalidEventsLimit`] for a limit outside
    /// `1..=1000` and [`ProtoError::InvalidEventId`] for an `explain`
    /// identifier that is empty, longer than [`MAX_EVENT_ID_LEN`] or not
    /// printable ASCII.
    pub fn validate(&self) -> Result<(), ProtoError> {
        match self {
            ClientRequest::Status | ClientRequest::Doctor | ClientRequest::PolicyShow => Ok(()),
            ClientRequest::Events { limit } => {
                if (1..=1000).contains(limit) {
                    Ok(())
                } else {
                    Err(ProtoError::InvalidEventsLimit(*limit))
                }
            }
            ClientRequest::Explain { event_id } => validate_event_id(event_id),
        }
    }
}

/// Maximum accepted length of an audit `event_id`.
pub const MAX_EVENT_ID_LEN: usize = 64;

/// Validates an audit event identifier: `1..=MAX_EVENT_ID_LEN` printable
/// ASCII characters (real ids look like `ev_000042`).
///
/// # Errors
///
/// Returns [`ProtoError::InvalidEventId`] on violation.
fn validate_event_id(event_id: &str) -> Result<(), ProtoError> {
    let len = event_id.len();
    if len == 0 || len > MAX_EVENT_ID_LEN || !event_id.bytes().all(|b| b.is_ascii_graphic()) {
        return Err(ProtoError::InvalidEventId(event_id.to_owned()));
    }
    Ok(())
}

/// Daemon answer to a [`ClientRequest`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum DaemonResponse {
    /// Answer to `status`.
    Status(StatusResponse),
    /// Answer to `doctor`.
    Doctor(DoctorResponse),
    /// Answer to `events`.
    Events(EventsResponse),
    /// Answer to `explain`.
    Explain(ExplainResponse),
    /// Answer to `policy show`.
    PolicyShow(PolicyShowResponse),
    /// The request was rejected (bad version, bad limit, …).
    Error {
        /// Wire schema version.
        schema_version: u32,
        /// Stable machine-readable error code.
        code: DaemonErrorCode,
        /// Human-readable detail.
        detail: String,
    },
}

/// Stable error codes for rejected client requests.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum DaemonErrorCode {
    /// Unsupported `schema_version`.
    UnsupportedSchemaVersion,
    /// The request body failed semantic validation.
    InvalidRequest,
    /// The requested action requires root (not used by read-only queries).
    PermissionDenied,
    /// Internal daemon error while answering.
    InternalError,
}

/// Current protection status (backing `komainu-av status`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StatusResponse {
    /// Wire schema version.
    pub schema_version: u32,
    /// User-visible protection state (spec §3).
    pub protection_state: ProtectionState,
    /// Active degradation causes; empty when `PROTECTED`.
    pub causes: Vec<DegradationCause>,
    /// Configured protection mode.
    pub mode: ProtectionMode,
    /// Configured security profile.
    pub profile: SecurityProfile,
    /// True when the fanotify sensor is armed.
    pub sensor_active: bool,
    /// True when the scanner worker socket answers.
    pub worker_healthy: bool,
    /// Digest of the active model.
    pub model_digest: ModelDigest,
    /// Active reference index epoch.
    pub reference_epoch: u64,
    /// Current policy epoch; bumping it invalidates the content cache.
    pub policy_epoch: u64,
    /// Entries currently held in the content cache.
    pub cache_entries: u64,
    /// Daemon version string.
    pub version: String,
}

/// One `komainu-av doctor` check result.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum CheckStatus {
    /// The check passed.
    Ok,
    /// The check passed with reservations; attention may be warranted.
    Warn,
    /// The check failed.
    Fail,
}

/// A single named doctor check.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DoctorCheck {
    /// Short stable name, e.g. `fanotify`.
    pub name: String,
    /// Outcome of the check.
    pub status: CheckStatus,
    /// Human-readable explanation of the outcome.
    pub detail: String,
}

/// All doctor checks plus the state they imply.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DoctorResponse {
    /// Wire schema version.
    pub schema_version: u32,
    /// Protection state at answer time.
    pub protection_state: ProtectionState,
    /// Every executed check.
    pub checks: Vec<DoctorCheck>,
}

/// Newest audit events (backing `komainu-av events`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EventsResponse {
    /// Wire schema version.
    pub schema_version: u32,
    /// Events, newest first.
    pub events: Vec<AuditEvent>,
}

/// Answer to `explain`: the audit event with its full evidence, or `None`
/// when no event with that identifier exists.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExplainResponse {
    /// Wire schema version.
    pub schema_version: u32,
    /// The requested event, when found.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub event: Option<AuditEvent>,
}

/// Answer to `policy show`: the active mode, profile, calibration gate and
/// the decision table the active policy implements (spec §3, §5).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PolicyShowResponse {
    /// Wire schema version.
    pub schema_version: u32,
    /// Active protection mode.
    pub mode: ProtectionMode,
    /// Active security profile.
    pub profile: SecurityProfile,
    /// True only when ML blocking may act: `enforce` mode with a
    /// calibrated model manifest (spec §5).
    pub ml_blocking_permitted: bool,
    /// Active reference index epoch.
    pub reference_epoch: u64,
    /// Current policy epoch.
    pub policy_epoch: u64,
    /// Digest of the active model (placeholder until a manifest loads).
    pub model_digest: ModelDigest,
    /// The decision table of the active policy, one row per decision.
    pub rules: Vec<PolicyRule>,
    /// Where this answer came from: the daemon or a local config fallback.
    pub source: PolicySource,
}

/// One row of the policy decision table: what the active policy does with
/// a decision of this kind under the current mode/profile.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PolicyRule {
    /// The pipeline decision this row evaluates.
    pub decision: Decision,
    /// The action the active policy takes.
    pub action: PolicyAction,
    /// Reason codes the policy attaches to this outcome.
    pub reason_codes: Vec<ReasonCode>,
}

/// Origin of a [`PolicyShowResponse`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PolicySource {
    /// Answered by the running daemon over IPC.
    Daemon,
    /// Reconstructed from the local configuration file because the daemon
    /// was unreachable; epochs and model digest are defaults.
    ConfigFile,
}

/// One record of the append-only audit log (spec §4 audit, §10 schema).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AuditEvent {
    /// Wire schema version.
    pub schema_version: u32,
    /// Monotonic identifier, e.g. `ev_000042`.
    pub event_id: String,
    /// Unix timestamp in milliseconds.
    pub timestamp_ms: i64,
    /// What happened.
    pub kind: AuditEventKind,
    /// Request identifier when the event belongs to one scan.
    pub request_id: Option<String>,
    /// Best-effort path of the scanned file (readlink of the fd).
    pub path: Option<String>,
    /// Pipeline decision, when a scan produced one.
    pub decision: Option<Decision>,
    /// Policy action, when a policy decided one.
    pub policy_action: Option<PolicyAction>,
    /// Protection state at event time.
    pub protection_state: ProtectionState,
    /// Reason codes attached to the event.
    pub reason_codes: Vec<ReasonCode>,
    /// True when the event happened under degraded conditions.
    pub degraded: bool,
    /// `sha256:` content digest when a snapshot was taken.
    pub sha256: Option<String>,
    /// True when the verdict came from the content cache.
    pub cached: bool,
    /// Free-form detail for state/health events.
    pub detail: Option<String>,
    /// Full scan evidence for `ExecScan` events (spec §3 `explain`, spec §4
    /// audit): neighbors, scores and reason codes. Absent in non-scan
    /// events and in records written before this field existed, so JSONL
    /// stays backward compatible.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub evidence: Option<ScanEvidence>,
}

/// Kinds of audited events.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AuditEventKind {
    /// A pre-execution scan decided about an execution attempt.
    ExecScan,
    /// The daemon lost contact with the scanner worker.
    WorkerLost,
    /// Contact with the scanner worker was re-established.
    WorkerRestored,
    /// The protection state changed.
    StateChange,
    /// The fanotify queue overflowed; coverage was lost for a moment.
    QueueOverflow,
    /// The daemon started and armed itself.
    DaemonStart,
    /// A file scanned earlier without an alarm decides as malicious against
    /// a newer reference store (retro rescan). The file has already run:
    /// the event is an alert, its `policy_action` stays empty.
    RetroDetection,
    /// A file that alarmed at an earlier scan no longer alarms against a
    /// newer reference store (benign references or a revocation arrived).
    RetroCleared,
    /// Summary of one retro rescan pass: epoch, counts, duration, or why
    /// the pass stopped.
    RetroPass,
}

/// Validates the audit-only shadow verdict of a worker evidence: the model
/// identifier is 1–64 characters of `[A-Za-z0-9._-]` (the score range is
/// enforced by [`komainu_av_core::Score`] itself).
fn validate_shadow(evidence: &komainu_av_core::ScanEvidence) -> Result<(), ProtoError> {
    let Some(shadow) = &evidence.shadow else {
        return Ok(());
    };
    let id = shadow.model_id.as_bytes();
    let valid = (1..=64).contains(&id.len())
        && id
            .iter()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, b'.' | b'_' | b'-'));
    if valid {
        Ok(())
    } else {
        Err(ProtoError::InvalidWorkerRequest(
            "shadow.model_id must be 1..=64 characters of [A-Za-z0-9._-]",
        ))
    }
}

/// Validates a `sha256:<64 lowercase hex>` string (worker evidence field).
fn validate_sha256_hex(value: &str) -> Result<(), ProtoError> {
    let hex = value
        .strip_prefix("sha256:")
        .ok_or(ProtoError::InvalidWorkerRequest(
            "sha256 must start with 'sha256:'",
        ))?;
    if hex.len() != 64
        || !hex
            .bytes()
            .all(|b| b.is_ascii_digit() || matches!(b, b'a'..=b'f'))
    {
        return Err(ProtoError::InvalidWorkerRequest(
            "sha256 must contain exactly 64 lowercase hex digits",
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use komainu_av_core::Score;

    fn request() -> WorkerRequest {
        WorkerRequest {
            schema_version: SCHEMA_VERSION,
            request_id: "req-1".to_owned(),
            max_snapshot_bytes: 1024,
            deadline_ms: 500,
            expected_meta: FileMeta {
                dev: 8,
                ino: 99,
                size: 12,
                mtime_ns: 1_700_000_000_000_000_000,
                ctime_ns: 1_700_000_000_000_000_001,
            },
        }
    }

    #[test]
    fn worker_request_validates_and_rejects() {
        request().validate().expect("valid request");
        let bad_version = WorkerRequest {
            schema_version: SCHEMA_VERSION + 1,
            ..request()
        };
        assert!(bad_version.validate().is_err());
        let bad_limit = WorkerRequest {
            max_snapshot_bytes: 0,
            ..request()
        };
        assert!(bad_limit.validate().is_err());
    }

    #[test]
    fn file_meta_identity_includes_ctime() {
        // The `meta_hash_cache` key must change when the inode changes even
        // if the attacker restored size and mtime via `utimens` (issue
        // #13): `ctime` is part of the derived equality and hash.
        let meta = request().expected_meta;
        let forged = FileMeta {
            ctime_ns: meta.ctime_ns + 1,
            ..meta
        };
        assert_ne!(meta, forged);
        use std::hash::{Hash, Hasher};
        let hash_of = |meta: &FileMeta| {
            let mut hasher = std::collections::hash_map::DefaultHasher::new();
            meta.hash(&mut hasher);
            hasher.finish()
        };
        assert_ne!(hash_of(&meta), hash_of(&forged));
    }

    #[test]
    fn client_request_events_limit_is_bounded() {
        assert!(ClientRequest::Events { limit: 1 }.validate().is_ok());
        assert!(ClientRequest::Events { limit: 1000 }.validate().is_ok());
        assert!(ClientRequest::Events { limit: 0 }.validate().is_err());
        assert!(ClientRequest::Events { limit: 1001 }.validate().is_err());
        assert!(ClientRequest::Status.validate().is_ok());
        assert!(ClientRequest::Doctor.validate().is_ok());
    }

    #[test]
    fn explain_and_policy_show_requests_validate() {
        let ok = ClientRequest::Explain {
            event_id: "ev_000042".to_owned(),
        };
        assert!(ok.validate().is_ok());
        assert!(ClientRequest::PolicyShow.validate().is_ok());

        for bad in ["", "ev 42", "ev\n42", &"x".repeat(MAX_EVENT_ID_LEN + 1)] {
            let request = ClientRequest::Explain {
                event_id: bad.to_owned(),
            };
            assert!(
                request.validate().is_err(),
                "event_id {bad:?} must be rejected"
            );
        }
    }

    fn sample_evidence() -> komainu_av_core::ScanEvidence {
        komainu_av_core::ScanEvidence {
            shadow: None,
            decision: Decision::KnownVariant,
            direct_malicious_probability: None,
            unknown_score: Some(Score::new(0.91).expect("valid")),
            neighbors: vec![komainu_av_core::Neighbor {
                reference_id: "mal-001".to_owned(),
                family_or_project: "family-a".to_owned(),
                label: komainu_av_core::ReferenceLabel::Malicious,
                similarity: Score::new(0.87).expect("valid"),
            }],
            degraded: false,
            reason_codes: vec![ReasonCode::KnownFamilyMatch],
        }
    }

    fn exec_scan_event(evidence: Option<komainu_av_core::ScanEvidence>) -> AuditEvent {
        AuditEvent {
            schema_version: SCHEMA_VERSION,
            event_id: "ev_000042".to_owned(),
            timestamp_ms: 1_760_000_000_000,
            kind: AuditEventKind::ExecScan,
            request_id: Some("gate-1".to_owned()),
            path: Some("/tmp/sample".to_owned()),
            decision: Some(Decision::KnownVariant),
            policy_action: Some(PolicyAction::Block),
            protection_state: ProtectionState::Protected,
            reason_codes: vec![ReasonCode::KnownFamilyMatch],
            degraded: false,
            sha256: Some(format!("sha256:{}", "ab".repeat(32))),
            cached: false,
            detail: None,
            evidence,
        }
    }

    #[test]
    fn audit_event_evidence_is_backward_compatible() {
        // Pre-evidence records (no field) parse with `evidence: None`.
        let legacy = r#"{
            "schema_version": 1,
            "event_id": "ev_000001",
            "timestamp_ms": 1,
            "kind": "exec_scan",
            "protection_state": "PROTECTED",
            "reason_codes": [],
            "degraded": false,
            "cached": false
        }"#;
        let parsed: AuditEvent = serde_json::from_str(legacy).expect("legacy record parses");
        assert!(parsed.evidence.is_none());
        // And serializing a None evidence omits the field entirely.
        let back = serde_json::to_string(&parsed).expect("serialize");
        assert!(!back.contains("evidence"));

        // Records with evidence round-trip losslessly.
        let event = exec_scan_event(Some(sample_evidence()));
        let json = serde_json::to_string(&event).expect("serialize");
        let parsed: AuditEvent = serde_json::from_str(&json).expect("deserialize");
        assert_eq!(parsed, event);
        assert!(json.contains("\"evidence\""));
    }

    #[test]
    fn explain_and_policy_show_responses_roundtrip() {
        let explain = ExplainResponse {
            schema_version: SCHEMA_VERSION,
            event: Some(exec_scan_event(Some(sample_evidence()))),
        };
        let json = serde_json::to_string(&explain).expect("serialize");
        let parsed: ExplainResponse = serde_json::from_str(&json).expect("deserialize");
        assert_eq!(parsed, explain);

        let policy = PolicyShowResponse {
            schema_version: SCHEMA_VERSION,
            mode: ProtectionMode::Audit,
            profile: SecurityProfile::Balanced,
            ml_blocking_permitted: false,
            reference_epoch: 3,
            policy_epoch: 1,
            model_digest: ModelDigest::new(format!("sha256:{}", "0f".repeat(32)))
                .expect("valid digest"),
            rules: vec![PolicyRule {
                decision: Decision::KnownVariant,
                action: PolicyAction::AllowAudit,
                reason_codes: vec![
                    ReasonCode::KnownFamilyMatch,
                    ReasonCode::ModelNotCalibrated,
                    ReasonCode::PolicyAuditMode,
                ],
            }],
            source: PolicySource::Daemon,
        };
        let json = serde_json::to_string(&policy).expect("serialize");
        let parsed: PolicyShowResponse = serde_json::from_str(&json).expect("deserialize");
        assert_eq!(parsed, policy);
    }

    #[test]
    fn worker_response_scanned_validates() {
        let response = WorkerResponse::Scanned {
            schema_version: SCHEMA_VERSION,
            request_id: "req-1".to_owned(),
            sha256: format!("sha256:{}", "ab".repeat(32)),
            ssdeep: "96:abc:def".to_owned(),
            size: 12,
            evidence: komainu_av_core::ScanEvidence {
                shadow: None,
                decision: Decision::Unknown,
                direct_malicious_probability: None,
                unknown_score: Some(Score::new(1.0).expect("valid")),
                neighbors: Vec::new(),
                degraded: false,
                reason_codes: vec![ReasonCode::NoSimilarReference],
            },
            index_epoch: 7,
            model_digest: ModelDigest::new(format!("sha256:{}", "0f".repeat(32)))
                .expect("valid digest"),
            feature_schema: "ssdeep7gram-v1".to_owned(),
            calibrated: Some(true),
            enforce_eligible: Some(false),
            store_score: Some(0.25),
        };
        response.validate().expect("valid response");
        let json = serde_json::to_string(&response).expect("serialize");
        let parsed: WorkerResponse = serde_json::from_str(&json).expect("deserialize");
        assert_eq!(parsed, response);
    }

    #[test]
    fn worker_response_error_validates() {
        let response = WorkerResponse::Error {
            schema_version: SCHEMA_VERSION,
            request_id: "req-1".to_owned(),
            code: WorkerErrorCode::SnapshotInconsistent,
            detail: "size changed".to_owned(),
        };
        response.validate().expect("valid response");
        assert_eq!(response.request_id(), "req-1");
    }

    #[test]
    fn degraded_evidence_requires_degraded_reason() {
        let model_digest =
            ModelDigest::new(format!("sha256:{}", "0f".repeat(32))).expect("valid digest");
        let response = |evidence| WorkerResponse::Scanned {
            schema_version: SCHEMA_VERSION,
            request_id: "req-1".to_owned(),
            sha256: format!("sha256:{}", "ab".repeat(32)),
            ssdeep: "96:abc:def".to_owned(),
            size: 12,
            evidence,
            index_epoch: 7,
            model_digest: model_digest.clone(),
            feature_schema: "ssdeep7gram-v1".to_owned(),
            calibrated: None,
            enforce_eligible: None,
            store_score: None,
        };

        let missing_code = komainu_av_core::ScanEvidence {
            shadow: None,
            decision: Decision::Unknown,
            direct_malicious_probability: None,
            unknown_score: Some(Score::new(1.0).expect("valid")),
            neighbors: Vec::new(),
            degraded: true,
            reason_codes: vec![ReasonCode::NoSimilarReference],
        };
        assert!(response(missing_code.clone()).validate().is_err());

        let with_code = komainu_av_core::ScanEvidence {
            shadow: None,
            reason_codes: vec![ReasonCode::SnapshotInconsistent],
            ..missing_code
        };
        response(with_code).validate().expect("valid response");
    }

    #[test]
    fn shadow_verdict_is_optional_and_validated() {
        let model_digest =
            ModelDigest::new(format!("sha256:{}", "0f".repeat(32))).expect("valid digest");
        let response = |evidence| WorkerResponse::Scanned {
            schema_version: SCHEMA_VERSION,
            request_id: "req-1".to_owned(),
            sha256: format!("sha256:{}", "ab".repeat(32)),
            ssdeep: "96:abc:def".to_owned(),
            size: 12,
            evidence,
            index_epoch: 7,
            model_digest: model_digest.clone(),
            feature_schema: "ssdeep7gram-v1".to_owned(),
            calibrated: None,
            enforce_eligible: None,
            store_score: None,
        };
        let shadow = |model_id: &str| komainu_av_core::ShadowVerdict {
            model_id: model_id.to_owned(),
            score: Score::new(0.42).expect("valid"),
            alarm: false,
        };
        let evidence = komainu_av_core::ScanEvidence {
            shadow: Some(shadow("q-dm-store-70.b1")),
            ..sample_evidence()
        };
        response(evidence.clone()).validate().expect("valid shadow");

        // Wire round trip keeps the shadow verdict; evidence written before
        // the field existed still parses (as `None`) and omits it on output.
        let json = serde_json::to_string(&evidence).expect("serialize");
        assert!(json.contains("\"shadow\""));
        let back: komainu_av_core::ScanEvidence = serde_json::from_str(&json).expect("parse");
        assert_eq!(back, evidence);
        let plain = serde_json::to_string(&sample_evidence()).expect("serialize");
        assert!(!plain.contains("shadow"));
        let old: komainu_av_core::ScanEvidence = serde_json::from_str(&plain).expect("parse old");
        assert!(old.shadow.is_none());

        for bad in ["", "a b", "x/y", &"x".repeat(65)] {
            let evidence = komainu_av_core::ScanEvidence {
                shadow: Some(shadow(bad)),
                ..sample_evidence()
            };
            assert!(response(evidence).validate().is_err(), "{bad:?}");
        }
        // The score range is part of the type: 1.5 does not deserialize.
        let out_of_range = json.replace("0.42", "1.5");
        assert!(serde_json::from_str::<komainu_av_core::ScanEvidence>(&out_of_range).is_err());
    }

    fn classify_request(digests: Vec<String>, budget_ms: u64) -> DigestClassifyRequest {
        DigestClassifyRequest {
            schema_version: SCHEMA_VERSION,
            request_id: "retro-1".to_owned(),
            items: digests
                .into_iter()
                .map(|ssdeep| RetroItem {
                    ssdeep,
                    alarmed: false,
                    first_score: Some(0.1),
                })
                .collect(),
            score_model: None,
            budget_ms,
        }
    }

    #[test]
    fn classify_request_validates_batch_budget_and_shape() {
        let ok = classify_request(vec!["96:abc+/:def".to_owned()], 50);
        assert!(ok.validate().is_ok());
        assert!(classify_request(Vec::new(), 50).validate().is_err());
        assert!(
            classify_request(vec!["3:a:b".to_owned(); MAX_CLASSIFY_DIGESTS + 1], 50)
                .validate()
                .is_err()
        );
        assert!(classify_request(vec!["3:a:b".to_owned()], 0)
            .validate()
            .is_err());
        assert!(
            classify_request(vec!["3:a:b".to_owned()], MAX_CLASSIFY_BUDGET_MS + 1)
                .validate()
                .is_err()
        );
        let mut bad_score = classify_request(vec!["3:a:b".to_owned()], 50);
        bad_score.items[0].first_score = Some(1.5);
        assert!(bad_score.validate().is_err());
        bad_score.items[0].first_score = Some(f64::NAN);
        assert!(bad_score.validate().is_err());
        for bad in ["/etc/passwd", "3:a", "3:a:b:c", "3:a b:c", &"A".repeat(200)] {
            assert!(
                classify_request(vec![bad.to_owned()], 50)
                    .validate()
                    .is_err(),
                "{bad:?} must be rejected"
            );
        }
    }

    #[test]
    fn worker_inbound_dispatches_on_items_member() {
        let scan = serde_json::to_vec(&request()).expect("json");
        assert!(matches!(
            WorkerInbound::from_json(&scan).expect("scan"),
            WorkerInbound::Scan(_)
        ));
        let classify =
            serde_json::to_vec(&classify_request(vec!["3:a:b".to_owned()], 50)).expect("json");
        let parsed = WorkerInbound::from_json(&classify).expect("classify");
        assert_eq!(parsed.request_id(), "retro-1");
        assert!(matches!(parsed, WorkerInbound::Classify(_)));
        // A classify body with a smuggled field is refused, not ignored.
        let smuggled = br#"{"schema_version":2,"request_id":"r","items":[{"ssdeep":"3:a:b","alarmed":false}],"budget_ms":5,"path":"/x"}"#;
        assert!(WorkerInbound::from_json(smuggled).is_err());
        let smuggled_item = br#"{"schema_version":2,"request_id":"r","items":[{"ssdeep":"3:a:b","alarmed":false,"path":"/x"}],"budget_ms":5}"#;
        assert!(WorkerInbound::from_json(smuggled_item).is_err());
    }

    #[test]
    fn classified_response_validates_neighbors_and_degraded() {
        let evidence = |neighbors: usize, degraded: bool| {
            let mut e = sample_evidence();
            e.neighbors = vec![e.neighbors[0].clone(); neighbors];
            e.degraded = degraded;
            e
        };
        let response = |items: Vec<komainu_av_core::ScanEvidence>| WorkerResponse::Classified {
            schema_version: SCHEMA_VERSION,
            request_id: "retro-1".to_owned(),
            results: items
                .into_iter()
                .map(|evidence| RetroVerdict {
                    evidence,
                    store_score: Some(0.5),
                    change: RetroChange::Unchanged,
                })
                .collect(),
            index_epoch: 3,
            model_digest: ModelDigest::new(format!("sha256:{}", "a".repeat(64))).expect("d"),
            feature_schema: "ssdeep-v1".to_owned(),
        };
        assert!(response(vec![evidence(1, false)]).validate().is_ok());
        assert_eq!(response(vec![evidence(1, false)]).request_id(), "retro-1");
        assert!(response(Vec::new()).validate().is_err());
        assert!(response(vec![evidence(MAX_CLASSIFY_NEIGHBORS + 1, false)])
            .validate()
            .is_err());
        assert!(response(vec![evidence(1, true)]).validate().is_err());
        let mut bad = response(vec![evidence(1, false)]);
        if let WorkerResponse::Classified { results, .. } = &mut bad {
            results[0].store_score = Some(-0.1);
        }
        assert!(bad.validate().is_err());
        let json = serde_json::to_string(&response(vec![evidence(2, false)])).expect("json");
        let back: WorkerResponse = serde_json::from_str(&json).expect("parse");
        assert_eq!(back, response(vec![evidence(2, false)]));
    }
}
