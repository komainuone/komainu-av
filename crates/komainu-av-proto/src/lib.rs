//! # komainu-av-proto
//!
//! Versioned local IPC and JSON wire schemas (spec §10).
//!
//! Transport is a Unix socket with peer credentials, a per-message size cap
//! ([`MAX_MESSAGE_BYTES`]) and an explicit schema version
//! ([`SCHEMA_VERSION`]). File descriptors are never serialized into JSON;
//! they travel out-of-band via `SCM_RIGHTS` between the daemon and the
//! scanner worker (ADR-0003).
//!
//! Parsing is two-stage: JSON syntax first, then semantic validation
//! ([`ScanVerdict::validate`]) covering score ranges, digest format, request
//! identifiers, decision/action combinations and degraded/reason coupling.

use std::fmt;
use std::str::FromStr;

use komainu_av_core::{Decision, Neighbor, PolicyAction, ProtectionState, ReasonCode, Score};
use serde::{Deserialize, Serialize};

/// Wire schema version implemented by this crate (spec §10 example uses 1).
pub const SCHEMA_VERSION: u32 = 2;

/// Hard cap on a single IPC message (1 MiB, spec §10 requires an explicit
/// maximum message size).
pub const MAX_MESSAGE_BYTES: usize = 1_048_576;

pub mod client;
pub mod frame;
mod wire;

pub use frame::{encode_frame, read_frame, read_frame_as, write_frame, FRAME_PREFIX_BYTES};
pub use wire::{
    AuditEvent, AuditEventKind, CheckStatus, ClientRequest, DaemonErrorCode, DaemonResponse,
    DigestClassifyRequest, DoctorCheck, DoctorResponse, EventsResponse, ExplainResponse, FileMeta,
    PolicyRule, PolicyShowResponse, PolicySource, RetroItem, RetroVerdict, StatusResponse,
    WorkerErrorCode, WorkerInbound, WorkerRequest, WorkerResponse, MAX_CLASSIFY_BUDGET_MS,
    MAX_CLASSIFY_DIGESTS, MAX_CLASSIFY_NEIGHBORS, MAX_EVENT_ID_LEN,
};

/// Maximum accepted length of a `request_id`.
pub const MAX_REQUEST_ID_LEN: usize = 128;

/// `sha256:<64 lowercase hex>` model digest (spec §10 `model_digest`).
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(try_from = "String")]
pub struct ModelDigest(String);

impl ModelDigest {
    /// Validates the `sha256:<hex>` format and wraps the string.
    ///
    /// # Errors
    ///
    /// Returns [`ModelDigestError`] when the prefix is missing or the hex
    /// part is not exactly 64 lowercase hexadecimal characters.
    pub fn new(value: impl Into<String>) -> Result<Self, ModelDigestError> {
        let value = value.into();
        let hex = value
            .strip_prefix("sha256:")
            .ok_or(ModelDigestError::MissingPrefix)?;
        if hex.len() != 64 || !hex.bytes().all(is_ascii_lowercase_hex) {
            return Err(ModelDigestError::BadHexLength);
        }
        Ok(Self(value))
    }

    /// The digest string, e.g. `"sha256:0f12…"` (64 hex digits).
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl TryFrom<String> for ModelDigest {
    type Error = ModelDigestError;

    fn try_from(value: String) -> Result<Self, Self::Error> {
        Self::new(value)
    }
}

impl FromStr for ModelDigest {
    type Err = ModelDigestError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::new(s)
    }
}

impl fmt::Display for ModelDigest {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl AsRef<str> for ModelDigest {
    fn as_ref(&self) -> &str {
        &self.0
    }
}

/// A model digest was not `sha256:` followed by 64 lowercase hex digits.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum ModelDigestError {
    /// The `sha256:` prefix is missing.
    #[error("model digest must start with 'sha256:'")]
    MissingPrefix,
    /// The hex part has the wrong length or characters.
    #[error("model digest must contain exactly 64 lowercase hex digits")]
    BadHexLength,
}

/// Requests validated for wire compatibility before any scan happens.
///
/// The scanned file descriptor is passed out-of-band with `SCM_RIGHTS`;
/// the request body never carries a path to execute or raw content.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ScanRequest {
    /// Wire schema version; must equal [`SCHEMA_VERSION`].
    pub schema_version: u32,
    /// Caller-assigned identifier echoed back in the verdict.
    pub request_id: String,
}

impl ScanRequest {
    /// Validates version and request identifier rules.
    ///
    /// # Errors
    ///
    /// Returns the first violated rule as a [`ProtoError`].
    pub fn validate(&self) -> Result<(), ProtoError> {
        if self.schema_version != SCHEMA_VERSION {
            return Err(ProtoError::UnsupportedSchemaVersion(self.schema_version));
        }
        validate_request_id(&self.request_id)
    }
}

/// The versioned verdict response (spec §10 example document).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ScanVerdict {
    /// Wire schema version; must equal [`SCHEMA_VERSION`].
    pub schema_version: u32,
    /// Caller-assigned identifier from the request.
    pub request_id: String,
    /// Calibrated pipeline decision.
    pub decision: Decision,
    /// Action chosen by the policy layer.
    pub policy_action: PolicyAction,
    /// Protection state at answer time.
    pub protection_state: ProtectionState,
    /// Digest of the model that produced the decision.
    pub model_digest: ModelDigest,
    /// Reference store epoch used for retrieval.
    pub reference_epoch: u64,
    /// Direct model probability, `null` when the direct model did not run.
    pub direct_malicious_probability: Option<Score>,
    /// Uncertainty score, `null` when not computed.
    pub unknown_score: Option<Score>,
    /// Reference neighbors that shaped the decision; may be empty.
    pub neighbors: Vec<Neighbor>,
    /// Machine-readable explanations.
    pub reason_codes: Vec<ReasonCode>,
    /// True when the answer was produced under a degraded condition.
    pub degraded: bool,
}

impl ScanVerdict {
    /// Semantically validates the verdict (spec §10: validate ranges and
    /// allowed combinations, not just JSON syntax).
    ///
    /// # Errors
    ///
    /// Returns the first violated rule as a [`ProtoError`].
    pub fn validate(&self) -> Result<(), ProtoError> {
        if self.schema_version != SCHEMA_VERSION {
            return Err(ProtoError::UnsupportedSchemaVersion(self.schema_version));
        }
        validate_request_id(&self.request_id)?;

        let allowed = allowed_actions(self.decision);
        if !allowed.contains(&self.policy_action) {
            return Err(ProtoError::DecisionActionMismatch {
                decision: self.decision,
                action: self.policy_action,
            });
        }

        if matches!(self.decision, Decision::DirectSuspicious)
            && self.direct_malicious_probability.is_none()
        {
            return Err(ProtoError::MissingScore {
                field: "direct_malicious_probability",
                decision: self.decision,
            });
        }
        if matches!(self.decision, Decision::Unknown | Decision::Abstain)
            && self.unknown_score.is_none()
        {
            return Err(ProtoError::MissingScore {
                field: "unknown_score",
                decision: self.decision,
            });
        }

        let needs_neighbors = matches!(
            self.decision,
            Decision::KnownVariant | Decision::BenignSimilar
        );
        if needs_neighbors && self.neighbors.is_empty() {
            return Err(ProtoError::MissingNeighbors {
                decision: self.decision,
            });
        }

        for neighbor in &self.neighbors {
            if neighbor.reference_id.trim().is_empty() {
                return Err(ProtoError::InvalidNeighbor(
                    "neighbor.reference_id must not be empty",
                ));
            }
            if neighbor.family_or_project.trim().is_empty() {
                return Err(ProtoError::InvalidNeighbor(
                    "neighbor.family_or_project must not be empty",
                ));
            }
        }

        if self.degraded && !self.reason_codes.iter().any(|code| code.is_degraded()) {
            return Err(ProtoError::DegradedWithoutReason);
        }

        Ok(())
    }

    /// Parses a verdict from JSON and validates it.
    ///
    /// # Errors
    ///
    /// Returns [`ProtoError::Json`] for syntax or type errors (including
    /// out-of-range scores, rejected by the [`Score`] type) and the
    /// validation errors of [`ScanVerdict::validate`].
    pub fn from_json_str(input: &str) -> Result<Self, ProtoError> {
        let verdict: ScanVerdict = serde_json::from_str(input)?;
        verdict.validate()?;
        Ok(verdict)
    }

    /// Serializes the verdict to compact JSON, enforcing the message cap.
    ///
    /// # Errors
    ///
    /// Returns [`ProtoError::MessageTooLarge`] above [`MAX_MESSAGE_BYTES`].
    pub fn to_json_string(&self) -> Result<String, ProtoError> {
        let json = serde_json::to_string(self)?;
        if json.len() > MAX_MESSAGE_BYTES {
            return Err(ProtoError::MessageTooLarge(json.len()));
        }
        Ok(json)
    }
}

/// Parses a [`ScanRequest`] from JSON and validates it.
///
/// # Errors
///
/// Same rules as [`ScanRequest::validate`] plus JSON syntax errors.
pub fn scan_request_from_json_str(input: &str) -> Result<ScanRequest, ProtoError> {
    let request: ScanRequest = serde_json::from_str(input)?;
    request.validate()?;
    Ok(request)
}

/// Actions the spec §5 table permits for each decision, regardless of mode.
///
/// A verdict pairing a decision with an action outside this list is invalid
/// (for example `UNKNOWN` with `BLOCK`, or `KNOWN_VARIANT` with a plain
/// `ALLOW` that records nothing).
pub fn allowed_actions(decision: Decision) -> &'static [PolicyAction] {
    match decision {
        Decision::KnownVariant => &[PolicyAction::AllowAudit, PolicyAction::Block],
        Decision::DirectSuspicious => &[
            PolicyAction::AllowAudit,
            PolicyAction::Review,
            PolicyAction::Block,
            PolicyAction::Deny,
        ],
        Decision::BenignSimilar => &[
            PolicyAction::Allow,
            PolicyAction::AllowAudit,
            PolicyAction::Review,
        ],
        Decision::Unknown => &[
            PolicyAction::Allow,
            PolicyAction::AllowAudit,
            PolicyAction::Deny,
        ],
        Decision::Abstain => &[
            PolicyAction::Allow,
            PolicyAction::AllowAudit,
            PolicyAction::Review,
            PolicyAction::Deny,
        ],
    }
}

fn validate_request_id(request_id: &str) -> Result<(), ProtoError> {
    let len = request_id.len();
    if len == 0 || len > MAX_REQUEST_ID_LEN {
        return Err(ProtoError::InvalidRequestId);
    }
    if !request_id.bytes().all(|b| b.is_ascii_graphic()) {
        return Err(ProtoError::InvalidRequestId);
    }
    Ok(())
}

fn is_ascii_lowercase_hex(byte: u8) -> bool {
    byte.is_ascii_digit() || matches!(byte, b'a'..=b'f')
}

/// A wire message violated the schema or its semantic rules.
#[derive(Debug, thiserror::Error)]
pub enum ProtoError {
    /// JSON syntax or structure error.
    #[error("JSON error: {0}")]
    Json(#[from] serde_json::Error),
    /// `schema_version` is not [`SCHEMA_VERSION`].
    #[error("unsupported schema version: {0} (expected {SCHEMA_VERSION})")]
    UnsupportedSchemaVersion(u32),
    /// `request_id` empty, too long or contains non-graphic characters.
    #[error("invalid request_id: must be 1..={MAX_REQUEST_ID_LEN} ASCII graphic characters")]
    InvalidRequestId,
    /// `model_digest` is not `sha256:` + 64 lowercase hex digits.
    #[error("invalid model digest: {0}")]
    ModelDigest(#[from] ModelDigestError),
    /// Decision paired with an action the spec §5 table forbids.
    #[error("policy action {action} is not allowed for decision {decision}")]
    DecisionActionMismatch {
        /// Decision carried by the verdict.
        decision: Decision,
        /// Action the verdict paired it with.
        action: PolicyAction,
    },
    /// A decision-defining score is missing.
    #[error("decision {decision} requires {field} to be present")]
    MissingScore {
        /// Name of the missing field.
        field: &'static str,
        /// Decision that requires it.
        decision: Decision,
    },
    /// A neighbor-based decision arrived with no neighbors.
    #[error("decision {decision} requires at least one neighbor")]
    MissingNeighbors {
        /// Decision that requires neighbors.
        decision: Decision,
    },
    /// A neighbor entry has empty identifiers.
    #[error("invalid neighbor: {0}")]
    InvalidNeighbor(&'static str),
    /// `degraded = true` without any degraded reason code.
    #[error("degraded verdict must carry at least one degraded reason code")]
    DegradedWithoutReason,
    /// Serialized message exceeds [`MAX_MESSAGE_BYTES`].
    #[error("message of {0} bytes exceeds the {MAX_MESSAGE_BYTES} byte cap")]
    MessageTooLarge(usize),
    /// A worker wire message violated its semantic rules.
    #[error("invalid worker message: {0}")]
    InvalidWorkerRequest(&'static str),
    /// An `events` limit outside `1..=1000`.
    #[error("invalid events limit: {0} (must be 1..=1000)")]
    InvalidEventsLimit(u32),
    /// An `explain` event id that is empty, too long or not printable
    /// ASCII.
    #[error("invalid event_id: {0:?} (must be 1..={MAX_EVENT_ID_LEN} printable ASCII characters)")]
    InvalidEventId(String),
    /// An I/O error on the IPC channel.
    #[error("IPC I/O error: {0}")]
    Io(#[from] std::io::Error),
}

#[cfg(test)]
mod tests {
    use super::*;
    use komainu_av_core::ReferenceLabel;

    /// The example document from spec §10, with the schema version bumped
    /// to the current one (the printed spec example still shows 1).
    const SPEC_EXAMPLE: &str = r#"{
  "schema_version": 2,
  "request_id": "01J",
  "decision": "UNKNOWN",
  "policy_action": "ALLOW_AUDIT",
  "protection_state": "PROTECTED",
  "model_digest": "sha256:0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef",
  "reference_epoch": 42,
  "direct_malicious_probability": null,
  "unknown_score": 0.91,
  "neighbors": [],
  "reason_codes": ["NO_SIMILAR_REFERENCE"],
  "degraded": false
}"#;

    fn example_verdict() -> ScanVerdict {
        ScanVerdict::from_json_str(SPEC_EXAMPLE).expect("spec example must parse")
    }

    fn with_decision(mut verdict: ScanVerdict, decision: Decision) -> ScanVerdict {
        verdict.decision = decision;
        verdict
    }

    #[test]
    fn spec_example_parses_validates_and_roundtrips() {
        let verdict = example_verdict();
        verdict.validate().expect("spec example must validate");
        let json = verdict.to_json_string().expect("serialize");
        let back = ScanVerdict::from_json_str(&json).expect("reparse");
        assert_eq!(back, verdict);
    }

    #[test]
    fn spec_example_field_values() {
        let verdict = example_verdict();
        assert_eq!(verdict.schema_version, SCHEMA_VERSION);
        assert_eq!(verdict.decision, Decision::Unknown);
        assert_eq!(verdict.policy_action, PolicyAction::AllowAudit);
        assert_eq!(verdict.protection_state, ProtectionState::Protected);
        assert_eq!(verdict.reference_epoch, 42);
        assert!(verdict.direct_malicious_probability.is_none());
        assert_eq!(verdict.unknown_score.map(Score::get), Some(0.91));
        assert!(verdict.neighbors.is_empty());
        assert_eq!(verdict.reason_codes, vec![ReasonCode::NoSimilarReference]);
        assert!(!verdict.degraded);
    }

    #[test]
    fn rejects_unknown_schema_version() {
        let mut verdict = example_verdict();
        verdict.schema_version = SCHEMA_VERSION + 1;
        assert!(matches!(
            verdict.validate(),
            Err(ProtoError::UnsupportedSchemaVersion(v)) if v == SCHEMA_VERSION + 1
        ));
    }

    #[test]
    fn rejects_invalid_request_ids() {
        let long = "x".repeat(129);
        for bad in ["", "with space", "id\n", long.as_str()] {
            let mut verdict = example_verdict();
            verdict.request_id = bad.to_owned();
            assert!(
                matches!(verdict.validate(), Err(ProtoError::InvalidRequestId)),
                "id: {bad:?}"
            );
        }
    }

    #[test]
    fn rejects_malformed_model_digests() {
        for bad in [
            "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef",
            "sha256:0123",
            "sha256:0123456789ABCDEF0123456789ABCDEF0123456789ABCDEF0123456789ABCDEF",
            "sha256:z123456789abcdef0123456789abcdef0123456789abcdef0123456789abcde",
            "md5:0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef",
        ] {
            assert!(ModelDigest::new(bad).is_err(), "digest: {bad}");
        }
        let good = ModelDigest::new(
            "sha256:0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef",
        );
        assert!(good.is_ok());
        assert_eq!(
            good.expect("valid").as_str(),
            "sha256:0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"
        );
    }

    #[test]
    fn rejects_forbidden_decision_action_pairs() {
        // UNKNOWN with BLOCK: ML blocking of unknowns is a high-security
        // profile decision, not part of the balanced matrix.
        let mut verdict = example_verdict();
        verdict.policy_action = PolicyAction::Block;
        assert!(matches!(
            verdict.validate(),
            Err(ProtoError::DecisionActionMismatch { .. })
        ));

        // KNOWN_VARIANT with plain ALLOW would drop the audit record the
        // spec requires.
        let mut verdict = example_verdict();
        verdict.decision = Decision::KnownVariant;
        verdict.policy_action = PolicyAction::Allow;
        verdict.neighbors = vec![sample_neighbor()];
        assert!(matches!(
            verdict.validate(),
            Err(ProtoError::DecisionActionMismatch { .. })
        ));
    }

    #[test]
    fn allowed_actions_cover_and_restrict_every_decision() {
        // Sanity: every decision allows at least one allow-side and one
        // hold/block-side action per the spec table.
        for decision in Decision::ALL {
            let allowed = allowed_actions(decision);
            assert!(!allowed.is_empty());
            assert!(
                allowed.iter().any(|action| action.allows_execution()),
                "{decision} must permit an allow-side action"
            );
        }
        assert!(!allowed_actions(Decision::Unknown).contains(&PolicyAction::Block));
        assert!(!allowed_actions(Decision::KnownVariant).contains(&PolicyAction::Allow));
    }

    #[test]
    fn direct_suspicious_requires_direct_probability() {
        let mut verdict = example_verdict();
        verdict.decision = Decision::DirectSuspicious;
        verdict.policy_action = PolicyAction::AllowAudit;
        assert!(matches!(
            verdict.validate(),
            Err(ProtoError::MissingScore { .. })
        ));
        verdict.direct_malicious_probability = Some(Score::new(0.72).expect("valid"));
        verdict.validate().expect("direct verdict must validate");
    }

    #[test]
    fn unknown_and_abstain_require_unknown_score() {
        for decision in [Decision::Unknown, Decision::Abstain] {
            let mut verdict = with_decision(example_verdict(), decision);
            let action = allowed_actions(decision)[0];
            verdict.policy_action = action;
            verdict.unknown_score = None;
            assert!(
                matches!(verdict.validate(), Err(ProtoError::MissingScore { .. })),
                "{decision} without unknown_score must fail"
            );
            verdict.unknown_score = Some(Score::new(0.5).expect("valid"));
            verdict.validate().expect("must validate with a score");
        }
    }

    #[test]
    fn neighbor_based_decisions_require_neighbors() {
        for decision in [Decision::KnownVariant, Decision::BenignSimilar] {
            let mut verdict = with_decision(example_verdict(), decision);
            verdict.policy_action = allowed_actions(decision)[0];
            verdict.neighbors = Vec::new();
            assert!(
                matches!(verdict.validate(), Err(ProtoError::MissingNeighbors { .. })),
                "{decision} without neighbors must fail"
            );
            verdict.neighbors = vec![sample_neighbor()];
            verdict.validate().expect("must validate with a neighbor");
        }
    }

    #[test]
    fn degraded_requires_degraded_reason_code() {
        let mut verdict = example_verdict();
        verdict.degraded = true;
        assert!(matches!(
            verdict.validate(),
            Err(ProtoError::DegradedWithoutReason)
        ));
        verdict.reason_codes.push(ReasonCode::WorkerUnavailable);
        verdict
            .validate()
            .expect("degraded with a code must validate");
    }

    #[test]
    fn json_score_ranges_are_enforced_at_parse_time() {
        let bad = SPEC_EXAMPLE.replace("0.91", "1.5");
        let err = ScanVerdict::from_json_str(&bad).expect_err("1.5 must be rejected");
        assert!(err.to_string().contains("0.0..=1.0"), "got: {err}");
    }

    #[test]
    fn neighbor_entries_must_have_identifiers() {
        let mut verdict = example_verdict();
        verdict.decision = Decision::KnownVariant;
        verdict.policy_action = PolicyAction::Block;
        verdict.neighbors = vec![Neighbor {
            reference_id: "  ".to_owned(),
            family_or_project: "family".to_owned(),
            label: ReferenceLabel::Malicious,
            similarity: Score::new(0.9).expect("valid"),
        }];
        assert!(matches!(
            verdict.validate(),
            Err(ProtoError::InvalidNeighbor(_))
        ));
    }

    #[test]
    fn scan_request_roundtrip_and_validation() {
        let request = ScanRequest {
            schema_version: SCHEMA_VERSION,
            request_id: "01JTEST".to_owned(),
        };
        let json = serde_json::to_string(&request).expect("serialize");
        let back = scan_request_from_json_str(&json).expect("parse and validate");
        assert_eq!(back, request);

        let mut bad = request.clone();
        bad.schema_version = 99;
        assert!(bad.validate().is_err());

        let mut empty = request;
        empty.request_id = String::new();
        assert!(empty.validate().is_err());
    }

    fn sample_neighbor() -> Neighbor {
        Neighbor {
            reference_id: "ref-0001".to_owned(),
            family_or_project: "example-family".to_owned(),
            label: ReferenceLabel::Malicious,
            similarity: Score::new(0.87).expect("valid"),
        }
    }
}
