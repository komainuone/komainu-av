//! Read-only local IPC server for CLI/UI clients (spec §3, §10, ADR-0003).
//!
//! One request per connection, framed JSON, peer credentials recorded.
//! Only queries (`status`, `doctor`, `events`) are accepted; there is no
//! message a client can send that makes the daemon execute anything.

use std::io::Write;
use std::os::unix::fs::FileTypeExt;
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::PathBuf;
use std::sync::Arc;

use komainu_av_core::{Decision, KomainuAvConfig, ScanEvidence};
use komainu_av_proto::{
    frame, read_frame_as, CheckStatus, ClientRequest, DaemonErrorCode, DaemonResponse, DoctorCheck,
    DoctorResponse, EventsResponse, ExplainResponse, PolicyRule, PolicyShowResponse, PolicySource,
    SCHEMA_VERSION,
};

use crate::audit::AuditLog;
use crate::state::DaemonState;
use crate::worker::WorkerEndpoint;

/// Fatal server errors (setup); per-connection errors just close.
#[derive(Debug, thiserror::Error)]
pub enum IpcServerError {
    /// Binding the socket failed.
    #[error("cannot bind IPC socket {path}: {source}")]
    Bind {
        /// The socket path.
        path: PathBuf,
        /// The underlying I/O error.
        source: std::io::Error,
    },
}

/// Everything the handlers need.
pub struct IpcContext {
    /// Shared status snapshot.
    pub state: Arc<DaemonState>,
    /// Audit log for `events`.
    pub audit: Arc<AuditLog>,
    /// Worker endpoint for the doctor reachability check.
    pub worker: WorkerEndpoint,
    /// Loaded configuration.
    pub config: KomainuAvConfig,
    /// Filesystems and mounts the sensor marks (doctor display).
    pub coverage: crate::engine::SensorCoverage,
}

/// Serves requests until the listener fails fatally.
///
/// # Errors
///
/// Returns [`IpcServerError`] only from the bind step; the accept loop
/// itself runs until the process stops.
pub fn serve(context: IpcContext) -> Result<(), IpcServerError> {
    let path = context.config.daemon.ipc_socket.clone();
    if path.exists() {
        if std::fs::symlink_metadata(&path)
            .map(|m| m.file_type().is_socket())
            .unwrap_or(false)
        {
            std::fs::remove_file(&path).map_err(|source| IpcServerError::Bind {
                path: path.clone(),
                source,
            })?;
        } else {
            return Err(IpcServerError::Bind {
                path,
                source: std::io::Error::new(
                    std::io::ErrorKind::AlreadyExists,
                    "path exists and is not a socket",
                ),
            });
        }
    }
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).map_err(|source| IpcServerError::Bind {
            path: path.clone(),
            source,
        })?;
    }
    let listener =
        UnixListener::bind(&path).map_err(|source| IpcServerError::Bind { path, source })?;

    for connection in listener.incoming() {
        let Ok(mut stream) = connection else {
            continue;
        };
        if let Err(err) = handle(&mut stream, &context) {
            eprintln!("komainu-avd: ipc connection error: {err}");
        }
    }
    Ok(())
}

fn handle(stream: &mut UnixStream, context: &IpcContext) -> Result<(), String> {
    if let Ok((_pid, uid, _gid)) = crate::sys::peer_credentials(stream) {
        // Read-only queries are allowed for every local peer; the uid is
        // recorded for the audit trail in future admin commands.
        let _ = uid;
    }
    let request: ClientRequest =
        read_frame_as(stream).map_err(|err| format!("read request: {err}"))?;
    let response = match request.validate() {
        Err(err) => DaemonResponse::Error {
            schema_version: SCHEMA_VERSION,
            code: DaemonErrorCode::InvalidRequest,
            detail: err.to_string(),
        },
        Ok(()) => match &request {
            ClientRequest::Status => DaemonResponse::Status(context.state.status()),
            ClientRequest::Doctor => DaemonResponse::Doctor(doctor(context)),
            ClientRequest::Events { limit } => {
                let events = context.audit.newest(*limit as usize).unwrap_or_default();
                DaemonResponse::Events(EventsResponse {
                    schema_version: SCHEMA_VERSION,
                    events,
                })
            }
            ClientRequest::Explain { event_id } => {
                let event = context.audit.find(event_id).unwrap_or(None);
                DaemonResponse::Explain(ExplainResponse {
                    schema_version: SCHEMA_VERSION,
                    event,
                })
            }
            ClientRequest::PolicyShow => DaemonResponse::PolicyShow(policy_show(context)),
        },
    };
    frame::write_frame(stream, &response).map_err(|err| format!("write response: {err}"))?;
    let _ = stream.flush();
    Ok(())
}

/// Builds the `policy show` answer from the running daemon's own policy:
/// the rules are produced by evaluating the actual policy object, so the
/// answer can never drift from what the gate does.
fn policy_show(context: &IpcContext) -> PolicyShowResponse {
    let status = context.state.status();
    let mode = context.config.protection.mode;
    let profile = context.config.protection.profile;
    // Calibration arrives with the signed model manifest: the worker
    // reports it with every scanned verdict and the gate flips this state
    // (and rebuilds the policy) once a verified bundle is active.
    let calibrated = context.state.ml_ready();
    let policy = crate::build_policy(mode, profile, calibrated);
    let rules = Decision::ALL
        .iter()
        .map(|&decision| {
            let evidence = ScanEvidence {
                shadow: None,
                decision,
                direct_malicious_probability: None,
                unknown_score: None,
                neighbors: Vec::new(),
                degraded: false,
                reason_codes: Vec::new(),
            };
            let outcome = policy.decide(&evidence);
            PolicyRule {
                decision,
                action: outcome.action,
                reason_codes: outcome.reason_codes,
            }
        })
        .collect();
    PolicyShowResponse {
        schema_version: SCHEMA_VERSION,
        mode,
        profile,
        ml_blocking_permitted: mode.ml_blocking_permitted(calibrated),
        reference_epoch: status.reference_epoch,
        policy_epoch: status.policy_epoch,
        model_digest: status.model_digest,
        rules,
        source: PolicySource::Daemon,
    }
}

fn doctor(context: &IpcContext) -> DoctorResponse {
    let mut checks = Vec::new();

    // 1. Protection state itself.
    let (state, causes) = context.state.protection();
    checks.push(DoctorCheck {
        name: "protection".to_owned(),
        status: match state {
            komainu_av_core::ProtectionState::Protected => CheckStatus::Ok,
            komainu_av_core::ProtectionState::Attention => CheckStatus::Warn,
            komainu_av_core::ProtectionState::Unprotected => CheckStatus::Fail,
        },
        detail: if causes.is_empty() {
            "no degradation causes".to_owned()
        } else {
            causes
                .iter()
                .map(|cause| cause.to_string())
                .collect::<Vec<_>>()
                .join(", ")
        },
    });

    // 2. Kernel fanotify capability: probe by arming a throwaway group.
    let fanotify = match crate::sys::FanotifyGroup::arm(&[]) {
        Ok(_) => (
            CheckStatus::Ok,
            "fanotify permission groups available".to_owned(),
        ),
        Err(err) => {
            let detail = format!("fanotify init failed: {err}");
            if context.state.status().sensor_active {
                (CheckStatus::Warn, detail)
            } else {
                (CheckStatus::Fail, detail)
            }
        }
    };
    checks.push(DoctorCheck {
        name: "fanotify".to_owned(),
        status: fanotify.0,
        detail: fanotify.1,
    });

    // 3. Sensor marks.
    checks.push(doctor_sensor(
        &context.coverage,
        context.state.status().sensor_active,
    ));

    // 4. Scanner worker reachability.
    checks.push(DoctorCheck {
        name: "scanner-worker".to_owned(),
        status: if context.worker.reachable() {
            CheckStatus::Ok
        } else {
            CheckStatus::Fail
        },
        detail: format!("socket {}", context.worker.socket_path().display()),
    });

    // 5. Reference store and models directory.
    let store_path = context.config.storage.references_dir.join("references.db");
    checks.push(DoctorCheck {
        name: "reference-store".to_owned(),
        status: if store_path.exists() {
            CheckStatus::Ok
        } else {
            CheckStatus::Warn
        },
        detail: format!("{}", store_path.display()),
    });
    checks.push(DoctorCheck {
        name: "models-dir".to_owned(),
        ..doctor_models_dir(&context.config.storage.models_dir)
    });

    // 6. Disk space for the audit log and store.
    let disk = crate::sys::free_bytes(&context.config.storage.database)
        .map(|free| (free, None::<String>))
        .unwrap_or_else(|err| (0, Some(err.to_string())));
    checks.push(DoctorCheck {
        name: "disk".to_owned(),
        status: match disk.0 {
            free if free >= 512 * 1024 * 1024 => CheckStatus::Ok,
            free if free > 0 => CheckStatus::Warn,
            _ => CheckStatus::Fail,
        },
        detail: match disk.1 {
            Some(err) => format!("statfs failed: {err}"),
            None => format!("{} MiB free", disk.0 / (1024 * 1024)),
        },
    });

    // 7. Retro rescan of recently scanned files.
    checks.push(doctor_retro(
        &context.state.retro(),
        context.config.retro.enabled,
    ));

    DoctorResponse {
        schema_version: SCHEMA_VERSION,
        protection_state: state,
        checks,
    }
}

/// Sensor check: which filesystems the exec gate sees. An unmarked
/// filesystem is a coverage gap (`Warn`); an inactive sensor is `Fail`.
fn doctor_sensor(coverage: &crate::engine::SensorCoverage, active: bool) -> DoctorCheck {
    use crate::sys::MarkKind;
    let marks = coverage
        .marked
        .iter()
        .map(|m| {
            let kind = match m.kind {
                MarkKind::Filesystem => "filesystem",
                MarkKind::Mount => "mount only",
            };
            if m.fs_type.is_empty() {
                format!("{} ({kind})", m.path.display())
            } else {
                format!("{} ({}, {kind})", m.path.display(), m.fs_type)
            }
        })
        .collect::<Vec<_>>()
        .join(", ");
    let mut detail = format!("marks: {marks}");
    if !coverage.unmarked.is_empty() {
        detail.push_str("; NOT marked: ");
        detail.push_str(
            &coverage
                .unmarked
                .iter()
                .map(|(path, why)| format!("{} ({why})", path.display()))
                .collect::<Vec<_>>()
                .join(", "),
        );
    }
    let status = if !active {
        CheckStatus::Fail
    } else if coverage.unmarked.is_empty() {
        CheckStatus::Ok
    } else {
        CheckStatus::Warn
    };
    DoctorCheck {
        name: "sensor".to_owned(),
        status,
        detail,
    }
}

/// Retro rescan check: disabled is a valid choice (`Ok`), a failed pass or
/// journal write a warning until the next success.
fn doctor_retro(retro: &crate::state::RetroStatus, configured: bool) -> DoctorCheck {
    let name = "retro-rescan".to_owned();
    if !configured {
        return DoctorCheck {
            name,
            status: CheckStatus::Ok,
            detail: "disabled in configuration (retro.enabled = false)".to_owned(),
        };
    }
    let mut detail = format!("journal {} files", retro.journal_entries);
    if let Some(pass) = &retro.last_pass {
        detail.push_str("; last ");
        detail.push_str(pass);
    }
    if retro.dropped_observations > 0 {
        detail.push_str(&format!(
            "; {} scans not journaled (queue full)",
            retro.dropped_observations
        ));
    }
    match &retro.last_error {
        Some(err) => DoctorCheck {
            name,
            status: CheckStatus::Warn,
            detail: format!("{err}; {detail}"),
        },
        None if !retro.enabled => DoctorCheck {
            name,
            status: CheckStatus::Warn,
            detail: "configured but not running".to_owned(),
        },
        None => DoctorCheck {
            name,
            status: CheckStatus::Ok,
            detail,
        },
    }
}

/// Verifies the installed model bundle without linking the ML crate: the
/// daemon reads the manifest JSON generically and recomputes the payload
/// sha256 it pins (ADR-0001 keeps `komainu-avd` free of `komainu-av-ml`).
///
/// An empty directory is a warning, not a failure: the worker then runs
/// the Stage 1 baseline in audit-only mode. A corrupt bundle is a failure
/// because the worker refuses to start on one.
fn doctor_models_dir(models_dir: &std::path::Path) -> DoctorCheck {
    let (status, detail) = if !models_dir.exists() {
        (
            CheckStatus::Warn,
            format!(
                "{}: no model bundle installed; worker runs the audit-only baseline",
                models_dir.display()
            ),
        )
    } else {
        match verify_bundle_integrity(models_dir) {
            Ok(model_id) => (
                CheckStatus::Ok,
                format!("{}: {model_id}", models_dir.display()),
            ),
            Err(err) => (
                CheckStatus::Fail,
                format!("{}: {err}", models_dir.display()),
            ),
        }
    };
    DoctorCheck {
        name: "models-dir".to_owned(),
        status,
        detail,
    }
}

/// Manifest parse + payload digest check of the bundle in `models_dir`.
fn verify_bundle_integrity(models_dir: &std::path::Path) -> Result<String, String> {
    const MANIFEST_FILE: &str = "sylence_model_manifest.json";
    let manifest_path = models_dir.join(MANIFEST_FILE);
    let text = std::fs::read_to_string(&manifest_path)
        .map_err(|err| format!("manifest {}: {err}", manifest_path.display()))?;
    let manifest: serde_json::Value =
        serde_json::from_str(&text).map_err(|err| format!("manifest JSON: {err}"))?;
    let model_id = manifest
        .get("model_id")
        .and_then(|value| value.as_str())
        .unwrap_or("<unknown model_id>")
        .to_owned();
    let payload = manifest
        .get("payload")
        .ok_or("manifest has no payload block")?;
    let payload_path = payload
        .get("path")
        .and_then(|value| value.as_str())
        .ok_or("manifest payload has no path")?;
    // A single relative file name only; the ML loader enforces the same
    // shape, the daemon just refuses to chase anything else.
    if std::path::Path::new(payload_path).components().count() != 1 {
        return Err(format!(
            "payload path {payload_path:?} is not a single file name"
        ));
    }
    let pinned = payload
        .get("sha256")
        .and_then(|value| value.as_str())
        .ok_or("manifest payload has no sha256")?;
    let bytes = std::fs::read(models_dir.join(payload_path))
        .map_err(|err| format!("payload {payload_path}: {err}"))?;
    use sha2::Digest as _;
    let actual = format!("sha256:{:x}", sha2::Sha256::digest(&bytes));
    if actual != pinned {
        return Err(format!(
            "payload digest mismatch: manifest {pinned}, actual {actual}"
        ));
    }
    Ok(model_id)
}

/// Builds an IPC socket path for tests.
#[cfg(test)]
pub(crate) fn test_socket_path(name: &str) -> PathBuf {
    std::env::temp_dir().join(format!("sylence-ipc-{name}-{}.sock", std::process::id()))
}

/// Connects with a short retry window so tests do not race the server
/// thread's `bind`.
#[cfg(test)]
fn connect_with_retry(path: &std::path::Path) -> std::io::Result<UnixStream> {
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
    loop {
        match UnixStream::connect(path) {
            Ok(stream) => return Ok(stream),
            Err(_err) if std::time::Instant::now() < deadline => {
                std::thread::sleep(std::time::Duration::from_millis(20));
            }
            Err(err) => return Err(err),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use komainu_av_core::{ProtectionMode, SecurityProfile};
    use komainu_av_proto::ClientRequest;

    fn context() -> IpcContext {
        static CTX_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let seq = CTX_SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let dir =
            std::env::temp_dir().join(format!("sylence-ipc-ctx-{}-{seq}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create test ipc dir");
        let audit = AuditLog::open(&dir.join("events.jsonl")).expect("audit");
        IpcContext {
            state: Arc::new(DaemonState::new(
                ProtectionMode::Audit,
                SecurityProfile::Balanced,
            )),
            audit: Arc::new(audit),
            worker: WorkerEndpoint::new(
                dir.join("missing-worker.sock"),
                std::time::Duration::from_millis(200),
            ),
            config: KomainuAvConfig::default(),
            coverage: crate::engine::SensorCoverage::mounts(&[PathBuf::from("/")]),
        }
    }

    #[test]
    fn status_events_doctor_roundtrip_over_socket() {
        let socket = test_socket_path("roundtrip");
        let _ = std::fs::remove_file(&socket);
        let ctx = context();
        let socket_for_cleanup = socket.clone();
        let state = ctx.state.clone();
        let audit = ctx.audit.clone();
        audit
            .append(crate::audit::event(
                komainu_av_proto::AuditEventKind::DaemonStart,
            ))
            .expect("audit append");

        let listener_thread = std::thread::spawn(move || {
            let ctx = IpcContext {
                state,
                audit,
                worker: WorkerEndpoint::new(
                    PathBuf::from("/nonexistent"),
                    std::time::Duration::from_millis(100),
                ),
                config: KomainuAvConfig::default(),
                coverage: crate::engine::SensorCoverage::default(),
            };
            // Serve exactly three connections then stop.
            let listener = UnixListener::bind(&socket).expect("bind");
            for _ in 0..3 {
                let (mut stream, _) = listener.accept().expect("accept");
                handle(&mut stream, &ctx).expect("handle");
            }
        });

        for request in [
            ClientRequest::Status,
            ClientRequest::Doctor,
            ClientRequest::Events { limit: 10 },
        ] {
            let mut stream = connect_with_retry(&socket_for_cleanup).expect("connect");
            frame::write_frame(&mut stream, &request).expect("send");
            let response: DaemonResponse = read_frame_as(&mut stream).expect("read response");
            match (&request, &response) {
                (ClientRequest::Status, DaemonResponse::Status(_))
                | (ClientRequest::Doctor, DaemonResponse::Doctor(_))
                | (ClientRequest::Events { .. }, DaemonResponse::Events(_)) => {}
                other => panic!("mismatched response for {:?}: {:?}", other.0, other.1),
            }
        }
        listener_thread.join().expect("server thread");
        std::fs::remove_file(&socket_for_cleanup).ok();
    }

    #[test]
    fn bad_limit_is_rejected_with_error_response() {
        let socket = test_socket_path("badlimit");
        let _ = std::fs::remove_file(&socket);
        let ctx = context();
        let listener = UnixListener::bind(&socket).expect("bind");
        let server = std::thread::spawn(move || {
            let (mut stream, _) = listener.accept().expect("accept");
            handle(&mut stream, &ctx).expect("handle");
        });
        let mut stream = UnixStream::connect(&socket).expect("connect");
        frame::write_frame(&mut stream, &ClientRequest::Events { limit: 9999 }).expect("send");
        let response: DaemonResponse = read_frame_as(&mut stream).expect("read");
        match response {
            DaemonResponse::Error { code, .. } => {
                assert_eq!(code, DaemonErrorCode::InvalidRequest);
            }
            other => panic!("expected error response, got {other:?}"),
        }
        server.join().expect("server");
        std::fs::remove_file(&socket).ok();
    }

    #[test]
    fn explain_returns_the_event_with_evidence() {
        let ctx = context();
        // ev_000001: DaemonStart (context() opens a fresh log, so this is
        // the first event). Append an ExecScan with evidence next.
        let _ = ctx
            .audit
            .append(crate::audit::event(
                komainu_av_proto::AuditEventKind::DaemonStart,
            ))
            .expect("append daemon start");
        let mut scan = crate::audit::event(komainu_av_proto::AuditEventKind::ExecScan);
        scan.evidence = Some(komainu_av_core::ScanEvidence {
            shadow: None,
            decision: komainu_av_core::Decision::KnownVariant,
            direct_malicious_probability: None,
            unknown_score: Some(komainu_av_core::Score::new(0.9).expect("valid")),
            neighbors: Vec::new(),
            degraded: false,
            reason_codes: vec![komainu_av_core::ReasonCode::KnownFamilyMatch],
        });
        let event_id = ctx.audit.append(scan).expect("append exec scan");

        match handle_request(
            &ctx,
            ClientRequest::Explain {
                event_id: event_id.clone(),
            },
        ) {
            DaemonResponse::Explain(explain) => {
                let event = explain.event.expect("event exists");
                assert_eq!(event.event_id, event_id);
                assert_eq!(event.kind, komainu_av_proto::AuditEventKind::ExecScan);
                let evidence = event.evidence.expect("evidence attached");
                assert_eq!(evidence.decision, komainu_av_core::Decision::KnownVariant);
            }
            other => panic!("expected explain response, got {other:?}"),
        }

        match handle_request(
            &ctx,
            ClientRequest::Explain {
                event_id: "ev_999999".to_owned(),
            },
        ) {
            DaemonResponse::Explain(explain) => assert!(explain.event.is_none()),
            other => panic!("expected explain response, got {other:?}"),
        }
    }

    #[test]
    fn policy_show_reports_active_mode_and_rules() {
        let ctx = context();
        match handle_request(&ctx, ClientRequest::PolicyShow) {
            DaemonResponse::PolicyShow(policy) => {
                assert_eq!(policy.mode, ProtectionMode::Audit);
                assert_eq!(policy.profile, SecurityProfile::Balanced);
                // No calibrated manifest is loaded yet, so ML blocking is
                // off even in enforce; here the mode is audit anyway.
                assert!(!policy.ml_blocking_permitted);
                assert_eq!(policy.source, PolicySource::Daemon);
                assert_eq!(policy.rules.len(), komainu_av_core::Decision::ALL.len());
                // Audit mode never blocks: every rule must allow execution.
                for rule in &policy.rules {
                    assert!(
                        rule.action.allows_execution(),
                        "audit must allow {:?}, got {:?}",
                        rule.decision,
                        rule.action
                    );
                }
            }
            other => panic!("expected policy show response, got {other:?}"),
        }
    }

    /// Runs one request through the shared `handle` path over a
    /// socketpair: framing, validation and dispatch are exercised without
    /// a filesystem socket.
    fn handle_request(ctx: &IpcContext, request: ClientRequest) -> DaemonResponse {
        let (mut client, mut server) = UnixStream::pair().expect("socketpair");
        frame::write_frame(&mut client, &request).expect("send request");
        handle(&mut server, ctx).expect("handle");
        read_frame_as(&mut client).expect("read response")
    }

    #[test]
    fn policy_show_permits_ml_blocking_once_the_model_is_ready() {
        let mut ctx = context();
        ctx.config.protection.mode = ProtectionMode::Enforce;
        let state = Arc::new(DaemonState::new(
            ProtectionMode::Enforce,
            SecurityProfile::Balanced,
        ));
        ctx.state = state;

        // Baseline: no verified bundle → ML blocking stays off.
        match handle_request(&ctx, ClientRequest::PolicyShow) {
            DaemonResponse::PolicyShow(policy) => assert!(!policy.ml_blocking_permitted),
            other => panic!("expected policy show response, got {other:?}"),
        }

        // The worker reported a verified, calibrated bundle.
        ctx.state.set_ml_ready(true);
        match handle_request(&ctx, ClientRequest::PolicyShow) {
            DaemonResponse::PolicyShow(policy) => assert!(policy.ml_blocking_permitted),
            other => panic!("expected policy show response, got {other:?}"),
        }
    }

    #[test]
    fn doctor_retro_reports_disabled_running_and_failed() {
        use crate::state::RetroStatus;
        let off = doctor_retro(&RetroStatus::default(), false);
        assert_eq!(off.status, CheckStatus::Ok);
        assert!(off.detail.contains("disabled"));

        let not_running = doctor_retro(&RetroStatus::default(), true);
        assert_eq!(not_running.status, CheckStatus::Warn);

        let mut running = RetroStatus {
            enabled: true,
            journal_entries: 42,
            last_pass: Some("retro pass at reference epoch 3: 42 files checked".to_owned()),
            ..RetroStatus::default()
        };
        let ok = doctor_retro(&running, true);
        assert_eq!(ok.status, CheckStatus::Ok);
        assert!(ok.detail.contains("journal 42 files") && ok.detail.contains("epoch 3"));

        running.last_error = Some("retro pass stopped: worker down".to_owned());
        running.dropped_observations = 7;
        let warn = doctor_retro(&running, true);
        assert_eq!(warn.status, CheckStatus::Warn);
        assert!(warn.detail.contains("worker down") && warn.detail.contains("7 scans"));
    }

    #[test]
    fn doctor_models_dir_reports_missing_and_corrupt_bundles() {
        let dir =
            std::env::temp_dir().join(format!("sylence-doctor-models-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("dir");
        let models = dir.join("models");

        // Absent: warning, not failure (audit-only baseline).
        let check = doctor_models_dir(&models);
        assert_eq!(check.status, CheckStatus::Warn);
        assert!(check.detail.contains("audit-only"), "{}", check.detail);

        // The daemon never links the ML crate, so the fixture is a plain
        // copy of the exported bundle files (ADR-0001): the committed
        // production bundle, or the one `KOMAINU_AV_TEST_BUNDLE` names (the
        // switch of a checkout without the private training tree; the same
        // rule as `komainu_av_ml::testkit::template_bundle_dir`).
        let source = match std::env::var("KOMAINU_AV_TEST_BUNDLE") {
            Ok(dir) if !dir.trim().is_empty() => {
                let dir = std::path::PathBuf::from(dir.trim());
                if dir.is_absolute() {
                    dir
                } else {
                    std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                        .join("../..")
                        .join(dir)
                }
            }
            _ => std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../training/export"),
        };
        let install_fixture = |models: &std::path::Path| {
            std::fs::copy(
                source.join("sylence_model_manifest.json"),
                models.join("sylence_model_manifest.json"),
            )
            .expect("manifest copy");
            std::fs::copy(
                source.join("sylence_model_payload.bin"),
                models.join("sylence_model_payload.bin"),
            )
            .expect("payload copy");
        };

        // Corrupt payload: the digest pin must catch it.
        std::fs::create_dir_all(&models).expect("models dir");
        install_fixture(&models);
        let payload = models.join("sylence_model_payload.bin");
        let mut bytes = std::fs::read(&payload).expect("payload");
        bytes[0] ^= 0xFF;
        std::fs::write(&payload, bytes).expect("corrupt");
        let check = doctor_models_dir(&models);
        assert_eq!(check.status, CheckStatus::Fail);
        assert!(check.detail.contains("digest mismatch"), "{}", check.detail);

        // Intact: ok with the model id.
        install_fixture(&models);
        let manifest_raw =
            std::fs::read_to_string(models.join("sylence_model_manifest.json")).expect("manifest");
        let manifest_json: serde_json::Value =
            serde_json::from_str(&manifest_raw).expect("manifest json");
        let expected_model_id = manifest_json["model_id"]
            .as_str()
            .expect("manifest model_id string");
        let check = doctor_models_dir(&models);
        assert_eq!(check.status, CheckStatus::Ok);
        assert!(check.detail.contains(expected_model_id), "{}", check.detail);
    }

    #[test]
    fn doctor_sensor_reports_filesystem_marks_and_gaps() {
        use crate::engine::{MarkedTarget, SensorCoverage};
        use crate::sys::MarkKind;
        let mut coverage = SensorCoverage {
            marked: vec![
                MarkedTarget {
                    path: PathBuf::from("/"),
                    fs_type: "ext4".to_owned(),
                    kind: MarkKind::Filesystem,
                },
                MarkedTarget {
                    path: PathBuf::from("/dev/shm"),
                    fs_type: "tmpfs".to_owned(),
                    kind: MarkKind::Mount,
                },
            ],
            unmarked: Vec::new(),
        };
        let check = doctor_sensor(&coverage, true);
        assert_eq!(check.status, CheckStatus::Ok);
        assert!(
            check.detail.contains("/ (ext4, filesystem)"),
            "{}",
            check.detail
        );
        assert!(
            check.detail.contains("/dev/shm (tmpfs, mount only)"),
            "{}",
            check.detail
        );

        coverage
            .unmarked
            .push((PathBuf::from("/home"), "covered".to_owned()));
        let check = doctor_sensor(&coverage, true);
        assert_eq!(check.status, CheckStatus::Warn);
        assert!(
            check.detail.contains("NOT marked: /home (covered)"),
            "{}",
            check.detail
        );

        assert_eq!(doctor_sensor(&coverage, false).status, CheckStatus::Fail);
    }
}
