//! # komainu-avd
//!
//! The privileged pre-execution daemon of Phase 2 (spec §4, ADR-0001).
//! It owns the fanotify permission group, the content cache, the policy
//! decision, the audit log and the client IPC — and **nothing else**: no
//! ssdeep, no parsing of file content, no ML (the dependency boundary is
//! enforced by only linking `komainu-av-core` and `komainu-av-proto`).
//!
//! Modules:
//!
//! - [`sys`]: isolated `unsafe` syscalls (`fanotify`, `SCM_RIGHTS`),
//! - [`engine`]: [`ExecEngine`] trait, fanotify implementation and the
//!   clearly marked test-only mock,
//! - [`gate`]: the pre-execution decision flow and degradation handling,
//! - [`mounts`]: which filesystems the sensor marks (`/proc/self/mountinfo`),
//! - [`worker`]: client of the scanner worker,
//! - [`cache`]: bounded content-addressed verdict cache,
//! - [`audit`]: append-only JSONL event log,
//! - [`state`]: shared status snapshot,
//! - [`ipc`]: read-only local IPC server for `komainu-av status/doctor/events`,
//! - [`retro`]: retro rescan of recently scanned files after a reference
//!   store update (journal in `storage.database`, digests re-classified by
//!   the worker).

pub mod audit;
pub mod cache;
pub mod engine;
pub mod gate;
pub mod ipc;
pub mod mounts;
pub mod retro;
pub mod state;
pub mod sys;
pub mod worker;

use std::sync::Arc;

use komainu_av_core::{
    BalancedPolicy, HighSecurityPolicy, KomainuAvConfig, Policy, ProtectionMode, SecurityProfile,
};

/// Assembles the policy implementation for the configured mode/profile.
/// `model_calibrated` stays `false` until the signed Phase 3 model
/// manifest provides calibration (spec §5: no ML blocking without it).
pub fn build_policy(
    mode: ProtectionMode,
    profile: SecurityProfile,
    model_calibrated: bool,
) -> Box<dyn Policy> {
    match profile {
        SecurityProfile::Balanced => Box::new(BalancedPolicy::new(mode, model_calibrated)),
        SecurityProfile::HighSecurity => Box::new(HighSecurityPolicy::new(model_calibrated)),
    }
}

/// Runs the daemon: arms the sensor, starts the IPC server and consumes
/// events until the engine fails fatally.
///
/// # Errors
///
/// Returns a human-readable error string for setup failures (socket bind,
/// audit open); the gate loop returns engine failures.
pub fn run(
    config: KomainuAvConfig,
    engine: Box<dyn engine::ExecEngine>,
    coverage: engine::SensorCoverage,
) -> Result<(), String> {
    let audit =
        Arc::new(audit::AuditLog::open(&config.storage.events_log).map_err(|e| e.to_string())?);
    let state = Arc::new(state::DaemonState::new(
        config.protection.mode,
        config.protection.profile,
    ));
    let worker = worker::WorkerEndpoint::new(
        config.scanner.socket_path.clone(),
        std::time::Duration::from_millis(config.daemon.request_timeout_ms),
    );

    let _ = audit.append({
        let mut e = audit::event(komainu_av_proto::AuditEventKind::DaemonStart);
        e.detail = Some(format!(
            "komainu-avd {} starting in {} / {}",
            env!("CARGO_PKG_VERSION"),
            config.protection.mode,
            config.protection.profile
        ));
        e
    });

    // IPC server in its own thread; the gate owns the main thread.
    let ipc_context = ipc::IpcContext {
        state: state.clone(),
        audit: audit.clone(),
        worker: worker.clone(),
        config: config.clone(),
        coverage,
    };
    std::thread::Builder::new()
        .name("komainu-avd-ipc".to_owned())
        .spawn(move || {
            if let Err(err) = ipc::serve(ipc_context) {
                eprintln!("komainu-avd: ipc server failed: {err}");
            }
        })
        .map_err(|err| format!("spawn ipc thread: {err}"))?;

    state.set_sensor_active(true);

    let retro_sink = start_retro(&config, &worker, &audit, &state);

    let shared_state = state.clone();
    let mut gate = gate::Gate::new(
        engine,
        worker,
        audit,
        shared_state,
        build_policy(config.protection.mode, config.protection.profile, false),
        config.protection.mode,
        config.protection.profile,
        config.daemon.cache_max_entries,
        config.scanner.deadline_ms,
        config.scanner.max_snapshot_bytes,
        Some(&config.storage.references_dir.join("references.db")),
        config.storage.quarantine_dir.clone(),
    );
    gate.set_retro(retro_sink);
    gate.set_cached_audit_coalesce(Some(std::time::Duration::from_secs(60)));
    gate.enable_concurrent_pool(
        std::thread::available_parallelism()
            .map(|n| n.get().clamp(2, 4))
            .unwrap_or(2),
    );

    loop {
        match gate.run_once() {
            Ok(true) => continue,
            Ok(false) => return Ok(()), // engine exhausted (tests)
            Err(err) => {
                state.set_sensor_active(false);
                return Err(err.to_string());
            }
        }
    }
}

/// Starts the retro rescan thread when enabled. A journal that cannot be
/// opened leaves the daemon protecting without retro coverage, recorded in
/// the audit log and in `komainu-av doctor`.
fn start_retro(
    config: &KomainuAvConfig,
    worker: &worker::WorkerEndpoint,
    audit: &Arc<audit::AuditLog>,
    state: &Arc<state::DaemonState>,
) -> Option<retro::RetroSink> {
    if !config.retro.enabled {
        return None;
    }
    let (sink, rx) = retro::channel(state.clone());
    let scanner = retro::RetroScanner::new(
        config.retro.clone(),
        &config.storage.database,
        config.storage.references_dir.join("references.db"),
        rx,
        worker.clone(),
        audit.clone(),
        state.clone(),
    );
    let failure = match scanner {
        Ok(scanner) => match std::thread::Builder::new()
            .name("komainu-avd-retro".to_owned())
            .spawn(move || scanner.run())
        {
            Ok(_) => return Some(sink),
            Err(err) => format!("spawn retro thread: {err}"),
        },
        Err(err) => err,
    };
    let detail = format!("retro rescan unavailable: {failure}");
    state.update_retro(|r| r.last_error = Some(detail.clone()));
    let _ = audit.append({
        let mut e = audit::event(komainu_av_proto::AuditEventKind::RetroPass);
        e.detail = Some(detail);
        e
    });
    None
}
