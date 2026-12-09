//! Phase 2 integration tests: the daemon gate with the real scanner worker
//! binary — degradation, recovery, cache behaviour and policy mapping
//! (spec §11: worker crash/restart, timeout, cache invalidation on epoch
//! change). Located in the `komainu-av-scanner` package for the
//! `CARGO_BIN_EXE_komainu-av-scanner` handle; everything on the daemon side is
//! the production `komainu-avd` code.

use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::sync::Arc;
use std::time::Duration;

use komainu_av_core::{KomainuAvConfig, ProtectionMode, ProtectionState, SecurityProfile};
use komainu_av_proto::AuditEventKind;
use komainu_avd::audit::AuditLog;
use komainu_avd::engine::{ExecEvent, MockExecEngine};
use komainu_avd::gate::Gate;
use komainu_avd::state::DaemonState;
use komainu_avd::worker::WorkerEndpoint;

struct WorkerProcess {
    child: Child,
    socket: PathBuf,
    dir: PathBuf,
}

impl WorkerProcess {
    fn spawn(name: &str, store: &std::path::Path) -> Self {
        let dir = std::env::temp_dir().join(format!("sylence-gate-{name}-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("dir");
        let socket = dir.join("scanner.sock");
        let _ = std::fs::remove_file(&socket);
        let child = Command::new(env!("CARGO_BIN_EXE_komainu-av-scanner"))
            .arg("--socket")
            .arg(&socket)
            .arg("--store")
            .arg(store)
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .expect("spawn scanner");
        let endpoint = WorkerEndpoint::new(socket.clone(), Duration::from_secs(5));
        let deadline = std::time::Instant::now() + Duration::from_secs(10);
        while !endpoint.reachable() {
            if std::time::Instant::now() > deadline {
                panic!("scanner did not start");
            }
            std::thread::sleep(Duration::from_millis(25));
        }
        Self { child, socket, dir }
    }

    fn endpoint(&self) -> WorkerEndpoint {
        WorkerEndpoint::new(self.socket.clone(), Duration::from_secs(3))
    }

    fn kill(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

impl Drop for WorkerProcess {
    fn drop(&mut self) {
        self.kill();
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

struct Harness {
    worker: WorkerProcess,
    state: Arc<DaemonState>,
    audit: Arc<AuditLog>,
    dir: PathBuf,
}

fn harness(name: &str, mode: ProtectionMode, profile: SecurityProfile) -> Harness {
    let dir = std::env::temp_dir().join(format!("sylence-h-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("dir");
    let store_path = dir.join("references.db");
    let store = komainu_av_store::ReferenceStore::open(&store_path).expect("store");
    drop(store);

    let worker = WorkerProcess::spawn(name, &store_path);
    let state = Arc::new(DaemonState::new(mode, profile));
    state.set_sensor_active(true);
    state.set_worker_healthy(true);
    let audit = Arc::new(AuditLog::open(&dir.join("events.jsonl")).expect("audit"));
    Harness {
        worker,
        state,
        audit,
        dir,
    }
}

impl Harness {
    #[allow(clippy::too_many_arguments)]
    fn gate(&self, events: Vec<ExecEvent>) -> (Gate, std::sync::mpsc::Receiver<(i32, bool)>) {
        let (engine, answers) = MockExecEngine::new(events);
        let policy = komainu_avd::build_policy(
            self.state_mode(),
            self.state_profile(),
            false, // uncalibrated Phase 2 baseline (spec §5)
        );
        let gate = Gate::new(
            Box::new(engine),
            self.worker.endpoint(),
            self.audit.clone(),
            self.state.clone(),
            policy,
            self.state_mode(),
            self.state_profile(),
            64,
            4_000,
            64 * 1024 * 1024,
            Some(&self.dir.join("references.db")),
            self.dir.join("quarantine"),
        );
        (gate, answers)
    }

    fn state_mode(&self) -> ProtectionMode {
        self.state.status().mode
    }

    fn state_profile(&self) -> SecurityProfile {
        self.state.status().profile
    }

    fn event_for(path: &std::path::Path) -> ExecEvent {
        let file = std::fs::File::open(path).expect("open");
        ExecEvent {
            pid: 42,
            fd: Some(file.into()),
        }
    }

    fn events_of_kind(&self, kind: AuditEventKind) -> usize {
        self.audit
            .newest(1000)
            .expect("audit read")
            .iter()
            .filter(|event| event.kind == kind)
            .count()
    }
}

fn fixture(name: &str, contents: &[u8]) -> PathBuf {
    let path = std::env::temp_dir().join(format!("sylence-gfix-{name}-{}", std::process::id()));
    std::fs::write(&path, contents).expect("write");
    path
}

#[test]
fn audit_mode_allows_unknown_exec_and_records_it() {
    let harness = harness(
        "audit-allow",
        ProtectionMode::Audit,
        SecurityProfile::Balanced,
    );
    let binary = fixture("audit-allow", b"an unknown but harmless test object");
    let (mut gate, answers) = harness.gate(vec![Harness::event_for(&binary)]);

    assert!(gate.run_once().expect("gate step"), "one event processed");
    let (fd, allow) = answers
        .recv_timeout(Duration::from_secs(5))
        .expect("answer");
    assert!(fd >= 0);
    assert!(allow, "audit mode must allow UNKNOWN");
    assert_eq!(
        harness.state.protection().0,
        ProtectionState::Protected,
        "a healthy pipeline stays protected"
    );
    assert_eq!(harness.events_of_kind(AuditEventKind::ExecScan), 1);
}

#[test]
fn second_scan_of_same_content_is_served_from_cache() {
    let harness = harness("cache", ProtectionMode::Audit, SecurityProfile::Balanced);
    let binary = fixture("cache", b"cacheable content hashed twice");
    let (mut gate, answers) = harness.gate(vec![
        Harness::event_for(&binary),
        Harness::event_for(&binary),
    ]);

    assert!(gate.run_once().expect("first"));
    let first = answers.recv_timeout(Duration::from_secs(5)).expect("a1");
    assert!(first.1);

    assert!(gate.run_once().expect("second"));
    let second = answers.recv_timeout(Duration::from_secs(5)).expect("a2");
    assert!(second.1);

    let events = harness.audit.newest(10).expect("audit");
    let scans: Vec<_> = events
        .iter()
        .filter(|event| event.kind == AuditEventKind::ExecScan)
        .collect();
    assert_eq!(scans.len(), 2);
    assert!(!scans[1].cached, "first scan computes");
    assert!(scans[0].cached, "second scan is a cache hit");
    assert!(!gate.cache().is_empty());
}

#[test]
fn worker_crash_degrades_to_unprotected_and_recovery_restores() {
    let mut harness = harness("crash", ProtectionMode::Audit, SecurityProfile::Balanced);
    let binary = fixture("crash", b"object scanned across a worker crash");

    // First: healthy scan → PROTECTED.
    let (mut gate, answers) = harness.gate(vec![Harness::event_for(&binary)]);
    assert!(gate.run_once().expect("healthy step"));
    assert!(answers.recv_timeout(Duration::from_secs(5)).expect("a1").1);
    assert_eq!(harness.state.protection().0, ProtectionState::Protected);

    // Kill the worker; the next event must degrade visibly (UNPROTECTED),
    // record WorkerLost and — in audit mode — still allow with an audit
    // record (spec §5 error row).
    harness.worker.kill();
    let socket = harness.worker.socket.clone();
    let (mut gate2, answers2) = harness.gate(vec![Harness::event_for(&binary)]);
    // Wait until the old socket is really gone (worker may need a beat).
    let deadline = std::time::Instant::now() + Duration::from_secs(5);
    while WorkerEndpoint::new(socket.clone(), Duration::from_secs(1)).reachable()
        && std::time::Instant::now() < deadline
    {
        std::thread::sleep(Duration::from_millis(25));
    }
    assert!(gate2.run_once().expect("degraded step"));
    let degraded = answers2.recv_timeout(Duration::from_secs(5)).expect("a2");
    assert!(degraded.1, "audit mode allows with an audit record");
    assert_eq!(
        harness.state.protection().0,
        ProtectionState::Unprotected,
        "worker loss must be visible, never silent"
    );
    assert!(harness.events_of_kind(AuditEventKind::WorkerLost) >= 1);

    // Restart the worker; the next scan recovers. The replacement spawns
    // into its own directory so dropping the old handle cannot unlink the
    // new socket directory.
    let store = harness.dir.join("references.db");
    let old = std::mem::replace(
        &mut harness.worker,
        WorkerProcess::spawn("crash-restart", &store),
    );
    drop(old);
    let (mut gate3, answers3) = harness.gate(vec![Harness::event_for(&binary)]);
    assert!(gate3.run_once().expect("recovered step"));
    assert!(answers3.recv_timeout(Duration::from_secs(5)).expect("a3").1);
    assert_eq!(
        harness.state.protection().0,
        ProtectionState::Protected,
        "recovery restores protection only through a successful scan"
    );
}

#[test]
fn enforce_mode_fails_closed_when_worker_is_down() {
    let mut harness = harness(
        "enforce-closed",
        ProtectionMode::Enforce,
        SecurityProfile::Balanced,
    );
    let binary = fixture("enforce-closed", b"object held while the worker is down");
    harness.worker.kill();
    let socket = harness.worker.socket.clone();
    let deadline = std::time::Instant::now() + Duration::from_secs(5);
    while WorkerEndpoint::new(socket.clone(), Duration::from_secs(1)).reachable()
        && std::time::Instant::now() < deadline
    {
        std::thread::sleep(Duration::from_millis(25));
    }

    let (mut gate, answers) = harness.gate(vec![Harness::event_for(&binary)]);
    assert!(gate.run_once().expect("degraded step"));
    let answer = answers
        .recv_timeout(Duration::from_secs(5))
        .expect("answer");
    assert!(
        !answer.1,
        "enforce with degraded evidence must hold the object (FAN_DENY)"
    );
    assert_eq!(harness.state.protection().0, ProtectionState::Unprotected);
}

#[test]
fn high_security_denies_when_worker_is_down() {
    let mut harness = harness(
        "highsec",
        ProtectionMode::Audit,
        SecurityProfile::HighSecurity,
    );
    let binary = fixture("highsec", b"object denied under high security");
    harness.worker.kill();
    let socket = harness.worker.socket.clone();
    let deadline = std::time::Instant::now() + Duration::from_secs(5);
    while WorkerEndpoint::new(socket.clone(), Duration::from_secs(1)).reachable()
        && std::time::Instant::now() < deadline
    {
        std::thread::sleep(Duration::from_millis(25));
    }

    let (mut gate, answers) = harness.gate(vec![Harness::event_for(&binary)]);
    assert!(gate.run_once().expect("degraded step"));
    let answer = answers
        .recv_timeout(Duration::from_secs(5))
        .expect("answer");
    assert!(!answer.1, "high-security is fail-closed");
}

#[test]
fn queue_overflow_degrades_to_attention_with_audit() {
    let harness = harness("overflow", ProtectionMode::Audit, SecurityProfile::Balanced);
    let (mut gate, _answers) = harness.gate(vec![ExecEvent { pid: 0, fd: None }]);

    assert!(gate.run_once().expect("overflow step"));
    assert_eq!(
        harness.state.protection().0,
        ProtectionState::Attention,
        "sensor overflow is an attention cause while the gate keeps running"
    );
    assert_eq!(harness.events_of_kind(AuditEventKind::QueueOverflow), 1);
}

#[test]
fn reference_import_invalidates_cache_via_epoch() {
    let harness = harness("epoch", ProtectionMode::Audit, SecurityProfile::Balanced);
    let binary = fixture(
        "epoch",
        b"content whose verdict must follow the index epoch",
    );
    let store_path = harness.dir.join("references.db");

    // Scan 1: epoch 0, computed.
    let (mut gate, answers) = harness.gate(vec![
        Harness::event_for(&binary),
        Harness::event_for(&binary),
        Harness::event_for(&binary),
    ]);
    assert!(gate.run_once().expect("s1"));
    assert!(answers.recv_timeout(Duration::from_secs(5)).expect("a1").1);
    assert_eq!(harness.state.status().reference_epoch, 0);

    // Import a reference → store epoch moves to 1.
    let digest = komainu_av_digest::Digest::new(3, "abcdefgh", "ijklmnop").expect("digest");
    let manifest = komainu_av_store::ReferenceManifest::from_json_str(&format!(
        r#"{{
            "manifest_version": 1,
            "source": "it",
            "created_at": 0,
            "references": [
                {{
                    "reference_id": "it-ref-1",
                    "ssdeep_digest": "{digest}",
                    "label": "malicious",
                    "family_or_project": "ItFam"
                }}
            ]
        }}"#
    ))
    .expect("manifest");
    let mut store = komainu_av_store::ReferenceStore::open(&store_path).expect("open");
    store.import_manifest(&manifest).expect("import");
    drop(store);

    // Scan 2: worker refreshes to epoch 1 — the old cache entry cannot be
    // reused, so this scan is computed again against the new epoch.
    assert!(gate.run_once().expect("s2"));
    assert!(answers.recv_timeout(Duration::from_secs(5)).expect("a2").1);
    assert_eq!(harness.state.status().reference_epoch, 1);

    // Scan 3: now the epoch-1 verdict is cached.
    assert!(gate.run_once().expect("s3"));
    assert!(answers.recv_timeout(Duration::from_secs(5)).expect("a3").1);

    let events = harness.audit.newest(10).expect("audit");
    let scans: Vec<_> = events
        .iter()
        .filter(|event| event.kind == AuditEventKind::ExecScan)
        .collect();
    assert_eq!(scans.len(), 3);
    assert!(!scans[2].cached, "epoch change forces a recompute");
    assert!(scans[0].cached, "same epoch serves from cache");
    let _ = KomainuAvConfig::default();
}
