//! Retro rescan end to end: the production gate and retro thread code of
//! `komainu-avd` against the real scanner worker binary. A file scanned as
//! `UNKNOWN` becomes a `retro_detection` once its malware reference is
//! imported, the alarm is withdrawn (`retro_cleared`) after the reference
//! is revoked, and an unchanged store triggers no pass.

use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::Arc;
use std::time::Duration;

use komainu_av_core::{Decision, ProtectionMode, RetroConfig, SecurityProfile};
use komainu_av_proto::{AuditEvent, AuditEventKind};
use komainu_av_store::seen::SeenJournal;
use komainu_avd::audit::AuditLog;
use komainu_avd::engine::{ExecEvent, MockExecEngine};
use komainu_avd::gate::Gate;
use komainu_avd::retro::{self, RetroScanner};
use komainu_avd::state::DaemonState;
use komainu_avd::worker::WorkerEndpoint;

struct Worker {
    child: Child,
    socket: PathBuf,
}

impl Worker {
    fn spawn(dir: &Path, store: &Path) -> Self {
        let socket = dir.join("scanner.sock");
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
            assert!(
                std::time::Instant::now() < deadline,
                "scanner did not start"
            );
            std::thread::sleep(Duration::from_millis(25));
        }
        Self { child, socket }
    }

    fn endpoint(&self) -> WorkerEndpoint {
        WorkerEndpoint::new(self.socket.clone(), Duration::from_secs(5))
    }
}

impl Drop for Worker {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

/// Deterministic pseudo-random content: long enough for a full ssdeep digest.
fn content(seed: u64) -> Vec<u8> {
    let mut x = seed;
    (0..96 * 1024)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x >> 24) as u8
        })
        .collect()
}

fn import(store: &Path, id: &str, digest: &str) {
    let manifest = komainu_av_store::ReferenceManifest::from_json_str(&format!(
        r#"{{"manifest_version":1,"source":"it","created_at":0,"references":[
            {{"reference_id":"{id}","ssdeep_digest":"{digest}","label":"malicious","family_or_project":"RetroFam"}}]}}"#
    ))
    .expect("manifest");
    komainu_av_store::ReferenceStore::open(store)
        .expect("store")
        .import_manifest(&manifest)
        .expect("import");
}

fn events(audit: &AuditLog, kind: AuditEventKind) -> Vec<AuditEvent> {
    audit
        .newest(1000)
        .expect("audit")
        .into_iter()
        .filter(|e| e.kind == kind)
        .collect()
}

#[test]
fn retro_rescan_detects_after_import_and_clears_after_revocation() {
    let dir = std::env::temp_dir().join(format!("sylence-retro-it-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("dir");
    let store_path = dir.join("references.db");
    drop(komainu_av_store::ReferenceStore::open(&store_path).expect("store"));
    let worker = Worker::spawn(&dir, &store_path);

    let state = Arc::new(DaemonState::new(
        ProtectionMode::Audit,
        SecurityProfile::Balanced,
    ));
    state.set_sensor_active(true);
    state.set_worker_healthy(true);
    let audit = Arc::new(AuditLog::open(&dir.join("events.jsonl")).expect("audit"));

    let binary = dir.join("tool");
    let bytes = content(7);
    std::fs::write(&binary, &bytes).expect("write");
    let digest = komainu_av_digest::hash_bytes(&bytes)
        .expect("digest")
        .to_string();
    let unrelated = dir.join("other");
    std::fs::write(&unrelated, content(99)).expect("write");

    // Two executions at epoch 0: nothing is known, both run as UNKNOWN.
    let open = |p: &Path| ExecEvent {
        pid: 1,
        fd: Some(std::fs::File::open(p).expect("open").into()),
    };
    let (engine, answers) = MockExecEngine::new(vec![open(&binary), open(&unrelated)]);
    let mut gate = Gate::new(
        Box::new(engine),
        worker.endpoint(),
        audit.clone(),
        state.clone(),
        komainu_avd::build_policy(ProtectionMode::Audit, SecurityProfile::Balanced, false),
        ProtectionMode::Audit,
        SecurityProfile::Balanced,
        64,
        4_000,
        64 * 1024 * 1024,
        Some(&store_path),
        dir.join("quarantine"),
    );
    let (sink, rx) = retro::channel(state.clone());
    gate.set_retro(Some(sink));
    let config = RetroConfig {
        batch_pause_ms: 0,
        ..RetroConfig::default()
    };
    let mut retro = RetroScanner::with_journal(
        config,
        SeenJournal::open_in_memory().expect("journal"),
        store_path.clone(),
        rx,
        worker.endpoint(),
        audit.clone(),
        state.clone(),
    )
    .expect("retro");
    for _ in 0..2 {
        assert!(gate.run_once().expect("scan"));
        assert!(
            answers
                .recv_timeout(Duration::from_secs(5))
                .expect("answer")
                .1
        );
    }
    let scans = events(&audit, AuditEventKind::ExecScan);
    assert!(scans.iter().all(|e| e.decision == Some(Decision::Unknown)));

    // First check: both files are journaled at the current epoch, nothing
    // is due and nothing is reported.
    let now = komainu_av_core_now();
    let first = retro.tick(now).expect("first pass runs");
    assert_eq!((first.checked, first.detections), (0, 0));
    assert!(events(&audit, AuditEventKind::RetroPass).is_empty());
    assert_eq!(state.retro().journal_entries, 2);

    // The malware reference arrives: the file that already ran alarms.
    import(&store_path, "ref-1", &digest);
    let second = retro.tick(now).expect("pass after import");
    assert_eq!(
        (
            second.epoch,
            second.checked,
            second.detections,
            second.cleared
        ),
        (1, 2, 1, 0)
    );
    let found = events(&audit, AuditEventKind::RetroDetection);
    assert_eq!(found.len(), 1);
    assert_eq!(found[0].path.as_deref(), binary.to_str());
    assert_eq!(found[0].decision, Some(Decision::KnownVariant));
    assert!(
        found[0].policy_action.is_none(),
        "a retro alarm acts on nothing"
    );
    assert!(found[0]
        .sha256
        .as_deref()
        .is_some_and(|s| s.starts_with("sha256:")));
    let neighbors = &found[0].evidence.as_ref().expect("evidence").neighbors;
    assert_eq!(neighbors[0].reference_id, "ref-1");
    assert_eq!(events(&audit, AuditEventKind::RetroPass).len(), 1);

    // Same epoch and model: no pass at all.
    assert!(retro.tick(now).is_none());

    // The reference is revoked: the alarm is withdrawn.
    let mut store = komainu_av_store::ReferenceStore::open(&store_path).expect("store");
    store.revoke("ref-1", 1).expect("revoke");
    drop(store);
    let third = retro.tick(now).expect("pass after revocation");
    assert_eq!((third.epoch, third.detections, third.cleared), (2, 0, 1));
    let cleared = events(&audit, AuditEventKind::RetroCleared);
    assert_eq!(cleared.len(), 1);
    assert_eq!(cleared[0].path.as_deref(), binary.to_str());
    assert_eq!(cleared[0].decision, Some(Decision::Unknown));

    // Files last seen before the retention window are dropped, not checked.
    import(&store_path, "ref-2", &digest);
    let later = now + 31 * 86_400_000;
    let fourth = retro.tick(later).expect("pass after the window");
    assert_eq!((fourth.checked, fourth.pruned), (0, 2));
    assert_eq!(state.retro().journal_entries, 0);
    assert!(state.retro().last_error.is_none());

    drop(gate);
    drop(worker);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn retro_pass_failure_is_recorded_once_and_retried() {
    let dir = std::env::temp_dir().join(format!("sylence-retro-down-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("dir");
    let store_path = dir.join("references.db");
    drop(komainu_av_store::ReferenceStore::open(&store_path).expect("store"));
    let state = Arc::new(DaemonState::new(
        ProtectionMode::Audit,
        SecurityProfile::Balanced,
    ));
    let audit = Arc::new(AuditLog::open(&dir.join("events.jsonl")).expect("audit"));
    let (sink, rx) = retro::channel(state.clone());
    let mut retro = RetroScanner::with_journal(
        RetroConfig::default(),
        SeenJournal::open_in_memory().expect("journal"),
        store_path.clone(),
        rx,
        // Nobody listens here: every batch fails to connect.
        WorkerEndpoint::new(dir.join("absent.sock"), Duration::from_millis(200)),
        audit.clone(),
        state.clone(),
    )
    .expect("retro");
    sink.observe(retro::Observation::Scanned(
        komainu_av_store::seen::SeenScan {
            sha256: format!("sha256:{}", "ab".repeat(32)),
            ssdeep: "96:abcdefghijklmnop:abcdefgh".to_owned(),
            path: Some("/usr/bin/x".to_owned()),
            seen_at_ms: komainu_av_core_now(),
            decision: Decision::Unknown,
            index_epoch: 0,
            model_digest: format!("sha256:{}", "cd".repeat(32)),
            store_score: None,
        },
    ));
    import(&store_path, "ref-1", "96:abcdefghijklmnop:abcdefgh");

    let now = komainu_av_core_now();
    assert!(retro.tick(now).is_none(), "the pass stops");
    assert!(retro.tick(now).is_none(), "and is retried");
    let passes = events(&audit, AuditEventKind::RetroPass);
    assert_eq!(passes.len(), 1, "one record per distinct failure");
    assert!(passes[0]
        .detail
        .as_deref()
        .is_some_and(|d| d.contains("retrying")));
    assert!(state.retro().last_error.is_some());
    let _ = std::fs::remove_dir_all(&dir);
}

fn komainu_av_core_now() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .expect("clock")
        .as_millis() as i64
}
