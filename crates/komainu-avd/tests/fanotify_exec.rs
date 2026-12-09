//! Real fanotify integration test — requires `CAP_SYS_ADMIN`.
//!
//! Run explicitly (spec §11: fanotify tests only in an environment with
//! the required privileges):
//!
//! ```text
//! sudo cargo test -p komainu-avd --test fanotify_exec -- --ignored --nocapture
//! ```
//!
//! or in the prepared VM/container test infrastructure documented in
//! `docs/testing-strategy.md`.

use std::process::Command;

#[test]
#[ignore = "requires CAP_SYS_ADMIN in VM/container test infrastructure"]
fn fanotify_exec_permission_gate_blocks_test_policy() {
    use komainu_avd::engine::FanotifyEngine;
    use komainu_avd::gate::Gate;
    use komainu_avd::state::DaemonState;
    use komainu_avd::worker::WorkerEndpoint;

    let dir = std::env::temp_dir().join(format!("sylence-fan-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("dir");
    let marks = [dir.as_path()];

    // A store without references: every verdict is UNKNOWN.
    let store_path = dir.join("references.db");
    drop(komainu_av_store::ReferenceStore::open(&store_path).expect("create store"));

    // Worker under test on a private socket; the gate uses audit mode.
    let socket = dir.join("scanner.sock");
    // The scanner binary is built next to this one in the same target dir.
    let scanner_bin = std::path::PathBuf::from(env!("CARGO_BIN_EXE_komainu-avd"))
        .with_file_name("komainu-av-scanner");
    let mut worker = Command::new(scanner_bin)
        .arg("--socket")
        .arg(&socket)
        .arg("--store")
        .arg(&store_path)
        .spawn()
        .expect("spawn scanner");
    let endpoint = WorkerEndpoint::new(socket, std::time::Duration::from_secs(5));
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
    while !endpoint.reachable() && std::time::Instant::now() < deadline {
        std::thread::sleep(std::time::Duration::from_millis(25));
    }
    assert!(endpoint.reachable(), "scanner worker must be reachable");

    let engine = FanotifyEngine::arm(&marks).expect("arm fanotify (needs CAP_SYS_ADMIN)");
    let state = std::sync::Arc::new(DaemonState::new(
        komainu_av_core::ProtectionMode::Audit,
        komainu_av_core::SecurityProfile::Balanced,
    ));
    state.set_sensor_active(true);
    let audit = std::sync::Arc::new(
        komainu_avd::audit::AuditLog::open(&dir.join("events.jsonl")).expect("audit"),
    );
    let mut gate = Gate::new(
        Box::new(engine),
        endpoint,
        audit,
        state,
        komainu_avd::build_policy(
            komainu_av_core::ProtectionMode::Audit,
            komainu_av_core::SecurityProfile::Balanced,
            false,
        ),
        komainu_av_core::ProtectionMode::Audit,
        komainu_av_core::SecurityProfile::Balanced,
        64,
        4_000,
        64 * 1024 * 1024,
        Some(&store_path),
        dir.join("quarantine"),
    );

    // Exec a harmless fixture inside the marked directory from a child
    // process; the gate must answer the permission event (audit mode:
    // allow + audit record). The fixture is a real copy of /bin/true —
    // never executed by this test process itself.
    let fixture = dir.join("fixture.bin");
    std::fs::copy("/bin/true", &fixture).expect("copy /bin/true");

    let mut exec_child = Command::new(&fixture).spawn().expect("spawn fixture exec");
    let handled = gate.run_once().expect("gate handled one event");
    assert!(handled, "one exec permission event must arrive");
    let status = exec_child.wait().expect("fixture finished");
    assert!(status.success(), "audit mode allows the exec");

    let _ = worker.kill();
    let _ = worker.wait();
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
#[ignore = "requires CAP_SYS_ADMIN in VM/container test infrastructure"]
fn fanotify_concurrent_execs_all_complete_without_hanging() {
    use komainu_avd::engine::FanotifyEngine;
    use komainu_avd::gate::Gate;
    use komainu_avd::state::DaemonState;
    use komainu_avd::worker::WorkerEndpoint;

    let dir = std::env::temp_dir().join(format!("sylence-fan-conc-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("dir");
    let marks = [dir.as_path()];

    let store_path = dir.join("references.db");
    drop(komainu_av_store::ReferenceStore::open(&store_path).expect("create store"));

    let socket = dir.join("scanner.sock");
    let scanner_bin = std::path::PathBuf::from(env!("CARGO_BIN_EXE_komainu-avd"))
        .with_file_name("komainu-av-scanner");
    let mut worker = Command::new(scanner_bin)
        .arg("--socket")
        .arg(&socket)
        .arg("--store")
        .arg(&store_path)
        .spawn()
        .expect("spawn scanner");
    let endpoint = WorkerEndpoint::new(socket, std::time::Duration::from_secs(5));
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
    while !endpoint.reachable() && std::time::Instant::now() < deadline {
        std::thread::sleep(std::time::Duration::from_millis(25));
    }
    assert!(endpoint.reachable(), "scanner worker must be reachable");

    let engine = FanotifyEngine::arm(&marks).expect("arm fanotify (needs CAP_SYS_ADMIN)");
    let state = std::sync::Arc::new(DaemonState::new(
        komainu_av_core::ProtectionMode::Audit,
        komainu_av_core::SecurityProfile::Balanced,
    ));
    state.set_sensor_active(true);
    let audit = std::sync::Arc::new(
        komainu_avd::audit::AuditLog::open(&dir.join("events.jsonl")).expect("audit"),
    );
    let mut gate = Gate::new(
        Box::new(engine),
        endpoint,
        audit,
        state,
        komainu_avd::build_policy(
            komainu_av_core::ProtectionMode::Audit,
            komainu_av_core::SecurityProfile::Balanced,
            false,
        ),
        komainu_av_core::ProtectionMode::Audit,
        komainu_av_core::SecurityProfile::Balanced,
        64,
        4_000,
        64 * 1024 * 1024,
        Some(&store_path),
        dir.join("quarantine"),
    );

    let fixture = dir.join("fixture.bin");
    std::fs::copy("/bin/true", &fixture).expect("copy /bin/true");

    // Spawn 16 children before the first read() so multiple FAN_OPEN_EXEC_PERM
    // records land in a single kernel read buffer; every one must finish.
    const COUNT: usize = 16;
    let mut children = Vec::with_capacity(COUNT);
    for _ in 0..COUNT {
        children.push(Command::new(&fixture).spawn().expect("spawn fixture exec"));
    }
    for i in 0..COUNT {
        assert!(
            gate.run_once().expect("gate handled event"),
            "event {i} must arrive"
        );
    }
    for mut child in children {
        let status = child.wait().expect("fixture finished");
        assert!(status.success(), "audit mode allows every concurrent exec");
    }

    let _ = worker.kill();
    let _ = worker.wait();
    let _ = std::fs::remove_dir_all(&dir);
}
