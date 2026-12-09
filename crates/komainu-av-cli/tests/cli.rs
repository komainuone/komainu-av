//! End-to-end CLI tests: run the real `komainu-av` binary against golden
//! fixtures, manifests and stores; verify JSON schema and exit codes.

use std::io::Write;
use std::path::PathBuf;
use std::process::Command;

use komainu_av_proto::ScanVerdict;

const BIN: &str = env!("CARGO_BIN_EXE_komainu-av");

fn xorshift_star(seed: u64, n: usize) -> Vec<u8> {
    let mut state = seed;
    let mut out = Vec::with_capacity(n);
    while out.len() < n {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        let hashed = state.wrapping_mul(0x2545_F491_4F6C_DD1D);
        out.push((hashed >> 33) as u8);
    }
    out
}

struct Fixture {
    dir: PathBuf,
}

impl Fixture {
    fn new(name: &str) -> Self {
        let dir =
            std::env::temp_dir().join(format!("komainu-av-cli-test-{}-{name}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("create temp dir");
        Self { dir }
    }

    fn write(&self, name: &str, data: &[u8]) -> PathBuf {
        let path = self.dir.join(name);
        let mut file = std::fs::File::create(&path).expect("create file");
        file.write_all(data).expect("write file");
        path
    }

    fn path(&self, name: &str) -> PathBuf {
        self.dir.join(name)
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

fn manifest_json(digest_line: &str, label: &str, family: &str) -> String {
    format!(
        r#"{{
  "manifest_version": 1,
  "source": "cli-test",
  "created_at": 1760000000,
  "references": [
    {{
      "reference_id": "ref-001",
      "ssdeep_digest": "{digest_line}",
      "label": "{label}",
      "family_or_project": "{family}"
    }}
  ]
}}"#
    )
}

fn digest_of(data: &[u8]) -> String {
    komainu_av_digest::hash_bytes(data)
        .expect("hash")
        .to_string()
}

fn run(args: &[&str]) -> (i32, String, String) {
    let output = Command::new(BIN).args(args).output().expect("binary runs");
    (
        output.status.code().expect("exit code present"),
        String::from_utf8_lossy(&output.stdout).into_owned(),
        String::from_utf8_lossy(&output.stderr).into_owned(),
    )
}

/// Golden family bytes: seed 11 base (64 KiB) and its near-duplicate.
fn family_pair() -> (Vec<u8>, Vec<u8>) {
    let base = xorshift_star(11, 65_536);
    let mut query = base.clone();
    query[100] ^= 0xFF;
    query[2000] ^= 0xFF;
    (base, query)
}

#[test]
fn scan_known_variant_exits_10_and_validates_schema() {
    let fixture = Fixture::new("known");
    let (base, query) = family_pair();
    let base_file = fixture.write("base.bin", &base);
    let query_file = fixture.write("query.bin", &query);

    // Build the manifest with the official digest of the base content.
    let manifest = manifest_json(
        &digest_of(std::fs::read(&base_file).unwrap().as_slice()),
        "malicious",
        "Linux.TestFamily",
    );
    let manifest_file = fixture.write("refs.json", manifest.as_bytes());

    let (code, stdout, stderr) = run(&[
        "scan",
        query_file.to_str().unwrap(),
        "--json",
        "--manifest",
        manifest_file.to_str().unwrap(),
    ]);
    assert!(stderr.is_empty(), "stderr: {stderr}");
    assert_eq!(code, 10);

    let verdict = ScanVerdict::from_json_str(stdout.trim()).expect("JSON validates");
    assert_eq!(verdict.decision.as_str(), "KNOWN_VARIANT");
    assert_eq!(verdict.policy_action.as_str(), "ALLOW_AUDIT");
    assert_eq!(verdict.protection_state.as_str(), "UNPROTECTED");
    assert_eq!(verdict.reference_epoch, 1);
    assert!(!verdict.neighbors.is_empty());
    assert_eq!(verdict.neighbors[0].family_or_project, "Linux.TestFamily");
    // Audit mode: an uncalibrated reference set never blocks.
    assert!(verdict
        .reason_codes
        .iter()
        .any(|c| c.as_str() == "POLICY_AUDIT_MODE"));
}

#[test]
fn scan_unrelated_content_is_unknown_exit_11() {
    let fixture = Fixture::new("unknown");
    let (base, _) = family_pair();
    let unrelated = xorshift_star(999, 65_536);
    let base_file = fixture.write("base.bin", &base);
    let query_file = fixture.write("unrelated.bin", &unrelated);

    let manifest = manifest_json(
        &digest_of(std::fs::read(&base_file).unwrap().as_slice()),
        "malicious",
        "Linux.TestFamily",
    );
    let manifest_file = fixture.write("refs.json", manifest.as_bytes());

    let (code, stdout, stderr) = run(&[
        "scan",
        query_file.to_str().unwrap(),
        "--json",
        "--manifest",
        manifest_file.to_str().unwrap(),
    ]);
    assert!(stderr.is_empty(), "stderr: {stderr}");
    assert_eq!(code, 11);
    let verdict = ScanVerdict::from_json_str(stdout.trim()).expect("JSON validates");
    assert_eq!(verdict.decision.as_str(), "UNKNOWN");
    assert_eq!(verdict.policy_action.as_str(), "ALLOW_AUDIT");
    assert!(verdict.unknown_score.is_some());
    assert!(verdict
        .reason_codes
        .iter()
        .any(|c| c.as_str() == "NO_SIMILAR_REFERENCE"));
}

#[test]
fn scan_benign_reference_exits_0() {
    let fixture = Fixture::new("benign");
    let (base, query) = family_pair();
    let base_file = fixture.write("base.bin", &base);
    let query_file = fixture.write("query.bin", &query);

    let manifest = manifest_json(
        &digest_of(std::fs::read(&base_file).unwrap().as_slice()),
        "benign",
        "coreutils",
    );
    let manifest_file = fixture.write("refs.json", manifest.as_bytes());

    let (code, stdout, stderr) = run(&[
        "scan",
        query_file.to_str().unwrap(),
        "--json",
        "--manifest",
        manifest_file.to_str().unwrap(),
    ]);
    assert!(stderr.is_empty(), "stderr: {stderr}");
    assert_eq!(code, 0);
    let verdict = ScanVerdict::from_json_str(stdout.trim()).expect("JSON validates");
    assert_eq!(verdict.decision.as_str(), "BENIGN_SIMILAR");
}

#[test]
fn scan_without_references_reports_empty_retrieval() {
    let fixture = Fixture::new("norefs");
    let (_, query) = family_pair();
    let query_file = fixture.write("query.bin", &query);

    let (code, stdout, stderr) = run(&["scan", query_file.to_str().unwrap(), "--json"]);
    assert!(stderr.is_empty(), "stderr: {stderr}");
    assert_eq!(code, 11);
    let verdict = ScanVerdict::from_json_str(stdout.trim()).expect("JSON validates");
    assert_eq!(verdict.decision.as_str(), "UNKNOWN");
    assert!(verdict.neighbors.is_empty());
    assert_eq!(verdict.reference_epoch, 0);
}

#[test]
fn scan_missing_file_is_operational_error_20() {
    let (code, _stdout, stderr) = run(&["scan", "/nonexistent/path.bin", "--json"]);
    assert_eq!(code, 20);
    assert!(stderr.contains("komainu-av:"));
}

#[test]
fn bad_usage_is_operational_error_20() {
    assert_eq!(run(&[]).0, 20);
    assert_eq!(run(&["scan"]).0, 20);
    assert_eq!(run(&["scan", "x", "--wat"]).0, 20);
}

#[test]
fn daemon_commands_report_unprotected_21_when_daemon_is_down() {
    // Without a running daemon every daemon-backed command reports the
    // honest state (UNPROTECTED, spec §3) and exits 21.
    let (code, stdout, stderr) = run(&["status"]);
    assert_eq!(code, 21);
    assert!(stdout.contains("UNPROTECTED"), "stdout: {stdout}");
    assert!(stderr.is_empty(), "stderr: {stderr}");

    let (code, stdout, _) = run(&["status", "--json"]);
    assert_eq!(code, 21);
    assert!(stdout.contains("\"protection_state\":\"UNPROTECTED\""));

    let (code, _, _) = run(&["doctor"]);
    assert_eq!(code, 21);

    let (code, stdout, _) = run(&["events", "--limit", "5"]);
    assert_eq!(code, 21);
    assert!(stdout.contains("UNPROTECTED"));
}

#[test]
fn invalid_manifest_is_operational_error_20() {
    let fixture = Fixture::new("badmanifest");
    let (_, query) = family_pair();
    let query_file = fixture.write("query.bin", &query);
    let manifest_file = fixture.write("refs.json", b"{ not json");

    let (code, _stdout, stderr) = run(&[
        "scan",
        query_file.to_str().unwrap(),
        "--json",
        "--manifest",
        manifest_file.to_str().unwrap(),
    ]);
    assert_eq!(code, 20);
    assert!(stderr.contains("manifest"), "stderr: {stderr}");
}

#[test]
fn store_backed_scan_works_and_revocation_hides_reference() {
    let fixture = Fixture::new("store");
    let (base, query) = family_pair();
    let base_file = fixture.write("base.bin", &base);
    let query_file = fixture.write("query.bin", &query);
    let store_path = fixture.path("refs.db");

    let digest = digest_of(std::fs::read(&base_file).unwrap().as_slice());
    {
        let mut store = komainu_av_store::ReferenceStore::open(&store_path).expect("open");
        let manifest = komainu_av_store::ReferenceManifest::from_json_str(&manifest_json(
            &digest,
            "malicious",
            "Linux.TestFamily",
        ))
        .expect("valid manifest");
        store.import_manifest(&manifest).expect("import");
    }

    let (code, _stdout, stderr) = run(&[
        "scan",
        query_file.to_str().unwrap(),
        "--json",
        "--store",
        store_path.to_str().unwrap(),
    ]);
    assert!(stderr.is_empty(), "stderr: {stderr}");
    assert_eq!(code, 10);

    {
        let mut store = komainu_av_store::ReferenceStore::open(&store_path).expect("reopen");
        store.revoke("ref-001", 1_761_000_000).expect("revoke");
    }

    let (code, stdout, stderr) = run(&[
        "scan",
        query_file.to_str().unwrap(),
        "--json",
        "--store",
        store_path.to_str().unwrap(),
    ]);
    assert!(stderr.is_empty(), "stderr: {stderr}");
    assert_eq!(code, 11);
    let verdict = ScanVerdict::from_json_str(stdout.trim()).expect("JSON validates");
    assert_eq!(verdict.decision.as_str(), "UNKNOWN");
}

#[test]
fn text_output_contains_digest_and_decision() {
    let fixture = Fixture::new("text");
    let (_, query) = family_pair();
    let query_file = fixture.write("query.bin", &query);

    let (code, stdout, stderr) = run(&["scan", query_file.to_str().unwrap()]);
    assert!(stderr.is_empty(), "stderr: {stderr}");
    assert_eq!(code, 11);
    assert!(stdout.contains("ssdeep: 1536:"), "stdout: {stdout}");
    assert!(stdout.contains("decision: UNKNOWN"));
    assert!(stdout.contains("NO_SIMILAR_REFERENCE"));
}

/// `update --check` (i starší `update check`) je čistě lokální: nulové
/// síťové volání, auto-updater není aktivní, verze se hlásí.
#[test]
fn update_check_reports_local_only() {
    for argv in [&["update", "--check"][..], &["update", "check"][..]] {
        let (code, stdout, stderr) = run(argv);
        assert!(stderr.is_empty(), "stderr: {stderr}");
        assert_eq!(code, 0);
        assert!(
            stdout.contains(&format!("version: {}", env!("CARGO_PKG_VERSION"))),
            "stdout: {stdout}"
        );
        assert!(stdout.contains("network_calls: 0"), "stdout: {stdout}");
        assert!(
            stdout.contains("auto_updater_active: false"),
            "stdout: {stdout}"
        );
        assert!(
            stdout.contains("signed update proposal"),
            "stdout: {stdout}"
        );
    }

    for argv in [
        &["update", "--check", "--json"][..],
        &["update", "check", "--json"][..],
    ] {
        let (code, stdout, _) = run(argv);
        assert_eq!(code, 0);
        assert!(
            stdout.contains(&format!("\"version\":\"{}\"", env!("CARGO_PKG_VERSION"))),
            "stdout: {stdout}"
        );
        assert!(stdout.contains("\"network_calls\":0"), "stdout: {stdout}");
    }

    // `help` / `--help` / `-h` vypíše přehled všech příkazů se stručným popisem.
    for argv in [&["help"][..], &["--help"][..], &["-h"][..]] {
        let (code, stdout, stderr) = run(argv);
        assert!(stderr.is_empty(), "stderr: {stderr}");
        assert_eq!(code, 0);
        assert!(stdout.contains("scan PATH"), "stdout: {stdout}");
        assert!(stdout.contains("update"), "stdout: {stdout}");
        assert!(
            !stdout.contains("update check"),
            "help should list `update`, not `update check`: {stdout}"
        );
        assert!(stdout.contains("quarantine restore"), "stdout: {stdout}");
        assert!(stdout.contains("index verify"), "stdout: {stdout}");
    }
}

/// `komainu-av update` spouští lokální `komainu-av-sync.py` s tajným klíčem ze `sync.env`
/// předaným jen v prostředí (nikdy nevypisuje klíč) a vrací aktualizovaný stav
/// databáze i modelu.
#[test]
fn update_runs_sync_script_with_env_file_and_reports_state() {
    let fixture = Fixture::new("update-sync");
    let state_path = fixture.path("sync-state.json");
    let sync_cfg = fixture.write(
        "sync.json",
        format!(
            r#"{{
  "api_key_env": "TEST_SYLENCE_SYNC_KEY",
  "state_file": "{}"
}}"#,
            state_path.display()
        )
        .as_bytes(),
    );
    let sync_env = fixture.write("sync.env", b"TEST_SYLENCE_SYNC_KEY=super-secret-xyz\n");
    let sync_script = fixture.write(
        "fake-sync.py",
        br#"import json, os, sys
from pathlib import Path
assert os.environ.get("TEST_SYLENCE_SYNC_KEY") == "super-secret-xyz", "missing env key"
cfg_path = sys.argv[sys.argv.index("--config") + 1]
only = sys.argv[sys.argv.index("--only") + 1]
cfg = json.loads(Path(cfg_path).read_text())
state = {
    "store_snapshot_epoch": 1,
    "store_delta_seq": 42,
    "store_synced_utc": "2026-12-08T19:00:00+00:00",
    "model_version": "20261208-v4-veto70c",
    "model_synced_utc": "2026-12-08T19:00:01+00:00",
}
Path(cfg["state_file"]).write_text(json.dumps(state))
print(f"[fake-sync] synced only={only}")
"#,
    );

    // 1. Missing env file fails cleanly with exit 20 and helpful hint.
    let missing_env = fixture.path("missing.env");
    let (mcode, _, merr) = run(&[
        "update",
        "--sync-script",
        sync_script.to_str().unwrap(),
        "--sync-config",
        sync_cfg.to_str().unwrap(),
        "--env-file",
        missing_env.to_str().unwrap(),
    ]);
    assert_eq!(mcode, 20);
    assert!(merr.contains("TEST_SYLENCE_SYNC_KEY"), "stderr: {merr}");

    // 2. Text mode updates store & model via fake-sync.py without leaking secret.
    let (code, stdout, stderr) = run(&[
        "update",
        "--only",
        "store",
        "--sync-script",
        sync_script.to_str().unwrap(),
        "--sync-config",
        sync_cfg.to_str().unwrap(),
        "--env-file",
        sync_env.to_str().unwrap(),
    ]);
    assert!(stderr.is_empty(), "stderr: {stderr}");
    assert_eq!(code, 0, "stdout: {stdout}");
    assert!(
        stdout.contains("[fake-sync] synced only=store"),
        "stdout: {stdout}"
    );
    assert!(stdout.contains("delta_seq 42"), "stdout: {stdout}");
    assert!(stdout.contains("20261208-v4-veto70c"), "stdout: {stdout}");
    assert!(!stdout.contains("super-secret-xyz"), "secret leaked!");
    assert!(!stderr.contains("super-secret-xyz"), "secret leaked!");

    // 3. JSON mode returns structured sync result + state.
    let (jcode, jout, jerr) = run(&[
        "update",
        "--json",
        "--sync-script",
        sync_script.to_str().unwrap(),
        "--sync-config",
        sync_cfg.to_str().unwrap(),
        "--env-file",
        sync_env.to_str().unwrap(),
    ]);
    assert!(jerr.is_empty(), "stderr: {jerr}");
    assert_eq!(jcode, 0);
    let parsed: serde_json::Value = serde_json::from_str(jout.trim()).expect("valid JSON");
    assert_eq!(parsed["ok"], true);
    assert_eq!(parsed["only"], "all");
    assert_eq!(parsed["sync_state"]["store_delta_seq"], 42);
    assert!(!jout.contains("super-secret-xyz"), "secret leaked in JSON!");
}

/// `explain` bez běžícího démona čte offline auditní log (--audit-log).
#[test]
fn explain_offline_from_audit_log() {
    let fixture = Fixture::new("explain-offline");
    let event = "{\"schema_version\":1,\"event_id\":\"ev_000007\",\"timestamp_ms\":1760000000000,\"kind\":\"exec_scan\",\"request_id\":null,\"path\":\"/tmp/mal.bin\",\"decision\":\"KNOWN_VARIANT\",\"policy_action\":\"BLOCK\",\"protection_state\":\"PROTECTED\",\"reason_codes\":[\"KNOWN_FAMILY_MATCH\"],\"degraded\":false,\"sha256\":null,\"cached\":false,\"detail\":null,\"evidence\":{\"decision\":\"KNOWN_VARIANT\",\"direct_malicious_probability\":null,\"unknown_score\":0.9,\"neighbors\":[{\"reference_id\":\"mal-001\",\"family_or_project\":\"family-a\",\"label\":\"malicious\",\"similarity\":0.99}],\"degraded\":false,\"reason_codes\":[\"KNOWN_FAMILY_MATCH\"]}}";
    let log = fixture.write("events.jsonl", event.as_bytes());
    fixture.write("other.jsonl", b"not-an-event-line\n");

    // Text výpis.
    let (code, stdout, stderr) =
        run(&["explain", "ev_000007", "--audit-log", log.to_str().unwrap()]);
    assert!(stderr.is_empty(), "stderr: {stderr}");
    assert_eq!(code, 0);
    assert!(stdout.contains("event: ev_000007"), "stdout: {stdout}");
    assert!(stdout.contains("kind: exec_scan"), "stdout: {stdout}");
    assert!(
        stdout.contains("decision: KNOWN_VARIANT"),
        "stdout: {stdout}"
    );
    assert!(stdout.contains("policy_action: BLOCK"), "stdout: {stdout}");
    assert!(stdout.contains("unknown_score: 0.9"), "stdout: {stdout}");
    assert!(
        stdout.contains("mal-001 family-a malicious 0.99"),
        "stdout: {stdout}"
    );
    assert!(
        stdout.contains("reason_codes: KNOWN_FAMILY_MATCH"),
        "stdout: {stdout}"
    );

    // JSON výpis.
    let (code, stdout, _) = run(&[
        "explain",
        "ev_000007",
        "--audit-log",
        log.to_str().unwrap(),
        "--json",
    ]);
    assert_eq!(code, 0);
    assert!(
        stdout.contains("\"event_id\":\"ev_000007\""),
        "stdout: {stdout}"
    );
    assert!(
        stdout.contains("\"decision\":\"KNOWN_VARIANT\""),
        "stdout: {stdout}"
    );

    // Neexistující událost hlásí "not found" v textu a validní JSON při --json.
    let (code, stdout, _) = run(&["explain", "ev_999999", "--audit-log", log.to_str().unwrap()]);
    assert_eq!(code, 0);
    assert!(stdout.contains("not found"), "stdout: {stdout}");

    let (code, stdout, _) = run(&[
        "explain",
        "ev_999999",
        "--audit-log",
        log.to_str().unwrap(),
        "--json",
    ]);
    assert_eq!(code, 0);
    let expected = format!(
        "{{\"schema_version\":{}}}",
        komainu_av_proto::SCHEMA_VERSION
    );
    assert_eq!(stdout.trim(), expected, "stdout: {stdout}");
}

/// `quarantine list` na prázdné adrese vrací prázdný seznam.
#[test]
fn quarantine_list_empty_vault() {
    let fixture = Fixture::new("quarantine-empty");
    let (code, stdout, stderr) = run(&[
        "quarantine",
        "list",
        "--quarantine-dir",
        fixture.dir.to_str().unwrap(),
    ]);
    assert!(stderr.is_empty(), "stderr: {stderr}");
    assert_eq!(code, 0);
    assert_eq!(stdout.trim(), "event_id           original_path                         mode   decision         reason_codes");

    let (code, stdout, _) = run(&[
        "quarantine",
        "list",
        "--json",
        "--quarantine-dir",
        fixture.dir.to_str().unwrap(),
    ]);
    assert_eq!(code, 0);
    assert_eq!(stdout.trim(), "[]");
}

/// `quarantine restore` neznámé události selže operační chybou.
#[test]
fn quarantine_restore_unknown_event() {
    let fixture = Fixture::new("quarantine-restore");
    let (code, _, stderr) = run(&[
        "quarantine",
        "restore",
        "ev_999999",
        "--quarantine-dir",
        fixture.dir.to_str().unwrap(),
    ]);
    assert_eq!(code, 20);
    assert!(!stderr.is_empty(), "stderr: {stderr}");
}

#[test]
fn scan_directory_recursively_scans_regular_files() {
    let fixture = Fixture::new("scan-dir");
    let (base, query) = family_pair();
    let scan_root = fixture.path("tree");
    std::fs::create_dir_all(scan_root.join("sub")).expect("mkdir");
    std::fs::write(scan_root.join("a.bin"), &query).expect("write a");
    std::fs::write(scan_root.join("sub").join("b.bin"), &base).expect("write b");

    let manifest = manifest_json(&digest_of(&base), "malicious", "Linux.TestFamily");
    let manifest_file = fixture.write("refs.json", manifest.as_bytes());

    let (code, stdout, stderr) = run(&[
        "scan",
        scan_root.to_str().unwrap(),
        "--all-files",
        "--json",
        "--manifest",
        manifest_file.to_str().unwrap(),
    ]);
    assert!(stderr.is_empty(), "stderr: {stderr}");
    assert_eq!(
        code, 10,
        "directory containing a malicious variant must exit 10"
    );
    let verdicts: Vec<ScanVerdict> = serde_json::from_str(stdout.trim()).expect("JSON array");
    assert_eq!(verdicts.len(), 2);
}

#[test]
fn scan_with_manifest_and_model_dir_does_not_fail_on_reference_ids() {
    let fixture = Fixture::new("scan-model-manifest");
    let (base, query) = family_pair();
    let query_file = fixture.write("query.bin", &query);
    let manifest = manifest_json(&digest_of(&base), "malicious", "Linux.TestFamily");
    let manifest_file = fixture.write("refs.json", manifest.as_bytes());
    let export_dir = komainu_av_ml::testkit::template_bundle_dir();

    let (code, stdout, stderr) = run(&[
        "scan",
        query_file.to_str().unwrap(),
        "--json",
        "--manifest",
        manifest_file.to_str().unwrap(),
        "--model-dir",
        export_dir.to_str().unwrap(),
    ]);
    assert!(stderr.is_empty(), "stderr: {stderr}");
    assert_eq!(code, 10, "{stdout}");
    let verdict = ScanVerdict::from_json_str(stdout.trim()).expect("JSON validates");
    assert_eq!(verdict.decision.as_str(), "KNOWN_VARIANT");
    assert!(verdict.direct_malicious_probability.is_some());
}

#[test]
fn scan_directory_parallel_preserves_deterministic_order_and_unique_ids() {
    let fixture = Fixture::new("scan-dir-parallel");
    let (base, query) = family_pair();
    let scan_root = fixture.path("tree");
    std::fs::create_dir_all(&scan_root).expect("mkdir");

    // 16 files: indices 3 and 11 match the malicious reference, the rest are
    // distinct unknown payloads.
    for idx in 0..16usize {
        let name = format!("f_{idx:02}.bin");
        if idx == 3 {
            std::fs::write(scan_root.join(name), &base).expect("write base");
        } else if idx == 11 {
            std::fs::write(scan_root.join(name), &query).expect("write query");
        } else {
            let mut payload = vec![0u8; 4096];
            for (j, byte) in payload.iter_mut().enumerate() {
                *byte = ((j.wrapping_mul(31 + idx * 7)).wrapping_add(idx * 13)) as u8;
            }
            std::fs::write(scan_root.join(name), &payload).expect("write other");
        }
    }

    let manifest = manifest_json(&digest_of(&base), "malicious", "Linux.TestFamily");
    let manifest_file = fixture.write("refs.json", manifest.as_bytes());

    let (code, stdout, stderr) = run(&[
        "scan",
        scan_root.to_str().unwrap(),
        "--all-files",
        "--json",
        "--manifest",
        manifest_file.to_str().unwrap(),
    ]);
    assert!(stderr.is_empty(), "stderr: {stderr}");
    assert_eq!(code, 10);
    let verdicts: Vec<ScanVerdict> = serde_json::from_str(stdout.trim()).expect("JSON array");
    assert_eq!(verdicts.len(), 16);
    for (idx, verdict) in verdicts.iter().enumerate() {
        let expected = if idx == 3 || idx == 11 {
            "KNOWN_VARIANT"
        } else {
            "UNKNOWN"
        };
        assert_eq!(
            verdict.decision.as_str(),
            expected,
            "deterministic order mismatch at index {idx}"
        );
    }
    let unique_ids: std::collections::HashSet<&str> =
        verdicts.iter().map(|v| v.request_id.as_str()).collect();
    assert_eq!(
        unique_ids.len(),
        16,
        "parallel directory scan must assign unique request_ids"
    );

    // Text output must also list paths in sorted order.
    let (text_code, text_out, text_err) = run(&[
        "scan",
        scan_root.to_str().unwrap(),
        "--all-files",
        "--manifest",
        manifest_file.to_str().unwrap(),
    ]);
    assert!(text_err.is_empty(), "stderr: {text_err}");
    assert_eq!(text_code, 10);
    let listed: Vec<&str> = text_out
        .lines()
        .filter_map(|line| line.strip_prefix("path: "))
        .collect();
    assert_eq!(listed.len(), 16);
    for (idx, path_line) in listed.iter().enumerate() {
        assert!(
            path_line.ends_with(&format!("f_{idx:02}.bin")),
            "expected sorted path for index {idx}, got {path_line}"
        );
    }
}

#[test]
fn scan_directory_exclude_max_bytes_and_alerts_only() {
    let fixture = Fixture::new("scan-dir-disk-opts");
    let (base, query) = family_pair();
    let scan_root = fixture.path("tree");
    std::fs::create_dir_all(scan_root.join("keep")).expect("mkdir keep");
    std::fs::create_dir_all(scan_root.join("excluded")).expect("mkdir excluded");
    std::fs::create_dir_all(scan_root.join("keep").join(".git")).expect("mkdir .git");

    // Matching malicious file in keep/ (64 KiB, should be scanned and reported).
    std::fs::write(scan_root.join("keep").join("mal.bin"), &query).expect("write mal");
    // Unrelated small file in keep/ (scanned, filtered out by --alerts-only).
    std::fs::write(scan_root.join("keep").join("other.bin"), vec![0x42u8; 2048])
        .expect("write other");
    // Oversized file in keep/ (128 KiB, skipped by --max-file-bytes 100000).
    std::fs::write(
        scan_root.join("keep").join("huge.bin"),
        vec![0x11u8; 131_072],
    )
    .expect("write huge");
    // Excluded subtree and excluded component name.
    std::fs::write(scan_root.join("excluded").join("mal_copy.bin"), &base)
        .expect("write excluded mal");
    std::fs::write(
        scan_root.join("keep").join(".git").join("hidden.bin"),
        &base,
    )
    .expect("write git mal");

    let manifest = manifest_json(&digest_of(&base), "malicious", "Linux.TestFamily");
    let manifest_file = fixture.write("refs.json", manifest.as_bytes());
    let excluded_dir = scan_root.join("excluded");

    // 1. JSON with --alerts-only, --exclude, --max-file-bytes, --one-file-system.
    let (code, stdout, stderr) = run(&[
        "scan",
        scan_root.to_str().unwrap(),
        "--all-files",
        "--one-file-system",
        "--exclude",
        excluded_dir.to_str().unwrap(),
        "--exclude",
        ".git",
        "--max-file-bytes",
        "100000",
        "--alerts-only",
        "--json",
        "--manifest",
        manifest_file.to_str().unwrap(),
    ]);
    assert!(stderr.is_empty(), "stderr: {stderr}");
    assert_eq!(code, 10);
    let verdicts: Vec<ScanVerdict> = serde_json::from_str(stdout.trim()).expect("JSON array");
    assert_eq!(verdicts.len(), 1, "only the single kept alert should emit");
    assert_eq!(verdicts[0].decision.as_str(), "KNOWN_VARIANT");

    // 2. Without --alerts-only: both mal.bin and other.bin emit (2 total, huge & excluded skipped).
    let (code2, stdout2, stderr2) = run(&[
        "scan",
        scan_root.to_str().unwrap(),
        "--all-files",
        "-x",
        "--exclude",
        excluded_dir.to_str().unwrap(),
        "--exclude",
        ".git",
        "--max-file-bytes",
        "100000",
        "--json",
        "--manifest",
        manifest_file.to_str().unwrap(),
    ]);
    assert!(stderr2.is_empty(), "stderr: {stderr2}");
    assert_eq!(code2, 10);
    let verdicts2: Vec<ScanVerdict> = serde_json::from_str(stdout2.trim()).expect("JSON array");
    assert_eq!(verdicts2.len(), 2);

    // 3. Text output with --alerts-only prints the alert path and summary line.
    let (code3, stdout3, stderr3) = run(&[
        "scan",
        scan_root.to_str().unwrap(),
        "--all-files",
        "--exclude",
        excluded_dir.to_str().unwrap(),
        "--exclude",
        ".git",
        "--max-file-bytes",
        "100000",
        "--alerts-only",
        "--manifest",
        manifest_file.to_str().unwrap(),
    ]);
    assert!(stderr3.is_empty(), "stderr: {stderr3}");
    assert_eq!(code3, 10);
    assert!(
        stdout3.contains("mal.bin"),
        "alert path expected: {stdout3}"
    );
    assert!(
        !stdout3.contains("other.bin"),
        "non-alert omitted: {stdout3}"
    );
    assert!(
        stdout3.contains("summary: scanned 2 files (1 alerts, 0 benign, 1 inconclusive, 0 skipped_errors, 1 skipped_oversized)"),
        "summary mismatch: {stdout3}"
    );
}

#[test]
fn scan_directory_continue_on_error_skips_unreadable_and_exits_degraded() {
    use std::os::unix::fs::PermissionsExt;

    let fixture = Fixture::new("scan-dir-continue-err");
    let (base, _query) = family_pair();
    let scan_root = fixture.path("tree");
    std::fs::create_dir_all(&scan_root).expect("mkdir");
    let readable = scan_root.join("ok.bin");
    let unreadable = scan_root.join("locked.bin");
    std::fs::write(&readable, &base).expect("write ok");
    std::fs::write(&unreadable, b"secret bytes").expect("write locked");
    std::fs::set_permissions(&unreadable, std::fs::Permissions::from_mode(0o000))
        .expect("chmod 000");

    // If tests run as root (CAP_DAC_OVERRIDE), chmod 000 is still readable;
    // skip the EACCES assertions cleanly in that environment.
    let can_still_read = std::fs::File::open(&unreadable).is_ok();
    if !can_still_read {
        let manifest = manifest_json(&digest_of(&base), "benign", "coreutils");
        let manifest_file = fixture.write("refs.json", manifest.as_bytes());

        // Strict default aborts with operational error 20.
        let (strict_code, _, strict_err) = run(&[
            "scan",
            scan_root.to_str().unwrap(),
            "--all-files",
            "--manifest",
            manifest_file.to_str().unwrap(),
        ]);
        assert_eq!(strict_code, 20, "strict scan must fail on unreadable file");
        assert!(!strict_err.is_empty());

        // --continue-on-error scans readable files, keeps JSON valid, warns on
        // stderr and exits 21 (degraded, never false-clean 0).
        let (cont_code, cont_out, cont_err) = run(&[
            "scan",
            scan_root.to_str().unwrap(),
            "--all-files",
            "--continue-on-error",
            "--json",
            "--manifest",
            manifest_file.to_str().unwrap(),
        ]);
        assert_eq!(cont_code, 21, "stderr: {cont_err}");
        assert!(cont_err.contains("skipped"), "stderr: {cont_err}");
        let verdicts: Vec<ScanVerdict> =
            serde_json::from_str(cont_out.trim()).expect("valid JSON array");
        assert_eq!(verdicts.len(), 1);
        assert_eq!(verdicts[0].decision.as_str(), "BENIGN_SIMILAR");
    }

    // Restore permissions so Fixture Drop can remove the temp directory.
    std::fs::set_permissions(&unreadable, std::fs::Permissions::from_mode(0o644)).ok();
}

#[test]
fn scan_directory_with_progress_renders_ascii_banner_and_aligned_summary_card() {
    use std::os::unix::fs::PermissionsExt;

    let fixture = Fixture::new("scan-dir-progress");
    let (base, query) = family_pair();
    let scan_root = fixture.path("tree");
    std::fs::create_dir_all(&scan_root).expect("mkdir");
    let mal_path = scan_root.join("mal.bin");
    let other_path = scan_root.join("other.bin");
    std::fs::write(&mal_path, &query).expect("write mal");
    std::fs::write(&other_path, vec![0x77u8; 4096]).expect("write other");
    std::fs::set_permissions(&mal_path, std::fs::Permissions::from_mode(0o755)).expect("chmod");
    std::fs::set_permissions(&other_path, std::fs::Permissions::from_mode(0o755)).expect("chmod");

    let manifest = manifest_json(&digest_of(&base), "malicious", "Linux.TestFamily");
    let manifest_file = fixture.write("refs.json", manifest.as_bytes());

    // 1. Text mode with --progress + --alerts-only: banner & 100% bar on stderr,
    //    aligned boxed summary card + alert on stdout.
    let (code, stdout, stderr) = run(&[
        "scan",
        scan_root.to_str().unwrap(),
        "--progress",
        "--alerts-only",
        "--manifest",
        manifest_file.to_str().unwrap(),
    ]);
    assert_eq!(code, 10, "stderr: {stderr}");
    assert!(
        stderr.contains("Komainu AV v"),
        "expected ASCII banner on stderr: {stderr}"
    );
    assert!(
        stderr.contains("100.0%"),
        "expected completed progress bar on stderr: {stderr}"
    );
    assert!(stdout.contains("mal.bin"), "expected alert path: {stdout}");
    assert!(
        stdout.contains("KOMAINU AV SCAN SUMMARY"),
        "expected summary box on stdout: {stdout}"
    );
    assert!(
        stdout.contains("ALERT (1)"),
        "expected ALERT badge: {stdout}"
    );
    let box_lines: Vec<&str> = stdout
        .lines()
        .filter(|l| {
            l.starts_with('┌') || l.starts_with('│') || l.starts_with('├') || l.starts_with('└')
        })
        .collect();
    assert!(box_lines.len() >= 10, "expected full box:\n{stdout}");
    for (idx, line) in box_lines.iter().enumerate() {
        assert_eq!(
            line.chars().count(),
            76,
            "summary box line {idx} misaligned: {line:?}"
        );
    }

    // 2. Interactive --progress WITHOUT --alerts-only: suppresses clean/unknown
    //    per-file spam on stdout while still writing EVERY file into --log-file.
    let log_file = fixture.path("scan.jsonl");
    let (lcode, lout, lerr) = run(&[
        "scan",
        scan_root.to_str().unwrap(),
        "--progress",
        "--log-file",
        log_file.to_str().unwrap(),
        "--manifest",
        manifest_file.to_str().unwrap(),
    ]);
    assert_eq!(lcode, 10, "stderr: {lerr}");
    assert!(lout.contains("mal.bin"), "alert must still show: {lout}");
    assert!(
        !lout.contains("other.bin"),
        "interactive scan must not flood stdout with non-alert files: {lout}"
    );
    assert!(
        lout.contains("Log file"),
        "summary card must reference the written log file: {lout}"
    );
    let logged_raw = std::fs::read_to_string(&log_file).expect("read log file");
    let logged_lines: Vec<serde_json::Value> = logged_raw
        .lines()
        .map(|l| serde_json::from_str(l).expect("valid JSONL line"))
        .collect();
    assert_eq!(
        logged_lines.len(),
        2,
        "every scanned file must be written to --log-file"
    );
    assert!(logged_lines
        .iter()
        .any(|r| r["path"].as_str().unwrap_or("").ends_with("other.bin")));
    assert!(logged_lines
        .iter()
        .any(|r| r["path"].as_str().unwrap_or("").ends_with("mal.bin")));

    // 3. Explicit --verbose (-v) prints non-alert files even with --progress.
    let (vcode, vout, _verr) = run(&[
        "scan",
        scan_root.to_str().unwrap(),
        "--progress",
        "-v",
        "--manifest",
        manifest_file.to_str().unwrap(),
    ]);
    assert_eq!(vcode, 10);
    assert!(
        vout.contains("other.bin"),
        "--verbose must include non-alert files: {vout}"
    );

    // 4. JSON mode with --progress: stderr has progress, stdout stays pure JSON.
    let (jcode, jout, jerr) = run(&[
        "scan",
        scan_root.to_str().unwrap(),
        "--progress",
        "--alerts-only",
        "--json",
        "--manifest",
        manifest_file.to_str().unwrap(),
    ]);
    assert_eq!(jcode, 10);
    assert!(jerr.contains("Komainu AV v"));
    let verdicts: Vec<ScanVerdict> =
        serde_json::from_str(jout.trim()).expect("stdout must remain valid JSON");
    assert_eq!(verdicts.len(), 1);
}

#[test]
fn scan_directory_defaults_to_executables_and_elf_unless_all_files() {
    use std::os::unix::fs::PermissionsExt;

    let fixture = Fixture::new("scan-dir-exec-default");
    let (mut base, mut query) = family_pair();
    // Make `base` and `query` look like ELF files (`\x7fELF` header) so we can
    // test non-+x ELF detection alongside +x scripts and non-exec data files.
    base[..4].copy_from_slice(b"\x7fELF");
    query[..4].copy_from_slice(b"\x7fELF");

    let scan_root = fixture.path("tree");
    std::fs::create_dir_all(&scan_root).expect("mkdir");

    // 1. Executable (+x) non-ELF script -> scanned by default.
    let exec_script = scan_root.join("01_tool.sh");
    std::fs::write(&exec_script, b"#!/bin/sh\necho hello\n").expect("write script");
    std::fs::set_permissions(&exec_script, std::fs::Permissions::from_mode(0o755))
        .expect("chmod 755");

    // 2. Non-+x ELF shared library/binary matching malicious family -> scanned by default.
    let non_exec_elf = scan_root.join("02_libmal.so");
    std::fs::write(&non_exec_elf, &query).expect("write elf");
    std::fs::set_permissions(&non_exec_elf, std::fs::Permissions::from_mode(0o644))
        .expect("chmod 644");

    // 3. Plain data/text files without +x or ELF magic -> skipped by default.
    std::fs::write(scan_root.join("03_readme.txt"), b"plain documentation text")
        .expect("write txt");
    std::fs::write(scan_root.join("04_tiny.dat"), b"hi").expect("write tiny");

    let manifest = manifest_json(&digest_of(&base), "malicious", "Linux.TestFamily");
    let manifest_file = fixture.write("refs.json", manifest.as_bytes());

    // Default scan: scans only 01_tool.sh (+x) and 02_libmal.so (ELF) = 2 files,
    // skips 03_readme.txt and 04_tiny.dat (2 non-exec), and catches the ELF alert.
    let (code, stdout, stderr) = run(&[
        "scan",
        scan_root.to_str().unwrap(),
        "--json",
        "--manifest",
        manifest_file.to_str().unwrap(),
    ]);
    assert!(stderr.is_empty(), "stderr: {stderr}");
    assert_eq!(code, 10);
    let verdicts: Vec<ScanVerdict> = serde_json::from_str(stdout.trim()).expect("JSON array");
    assert_eq!(
        verdicts.len(),
        2,
        "default scan must include +x and ELF files only"
    );
    assert_eq!(verdicts[0].decision.as_str(), "UNKNOWN");
    assert_eq!(verdicts[1].decision.as_str(), "KNOWN_VARIANT");

    // Summary box with --progress reports the skipped non-exec files transparently.
    let (pcode, pout, perr) = run(&[
        "scan",
        scan_root.to_str().unwrap(),
        "--progress",
        "--manifest",
        manifest_file.to_str().unwrap(),
    ]);
    assert_eq!(pcode, 10, "stderr: {perr}");
    assert!(
        pout.contains("2 non-exec"),
        "summary must report skipped non-exec count: {pout}"
    );
    assert!(perr.contains("executables & ELF"), "banner scope: {perr}");

    // With --all-files (-a): scans all 4 regular files.
    let (acode, aout, aerr) = run(&[
        "scan",
        scan_root.to_str().unwrap(),
        "-a",
        "--json",
        "--manifest",
        manifest_file.to_str().unwrap(),
    ]);
    assert!(aerr.is_empty(), "stderr: {aerr}");
    assert_eq!(acode, 10);
    let all_verdicts: Vec<ScanVerdict> = serde_json::from_str(aout.trim()).expect("JSON array");
    assert_eq!(
        all_verdicts.len(),
        4,
        "--all-files must scan every regular file"
    );
}
