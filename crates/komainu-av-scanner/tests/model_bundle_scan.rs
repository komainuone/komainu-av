//! End-to-end wiring of the verified model bundle into `scan_fd`
//! (issue #8): a signed enforce bundle flips the reported model
//! identity and ML eligibility, a corrupt one refuses to load.

use std::io::Write;
use std::time::Instant;

use komainu_av_proto::{WorkerRequest, WorkerResponse, SCHEMA_VERSION};
use komainu_av_scanner::{fd_meta, scan_fd, ScanContext};

fn export_dir() -> std::path::PathBuf {
    komainu_av_ml::testkit::template_bundle_dir()
}

fn temp_file(contents: &[u8]) -> std::fs::File {
    let path = std::env::temp_dir().join(format!(
        "komainu-av-scanner-model-{}-{}",
        std::process::id(),
        contents.len()
    ));
    let mut file = std::fs::File::create(&path).expect("create temp file");
    file.write_all(contents).expect("write temp file");
    drop(file);
    std::fs::File::open(&path).expect("reopen temp file")
}

fn temp_dir(tag: &str) -> std::path::PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "komainu-av-scanner-model-{tag}-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("temp dir");
    dir
}

fn request_for(meta: komainu_av_proto::FileMeta) -> WorkerRequest {
    WorkerRequest {
        schema_version: SCHEMA_VERSION,
        request_id: "req-model".to_owned(),
        max_snapshot_bytes: 1024 * 1024,
        deadline_ms: 30_000,
        expected_meta: meta,
    }
}

fn empty_store(tag: &str) -> std::path::PathBuf {
    let dir = temp_dir(&format!("store-{tag}"));
    let path = dir.join("refs.db");
    drop(komainu_av_store::ReferenceStore::open(&path).expect("create empty store"));
    path
}

#[test]
fn signed_bundle_classifies_with_real_model_identity() {
    let models = temp_dir("signed");
    let ring = komainu_av_ml::testkit::write_signed_enforce_bundle(&export_dir(), &models)
        .expect("write signed bundle");

    // The worker loads its trust store from a file: write the test key
    // in the plain-hex operator format and hand the path over.
    let home = temp_dir("signed-home");
    let trust_store = home.join("trust-store.hex");
    std::fs::write(&trust_store, komainu_av_ml::testkit::test_public_key_hex())
        .expect("write trust store");

    let store = empty_store("signed");
    let mut context = ScanContext::open_with_model(
        &store,
        komainu_av_ml::RetrievalParams::default(),
        Some(&models),
        Some(&trust_store),
    )
    .expect("context with signed bundle");

    // A trust store handed over must verify; without one the same
    // directory still loads but stays audit-only.
    let verified =
        komainu_av_ml::Bundle::verify_signed(&models, &ring).expect("testkit bundle verifies");
    assert_eq!(
        verified.effective_mode(),
        komainu_av_ml::manifest::EnforcementMode::Enforce
    );

    let file = temp_file(b"model wiring probe binary");
    let request = request_for(fd_meta(&file).expect("meta"));
    let response =
        scan_fd(&file, &request, &mut context, Instant::now()).expect("scan with bundle");
    match response {
        WorkerResponse::Scanned {
            model_digest,
            calibrated,
            enforce_eligible,
            ..
        } => {
            assert_eq!(
                model_digest.as_str(),
                verified.identity_digest(),
                "the bundle identity must be reported, not the baseline digest"
            );
            assert_eq!(calibrated, Some(true));
            assert_eq!(enforce_eligible, Some(true));
        }
        other => panic!("expected Scanned, got {other:?}"),
    }
}

#[test]
fn unsigned_bundle_reports_audit_only_eligibility() {
    let models = temp_dir("unsigned");
    komainu_av_ml::testkit::copy_unsigned_bundle(&export_dir(), &models).expect("copy dev bundle");

    let store = empty_store("unsigned");
    let mut context = ScanContext::open_with_model(
        &store,
        komainu_av_ml::RetrievalParams::default(),
        Some(&models),
        None,
    )
    .expect("context with dev bundle");

    let file = temp_file(b"unsigned model wiring probe");
    let request = request_for(fd_meta(&file).expect("meta"));
    let response =
        scan_fd(&file, &request, &mut context, Instant::now()).expect("scan with dev bundle");
    match response {
        WorkerResponse::Scanned {
            calibrated,
            enforce_eligible,
            ..
        } => {
            // The exported dev bundle is calibrated but unsigned: scoring
            // runs, blocking stays off.
            assert_eq!(calibrated, Some(true));
            assert_eq!(enforce_eligible, Some(false));
        }
        other => panic!("expected Scanned, got {other:?}"),
    }
}

#[test]
fn corrupt_bundle_is_an_explicit_startup_error() {
    let models = temp_dir("corrupt");
    komainu_av_ml::testkit::copy_unsigned_bundle(&export_dir(), &models).expect("copy dev bundle");
    let payload = models.join("sylence_model_payload.bin");
    let mut bytes = std::fs::read(&payload).expect("payload");
    bytes[0] ^= 0xFF;
    std::fs::write(&payload, bytes).expect("corrupt payload");

    let store = empty_store("corrupt");
    let opened = ScanContext::open_with_model(
        &store,
        komainu_av_ml::RetrievalParams::default(),
        Some(&models),
        None,
    );
    let err = match opened {
        Ok(_) => panic!("a corrupt bundle must not load"),
        Err(err) => err,
    };
    assert!(
        err.contains("model bundle"),
        "error must name the model bundle: {err}"
    );
}

/// Writes the dev bundle plus the audit-only veto model of the unit
/// fixture (research 70c) into `dir`.
fn write_bundle_with_veto(dir: &std::path::Path) {
    komainu_av_ml::testkit::copy_unsigned_bundle_without_veto(&export_dir(), dir)
        .expect("copy dev bundle");
    let fixture: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(
            std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../komainu-av-ml/tests/fixtures/veto_tiny.json"),
        )
        .expect("fixture"),
    )
    .expect("json");
    let model = &fixture["models"][0]["model"];
    let bytes = serde_json::to_vec(model).expect("encode");
    std::fs::write(dir.join("sylence_veto_model.json"), &bytes).expect("veto");
    let sha = {
        use sha2::{Digest as _, Sha256};
        format!("sha256:{:x}", Sha256::digest(&bytes))
    };
    let mpath = dir.join("sylence_model_manifest.json");
    let mut manifest: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&mpath).expect("read")).expect("json");
    manifest["layers"]["store_veto"] = serde_json::json!({
        "path": "sylence_veto_model.json",
        "sha256": sha,
        "feature_schema": model["feature_schema"],
        "model_id": model["model_id"],
    });
    std::fs::write(&mpath, manifest.to_string()).expect("manifest");
}

#[test]
fn shadow_veto_model_is_recorded_without_changing_the_verdict() {
    let plain = temp_dir("veto-plain");
    komainu_av_ml::testkit::copy_unsigned_bundle_without_veto(&export_dir(), &plain)
        .expect("copy dev bundle");
    let shadowed = temp_dir("veto-shadow");
    write_bundle_with_veto(&shadowed);

    let scan = |models: &std::path::Path, tag: &str| {
        let store = empty_store(tag);
        let mut context = ScanContext::open_with_model(
            &store,
            komainu_av_ml::RetrievalParams::default(),
            Some(models),
            None,
        )
        .expect("context");
        let file = temp_file(b"shadow veto wiring probe");
        let request = request_for(fd_meta(&file).expect("meta"));
        match scan_fd(&file, &request, &mut context, Instant::now()).expect("scan") {
            WorkerResponse::Scanned {
                evidence,
                store_score,
                ..
            } => (evidence, store_score),
            other => panic!("expected Scanned, got {other:?}"),
        }
    };
    let (live, live_score) = scan(&plain, "veto-plain");
    let (shadow, shadow_score) = scan(&shadowed, "veto-shadow");

    assert!(live.shadow.is_none());
    let verdict = shadow.shadow.as_ref().expect("shadow verdict recorded");
    assert_eq!(verdict.model_id, "tiny-complex");
    // An empty store has no eligible retrieval and no family: the shadow
    // rule cannot alarm, and the live evidence is untouched.
    assert!(!verdict.alarm);
    assert_eq!(shadow_score, live_score);
    let strip = |mut e: komainu_av_core::ScanEvidence| {
        e.shadow = None;
        e
    };
    assert_eq!(strip(shadow), strip(live));
}
