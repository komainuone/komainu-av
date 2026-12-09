//! `komainu-av model install` / `model info` / `scan --model-dir` wiring
//! tests (issue #8): strict install rules, audit-only fallbacks and the
//! real model identity on verdicts.

use std::io::Write;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};

use komainu_av_cli::Cli;

fn export_dir() -> PathBuf {
    komainu_av_ml::testkit::template_bundle_dir()
}

fn temp_dir(tag: &str) -> PathBuf {
    let dir =
        std::env::temp_dir().join(format!("komainu-av-cli-model-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("temp dir");
    dir
}

fn probe_binary(dir: &Path) -> PathBuf {
    let path = dir.join("probe.elf");
    let mut file = std::fs::File::create(&path).expect("probe");
    file.write_all(b"#!/nothing\n\x7fELF probe payload for model wiring\n")
        .expect("write probe");
    path
}

fn run(args: &[&str]) -> Result<(String, u8), String> {
    let cli = Cli::parse(args.iter().copied()).map_err(|err| err.to_string())?;
    let mut out = String::new();
    let code = cli.run(&mut out).map_err(|err| err.to_string())?;
    Ok((out, code))
}

#[test]
fn signed_bundle_installs_with_pubkey_and_reports_enforce() {
    let source = temp_dir("signed-src");
    let _ring = komainu_av_ml::testkit::write_signed_enforce_bundle(&export_dir(), &source)
        .expect("signed fixture");

    let home = temp_dir("signed-home");
    let models = home.join("models");
    let pubkey = home.join("key.hex");
    std::fs::write(&pubkey, komainu_av_ml::testkit::test_public_key_hex()).expect("pubkey");

    let (out, code) = run(&[
        "model",
        "install",
        source.to_str().unwrap(),
        "--models-dir",
        models.to_str().unwrap(),
        "--pubkey",
        pubkey.to_str().unwrap(),
    ])
    .expect("install succeeds");
    assert_eq!(code, 0, "{out}");
    assert!(out.contains("effective_mode:  enforce"), "{out}");

    // Read-only files, exactly the bundle's (the manifest, the payload and
    // the side models it pins — JSON or binary), no strays.
    let mut names: Vec<String> = std::fs::read_dir(&models)
        .expect("models dir")
        .map(|entry| {
            entry
                .expect("entry")
                .file_name()
                .to_string_lossy()
                .to_string()
        })
        .collect();
    names.sort();
    let installed = komainu_av_ml::Bundle::verify(&models).expect("installed bundle verifies");
    let mut expected = vec![
        "sylence_model_manifest.json".to_owned(),
        "sylence_model_payload.bin".to_owned(),
    ];
    expected.extend(installed.store_model_file().map(str::to_owned));
    expected.extend(installed.veto_model_file().map(str::to_owned));
    expected.sort();
    assert_eq!(names, expected);
    for name in &names {
        let mode = std::fs::metadata(models.join(name))
            .expect("file")
            .permissions()
            .mode();
        assert_eq!(
            mode & 0o777,
            0o444,
            "{name} must be read-only, got {:o}",
            mode & 0o777
        );
    }

    // model info over the installed directory.
    let (info, code) = run(&[
        "model",
        "info",
        "--models-dir",
        models.to_str().unwrap(),
        "--trust-store",
        pubkey.to_str().unwrap(),
    ])
    .expect("info succeeds");
    assert_eq!(code, 0, "{info}");
    assert!(info.contains("effective_mode:  enforce"), "{info}");
    assert!(info.contains("signature:       verified"), "{info}");
}

#[test]
fn unsigned_bundle_requires_explicit_flag_and_stays_audit_only() {
    let source = temp_dir("unsigned-src");
    komainu_av_ml::testkit::copy_unsigned_bundle(&export_dir(), &source).expect("dev fixture");

    let home = temp_dir("unsigned-home");
    let models = home.join("models");

    let err = run(&[
        "model",
        "install",
        source.to_str().unwrap(),
        "--models-dir",
        models.to_str().unwrap(),
    ])
    .expect_err("unsigned install without the flag must fail");
    assert!(err.contains("--allow-unsigned"), "{err}");

    let (out, code) = run(&[
        "model",
        "install",
        source.to_str().unwrap(),
        "--models-dir",
        models.to_str().unwrap(),
        "--allow-unsigned",
    ])
    .expect("unsigned install with the flag succeeds");
    assert_eq!(code, 0, "{out}");
    assert!(out.contains("effective_mode:  audit_only"), "{out}");

    let (info, code) =
        run(&["model", "info", "--models-dir", models.to_str().unwrap()]).expect("info succeeds");
    assert_eq!(code, 0, "{info}");
    assert!(info.contains("effective_mode:  audit_only"), "{info}");
}

#[test]
fn signed_bundle_with_wrong_key_is_rejected() {
    let source = temp_dir("wrong-src");
    let _ring = komainu_av_ml::testkit::write_signed_enforce_bundle(&export_dir(), &source)
        .expect("signed fixture");

    let home = temp_dir("wrong-home");
    let models = home.join("models");
    let wrong_key = home.join("wrong.hex");
    std::fs::write(&wrong_key, "11".repeat(32)).expect("wrong key");

    let err = run(&[
        "model",
        "install",
        source.to_str().unwrap(),
        "--models-dir",
        models.to_str().unwrap(),
        "--pubkey",
        wrong_key.to_str().unwrap(),
    ])
    .expect_err("wrong key must fail");
    assert!(err.contains("signature"), "{err}");
    assert!(!models.exists(), "nothing may be installed on failure");
}

#[test]
fn executable_and_extra_files_are_rejected() {
    let base = temp_dir("exec-src");
    komainu_av_ml::testkit::copy_unsigned_bundle(&export_dir(), &base).expect("dev fixture");

    let home = temp_dir("exec-home");
    let models = home.join("models");

    // Executable payload.
    let exec_src = base.join("exec");
    komainu_av_ml::testkit::copy_unsigned_bundle(&export_dir(), &exec_src).expect("dev fixture");
    let payload = exec_src.join("sylence_model_payload.bin");
    let mut mode = std::fs::metadata(&payload).expect("payload").permissions();
    mode.set_mode(0o755);
    std::fs::set_permissions(&payload, mode).expect("chmod");
    let err = run(&[
        "model",
        "install",
        exec_src.to_str().unwrap(),
        "--models-dir",
        models.to_str().unwrap(),
        "--allow-unsigned",
    ])
    .expect_err("executable payload must fail");
    assert!(err.contains("executable"), "{err}");

    // Extra file next to the manifest.
    let extra_src = base.join("extra");
    komainu_av_ml::testkit::copy_unsigned_bundle(&export_dir(), &extra_src).expect("dev fixture");
    std::fs::write(extra_src.join("notes.txt"), b"not allowed").expect("extra");
    let err = run(&[
        "model",
        "install",
        extra_src.to_str().unwrap(),
        "--models-dir",
        models.to_str().unwrap(),
        "--allow-unsigned",
    ])
    .expect_err("extra file must fail");
    assert!(err.contains("unexpected file"), "{err}");
}

#[test]
fn reinstall_replaces_the_previous_bundle_atomically() {
    let source = temp_dir("reinstall-src");
    komainu_av_ml::testkit::copy_unsigned_bundle(&export_dir(), &source).expect("dev fixture");

    let home = temp_dir("reinstall-home");
    let models = home.join("models");

    for _round in 0..2 {
        let (out, code) = run(&[
            "model",
            "install",
            source.to_str().unwrap(),
            "--models-dir",
            models.to_str().unwrap(),
            "--allow-unsigned",
            "--json",
        ])
        .expect("install succeeds");
        assert_eq!(code, 0, "{out}");
        let parsed: serde_json::Value = serde_json::from_str(out.trim()).expect("json");
        assert_eq!(parsed["installed"], serde_json::json!(true));
        // No staging or backup leftovers next to the target.
        let strays: Vec<String> = std::fs::read_dir(&home)
            .expect("home")
            .map(|entry| {
                entry
                    .expect("entry")
                    .file_name()
                    .to_string_lossy()
                    .to_string()
            })
            .filter(|name| name.starts_with('.') || name.contains("prev-"))
            .collect();
        assert!(strays.is_empty(), "leftovers: {strays:?}");
    }
}

#[test]
fn scan_with_model_dir_reports_the_bundle_identity() {
    let models = temp_dir("scan-model");
    komainu_av_ml::testkit::copy_unsigned_bundle(&export_dir(), &models).expect("dev fixture");
    let bundle = komainu_av_ml::Bundle::verify(&models).expect("dev fixture verifies");

    let probe = probe_binary(&temp_dir("scan-probe"));
    let (out, code) = run(&[
        "scan",
        probe.to_str().unwrap(),
        "--model-dir",
        models.to_str().unwrap(),
        "--json",
    ])
    .expect("scan succeeds");
    assert_eq!(
        code,
        komainu_av_cli::exit_code_for(&komainu_av_core::Decision::Unknown),
        "an unknown probe keeps its documented exit code"
    );
    let verdict: serde_json::Value = serde_json::from_str(out.trim()).expect("json");
    assert_eq!(
        verdict["model_digest"].as_str().expect("digest"),
        bundle.identity_digest(),
        "the verdict must carry the bundle identity, not the baseline"
    );
    assert!(bundle.store_model.is_some());
    assert_ne!(
        bundle.identity_digest(),
        bundle.manifest.model_digest,
        "the identity covers the store meta model"
    );
}

#[test]
fn model_info_fails_cleanly_without_a_bundle() {
    let home = temp_dir("empty-home");
    let err = run(&[
        "model",
        "info",
        "--models-dir",
        home.join("models").to_str().unwrap(),
    ])
    .expect_err("missing bundle must fail");
    assert!(err.contains("no model bundle"), "{err}");
}

#[test]
fn bundle_with_shadow_veto_model_installs_and_reports_it() {
    // Production bundle plus the audit-only veto model of the unit fixture
    // (research 70c): `model install` must accept the pinned extra file
    // and `model info` must name the shadow model.
    let source = temp_dir("veto-src");
    komainu_av_ml::testkit::copy_unsigned_bundle_without_veto(&export_dir(), &source)
        .expect("dev fixture");
    let fixture: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(
            Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../komainu-av-ml/tests/fixtures/veto_tiny.json"),
        )
        .expect("fixture"),
    )
    .expect("json");
    let model = &fixture["models"][0]["model"];
    let bytes = serde_json::to_vec(model).expect("encode");
    std::fs::write(source.join("sylence_veto_model.json"), &bytes).expect("veto");
    let sha = {
        use sha2::{Digest as _, Sha256};
        format!("sha256:{:x}", Sha256::digest(&bytes))
    };
    let mpath = source.join("sylence_model_manifest.json");
    let mut manifest: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&mpath).expect("read")).expect("json");
    manifest["layers"]["store_veto"] = serde_json::json!({
        "path": "sylence_veto_model.json",
        "sha256": sha,
        "feature_schema": model["feature_schema"],
        "model_id": model["model_id"],
    });
    std::fs::write(&mpath, manifest.to_string()).expect("manifest");

    let home = temp_dir("veto-home");
    let models = home.join("models");
    let (out, code) = run(&[
        "model",
        "install",
        source.to_str().unwrap(),
        "--models-dir",
        models.to_str().unwrap(),
        "--allow-unsigned",
    ])
    .expect("install succeeds");
    assert_eq!(code, 0, "{out}");
    assert!(
        out.contains("shadow_model:    tiny-complex (audit only"),
        "{out}"
    );
    assert!(out.contains("effective_mode:  audit_only"), "{out}");
    assert!(models.join("sylence_veto_model.json").is_file());

    let (info, _) =
        run(&["model", "info", "--models-dir", models.to_str().unwrap()]).expect("info succeeds");
    assert!(info.contains("shadow_model:    tiny-complex"), "{info}");
    let _ = std::fs::remove_dir_all(&source);
    let _ = std::fs::remove_dir_all(&home);
}

/// Adds the complex tiny veto model as a JSON side model to the bundle in
/// `dir` and returns the directory.
fn with_tiny_veto(dir: PathBuf) -> PathBuf {
    let fixture: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(
            Path::new(env!("CARGO_MANIFEST_DIR"))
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
    dir
}

#[test]
fn converted_binary_bundle_installs_scans_and_reports_its_identity() {
    // The compact `KAVS` / `KAVV` side models are a regular bundle for the
    // CLI: `model install` accepts exactly its files, `model info` names
    // the converted store model and the shadow model, and a scan reports
    // the identity of the converted bundle.
    let source = temp_dir("convert-src");
    komainu_av_ml::testkit::copy_unsigned_bundle_without_veto(&export_dir(), &source)
        .expect("dev fixture");
    let source = with_tiny_veto(source);
    let binary = temp_dir("convert-binary");
    let report =
        komainu_av_ml::convert_bundle(&source, &binary, &komainu_av_ml::ConvertOptions::default())
            .expect("converts");
    assert!(report.files.iter().any(|file| file.changed));

    let home = temp_dir("convert-home");
    let models = home.join("models");
    let (out, code) = run(&[
        "model",
        "install",
        binary.to_str().unwrap(),
        "--models-dir",
        models.to_str().unwrap(),
        "--allow-unsigned",
    ])
    .expect("install succeeds");
    assert_eq!(code, 0, "{out}");
    assert!(models.join("komainu_av_store.bin").is_file(), "{out}");
    assert!(models.join("komainu_av_veto.bin").is_file(), "{out}");
    assert!(!models.join("sylence_store_model.json").exists());

    let (info, code) =
        run(&["model", "info", "--models-dir", models.to_str().unwrap()]).expect("info succeeds");
    assert_eq!(code, 0, "{info}");
    assert!(
        info.contains("shadow_model:    tiny-complex (audit only"),
        "{info}"
    );
    let store = report
        .files
        .iter()
        .find(|file| file.role == komainu_av_ml::FileRole::StoreModel)
        .expect("store model converted");
    assert!(info.contains(&store.output_sha256), "{info}");
    assert!(
        info.contains(&format!("identity:        {}", report.identity_after)),
        "{info}"
    );

    let probe = probe_binary(&temp_dir("convert-probe"));
    let (out, _) = run(&[
        "scan",
        probe.to_str().unwrap(),
        "--model-dir",
        models.to_str().unwrap(),
        "--json",
    ])
    .expect("scan succeeds");
    let verdict: serde_json::Value = serde_json::from_str(out.trim()).expect("json");
    assert_eq!(
        verdict["model_digest"].as_str().expect("digest"),
        report.identity_after,
        "the verdict carries the identity of the converted bundle"
    );
    let _ = std::fs::remove_dir_all(&source);
    let _ = std::fs::remove_dir_all(&binary);
    let _ = std::fs::remove_dir_all(&home);
}
