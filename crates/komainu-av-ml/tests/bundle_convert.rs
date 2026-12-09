//! Conversion of a bundle's JSON side models into the binary `KAVS` / `KAVV`
//! form (`komainu_av_ml::convert`): the result is a complete bundle that
//! verifies, loads through the production path and scores exactly like its
//! source.

use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use komainu_av_ml::convert::{convert_bundle, ConvertError, ConvertOptions, FileRole};
use komainu_av_ml::manifest::{EnforcementMode, MANIFEST_FILE};
use komainu_av_ml::signing::SignatureStatus;
use komainu_av_ml::store_model::{
    StoreFeatureSchema, STORE_BIN_FILE, STORE_BIN_MAGIC, STORE_FEATURE_SCHEMA_V4,
    STORE_MODEL_FORMAT,
};
use komainu_av_ml::testkit::{
    copy_unsigned_bundle, template_bundle_dir, write_signed_enforce_bundle, TEST_KEY_ID,
};
use komainu_av_ml::veto::{VETO_BIN_FILE, VETO_BIN_MAGIC};
use komainu_av_ml::Bundle;
use serde_json::Value;
use sha2::{Digest as ShaDigest, Sha256};

/// A private copy of the template bundle per test, removed when the test ends.
struct Fixture {
    root: PathBuf,
    source: PathBuf,
}

impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.root);
    }
}

fn fixture(name: &str) -> Fixture {
    let nonce = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("clock after epoch")
        .as_nanos();
    let root = std::env::temp_dir().join(format!("komainu-av-convert-{name}-{nonce}"));
    let source = root.join("source");
    copy_unsigned_bundle(&template_bundle_dir(), &source).expect("copy template");
    Fixture { root, source }
}

fn sha256(bytes: &[u8]) -> String {
    format!("sha256:{:x}", Sha256::digest(bytes))
}

fn names(dir: &Path) -> Vec<String> {
    let mut names: Vec<String> = std::fs::read_dir(dir)
        .expect("read dir")
        .map(|entry| {
            entry
                .expect("entry")
                .file_name()
                .to_string_lossy()
                .into_owned()
        })
        .collect();
    names.sort();
    names
}

fn file(role: FileRole, report: &komainu_av_ml::ConvertReport) -> &komainu_av_ml::ConvertedFile {
    report
        .files
        .iter()
        .find(|file| file.role == role)
        .expect("role present")
}

/// Merges `fields` into `layers.<layer>` of the manifest in `dir`.
fn patch_layer(dir: &Path, layer: &str, fields: Value) {
    let path = dir.join(MANIFEST_FILE);
    let mut manifest: Value =
        serde_json::from_str(&std::fs::read_to_string(&path).expect("read manifest"))
            .expect("manifest parses");
    let layers = manifest["layers"]
        .as_object_mut()
        .expect("layers is an object");
    // A layer the template does not declare (a veto model) is created.
    let target = layers
        .entry(layer)
        .or_insert_with(|| Value::Object(Default::default()));
    let target = target.as_object_mut().expect("layer is an object");
    for (key, value) in fields.as_object().expect("fields object") {
        target.insert(key.clone(), value.clone());
    }
    std::fs::write(path, serde_json::to_vec_pretty(&manifest).expect("encode")).expect("write");
}

/// Replaces the store meta model of the bundle in `dir` by a small JSON one,
/// so the tests do not depend on the form of the template bundle.
fn install_json_store_model(dir: &Path) {
    let model = serde_json::json!({
        "format": STORE_MODEL_FORMAT,
        "feature_schema": STORE_FEATURE_SCHEMA_V4,
        "feature_names": StoreFeatureSchema::V4.feature_names(),
        "platt_a": 0.5853352574282641,
        "platt_b": 0.32185740932415263,
        "provenance": {"note": "dropped by the binary form"},
        "trees": [[
            {"kind": 1, "feature": 319, "threshold": 60.0, "left": 1, "right": 2},
            {"kind": 0, "feature": 0, "left": 65535, "right": 65535, "leaf_value": -1.5},
            {"kind": 0, "feature": 0, "left": 65535, "right": 65535, "leaf_value": 0.25}
        ]],
    });
    let bytes = serde_json::to_vec(&model).expect("encode");
    std::fs::write(dir.join("sylence_store_model.json"), &bytes).expect("write store model");
    patch_layer(
        dir,
        "store_meta",
        serde_json::json!({
            "path": "sylence_store_model.json",
            "sha256": sha256(&bytes),
            "feature_schema": STORE_FEATURE_SCHEMA_V4,
            "platt_a": model["platt_a"],
            "platt_b": model["platt_b"],
        }),
    );
}

/// Adds the complex tiny veto model (`tests/fixtures/veto_tiny.json`) to the
/// bundle in `dir` as JSON.
fn install_json_veto_model(dir: &Path) {
    let fixture = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/veto_tiny.json");
    let fx: Value = serde_json::from_str(&std::fs::read_to_string(fixture).expect("fixture"))
        .expect("fixture parses");
    let model = fx["models"][0]["model"].clone();
    assert_eq!(model["feature_schema"], STORE_FEATURE_SCHEMA_V4);
    let bytes = serde_json::to_vec(&model).expect("encode");
    std::fs::write(dir.join("sylence_veto_model.json"), &bytes).expect("write veto model");
    patch_layer(
        dir,
        "store_veto",
        serde_json::json!({
            "path": "sylence_veto_model.json",
            "sha256": sha256(&bytes),
            "feature_schema": model["feature_schema"],
            "model_id": model["model_id"],
        }),
    );
}

fn convert(source: &Path, output: &Path) -> Result<komainu_av_ml::ConvertReport, ConvertError> {
    convert_bundle(source, output, &ConvertOptions::default())
}

/// Deterministic probe vectors, so both bundles score the same inputs.
fn probes() -> Vec<Vec<f64>> {
    let mut state = 0x9E37_79B9_7F4A_7C15u64;
    (0..64)
        .map(|round| {
            (0..321)
                .map(|i| {
                    state ^= state << 13;
                    state ^= state >> 7;
                    state ^= state << 17;
                    (state >> 11) as f64 / (1u64 << 53) as f64 * 20.0 - 10.0
                        + (round * 7 + i) as f64 * 1e-3
                })
                .collect()
        })
        .collect()
}

#[test]
fn json_side_models_become_binary_and_the_bundle_still_verifies() {
    let fx = fixture("json-to-binary");
    install_json_store_model(&fx.source);
    install_json_veto_model(&fx.source);
    let source_names = names(&fx.source);
    assert!(source_names.contains(&"sylence_store_model.json".to_owned()));
    let source_store =
        std::fs::read(fx.source.join("sylence_store_model.json")).expect("source store model");
    let output = fx.root.join("out");

    let report = convert(&fx.source, &output).expect("converts");

    // A complete bundle and nothing else: the JSON models are gone.
    let mut expected = vec![
        MANIFEST_FILE.to_owned(),
        "sylence_model_payload.bin".to_owned(),
    ];
    expected.extend([STORE_BIN_FILE.to_owned(), VETO_BIN_FILE.to_owned()]);
    expected.sort();
    assert_eq!(names(&output), expected);
    assert!(std::fs::read(output.join(STORE_BIN_FILE))
        .expect("read")
        .starts_with(STORE_BIN_MAGIC));
    assert!(std::fs::read(output.join(VETO_BIN_FILE))
        .expect("read")
        .starts_with(VETO_BIN_MAGIC));
    for name in names(&output) {
        let mode = std::fs::metadata(output.join(&name))
            .expect("metadata")
            .permissions()
            .mode();
        assert_eq!(mode & 0o777, 0o644, "{name}");
    }

    let bundle = Bundle::verify(&output).expect("binary bundle verifies");
    assert_eq!(bundle.store_model_file(), Some(STORE_BIN_FILE));
    assert_eq!(bundle.veto_model_file(), Some(VETO_BIN_FILE));
    let manifest: Value = serde_json::from_str(
        &std::fs::read_to_string(output.join(MANIFEST_FILE)).expect("manifest"),
    )
    .expect("manifest parses");
    for (layer, file) in [
        ("store_meta", STORE_BIN_FILE),
        ("store_veto", VETO_BIN_FILE),
    ] {
        assert_eq!(manifest["layers"][layer]["path"], file);
        assert_eq!(
            manifest["layers"][layer]["format"],
            if layer == "store_meta" {
                "KAVS v1"
            } else {
                "KAVV v1"
            }
        );
        assert_eq!(
            manifest["layers"][layer]["sha256"],
            sha256(&std::fs::read(output.join(file)).expect("file"))
        );
    }

    let store = file(FileRole::StoreModel, &report);
    let veto = file(FileRole::VetoModel, &report);
    assert_eq!(store.source_name, "sylence_store_model.json");
    assert_eq!(store.output_name, STORE_BIN_FILE);
    assert!(store.changed && store.output_bytes < store.source_bytes);
    assert_eq!(veto.source_name, "sylence_veto_model.json");
    assert!(veto.changed);
    let payload = file(FileRole::Payload, &report);
    assert!(!payload.changed);
    assert_eq!(payload.output_sha256, bundle.manifest.payload.sha256);
    assert!(!report.signature_dropped);
    assert_ne!(report.identity_before, report.identity_after);

    // The source bundle is read, never written.
    assert_eq!(names(&fx.source), source_names);
    assert_eq!(
        std::fs::read(fx.source.join("sylence_store_model.json")).expect("source store model"),
        source_store
    );
}

#[test]
fn scores_are_identical_before_and_after_the_conversion() {
    let fx = fixture("scores");
    install_json_store_model(&fx.source);
    install_json_veto_model(&fx.source);
    let output = fx.root.join("out");
    convert(&fx.source, &output).expect("converts");

    let source = Bundle::verify(&fx.source).expect("source verifies");
    let converted = Bundle::verify(&output).expect("converted verifies");
    assert_eq!(
        converted.manifest.payload.sha256,
        source.manifest.payload.sha256
    );
    assert_eq!(converted.effective_mode(), source.effective_mode());
    let source_store = source.store_model.as_ref().expect("store model");
    let converted_store = converted.store_model.as_ref().expect("store model");
    let source_veto = source.veto_model.as_ref().expect("veto model");
    let converted_veto = converted.veto_model.as_ref().expect("veto model");
    assert_eq!(converted_veto.model_id(), source_veto.model_id());
    for x in probes() {
        assert_eq!(
            converted_store.probability(&x).to_bits(),
            source_store.probability(&x).to_bits()
        );
        assert_eq!(
            converted_veto.logit(&x).to_bits(),
            source_veto.logit(&x).to_bits()
        );
    }
}

#[test]
fn signed_bundle_is_refused_unless_the_signature_may_be_dropped() {
    let fx = fixture("signed");
    let plain = fx.root.join("plain");
    copy_unsigned_bundle(&template_bundle_dir(), &plain).expect("copy template");
    install_json_store_model(&plain);
    let signed = fx.root.join("signed");
    let ring = write_signed_enforce_bundle(&plain, &signed).expect("signed fixture");
    assert_eq!(
        Bundle::verify_signed(&signed, &ring)
            .expect("signature verifies")
            .effective_mode(),
        EnforcementMode::Enforce
    );

    let output = fx.root.join("out");
    assert!(matches!(
        convert(&signed, &output),
        Err(ConvertError::Signed {
            key_id: Some(key)
        }) if key == TEST_KEY_ID
    ));
    assert!(!output.exists(), "nothing is written for a refused bundle");

    let report = convert_bundle(
        &signed,
        &output,
        &ConvertOptions {
            drop_signature: true,
        },
    )
    .expect("converts with the signature dropped");
    assert!(report.signature_dropped);
    let converted = Bundle::verify(&output).expect("converted verifies");
    assert_eq!(converted.signature_status, SignatureStatus::Unsigned);
    assert_eq!(converted.manifest.signature.value, None);
    assert_eq!(converted.manifest.signature.key_id, None);
    assert_eq!(converted.manifest.signature.status, "unsigned_dev");
    // The policy block is the signed bundle's, but without a verified
    // signature it can never reach enforce mode.
    assert_eq!(converted.manifest.policy.default_mode, "enforce");
    assert_eq!(converted.effective_mode(), EnforcementMode::AuditOnly);
    assert!(Bundle::verify_signed(&output, &ring).is_err());
}

#[test]
fn already_binary_side_models_keep_a_valid_signature() {
    let fx = fixture("already-binary");
    install_json_store_model(&fx.source);
    let binary = fx.root.join("binary");
    convert(&fx.source, &binary).expect("converts");
    let signed = fx.root.join("signed");
    let ring = write_signed_enforce_bundle(&binary, &signed).expect("signed fixture");

    let output = fx.root.join("out");
    let report = convert(&signed, &output).expect("a no-op conversion needs no signature drop");
    assert!(!report.signature_dropped);
    assert!(report.files.iter().all(|file| !file.changed));
    let converted = Bundle::verify_signed(&output, &ring).expect("signature still verifies");
    assert_eq!(converted.effective_mode(), EnforcementMode::Enforce);
}

#[test]
fn output_directory_rules() {
    let fx = fixture("output-rules");
    let output_error = |result: Result<komainu_av_ml::ConvertReport, ConvertError>,
                        needle: &str| match result {
        Err(ConvertError::Output { message, .. }) => {
            assert!(message.contains(needle), "{message:?} lacks {needle:?}")
        }
        other => panic!("expected an output error containing {needle:?}, got {other:?}"),
    };

    // A non-empty directory is refused and left alone.
    let source_names = names(&fx.source);
    let occupied = fx.root.join("occupied");
    std::fs::create_dir_all(&occupied).expect("mkdir");
    std::fs::write(occupied.join("keep.txt"), b"keep").expect("write");
    output_error(convert(&fx.source, &occupied), "not empty");
    assert_eq!(names(&occupied), ["keep.txt"]);
    // Neither is a regular file.
    let plain_file = fx.root.join("file");
    std::fs::write(&plain_file, b"not a directory").expect("write");
    output_error(convert(&fx.source, &plain_file), "not a directory");
    // Nor the source bundle itself or a directory inside it.
    output_error(convert(&fx.source, &fx.source), "must not be");
    output_error(
        convert(&fx.source, &fx.source.join("nested")),
        "must not be",
    );
    assert_eq!(names(&fx.source), source_names, "the source is left alone");

    // An existing empty directory is used as is.
    let empty = fx.root.join("empty");
    std::fs::create_dir_all(&empty).expect("mkdir");
    let report = convert(&fx.source, &empty).expect("converts into the empty directory");
    // The report lists the payload and the side models; the manifest is not
    // one of its entries.
    assert_eq!(names(&empty).len(), report.files.len() + 1);
}

#[test]
fn bundle_without_store_meta_has_nothing_to_convert() {
    let fx = fixture("no-store-model");
    let manifest_path = fx.source.join(MANIFEST_FILE);
    let mut manifest: Value =
        serde_json::from_str(&std::fs::read_to_string(&manifest_path).expect("manifest"))
            .expect("manifest parses");
    let layers = manifest["layers"].as_object_mut().expect("layers");
    let removed = ["store_meta", "store_veto"]
        .into_iter()
        .filter_map(|layer| {
            layers
                .remove(layer)
                .and_then(|value| value["path"].as_str().map(str::to_owned))
        })
        .collect::<Vec<_>>();
    assert!(!removed.is_empty(), "the template declares a store model");
    std::fs::write(manifest_path, manifest.to_string()).expect("write manifest");
    for name in &removed {
        std::fs::remove_file(fx.source.join(name)).expect("remove side model");
    }
    Bundle::verify(&fx.source).expect("bundle without side models verifies");

    let output = fx.root.join("out");
    assert!(matches!(
        convert(&fx.source, &output),
        Err(ConvertError::NothingToConvert)
    ));
    assert!(!output.exists());
}

#[test]
fn converting_a_converted_bundle_changes_nothing() {
    let fx = fixture("idempotent");
    let once = fx.root.join("once");
    let twice = fx.root.join("twice");
    let first = convert(&fx.source, &once).expect("converts");
    let second = convert(&once, &twice).expect("converts again");

    assert!(second.files.iter().all(|file| !file.changed));
    assert_eq!(second.identity_before, second.identity_after);
    assert_eq!(first.identity_after, second.identity_after);
    assert_eq!(names(&once), names(&twice));
    for name in names(&once) {
        assert_eq!(
            std::fs::read(once.join(&name)).expect("read"),
            std::fs::read(twice.join(&name)).expect("read"),
            "{name}"
        );
    }
}
