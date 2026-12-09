//! Audit-only veto model (research 70): forward-pass parity with PyTorch,
//! bundle integrity and the guarantee that the shadow score never changes
//! the live decision.
//!
//! `tests/fixtures/veto_tiny.json` is produced by
//! `python3 training/export/build_veto_model.py tiny`: two small random
//! networks (complex and real ablation) evaluated by PyTorch in float64.

use std::path::{Path, PathBuf};

use komainu_av_core::{ReferenceLabel, Score};
use komainu_av_digest::Digest;
use komainu_av_ml::manifest::EnforcementMode;
use komainu_av_ml::store_model::{StoreEvidence, StoreFeatureSchema};
use komainu_av_ml::veto::{VetoModel, VETO_MODEL_FORMAT};
use komainu_av_ml::{
    compose_with_store, compose_with_store_veto, retrieve, shadow_alarm, Bundle,
    CalibratedThresholds, ReferenceIndex, RetrievalParams, StoreContext,
};
use komainu_av_store::ReferenceRecord;
use serde_json::Value;

const N_FEATURES: usize = 321;

fn fixture() -> Value {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/veto_tiny.json");
    serde_json::from_str(&std::fs::read_to_string(path).expect("read fixture")).expect("json")
}

fn export_dir() -> PathBuf {
    komainu_av_ml::testkit::template_bundle_dir()
}

fn case_features(columns: &[usize], x: &[Value]) -> Vec<f64> {
    let mut v = vec![0.0; N_FEATURES];
    for (c, value) in columns.iter().zip(x) {
        v[*c] = value.as_f64().unwrap_or(f64::NAN);
    }
    v
}

fn tiny_model(index: usize) -> (Value, VetoModel) {
    let fx = fixture();
    let entry = fx["models"][index].clone();
    let bytes = serde_json::to_vec(&entry["model"]).expect("encode");
    let model = VetoModel::from_json_bytes(&bytes).expect("tiny model parses");
    (fx, model)
}

#[test]
fn tiny_models_match_pytorch_float64() {
    for index in 0..2 {
        let (fx, model) = tiny_model(index);
        let columns: Vec<usize> = fx["columns"]
            .as_array()
            .expect("columns")
            .iter()
            .map(|c| c.as_u64().expect("col") as usize)
            .collect();
        let entry = &fx["models"][index];
        for (i, case) in fx["cases"].as_array().expect("cases").iter().enumerate() {
            let x = case_features(&columns, case["x"].as_array().expect("x"));
            let live = case["live_logit"].as_f64().expect("live");
            let want_l2 = entry["expected_l2"][i].as_f64().expect("l2");
            let want_fused = entry["expected_fused"][i].as_f64().expect("fused");
            let l2 = model.logit(&x);
            let fused = model.fuse(live, l2);
            assert!(
                (l2 - want_l2).abs() < 1e-9,
                "model {index} case {i}: l2 {l2} != {want_l2}"
            );
            assert!(
                (fused - want_fused).abs() < 1e-9,
                "model {index} case {i}: fused {fused} != {want_fused}"
            );
            assert!(fused <= live + 1e-12, "veto must never raise the score");
        }
    }
}

#[test]
fn invalid_veto_models_are_rejected() {
    let fx = fixture();
    let good = fx["models"][0]["model"].clone();
    let reject = |mutate: &dyn Fn(&mut Value), what: &str| {
        let mut m = good.clone();
        mutate(&mut m);
        let bytes = serde_json::to_vec(&m).expect("encode");
        assert!(
            VetoModel::from_json_bytes(&bytes).is_err(),
            "{what} must be rejected"
        );
    };
    reject(&|m| m["format"] = Value::from("other"), "format");
    reject(
        &|m| m["feature_schema"] = Value::from("store-evidence-v9"),
        "schema",
    );
    reject(
        &|m| m["columns"][0] = Value::from(N_FEATURES),
        "column out of range",
    );
    reject(
        &|m| m["columns"][1] = m["columns"][0].clone(),
        "duplicate column",
    );
    reject(
        &|m| m["preprocess"]["scale"][0] = Value::from(0.0),
        "zero scale",
    );
    reject(
        &|m| {
            m["members"][0]["enc_mag"]["w0"]
                .as_array_mut()
                .expect("w0")
                .pop();
        },
        "short weight block",
    );
    reject(
        &|m| {
            m["members"][0]
                .as_object_mut()
                .expect("member")
                .remove("enc_phase");
        },
        "complex member without phase encoder",
    );
    reject(&|m| m["alpha"] = Value::from(0.0), "alpha 0");
    reject(&|m| m["model_id"] = Value::from("bad id"), "model id");
    reject(&|m| m["members"] = Value::Array(vec![]), "empty ensemble");
    reject(&|m| m["unexpected"] = Value::from(1), "unknown field");
}

/// Writes the production bundle plus a veto model into `dir` and returns
/// the manifest path.
fn bundle_with_veto(dir: &Path, model: &Value) -> PathBuf {
    let _ = std::fs::remove_dir_all(dir);
    komainu_av_ml::testkit::copy_unsigned_bundle_without_veto(&export_dir(), dir).expect("copy");
    let bytes = serde_json::to_vec(model).expect("encode");
    std::fs::write(dir.join("sylence_veto_model.json"), &bytes).expect("write veto");
    let sha = {
        use sha2::{Digest as _, Sha256};
        format!("sha256:{:x}", Sha256::digest(&bytes))
    };
    let mpath = dir.join("sylence_model_manifest.json");
    let mut manifest: Value =
        serde_json::from_str(&std::fs::read_to_string(&mpath).expect("read")).expect("json");
    manifest["layers"]["store_veto"] = serde_json::json!({
        "path": "sylence_veto_model.json",
        "sha256": sha,
        "feature_schema": model["feature_schema"],
        "model_id": model["model_id"],
    });
    std::fs::write(&mpath, manifest.to_string()).expect("write manifest");
    mpath
}

#[test]
fn bundle_loads_and_pins_the_veto_model() {
    let fx = fixture();
    let model = fx["models"][0]["model"].clone();
    let tmp = std::env::temp_dir().join(format!("sylence-veto-bundle-{}", std::process::id()));
    let plain = {
        let p = std::env::temp_dir().join(format!("sylence-veto-plain-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&p);
        komainu_av_ml::testkit::copy_unsigned_bundle_without_veto(&export_dir(), &p).expect("copy");
        let b = Bundle::verify(&p).expect("production bundle");
        let _ = std::fs::remove_dir_all(&p);
        b
    };
    assert!(plain.veto_model.is_none());

    let mpath = bundle_with_veto(&tmp, &model);
    let bundle = Bundle::verify(&tmp).expect("bundle with veto verifies");
    let veto = bundle.veto_model.as_ref().expect("veto loaded");
    assert_eq!(veto.model_id(), "tiny-complex");
    assert_eq!(veto.schema(), StoreFeatureSchema::V4);
    // The veto model is part of the scoring identity and of the signed
    // message; the live decision path is otherwise the same bundle.
    assert_ne!(bundle.identity_digest(), plain.identity_digest());
    assert_ne!(
        komainu_av_ml::signing::canonical_message(&bundle.manifest),
        komainu_av_ml::signing::canonical_message(&plain.manifest)
    );
    assert_eq!(bundle.effective_mode(), plain.effective_mode());

    // Tampered veto file.
    let vpath = tmp.join("sylence_veto_model.json");
    let original = std::fs::read(&vpath).expect("read");
    let mut tampered = original.clone();
    let at = tampered.len() / 2;
    tampered[at] = if tampered[at] == b'1' { b'2' } else { b'1' };
    std::fs::write(&vpath, &tampered).expect("write");
    let err = Bundle::verify(&tmp).expect_err("tampered veto model");
    assert!(err.to_string().contains("veto model sha256"), "{err}");
    std::fs::write(&vpath, &original).expect("restore");

    // Manifest disagreeing on the model id, a path outside the bundle, and
    // a veto block without a store meta model are all refused.
    let text = std::fs::read_to_string(&mpath).expect("read");
    let mut manifest: Value = serde_json::from_str(&text).expect("json");
    manifest["layers"]["store_veto"]["model_id"] = Value::from("other-id");
    std::fs::write(&mpath, manifest.to_string()).expect("write");
    assert!(Bundle::verify(&tmp).is_err(), "model_id mismatch");
    let mut manifest: Value = serde_json::from_str(&text).expect("json");
    manifest["layers"]["store_veto"]["path"] = Value::from("../sylence_veto_model.json");
    std::fs::write(&mpath, manifest.to_string()).expect("write");
    assert!(Bundle::verify(&tmp).is_err(), "path traversal");
    let mut manifest: Value = serde_json::from_str(&text).expect("json");
    manifest["layers"]
        .as_object_mut()
        .expect("layers")
        .remove("store_meta");
    std::fs::write(&mpath, manifest.to_string()).expect("write");
    let err = Bundle::verify(&tmp).expect_err("veto without store meta");
    assert!(err.to_string().contains("store_meta"), "{err}");
    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn shadow_score_never_changes_the_live_decision() {
    let fx = fixture();
    let model = fx["models"][0]["model"].clone();
    let tmp = std::env::temp_dir().join(format!("sylence-veto-e2e-{}", std::process::id()));
    bundle_with_veto(&tmp, &model);
    let bundle = Bundle::verify(&tmp).expect("bundle with veto verifies");
    let store_model = bundle.store_model.as_ref().expect("store model");
    let veto = bundle.veto_model.as_ref().expect("veto model");

    let mal_ref: Digest = "96:AbCdExGhIjKlYnOpQrZStUvW1Yz019345:AbCdExGhIjKlYn9p"
        .parse()
        .expect("ref");
    let ben_ref: Digest = "96:ZyXwVuTsRqPoNmLkJiHgFeDcBa987654:ZyXwVuTsRqPoNmLk"
        .parse()
        .expect("ref");
    let records = vec![
        ReferenceRecord {
            reference_id: "mal-ref".to_owned(),
            ssdeep_digest: mal_ref,
            label: ReferenceLabel::Malicious,
            family_or_project: "VetoTestFam".to_owned(),
            label_confidence: Score::new(1.0).expect("score"),
            source_manifest: "unit".to_owned(),
            available_at: 0,
            revoked_at: None,
        },
        ReferenceRecord {
            reference_id: "ben-ref".to_owned(),
            ssdeep_digest: ben_ref,
            label: ReferenceLabel::Benign,
            family_or_project: "coreutils".to_owned(),
            label_confidence: Score::new(1.0).expect("score"),
            source_manifest: "unit".to_owned(),
            available_at: 0,
            revoked_at: None,
        },
    ];
    let index = ReferenceIndex::build(&records);
    let evidence = StoreEvidence::build(&records);
    let params = RetrievalParams::default();
    let thresholds = CalibratedThresholds::from_policy_json(&bundle.manifest.policy.thresholds);
    let queries = [
        "96:AbCdEfGhIjKlMnOpQrStUvWxYz012345:AbCdEfGhIjKlMnOp",
        "96:AbCdExGhIjKlYnOpQrZStUvW1Yz01934X:AbCdExGhIjKlYn9q",
        "96:ZyXwVuTsRqPoNmLkJiHgFeDcBa98765X:ZyXwVuTsRqPoNmLx",
        "48:QqQqWwWwEeEeRrRrTtTtYyYy:QqWwEeRrTtYy",
    ];
    let mut with_veto = 0;
    for q in queries {
        let query: Digest = q.parse().expect("query");
        let outcome = retrieve(&index, &query, &records, &params);
        let ctx = StoreContext {
            model: store_model,
            evidence: &evidence,
            index: &index,
            records: &records,
            params: &params,
        };
        let live = compose_with_store(
            &outcome,
            q,
            &bundle.payload,
            Some(ctx),
            thresholds,
            EnforcementMode::AuditOnly,
        )
        .expect("compose");
        let shadow = compose_with_store_veto(
            &outcome,
            q,
            &bundle.payload,
            Some(ctx),
            Some(veto),
            thresholds,
            EnforcementMode::AuditOnly,
        )
        .expect("compose with veto");
        assert_eq!(shadow.classification, live.classification, "{q}");
        assert_eq!(shadow.scores.store, live.scores.store, "{q}");
        if let (Some(fused), Some(z)) = (shadow.scores.veto_logit, shadow.scores.store_logit) {
            with_veto += 1;
            assert!(fused <= z + 1e-12, "veto raised {z} -> {fused}");
            let p = live.scores.store.expect("store ran");
            assert!((1.0 / (1.0 + (-z).exp()) - p).abs() < 1e-15);
            // A strong malicious family alarms in the shadow rule whatever
            // the fused score; an empty retrieval never does.
            if outcome.empty {
                assert!(!shadow_alarm(
                    &outcome,
                    f64::INFINITY,
                    veto.threshold_logit()
                ));
            }
        }
        assert!(live.scores.veto_logit.is_none());
    }
    assert_eq!(
        with_veto,
        queries.len(),
        "store and veto ran for every query"
    );
    let _ = std::fs::remove_dir_all(&tmp);
}

/// Parity of the exported production candidate with the research harness
/// (PyTorch float32): `SYLENCE_VETO_MODEL` = `sylence_veto_model.json`,
/// `SYLENCE_VETO_PARITY` = directory written by
/// `build_veto_model.py parity` (`features_f32.bin`, `parity.json`).
#[test]
#[ignore = "needs SYLENCE_VETO_MODEL and SYLENCE_VETO_PARITY"]
fn eval_veto_frozen_parity() {
    let model_path = std::env::var("SYLENCE_VETO_MODEL").expect("SYLENCE_VETO_MODEL");
    let dir = PathBuf::from(std::env::var("SYLENCE_VETO_PARITY").expect("SYLENCE_VETO_PARITY"));
    let model = VetoModel::from_json_bytes(&std::fs::read(model_path).expect("read model"))
        .expect("model parses");
    let meta: Value =
        serde_json::from_str(&std::fs::read_to_string(dir.join("parity.json")).expect("read"))
            .expect("json");
    let n = meta["n"].as_u64().expect("n") as usize;
    let raw = std::fs::read(dir.join("features_f32.bin")).expect("read features");
    assert_eq!(raw.len(), n * N_FEATURES * 4);
    let thr = model.threshold_logit();
    assert!((thr - meta["threshold_logit"].as_f64().expect("thr")).abs() < 1e-12);
    let (mut max_l2, mut max_fused, mut flips, mut near) = (0.0f64, 0.0f64, 0usize, 0usize);
    for i in 0..n {
        let x: Vec<f64> = raw[i * N_FEATURES * 4..(i + 1) * N_FEATURES * 4]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f64::from(f32::from_le_bytes(*b)))
            .collect();
        let live = meta["live_logit"][i].as_f64().expect("live");
        let l2 = model.logit(&x);
        let fused = model.fuse(live, l2);
        let want_l2 = meta["expected_l2"][i].as_f64().expect("l2");
        let want_fused = meta["expected_fused"][i].as_f64().expect("fused");
        max_l2 = max_l2.max((l2 - want_l2).abs());
        max_fused = max_fused.max((fused - want_fused).abs());
        if (fused >= thr) != (want_fused >= thr) {
            if (want_fused - thr).abs() < 1e-3 {
                near += 1;
            } else {
                flips += 1;
            }
        }
    }
    println!(
        "veto parity: n={n} max|Δl2|={max_l2:.2e} max|Δfused|={max_fused:.2e} alarm flips={flips} (at threshold {near})"
    );
    assert!(max_l2 < 1e-3, "max |Δl2| {max_l2}");
    assert!(max_fused < 1e-3, "max |Δfused| {max_fused}");
    assert_eq!(flips, 0, "alarm disagreement away from the threshold");
    let _ = VETO_MODEL_FORMAT;
}
