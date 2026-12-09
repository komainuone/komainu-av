//! Parity and integrity tests for `store-evidence-v2` (FNV-6 reverse-unpacking
//! and length-invariant intrinsic features).
//!
//! Run the Python-vs-Rust golden parity check against a candidate bundle with:
//! ```sh
//! SYLENCE_BUNDLE=training/export/candidate_store_v2 \
//! V2_PARITY_JSON=target/tmp/v2_parity_vectors.json \
//!   cargo test --release -p komainu-av-ml --test store_v2_parity -- --ignored --nocapture
//! ```

use std::path::Path;

use komainu_av_digest::Digest;
use komainu_av_ml::store_model::{
    store_feature_names_for, StoreFeatureSchema, StoreModel, STORE_FEATURE_SCHEMA,
    STORE_FEATURE_SCHEMA_V2, STORE_MODEL_FORMAT,
};
use komainu_av_ml::unpack::{unpack_features, UNPACK_FEATURE_COUNT};
use komainu_av_ml::Bundle;
use serde_json::Value;

#[test]
fn v2_manifest_schema_mismatch_is_rejected() {
    let tmp = std::env::temp_dir().join(format!("sylence-v2-mismatch-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    let export = komainu_av_ml::testkit::template_bundle_dir();
    komainu_av_ml::testkit::copy_unsigned_bundle(&export, &tmp).expect("copy");

    // Claim the other schema in the manifest than the JSON file carries.
    let mpath = tmp.join("sylence_model_manifest.json");
    let mut manifest: Value =
        serde_json::from_str(&std::fs::read_to_string(&mpath).expect("read")).expect("json");
    let declared = manifest["layers"]["store_meta"]["feature_schema"]
        .as_str()
        .expect("production bundle declares a store model")
        .to_owned();
    let other = if declared == STORE_FEATURE_SCHEMA_V2 {
        STORE_FEATURE_SCHEMA
    } else {
        STORE_FEATURE_SCHEMA_V2
    };
    manifest["layers"]["store_meta"]["feature_schema"] = Value::String(other.to_owned());
    std::fs::write(&mpath, manifest.to_string()).expect("write");

    let err = Bundle::verify(&tmp).expect_err("schema mismatch must be rejected");
    assert!(
        err.to_string().contains("feature_schema"),
        "unexpected error: {err}"
    );
    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn v2_model_rejects_v1_feature_names() {
    let v1_names = store_feature_names_for(StoreFeatureSchema::V1);
    let bad = serde_json::json!({
        "format": STORE_MODEL_FORMAT,
        "feature_schema": STORE_FEATURE_SCHEMA_V2,
        "feature_names": v1_names,
        "platt_a": 1.0,
        "platt_b": 0.0,
        "trees": [[
            {"kind": 0, "feature": 0, "left": 65535, "right": 65535, "leaf_value": 0.0}
        ]]
    });
    assert!(StoreModel::from_json_bytes(bad.to_string().as_bytes()).is_err());
    // And v1 schema with v2 names is also rejected.
    let v2_names = store_feature_names_for(StoreFeatureSchema::V2);
    let bad2 = serde_json::json!({
        "format": STORE_MODEL_FORMAT,
        "feature_schema": STORE_FEATURE_SCHEMA,
        "feature_names": v2_names,
        "platt_a": 1.0,
        "platt_b": 0.0,
        "trees": [[
            {"kind": 0, "feature": 0, "left": 65535, "right": 65535, "leaf_value": 0.0}
        ]]
    });
    assert!(StoreModel::from_json_bytes(bad2.to_string().as_bytes()).is_err());
}

#[test]
#[ignore = "requires generated candidate bundle and V2_PARITY_JSON"]
fn python_rust_v2_feature_and_margin_parity() {
    let bundle_dir = std::env::var("SYLENCE_BUNDLE")
        .expect("set SYLENCE_BUNDLE to candidate v2 bundle directory");
    let parity_path =
        std::env::var("V2_PARITY_JSON").expect("set V2_PARITY_JSON to golden parity vectors");

    let bundle = Bundle::verify(Path::new(&bundle_dir)).expect("candidate v2 bundle verifies");
    let model = bundle.store_model.as_ref().expect("store_model present");
    assert_eq!(model.schema(), StoreFeatureSchema::V2);

    let data: Value =
        serde_json::from_str(&std::fs::read_to_string(&parity_path).expect("read parity"))
            .expect("json");
    let vecs = data["vectors"].as_array().expect("vectors array");
    assert!(!vecs.is_empty());

    let mut max_feat_diff = 0.0f64;
    let mut max_feat_idx = 0usize;
    let mut max_tree_diff = 0.0f64;
    let mut max_e2e_margin_diff = 0.0f64;
    let mut max_e2e_prob_diff = 0.0f64;
    let mut n_exact_margin = 0usize;

    for v in vecs {
        let dig_str = v["digest"].as_str().expect("digest");
        let d: Digest = dig_str.parse().expect("parse digest");
        let rust_u = unpack_features(&d);
        let py_u = v["unpack53"].as_array().expect("unpack53");
        assert_eq!(py_u.len(), UNPACK_FEATURE_COUNT);
        for (i, (&rv, pv)) in rust_u.iter().zip(py_u).enumerate() {
            let diff = (rv - pv.as_f64().expect("f64")).abs();
            if diff > max_feat_diff {
                max_feat_diff = diff;
                max_feat_idx = i;
            }
        }
        let py_full: Vec<f64> = v["full211"]
            .as_array()
            .expect("full211")
            .iter()
            .map(|x| x.as_f64().expect("f64"))
            .collect();
        let py_m = v["margin"].as_f64().expect("margin");
        let py_p = v["prob"].as_f64().expect("prob");

        // 1) Exact tree evaluator parity on identical input vector.
        let tree_m = model.margin(&py_full);
        max_tree_diff = max_tree_diff.max((tree_m - py_m).abs());

        // 2) End-to-end parity with Rust-computed unpack53 substituted in.
        let mut full = py_full;
        full[158..211].copy_from_slice(&rust_u);
        let rust_m = model.margin(&full);
        let rust_p = model.probability(&full);
        let dm = (rust_m - py_m).abs();
        if dm < 1e-12 {
            n_exact_margin += 1;
        }
        max_e2e_margin_diff = max_e2e_margin_diff.max(dm);
        max_e2e_prob_diff = max_e2e_prob_diff.max((rust_p - py_p).abs());
    }

    println!(
        "Python-vs-Rust v2 parity ({} vectors): max |Δunpack53| = {:.2e} (idx {}), max |Δtree_margin| = {:.2e}, exact e2e = {}/{}, max |Δe2e_margin| = {:.2e}, max |Δe2e_prob| = {:.2e}",
        vecs.len(),
        max_feat_diff,
        max_feat_idx,
        max_tree_diff,
        n_exact_margin,
        vecs.len(),
        max_e2e_margin_diff,
        max_e2e_prob_diff
    );
    assert!(
        max_feat_diff < 1e-12,
        "unpack53 feature parity exceeded 1e-12: {max_feat_diff:.2e} at idx {max_feat_idx}"
    );
    assert!(
        max_tree_diff < 1e-12,
        "tree evaluation parity exceeded 1e-12: {max_tree_diff:.2e}"
    );
    assert!(
        max_e2e_prob_diff < 1e-3,
        "end-to-end probability parity exceeded 1e-3: {max_e2e_prob_diff:.2e}"
    );
}
