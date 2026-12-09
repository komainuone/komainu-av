//! Integrity and end-to-end pipeline tests for `store-evidence-v4`
//! (floored 2D collinear seed-and-chain alignment, research reports 57, 61 and 62).

use komainu_av_core::{ReferenceLabel, Score};
use komainu_av_digest::Digest;
use komainu_av_ml::manifest::EnforcementMode;
use komainu_av_ml::retro::RetroThresholds;
use komainu_av_ml::store_model::{
    store_feature_names_for, store_features_for, StoreEvidence, StoreFeatureSchema, StoreModel,
    STORE_FEATURE_SCHEMA_V3, STORE_FEATURE_SCHEMA_V4, STORE_MODEL_FORMAT,
};
use komainu_av_ml::{
    compose_with_store, retrieve, Bundle, CalibratedThresholds, ReferenceIndex, RetrievalParams,
    StoreContext,
};
use komainu_av_store::ReferenceRecord;
use serde_json::Value;

fn export_dir() -> std::path::PathBuf {
    komainu_av_ml::testkit::template_bundle_dir()
}

#[test]
fn v4_manifest_schema_mismatch_is_rejected() {
    let tmp = std::env::temp_dir().join(format!("sylence-v4-mismatch-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    komainu_av_ml::testkit::copy_unsigned_bundle(&export_dir(), &tmp).expect("copy");

    let mpath = tmp.join("sylence_model_manifest.json");
    let mut manifest: Value =
        serde_json::from_str(&std::fs::read_to_string(&mpath).expect("read")).expect("json");
    let declared = manifest["layers"]["store_meta"]["feature_schema"]
        .as_str()
        .expect("production bundle declares store_meta")
        .to_owned();
    let other = if declared == STORE_FEATURE_SCHEMA_V4 {
        STORE_FEATURE_SCHEMA_V3
    } else {
        STORE_FEATURE_SCHEMA_V4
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
fn v4_model_rejects_v3_feature_names_and_vice_versa() {
    let v3_names = store_feature_names_for(StoreFeatureSchema::V3);
    let v4_names = store_feature_names_for(StoreFeatureSchema::V4);
    assert_eq!(v4_names.len(), 321);
    assert_eq!(&v4_names[..315], &v3_names[..]);

    let bad_v4 = serde_json::json!({
        "format": STORE_MODEL_FORMAT,
        "feature_schema": STORE_FEATURE_SCHEMA_V4,
        "feature_names": v3_names,
        "platt_a": 1.0,
        "platt_b": 0.0,
        "trees": [[
            {"kind": 0, "feature": 0, "left": 65535, "right": 65535, "leaf_value": 0.0}
        ]]
    });
    assert!(StoreModel::from_json_bytes(bad_v4.to_string().as_bytes()).is_err());

    let bad_v3 = serde_json::json!({
        "format": STORE_MODEL_FORMAT,
        "feature_schema": STORE_FEATURE_SCHEMA_V3,
        "feature_names": v4_names,
        "platt_a": 1.0,
        "platt_b": 0.0,
        "trees": [[
            {"kind": 0, "feature": 0, "left": 65535, "right": 65535, "leaf_value": 0.0}
        ]]
    });
    assert!(StoreModel::from_json_bytes(bad_v3.to_string().as_bytes()).is_err());
}

#[test]
fn production_v4_bundle_scores_mutated_no_7gram_query_end_to_end() {
    let bundle = Bundle::verify(&export_dir()).expect("production bundle verifies");
    let model = bundle
        .store_model
        .as_ref()
        .expect("production bundle includes store_meta");
    assert_eq!(model.schema(), StoreFeatureSchema::V4);
    let retro = RetroThresholds::from_policy_json(&bundle.manifest.policy.thresholds);
    assert!((retro.store_conf - 0.84).abs() < 1e-12);
    assert!((retro.min_rise - 0.05).abs() < 1e-12);
    assert!((retro.clear_margin - 0.1).abs() < 1e-12);

    // Mutated pair sharing zero 7-grams (fuzzy_compare == 0) but a long
    // collinear 4-gram / spaced 4-of-5 chain (> 60 bits private).
    let mal_ref: Digest = "96:AbCdExGhIjKlYnOpQrZStUvW1Yz019345:AbCdExGhIjKlYn9p"
        .parse()
        .expect("ref");
    let query: Digest = "96:AbCdEfGhIjKlMnOpQrStUvWxYz012345:AbCdEfGhIjKlMnOp"
        .parse()
        .expect("q");
    assert_eq!(komainu_av_digest::fuzzy_compare(&query, &mal_ref), 0);

    let records = vec![ReferenceRecord {
        reference_id: "mal-chain-ref".to_owned(),
        ssdeep_digest: mal_ref,
        label: ReferenceLabel::Malicious,
        family_or_project: "ChainTestFam".to_owned(),
        label_confidence: Score::new(1.0).expect("score"),
        source_manifest: "unit".to_owned(),
        available_at: 0,
        revoked_at: None,
    }];
    let index = ReferenceIndex::build(&records);
    let evidence = StoreEvidence::build(&records);
    let params = RetrievalParams::default();
    let outcome = retrieve(&index, &query, &records, &params);

    let feats = store_features_for(
        StoreFeatureSchema::V4,
        &evidence,
        &index,
        &records,
        &query,
        &outcome,
        &params,
        0.0,
    );
    assert_eq!(feats.len(), 321);
    assert!(
        feats[315] > 6.0,
        "chain_priv_ex54 must clear the floor60 margin (> 6.0), got {}",
        feats[315]
    );
    assert!(feats.iter().all(|v| v.is_finite()));

    let thresholds = CalibratedThresholds::from_policy_json(&bundle.manifest.policy.thresholds);
    let verdict = compose_with_store(
        &outcome,
        &query.to_string(),
        &bundle.payload,
        Some(StoreContext {
            model,
            evidence: &evidence,
            index: &index,
            records: &records,
            params: &params,
        }),
        thresholds,
        EnforcementMode::AuditOnly,
    )
    .expect("compose_with_store succeeds");
    assert!(verdict.scores.store.is_some());
}
