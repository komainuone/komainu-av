//! Guards for the `testkit` fixtures: what they produce must load and
//! unlock exactly the documented mode, or every downstream wiring test
//! is testing fiction.

use std::path::PathBuf;

use komainu_av_ml::manifest::{Bundle, EnforcementMode};
use komainu_av_ml::testkit;

fn export_dir() -> PathBuf {
    testkit::template_bundle_dir()
}

fn temp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "komainu-av-ml-testkit-{tag}-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("temp dir");
    dir
}

#[test]
fn signed_fixture_verifies_and_unlocks_enforce() {
    let dir = temp_dir("signed");
    let ring = testkit::write_signed_enforce_bundle(&export_dir(), &dir).expect("fixture");

    let bundle = Bundle::verify_signed(&dir, &ring).expect("signed fixture verifies");
    assert_eq!(bundle.effective_mode(), EnforcementMode::Enforce);
    assert!(bundle.enforce_eligible());
    assert!(bundle.calibrated());
}

#[test]
fn signed_fixture_rejects_foreign_keys() {
    let dir = temp_dir("foreign");
    let _ring = testkit::write_signed_enforce_bundle(&export_dir(), &dir).expect("fixture");

    let wrong = komainu_av_ml::KeyRing::from_json_str(
        r#"{"schema_version":1,"keys":[{"key_id":"test-signing-key","algorithm":"ed25519","public_key":"0000000000000000000000000000000000000000000000000000000000000000"}]}"#,
    )
    .expect("ring parses");
    let err = Bundle::verify_signed(&dir, &wrong).expect_err("wrong key must fail");
    assert!(
        matches!(err, komainu_av_ml::BundleError::Signing(_)),
        "{err}"
    );
}

#[test]
fn unsigned_fixture_stays_audit_only() {
    let dir = temp_dir("unsigned");
    testkit::copy_unsigned_bundle(&export_dir(), &dir).expect("fixture");

    let bundle = Bundle::verify(&dir).expect("unsigned fixture verifies");
    assert_eq!(bundle.effective_mode(), EnforcementMode::AuditOnly);
    assert!(!bundle.enforce_eligible());
}

#[test]
fn test_public_key_hex_loads_as_operator_pubkey() {
    let dir = temp_dir("pubkey");
    let _ring = testkit::write_signed_enforce_bundle(&export_dir(), &dir).expect("fixture");

    let ring = komainu_av_ml::KeyRing::new();
    // The hex string must be the exact format `KeyRing::insert_hex` takes.
    let hex = testkit::test_public_key_hex();
    assert_eq!(hex.len(), 64);
    let mut operator = komainu_av_ml::KeyRing::new();
    operator.insert_hex("", &hex).expect("operator key loads");
    assert!(!operator.is_empty());
    assert!(ring.is_empty());
}
