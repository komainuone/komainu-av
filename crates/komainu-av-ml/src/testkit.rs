//! Bundle fixtures for the integration tests of the other workspace
//! crates (scanner, daemon, CLI).
//!
//! Nothing here is production code: it copies a real exported bundle,
//! rewrites its policy to the enforce-mode shape and signs the manifest
//! with a deterministic Ed25519 key, so wiring tests can exercise
//! [`crate::Bundle::verify_signed`] and [`crate::manifest::EnforcementMode::Enforce`]
//! without the offline signing tooling.

use std::path::{Path, PathBuf};

use ed25519_dalek::{Signer, SigningKey};

use crate::manifest::{Manifest, MANIFEST_FILE};
use crate::signing::{canonical_message, encode_hex, KeyRing};

/// Environment variable that points the wiring tests at a bundle other than
/// the committed production one (see [`template_bundle_dir`]).
pub const TEMPLATE_BUNDLE_ENV: &str = "KOMAINU_AV_TEST_BUNDLE";

/// Directory of the bundle the wiring tests copy as their template: the
/// committed production bundle (`training/export`), or the directory named
/// by `KOMAINU_AV_TEST_BUNDLE` — the switch a checkout without the private
/// training tree uses (the public repository ships a binary bundle under
/// `tests/fixtures/model_bundle`). A relative value is resolved against the
/// workspace root, so it means the same thing from every crate.
pub fn template_bundle_dir() -> PathBuf {
    let configured = std::env::var(TEMPLATE_BUNDLE_ENV)
        .ok()
        .map(|dir| dir.trim().to_owned())
        .filter(|dir| !dir.is_empty());
    match configured {
        Some(dir) => {
            let dir = PathBuf::from(dir);
            if dir.is_absolute() {
                dir
            } else {
                Path::new(env!("CARGO_MANIFEST_DIR"))
                    .join("../..")
                    .join(dir)
            }
        }
        None => Path::new(env!("CARGO_MANIFEST_DIR")).join("../../training/export"),
    }
}

/// `signature.key_id` of the deterministic test key.
pub const TEST_KEY_ID: &str = "test-signing-key";

/// Seed of the deterministic test signing key.
const TEST_KEY_SEED: [u8; 32] = [7u8; 32];

/// Public half of the deterministic test key, hex encoded — exactly what
/// an operator passes to `model install --pubkey FILE`.
pub fn test_public_key_hex() -> String {
    let signing = SigningKey::from_bytes(&TEST_KEY_SEED);
    encode_hex(&signing.verifying_key().to_bytes())
}

/// Copies the bundle at `template` into `dest` unchanged (unsigned dev
/// artifact: `Bundle::verify` accepts it, `verify_signed` does not).
///
/// # Errors
///
/// Returns the underlying I/O error when reading or writing fails; the
/// template itself must already be a valid bundle directory.
pub fn copy_unsigned_bundle(template: &Path, dest: &Path) -> std::io::Result<()> {
    copy_bundle(template, dest, true)
}

/// Copies the bundle without its `store_veto` layer, for tests that attach
/// their own veto model: `model install` accepts exactly the files the
/// manifest names, so a leftover template veto would be refused.
pub fn copy_unsigned_bundle_without_veto(template: &Path, dest: &Path) -> std::io::Result<()> {
    copy_bundle(template, dest, false)
}

fn copy_bundle(template: &Path, dest: &Path, keep_veto: bool) -> std::io::Result<()> {
    let mut manifest_text = std::fs::read_to_string(template.join(MANIFEST_FILE))?;
    if !keep_veto {
        let mut manifest: serde_json::Value =
            serde_json::from_str(&manifest_text).map_err(std::io::Error::other)?;
        if let Some(layers) = manifest.get_mut("layers").and_then(|l| l.as_object_mut()) {
            layers.remove("store_veto");
        }
        manifest_text = serde_json::to_string(&manifest).map_err(std::io::Error::other)?;
    }
    let payload_path = payload_rel_path(&manifest_text)?;
    std::fs::create_dir_all(dest)?;
    std::fs::write(dest.join(MANIFEST_FILE), &manifest_text)?;
    std::fs::copy(template.join(&payload_path), dest.join(&payload_path))?;
    copy_store_model(template, dest, &manifest_text)?;
    Ok(())
}

/// Copies the store meta model and veto model files named by
/// `layers.store_meta.path` and `layers.store_veto.path`, if the manifest
/// declares them.
fn copy_store_model(template: &Path, dest: &Path, manifest_text: &str) -> std::io::Result<()> {
    let manifest: serde_json::Value =
        serde_json::from_str(manifest_text).map_err(std::io::Error::other)?;
    for pointer in ["/layers/store_meta/path", "/layers/store_veto/path"] {
        if let Some(path) = manifest.pointer(pointer).and_then(|p| p.as_str()) {
            std::fs::copy(template.join(path), dest.join(path))?;
        }
    }
    Ok(())
}

/// Copies the bundle at `template` into `dest` with an enforce-mode
/// policy and a real Ed25519 signature from the deterministic test key.
/// Returns the trust store that verifies the result.
///
/// # Errors
///
/// Returns the underlying I/O error when reading or writing fails; the
/// template itself must already be a valid bundle directory.
pub fn write_signed_enforce_bundle(template: &Path, dest: &Path) -> std::io::Result<KeyRing> {
    let manifest_text = std::fs::read_to_string(template.join(MANIFEST_FILE))?;
    let payload_path = payload_rel_path(&manifest_text)?;
    let mut manifest: serde_json::Value =
        serde_json::from_str(&manifest_text).map_err(std::io::Error::other)?;

    // Enforce-mode policy shape (spec §5): the signature must still clear
    // every other gate in `Bundle::effective_mode`.
    let policy = manifest
        .get_mut("policy")
        .and_then(|policy| policy.as_object_mut())
        .ok_or_else(|| std::io::Error::other("template manifest has no policy object"))?;
    policy.insert("default_mode".into(), "enforce".into());
    policy.insert("audit_only".into(), false.into());
    policy.insert("enforce_allowed".into(), true.into());
    policy.insert("calibrated".into(), true.into());

    let signature = manifest
        .get_mut("signature")
        .and_then(|signature| signature.as_object_mut())
        .ok_or_else(|| std::io::Error::other("template manifest has no signature object"))?;
    signature.insert("key_id".into(), TEST_KEY_ID.into());
    signature.insert("status".into(), "signed".into());
    signature.insert("value".into(), serde_json::Value::Null);

    std::fs::create_dir_all(dest)?;
    std::fs::copy(template.join(&payload_path), dest.join(&payload_path))?;
    copy_store_model(template, dest, &manifest_text)?;

    // Sign the canonical message of the finished manifest (parsed through
    // the strict type so the bytes match what verification will compute).
    let parsed: Manifest =
        serde_json::from_value(manifest.clone()).map_err(std::io::Error::other)?;
    let signing = SigningKey::from_bytes(&TEST_KEY_SEED);
    let signature_hex = encode_hex(&signing.sign(&canonical_message(&parsed)).to_bytes());
    if let Some(signature) = manifest
        .get_mut("signature")
        .and_then(|signature| signature.as_object_mut())
    {
        signature.insert("value".into(), signature_hex.into());
    }
    std::fs::write(
        dest.join(MANIFEST_FILE),
        serde_json::to_vec_pretty(&manifest).map_err(std::io::Error::other)?,
    )?;

    let mut ring = KeyRing::new();
    ring.insert_hex(
        TEST_KEY_ID,
        &encode_hex(&signing.verifying_key().to_bytes()),
    )
    .map_err(std::io::Error::other)?;
    Ok(ring)
}

/// Reads `payload.path` out of a manifest JSON text.
fn payload_rel_path(manifest_text: &str) -> std::io::Result<String> {
    let manifest: serde_json::Value =
        serde_json::from_str(manifest_text).map_err(std::io::Error::other)?;
    manifest
        .get("payload")
        .and_then(|payload| payload.get("path"))
        .and_then(|path| path.as_str())
        .map(str::to_owned)
        .ok_or_else(|| std::io::Error::other("template manifest has no payload.path"))
}
