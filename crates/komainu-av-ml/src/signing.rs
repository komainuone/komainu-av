//! Ed25519 signature verification of the model/policy manifest (spec §5, §8).
//!
//! The manifest is the trust anchor of the model stack, but a manifest is
//! only as trustworthy as its signature: a JSON file claiming
//! `signature.status = "signed"` proves nothing. This module implements the
//! real cryptographic check.
//!
//! ## Canonical signed message
//!
//! The signed message is a deterministic byte string derived from the
//! manifest fields that define the artifact (spec §5: "všechny prahy jsou
//! součástí podepsaného model/policy manifestu"):
//!
//! ```text
//! "SYLENCE-MODEL-MANIFEST-V1\n"
//! <name> "\n" <u64 little-endian byte length> <raw value bytes>   (repeated)
//! ```
//!
//! The field order is fixed and each value is length-prefixed, so no value
//! can be confused with another (no separator smuggling, no newline tricks).
//! The signed fields are:
//!
//! 1. `schema_version`
//! 2. `model_id`
//! 3. `feature_boundary`
//! 4. `feature_schema`
//! 5. `payload_sha256`
//! 6. `model_digest`
//! 7. `policy_default_mode`
//! 8. `policy_audit_only`
//! 9. `policy_enforce_allowed`
//! 10. `policy_calibrated`
//! 11. `policy_enforce_requirements` (compact JSON array)
//! 12. `policy_thresholds` (compact JSON object)
//!
//! JSON values are serialized compactly with `serde_json`, whose object keys
//! are sorted lexicographically — the encoding is therefore deterministic.
//! The same byte string can be produced by any implementation, so the
//! signing side (offline tooling) never has to depend on this crate.
//!
//! ## Trust
//!
//! Verification needs a trusted public key. [`KeyRing`] holds Ed25519
//! verifying keys by `key_id`; the manifest's `signature.key_id` selects the
//! key. Keys an operator hands over explicitly (`--pubkey`) may also be
//! registered without an id ([`KeyRing::insert_any`]) — that is an explicit
//! operator decision, not a default.

use std::collections::BTreeMap;
use std::fmt;
use std::path::Path;

use ed25519_dalek::{Signature, VerifyingKey};
use serde::Deserialize;

use crate::manifest::Manifest;

/// Domain separator of the canonical signed message.
pub const SIGNED_MESSAGE_DOMAIN: &str = "SYLENCE-MODEL-MANIFEST-V1";

/// Expected schema version of the trust store file.
pub const TRUST_STORE_SCHEMA_VERSION: u32 = 1;

/// Only Ed25519 keys are accepted.
pub const SIGNATURE_ALGORITHM: &str = "ed25519";

/// Length of an Ed25519 public key in bytes.
const PUBLIC_KEY_BYTES: usize = 32;

/// Length of an Ed25519 signature in bytes.
const SIGNATURE_BYTES: usize = 64;

/// Failures of key ring handling and signature verification.
#[derive(Debug, thiserror::Error)]
pub enum SigningError {
    /// The manifest carries no usable signature value.
    #[error("the manifest carries no signature value")]
    MissingSignature,
    /// The signature block names no key.
    #[error("the manifest signature block has no key_id")]
    MissingKeyId,
    /// The named key is not in the trust store.
    #[error("no trusted public key for key_id {0:?}")]
    UnknownKeyId(String),
    /// A public key could not be decoded.
    #[error("public key {key_id:?} is malformed: {message}")]
    BadPublicKey {
        /// Identifier of the offending key.
        key_id: String,
        /// What is wrong with the key material.
        message: String,
    },
    /// A signature value could not be decoded.
    #[error("signature value is malformed: {0}")]
    BadSignature(String),
    /// The signature does not match the canonical message.
    #[error("Ed25519 signature verification failed for key_id {0:?}")]
    SignatureMismatch(String),
    /// The trust store file could not be read or parsed.
    #[error("trust store {path} is not usable: {message}")]
    BadTrustStore {
        /// Path of the trust store.
        path: String,
        /// What is wrong with it.
        message: String,
    },
}

impl SigningError {
    /// Wraps a trust store problem with the path it came from.
    fn trust_store(path: &Path, message: impl fmt::Display) -> Self {
        SigningError::BadTrustStore {
            path: path.display().to_string(),
            message: message.to_string(),
        }
    }
}

/// How the signature of a bundle was established.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SignatureStatus {
    /// The manifest declares no signature (development bundle).
    Unsigned,
    /// A signature value is present but was **not** cryptographically
    /// verified against a trusted key.
    Unverified,
    /// The signature verified against the trusted key `key_id`.
    Verified {
        /// Identifier of the trusted key that verified the signature.
        key_id: String,
    },
}

impl SignatureStatus {
    /// Stable machine-readable name (`unsigned`, `unverified`, `verified`).
    pub fn as_str(&self) -> &'static str {
        match self {
            SignatureStatus::Unsigned => "unsigned",
            SignatureStatus::Unverified => "unverified",
            SignatureStatus::Verified { .. } => "verified",
        }
    }

    /// True only for a cryptographically verified signature.
    pub fn is_verified(&self) -> bool {
        matches!(self, SignatureStatus::Verified { .. })
    }
}

impl fmt::Display for SignatureStatus {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// One entry of the trust store file.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
struct TrustStoreKey {
    /// Identifier used in `signature.key_id`.
    key_id: String,
    /// Algorithm tag; only `ed25519` is accepted.
    algorithm: String,
    /// Hex encoded 32-byte public key.
    public_key: String,
}

/// The trust store file format.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
struct TrustStoreFile {
    /// Schema version of the file (1).
    schema_version: u32,
    /// The trusted keys.
    keys: Vec<TrustStoreKey>,
}

/// A set of trusted Ed25519 public keys.
///
/// Keys are looked up by the `key_id` the manifest names. A key registered
/// with [`KeyRing::insert_any`] is used when the named id is unknown — that
/// path exists for operator-provided single keys (`--pubkey`), never for the
/// default system trust store.
#[derive(Debug, Clone, Default)]
pub struct KeyRing {
    /// Trusted keys by id.
    keys: BTreeMap<String, VerifyingKey>,
    /// Operator-provided keys usable under any id.
    any: Vec<VerifyingKey>,
}

impl KeyRing {
    /// An empty trust store.
    pub fn new() -> Self {
        Self::default()
    }

    /// Registers a trusted key under `key_id`.
    pub fn insert(&mut self, key_id: impl Into<String>, key: VerifyingKey) {
        self.keys.insert(key_id.into(), key);
    }

    /// Registers a trusted key under `key_id` from a hex encoded key.
    ///
    /// # Errors
    ///
    /// Returns [`SigningError::BadPublicKey`] when the hex is not exactly
    /// 64 hexadecimal characters or does not decode to a curve point.
    pub fn insert_hex(&mut self, key_id: impl Into<String>, hex: &str) -> Result<(), SigningError> {
        let key_id = key_id.into();
        let bytes = decode_hex(hex).ok_or_else(|| SigningError::BadPublicKey {
            key_id: key_id.clone(),
            message: "expected 64 hexadecimal characters".to_owned(),
        })?;
        if bytes.len() != PUBLIC_KEY_BYTES {
            return Err(SigningError::BadPublicKey {
                key_id,
                message: format!("expected {PUBLIC_KEY_BYTES} bytes, got {}", bytes.len()),
            });
        }
        let mut fixed = [0u8; PUBLIC_KEY_BYTES];
        fixed.copy_from_slice(&bytes);
        let key = VerifyingKey::from_bytes(&fixed).map_err(|err| SigningError::BadPublicKey {
            key_id: key_id.clone(),
            message: err.to_string(),
        })?;
        self.insert(key_id, key);
        Ok(())
    }

    /// Registers an operator-provided key that may sign under any id.
    pub fn insert_any(&mut self, key: VerifyingKey) {
        self.any.push(key);
    }

    /// The trusted key for `key_id`, if any.
    pub fn get(&self, key_id: &str) -> Option<&VerifyingKey> {
        self.keys.get(key_id)
    }

    /// Number of keys registered under an id.
    pub fn len(&self) -> usize {
        self.keys.len()
    }

    /// True when no key is registered under an id.
    pub fn is_empty(&self) -> bool {
        self.keys.is_empty() && self.any.is_empty()
    }

    /// The registered key ids, sorted.
    pub fn key_ids(&self) -> Vec<&str> {
        self.keys.keys().map(String::as_str).collect()
    }

    /// Parses a trust store in the JSON format.
    ///
    /// # Errors
    ///
    /// Returns [`SigningError::BadTrustStore`] for a wrong schema version,
    /// an unsupported algorithm or malformed key material.
    pub fn from_json_str(text: &str) -> Result<Self, SigningError> {
        let parsed: TrustStoreFile =
            serde_json::from_str(text).map_err(|err| SigningError::BadTrustStore {
                path: "<memory>".to_owned(),
                message: err.to_string(),
            })?;
        if parsed.schema_version != TRUST_STORE_SCHEMA_VERSION {
            return Err(SigningError::BadTrustStore {
                path: "<memory>".to_owned(),
                message: format!(
                    "unsupported trust store schema_version {} (expected {TRUST_STORE_SCHEMA_VERSION})",
                    parsed.schema_version
                ),
            });
        }
        let mut ring = KeyRing::new();
        for entry in parsed.keys {
            if entry.algorithm != SIGNATURE_ALGORITHM {
                return Err(SigningError::BadTrustStore {
                    path: "<memory>".to_owned(),
                    message: format!(
                        "key {:?} uses unsupported algorithm {:?}",
                        entry.key_id, entry.algorithm
                    ),
                });
            }
            ring.insert_hex(entry.key_id.clone(), &entry.public_key)?;
        }
        Ok(ring)
    }

    /// Loads a trust store from a file.
    ///
    /// Two formats are accepted:
    ///
    /// - the JSON trust store described by [`KeyRing::from_json_str`],
    /// - a plain file with one hex encoded 32-byte public key, registered
    ///   under an empty id and usable for any `key_id` (the operator
    ///   explicitly named this key).
    ///
    /// # Errors
    ///
    /// Returns [`SigningError::BadTrustStore`] when the file is missing or
    /// cannot be interpreted.
    pub fn from_file(path: &Path) -> Result<Self, SigningError> {
        let text = std::fs::read_to_string(path)
            .map_err(|err| SigningError::trust_store(path, err.to_string()))?;
        let trimmed = text.trim();
        if trimmed.starts_with('{') {
            return KeyRing::from_json_str(trimmed).map_err(|err| match err {
                SigningError::BadTrustStore { message, .. } => {
                    SigningError::trust_store(path, message)
                }
                other => other,
            });
        }
        let mut ring = KeyRing::new();
        // A plain-hex key file is an explicit operator decision: the key
        // verifies under any `key_id` (see `KeyRing::insert_any`).
        let bytes = decode_hex(trimmed)
            .ok_or_else(|| SigningError::trust_store(path, "expected 64 hexadecimal characters"))?;
        if bytes.len() != PUBLIC_KEY_BYTES {
            return Err(SigningError::trust_store(
                path,
                format!("expected {PUBLIC_KEY_BYTES} bytes, got {}", bytes.len()),
            ));
        }
        let mut fixed = [0u8; PUBLIC_KEY_BYTES];
        fixed.copy_from_slice(&bytes);
        match VerifyingKey::from_bytes(&fixed) {
            Ok(key) => {
                ring.insert_any(key);
                Ok(ring)
            }
            Err(err) => Err(SigningError::trust_store(path, err.to_string())),
        }
    }
}

/// Builds the canonical signed message of a manifest.
///
/// The exact layout is documented in the module documentation; it is the
/// only thing the signing side has to reproduce byte for byte.
pub fn canonical_message(manifest: &Manifest) -> Vec<u8> {
    let mut buf = Vec::with_capacity(512);
    buf.extend_from_slice(SIGNED_MESSAGE_DOMAIN.as_bytes());
    buf.push(b'\n');
    push_field(
        &mut buf,
        "schema_version",
        &manifest.schema_version.to_string(),
    );
    push_field(&mut buf, "model_id", &manifest.model_id);
    push_field(&mut buf, "feature_boundary", &manifest.feature_boundary);
    push_field(&mut buf, "feature_schema", &manifest.feature_schema);
    push_field(&mut buf, "payload_sha256", &manifest.payload.sha256);
    push_field(&mut buf, "model_digest", &manifest.model_digest);
    push_field(
        &mut buf,
        "policy_default_mode",
        &manifest.policy.default_mode,
    );
    push_field(
        &mut buf,
        "policy_audit_only",
        bool_field(manifest.policy.audit_only),
    );
    push_field(
        &mut buf,
        "policy_enforce_allowed",
        bool_field(manifest.policy.enforce_allowed),
    );
    push_field(
        &mut buf,
        "policy_calibrated",
        bool_field(manifest.policy.calibrated),
    );
    push_field(
        &mut buf,
        "policy_enforce_requirements",
        &json_field(&manifest.policy.enforce_requirements),
    );
    push_field(
        &mut buf,
        "policy_thresholds",
        &json_field(&manifest.policy.thresholds),
    );
    // The store meta model scores too: its file digest is signed. Bundles
    // without one keep the exact message (and signatures) of before.
    if let Some(meta) = &manifest.layers.store_meta {
        let sha = meta
            .get("sha256")
            .and_then(serde_json::Value::as_str)
            .unwrap_or("");
        push_field(&mut buf, "store_model_sha256", sha);
    }
    // The audit-only veto model is pinned the same way: its score lands in
    // the audit log, so a signed bundle must fix which file produced it.
    if let Some(veto) = &manifest.layers.store_veto {
        let sha = veto
            .get("sha256")
            .and_then(serde_json::Value::as_str)
            .unwrap_or("");
        push_field(&mut buf, "veto_model_sha256", sha);
    }
    buf
}

/// Appends one length-prefixed field to the canonical message.
fn push_field(buf: &mut Vec<u8>, name: &str, value: &str) {
    buf.extend_from_slice(name.as_bytes());
    buf.push(b'\n');
    buf.extend_from_slice(&(value.len() as u64).to_le_bytes());
    buf.extend_from_slice(value.as_bytes());
}

/// `true`/`false` as a canonical field value.
fn bool_field(value: bool) -> &'static str {
    if value {
        "true"
    } else {
        "false"
    }
}

/// Compact JSON encoding of a policy value (object keys sorted).
fn json_field<T: serde::Serialize>(value: &T) -> String {
    serde_json::to_string(value).unwrap_or_else(|_| "null".to_owned())
}

/// Verifies the manifest signature against the trust store.
///
/// # Errors
///
/// Returns [`SigningError`] when the manifest carries no signature, names an
/// unknown key, carries malformed key/signature material, or when the
/// Ed25519 verification itself fails. A failing verification must never be
/// treated as "probably fine".
pub fn verify_signature(manifest: &Manifest, keyring: &KeyRing) -> Result<String, SigningError> {
    if !manifest.signature.is_signed() {
        return Err(SigningError::MissingSignature);
    }
    let key_id = manifest
        .signature
        .key_id
        .clone()
        .filter(|id| !id.trim().is_empty())
        .ok_or(SigningError::MissingKeyId)?;
    let value = manifest
        .signature
        .value
        .as_deref()
        .ok_or(SigningError::MissingSignature)?;

    let key = match keyring.get(&key_id) {
        Some(key) => key,
        None => keyring
            .any
            .first()
            .ok_or_else(|| SigningError::UnknownKeyId(key_id.clone()))?,
    };

    let raw = decode_hex(value).ok_or_else(|| {
        SigningError::BadSignature("expected 128 hexadecimal characters".to_owned())
    })?;
    if raw.len() != SIGNATURE_BYTES {
        return Err(SigningError::BadSignature(format!(
            "expected {SIGNATURE_BYTES} bytes, got {}",
            raw.len()
        )));
    }
    let mut fixed = [0u8; SIGNATURE_BYTES];
    fixed.copy_from_slice(&raw);
    let signature = Signature::from_bytes(&fixed);

    let message = canonical_message(manifest);
    // `verify_strict` rejects malleable signatures and low-order keys, so a
    // "00"-style placeholder can never pass.
    key.verify_strict(&message, &signature)
        .map_err(|_| SigningError::SignatureMismatch(key_id.clone()))?;
    Ok(key_id)
}

/// Decodes a lowercase or uppercase hex string into bytes.
fn decode_hex(text: &str) -> Option<Vec<u8>> {
    if !text.len().is_multiple_of(2) {
        return None;
    }
    let bytes = text.as_bytes();
    let mut out = Vec::with_capacity(text.len() / 2);
    for pair in bytes.chunks(2) {
        let hi = hex_value(pair[0])?;
        let lo = hex_value(pair[1])?;
        out.push((hi << 4) | lo);
    }
    Some(out)
}

/// Value of one hexadecimal digit.
fn hex_value(byte: u8) -> Option<u8> {
    match byte {
        b'0'..=b'9' => Some(byte - b'0'),
        b'a'..=b'f' => Some(byte - b'a' + 10),
        b'A'..=b'F' => Some(byte - b'A' + 10),
        _ => None,
    }
}

/// Encodes bytes as a lowercase hex string.
pub fn encode_hex(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        out.push(char::from_digit(u32::from(byte >> 4), 16).unwrap_or('0'));
        out.push(char::from_digit(u32::from(byte & 0x0F), 16).unwrap_or('0'));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use ed25519_dalek::{Signer, SigningKey};

    /// Builds a minimal manifest for the canonical-message tests.
    fn manifest() -> Manifest {
        let raw = r#"{
            "schema_version": 2,
            "model_id": "test-model",
            "created_utc": "2026-01-01T00:00:00+00:00",
            "kind": "model_policy_bundle",
            "feature_boundary": "strictly_ssdeep_only",
            "forbidden_features_checked": [],
            "feature_schema": "ssdeep-ng2-8-hash218-v1",
            "model_digest": "sha256:0000000000000000000000000000000000000000000000000000000000000000",
            "payload": {
                "path": "sylence_model_payload.bin",
                "format": "SYLM v1",
                "sha256": "sha256:0000000000000000000000000000000000000000000000000000000000000000"
            },
            "policy": {
                "default_mode": "enforce",
                "audit_only": false,
                "enforce_allowed": true,
                "calibrated": true,
                "enforce_requirements": ["signature.status == signed"],
                "thresholds": {"calibrated_high_conf": 0.8}
            },
            "signature": {
                "algorithm": "ed25519",
                "key_id": "dev-key",
                "value": null,
                "status": "signed"
            },
            "layers": {"layer_c_direct": {}, "layer_b_reranker": {}}
        }"#;
        serde_json::from_str(raw).expect("manifest parses")
    }

    fn keypair() -> (SigningKey, String) {
        let seed = [7u8; 32];
        let signing = SigningKey::from_bytes(&seed);
        let public = encode_hex(&signing.verifying_key().to_bytes());
        (signing, public)
    }

    #[test]
    fn canonical_message_is_stable_and_field_separated() {
        let first = canonical_message(&manifest());
        let second = canonical_message(&manifest());
        assert_eq!(first, second);
        assert!(first.starts_with(SIGNED_MESSAGE_DOMAIN.as_bytes()));
        // A value change must change the message.
        let mut changed = manifest();
        changed.policy.calibrated = false;
        assert_ne!(canonical_message(&changed), first);
    }

    #[test]
    fn canonical_message_cannot_be_confused_by_field_shifting() {
        // Length prefixing prevents "ab" + "c" from matching "a" + "bc".
        let mut left = manifest();
        left.model_id = "ab".to_owned();
        left.feature_schema = "c".to_owned();
        let mut right = manifest();
        right.model_id = "a".to_owned();
        right.feature_schema = "bc".to_owned();
        assert_ne!(canonical_message(&left), canonical_message(&right));
    }

    #[test]
    fn valid_signature_verifies_against_the_trust_store() {
        let (signing, public) = keypair();
        let mut m = manifest();
        let message = canonical_message(&m);
        let signature = signing.sign(&message);
        m.signature.value = Some(encode_hex(&signature.to_bytes()));
        m.signature.key_id = Some("dev-key".to_owned());

        let mut ring = KeyRing::new();
        ring.insert_hex("dev-key", &public).expect("key loads");
        let key_id = verify_signature(&m, &ring).expect("signature verifies");
        assert_eq!(key_id, "dev-key");
    }

    #[test]
    fn forged_signature_is_rejected() {
        let mut ring = KeyRing::new();
        ring.insert_hex("dev-key", &encode_hex(&[3u8; 32]))
            .expect("key loads");

        // A "00" placeholder must never pass.
        let mut m = manifest();
        m.signature.value = Some("00".to_owned());
        assert!(matches!(
            verify_signature(&m, &ring),
            Err(SigningError::BadSignature(_))
        ));

        // A well-formed but wrong signature must not pass either.
        let (other, _) = keypair();
        let mut m = manifest();
        m.signature.value = Some(encode_hex(&other.sign(b"other").to_bytes()));
        assert!(matches!(
            verify_signature(&m, &ring),
            Err(SigningError::SignatureMismatch(_))
        ));
    }

    #[test]
    fn unknown_key_id_is_rejected() {
        let ring = KeyRing::new();
        let (signing, _) = keypair();
        let mut m = manifest();
        m.signature.value = Some(encode_hex(&signing.sign(b"x").to_bytes()));
        m.signature.key_id = Some("unknown".to_owned());
        assert!(matches!(
            verify_signature(&m, &ring),
            Err(SigningError::UnknownKeyId(_))
        ));
    }

    #[test]
    fn trust_store_parsing_rejects_bad_material() {
        assert!(KeyRing::from_json_str("{\"schema_version\": 2, \"keys\": []}").is_err());
        assert!(KeyRing::from_json_str(
            "{\"schema_version\": 1, \"keys\": [{\"key_id\": \"a\", \"algorithm\": \"rsa\", \"public_key\": \"00\"}]}"
        )
        .is_err());
        assert!(KeyRing::from_json_str(
            "{\"schema_version\": 1, \"keys\": [{\"key_id\": \"a\", \"algorithm\": \"ed25519\", \"public_key\": \"zz\"}]}"
        )
        .is_err());
        let good = format!(
            "{{\"schema_version\": 1, \"keys\": [{{\"key_id\": \"a\", \"algorithm\": \"ed25519\", \"public_key\": \"{}\"}}]}}",
            encode_hex(&[9u8; 32])
        );
        let ring = KeyRing::from_json_str(&good).expect("valid trust store");
        assert_eq!(ring.len(), 1);
        assert_eq!(ring.key_ids(), vec!["a"]);
    }

    #[test]
    fn hex_helpers_roundtrip() {
        let bytes = [0x00u8, 0x0f, 0xa0, 0xff];
        assert_eq!(encode_hex(&bytes), "000fa0ff");
        assert_eq!(decode_hex("000fa0ff"), Some(bytes.to_vec()));
        assert_eq!(decode_hex("0f0"), None);
        assert_eq!(decode_hex("zz"), None);
    }
}
