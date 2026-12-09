//! Model/policy manifest for the Phase 3 calibrated bundle (spec §5).
//!
//! The manifest is the trust anchor: it pins the payload `sha256`, records
//! the calibration pairs, the strict ssdeep-only feature boundary and the
//! signature block. [`Bundle::verify`] enforces integrity (payload digest +
//! manifest/payload coefficient agreement) and spec §5 safety: an unsigned
//! or uncalibrated bundle can never leave [`EnforcementMode::AuditOnly`].

use std::fmt;
use std::io::Read;
use std::path::{Component, Path};

use serde::Deserialize;
use sha2::{Digest as ShaDigest, Sha256};

use crate::bundle::{load_payload_bytes, BundleError, Payload};
use crate::pipeline::{DEFAULT_HIGH_CONFIDENCE, DEFAULT_REVIEW};
use crate::signing::{verify_signature, KeyRing, SignatureStatus};

/// Default manifest file name inside a bundle directory.
pub const MANIFEST_FILE: &str = "sylence_model_manifest.json";

/// Expected manifest schema version.
pub const MANIFEST_SCHEMA_VERSION: u32 = 2;

/// Expected artifact kind in the manifest.
pub const MANIFEST_KIND: &str = "model_policy_bundle";

/// Hard upper bound for manifest JSON (1 MiB).
const MAX_MANIFEST_BYTES: u64 = 1024 * 1024;

/// Hard upper bound for a compressed SYLM payload file (32 MiB).
const MAX_PAYLOAD_BYTES: u64 = 32 * 1024 * 1024;

/// Effective enforcement mode of a bundle (spec §5).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EnforcementMode {
    /// Score is advisory only: it may be reported and logged, never used to
    /// block content. Mandatory for unsigned/unverified artifacts.
    AuditOnly,
    /// The bundle policy may drive blocking decisions. Requires a valid
    /// signature, calibration and an explicit `enforce` default mode.
    Enforce,
}

impl fmt::Display for EnforcementMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            EnforcementMode::AuditOnly => "audit_only",
            EnforcementMode::Enforce => "enforce",
        })
    }
}

/// Payload reference inside the manifest (`payload` object).
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PayloadRef {
    /// File name of the SYLM payload next to the manifest.
    pub path: String,
    /// Human-readable format tag, e.g. `SYLM v1 (see training/export/FORMAT.md)`.
    pub format: String,
    /// `sha256:<64 hex>` of the payload file bytes (compressed form).
    pub sha256: String,
    /// Compressed size in bytes (documentation).
    #[serde(default)]
    pub bytes_compressed: Option<u64>,
    /// Uncompressed size in bytes (documentation).
    #[serde(default)]
    pub bytes_uncompressed: Option<u64>,
    /// Compression tag (documentation).
    #[serde(default)]
    pub compression: Option<String>,
}

/// Policy block (`policy` object, spec §5).
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Policy {
    /// Default mode the manifest asks the system to run in.
    pub default_mode: String,
    /// Whether the bundle is confined to audit-only use.
    pub audit_only: bool,
    /// Whether policy enforcement is allowed at all for this bundle.
    pub enforce_allowed: bool,
    /// Whether calibrated probabilities are present.
    pub calibrated: bool,
    /// Human-readable prerequisites for enforce mode.
    #[serde(default)]
    pub enforce_requirements: Vec<String>,
    /// Audit thresholds over calibrated probabilities.
    #[serde(default)]
    pub thresholds: serde_json::Value,
}

impl Policy {
    /// Threshold for a decision-grade calibrated probability.
    #[must_use]
    pub fn high_confidence_threshold(&self) -> f64 {
        self.threshold("calibrated_high_conf", DEFAULT_HIGH_CONFIDENCE)
    }

    /// Lower threshold at which a score still drives a review.
    #[must_use]
    pub fn review_threshold(&self) -> f64 {
        self.threshold("calibrated_review", DEFAULT_REVIEW)
    }

    /// Reads one threshold, falling back to a documented default.
    fn threshold(&self, key: &str, fallback: f64) -> f64 {
        self.thresholds
            .get(key)
            .and_then(serde_json::Value::as_f64)
            .filter(|value| value.is_finite() && (0.0..=1.0).contains(value))
            .unwrap_or(fallback)
    }
}

/// Signature block (`signature` object).
///
/// The structure is ready for an ed25519 production key: once `key_id` and
/// `value` are populated and [`Signature::status`] is `signed`, the verifier
/// only needs the trusted public key ring — no format change.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Signature {
    /// Signature algorithm tag (`ed25519`).
    pub algorithm: String,
    /// Identifier of the signing key inside the trusted key ring.
    pub key_id: Option<String>,
    /// Hex/base64 signature over the payload digest; `None` while unsigned.
    pub value: Option<String>,
    /// `unsigned_dev` for development artifacts, `signed` in production.
    pub status: String,
}

impl Signature {
    /// True when the manifest carries a usable signature value.
    pub fn is_signed(&self) -> bool {
        self.status == "signed" && self.value.is_some()
    }
}

/// Layer descriptors (`layers` object). Kept permissive (f64/serde_json) so
/// manifest documentation fields do not break the loader; the coefficients
/// that matter are cross-checked against the payload by [`Bundle::verify`].
#[derive(Debug, Clone, Deserialize)]
pub struct Layers {
    /// `layer_c_direct` block (hashed n-gram logreg + Platt).
    pub layer_c_direct: serde_json::Value,
    /// `layer_b_reranker` block (LightGBM GBDT dump + Platt).
    pub layer_b_reranker: serde_json::Value,
    /// Optional `store_meta` block: the store-evidence meta model file
    /// (`path`, `sha256`, `feature_schema`, Platt pair), see
    /// [`crate::store_model`].
    #[serde(default)]
    pub store_meta: Option<serde_json::Value>,
    /// Optional `store_veto` block: the audit-only veto model file
    /// (`path`, `sha256`, `feature_schema`, `model_id`), see
    /// [`crate::veto`]. Requires `store_meta`.
    #[serde(default)]
    pub store_veto: Option<serde_json::Value>,
}

/// The model/policy manifest.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Manifest {
    /// Manifest schema version (2).
    pub schema_version: u32,
    /// Stable bundle identifier (`sylence-phase3-baseline-v1`).
    pub model_id: String,
    /// Creation timestamp (documentation).
    pub created_utc: String,
    /// Artifact kind tag (`model_policy_bundle`).
    pub kind: String,
    /// Feature boundary statement; must stay `strictly_ssdeep_only`.
    pub feature_boundary: String,
    /// Input families explicitly rejected by this bundle (spec §6).
    pub forbidden_features_checked: Vec<String>,
    /// Feature schema tag (`ssdeep-ng2-8-hash218-v1`).
    pub feature_schema: String,
    /// `sha256:<64 hex>` of the payload (same value as `payload.sha256`).
    pub model_digest: String,
    /// Payload reference with integrity digest.
    pub payload: PayloadRef,
    /// Policy block.
    pub policy: Policy,
    /// Signature block.
    pub signature: Signature,
    /// Layer descriptors.
    pub layers: Layers,
    /// Provenance pointers (training scripts, splits, evaluation report).
    #[serde(default)]
    pub provenance: serde_json::Value,
}

/// A verified bundle: manifest + parsed payload after integrity checks.
#[derive(Debug, Clone)]
pub struct Bundle {
    /// The parsed manifest.
    pub manifest: Manifest,
    /// The parsed SYLM payload.
    pub payload: Payload,
    /// The store-evidence meta model, when the manifest declares
    /// `layers.store_meta` (file pinned by sha256).
    pub store_model: Option<crate::store_model::StoreModel>,
    /// The audit-only veto model, when the manifest declares
    /// `layers.store_veto` (file pinned by sha256). Shadow only: its score
    /// is recorded, never decides.
    pub veto_model: Option<crate::veto::VetoModel>,
    /// How the signature of this bundle was established.
    ///
    /// [`SignatureStatus::Verified`] is the only state that may unlock
    /// [`EnforcementMode::Enforce`]; everything else is advisory.
    pub signature_status: SignatureStatus,
}

/// Computes the `sha256:<64 hex>` digest of raw bytes.
fn bytes_sha256(bytes: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    format!("sha256:{:x}", hasher.finalize())
}

/// Computes the `sha256:<64 hex>` digest of a file's raw bytes.
pub fn file_sha256(path: &Path) -> Result<String, BundleError> {
    let bytes = std::fs::read(path).map_err(BundleError::from)?;
    Ok(bytes_sha256(&bytes))
}

/// Reads a regular file (rejecting symlinks and special files) up to
/// `max_bytes`. Single read prevents TOCTOU divergence between hash and parse.
fn read_regular_bounded(path: &Path, max_bytes: u64) -> Result<Vec<u8>, BundleError> {
    let meta = std::fs::symlink_metadata(path).map_err(BundleError::from)?;
    if meta.file_type().is_symlink() || !meta.file_type().is_file() {
        return Err(BundleError::Integrity(format!(
            "bundle file {} must be a regular non-symlink file",
            path.display()
        )));
    }
    if meta.len() > max_bytes {
        return Err(BundleError::Integrity(format!(
            "bundle file {} exceeds {max_bytes} byte cap ({} bytes)",
            path.display(),
            meta.len()
        )));
    }
    let file = std::fs::File::open(path).map_err(BundleError::from)?;
    let mut buf = Vec::with_capacity(meta.len() as usize);
    file.take(max_bytes + 1)
        .read_to_end(&mut buf)
        .map_err(BundleError::from)?;
    if buf.len() as u64 > max_bytes {
        return Err(BundleError::Integrity(format!(
            "bundle file {} grew past {max_bytes} byte cap",
            path.display()
        )));
    }
    Ok(buf)
}

/// Ensures `payload.path` stays inside the bundle directory (single relative
/// normal file name component, no `..` or absolute/nested paths).
fn validate_payload_rel_path(rel: &str) -> Result<(), BundleError> {
    let mut comps = Path::new(rel).components();
    match (comps.next(), comps.next()) {
        (Some(Component::Normal(_)), None) => Ok(()),
        _ => Err(BundleError::Integrity(format!(
            "invalid payload path {rel:?}: must be a single file name inside the bundle directory"
        ))),
    }
}

/// Loads the store-evidence meta model named by `layers.store_meta`:
/// path-safe regular file, sha256 against the manifest, schema and Platt
/// pair agreeing with the manifest.
fn load_store_model(
    dir: &Path,
    meta: &serde_json::Value,
) -> Result<crate::store_model::StoreModel, BundleError> {
    let field = |key: &str| {
        meta.get(key)
            .and_then(serde_json::Value::as_str)
            .ok_or_else(|| BundleError::Integrity(format!("layers.store_meta.{key} missing")))
    };
    let rel = field("path")?;
    validate_payload_rel_path(rel)?;
    let want = field("sha256")?;
    let declared_schema = field("feature_schema")?;
    let Some(expected_schema) = crate::store_model::StoreFeatureSchema::from_tag(declared_schema)
    else {
        return Err(BundleError::Integrity(format!(
            "layers.store_meta.feature_schema {declared_schema:?} is unsupported"
        )));
    };
    let bytes = read_regular_bounded(&dir.join(rel), crate::store_model::MAX_STORE_MODEL_BYTES)?;
    let actual = bytes_sha256(&bytes);
    if actual != want {
        return Err(BundleError::Integrity(format!(
            "store model sha256 mismatch: manifest={want} actual={actual}"
        )));
    }
    let model = crate::store_model::StoreModel::from_bytes(&bytes)?;
    if model.schema() != expected_schema {
        return Err(BundleError::Integrity(format!(
            "manifest/store model disagree on feature_schema: manifest={declared_schema:?} model={:?}",
            model.schema().as_str()
        )));
    }
    for (key, got) in [("platt_a", model.platt_a), ("platt_b", model.platt_b)] {
        let declared = meta
            .get(key)
            .and_then(serde_json::Value::as_f64)
            .unwrap_or(f64::NAN);
        if declared.is_nan() || (got - declared).abs() > 1e-9 * got.abs().max(1.0) {
            return Err(BundleError::Integrity(format!(
                "manifest/store model disagree on {key}: {got:?} != {declared:?}"
            )));
        }
    }
    Ok(model)
}

/// Loads the audit-only veto model named by `layers.store_veto`: path-safe
/// regular file, sha256 against the manifest, feature schema and model id
/// agreeing with the manifest and with the store meta model.
fn load_veto_model(
    dir: &Path,
    meta: &serde_json::Value,
    store_model: Option<&crate::store_model::StoreModel>,
) -> Result<crate::veto::VetoModel, BundleError> {
    let field = |key: &str| {
        meta.get(key)
            .and_then(serde_json::Value::as_str)
            .ok_or_else(|| BundleError::Integrity(format!("layers.store_veto.{key} missing")))
    };
    let Some(store_model) = store_model else {
        return Err(BundleError::Integrity(
            "layers.store_veto needs layers.store_meta".to_owned(),
        ));
    };
    let rel = field("path")?;
    validate_payload_rel_path(rel)?;
    let want = field("sha256")?;
    let declared_schema = field("feature_schema")?;
    let declared_id = field("model_id")?;
    let bytes = read_regular_bounded(&dir.join(rel), crate::veto::MAX_VETO_MODEL_BYTES)?;
    let actual = bytes_sha256(&bytes);
    if actual != want {
        return Err(BundleError::Integrity(format!(
            "veto model sha256 mismatch: manifest={want} actual={actual}"
        )));
    }
    let model = crate::veto::VetoModel::from_bytes(&bytes)?;
    if model.schema().as_str() != declared_schema || model.schema() != store_model.schema() {
        return Err(BundleError::Integrity(format!(
            "veto model feature_schema {:?} disagrees with manifest {declared_schema:?} or the store model {:?}",
            model.schema().as_str(),
            store_model.schema().as_str()
        )));
    }
    if model.model_id() != declared_id {
        return Err(BundleError::Integrity(format!(
            "manifest/veto model disagree on model_id: {declared_id:?} != {:?}",
            model.model_id()
        )));
    }
    Ok(model)
}

impl Bundle {
    /// File name of the store-evidence meta model inside the bundle, when
    /// the manifest declares one.
    pub fn store_model_file(&self) -> Option<&str> {
        self.manifest
            .layers
            .store_meta
            .as_ref()
            .and_then(|m| m.get("path"))
            .and_then(serde_json::Value::as_str)
    }

    /// File name of the audit-only veto model inside the bundle, when the
    /// manifest declares one.
    pub fn veto_model_file(&self) -> Option<&str> {
        self.manifest
            .layers
            .store_veto
            .as_ref()
            .and_then(|m| m.get("path"))
            .and_then(serde_json::Value::as_str)
    }

    /// Identity of everything that scores: the payload digest, or — with a
    /// store meta model — `sha256(model_digest || store model sha256)`, so
    /// verdict caches keyed by model identity move when either changes.
    pub fn identity_digest(&self) -> String {
        let store_sha = self
            .manifest
            .layers
            .store_meta
            .as_ref()
            .and_then(|m| m.get("sha256"))
            .and_then(serde_json::Value::as_str);
        let veto_sha = self
            .manifest
            .layers
            .store_veto
            .as_ref()
            .and_then(|m| m.get("sha256"))
            .and_then(serde_json::Value::as_str);
        match (store_sha, veto_sha) {
            (None, _) => self.manifest.model_digest.clone(),
            (Some(sha), None) => {
                bytes_sha256(format!("{}\n{sha}", self.manifest.model_digest).as_bytes())
            }
            // The shadow score is part of the cached evidence, so a new veto
            // model must move the identity too.
            (Some(sha), Some(veto)) => {
                bytes_sha256(format!("{}\n{sha}\n{veto}", self.manifest.model_digest).as_bytes())
            }
        }
    }

    /// Loads and fully verifies a bundle directory: manifest JSON, schema/kind
    /// & feature boundary checks, path-safe regular payload file, payload
    /// sha256 against `manifest.payload.sha256` and `manifest.model_digest`,
    /// SYLM parse and manifest/payload agreement on the five scoring
    /// coefficients.
    ///
    /// # Errors
    ///
    /// Returns [`BundleError`] on any integrity, format or consistency
    /// failure. A bundle that fails verification must not be used at all.
    /// Verifies the integrity of a bundle **without** checking its
    /// signature.
    ///
    /// The returned bundle carries [`SignatureStatus::Unverified`] (or
    /// [`SignatureStatus::Unsigned`]) — it can never unlock
    /// [`EnforcementMode::Enforce`]. Use [`Bundle::verify_signed`] when the
    /// signature must be proven.
    ///
    /// # Errors
    ///
    /// Returns [`BundleError`] on any integrity, format or consistency
    /// failure. A bundle that fails verification must not be used at all.
    pub fn verify(dir: &Path) -> Result<Self, BundleError> {
        let manifest_bytes = read_regular_bounded(&dir.join(MANIFEST_FILE), MAX_MANIFEST_BYTES)?;
        let manifest_raw = std::str::from_utf8(&manifest_bytes)
            .map_err(|e| BundleError::BadManifest(e.to_string()))?;
        let manifest: Manifest = serde_json::from_str(manifest_raw)
            .map_err(|e| BundleError::BadManifest(e.to_string()))?;
        if manifest.schema_version != MANIFEST_SCHEMA_VERSION {
            return Err(BundleError::Integrity(format!(
                "unsupported manifest schema_version {}",
                manifest.schema_version
            )));
        }
        if manifest.kind != MANIFEST_KIND {
            return Err(BundleError::Integrity(format!(
                "unexpected manifest kind {:?}",
                manifest.kind
            )));
        }
        if manifest.feature_boundary != "strictly_ssdeep_only" {
            return Err(BundleError::Integrity(format!(
                "unexpected feature boundary {:?}",
                manifest.feature_boundary
            )));
        }
        if manifest.signature.algorithm != "ed25519" {
            return Err(BundleError::Integrity(format!(
                "unsupported signature algorithm {:?}",
                manifest.signature.algorithm
            )));
        }
        if manifest.model_digest != manifest.payload.sha256 {
            return Err(BundleError::Integrity(format!(
                "manifest model_digest ({}) disagrees with payload.sha256 ({})",
                manifest.model_digest, manifest.payload.sha256
            )));
        }
        validate_payload_rel_path(&manifest.payload.path)?;
        let payload_path = dir.join(&manifest.payload.path);
        let payload_bytes = read_regular_bounded(&payload_path, MAX_PAYLOAD_BYTES)?;
        let actual = bytes_sha256(&payload_bytes);
        if actual != manifest.payload.sha256 {
            return Err(BundleError::Integrity(format!(
                "payload sha256 mismatch: manifest={} actual={actual}",
                manifest.payload.sha256
            )));
        }
        let payload = load_payload_bytes(&payload_bytes)?;
        // Production runs the Phase 7 reranker only: a SYLM v1 bundle (the
        // 38-feature Layer B of Phase 6B) must be refused, never scored
        // with the 60-feature vector (issue #18, architect note_1831 §6).
        if !payload.is_phase7() {
            return Err(BundleError::Integrity(format!(
                "bundle payload is SYLM v{}; Phase 7 requires SYLM v2 (60 pair features)",
                payload.format_version
            )));
        }
        if payload.pair_feature_count != crate::features_v2::PAIR_FEATURE_COUNT_V2 {
            return Err(BundleError::Integrity(format!(
                "bundle carries {} pair features, expected {}",
                payload.pair_feature_count,
                crate::features_v2::PAIR_FEATURE_COUNT_V2
            )));
        }
        // Layer C compatibility (issue #18, note_1874): the manifest's
        // declared Layer C kind must match the payload. A `zone_blend_v1`
        // manifest requires the SYLM v3 C blend block; a baseline manifest
        // must not carry one. This refuses an old bundle scored with the
        // new C model and a new C model loaded into an old loader.
        let declared_c = manifest
            .layers
            .layer_c_direct
            .get("type")
            .and_then(|v| v.as_str())
            .unwrap_or("");
        let has_blend = payload.layer_c.is_some();
        if declared_c == "zone_blend_v1" && !has_blend {
            return Err(BundleError::Integrity(
                "manifest declares zone_blend_v1 Layer C but the payload has no C blend block (SYLM v3 required)".to_owned(),
            ));
        }
        if declared_c != "zone_blend_v1" && has_blend {
            return Err(BundleError::Integrity(format!(
                "payload carries a Layer C blend block but the manifest declares {declared_c:?}"
            )));
        }
        for (name, got, want) in coefficient_checks(&manifest, &payload) {
            // Manifest coefficients are JSON-serialized floats and may differ
            // from the payload f64 by a round-trip ULP; compare with a small
            // relative tolerance. A missing (NaN) manifest value still fails.
            let mismatch = if want.is_nan() {
                true
            } else {
                (got - want).abs() > 1e-9 * got.abs().max(want.abs()).max(1.0)
            };
            if mismatch {
                return Err(BundleError::Integrity(format!(
                    "manifest/payload disagree on {name}: {got:?} != {want:?}"
                )));
            }
        }
        let store_model = match &manifest.layers.store_meta {
            None => None,
            Some(meta) => Some(load_store_model(dir, meta)?),
        };
        let veto_model = match &manifest.layers.store_veto {
            None => None,
            Some(meta) => Some(load_veto_model(dir, meta, store_model.as_ref())?),
        };
        let signature_status = if manifest.signature.is_signed() {
            SignatureStatus::Unverified
        } else {
            SignatureStatus::Unsigned
        };
        Ok(Self {
            manifest,
            payload,
            store_model,
            veto_model,
            signature_status,
        })
    }

    /// Verifies the integrity of a bundle **and** its Ed25519 signature.
    ///
    /// This is the only way to obtain a bundle that may unlock
    /// [`EnforcementMode::Enforce`]: the signature must verify against a
    /// trusted public key of the trust store, selected by
    /// `signature.key_id`.
    ///
    /// # Errors
    ///
    /// - [`BundleError`] on any integrity failure,
    /// - [`BundleError::Signing`] when the signature is missing, names an
    ///   unknown key, is malformed or does not verify.
    pub fn verify_signed(dir: &Path, keyring: &KeyRing) -> Result<Self, BundleError> {
        let mut bundle = Bundle::verify(dir)?;
        let key_id = verify_signature(&bundle.manifest, keyring)
            .map_err(|err| BundleError::Signing(err.to_string()))?;
        bundle.signature_status = SignatureStatus::Verified { key_id };
        Ok(bundle)
    }

    /// True when the bundle may drive blocking decisions.
    ///
    /// Equivalent to `effective_mode() == EnforcementMode::Enforce`, but
    /// answers the operational question directly.
    pub fn enforce_eligible(&self) -> bool {
        self.effective_mode() == EnforcementMode::Enforce
    }

    /// True when the manifest policy declares a calibrated model.
    ///
    /// Calibration alone does **not** unlock blocking; the signature must be
    /// verified as well (see [`Bundle::enforce_eligible`]).
    pub fn calibrated(&self) -> bool {
        self.manifest.policy.calibrated
    }

    /// Effective enforcement mode under the spec §5 safety rules:
    ///
    /// - no cryptographically verified Ed25519 signature
    ///   ([`SignatureStatus::Verified`]) → [`EnforcementMode::AuditOnly`],
    /// - uncalibrated policy or `enforce_allowed == false` → AuditOnly,
    /// - `audit_only == true` → AuditOnly,
    /// - explicit `default_mode == "enforce"` → [`EnforcementMode::Enforce`].
    ///
    /// The export default is `audit_only: true`, so a fresh artifact can
    /// never silently reach enforce mode. A manifest that merely *claims*
    /// `signature.status = "signed"` is not enough: only
    /// [`Bundle::verify_signed`] sets the verified state.
    pub fn effective_mode(&self) -> EnforcementMode {
        if !self.signature_status.is_verified() {
            return EnforcementMode::AuditOnly;
        }
        if !self.manifest.policy.calibrated || !self.manifest.policy.enforce_allowed {
            return EnforcementMode::AuditOnly;
        }
        if self.manifest.policy.audit_only {
            return EnforcementMode::AuditOnly;
        }
        match self.manifest.policy.default_mode.as_str() {
            "enforce" => EnforcementMode::Enforce,
            _ => EnforcementMode::AuditOnly,
        }
    }
}

/// The scoring coefficients that must agree between manifest and payload
/// (same list as the Python `verify_manifest`). For a SYLM v3 zone-blend
/// bundle the baseline f16 Layer C in the header is unused, so the zone
/// blend coefficients are checked instead.
fn coefficient_checks(manifest: &Manifest, payload: &Payload) -> Vec<(&'static str, f64, f64)> {
    let lc = &manifest.layers.layer_c_direct;
    let lb = &manifest.layers.layer_b_reranker;
    let get = |v: &serde_json::Value, k: &str| v[k].as_f64().unwrap_or(f64::NAN);
    let mut checks = Vec::new();
    if let Some(blend) = &payload.layer_c {
        checks.push((
            "layer_c zone_platt_a",
            blend.zone_platt_a,
            get(lc, "zone_platt_a"),
        ));
        checks.push((
            "layer_c zone_platt_b",
            blend.zone_platt_b,
            get(lc, "zone_platt_b"),
        ));
        checks.push((
            "layer_c zone_intercept",
            blend.zone_intercept,
            get(lc, "zone_intercept"),
        ));
        checks.push((
            "layer_c blend_intercept",
            blend.blend_intercept,
            get(lc, "blend_intercept"),
        ));
    } else {
        checks.push(("layer_c platt_a", payload.lc_platt_a, get(lc, "platt_a")));
        checks.push(("layer_c platt_b", payload.lc_platt_b, get(lc, "platt_b")));
        checks.push((
            "layer_c intercept",
            payload.lc_intercept,
            get(lc, "intercept"),
        ));
    }
    checks.push(("layer_b platt_a", payload.lb_platt_a, get(lb, "platt_a")));
    checks.push(("layer_b platt_b", payload.lb_platt_b, get(lb, "platt_b")));
    checks
}
