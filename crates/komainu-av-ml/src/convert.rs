//! Conversion of a bundle's side models into the compact binary form.
//!
//! The store meta model may ship as `sylence_store_model.json` or as `KAVS`
//! ([`crate::store_model::STORE_BIN_MAGIC`]); the veto model as
//! `sylence_veto_model.json` or as `KAVV` ([`crate::veto::VETO_BIN_MAGIC`]).
//! The production loader accepts both forms, so the publisher decides per
//! bundle which one to ship: the binary form carries no feature names and no
//! provenance and is several times smaller.
//!
//! [`convert_bundle`] is that build-time step. It loads the source bundle
//! through the production loader — so it writes exactly the floats the JSON
//! loader scores with — writes the binary files, rewrites the manifest and
//! then loads the result again and compares it with the source, model for
//! model. The output is a complete bundle directory: the payload, the binary
//! side models and the manifest, nothing else.

use std::path::{Path, PathBuf};
use std::{fs, io};

use serde::Serialize;
use serde_json::Value;
use sha2::{Digest as ShaDigest, Sha256};

use crate::bundle::BundleError;
use crate::manifest::{Bundle, MANIFEST_FILE};
use crate::store_model::STORE_BIN_FILE;
use crate::veto::VETO_BIN_FILE;

/// Role of one file inside a bundle.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum FileRole {
    /// The SYLM payload; copied unchanged.
    Payload,
    /// The store meta model.
    StoreModel,
    /// The audit-only veto model.
    VetoModel,
}

/// Options of [`convert_bundle`].
#[derive(Debug, Clone, Copy, Default)]
pub struct ConvertOptions {
    /// Allow converting a signed bundle by dropping its signature. The file
    /// digests of the side models are part of the signed message, so a bundle
    /// whose side models change can never keep the signature of its source;
    /// it has to be signed again offline.
    pub drop_signature: bool,
}

/// One file of the converted bundle.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct ConvertedFile {
    /// Role of the file inside the bundle.
    pub role: FileRole,
    /// File name inside the source bundle directory.
    pub source_name: String,
    /// File name inside the converted bundle directory.
    pub output_name: String,
    /// Size of the source file in bytes.
    pub source_bytes: u64,
    /// Size of the converted file in bytes.
    pub output_bytes: u64,
    /// `sha256:<hex>` of the converted file.
    pub output_sha256: String,
    /// Whether the file content changed.
    pub changed: bool,
}

/// Outcome of a successful [`convert_bundle`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct ConvertReport {
    /// `model_id` of the bundle (the conversion never changes it).
    pub model_id: String,
    /// The files of the converted bundle.
    pub files: Vec<ConvertedFile>,
    /// Whether the signature of a signed source bundle was dropped.
    pub signature_dropped: bool,
    /// Identity digest of the source bundle. The identity covers the side
    /// model file digests, so it always moves when a side model changes and
    /// every verdict cache keyed by it starts empty.
    pub identity_before: String,
    /// Identity digest of the converted bundle.
    pub identity_after: String,
}

/// Failures of [`convert_bundle`]. On failure the output directory holds no
/// file of the converted bundle.
#[derive(Debug, thiserror::Error)]
pub enum ConvertError {
    /// The source bundle could not be read, does not verify or cannot be encoded.
    #[error("source bundle: {0}")]
    Source(BundleError),
    /// The source bundle declares no store meta model.
    #[error("the source bundle declares no `layers.store_meta`; there is nothing to convert")]
    NothingToConvert,
    /// The source bundle is signed and the caller did not allow dropping the
    /// signature.
    #[error(
        "the source bundle is signed (key {}): the side model digests are part of the \
         signed message, so the converted bundle cannot keep the signature; convert with \
         `drop_signature` and sign the result again offline",
        key_id.as_deref().unwrap_or("<unnamed>")
    )]
    Signed {
        /// `signature.key_id` of the source bundle.
        key_id: Option<String>,
    },
    /// The output directory cannot be used, or writing into it failed.
    #[error("output directory {}: {message}", path.display())]
    Output {
        /// The output directory.
        path: PathBuf,
        /// What went wrong.
        message: String,
    },
    /// The converted bundle does not verify.
    #[error("the converted bundle does not verify: {0}")]
    Verify(BundleError),
    /// The converted bundle verifies but is not identical to its source.
    #[error("the converted bundle differs from its source: {0}")]
    Mismatch(String),
}

/// Documentation tag written next to the path of a converted side model.
const STORE_BIN_FORMAT: &str = "KAVS v1";
/// Documentation tag written next to the path of a converted veto model.
const VETO_BIN_FORMAT: &str = "KAVV v1";
/// Seed of the xorshift generator behind the probe vectors.
const PROBE_SEED: u64 = 0x9E37_79B9_7F4A_7C15;
/// Number of probe vectors the equivalence gate scores.
const PROBE_VECTORS: usize = 256;

/// The binary side model written for one layer.
struct SideModel {
    role: FileRole,
    source_name: String,
    source_bytes: u64,
    output_name: &'static str,
    format: &'static str,
    bytes: Vec<u8>,
    changed: bool,
}

impl SideModel {
    /// Encodes one model and compares the result with the file the source
    /// bundle ships for it.
    fn encode(
        role: FileRole,
        source_name: Option<&str>,
        output_name: &'static str,
        format: &'static str,
        bytes: Vec<u8>,
        source: &Path,
    ) -> Result<Self, ConvertError> {
        let Some(source_name) = source_name else {
            return Err(ConvertError::Source(BundleError::Integrity(format!(
                "the manifest declares a {role:?} layer without a path"
            ))));
        };
        let source_bytes = fs::read(source.join(source_name))
            .map_err(|err| ConvertError::Source(BundleError::Io(err.to_string())))?;
        Ok(Self {
            role,
            changed: source_bytes != bytes,
            source_bytes: source_bytes.len() as u64,
            source_name: source_name.to_owned(),
            output_name,
            format,
            bytes,
        })
    }

    fn sha256(&self) -> String {
        let mut hasher = Sha256::new();
        hasher.update(&self.bytes);
        format!("sha256:{:x}", hasher.finalize())
    }

    fn converted(&self) -> ConvertedFile {
        ConvertedFile {
            role: self.role,
            source_name: self.source_name.clone(),
            output_name: self.output_name.to_owned(),
            source_bytes: self.source_bytes,
            output_bytes: self.bytes.len() as u64,
            output_sha256: self.sha256(),
            changed: self.changed,
        }
    }
}

/// Converts the bundle at `source` into `output`.
///
/// `output` must be a directory that does not exist yet or is empty, and it
/// must not be the source directory or lie inside it.
///
/// # Errors
///
/// Returns [`ConvertError::NothingToConvert`] for a bundle without a store
/// meta model, [`ConvertError::Signed`] for a signed bundle whose side models
/// change unless [`ConvertOptions::drop_signature`] is set, and
/// [`ConvertError::Mismatch`] when the reloaded result is not bit-identical to
/// the source models. A converted bundle never keeps a signature.
pub fn convert_bundle(
    source: &Path,
    output: &Path,
    options: &ConvertOptions,
) -> Result<ConvertReport, ConvertError> {
    let (src, manifest_text) = load_source(source)?;
    let store = src
        .store_model
        .as_ref()
        .ok_or(ConvertError::NothingToConvert)?;
    let encode = |role: FileRole,
                  name: Option<&str>,
                  output_name: &'static str,
                  format: &'static str,
                  bytes: Vec<u8>| {
        SideModel::encode(role, name, output_name, format, bytes, source)
    };

    // Everything fallible is decided before the output directory is touched.
    let mut side_models = vec![encode(
        FileRole::StoreModel,
        src.store_model_file(),
        STORE_BIN_FILE,
        STORE_BIN_FORMAT,
        store.to_binary_bytes().map_err(ConvertError::Source)?,
    )?];
    if let (Some(veto), Some(name)) = (&src.veto_model, src.veto_model_file()) {
        side_models.push(encode(
            FileRole::VetoModel,
            Some(name),
            VETO_BIN_FILE,
            VETO_BIN_FORMAT,
            veto.to_binary_bytes().map_err(ConvertError::Source)?,
        )?);
    }
    let side_models_changed = side_models.iter().any(|model| model.changed);
    let signed = src.manifest.signature.is_signed();
    if signed && side_models_changed && !options.drop_signature {
        return Err(ConvertError::Signed {
            key_id: src.manifest.signature.key_id.clone(),
        });
    }
    let signature_dropped = signed && side_models_changed;
    let manifest = rewritten_manifest(&manifest_text, &side_models, signature_dropped)?;
    let payload_name = src.manifest.payload.path.clone();

    let output = absolute_output(source, output)?;
    let created_dir = !output.exists();
    let result = write_and_verify(
        source,
        &output,
        created_dir,
        &payload_name,
        &side_models,
        &manifest,
        &src,
    );
    let (out, payload_bytes) = match result {
        Ok(written) => written,
        Err(err) => {
            cleanup(&output, created_dir);
            return Err(err);
        }
    };

    let mut files = Vec::with_capacity(side_models.len() + 1);
    files.push(ConvertedFile {
        role: FileRole::Payload,
        source_name: payload_name.clone(),
        output_name: payload_name,
        source_bytes: payload_bytes,
        output_bytes: payload_bytes,
        output_sha256: out.manifest.payload.sha256.clone(),
        changed: false,
    });
    files.extend(side_models.iter().map(SideModel::converted));
    Ok(ConvertReport {
        model_id: src.manifest.model_id.clone(),
        files,
        signature_dropped,
        identity_before: src.identity_digest(),
        identity_after: out.identity_digest(),
    })
}

/// Loads the source bundle and its manifest text, refusing a manifest that
/// changes while the bundle is being read.
fn load_source(source: &Path) -> Result<(Bundle, String), ConvertError> {
    let io_error = |err: io::Error| ConvertError::Source(BundleError::Io(err.to_string()));
    let manifest_path = source.join(MANIFEST_FILE);
    let manifest_text = fs::read_to_string(&manifest_path).map_err(io_error)?;
    let bundle = Bundle::verify(source).map_err(ConvertError::Source)?;
    if fs::read_to_string(&manifest_path).map_err(io_error)? != manifest_text {
        return Err(ConvertError::Source(BundleError::Integrity(
            "the manifest changed while the bundle was being read".to_owned(),
        )));
    }
    Ok((bundle, manifest_text))
}

/// Resolves `output` to an absolute path and enforces the directory rules:
/// absent or empty, not a symlink, not inside the source bundle.
fn absolute_output(source: &Path, output: &Path) -> Result<PathBuf, ConvertError> {
    let reject = |message: String| ConvertError::Output {
        path: output.to_owned(),
        message,
    };
    let name = output
        .file_name()
        .ok_or_else(|| reject("has no directory name".to_owned()))?;
    let parent = output
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let resolved = parent
        .canonicalize()
        .map_err(|err| reject(format!("cannot be located: {err}")))?
        .join(name);
    let source = source
        .canonicalize()
        .map_err(|err| ConvertError::Source(BundleError::Io(err.to_string())))?;
    if resolved == source || resolved.starts_with(&source) {
        return Err(reject(
            "must not be the source bundle or lie inside it".to_owned(),
        ));
    }
    match fs::symlink_metadata(output) {
        Ok(meta) => {
            if meta.file_type().is_symlink() || !meta.is_dir() {
                return Err(reject("exists and is not a directory".to_owned()));
            }
            if fs::read_dir(output)
                .map_err(|err| reject(err.to_string()))?
                .next()
                .is_some()
            {
                return Err(reject("exists and is not empty".to_owned()));
            }
        }
        Err(err) if err.kind() == io::ErrorKind::NotFound => {}
        Err(err) => return Err(reject(err.to_string())),
    }
    Ok(resolved)
}

/// Writes the converted bundle and runs the equivalence gate. Returns the
/// reloaded bundle and the payload size.
fn write_and_verify(
    source: &Path,
    output: &Path,
    created_dir: bool,
    payload_name: &str,
    side_models: &[SideModel],
    manifest: &[u8],
    src: &Bundle,
) -> Result<(Bundle, u64), ConvertError> {
    let failed = |err: io::Error| ConvertError::Output {
        path: output.to_owned(),
        message: err.to_string(),
    };
    if created_dir {
        fs::create_dir_all(output).map_err(failed)?;
    }
    let payload_path = output.join(payload_name);
    let payload_bytes = fs::copy(source.join(payload_name), &payload_path).map_err(failed)?;
    force_mode_0644(&payload_path).map_err(failed)?;
    for model in side_models {
        let path = output.join(model.output_name);
        fs::write(&path, &model.bytes).map_err(failed)?;
        force_mode_0644(&path).map_err(failed)?;
    }
    // The manifest goes last: without it the directory is not a bundle.
    let manifest_path = output.join(MANIFEST_FILE);
    fs::write(&manifest_path, manifest).map_err(failed)?;
    force_mode_0644(&manifest_path).map_err(failed)?;

    let out = Bundle::verify(output).map_err(ConvertError::Verify)?;
    let differs = |what: &str| ConvertError::Mismatch(what.to_owned());
    let (Some(src_store), Some(out_store)) = (&src.store_model, &out.store_model) else {
        return Err(differs("store meta model presence"));
    };
    if src_store.to_binary_bytes().map_err(ConvertError::Verify)?
        != out_store.to_binary_bytes().map_err(ConvertError::Verify)?
    {
        return Err(differs("store meta model"));
    }
    let features = src_store.schema().feature_names().len();
    if !probes_agree(
        features,
        |x| src_store.probability(x),
        |x| out_store.probability(x),
    ) {
        return Err(differs("store meta model scores"));
    }
    match (&src.veto_model, &out.veto_model) {
        (Some(src_veto), Some(out_veto)) => {
            if src_veto.to_binary_bytes().map_err(ConvertError::Verify)?
                != out_veto.to_binary_bytes().map_err(ConvertError::Verify)?
                || src_veto.model_id() != out_veto.model_id()
            {
                return Err(differs("veto model"));
            }
            if !probes_agree(features, |x| src_veto.logit(x), |x| out_veto.logit(x)) {
                return Err(differs("veto model scores"));
            }
        }
        (None, None) => {}
        _ => return Err(differs("veto model presence")),
    }
    if out.effective_mode() != src.effective_mode() {
        return Err(differs("effective mode"));
    }
    Ok((out, payload_bytes))
}

/// Removes every regular file from an output directory that was empty before
/// the conversion started, and the directory itself when it was created.
fn cleanup(output: &Path, created_dir: bool) {
    if let Ok(entries) = fs::read_dir(output) {
        for entry in entries.flatten() {
            if entry.file_type().map(|t| t.is_file()).unwrap_or(false) {
                let _ = fs::remove_file(entry.path());
            }
        }
    }
    if created_dir {
        let _ = fs::remove_dir(output);
    }
}

/// Gives a freshly written bundle file the mode `model install` expects:
/// readable, never executable.
fn force_mode_0644(path: &Path) -> io::Result<()> {
    use std::os::unix::fs::PermissionsExt;

    let mut mode = fs::metadata(path)?.permissions();
    mode.set_mode(0o644);
    fs::set_permissions(path, mode)
}

/// Scores deterministic probe vectors with both models; true when every
/// score is bit-identical.
fn probes_agree(
    features: usize,
    source: impl Fn(&[f64]) -> f64,
    output: impl Fn(&[f64]) -> f64,
) -> bool {
    let mut state = PROBE_SEED;
    for round in 0..PROBE_VECTORS {
        let mut x = vec![0.0; features];
        for (i, slot) in x.iter_mut().enumerate() {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            *slot = (state >> 11) as f64 / (1u64 << 53) as f64 * 20.0 - 10.0
                + (round * 7 + i) as f64 * 1e-3;
        }
        if source(&x).to_bits() != output(&x).to_bits() {
            return false;
        }
    }
    true
}

/// Rewrites the manifest: side model paths, digests and format tags, and the
/// signature block when the signature is dropped.
fn rewritten_manifest(
    text: &str,
    side_models: &[SideModel],
    drop_signature: bool,
) -> Result<Vec<u8>, ConvertError> {
    let bad = |message: String| {
        ConvertError::Source(BundleError::Integrity(format!(
            "manifest cannot be rewritten: {message}"
        )))
    };
    let mut manifest: Value = serde_json::from_str(text)
        .map_err(|err| ConvertError::Source(BundleError::BadManifest(err.to_string())))?;
    let layers = manifest
        .get_mut("layers")
        .and_then(Value::as_object_mut)
        .ok_or_else(|| bad("layers is not an object".to_owned()))?;
    for model in side_models {
        let key = match model.role {
            FileRole::StoreModel => "store_meta",
            FileRole::VetoModel => "store_veto",
            FileRole::Payload => continue,
        };
        let layer = layers
            .get_mut(key)
            .and_then(Value::as_object_mut)
            .ok_or_else(|| bad(format!("layers.{key} is not an object")))?;
        layer.insert("path".into(), model.output_name.into());
        layer.insert("sha256".into(), model.sha256().into());
        layer.insert("format".into(), model.format.into());
    }
    if drop_signature {
        let signature = manifest
            .get_mut("signature")
            .and_then(Value::as_object_mut)
            .ok_or_else(|| bad("signature is not an object".to_owned()))?;
        signature.insert("status".into(), "unsigned_dev".into());
        signature.insert("key_id".into(), Value::Null);
        signature.insert("value".into(), Value::Null);
    }
    let mut out = serde_json::to_vec_pretty(&manifest)
        .map_err(|err| ConvertError::Source(BundleError::BadManifest(err.to_string())))?;
    out.push(b'\n');
    Ok(out)
}
