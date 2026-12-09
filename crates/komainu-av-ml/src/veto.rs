//! Veto (second) model over store evidence — research 69/70.
//!
//! A density-matrix network ([`VetoModel`]) reads the same `store-evidence`
//! feature vector as the store meta model, restricted to the store columns
//! (no digest-internal features), and produces a calibrated logit `l2`.
//! The fusion with the live meta model logit `l_v4` is a one-sided veto:
//!
//! ```text
//! fused = l_v4 + min(w · (l2 − l_v4), 0),   w = α / (1 + α)
//! ```
//!
//! so the second model can only lower a score, never raise it. The fused
//! logit is compared against its own threshold ([`VetoModel::threshold_logit`]).
//!
//! Status: audit-only shadow model. The scanner records the fused score and
//! the alarm the shadow rule would raise next to the live decision; no
//! policy reads it (`docs/detection-model.md`, research 70).
//!
//! The input stays strictly ssdeep-derived: every column is a store-evidence
//! feature computed from the digest and the reference store (spec §6).

use std::io::Write;

use flate2::write::ZlibEncoder;
use flate2::Compression;
use serde::Deserialize;

use crate::bundle::{inflate_zlib, BundleError, Reader};
use crate::store_model::StoreFeatureSchema;

/// Format tag of `sylence_veto_model.json`.
pub const VETO_MODEL_FORMAT: &str = "sylence-veto-model-v1";

/// Default file name of the binary veto model inside a bundle (the manifest
/// names the file the bundle actually uses).
pub const VETO_BIN_FILE: &str = "komainu_av_veto.bin";

/// Binary magic header of the `KAVV` v1 veto model ([`VETO_BIN_FILE`]).
///
/// `KAVV` v1 is the compact form of the veto model: no provenance, every
/// float stored as its IEEE-754 bit pattern, so a model read from JSON and
/// the same model read from `KAVV` score identically. The prototypes are
/// stored the way [`VetoModel`] holds them, i.e. already normalized exactly
/// as the JSON loader normalizes them; the reader validates them but never
/// normalizes again.
///
/// ```text
/// u8[4]  "KAVV"
/// u16    version (1), little-endian
/// u8     feature schema code (1..=4, see `StoreFeatureSchema::from_code`)
/// u8     flags (bit 0: the body is zlib-compressed; bit 1: complex model)
/// body:
///   u16      model_id length, then that many UTF-8 bytes
///   u16      n_in, then n_in × u16 column index
///   n_in × f64  preprocess.median
///   n_in × f64  preprocess.scale
///   f64      preprocess.clip
///   u16      dim, u16 n_proto, u16 rank, u16 hidden, u16 n_members
///   f64      platt_a, f64 platt_b, f64 alpha, f64 threshold_logit
///   per member:
///     n_in × f64        norm_weight
///     n_in × f64        norm_bias
///     hidden×n_in f64   enc_mag.w0, hidden f64 enc_mag.b0,
///                       dim×hidden f64 enc_mag.w1, dim f64 enc_mag.b1
///     the same four blocks for enc_phase (complex) or enc_sign (real)
///     n_proto×rank×dim f64 mal_re, then the same length ben_re
///     complex only:    n_proto×rank×dim f64 mal_im, then ben_im
///     f64      log_temp, f64 bias
/// ```
pub const VETO_BIN_MAGIC: &[u8; 4] = b"KAVV";
/// Binary format version of [`VetoModel`].
pub const VETO_BIN_VERSION: u16 = 1;
const VETO_BIN_FLAG_ZLIB: u8 = 1;
const VETO_BIN_FLAG_COMPLEX: u8 = 2;
const MAX_VETO_BIN_DECOMPRESSED: u64 = 64 * 1024 * 1024;

/// Upper bound on the veto model file size.
pub const MAX_VETO_MODEL_BYTES: u64 = 32 * 1024 * 1024;

const MAX_DIM: usize = 1024;
const MAX_PROTO: usize = 64;
const MAX_RANK: usize = 64;
const MAX_MEMBERS: usize = 16;
const LAYER_NORM_EPS: f64 = 1e-5;

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct PreprocessJson {
    median: Vec<f64>,
    scale: Vec<f64>,
    clip: f64,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct MlpJson {
    w0: Vec<f64>,
    b0: Vec<f64>,
    w1: Vec<f64>,
    b1: Vec<f64>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct MemberJson {
    norm_weight: Vec<f64>,
    norm_bias: Vec<f64>,
    enc_mag: MlpJson,
    /// Phase encoder (complex model).
    #[serde(default)]
    enc_phase: Option<MlpJson>,
    /// Sign encoder (real ablation).
    #[serde(default)]
    enc_sign: Option<MlpJson>,
    mal_re: Vec<f64>,
    ben_re: Vec<f64>,
    #[serde(default)]
    mal_im: Option<Vec<f64>>,
    #[serde(default)]
    ben_im: Option<Vec<f64>>,
    log_temp: f64,
    bias: f64,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct VetoModelJson {
    format: String,
    model_id: String,
    feature_schema: String,
    columns: Vec<usize>,
    preprocess: PreprocessJson,
    complex: bool,
    hilbert_dim: usize,
    n_proto: usize,
    rank: usize,
    hidden: usize,
    members: Vec<MemberJson>,
    platt_a: f64,
    platt_b: f64,
    alpha: f64,
    threshold_logit: f64,
    #[serde(default)]
    provenance: serde_json::Value,
}

/// Two-layer encoder `Linear(in, hidden) → SiLU → Linear(hidden, out)`,
/// weights row-major (`w0[h * in + i]`).
#[derive(Debug, Clone)]
struct Mlp {
    w0: Vec<f64>,
    b0: Vec<f64>,
    w1: Vec<f64>,
    b1: Vec<f64>,
}

impl Mlp {
    fn forward(&self, x: &[f64], hidden: &mut [f64], out: &mut [f64]) {
        let n_in = x.len();
        for (h, slot) in hidden.iter_mut().enumerate() {
            let row = &self.w0[h * n_in..(h + 1) * n_in];
            let z = self.b0[h] + dot(row, x);
            *slot = silu(z);
        }
        let n_h = hidden.len();
        for (o, slot) in out.iter_mut().enumerate() {
            let row = &self.w1[o * n_h..(o + 1) * n_h];
            *slot = self.b1[o] + dot(row, hidden);
        }
    }
}

/// One trained network of the ensemble (one seed).
#[derive(Debug, Clone)]
struct Member {
    norm_weight: Vec<f64>,
    norm_bias: Vec<f64>,
    enc_mag: Mlp,
    /// Phase encoder (complex) or sign encoder (real ablation).
    enc_second: Mlp,
    /// Prototypes normalized per prototype (Frobenius norm over rank × dim),
    /// `[k][r][d]` flattened.
    mal_re: Vec<f64>,
    mal_im: Option<Vec<f64>>,
    ben_re: Vec<f64>,
    ben_im: Option<Vec<f64>>,
    log_temp: f64,
    temp: f64,
    bias: f64,
}

/// Audit-only veto model: ensemble of density-matrix networks over the
/// store columns of a store-evidence feature vector, Platt calibrated.
#[derive(Debug, Clone)]
pub struct VetoModel {
    model_id: String,
    schema: StoreFeatureSchema,
    columns: Vec<usize>,
    median: Vec<f64>,
    scale: Vec<f64>,
    clip: f64,
    complex: bool,
    dim: usize,
    n_proto: usize,
    rank: usize,
    hidden: usize,
    members: Vec<Member>,
    /// Platt slope over the ensemble mean logit.
    pub platt_a: f64,
    /// Platt intercept.
    pub platt_b: f64,
    alpha: f64,
    threshold_logit: f64,
}

fn integrity(msg: impl Into<String>) -> BundleError {
    BundleError::Integrity(format!("veto model: {}", msg.into()))
}

fn check_vec(name: &str, v: &[f64], len: usize) -> Result<(), BundleError> {
    if v.len() != len {
        return Err(integrity(format!(
            "{name} has {} values, expected {len}",
            v.len()
        )));
    }
    if !v.iter().all(|x| x.is_finite()) {
        return Err(integrity(format!("{name} has a non-finite value")));
    }
    Ok(())
}

fn check_mlp(
    name: &str,
    m: &MlpJson,
    n_in: usize,
    hidden: usize,
    n_out: usize,
) -> Result<(), BundleError> {
    check_vec(&format!("{name}.w0"), &m.w0, hidden * n_in)?;
    check_vec(&format!("{name}.b0"), &m.b0, hidden)?;
    check_vec(&format!("{name}.w1"), &m.w1, n_out * hidden)?;
    check_vec(&format!("{name}.b1"), &m.b1, n_out)
}

fn into_mlp(m: MlpJson) -> Mlp {
    Mlp {
        w0: m.w0,
        b0: m.b0,
        w1: m.w1,
        b1: m.b1,
    }
}

/// Normalizes each prototype `[r][d]` block of `re` (and `im`) by its joint
/// Frobenius norm plus `1e-8`, as the training code does on every forward.
fn normalize_protos(re: &mut [f64], im: Option<&mut [f64]>, n_proto: usize, block: usize) {
    let mut im = im;
    for k in 0..n_proto {
        let range = k * block..(k + 1) * block;
        let mut sq: f64 = re[range.clone()].iter().map(|v| v * v).sum();
        if let Some(im) = im.as_deref() {
            sq += im[range.clone()].iter().map(|v| v * v).sum::<f64>();
        }
        let norm = sq.sqrt() + 1e-8;
        re[range.clone()].iter_mut().for_each(|v| *v /= norm);
        if let Some(im) = im.as_deref_mut() {
            im[range].iter_mut().for_each(|v| *v /= norm);
        }
    }
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn sigmoid(z: f64) -> f64 {
    1.0 / (1.0 + (-z).exp())
}

fn silu(z: f64) -> f64 {
    z * sigmoid(z)
}

/// `torch.nn.functional.softplus` with `beta = 1`, `threshold = 20`.
fn softplus(z: f64) -> f64 {
    if z > 20.0 {
        z
    } else {
        z.exp().ln_1p()
    }
}

fn logsumexp(v: &[f64]) -> f64 {
    let m = v.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    m + v.iter().map(|x| (x - m).exp()).sum::<f64>().ln()
}

fn l2_normalize(v: &mut [f64]) {
    let norm = v.iter().map(|x| x * x).sum::<f64>().sqrt() + 1e-8;
    v.iter_mut().for_each(|x| *x /= norm);
}

impl VetoModel {
    /// Parses a veto model in either compact binary (`KAVV`) or JSON format.
    ///
    /// # Errors
    ///
    /// [`BundleError`] when the payload is corrupt, unsupported or fails validation.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, BundleError> {
        if bytes.starts_with(VETO_BIN_MAGIC) {
            Self::from_binary_bytes(bytes)
        } else {
            Self::from_json_bytes(bytes)
        }
    }

    /// Parses and validates a compact binary `KAVV` v1 veto model (no provenance
    /// metadata, zlib-compressed little-endian weights).
    ///
    /// # Errors
    ///
    /// [`BundleError`] when the header, compression, schema, dimensions or
    /// any weight block is invalid.
    pub fn from_binary_bytes(bytes: &[u8]) -> Result<Self, BundleError> {
        if !bytes.starts_with(VETO_BIN_MAGIC) {
            return Err(BundleError::BadMagic);
        }
        if bytes.len() < 8 {
            return Err(BundleError::Truncated("veto model header"));
        }
        let version = u16::from_le_bytes([bytes[4], bytes[5]]);
        if version != VETO_BIN_VERSION {
            return Err(BundleError::UnsupportedVersion(u32::from(version)));
        }
        let Some(schema) = StoreFeatureSchema::from_code(bytes[6]) else {
            return Err(integrity(format!(
                "binary has unsupported schema code {}",
                bytes[6]
            )));
        };
        let flags = bytes[7];
        if flags & !(VETO_BIN_FLAG_ZLIB | VETO_BIN_FLAG_COMPLEX) != 0 {
            return Err(integrity(format!("binary has unknown flags {flags:#x}")));
        }
        let complex = flags & VETO_BIN_FLAG_COMPLEX != 0;
        let decompressed: Vec<u8>;
        let body: &[u8] = if flags & VETO_BIN_FLAG_ZLIB != 0 {
            decompressed = inflate_zlib(&bytes[8..], MAX_VETO_BIN_DECOMPRESSED)?;
            &decompressed
        } else {
            &bytes[8..]
        };

        let mut r = Reader::new(body);
        let id_len = usize::from(r.u16("veto model_id_len")?);
        let id_bytes = r.take(id_len, "veto model_id")?;
        let model_id = std::str::from_utf8(id_bytes)
            .map_err(|_| integrity("model_id is not valid UTF-8"))?
            .to_owned();
        validate_model_id(&model_id).map_err(integrity)?;

        let n_features = schema.feature_names().len();
        let n_in = usize::from(r.u16("veto n_in")?);
        if n_in == 0 || n_in > n_features {
            return Err(integrity(format!(
                "{n_in} columns for a {n_features}-feature schema"
            )));
        }
        let columns: Vec<usize> = r
            .u16_slice(n_in, "veto columns")?
            .into_iter()
            .map(usize::from)
            .collect();
        if let Some(c) = columns.iter().find(|&&c| c >= n_features) {
            return Err(integrity(format!(
                "column {c} out of range ({n_features} features)"
            )));
        }
        let mut seen = columns.clone();
        seen.sort_unstable();
        seen.dedup();
        if seen.len() != n_in {
            return Err(integrity("duplicate columns"));
        }
        let median = r.f64_slice(n_in, "veto median")?;
        let scale = r.f64_slice(n_in, "veto scale")?;
        let clip = r.f64("veto clip")?;
        check_vec("preprocess.median", &median, n_in)?;
        check_vec("preprocess.scale", &scale, n_in)?;
        if !scale.iter().all(|s| *s > 0.0) {
            return Err(integrity("preprocess.scale must be positive"));
        }
        if !(clip.is_finite() && clip > 0.0) {
            return Err(integrity("preprocess.clip must be positive"));
        }

        let dim = usize::from(r.u16("veto dim")?);
        let n_proto = usize::from(r.u16("veto n_proto")?);
        let rank = usize::from(r.u16("veto rank")?);
        let hidden = usize::from(r.u16("veto hidden")?);
        let n_members = usize::from(r.u16("veto n_members")?);
        if !(1..=MAX_DIM).contains(&dim)
            || !(1..=MAX_PROTO).contains(&n_proto)
            || !(1..=MAX_RANK).contains(&rank)
            || !(1..=MAX_DIM).contains(&hidden)
        {
            return Err(integrity(format!(
                "dimensions out of range: D={dim} K={n_proto} R={rank} hidden={hidden}"
            )));
        }
        if n_members == 0 || n_members > MAX_MEMBERS {
            return Err(integrity(format!("{n_members} ensemble members")));
        }
        let platt_a = r.f64("veto platt_a")?;
        let platt_b = r.f64("veto platt_b")?;
        let alpha = r.f64("veto alpha")?;
        let threshold_logit = r.f64("veto threshold_logit")?;
        for (key, v) in [
            ("platt_a", platt_a),
            ("platt_b", platt_b),
            ("threshold_logit", threshold_logit),
        ] {
            if !v.is_finite() {
                return Err(integrity(format!("{key} is not finite")));
            }
        }
        if !(alpha.is_finite() && alpha > 0.0) {
            return Err(integrity("alpha must be positive"));
        }

        let block = rank * dim;
        let proto_len = n_proto * block;
        let mut members = Vec::with_capacity(n_members);
        for i in 0..n_members {
            let p = |s: &str| format!("members[{i}].{s}");
            let norm_weight = r.f64_slice(n_in, "veto norm_weight")?;
            let norm_bias = r.f64_slice(n_in, "veto norm_bias")?;
            check_vec(&p("norm_weight"), &norm_weight, n_in)?;
            check_vec(&p("norm_bias"), &norm_bias, n_in)?;
            let read_mlp = |r: &mut Reader<'_>, tag: &str| -> Result<Mlp, BundleError> {
                let w0 = r.f64_slice(hidden * n_in, "veto mlp.w0")?;
                let b0 = r.f64_slice(hidden, "veto mlp.b0")?;
                let w1 = r.f64_slice(dim * hidden, "veto mlp.w1")?;
                let b1 = r.f64_slice(dim, "veto mlp.b1")?;
                check_vec(&format!("{tag}.w0"), &w0, hidden * n_in)?;
                check_vec(&format!("{tag}.b0"), &b0, hidden)?;
                check_vec(&format!("{tag}.w1"), &w1, dim * hidden)?;
                check_vec(&format!("{tag}.b1"), &b1, dim)?;
                Ok(Mlp { w0, b0, w1, b1 })
            };
            let enc_mag = read_mlp(&mut r, &p("enc_mag"))?;
            let enc_second = read_mlp(&mut r, &p(if complex { "enc_phase" } else { "enc_sign" }))?;
            // The stored prototypes are the normalized ones: normalizing is
            // not idempotent (the epsilon in the norm), so doing it again
            // would rescale every prototype and break parity with JSON.
            let mal_re = r.f64_slice(proto_len, "veto mal_re")?;
            let ben_re = r.f64_slice(proto_len, "veto ben_re")?;
            check_vec(&p("mal_re"), &mal_re, proto_len)?;
            check_vec(&p("ben_re"), &ben_re, proto_len)?;
            let (mal_im, ben_im) = if complex {
                let mi = r.f64_slice(proto_len, "veto mal_im")?;
                let bi = r.f64_slice(proto_len, "veto ben_im")?;
                check_vec(&p("mal_im"), &mi, proto_len)?;
                check_vec(&p("ben_im"), &bi, proto_len)?;
                (Some(mi), Some(bi))
            } else {
                (None, None)
            };
            let log_temp = r.f64("veto log_temp")?;
            let bias = r.f64("veto bias")?;
            if !(log_temp.is_finite() && bias.is_finite()) {
                return Err(integrity(p("log_temp/bias not finite")));
            }
            members.push(Member {
                norm_weight,
                norm_bias,
                enc_mag,
                enc_second,
                mal_re,
                mal_im,
                ben_re,
                ben_im,
                log_temp,
                temp: log_temp.clamp(-2.0, 4.0).exp(),
                bias,
            });
        }
        r.done()?;
        Ok(Self {
            model_id,
            schema,
            columns,
            median,
            scale,
            clip,
            complex,
            dim,
            n_proto,
            rank,
            hidden,
            members,
            platt_a,
            platt_b,
            alpha,
            threshold_logit,
        })
    }

    /// Serializes this veto model into the compact zlib-compressed `KAVV` v1
    /// binary format without provenance strings.
    ///
    /// # Errors
    ///
    /// Returns [`BundleError::Io`] if zlib compression fails.
    pub fn to_binary_bytes(&self) -> Result<Vec<u8>, BundleError> {
        let push_f64s = |buf: &mut Vec<u8>, vals: &[f64]| {
            for &v in vals {
                buf.extend_from_slice(&v.to_le_bytes());
            }
        };
        let push_mlp = |buf: &mut Vec<u8>, m: &Mlp| {
            push_f64s(buf, &m.w0);
            push_f64s(buf, &m.b0);
            push_f64s(buf, &m.w1);
            push_f64s(buf, &m.b1);
        };
        let mut raw = Vec::new();
        let id_bytes = self.model_id.as_bytes();
        raw.extend_from_slice(&(id_bytes.len() as u16).to_le_bytes());
        raw.extend_from_slice(id_bytes);
        raw.extend_from_slice(&(self.columns.len() as u16).to_le_bytes());
        for &c in &self.columns {
            raw.extend_from_slice(&(c as u16).to_le_bytes());
        }
        push_f64s(&mut raw, &self.median);
        push_f64s(&mut raw, &self.scale);
        raw.extend_from_slice(&self.clip.to_le_bytes());
        raw.extend_from_slice(&(self.dim as u16).to_le_bytes());
        raw.extend_from_slice(&(self.n_proto as u16).to_le_bytes());
        raw.extend_from_slice(&(self.rank as u16).to_le_bytes());
        raw.extend_from_slice(&(self.hidden as u16).to_le_bytes());
        raw.extend_from_slice(&(self.members.len() as u16).to_le_bytes());
        raw.extend_from_slice(&self.platt_a.to_le_bytes());
        raw.extend_from_slice(&self.platt_b.to_le_bytes());
        raw.extend_from_slice(&self.alpha.to_le_bytes());
        raw.extend_from_slice(&self.threshold_logit.to_le_bytes());
        for m in &self.members {
            push_f64s(&mut raw, &m.norm_weight);
            push_f64s(&mut raw, &m.norm_bias);
            push_mlp(&mut raw, &m.enc_mag);
            push_mlp(&mut raw, &m.enc_second);
            push_f64s(&mut raw, &m.mal_re);
            push_f64s(&mut raw, &m.ben_re);
            if self.complex {
                push_f64s(&mut raw, m.mal_im.as_deref().unwrap_or(&[]));
                push_f64s(&mut raw, m.ben_im.as_deref().unwrap_or(&[]));
            }
            raw.extend_from_slice(&m.log_temp.to_le_bytes());
            raw.extend_from_slice(&m.bias.to_le_bytes());
        }
        let flags = VETO_BIN_FLAG_ZLIB
            | if self.complex {
                VETO_BIN_FLAG_COMPLEX
            } else {
                0
            };
        let mut out = Vec::with_capacity(8 + raw.len() / 2);
        out.extend_from_slice(VETO_BIN_MAGIC);
        out.extend_from_slice(&VETO_BIN_VERSION.to_le_bytes());
        out.push(self.schema.to_code());
        out.push(flags);
        let mut enc = ZlibEncoder::new(out, Compression::best());
        enc.write_all(&raw)?;
        Ok(enc.finish()?)
    }

    /// Parses and validates `sylence_veto_model.json`.
    ///
    /// # Errors
    ///
    /// [`BundleError::Integrity`] when the format, schema, columns or any
    /// weight block is invalid.
    pub fn from_json_bytes(bytes: &[u8]) -> Result<Self, BundleError> {
        let raw: VetoModelJson =
            serde_json::from_slice(bytes).map_err(|e| integrity(e.to_string()))?;
        if raw.format != VETO_MODEL_FORMAT {
            return Err(integrity(format!(
                "format {:?}, expected {VETO_MODEL_FORMAT}",
                raw.format
            )));
        }
        validate_model_id(&raw.model_id).map_err(integrity)?;
        let schema = StoreFeatureSchema::from_tag(&raw.feature_schema).ok_or_else(|| {
            integrity(format!(
                "feature schema {:?} is unsupported",
                raw.feature_schema
            ))
        })?;
        let n_features = schema.feature_names().len();
        let n_in = raw.columns.len();
        if n_in == 0 || n_in > n_features {
            return Err(integrity(format!(
                "{n_in} columns for a {n_features}-feature schema"
            )));
        }
        if let Some(c) = raw.columns.iter().find(|&&c| c >= n_features) {
            return Err(integrity(format!(
                "column {c} out of range ({n_features} features)"
            )));
        }
        let mut seen = raw.columns.clone();
        seen.sort_unstable();
        seen.dedup();
        if seen.len() != n_in {
            return Err(integrity("duplicate columns"));
        }
        let pp = &raw.preprocess;
        check_vec("preprocess.median", &pp.median, n_in)?;
        check_vec("preprocess.scale", &pp.scale, n_in)?;
        if !pp.scale.iter().all(|s| *s > 0.0) {
            return Err(integrity("preprocess.scale must be positive"));
        }
        if !(pp.clip.is_finite() && pp.clip > 0.0) {
            return Err(integrity("preprocess.clip must be positive"));
        }
        let (dim, n_proto, rank, hidden) = (raw.hilbert_dim, raw.n_proto, raw.rank, raw.hidden);
        if !(1..=MAX_DIM).contains(&dim)
            || !(1..=MAX_PROTO).contains(&n_proto)
            || !(1..=MAX_RANK).contains(&rank)
            || !(1..=MAX_DIM).contains(&hidden)
        {
            return Err(integrity(format!(
                "dimensions out of range: D={dim} K={n_proto} R={rank} hidden={hidden}"
            )));
        }
        if raw.members.is_empty() || raw.members.len() > MAX_MEMBERS {
            return Err(integrity(format!("{} ensemble members", raw.members.len())));
        }
        for (key, v) in [
            ("platt_a", raw.platt_a),
            ("platt_b", raw.platt_b),
            ("threshold_logit", raw.threshold_logit),
        ] {
            if !v.is_finite() {
                return Err(integrity(format!("{key} is not finite")));
            }
        }
        if !(raw.alpha.is_finite() && raw.alpha > 0.0) {
            return Err(integrity("alpha must be positive"));
        }
        let block = rank * dim;
        let mut members = Vec::with_capacity(raw.members.len());
        for (i, m) in raw.members.into_iter().enumerate() {
            let p = |s: &str| format!("members[{i}].{s}");
            check_vec(&p("norm_weight"), &m.norm_weight, n_in)?;
            check_vec(&p("norm_bias"), &m.norm_bias, n_in)?;
            check_mlp(&p("enc_mag"), &m.enc_mag, n_in, hidden, dim)?;
            check_vec(&p("mal_re"), &m.mal_re, n_proto * block)?;
            check_vec(&p("ben_re"), &m.ben_re, n_proto * block)?;
            if !(m.log_temp.is_finite() && m.bias.is_finite()) {
                return Err(integrity(p("log_temp/bias not finite")));
            }
            let (second, mal_im, ben_im) = if raw.complex {
                let (Some(phase), Some(mal_im), Some(ben_im)) = (m.enc_phase, m.mal_im, m.ben_im)
                else {
                    return Err(integrity(p(
                        "complex member needs enc_phase, mal_im, ben_im",
                    )));
                };
                if m.enc_sign.is_some() {
                    return Err(integrity(p("complex member must not carry enc_sign")));
                }
                check_mlp(&p("enc_phase"), &phase, n_in, hidden, dim)?;
                check_vec(&p("mal_im"), &mal_im, n_proto * block)?;
                check_vec(&p("ben_im"), &ben_im, n_proto * block)?;
                (phase, Some(mal_im), Some(ben_im))
            } else {
                let Some(sign) = m.enc_sign else {
                    return Err(integrity(p("real member needs enc_sign")));
                };
                if m.enc_phase.is_some() || m.mal_im.is_some() || m.ben_im.is_some() {
                    return Err(integrity(p(
                        "real member must not carry phase or imaginary parts",
                    )));
                }
                check_mlp(&p("enc_sign"), &sign, n_in, hidden, dim)?;
                (sign, None, None)
            };
            let (mut mal_re, mut ben_re) = (m.mal_re, m.ben_re);
            let (mut mal_im, mut ben_im) = (mal_im, ben_im);
            normalize_protos(&mut mal_re, mal_im.as_deref_mut(), n_proto, block);
            normalize_protos(&mut ben_re, ben_im.as_deref_mut(), n_proto, block);
            members.push(Member {
                norm_weight: m.norm_weight,
                norm_bias: m.norm_bias,
                enc_mag: into_mlp(m.enc_mag),
                enc_second: into_mlp(second),
                mal_re,
                mal_im,
                ben_re,
                ben_im,
                log_temp: m.log_temp,
                temp: m.log_temp.clamp(-2.0, 4.0).exp(),
                bias: m.bias,
            });
        }
        let _ = raw.provenance;
        Ok(Self {
            model_id: raw.model_id,
            schema,
            columns: raw.columns,
            median: raw.preprocess.median,
            scale: raw.preprocess.scale,
            clip: raw.preprocess.clip,
            complex: raw.complex,
            dim,
            n_proto,
            rank,
            hidden,
            members,
            platt_a: raw.platt_a,
            platt_b: raw.platt_b,
            alpha: raw.alpha,
            threshold_logit: raw.threshold_logit,
        })
    }

    /// Short identifier recorded with every shadow verdict.
    #[must_use]
    pub fn model_id(&self) -> &str {
        &self.model_id
    }

    /// Feature schema of the input vector.
    #[must_use]
    pub const fn schema(&self) -> StoreFeatureSchema {
        self.schema
    }

    /// Threshold on the fused logit.
    #[must_use]
    pub const fn threshold_logit(&self) -> f64 {
        self.threshold_logit
    }

    /// Fusion strength α (`w = α / (1 + α)`).
    #[must_use]
    pub const fn alpha(&self) -> f64 {
        self.alpha
    }

    /// Robust scaling of the selected columns: non-finite values take the
    /// median, then `clip(asinh((x − median) / scale), ±clip)`.
    fn preprocess(&self, features: &[f64]) -> Vec<f64> {
        self.columns
            .iter()
            .enumerate()
            .map(|(j, &c)| {
                let x = features.get(c).copied().unwrap_or(f64::NAN);
                let x = if x.is_finite() { x } else { self.median[j] };
                ((x - self.median[j]) / self.scale[j])
                    .asinh()
                    .clamp(-self.clip, self.clip)
            })
            .collect()
    }

    /// Fidelity of the state with every prototype: `Σ_r |⟨v_kr|ψ⟩|²`.
    fn fidelities(
        &self,
        re: &[f64],
        im: Option<&[f64]>,
        vre: &[f64],
        vim: Option<&[f64]>,
    ) -> Vec<f64> {
        let d = self.dim;
        (0..self.n_proto)
            .map(|k| {
                (0..self.rank)
                    .map(|r| {
                        let off = (k * self.rank + r) * d;
                        let vr = &vre[off..off + d];
                        match (im, vim) {
                            (Some(im), Some(vim)) => {
                                let vi = &vim[off..off + d];
                                let dot_re = dot(re, vr) + dot(im, vi);
                                let dot_im = dot(im, vr) - dot(re, vi);
                                dot_re * dot_re + dot_im * dot_im
                            }
                            _ => {
                                let t = dot(re, vr);
                                t * t
                            }
                        }
                    })
                    .sum()
            })
            .collect()
    }

    fn member_logit(&self, m: &Member, x: &[f64]) -> f64 {
        let n = x.len() as f64;
        let mean = x.iter().sum::<f64>() / n;
        let var = x.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / n;
        let inv = 1.0 / (var + LAYER_NORM_EPS).sqrt();
        let xn: Vec<f64> = x
            .iter()
            .zip(m.norm_weight.iter().zip(&m.norm_bias))
            .map(|(v, (w, b))| (v - mean) * inv * w + b)
            .collect();
        let mut hidden = vec![0.0; self.hidden];
        let mut a = vec![0.0; self.dim];
        let mut b = vec![0.0; self.dim];
        m.enc_mag.forward(&xn, &mut hidden, &mut a);
        m.enc_second.forward(&xn, &mut hidden, &mut b);
        let (f_mal, f_ben) = if self.complex {
            let mut mag: Vec<f64> = a.iter().map(|z| softplus(*z) + 1e-4).collect();
            l2_normalize(&mut mag);
            let re: Vec<f64> = mag
                .iter()
                .zip(&b)
                .map(|(r, p)| r * (std::f64::consts::PI * p.tanh()).cos())
                .collect();
            let im: Vec<f64> = mag
                .iter()
                .zip(&b)
                .map(|(r, p)| r * (std::f64::consts::PI * p.tanh()).sin())
                .collect();
            (
                self.fidelities(&re, Some(&im), &m.mal_re, m.mal_im.as_deref()),
                self.fidelities(&re, Some(&im), &m.ben_re, m.ben_im.as_deref()),
            )
        } else {
            let mut vec: Vec<f64> = a.iter().zip(&b).map(|(x, y)| x + y).collect();
            l2_normalize(&mut vec);
            (
                self.fidelities(&vec, None, &m.mal_re, None),
                self.fidelities(&vec, None, &m.ben_re, None),
            )
        };
        let scaled = |f: &[f64]| f.iter().map(|v| m.temp * v).collect::<Vec<f64>>();
        logsumexp(&scaled(&f_mal)) - logsumexp(&scaled(&f_ben)) + m.bias
    }

    /// Calibrated logit `l2` of the second model for one store-evidence
    /// feature vector (all columns of [`Self::schema`], in schema order).
    #[must_use]
    pub fn logit(&self, features: &[f64]) -> f64 {
        let x = self.preprocess(features);
        let mean = self
            .members
            .iter()
            .map(|m| self.member_logit(m, &x))
            .sum::<f64>()
            / self.members.len() as f64;
        self.platt_a * mean + self.platt_b
    }

    /// One-sided fusion of the live meta model logit with `l2`.
    #[must_use]
    pub fn fuse(&self, live_logit: f64, l2: f64) -> f64 {
        veto_fuse(live_logit, l2, self.alpha)
    }
}

/// `l_live + min(w · (l2 − l_live), 0)` with `w = α / (1 + α)`: the second
/// model may lower the live score, never raise it.
#[must_use]
pub fn veto_fuse(live_logit: f64, l2: f64, alpha: f64) -> f64 {
    let w = alpha / (1.0 + alpha);
    live_logit + (w * (l2 - live_logit)).min(0.0)
}

/// Validates a shadow model identifier: 1–64 characters of
/// `[A-Za-z0-9._-]`.
///
/// # Errors
///
/// A description of the violation.
pub fn validate_model_id(id: &str) -> Result<(), String> {
    if id.is_empty() || id.len() > 64 {
        return Err(format!("model_id length {} not in 1..=64", id.len()));
    }
    if !id
        .bytes()
        .all(|c| c.is_ascii_alphanumeric() || matches!(c, b'.' | b'_' | b'-'))
    {
        return Err(format!(
            "model_id {id:?} has characters outside [A-Za-z0-9._-]"
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn veto_never_raises_the_live_score() {
        for (live, l2) in [(3.0, 5.0), (3.0, -2.0), (-1.0, 4.0), (0.0, 0.0)] {
            let fused = veto_fuse(live, l2, 1.0);
            assert!(fused <= live, "{live} {l2} -> {fused}");
        }
        assert!((veto_fuse(3.0, -1.0, 1.0) - 1.0).abs() < 1e-12);
        assert!((veto_fuse(3.0, 5.0, 1.0) - 3.0).abs() < 1e-12);
    }

    #[test]
    fn model_id_validation() {
        assert!(validate_model_id("q-dm-store-70.b1_x").is_ok());
        assert!(validate_model_id("").is_err());
        assert!(validate_model_id("a b").is_err());
        assert!(validate_model_id(&"x".repeat(65)).is_err());
    }

    #[test]
    fn softplus_matches_torch_threshold() {
        assert!((softplus(0.0) - std::f64::consts::LN_2).abs() < 1e-12);
        assert_eq!(softplus(25.0), 25.0);
    }

    /// `tests/fixtures/veto_tiny.json`: a complex and a real tiny network
    /// with PyTorch float64 reference outputs.
    fn tiny_fixture() -> serde_json::Value {
        let path =
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/veto_tiny.json");
        serde_json::from_str(&std::fs::read_to_string(path).expect("read veto_tiny.json"))
            .expect("fixture parses")
    }

    fn bits(v: &[f64]) -> Vec<u64> {
        v.iter().map(|x| x.to_bits()).collect()
    }

    fn zlib(raw: &[u8]) -> Vec<u8> {
        let mut enc = ZlibEncoder::new(Vec::new(), Compression::default());
        enc.write_all(raw).expect("write");
        enc.finish().expect("finish")
    }

    fn put_u16(body: &mut [u8], at: usize, value: u16) {
        body[at..at + 2].copy_from_slice(&value.to_le_bytes());
    }

    fn put_f64(body: &mut [u8], at: usize, value: f64) {
        body[at..at + 8].copy_from_slice(&value.to_le_bytes());
    }

    #[test]
    fn binary_veto_model_is_bit_exact_with_json() {
        let fx = tiny_fixture();
        let models = fx["models"].as_array().expect("models");
        assert_eq!(models.len(), 2, "one complex and one real model");
        let cases = fx["cases"].as_array().expect("cases");
        for entry in models {
            let json = serde_json::to_vec(&entry["model"]).expect("encode");
            let from_json = VetoModel::from_bytes(&json).expect("JSON parses");
            let bin = from_json.to_binary_bytes().expect("serializes");
            assert_eq!(&bin[..4], VETO_BIN_MAGIC);
            assert_eq!(u16::from_le_bytes([bin[4], bin[5]]), VETO_BIN_VERSION);
            assert_eq!(bin[6], from_json.schema.to_code());
            assert_eq!(
                bin[7],
                1 | (u8::from(from_json.complex) * VETO_BIN_FLAG_COMPLEX),
                "zlib flag plus the complex flag"
            );
            assert!(bin.len() < json.len(), "compact form");

            let from_bin = VetoModel::from_bytes(&bin).expect("binary parses");
            // Reloading and serializing again reproduces the file byte for
            // byte: every stored field survived.
            assert_eq!(from_bin.to_binary_bytes().expect("serializes"), bin);
            assert_eq!(from_bin.model_id, from_json.model_id);
            assert_eq!(from_bin.schema, from_json.schema);
            assert_eq!(from_bin.columns, from_json.columns);
            assert_eq!(bits(&from_bin.median), bits(&from_json.median));
            assert_eq!(bits(&from_bin.scale), bits(&from_json.scale));
            assert_eq!(from_bin.clip.to_bits(), from_json.clip.to_bits());
            assert_eq!(
                (
                    from_bin.dim,
                    from_bin.n_proto,
                    from_bin.rank,
                    from_bin.hidden
                ),
                (
                    from_json.dim,
                    from_json.n_proto,
                    from_json.rank,
                    from_json.hidden
                )
            );
            for (a, b) in from_json.members.iter().zip(&from_bin.members) {
                assert_eq!(bits(&a.norm_weight), bits(&b.norm_weight));
                assert_eq!(bits(&a.norm_bias), bits(&b.norm_bias));
                for (x, y) in [(&a.enc_mag, &b.enc_mag), (&a.enc_second, &b.enc_second)] {
                    assert_eq!(bits(&x.w0), bits(&y.w0));
                    assert_eq!(bits(&x.b0), bits(&y.b0));
                    assert_eq!(bits(&x.w1), bits(&y.w1));
                    assert_eq!(bits(&x.b1), bits(&y.b1));
                }
                // Regression: the prototypes are stored already normalized.
                // Normalizing again is not an idempotent operation (the
                // epsilon in the norm), so it would rescale every prototype.
                assert_eq!(bits(&a.mal_re), bits(&b.mal_re));
                assert_eq!(bits(&a.ben_re), bits(&b.ben_re));
                assert_eq!(a.mal_im.as_deref().map(bits), b.mal_im.as_deref().map(bits));
                assert_eq!(a.ben_im.as_deref().map(bits), b.ben_im.as_deref().map(bits));
                assert_eq!(a.temp.to_bits(), b.temp.to_bits());
                assert_eq!(a.bias.to_bits(), b.bias.to_bits());
            }
            assert_eq!(from_bin.members.len(), from_json.members.len());

            // The JSON model still matches PyTorch, and the binary model
            // reproduces every JSON score bit for bit.
            for (i, case) in cases.iter().enumerate() {
                let mut x = vec![0.0; from_json.schema.feature_names().len()];
                for (c, value) in from_json
                    .columns
                    .iter()
                    .zip(case["x"].as_array().expect("x"))
                {
                    x[*c] = value.as_f64().unwrap_or(f64::NAN);
                }
                let live = case["live_logit"].as_f64().expect("live");
                let l2 = from_json.logit(&x);
                assert!(
                    (l2 - entry["expected_l2"][i].as_f64().expect("l2")).abs() < 1e-9,
                    "PyTorch golden of case {i}"
                );
                assert_eq!(from_bin.logit(&x).to_bits(), l2.to_bits());
                assert_eq!(
                    from_bin.fuse(live, from_bin.logit(&x)).to_bits(),
                    from_json.fuse(live, l2).to_bits()
                );
            }
        }
    }

    #[test]
    fn binary_veto_model_rejects_corrupt_input() {
        let fx = tiny_fixture();
        let json = serde_json::to_vec(&fx["models"][0]["model"]).expect("encode");
        let bin = VetoModel::from_bytes(&json)
            .expect("JSON parses")
            .to_binary_bytes()
            .expect("serializes");

        let mut bad = bin.clone();
        bad[0] = b'X';
        assert!(matches!(
            VetoModel::from_binary_bytes(&bad),
            Err(BundleError::BadMagic)
        ));
        assert!(matches!(
            VetoModel::from_binary_bytes(&bin[..7]),
            Err(BundleError::Truncated("veto model header"))
        ));
        let mut bad = bin.clone();
        bad[4] = 2;
        assert!(matches!(
            VetoModel::from_binary_bytes(&bad),
            Err(BundleError::UnsupportedVersion(2))
        ));
        for code in [0u8, 5, 255] {
            let mut bad = bin.clone();
            bad[6] = code;
            assert!(matches!(
                VetoModel::from_binary_bytes(&bad),
                Err(BundleError::Integrity(ref m)) if m.contains("schema code")
            ));
        }
        let mut bad = bin.clone();
        bad[7] = 0x04;
        assert!(matches!(
            VetoModel::from_binary_bytes(&bad),
            Err(BundleError::Integrity(ref m)) if m.contains("unknown flags")
        ));
        let mut bad = bin.clone();
        bad[7] = VETO_BIN_FLAG_ZLIB;
        assert!(
            VetoModel::from_binary_bytes(&bad).is_err(),
            "a complex body read as a real one must not parse"
        );

        let mut trailing = bin.clone();
        trailing.extend_from_slice(b"\0\0\0");
        assert!(matches!(
            VetoModel::from_binary_bytes(&trailing),
            Err(BundleError::TrailingBytes(3))
        ));
        assert!(matches!(
            VetoModel::from_binary_bytes(&bin[..bin.len() - 1]),
            Err(BundleError::NotZlib)
        ));
        let mut corrupt = bin.clone();
        let mid = corrupt.len() / 2;
        corrupt[mid] ^= 0xFF;
        assert!(
            VetoModel::from_binary_bytes(&corrupt).is_err(),
            "a damaged stream must not parse"
        );

        // Body-level damage behind a valid header. Offsets follow the layout
        // in the `KAVV` documentation.
        let body = inflate_zlib(&bin[8..], 1 << 20).expect("body inflates");
        let id_len = usize::from(u16::from_le_bytes([body[0], body[1]]));
        let n_in_at = 2 + id_len;
        let n_in = usize::from(u16::from_le_bytes([body[n_in_at], body[n_in_at + 1]]));
        let columns_at = n_in_at + 2;
        let median_at = columns_at + 2 * n_in;
        let scale_at = median_at + 8 * n_in;
        let clip_at = scale_at + 8 * n_in;
        let n_members_at = clip_at + 8 + 4 * 2;
        let platt_at = n_members_at + 2;
        let rejects = |edit: &dyn Fn(&mut [u8]), needle: &str| {
            let mut damaged = body.clone();
            edit(&mut damaged);
            let mut packed = bin[..8].to_vec();
            packed.extend(zlib(&damaged));
            match VetoModel::from_binary_bytes(&packed) {
                Err(BundleError::Integrity(m)) => {
                    assert!(m.contains(needle), "{m:?} lacks {needle:?}")
                }
                Err(BundleError::Truncated(what)) => assert_eq!(needle, "truncated", "{what}"),
                other => panic!("expected a rejection containing {needle:?}, got {other:?}"),
            }
        };
        rejects(&|b| put_u16(b, n_in_at, 0), "columns for a");
        rejects(&|b| put_u16(b, n_in_at, 322), "columns for a");
        rejects(&|b| put_u16(b, columns_at, 400), "out of range");
        rejects(
            &|b| put_u16(b, columns_at + 2, u16::MAX - 1),
            "out of range",
        );
        let first_column = u16::from_le_bytes([body[columns_at], body[columns_at + 1]]);
        rejects(
            &|b| put_u16(b, columns_at + 2, first_column),
            "duplicate columns",
        );
        rejects(&|b| put_f64(b, median_at, f64::NAN), "non-finite");
        rejects(&|b| put_f64(b, scale_at, 0.0), "scale must be positive");
        rejects(
            &|b| put_f64(b, scale_at + 8, -1.0),
            "scale must be positive",
        );
        rejects(&|b| put_f64(b, clip_at, f64::NAN), "clip must be positive");
        rejects(&|b| put_u16(b, clip_at + 8, 0), "dimensions out of range");
        rejects(&|b| put_u16(b, clip_at + 12, 65), "dimensions out of range");
        rejects(&|b| put_u16(b, n_members_at, 0), "ensemble members");
        rejects(&|b| put_u16(b, n_members_at, 17), "ensemble members");
        rejects(&|b| put_f64(b, platt_at, f64::NAN), "platt_a is not finite");
        rejects(
            &|b| put_f64(b, platt_at + 16, -1.0),
            "alpha must be positive",
        );
        rejects(
            &|b| put_f64(b, platt_at + 24, f64::INFINITY),
            "threshold_logit is not finite",
        );

        let mut short = bin[..8].to_vec();
        short.extend(zlib(&body[..body.len() - 1]));
        assert!(matches!(
            VetoModel::from_binary_bytes(&short),
            Err(BundleError::Truncated(_))
        ));
        let mut extra = bin[..8].to_vec();
        extra.extend(zlib(&[body.as_slice(), &[0u8]].concat()));
        assert!(matches!(
            VetoModel::from_binary_bytes(&extra),
            Err(BundleError::TrailingBytes(1))
        ));
    }
}
