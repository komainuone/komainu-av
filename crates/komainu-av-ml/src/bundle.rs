//! SYLM v1 model bundle payload (see `training/export/FORMAT.md`).
//!
//! Parses the zlib-compressed binary produced by `training/export/export_model.py`:
//! a fixed header, exact integer document frequencies, dense IEEE-fp16 Layer C
//! weights and the Layer B GBDT trees (`dump_model()` form, leaf values already
//! include shrinkage). Parsing is strict — truncated or trailing bytes are an
//! error, never a warning.

use std::io::Read;

use flate2::read::ZlibDecoder;
use thiserror::Error;

/// Bundle/payload error type shared by all `komainu-av-ml` bundle code.
#[derive(Debug, Error, PartialEq)]
pub enum BundleError {
    /// The artifact is not zlib data.
    #[error("payload is not valid zlib data")]
    NotZlib,
    /// Bad magic bytes; not a SYLM payload.
    #[error("bad magic; not a SYLM payload")]
    BadMagic,
    /// Unsupported SYLM format version.
    #[error("unsupported payload format version {0}")]
    UnsupportedVersion(u32),
    /// The buffer ended inside `{0}`.
    #[error("payload truncated inside {0}")]
    Truncated(&'static str),
    /// The buffer has `{0}` trailing bytes after the last tree.
    #[error("trailing bytes in payload: {0}")]
    TrailingBytes(usize),
    /// A digest failed strict ssdeep parsing.
    #[error("invalid ssdeep digest: {0}")]
    InvalidDigest(String),
    /// The manifest JSON is malformed.
    #[error("manifest is not valid JSON: {0}")]
    BadManifest(String),
    /// Manifest/payload integrity or consistency failure.
    #[error("bundle integrity check failed: {0}")]
    Integrity(String),
    /// The manifest signature could not be verified.
    #[error("bundle signature verification failed: {0}")]
    Signing(String),
    /// An I/O error while reading the bundle.
    #[error("bundle I/O error: {0}")]
    Io(String),
}

impl From<std::io::Error> for BundleError {
    fn from(err: std::io::Error) -> Self {
        BundleError::Io(err.to_string())
    }
}

pub(crate) const MAGIC: &[u8; 4] = b"SYLM";
/// The SYLM v1 format version (38-feature Layer B, Phase 6B).
pub(crate) const FORMAT_VERSION: u32 = 1;
/// The SYLM v2 format version (60-feature Layer B + IDF tables, Phase 7).
pub const FORMAT_VERSION_V2: u32 = 2;
/// The SYLM v3 format version (v2 + the Phase 7 Layer C blend block).
pub const FORMAT_VERSION_V3: u32 = 3;

/// Upper bound on decompressed SYLM payload size (64 MiB) to stop zlib bombs.
const MAX_DECOMPRESSED_BYTES: u64 = 64 * 1024 * 1024;

/// Hard limit on payload n-gram range.
const MAX_NGRAM: u8 = 16;

/// Structural columns appended after the `dim` hashed columns:
/// `[dim]=block_size, [dim+1]=len1, [dim+2]=len2, [dim+3]=reserved`.
pub const TOTAL_EXTRA_COLS: usize = 4;

/// One Layer B tree node (`kind`: 0 = leaf, 1 = split).
///
/// Leaves carry `leaf_value` (already includes shrinkage) with `feature = 0`
/// and `left = right = 0xFFFF` sentinels; splits carry `threshold` with NaN
/// `leaf_value` — exactly the Python `TreeNode` fields.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TreeNode {
    /// 0 = leaf, 1 = split.
    pub kind: u8,
    /// Split feature index (u16); 0 for leaves.
    pub feature: u16,
    /// Split threshold (f64); NaN for leaves.
    pub threshold: f64,
    /// Left child index; `0xFFFF` sentinel for leaves.
    pub left: u16,
    /// Right child index; `0xFFFF` sentinel for leaves.
    pub right: u16,
    /// Leaf output value (f64, includes shrinkage); NaN for splits.
    pub leaf_value: f64,
}

impl TreeNode {
    /// True when this node is a leaf (`kind == 0`).
    pub fn is_leaf(&self) -> bool {
        self.kind == 0
    }
}

/// A parsed SYLM payload.
///
/// One type carries both format versions: v1 (the 38-feature Layer B of
/// Phase 6B) and v2 (the 60-feature Layer B of Phase 7 with its IDF
/// tables). The production bundle loader ([`crate::manifest::Bundle::verify`])
/// accepts v2 only; v1 stays readable at the payload level so tooling and
/// tests can tell an old bundle apart from a corrupt one.
#[derive(Debug, Clone)]
pub struct Payload {
    /// SYLM format version (1 or 2).
    pub format_version: u32,
    /// Document count used for the exact IDF recomputation.
    pub n_docs: u32,
    /// Hashed n-gram column count (2^18).
    pub dim: u32,
    /// Smallest n-gram length (2).
    pub ngram_min: u8,
    /// Largest n-gram length (8).
    pub ngram_max: u8,
    /// Whether the block-size structural column is active.
    pub include_blocksize: bool,
    /// Whether the second ssdeep channel participates.
    pub include_second_channel: bool,
    /// Whether channel-length structural columns are active.
    pub include_length_features: bool,
    /// Layer C logistic-regression intercept.
    pub lc_intercept: f64,
    /// Layer C Platt scaling slope.
    pub lc_platt_a: f64,
    /// Layer C Platt scaling intercept.
    pub lc_platt_b: f64,
    /// Layer B Platt scaling slope.
    pub lb_platt_a: f64,
    /// Layer B Platt scaling intercept.
    pub lb_platt_b: f64,
    /// Exact integer document frequencies per column (`total_cols` long).
    pub df: Vec<u16>,
    /// Dense Layer C weights as raw IEEE fp16 bits (`total_cols` long).
    pub(crate) weights_bits: Vec<u16>,
    /// Layer B trees (one `Vec<TreeNode>` per boosting round).
    pub trees: Vec<Vec<TreeNode>>,
    /// Number of pair features the Layer B trees expect: 38 in v1, 60 in
    /// v2.
    pub pair_feature_count: usize,
    /// IDF tables of the Layer B TF-IDF features (v2 only; empty in v1).
    pub idf: crate::idf::IdfTables,
    /// Phase 7 Layer C blend model (v3 only; `None` for v1/v2, which use the
    /// baseline f16 linear Layer C).
    pub layer_c: Option<crate::layer_c::LayerCBlend>,
}

impl Payload {
    /// Total Layer C column count: `dim + TOTAL_EXTRA_COLS`.
    pub fn total_cols(&self) -> usize {
        self.dim as usize + TOTAL_EXTRA_COLS
    }

    /// True when this payload carries the Phase 7 Layer B (SYLM v2/v3, 60
    /// pair features).
    pub fn is_phase7(&self) -> bool {
        self.format_version == FORMAT_VERSION_V2 || self.format_version == FORMAT_VERSION_V3
    }

    /// Layer C weight of `col` decoded from fp16 to f32 (the training dtype).
    pub fn weight_f32(&self, col: usize) -> f32 {
        f16_bits_to_f32(self.weights_bits[col])
    }

    /// Exact Layer C IDF, recomputed from the integer document frequency:
    /// `ln((1 + n_docs) / (1 + df)) + 1`.
    pub fn idf(&self, col: usize) -> f64 {
        ((1.0 + f64::from(self.n_docs)) / (1.0 + f64::from(self.df[col]))).ln() + 1.0
    }
}

/// Decodes one IEEE 754 half-precision value to f32, bit-exactly like
/// `numpy.float32(numpy.float16(bits))` (subnormals included).
pub(crate) fn f16_bits_to_f32(h: u16) -> f32 {
    let sign = u32::from(h >> 15) & 1;
    let exp = u32::from((h >> 10) & 0x1F);
    let frac = u32::from(h & 0x03FF);
    let bits: u32 = match (exp, frac) {
        (0, 0) => sign << 31,
        (0, _) => {
            // Subnormal half: value = frac * 2^-24. Shift until the MSB
            // reaches bit 10; the biased f32 exponent is then `e + 114`.
            let mut e: i32 = -1;
            let mut f = frac as i32;
            while f & 0x400 == 0 {
                f <<= 1;
                e -= 1;
            }
            f &= 0x3FF;
            (sign << 31)
                | (u32::try_from(e + 114).expect("biased exp in range") << 23)
                | ((f as u32) << 13)
        }
        (31, 0) => (sign << 31) | (0xFF << 23),
        (31, _) => (sign << 31) | (0xFF << 23) | (frac << 13),
        _ => (sign << 31) | ((exp + 112) << 23) | (frac << 13),
    };
    f32::from_bits(bits)
}

/// Strict little-endian cursor over the decompressed payload.
pub(crate) struct Reader<'a> {
    buf: &'a [u8],
    off: usize,
}

impl<'a> Reader<'a> {
    pub(crate) fn new(buf: &'a [u8]) -> Self {
        Self { buf, off: 0 }
    }

    pub(crate) fn take(&mut self, n: usize, what: &'static str) -> Result<&'a [u8], BundleError> {
        let end = self
            .off
            .checked_add(n)
            .ok_or(BundleError::Truncated(what))?;
        if end > self.buf.len() {
            return Err(BundleError::Truncated(what));
        }
        let slice = &self.buf[self.off..end];
        self.off = end;
        Ok(slice)
    }

    pub(crate) fn u8(&mut self, what: &'static str) -> Result<u8, BundleError> {
        Ok(self.take(1, what)?[0])
    }

    pub(crate) fn u16(&mut self, what: &'static str) -> Result<u16, BundleError> {
        let b = self.take(2, what)?;
        Ok(u16::from_le_bytes([b[0], b[1]]))
    }

    pub(crate) fn u32(&mut self, what: &'static str) -> Result<u32, BundleError> {
        let b = self.take(4, what)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    pub(crate) fn f64(&mut self, what: &'static str) -> Result<f64, BundleError> {
        let b = self.take(8, what)?;
        Ok(f64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }

    pub(crate) fn u16_slice(
        &mut self,
        n: usize,
        what: &'static str,
    ) -> Result<Vec<u16>, BundleError> {
        let b = self.take(2 * n, what)?;
        Ok(b.as_chunks::<2>()
            .0
            .iter()
            .map(|c| u16::from_le_bytes(*c))
            .collect())
    }

    pub(crate) fn f64_slice(
        &mut self,
        n: usize,
        what: &'static str,
    ) -> Result<Vec<f64>, BundleError> {
        let byte_len = n.checked_mul(8).ok_or(BundleError::Truncated(what))?;
        let b = self.take(byte_len, what)?;
        Ok(b.as_chunks::<8>()
            .0
            .iter()
            .map(|c| f64::from_le_bytes(*c))
            .collect())
    }

    pub(crate) fn done(&self) -> Result<(), BundleError> {
        if self.off != self.buf.len() {
            return Err(BundleError::TrailingBytes(self.buf.len() - self.off));
        }
        Ok(())
    }
}

/// Decompresses exactly one zlib stream, refusing streams that inflate to
/// more than `max_bytes` and streams followed by trailing bytes.
///
/// # Errors
///
/// Returns [`BundleError::NotZlib`] when the data is not a complete valid
/// zlib stream, [`BundleError::Integrity`] when the output exceeds the cap
/// and [`BundleError::TrailingBytes`] when bytes follow the stream.
pub(crate) fn inflate_zlib(data: &[u8], max_bytes: u64) -> Result<Vec<u8>, BundleError> {
    let mut limited = ZlibDecoder::new(data).take(max_bytes.saturating_add(1));
    let mut out = Vec::new();
    limited
        .read_to_end(&mut out)
        .map_err(|_| BundleError::NotZlib)?;
    if out.len() as u64 > max_bytes {
        return Err(BundleError::Integrity(format!(
            "decompressed data exceeds the {max_bytes} byte cap"
        )));
    }
    let consumed = limited.get_ref().total_in() as usize;
    if consumed < data.len() {
        return Err(BundleError::TrailingBytes(data.len() - consumed));
    }
    Ok(out)
}

/// Validates that every tree node has a valid kind, finite threshold/leaf
/// values, in-bounds feature and child indices, and no cycles reachable from
/// the root (so `evaluate::walk_tree` cannot panic or loop).
pub(crate) fn validate_tree(
    tree_idx: usize,
    nodes: &[TreeNode],
    feature_count: usize,
) -> Result<(), BundleError> {
    let n_nodes = nodes.len();
    for (i, node) in nodes.iter().enumerate() {
        match node.kind {
            0 => {
                if !node.leaf_value.is_finite() {
                    return Err(BundleError::Integrity(format!(
                        "tree {tree_idx} node {i} has non-finite leaf value"
                    )));
                }
            }
            1 => {
                if usize::from(node.feature) >= feature_count {
                    return Err(BundleError::Integrity(format!(
                        "tree {tree_idx} node {i} feature {} out of bounds",
                        node.feature
                    )));
                }
                if !node.threshold.is_finite() {
                    return Err(BundleError::Integrity(format!(
                        "tree {tree_idx} node {i} has non-finite threshold"
                    )));
                }
                if usize::from(node.left) >= n_nodes || usize::from(node.right) >= n_nodes {
                    return Err(BundleError::Integrity(format!(
                        "tree {tree_idx} node {i} child index out of bounds ({}/{}, n={n_nodes})",
                        node.left, node.right
                    )));
                }
            }
            other => {
                return Err(BundleError::Integrity(format!(
                    "tree {tree_idx} node {i} invalid kind {other}"
                )));
            }
        }
    }
    // Check reachability from root 0 using DFS color states (0=unvisited,
    // 1=visiting, 2=done) to reject cycles in bounded O(n_nodes) time.
    let mut state = vec![0u8; n_nodes];
    let mut stack: Vec<(usize, bool)> = vec![(0, false)];
    while let Some((idx, leaving)) = stack.pop() {
        if leaving {
            state[idx] = 2;
            continue;
        }
        match state[idx] {
            2 => continue,
            1 => {
                return Err(BundleError::Integrity(format!(
                    "tree {tree_idx} contains a cycle at node {idx}"
                )));
            }
            _ => {
                state[idx] = 1;
                stack.push((idx, true));
                let node = &nodes[idx];
                if node.kind == 1 {
                    stack.push((usize::from(node.left), false));
                    stack.push((usize::from(node.right), false));
                }
            }
        }
    }
    Ok(())
}

/// Decompresses and parses a SYLM payload from raw (compressed) bytes.
///
/// Both format versions are read: v1 (38-feature Layer B) and v2 (Phase 7
/// 60-feature Layer B with IDF tables). Which one a bundle may *use* in
/// production is decided by [`crate::manifest::Bundle::verify`], which
/// accepts v2 only.
///
/// # Errors
///
/// Returns [`BundleError`] when the data is not zlib, exceeds size caps, is
/// not a SYLM payload, has invalid/cyclic trees or trailing bytes.
pub fn load_payload_bytes(compressed: &[u8]) -> Result<Payload, BundleError> {
    let mut probe = Vec::new();
    ZlibDecoder::new(compressed)
        .take(8)
        .read_to_end(&mut probe)
        .map_err(|_| BundleError::NotZlib)?;
    if probe.get(..4) != Some(MAGIC) {
        return Err(BundleError::BadMagic);
    }
    let version = probe
        .get(4..8)
        .map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .unwrap_or(0);
    match version {
        FORMAT_VERSION => load_payload_v1(compressed),
        FORMAT_VERSION_V2 | FORMAT_VERSION_V3 => crate::bundle_v2::load_payload_bytes(compressed),
        other => Err(BundleError::UnsupportedVersion(other)),
    }
}

/// Decompresses and parses a SYLM v1 payload from raw (compressed) bytes.
///
/// # Errors
///
/// Returns [`BundleError`] when the data is not zlib, exceeds size caps, is
/// not a SYLM v1 payload, has invalid/cyclic trees or trailing bytes.
fn load_payload_v1(compressed: &[u8]) -> Result<Payload, BundleError> {
    let mut blob = Vec::new();
    ZlibDecoder::new(compressed)
        .take(MAX_DECOMPRESSED_BYTES + 1)
        .read_to_end(&mut blob)
        .map_err(|_| BundleError::NotZlib)?;
    if blob.len() as u64 > MAX_DECOMPRESSED_BYTES {
        return Err(BundleError::Integrity(format!(
            "decompressed payload exceeds {MAX_DECOMPRESSED_BYTES} byte cap"
        )));
    }
    let mut r = Reader::new(&blob);
    if r.take(4, "magic")? != MAGIC {
        return Err(BundleError::BadMagic);
    }
    let version = r.u32("format version")?;
    if version != FORMAT_VERSION {
        return Err(BundleError::UnsupportedVersion(version));
    }
    let n_docs = r.u32("n_docs")?;
    let dim = r.u32("dim")?;
    let ngram_min = r.u8("ngram_min")?;
    let ngram_max = r.u8("ngram_max")?;
    if ngram_min == 0 || ngram_min > ngram_max || ngram_max > MAX_NGRAM {
        return Err(BundleError::Integrity(format!(
            "invalid ngram range {ngram_min}..={ngram_max}"
        )));
    }
    let flags = r.u8("flags")?;
    let lc_intercept = r.f64("lc_intercept")?;
    let lc_platt_a = r.f64("lc_platt_a")?;
    let lc_platt_b = r.f64("lc_platt_b")?;
    let lb_platt_a = r.f64("lb_platt_a")?;
    let lb_platt_b = r.f64("lb_platt_b")?;
    if dim == 0 || (dim as usize + TOTAL_EXTRA_COLS) > (1 << 24) {
        return Err(BundleError::Integrity(format!("implausible dim {dim}")));
    }
    let total = dim as usize + TOTAL_EXTRA_COLS;
    let df = r.u16_slice(total, "df array")?;
    let weights_bits = r.u16_slice(total, "weights array")?;
    let n_trees = r.u32("tree count")? as usize;
    if n_trees > 100_000 {
        return Err(BundleError::Integrity(format!(
            "implausible tree count {n_trees}"
        )));
    }
    let mut trees = Vec::with_capacity(n_trees);
    for tree_idx in 0..n_trees {
        let n_nodes = r.u32("node count")? as usize;
        if n_nodes == 0 || n_nodes > 1 << 24 {
            return Err(BundleError::Integrity(format!(
                "implausible node count {n_nodes}"
            )));
        }
        let mut nodes = Vec::with_capacity(n_nodes);
        for _ in 0..n_nodes {
            let kind = r.u8("node kind")?;
            let feature = r.u16("node feature")?;
            let threshold = r.f64("node threshold")?;
            let left = r.u16("node left")?;
            let right = r.u16("node right")?;
            let leaf_value = r.f64("node leaf_value")?;
            nodes.push(TreeNode {
                kind,
                feature,
                threshold,
                left,
                right,
                leaf_value,
            });
        }
        validate_tree(tree_idx, &nodes, crate::features::PAIR_FEATURE_COUNT)?;
        trees.push(nodes);
    }
    r.done()?;
    Ok(Payload {
        format_version: version,
        n_docs,
        dim,
        ngram_min,
        ngram_max,
        include_blocksize: flags & 1 != 0,
        include_second_channel: flags & 2 != 0,
        include_length_features: flags & 4 != 0,
        lc_intercept,
        lc_platt_a,
        lc_platt_b,
        lb_platt_a,
        lb_platt_b,
        df,
        weights_bits,
        trees,
        pair_feature_count: crate::features::PAIR_FEATURE_COUNT,
        idf: crate::idf::IdfTables::default(),
        layer_c: None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// fp16 → f32 must be exact for normals, subnormals, zero, inf and NaN.
    #[test]
    fn f16_decode_matches_numpy_semantics() {
        // 0x3C00 = 1.0, 0xC000 = -2.0, 0x7BFF = 65504 (max normal),
        // 0x0001 = smallest subnormal (~5.96e-8), 0x8001 = its negation,
        // 0x03FF = largest subnormal, 0x0400 = smallest normal,
        // 0x7C00 = +inf, 0xFC00 = -inf, 0x7E00 = NaN. Subnormal reference
        // values cross-checked against numpy float16→float32 conversion.
        assert_eq!(f16_bits_to_f32(0x3C00), 1.0);
        assert_eq!(f16_bits_to_f32(0xC000), -2.0);
        assert_eq!(f16_bits_to_f32(0x7BFF), 65504.0);
        assert_eq!(f16_bits_to_f32(0x0001), 5.960_464_5e-8);
        assert_eq!(f16_bits_to_f32(0x0003), 1.788_139_3e-7);
        assert_eq!(f16_bits_to_f32(0x0005), 2.980_232_2e-7);
        assert_eq!(f16_bits_to_f32(0x00FF), 1.519_918_4e-5);
        assert_eq!(f16_bits_to_f32(0x03FF), 6.097_555e-5);
        assert_eq!(f16_bits_to_f32(0x0400), 6.103_515_6e-5);
        assert_eq!(f16_bits_to_f32(0x8001), -5.960_464_5e-8);
        assert_eq!(f16_bits_to_f32(0x83FF), -6.097_555e-5);
        assert_eq!(f16_bits_to_f32(0x0000), 0.0);
        assert_eq!(f16_bits_to_f32(0x8000), -0.0);
        assert!(f16_bits_to_f32(0x7C00).is_infinite());
        assert!(
            f16_bits_to_f32(0xFC00).is_infinite() && f16_bits_to_f32(0xFC00).is_sign_negative()
        );
        assert!(f16_bits_to_f32(0x7E00).is_nan());
    }

    #[test]
    fn rejects_bad_magic_and_version() {
        let raw = b"NOPE".to_vec();
        let err = load_payload_bytes(&raw);
        assert!(matches!(
            err,
            Err(BundleError::NotZlib) | Err(BundleError::BadMagic)
        ));
    }

    #[test]
    fn rejects_cyclic_or_oob_trees_and_zero_dim() {
        use flate2::write::ZlibEncoder;
        use flate2::Compression;
        use std::io::Write;

        fn pack(raw: &[u8]) -> Vec<u8> {
            let mut enc = ZlibEncoder::new(Vec::new(), Compression::default());
            enc.write_all(raw).unwrap();
            enc.finish().unwrap()
        }

        // Minimal SYLM v1 header with dim=0 -> must fail instead of dividing by zero in features.
        let mut zero_dim = Vec::new();
        zero_dim.extend_from_slice(MAGIC);
        zero_dim.extend_from_slice(&FORMAT_VERSION.to_le_bytes());
        zero_dim.extend_from_slice(&10u32.to_le_bytes()); // n_docs
        zero_dim.extend_from_slice(&0u32.to_le_bytes()); // dim=0
        zero_dim.extend_from_slice(&[2, 8, 7]);
        for _ in 0..5 {
            zero_dim.extend_from_slice(&0.0f64.to_le_bytes());
        }
        assert!(matches!(
            load_payload_bytes(&pack(&zero_dim)),
            Err(BundleError::Integrity(ref m)) if m.contains("dim")
        ));

        // Tree with a cycle (node 0 splits to 1 and 1; node 1 splits back to 0).
        let cyclic = vec![
            TreeNode {
                kind: 1,
                feature: 0,
                threshold: 0.5,
                left: 1,
                right: 1,
                leaf_value: 0.0,
            },
            TreeNode {
                kind: 1,
                feature: 0,
                threshold: 0.5,
                left: 0,
                right: 0,
                leaf_value: 0.0,
            },
        ];
        assert!(matches!(
            validate_tree(0, &cyclic, crate::features::PAIR_FEATURE_COUNT),
            Err(BundleError::Integrity(ref m)) if m.contains("cycle")
        ));

        // Out-of-bounds feature index.
        let bad_feat = vec![TreeNode {
            kind: 1,
            feature: 99,
            threshold: 0.5,
            left: 1,
            right: 1,
            leaf_value: 0.0,
        }];
        assert!(matches!(
            validate_tree(0, &bad_feat, crate::features::PAIR_FEATURE_COUNT),
            Err(BundleError::Integrity(ref m)) if m.contains("feature")
        ));
    }

    fn zlib(raw: &[u8]) -> Vec<u8> {
        use flate2::write::ZlibEncoder;
        use flate2::Compression;
        use std::io::Write;

        let mut enc = ZlibEncoder::new(Vec::new(), Compression::default());
        enc.write_all(raw).unwrap();
        enc.finish().unwrap()
    }

    #[test]
    fn inflate_zlib_accepts_exactly_one_complete_stream() {
        let raw: Vec<u8> = (0..100_000u32).map(|i| (i % 251) as u8).collect();
        let packed = zlib(&raw);
        assert_eq!(inflate_zlib(&packed, raw.len() as u64).unwrap(), raw);
    }

    #[test]
    fn inflate_zlib_rejects_trailing_bytes_corruption_and_bombs() {
        let raw = vec![7u8; 4096];
        let packed = zlib(&raw);

        let mut trailing = packed.clone();
        trailing.extend_from_slice(b"garbage");
        assert!(matches!(
            inflate_zlib(&trailing, 1 << 20),
            Err(BundleError::TrailingBytes(7))
        ));

        let mut corrupt = packed.clone();
        let mid = corrupt.len() / 2;
        corrupt[mid] ^= 0xFF;
        assert!(matches!(
            inflate_zlib(&corrupt, 1 << 20),
            Err(BundleError::NotZlib)
        ));

        assert!(matches!(
            inflate_zlib(b"not zlib at all", 1 << 20),
            Err(BundleError::NotZlib)
        ));
        assert!(matches!(
            inflate_zlib(&[], 1 << 20),
            Err(BundleError::NotZlib)
        ));

        // Highly compressible data must not pass an output cap it exceeds.
        assert!(matches!(
            inflate_zlib(&packed, 1024),
            Err(BundleError::Integrity(ref m)) if m.contains("cap")
        ));
    }
}
