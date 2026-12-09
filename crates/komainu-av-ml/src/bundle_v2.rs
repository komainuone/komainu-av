//! SYLM v2 model bundle payload (issue #18).
//!
//! SYLM v1 carried the 38-feature Layer B reranker of Phase 6B; v2 carries
//! the Phase 7 reranker with 60 pair features (38 original + 22 new) and
//! the IDF tables its TF-IDF features need. Both versions share the header
//! and the tree layout, so this module only adds what v2 appends. Which
//! version a bundle may *use* is decided by
//! [`crate::manifest::Bundle::verify`]: production accepts v2 only.
//!
//! The v2 layout (zlib compressed, little-endian) is the v1 layout
//! followed by:
//!
//! ```text
//! u32                   pair feature count (60)
//! u32                   IDF table count (3)
//! per table:
//!   u8                  q
//!   u32                 n_docs of the table
//!   u32                 record count
//!   per record:
//!     u32               effective block size
//!     q bytes           gram
//!     u16               df
//! ```
//!
//! See `training/export/FORMAT.md` for the shared v1 header and trees.

use std::io::Read;

use flate2::read::ZlibDecoder;

use crate::bundle::{
    validate_tree, BundleError, Payload, Reader, TreeNode, FORMAT_VERSION_V2, FORMAT_VERSION_V3,
    MAGIC, TOTAL_EXTRA_COLS,
};
use crate::layer_c::{LayerCBlend, ZoneConfig, HASH_DIM};

/// Upper bound on the decompressed SYLM v2 payload (256 MiB): the IDF
/// tables are an order of magnitude larger than the v1 trees.
const MAX_DECOMPRESSED_BYTES: u64 = 256 * 1024 * 1024;

/// Hard limit on payload n-gram range.
const MAX_NGRAM: u8 = 16;

/// Largest accepted pair feature count.
const MAX_PAIR_FEATURES: usize = 1024;

/// Most IDF tables one payload may carry.
const MAX_IDF_TABLES: usize = 16;

/// Longest gram an IDF table may key on.
const MAX_IDF_GRAM: u8 = 32;

/// Decompresses and parses a SYLM v2 payload from raw (compressed) bytes.
///
/// # Errors
///
/// Returns [`BundleError`] when the data is not zlib, exceeds size caps, is
/// not a SYLM v2 payload, has invalid/cyclic trees, inconsistent feature
/// counts or trailing bytes.
pub fn load_payload_bytes(compressed: &[u8]) -> Result<Payload, BundleError> {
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
    if version != FORMAT_VERSION_V2 && version != FORMAT_VERSION_V3 {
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
    for _ in 0..n_trees {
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
        trees.push(nodes);
    }

    // ---- Phase 7 additions -------------------------------------------
    let pair_feature_count = r.u32("pair feature count")? as usize;
    if pair_feature_count == 0 || pair_feature_count > MAX_PAIR_FEATURES {
        return Err(BundleError::Integrity(format!(
            "implausible pair feature count {pair_feature_count}"
        )));
    }
    for (tree_idx, nodes) in trees.iter().enumerate() {
        validate_tree(tree_idx, nodes, pair_feature_count)?;
    }

    let n_tables = r.u32("idf table count")? as usize;
    if n_tables == 0 || n_tables > MAX_IDF_TABLES {
        return Err(BundleError::Integrity(format!(
            "implausible IDF table count {n_tables}"
        )));
    }
    let mut tables = Vec::with_capacity(n_tables);
    let mut table_docs = Vec::with_capacity(n_tables);
    let mut table_q = Vec::with_capacity(n_tables);
    for _ in 0..n_tables {
        let q = r.u8("idf q")?;
        if q == 0 || q > MAX_IDF_GRAM {
            return Err(BundleError::Integrity(format!(
                "implausible IDF gram length {q}"
            )));
        }
        let table_n_docs = r.u32("idf n_docs")?;
        let n_recs = r.u32("idf record count")? as usize;
        if n_recs > 1 << 28 {
            return Err(BundleError::Integrity(format!(
                "implausible IDF record count {n_recs}"
            )));
        }
        let mut table = std::collections::HashMap::with_capacity(n_recs);
        for _ in 0..n_recs {
            let eff_bs = r.u32("idf record eff_bs")?;
            let gram = r.take(q as usize, "idf record gram")?.to_vec();
            let df = r.u16("idf record df")?;
            if table.insert((eff_bs, gram), df).is_some() {
                return Err(BundleError::Integrity("duplicate IDF record".to_owned()));
            }
        }
        tables.push(table);
        table_docs.push(table_n_docs);
        table_q.push(q);
    }
    // ---- SYLM v3: the Phase 7 Layer C blend block ----------------------
    let layer_c = if version == FORMAT_VERSION_V3 {
        Some(parse_layer_c_block(&mut r, dim)?)
    } else {
        None
    };
    r.done()?;

    let idf = crate::idf::IdfTables::from_parts(table_docs, table_q, tables);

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
        pair_feature_count,
        idf,
        layer_c,
    })
}

/// Parses the SYLM v3 Layer C blend block (spec §4, integration design
/// `docs/phase7_layer_c_integration.md`): zone linear model (f64 coef),
/// summary GBDT (76 features) and the logistic blend.
fn parse_layer_c_block(r: &mut Reader<'_>, dim: u32) -> Result<LayerCBlend, BundleError> {
    let c_version = r.u32("layer_c format version")?;
    if c_version != 1 {
        return Err(BundleError::Integrity(format!(
            "unsupported Layer C block version {c_version}"
        )));
    }
    let n_min = r.u8("zone n_min")?;
    let n_max = r.u8("zone n_max")?;
    let zone_n_min = r.u8("zone zone_n_min")?;
    let zone_n_max = r.u8("zone zone_n_max")?;
    let add_skip = r.u8("zone add_skip")? != 0;
    let use_norm = r.u8("zone use_norm")? != 0;
    if n_min == 0 || n_min > n_max || zone_n_min == 0 || zone_n_min > zone_n_max {
        return Err(BundleError::Integrity(
            "invalid zone n-gram range".to_owned(),
        ));
    }
    let zone_n_docs = r.u32("zone n_docs")?;
    if dim != HASH_DIM {
        return Err(BundleError::Integrity(format!(
            "Layer C expects dim {HASH_DIM}, payload has {dim}"
        )));
    }
    let mut zone_df = Vec::with_capacity(dim as usize);
    for _ in 0..dim {
        zone_df.push(r.u32("zone df")?);
    }
    let mut zone_coef = Vec::with_capacity(dim as usize);
    for _ in 0..dim {
        zone_coef.push(r.f64("zone coef")?);
    }
    let zone_intercept = r.f64("zone intercept")?;
    let zone_platt_a = r.f64("zone platt_a")?;
    let zone_platt_b = r.f64("zone platt_b")?;
    let n_trees = r.u32("summary tree count")? as usize;
    if n_trees > 100_000 {
        return Err(BundleError::Integrity(format!(
            "implausible summary tree count {n_trees}"
        )));
    }
    let mut summary_trees = Vec::with_capacity(n_trees);
    for tree_idx in 0..n_trees {
        let n_nodes = r.u32("summary node count")? as usize;
        if n_nodes == 0 || n_nodes > 1 << 24 {
            return Err(BundleError::Integrity(format!(
                "implausible summary node count {n_nodes}"
            )));
        }
        let mut nodes = Vec::with_capacity(n_nodes);
        for _ in 0..n_nodes {
            let kind = r.u8("summary node kind")?;
            let feature = r.u16("summary node feature")?;
            let threshold = r.f64("summary node threshold")?;
            let left = r.u16("summary node left")?;
            let right = r.u16("summary node right")?;
            let leaf_value = r.f64("summary node leaf_value")?;
            nodes.push(TreeNode {
                kind,
                feature,
                threshold,
                left,
                right,
                leaf_value,
            });
        }
        validate_tree(tree_idx, &nodes, 76)?;
        summary_trees.push(nodes);
    }
    let blend_coef = [r.f64("blend coef0")?, r.f64("blend coef1")?];
    let blend_intercept = r.f64("blend intercept")?;
    Ok(LayerCBlend {
        config: ZoneConfig {
            n_min,
            n_max,
            zone_n_min,
            zone_n_max,
            add_skip,
            use_norm,
        },
        zone_n_docs,
        zone_df,
        zone_coef,
        zone_intercept,
        zone_platt_a,
        zone_platt_b,
        summary_trees,
        blend_coef,
        blend_intercept,
    })
}
