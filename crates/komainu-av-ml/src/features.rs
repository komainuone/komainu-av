//! Strictly ssdeep-only feature computation (spec §6), ported 1:1 from
//! `training/features/ssdeep_features.py` + `training/export/model_evaluator.py`
//! so the Rust evaluator produces bit-compatible inputs from the same digests.
//!
//! Nothing but the two ssdeep channels and the block size is ever read; the
//! manifest pins this as `feature_boundary: strictly_ssdeep_only`.

use std::collections::{HashMap, HashSet};

use blake2::digest::{Update, VariableOutput};
use blake2::Blake2bVar;
use komainu_av_digest::Digest;

use crate::bundle::{BundleError, Payload};

/// Layer B probability clip applied before the Platt logit.
pub(crate) const LB_CLIP: f64 = 1e-7;

/// Number of Layer B pair features.
pub const PAIR_FEATURE_COUNT: usize = 38;

/// Layer C feature column with its computed values (golden-test surface).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LinearFeature {
    /// Hashed or structural column index.
    pub col: usize,
    /// `ln(1 + tf)` term-frequency value.
    pub ltf: f64,
    /// Recomputed exact IDF.
    pub idf: f64,
    /// fp16-decoded weight (f32, the training dtype).
    pub weight: f32,
}

/// Python `normalize_ssdeep_seq` / comparator `eliminate_sequences`:
/// runs of identical characters are capped at three. `Digest` already
/// exposes this via `normalized_hash_1/2`; kept here only as a test shim.
pub fn normalize_seq(seq: &str) -> String {
    let mut out = String::with_capacity(seq.len());
    let mut prev: Option<u8> = None;
    let mut run = 0usize;
    for &ch in seq.as_bytes() {
        if Some(ch) == prev {
            run += 1;
        } else {
            prev = Some(ch);
            run = 1;
        }
        if run <= 3 {
            out.push(ch as char);
        }
    }
    out
}

/// Python `_hash_col`: `blake2b("{tag}:{gram}", digest_size=8)` little-endian
/// u64 modulo `dim`. Sequences are ASCII, so byte slicing equals str slicing.
///
/// The tag is variable-length: Phase 7 uses zone tags like `c1_z0` and
/// `c2_g21` next to the plain channel tags `c1` and `c2`.
pub(crate) fn hash_col(tag: &str, gram: &[u8], dim: u32) -> usize {
    let mut hasher = Blake2bVar::new(8).expect("8 is a valid BLAKE2b output size");
    hasher.update(tag.as_bytes());
    hasher.update(b":");
    hasher.update(gram);
    let mut out = [0u8; 8];
    hasher
        .finalize_variable(&mut out)
        .expect("buffer matches the 8-byte output size");
    (u64::from_le_bytes(out) % u64::from(dim)) as usize
}

pub(crate) fn parse_digest(digest: &str) -> Result<Digest, BundleError> {
    digest
        .trim()
        .parse::<Digest>()
        .map_err(|e| BundleError::InvalidDigest(format!("{digest:?}: {e}")))
}

/// Active Layer C features of one digest, in ascending column order —
/// exactly the Python `model_evaluator.linear_features` list.
///
/// # Errors
///
/// Returns [`BundleError::InvalidDigest`] for a non-ssdeep input.
pub fn linear_features(payload: &Payload, digest: &str) -> Result<Vec<LinearFeature>, BundleError> {
    let d = parse_digest(digest)?;
    let norm1 = d.normalized_hash_1();
    let norm2 = d.normalized_hash_2();
    let mut tf: HashMap<usize, u32> = HashMap::new();

    let mut channels: Vec<(&str, &str)> = vec![("c1", &norm1)];
    if payload.include_second_channel {
        channels.push(("c2", &norm2));
    }
    for (tag, seq) in channels {
        let bytes = seq.as_bytes();
        let len = bytes.len();
        for n in payload.ngram_min..=payload.ngram_max.min(len as u8) {
            for i in 0..=len - n as usize {
                let col = hash_col(tag, &bytes[i..i + n as usize], payload.dim);
                *tf.entry(col).or_insert(0) += 1;
            }
        }
    }

    let mut feats: Vec<LinearFeature> = Vec::with_capacity(tf.len() + 3);
    let mut cols: Vec<&usize> = tf.keys().collect();
    cols.sort_unstable();
    for col in cols {
        let col = *col;
        feats.push(LinearFeature {
            col,
            ltf: f64::ln(1.0 + f64::from(tf[&col])),
            idf: payload.idf(col),
            weight: payload.weight_f32(col),
        });
    }
    let dim = payload.dim as usize;
    if payload.include_blocksize && d.block_size() > 0 {
        feats.push(LinearFeature {
            col: dim,
            ltf: (d.block_size() as f64 / 3.0).log2() / 30.0,
            idf: payload.idf(dim),
            weight: payload.weight_f32(dim),
        });
    }
    if payload.include_length_features {
        feats.push(LinearFeature {
            col: dim + 1,
            ltf: norm1.len() as f64 / 64.0,
            idf: payload.idf(dim + 1),
            weight: payload.weight_f32(dim + 1),
        });
        if payload.include_second_channel {
            feats.push(LinearFeature {
                col: dim + 2,
                ltf: norm2.len() as f64 / 64.0,
                idf: payload.idf(dim + 2),
                weight: payload.weight_f32(dim + 2),
            });
        }
    }
    Ok(feats)
}

/// Distinct q-grams of a normalized sequence (empty set when too short).
fn qgrams(seq: &[u8], q: usize) -> HashSet<&[u8]> {
    if seq.len() < q {
        return HashSet::new();
    }
    (0..=seq.len() - q).map(|i| &seq[i..i + q]).collect()
}

/// Python `_set_stats`: (jaccard, dice, containment) of two q-gram sets.
fn set_stats<'a>(a: &HashSet<&'a [u8]>, b: &HashSet<&'a [u8]>) -> (f64, f64, f64) {
    if a.is_empty() && b.is_empty() {
        return (0.0, 0.0, 0.0);
    }
    let inter = a.intersection(b).count();
    let union = a.union(b).count();
    let jaccard = if union != 0 {
        inter as f64 / union as f64
    } else {
        0.0
    };
    let sum = a.len() + b.len();
    let dice = if sum != 0 {
        2.0 * inter as f64 / sum as f64
    } else {
        0.0
    };
    let m = a.len().min(b.len());
    let contain = if m != 0 { inter as f64 / m as f64 } else { 0.0 };
    (jaccard, dice, contain)
}

/// Plain integer Levenshtein distance (Python `_levenshtein`).
fn levenshtein(a: &[u8], b: &[u8]) -> usize {
    if a == b {
        return 0;
    }
    if a.is_empty() {
        return b.len();
    }
    if b.is_empty() {
        return a.len();
    }
    let (long, short) = if a.len() < b.len() { (b, a) } else { (a, b) };
    let mut prev: Vec<u32> = (0..=short.len() as u32).collect();
    for (i, &ca) in long.iter().enumerate() {
        let mut curr = vec![i as u32 + 1];
        for (j, &cb) in short.iter().enumerate() {
            let cost = u32::from(ca != cb);
            let last = *curr.last().expect("non-empty row");
            curr.push((last + 1).min(prev[j + 1] + 1).min(prev[j] + cost));
        }
        prev = curr;
    }
    usize::try_from(*prev.last().expect("non-empty row")).expect("distance is non-negative")
}

/// Longest common subsequence length (Python `_lcs_len`).
fn lcs_len(a: &[u8], b: &[u8]) -> usize {
    if a.is_empty() || b.is_empty() {
        return 0;
    }
    let (long, short) = if a.len() < b.len() { (b, a) } else { (a, b) };
    let mut prev = vec![0usize; short.len() + 1];
    for &ca in long {
        let mut curr = vec![0usize];
        for (j, &cb) in short.iter().enumerate() {
            let diag = if ca == cb { prev[j] + 1 } else { 0 };
            curr.push(
                diag.max(*curr.last().expect("non-empty row"))
                    .max(prev[j + 1]),
            );
        }
        prev = curr;
    }
    *prev.last().expect("non-empty row")
}

/// The 38 Layer B pair features in manifest order, float64.
///
/// The fuzzy-comparison score comes from the official
/// `komainu_av_digest::fuzzy_compare` — the same comparator the training-side
/// `ssdeep_tool compare-pairs` subprocess uses, so there is a single
/// comparison implementation across training and production.
///
/// # Errors
///
/// Returns [`BundleError::InvalidDigest`] when either input is not a strict
/// ssdeep digest.
pub fn pair_features_f64(a: &str, b: &str) -> Result<Vec<f64>, BundleError> {
    let da = parse_digest(a)?;
    let db = parse_digest(b)?;
    let n1a = da.normalized_hash_1();
    let n1b = db.normalized_hash_1();
    let n2a = da.normalized_hash_2();
    let n2b = db.normalized_hash_2();
    let (n1a, n1b, n2a, n2b) = (
        n1a.as_bytes(),
        n1b.as_bytes(),
        n2a.as_bytes(),
        n2b.as_bytes(),
    );

    let fc = f64::from(komainu_av_digest::fuzzy_compare(&da, &db));
    let (bs_log_ratio, bs_same, bs_double);
    if da.block_size() > 0 && db.block_size() > 0 {
        bs_log_ratio = ((da.block_size() as f64 / db.block_size() as f64).log2()).abs();
        bs_same = if da.block_size() == db.block_size() {
            1.0
        } else {
            0.0
        };
        bs_double =
            if da.block_size() * 2 == db.block_size() || db.block_size() * 2 == da.block_size() {
                1.0
            } else {
                0.0
            };
    } else {
        bs_log_ratio = 0.0;
        bs_same = 0.0;
        bs_double = 0.0;
    }
    let (l1a, l1b) = (n1a.len(), n1b.len());
    let l1_ratio = l1a.min(l1b) as f64 / l1a.max(l1b).max(1) as f64;
    let (l2a, l2b) = (n2a.len(), n2b.len());
    let l2_ratio = l2a.min(l2b) as f64 / l2a.max(l2b).max(1) as f64;

    let mut feats = vec![
        fc,
        bs_log_ratio,
        bs_same,
        bs_double,
        l1a as f64,
        l1b as f64,
        l1_ratio,
        l2a as f64,
        l2b as f64,
        l2_ratio,
    ];
    for q in [3usize, 4, 5, 7] {
        let s = set_stats(&qgrams(n1a, q), &qgrams(n1b, q));
        feats.extend([s.0, s.1, s.2]);
    }
    for q in [3usize, 4, 5, 7] {
        let s = set_stats(&qgrams(n2a, q), &qgrams(n2b, q));
        feats.extend([s.0, s.1, s.2]);
    }
    let m1 = l1a.max(l1b).max(1) as f64;
    let m2 = l2a.max(l2b).max(1) as f64;
    feats.push(levenshtein(n1a, n1b) as f64 / m1);
    feats.push(lcs_len(n1a, n1b) as f64 / m1);
    feats.push(levenshtein(n2a, n2b) as f64 / m2);
    feats.push(lcs_len(n2a, n2b) as f64 / m2);
    debug_assert_eq!(feats.len(), PAIR_FEATURE_COUNT);
    Ok(feats)
}
