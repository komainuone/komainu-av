//! Layer B pair features, Phase 7 edition (issue #18): the 38 original
//! features plus 22 new ones over the correctly aligned channel pair.
//!
//! The 60-feature vector is the model input of the Phase 7 Layer B GBDT
//! (`SYLM v2`). It follows the reference specification
//! `Shared/sylence/phase7_reference/SPECIFICATION_B_C.md` §3 and is checked
//! bit-for-bit against the golden vectors of that package.
//!
//! Two things changed against the Phase 6B vector:
//!
//! 1. the four raw length columns (`len1_a`, `len1_b`, `len2_a`, `len2_b`)
//!    are zeroed in training and inference alike — the model must not learn
//!    file sizes. The block-size *relation* columns stay, they carry the
//!    channel alignment,
//! 2. 22 new features are computed over one **aligned** channel pair
//!    `(a1, b1)`: `hash2(B)` belongs to `hash1(2B)`, so when one digest has
//!    twice the block size of the other, channel 2 is compared with channel 1.

use std::collections::{HashMap, HashSet};

use komainu_av_digest::Digest;

use crate::bundle::BundleError;
use crate::idf::IdfTables;

/// Number of Layer B pair features of SYLM v2: 38 original + 22 new.
pub const PAIR_FEATURE_COUNT_V2: usize = 60;

/// The four raw length columns that are zeroed in training and inference
/// alike (the model must not learn file sizes).
pub const RAW_LEN_COLS: [usize; 4] = [4, 5, 7, 8];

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

pub(crate) fn parse_digest(digest: &str) -> Result<Digest, BundleError> {
    digest
        .trim()
        .parse::<Digest>()
        .map_err(|e| BundleError::InvalidDigest(format!("{digest:?}: {e}")))
}

/// Distinct q-grams of a normalized sequence (empty set when too short).
fn qgrams(seq: &[u8], q: usize) -> HashSet<&[u8]> {
    if seq.len() < q {
        return HashSet::new();
    }
    (0..=seq.len() - q).map(|i| &seq[i..i + q]).collect()
}

/// Python `_set_stats`: (jaccard, dice, containment) of two q-gram sets.
pub(crate) fn set_stats<'a>(a: &HashSet<&'a [u8]>, b: &HashSet<&'a [u8]>) -> (f64, f64, f64) {
    set_stats_counts(a.len(), b.len(), a.intersection(b).count())
}

/// The same statistics for owned byte-vector sets (the spaced 4-of-5 seed
/// tokens, which carry a template prefix and are therefore not slices of a
/// sequence).
pub(crate) fn set_stats_owned(a: &HashSet<Vec<u8>>, b: &HashSet<Vec<u8>>) -> (f64, f64, f64) {
    set_stats_counts(a.len(), b.len(), a.intersection(b).count())
}

/// Jaccard, dice and containment from the set sizes and the intersection
/// size (the reference `_set_stats` body).
fn set_stats_counts(len_a: usize, len_b: usize, inter: usize) -> (f64, f64, f64) {
    if len_a == 0 && len_b == 0 {
        return (0.0, 0.0, 0.0);
    }
    let union = len_a + len_b - inter;
    let jaccard = if union != 0 {
        inter as f64 / union as f64
    } else {
        0.0
    };
    let sum = len_a + len_b;
    let dice = if sum != 0 {
        2.0 * inter as f64 / sum as f64
    } else {
        0.0
    };
    let m = len_a.min(len_b);
    let contain = if m != 0 { inter as f64 / m as f64 } else { 0.0 };
    (jaccard, dice, contain)
}

/// Plain integer Levenshtein distance (Python `_levenshtein`).
pub(crate) fn levenshtein(a: &[u8], b: &[u8]) -> usize {
    if a == b {
        return 0;
    }
    if a.is_empty() {
        return b.len();
    }
    if b.is_empty() {
        return a.len();
    }
    let (long, short) = if a.len() > b.len() { (b, a) } else { (a, b) };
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
pub(crate) fn lcs_len(a: &[u8], b: &[u8]) -> usize {
    if a.is_empty() || b.is_empty() {
        return 0;
    }
    let (long, short) = if a.len() > b.len() { (b, a) } else { (a, b) };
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

/// How the two digests' channels align (Phase 7 B §3.1).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Alignment {
    /// Both digests have the same block size: `norm1 ↔ norm1`.
    SameBlockSize,
    /// The second digest has twice the block size: `hash2(A) ↔ hash1(B)`.
    BdDoubleA,
    /// The first digest has twice the block size: `hash1(A) ↔ hash2(B)`.
    AdDoubleB,
    /// Block sizes are unrelated — no aligned channel pair exists.
    NoAlignment,
}

impl Alignment {
    /// Stable relation tag used in the golden vectors.
    pub fn relation(self) -> &'static str {
        match self {
            Alignment::SameBlockSize => "same_bs",
            Alignment::BdDoubleA => "bs_b_double_a",
            Alignment::AdDoubleB => "bs_a_double_b",
            Alignment::NoAlignment => "no_alignment",
        }
    }
}

/// The aligned channel pair of two digests.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AlignedChannels {
    /// Aligned channel of the first digest (empty without alignment).
    pub a1: String,
    /// Aligned channel of the second digest (empty without alignment).
    pub b1: String,
    /// How the channels were aligned.
    pub relation: Alignment,
}

/// Aligns the channels of two digests (Phase 7 B §3.1).
pub fn align_channels(a: &Digest, b: &Digest) -> AlignedChannels {
    let (ba, bb) = (a.block_size(), b.block_size());
    let (a1, b1, relation) = if ba == bb {
        (
            a.normalized_hash_1(),
            b.normalized_hash_1(),
            Alignment::SameBlockSize,
        )
    } else if ba.saturating_mul(2) == bb {
        (
            a.normalized_hash_2(),
            b.normalized_hash_1(),
            Alignment::BdDoubleA,
        )
    } else if bb.saturating_mul(2) == ba {
        (
            a.normalized_hash_1(),
            b.normalized_hash_2(),
            Alignment::AdDoubleB,
        )
    } else {
        (String::new(), String::new(), Alignment::NoAlignment)
    };
    AlignedChannels { a1, b1, relation }
}

/// The spaced 4-of-5 seed tokens of a sequence: `1:{w0 w2 w3 w4}`,
/// `2:{w0 w1 w3 w4}`, `3:{w0 w1 w2 w4}` per five-character window,
/// deduplicated (Phase 7 B §3.3(d)).
fn gap45_tokens(seq: &[u8]) -> HashSet<Vec<u8>> {
    let mut out: HashSet<Vec<u8>> = HashSet::new();
    if seq.len() < 5 {
        return out;
    }
    for window in seq.windows(5) {
        for (template, skip) in [(1u8, 1usize), (2, 2), (3, 3)] {
            let mut token = Vec::with_capacity(5);
            token.push(b'0' + template);
            for (i, &byte) in window.iter().enumerate() {
                if i != skip {
                    token.push(byte);
                }
            }
            out.insert(token);
        }
    }
    out
}

/// Shannon entropy of a sequence in bits (Python `math.log2`).
fn entropy(seq: &[u8]) -> f64 {
    if seq.is_empty() {
        return 0.0;
    }
    let mut counts: HashMap<u8, usize> = HashMap::new();
    for &byte in seq {
        *counts.entry(byte).or_insert(0) += 1;
    }
    let n = seq.len() as f64;
    let mut h = 0.0;
    for count in counts.values() {
        let p = *count as f64 / n;
        h -= p * p.log2();
    }
    h
}

/// `collapse(D) = (len(hash1) - len(norm1)) / max(len(hash1), 1)`.
fn collapse(raw_hash1: &str, normalized: &str) -> f64 {
    (raw_hash1.len() as f64 - normalized.len() as f64) / raw_hash1.len().max(1) as f64
}

/// Longest common substring length, coverage and positional offset over the
/// aligned channels (Phase 7 B §3.3(b, c)).
///
/// Reference algorithm (`_fast_substr_and_pos3`): 3-gram anchors that start
/// a run are extended, and every position of `a1` whose 3-gram occurs in
/// `b1` contributes a normalized positional distance.
fn substr_and_pos3(a1: &[u8], b1: &[u8]) -> (f64, f64, f64, f64, f64) {
    let la = a1.len();
    let lb = b1.len();
    if la < 3 || lb < 3 {
        return (0.0, 0.0, 0.0, 1.0, 0.0);
    }
    let da = (la - 3).max(1) as f64;
    let db = (lb - 3).max(1) as f64;

    // Positions of every 3-gram in b1.
    let mut pos_b: HashMap<&[u8], Vec<usize>> = HashMap::new();
    for j in 0..=lb - 3 {
        pos_b.entry(&b1[j..j + 3]).or_default().push(j);
    }

    let mut covered_a = vec![false; la];
    let mut covered_b = vec![false; lb];
    let mut best = 0usize;
    let mut offsets: Vec<f64> = Vec::new();

    for i in 0..=la - 3 {
        let Some(js) = pos_b.get(&a1[i..i + 3]) else {
            continue;
        };
        let normalized_i = i as f64 / da;
        let mut nearest = f64::INFINITY;
        for &j in js {
            nearest = nearest.min((normalized_i - j as f64 / db).abs());
        }
        offsets.push(nearest);
        for &j in js {
            // A run start is an anchor whose predecessor differs; an
            // interior match would extend the same run twice.
            if i > 0 && j > 0 && a1[i - 1] == b1[j - 1] {
                continue;
            }
            let mut k = 3usize;
            while i + k < la && j + k < lb && a1[i + k] == b1[j + k] {
                k += 1;
            }
            best = best.max(k);
            for slot in covered_a.iter_mut().skip(i).take(k) {
                *slot = true;
            }
            for slot in covered_b.iter_mut().skip(j).take(k) {
                *slot = true;
            }
        }
    }

    let lcsubstr_norm = if best >= 3 {
        best as f64 / la.max(lb).max(1) as f64
    } else {
        0.0
    };
    let cov_a = covered_a.iter().filter(|&&c| c).count() as f64 / la as f64;
    let cov_b = covered_b.iter().filter(|&&c| c).count() as f64 / lb as f64;

    if offsets.is_empty() {
        return (lcsubstr_norm, cov_a, cov_b, 1.0, 0.0);
    }
    let count = offsets.len() as f64;
    let mean = offsets.iter().sum::<f64>() / count;
    let variance = offsets.iter().map(|d| (d - mean) * (d - mean)).sum::<f64>() / count;
    (lcsubstr_norm, cov_a, cov_b, mean, variance.sqrt())
}

/// The model input of the Phase 7 Layer B reranker: the 38 base features
/// with the four raw length columns zeroed, followed by the 22 new ones,
/// cast to the training dtype (`f64 → f32 → f64`).
///
/// The raw length columns are zeroed here and in the training pipeline
/// alike — the model must not learn file sizes.
///
/// # Errors
///
/// Returns [`BundleError::InvalidDigest`] when either input is not a strict
/// ssdeep digest.
pub fn pair_features_v2_model_input(
    a: &str,
    b: &str,
    idf: &IdfTables,
) -> Result<Vec<f64>, BundleError> {
    let mut feats = pair_features_v2_f64(a, b, idf)?;
    for &col in RAW_LEN_COLS.iter() {
        feats[col] = 0.0;
    }
    Ok(feats
        .into_iter()
        .map(|value| f64::from(value as f32))
        .collect())
}

/// The 60 Layer B pair features in model order, float64.
///
/// # Errors
///
/// Returns [`BundleError::InvalidDigest`] when either input is not a strict
/// ssdeep digest.
pub fn pair_features_v2_f64(a: &str, b: &str, idf: &IdfTables) -> Result<Vec<f64>, BundleError> {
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
    // The four raw length columns are zeroed when the model input is
    // assembled (`base38 + clean22` → `x60`), not inside `base38` itself —
    // the golden vectors carry the raw lengths in `base38_f64_hex`.
    debug_assert_eq!(feats.len(), 38);

    // 22 new features over the aligned channel pair.
    let aligned = align_channels(&da, &db);
    let (a1, b1) = (aligned.a1.as_bytes(), aligned.b1.as_bytes());
    if aligned.relation == Alignment::NoAlignment {
        // Without an aligned channel pair every aligned feature is 0,
        // except the positional mean which carries the "no match" value 1.
        feats.extend([0.0; 10]); // al1_q{2,3,4,5,7}_{jacc,cont}
        feats.extend([0.0; 3]); // lcsubstr_norm, cov3_a, cov3_b
        feats.extend([1.0, 0.0]); // pos3_mean, pos3_std
        feats.extend([0.0; 2]); // gap45_jacc, gap45_cont
    } else {
        for q in [2usize, 3, 4, 5, 7] {
            let s = set_stats(&qgrams(a1, q), &qgrams(b1, q));
            feats.push(s.0); // jacc
            feats.push(s.2); // containment
        }
        let (lcsubstr_norm, cov_a, cov_b, pos_mean, pos_std) = substr_and_pos3(a1, b1);
        feats.push(lcsubstr_norm);
        feats.push(cov_a);
        feats.push(cov_b);
        feats.push(pos_mean);
        feats.push(pos_std);
        let ga = gap45_tokens(a1);
        let gb = gap45_tokens(b1);
        let (g_jacc, _, g_cont) = set_stats_owned(&ga, &gb);
        feats.push(g_jacc);
        feats.push(g_cont);
    }

    // TF-IDF cosine over the effective-block-size keyed gram sets.
    for q in [3usize, 4, 5] {
        feats.push(tfidf_cosine(&da, &db, q, idf));
    }

    // Entropy and collapse differences (independent of the alignment).
    feats.push((entropy(n1a) - entropy(n1b)).abs());
    feats.push(
        (collapse(da.hash_1(), &da.normalized_hash_1())
            - collapse(db.hash_1(), &db.normalized_hash_1()))
        .abs(),
    );

    debug_assert_eq!(feats.len(), PAIR_FEATURE_COUNT_V2);
    Ok(feats)
}

/// TF-IDF cosine of two digests over their `q`-gram key sets.
///
/// The key is `(effective_block_size, gram)`, so the cosine is scale
/// invariant with respect to the file size. Unknown keys weigh `10.0`
/// (reference specification §2.8).
fn tfidf_cosine(a: &Digest, b: &Digest, q: usize, idf: &IdfTables) -> f64 {
    let keys_a = idf.gram_key_set(a, q);
    let keys_b = idf.gram_key_set(b, q);
    if keys_a.is_empty() || keys_b.is_empty() {
        return 0.0;
    }
    let (small, large) = if keys_a.len() <= keys_b.len() {
        (&keys_a, &keys_b)
    } else {
        (&keys_b, &keys_a)
    };
    let mut dot = 0.0;
    let mut norm_small = 0.0;
    let mut norm_large = 0.0;
    for key in small {
        let w = idf.weight(key);
        norm_small += w * w;
        if large.contains(key) {
            dot += w * w;
        }
    }
    for key in large {
        let w = idf.weight(key);
        norm_large += w * w;
    }
    let denominator = norm_small.sqrt() * norm_large.sqrt();
    if denominator == 0.0 {
        0.0
    } else {
        dot / denominator
    }
}
