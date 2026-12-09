//! Layer C content-only detector (Phase 7, issue #18, note_1831 / note_1874).
//!
//! Three outputs per digest, exactly as the reference specification
//! `SPECIFICATION_B_C.md` §4 and the Python prototypes
//! (`exp3_zone_ngrams_and_hybrid.build_zone_csr`,
//! `exp1_tokenizations_and_chunk_stats._per_chunk_stats`):
//!
//! 1. **zone linear model** — positional-zone + skip-gram hashed n-gram
//!    logistic score with **f64** coefficients,
//! 2. **summary GBDT** — 76 content statistics over the **raw** channels,
//! 3. **blend** — logistic regression over the two logits.
//!
//! Purely content-based: no `block_size`, no channel lengths. The blend is a
//! **sidecar/diagnostic** signal (issue #18, note_1950): it is consumed only by
//! [`crate::sidecar::layer_c_sidecar`], never by `compose()`. The production
//! direct detector stays the baseline f16 linear Layer C.

use std::collections::{BTreeMap, HashSet};
use std::io::Write;

use flate2::write::ZlibEncoder;
use flate2::Compression;
use komainu_av_digest::Digest;

use crate::bundle::TreeNode;
use crate::features::hash_col;

/// Hashed column count (`2^18`), shared with the baseline Layer C.
pub const HASH_DIM: u32 = 1 << 18;

const B64: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

/// Base64 index of a character (`0..63`), or `None` outside the alphabet.
fn b64_idx(ch: u8) -> Option<usize> {
    B64.iter().position(|&b| b == ch)
}

/// Tokenization configuration of one zone model (spec §4.1).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ZoneConfig {
    /// Smallest channel n-gram length.
    pub n_min: u8,
    /// Largest channel n-gram length.
    pub n_max: u8,
    /// Smallest n-gram length inside a positional zone.
    pub zone_n_min: u8,
    /// Largest n-gram length inside a positional zone.
    pub zone_n_max: u8,
    /// Whether skip-grams (`g21`, `g12`) are added.
    pub add_skip: bool,
    /// Whether the normalized channels are tokenized (always true in prod).
    pub use_norm: bool,
}

impl ZoneConfig {
    /// `Z1_zones_2_5_norm` — backup configuration.
    pub const Z1: ZoneConfig = ZoneConfig {
        n_min: 2,
        n_max: 5,
        zone_n_min: 2,
        zone_n_max: 4,
        add_skip: false,
        use_norm: true,
    };
    /// `Z3_zones_3_7_skip_norm` — primary configuration.
    pub const Z3: ZoneConfig = ZoneConfig {
        n_min: 3,
        n_max: 7,
        zone_n_min: 2,
        zone_n_max: 4,
        add_skip: true,
        use_norm: true,
    };
}

/// Adds every n-gram of `seq` for `n = a..=min(b, len)` under `tag`.
fn add_ngrams(tf: &mut BTreeMap<usize, u32>, tag: &str, seq: &[u8], a: u8, b: u8) {
    let len = seq.len();
    for n in a..=b.min(len as u8) {
        let n = n as usize;
        if n == 0 || len < n {
            continue;
        }
        for i in 0..=len - n {
            let col = hash_col(tag, &seq[i..i + n], HASH_DIM);
            *tf.entry(col).or_insert(0) += 1;
        }
    }
}

/// Hashed zone tokens of one digest: column → integer term frequency.
///
/// Mirrors `build_zone_csr`: channel n-grams, positional zones `z0/z1/z2`
/// (n-grams never cross a zone boundary), and skip-grams `g21`/`g12`. The
/// underscore is part of the skip-gram token. Collisions sum.
pub fn zone_tokens(digest: &Digest, cfg: &ZoneConfig) -> BTreeMap<usize, u32> {
    let norm1 = digest.normalized_hash_1();
    let norm2 = digest.normalized_hash_2();
    let raw1 = digest.hash_1();
    let raw2 = digest.hash_2();
    let seqs: [(&str, &[u8]); 2] = if cfg.use_norm {
        [("c1", norm1.as_bytes()), ("c2", norm2.as_bytes())]
    } else {
        [("c1", raw1.as_bytes()), ("c2", raw2.as_bytes())]
    };
    let mut tf: BTreeMap<usize, u32> = BTreeMap::new();
    for (tag, seq) in seqs {
        add_ngrams(&mut tf, tag, seq, cfg.n_min, cfg.n_max);
        let len = seq.len();
        if len >= 3 {
            let t1 = len / 3;
            let t2 = (2 * len) / 3;
            for (ztag, zseq) in [("z0", &seq[..t1]), ("z1", &seq[t1..t2]), ("z2", &seq[t2..])] {
                let tag = format!("{tag}_{ztag}");
                add_ngrams(&mut tf, &tag, zseq, cfg.zone_n_min, cfg.zone_n_max);
            }
        }
        if cfg.add_skip {
            // Python range(L - 3): i = 0 .. L-4 inclusive.
            if len >= 4 {
                for i in 0..len - 3 {
                    // g21 = seq[i:i+2] + "_" + seq[i+3]  (XX_X)
                    let mut g21 = Vec::with_capacity(4);
                    g21.extend_from_slice(&seq[i..i + 2]);
                    g21.push(b'_');
                    g21.push(seq[i + 3]);
                    let col = hash_col(&format!("{tag}_g21"), &g21, HASH_DIM);
                    *tf.entry(col).or_insert(0) += 1;
                    // g12 = seq[i] + "_" + seq[i+2:i+4]  (X_XX)
                    let mut g12 = Vec::with_capacity(4);
                    g12.push(seq[i]);
                    g12.push(b'_');
                    g12.extend_from_slice(&seq[i + 2..i + 4]);
                    let col = hash_col(&format!("{tag}_g12"), &g12, HASH_DIM);
                    *tf.entry(col).or_insert(0) += 1;
                }
            }
        }
    }
    tf
}

/// `zlib_ratio` — length of the C-zlib (level 6) compression of the raw
/// ASCII channel, including the zlib header and Adler32, over `max(L, 1)`.
///
/// Uses the `flate2` **zlib** backend (C zlib), not `miniz_oxide`: a
/// different compressor produces a different feature value (spec §4.3).
fn zlib_ratio(raw: &str) -> f64 {
    let len = raw.len();
    if len == 0 {
        return 0.0;
    }
    let mut enc = ZlibEncoder::new(Vec::new(), Compression::new(6));
    enc.write_all(raw.as_bytes()).expect("write to vec");
    let compressed = enc.finish().expect("finish zlib");
    compressed.len() as f64 / len as f64
}

/// Per-channel content statistics: the 64 character-frequency ratios (for
/// the cross features) and the 34 kept statistics in spec order
/// (8 class, 6 entropy/concentration, 14 repetition/compression, 6 value).
///
/// Computed from the **raw** channel; `norm` is the normalized channel
/// (only its length enters `collapsed_gt3_ratio`).
fn per_channel_stats(raw: &str, norm: &str) -> ([f64; 64], [f64; 34]) {
    let bytes = raw.as_bytes();
    let l = bytes.len();
    let ln = norm.len();
    let denom = l.max(1) as f64;

    let mut counts = [0u32; 64];
    let (mut dig, mut up, mut lo, mut sym) = (0u32, 0u32, 0u32, 0u32);
    let mut vals6: Vec<f32> = Vec::with_capacity(l);
    let mut popcnts: Vec<f32> = Vec::with_capacity(l);
    let mut classes: Vec<u8> = Vec::with_capacity(l);
    for &ch in bytes {
        if let Some(idx) = b64_idx(ch) {
            counts[idx] += 1;
            vals6.push(idx as f32);
            popcnts.push((idx as u32).count_ones() as f32);
        }
        if ch.is_ascii_digit() {
            dig += 1;
            classes.push(0);
        } else if ch.is_ascii_uppercase() {
            up += 1;
            classes.push(1);
        } else if ch.is_ascii_lowercase() {
            lo += 1;
            classes.push(2);
        } else {
            sym += 1;
            classes.push(3);
        }
    }

    let mut freq = [0.0f64; 64];
    for i in 0..64 {
        freq[i] = f64::from(counts[i]) / denom;
    }

    let letters = up + lo;
    let dig_ratio = f64::from(dig) / denom;
    let up_ratio = f64::from(up) / denom;
    let lo_ratio = f64::from(lo) / denom;
    let let_ratio = f64::from(letters) / denom;
    let sym_ratio = f64::from(sym) / denom;
    let dig_let = f64::from(dig) / letters.max(1) as f64;
    let up_lo = f64::from(up) / lo.max(1) as f64;
    let trans_rate = if l > 1 {
        let trans = (0..l - 1).filter(|&i| classes[i] != classes[i + 1]).count();
        trans as f64 / (l - 1).max(1) as f64
    } else {
        0.0
    };

    // Entropy / concentration over the nonzero probabilities.
    let probs: Vec<f64> = counts
        .iter()
        .filter(|&&c| c > 0)
        .map(|&c| f64::from(c) / denom)
        .collect();
    let ent = -probs.iter().map(|p| p * p.log2()).sum::<f64>();
    let max_ent = (l.clamp(2, 64) as f64).log2();
    let norm_ent = if max_ent > 0.0 { ent / max_ent } else { 0.0 };
    let gini = 1.0 - probs.iter().map(|p| p * p).sum::<f64>();
    let mut sorted_p = probs.clone();
    sorted_p.sort_by(|a, b| b.total_cmp(a));
    let max_p = sorted_p.first().copied().unwrap_or(0.0);
    let top3_p = sorted_p.iter().take(3).sum::<f64>();
    let ttr = probs.len() as f64 / denom;

    // Repetition / run-length features on the raw sequence.
    let adj_rep = if l > 1 {
        (0..l - 1).filter(|&i| bytes[i] == bytes[i + 1]).count() as f64 / (l - 1).max(1) as f64
    } else {
        0.0
    };
    let skip1_rep = if l > 2 {
        (0..l - 2).filter(|&i| bytes[i] == bytes[i + 2]).count() as f64 / (l - 2).max(1) as f64
    } else {
        0.0
    };
    let skip2_rep = if l > 3 {
        (0..l - 3).filter(|&i| bytes[i] == bytes[i + 3]).count() as f64 / (l - 3).max(1) as f64
    } else {
        0.0
    };
    let mut runs: Vec<usize> = Vec::new();
    if l > 0 {
        let mut cur = 1usize;
        for i in 1..l {
            if bytes[i] == bytes[i - 1] {
                cur += 1;
            } else {
                runs.push(cur);
                cur = 1;
            }
        }
        runs.push(cur);
    }
    let max_run = runs.iter().max().copied().unwrap_or(0) as f64;
    let mean_run = if runs.is_empty() {
        0.0
    } else {
        runs.iter().sum::<usize>() as f64 / runs.len() as f64
    };
    let r_ge2 = runs.iter().filter(|&&r| r >= 2).count() as f64 / denom;
    let r_ge3 = runs.iter().filter(|&&r| r >= 3).count() as f64 / denom;
    let r_ge4 = runs.iter().filter(|&&r| r >= 4).count() as f64 / denom;
    let chars_ge2 = runs.iter().filter(|&&r| r >= 2).sum::<usize>() as f64 / denom;
    let collapsed = (l as f64 - ln as f64) / denom;

    let rep_n = |n: usize| -> f64 {
        if l > n - 1 && l >= n {
            let set: HashSet<&[u8]> = (0..=l - n).map(|i| &bytes[i..i + n]).collect();
            1.0 - set.len() as f64 / (l - n + 1).max(1) as f64
        } else {
            0.0
        }
    };
    let rep2 = if l > 1 { rep_n(2) } else { 0.0 };
    let rep3 = if l > 2 { rep_n(3) } else { 0.0 };
    let rep4 = if l > 3 { rep_n(4) } else { 0.0 };
    let zratio = zlib_ratio(raw);

    // 6-bit value statistics (numpy float32 in the reference).
    let (v_mean, v_std, p_mean, p_std, abs_diff, ac1) = if vals6.is_empty() {
        (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    } else {
        let n = vals6.len() as f32;
        let v_mean = vals6.iter().sum::<f32>() / n;
        let v_var = vals6
            .iter()
            .map(|v| (v - v_mean) * (v - v_mean))
            .sum::<f32>()
            / n;
        let v_std = v_var.sqrt();
        let p_mean = popcnts.iter().sum::<f32>() / n;
        let p_var = popcnts
            .iter()
            .map(|v| (v - p_mean) * (v - p_mean))
            .sum::<f32>()
            / n;
        let p_std = p_var.sqrt();
        let abs_diff = if vals6.len() > 1 {
            vals6.windows(2).map(|w| (w[1] - w[0]).abs()).sum::<f32>() / (vals6.len() - 1) as f32
        } else {
            0.0
        };
        let ac1 = if vals6.len() > 2 && v_std > 1e-6 {
            let a0: Vec<f32> = vals6[..vals6.len() - 1]
                .iter()
                .map(|v| v - v_mean)
                .collect();
            let a1: Vec<f32> = vals6[1..].iter().map(|v| v - v_mean).collect();
            let dot: f32 = a0.iter().zip(&a1).map(|(x, y)| x * y).sum();
            dot / (a0.len() as f32 * v_std * v_std)
        } else {
            0.0
        };
        (
            f64::from(v_mean),
            f64::from(v_std),
            f64::from(p_mean),
            f64::from(p_std),
            f64::from(abs_diff),
            f64::from(ac1),
        )
    };

    let stats = [
        dig_ratio, up_ratio, lo_ratio, let_ratio, sym_ratio, dig_let, up_lo, trans_rate, ent,
        norm_ent, gini, max_p, top3_p, ttr, adj_rep, skip1_rep, skip2_rep, max_run, mean_run,
        r_ge2, r_ge3, r_ge4, chars_ge2, collapsed, rep2, rep3, rep4, zratio, v_mean, v_std, p_mean,
        p_std, abs_diff, ac1,
    ];
    (freq, stats)
}

/// Jaccard of the raw n-gram sets of two channels.
fn ngram_jaccard(a: &[u8], b: &[u8], n: usize) -> f64 {
    fn set(s: &[u8], n: usize) -> HashSet<&[u8]> {
        if s.len() < n {
            HashSet::new()
        } else {
            (0..=s.len() - n).map(|i| &s[i..i + n]).collect()
        }
    }
    let sa = set(a, n);
    let sb = set(b, n);
    let union = sa.union(&sb).count();
    if union == 0 {
        0.0
    } else {
        sa.intersection(&sb).count() as f64 / union as f64
    }
}

/// The 76 summary statistics in model order: `c1_(34)`, `c2_(34)`,
/// `cross_(8)`. Computed from the raw channels (spec §4.3).
pub fn summary76(digest: &Digest) -> [f64; 76] {
    let raw1 = digest.hash_1();
    let raw2 = digest.hash_2();
    let norm1 = digest.normalized_hash_1();
    let norm2 = digest.normalized_hash_2();
    let (f1, s1) = per_channel_stats(raw1, &norm1);
    let (f2, s2) = per_channel_stats(raw2, &norm2);

    // Cross features.
    let mut m = [0.0f64; 64];
    for i in 0..64 {
        m[i] = 0.5 * (f1[i] + f2[i]);
    }
    let kl = |p: &[f64; 64]| -> f64 {
        (0..64)
            .filter(|&i| p[i] > 0.0)
            .map(|i| p[i] * (p[i] / m[i].max(1e-12)).log2())
            .sum::<f64>()
    };
    let jsd = 0.5 * (kl(&f1) + kl(&f2));
    let dot: f64 = (0..64).map(|i| f1[i] * f2[i]).sum();
    let n1 = (0..64).map(|i| f1[i] * f1[i]).sum::<f64>().sqrt();
    let n2 = (0..64).map(|i| f2[i] * f2[i]).sum::<f64>().sqrt();
    let nrm = n1 * n2;
    let cos = if nrm > 0.0 { dot / nrm } else { 0.0 };
    let jacc2 = ngram_jaccard(raw1.as_bytes(), raw2.as_bytes(), 2);
    let jacc3 = ngram_jaccard(raw1.as_bytes(), raw2.as_bytes(), 3);

    let mut out = [0.0f64; 76];
    out[..34].copy_from_slice(&s1);
    out[34..68].copy_from_slice(&s2);
    out[68] = jsd;
    out[69] = cos;
    out[70] = jacc2;
    out[71] = jacc3;
    out[72] = s1[0] - s2[0]; // diff digit_ratio
    out[73] = s1[1] - s2[1]; // diff upper_ratio
    out[74] = s1[2] - s2[2]; // diff lower_ratio
    out[75] = s1[4] - s2[4]; // diff sym_ratio
    out
}

fn sigmoid(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

/// The Phase 7 Layer C blend model (zone linear + summary GBDT + blend).
#[derive(Debug, Clone)]
pub struct LayerCBlend {
    /// Tokenization configuration.
    pub config: ZoneConfig,
    /// Training document count of the zone model.
    pub zone_n_docs: u32,
    /// Per-column document frequency (`HASH_DIM` long).
    pub zone_df: Vec<u32>,
    /// Per-column f64 logistic coefficient (`HASH_DIM` long).
    pub zone_coef: Vec<f64>,
    /// Zone logistic intercept.
    pub zone_intercept: f64,
    /// Zone Platt slope.
    pub zone_platt_a: f64,
    /// Zone Platt intercept.
    pub zone_platt_b: f64,
    /// Summary GBDT trees (one node list per round, feature < 76).
    pub summary_trees: Vec<Vec<TreeNode>>,
    /// Blend coefficients over `[zone_logit, summary_logit]`.
    pub blend_coef: [f64; 2],
    /// Blend intercept.
    pub blend_intercept: f64,
}

impl LayerCBlend {
    /// Zone IDF of a column: `ln((1 + n_docs) / (1 + df)) + 1`.
    fn zone_idf(&self, col: usize) -> f64 {
        ((1.0 + f64::from(self.zone_n_docs)) / (1.0 + f64::from(self.zone_df[col]))).ln() + 1.0
    }

    /// Zone linear logit: `intercept + Σ coef·log1p(tf)·idf` over ascending
    /// columns. `log1p(tf)` is rounded to f32 (the CSR dtype) before the
    /// f64 accumulate, matching the reference.
    pub fn zone_logit(&self, digest: &Digest) -> f64 {
        let tf = zone_tokens(digest, &self.config);
        let mut logit = self.zone_intercept;
        for (col, count) in tf {
            let ltf = f64::from((1.0 + f64::from(count)).ln() as f32);
            logit += self.zone_coef[col] * ltf * self.zone_idf(col);
        }
        logit
    }

    /// Zone calibrated probability (Platt over the zone logit).
    pub fn zone_cal(&self, digest: &Digest) -> f64 {
        let z = self.zone_logit(digest);
        sigmoid(self.zone_platt_a * z + self.zone_platt_b)
    }

    /// Summary GBDT logit: walk the trees over the 76 statistics (cast to
    /// the f32 training dtype), `sigmoid → clip → logit`.
    pub fn summary_logit(&self, digest: &Digest) -> f64 {
        let stats = summary76(digest);
        let feats: Vec<f64> = stats.iter().map(|&v| f64::from(v as f32)).collect();
        let mut leaf_sum = 0.0;
        for tree in &self.summary_trees {
            let mut idx = 0usize;
            loop {
                let node = &tree[idx];
                if node.is_leaf() {
                    leaf_sum += node.leaf_value;
                    break;
                }
                idx = if feats[usize::from(node.feature)] <= node.threshold {
                    usize::from(node.left)
                } else {
                    usize::from(node.right)
                };
            }
        }
        let raw = sigmoid(leaf_sum);
        let clipped = raw.clamp(1e-7, 1.0 - 1e-7);
        (clipped / (1.0 - clipped)).ln()
    }

    /// The three blend outputs: `(zone_logit, summary_logit, blend_z)`.
    pub fn logits(&self, digest: &Digest) -> (f64, f64, f64) {
        let z = self.zone_logit(digest);
        let s = self.summary_logit(digest);
        let blend_z = self.blend_intercept + self.blend_coef[0] * z + self.blend_coef[1] * s;
        (z, s, blend_z)
    }

    /// The blend probability `sigmoid(blend_z)` — a diagnostic signal, not a
    /// verdict input (see [`crate::sidecar`]).
    pub fn blend_prob(&self, digest: &Digest) -> f64 {
        sigmoid(self.logits(digest).2)
    }
}
