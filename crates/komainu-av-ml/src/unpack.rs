//! Strictly ssdeep-only FNV-6 reverse-unpacking and length-invariant intrinsic
//! digest features (`store-evidence-v2`, research report 20).
//!
//! Recovers the latent `H1 → H2` chunk-merge sequence `k_0, …, k_{M-1}` from a
//! single ssdeep digest `B:H1:H2` by exact Viterbi dynamic programming over the
//! algebraic invariants of ssdeep's 6-bit FNV chunk hash
//! `sum_hash(c, h) = ((h * 19) mod 64) ^ (c & 63)` (`HASH_INIT = 0x27`):
//!
//! - `k = 1`: exact 6-bit equality `v2[j] == v1[i]` (6 bits constrained),
//! - `k = 2`: letting `z = ctz6(v1[i] ^ 0x27)`, exact `(z + 1)`-bit congruence
//!   `((v2[j] ^ v1[i+1]) & ((1 << (z+1)) - 1)) == (1 << z)` (or full 6-bit
//!   equality when `z == 6`),
//! - `k >= 3`: exact bit-0 XOR parity
//!   `(v2[j] & 1) == 1 ^ XOR_{r=0..k-1}((v1[i+r] & 1) ^ 1)` plus the
//!   generalized `min-ctz` congruence `v2[j] ≡ v1[i+k-1] (mod 2^{z_min})`
//!   where `z_min = min_{r=0..k-2} ctz6(v1[i+r] ^ 0x27)`.
//!
//! Together with `H1 ↔ H2` cross-scale alignment, first-vs-second-half
//! non-stationarity, and length-invariant per-channel statistics (using
//! `zlib_rel = len(zlib_level6(raw)) / (len(raw) + 8.0)`, free of `block_size`
//! and raw channel lengths), this yields 53 deterministic features appended to
//! the 158 `store-evidence-v1` features (`211` total).

use std::io::Write;

use flate2::write::ZlibEncoder;
use flate2::Compression;
use komainu_av_digest::Digest;

/// Number of intrinsic reverse-unpacked features added by `store-evidence-v2`.
pub const UNPACK_FEATURE_COUNT: usize = 53;

const HASH_INIT: u8 = 0x27;
const LN2: f64 = std::f64::consts::LN_2;

/// Bitmask of the 16-element FNV-6 zero-byte multiplicative coset
/// `{(0x27 * 19^r) mod 64 : r = 0..16}`.
const ZERO_COSET_MASK: u64 = {
    let mut mask = 0u64;
    let mut h = HASH_INIT as u64;
    let mut i = 0;
    while i < 16 {
        mask |= 1u64 << h;
        h = (h * 19) & 0x3F;
        i += 1;
    }
    mask
};

/// Ordered names of the 53 features produced by [`unpack_features`].
pub const UNPACK_FEATURE_NAMES: [&str; UNPACK_FEATURE_COUNT] = [
    // 10 Viterbi FNV-6 reverse-unpacked chunk dynamics
    "vit_nll_per_h1",
    "vit_k_max_over_mean",
    "vit_frac_k2",
    "vit_frac_k3",
    "vit_k1_max_run_frac",
    "vit_k_half_diff",
    "vit_k1_half_diff",
    "vit_mean_warp",
    "vit_max_warp",
    "vit_trig_bit0_diff",
    // 9 H1 <-> H2 cross-scale alignment and half-split non-stationarity
    "h1h2_lcs_rate",
    "h1h2_first_eq",
    "h1h2_last_eq",
    "h1h2_prefix_match_frac",
    "h1h2_suffix_match_frac",
    "h1h2_bit0_diff",
    "c1_ent_half_diff",
    "c1_zrel_half_diff",
    "c1_rep_half_diff",
    // 17 symmetric length-invariant statistics for channel 1
    "c1_adj_rep",
    "c1_skip1_rep",
    "c1_mean_run",
    "c1_collapsed",
    "c1_zlib_rel",
    "c1_dig_ratio",
    "c1_up_ratio",
    "c1_lo_ratio",
    "c1_sym_ratio",
    "c1_trans_rate",
    "c1_v_mean",
    "c1_v_std",
    "c1_p_mean",
    "c1_abs_diff",
    "c1_bit0_rate",
    "c1_bit0_trans",
    "c1_zero_coset",
    // 17 symmetric length-invariant statistics for channel 2
    "c2_adj_rep",
    "c2_skip1_rep",
    "c2_mean_run",
    "c2_collapsed",
    "c2_zlib_rel",
    "c2_dig_ratio",
    "c2_up_ratio",
    "c2_lo_ratio",
    "c2_sym_ratio",
    "c2_trans_rate",
    "c2_v_mean",
    "c2_v_std",
    "c2_p_mean",
    "c2_abs_diff",
    "c2_bit0_rate",
    "c2_bit0_trans",
    "c2_zero_coset",
];

/// Base64 value (`0..63`) of an ssdeep alphabet ASCII byte.
#[inline]
fn b64_val(ch: u8) -> Option<u8> {
    match ch {
        b'A'..=b'Z' => Some(ch - b'A'),
        b'a'..=b'z' => Some(ch - b'a' + 26),
        b'0'..=b'9' => Some(ch - b'0' + 52),
        b'+' => Some(62),
        b'/' => Some(63),
        _ => None,
    }
}

/// Trailing zero count in 6-bit arithmetic (`0..=6`).
#[inline]
fn ctz6(x: u8) -> u8 {
    if x == 0 {
        6
    } else {
        (x.trailing_zeros() as u8).min(6)
    }
}

/// Result of exact Viterbi FNV-6 reverse-decoding of `H1 → H2`.
#[derive(Debug, Clone, PartialEq)]
pub struct ViterbiDecode {
    /// True when an algebraically valid `H1 → H2` chunk-merge path exists.
    pub decoded: bool,
    /// Decoded number of `H1` chunks merged into each aligned `H2` symbol.
    pub ks: Vec<usize>,
    /// Minimum negative log-likelihood per aligned `H1` chunk.
    pub nll_per_h1: f64,
    /// True when the saturated-tail (`L1 == 64`) fallback path was used.
    pub saturated_tail: bool,
}

/// Exact `hasher.rs`-faithful Viterbi FNV-6 reverse-decoder of `H1 → H2`.
///
/// For non-saturated digests (`L1 < 64`), `H2[0..L2]` partitions `H1[0..L1]`
/// completely with unbounded `k <= L1`. For saturated `H1` (`L1 == 64`),
/// `H1[0..63]` are 63 complete `B`-triggers and `H1[63]` hashes the remainder
/// to EOF, so `H2[0..M]` partitions `H1[0..P]` (`P <= 63`) and the remaining
/// tails `H1[P..64]` and `H2[M..L2]` share identical bit-0 XOR parity.
pub fn viterbi_decode_exact(v1: &[u8], v2: &[u8]) -> ViterbiDecode {
    let l1 = v1.len();
    let l2 = v2.len();
    if l1 == 0 || l2 == 0 {
        return ViterbiDecode {
            decoded: false,
            ks: Vec::new(),
            nll_per_h1: 0.0,
            saturated_tail: false,
        };
    }

    let mut px1 = vec![0u8; l1 + 1];
    for (i, &x) in v1.iter().enumerate() {
        px1[i + 1] = px1[i] ^ ((x & 1) ^ 1);
    }
    let mut px2 = vec![0u8; l2 + 1];
    for (j, &x) in v2.iter().enumerate() {
        px2[j + 1] = px2[j] ^ ((x & 1) ^ 1);
    }
    let cz: Vec<u8> = v1.iter().map(|&x| ctz6(x ^ HASH_INIT)).collect();

    const INF: f64 = 1e18;
    let stride = l1 + 1;
    let mut dp = vec![INF; (l2 + 1) * stride];
    let mut parent = vec![-1i16; (l2 + 1) * stride];
    dp[0] = 0.0;

    for (j, &t) in v2.iter().enumerate() {
        let t_bit0 = t & 1;
        let cur_off = j * stride;
        let nxt_off = (j + 1) * stride;
        for i in j..l1 {
            let base = dp[cur_off + i];
            if base >= INF * 0.5 {
                continue;
            }
            let max_k = l1 - i;
            // k = 1: exact 6-bit match
            if t == v1[i] {
                let cost = base + 1.0 * LN2;
                let dst = nxt_off + i + 1;
                if cost < dp[dst] {
                    dp[dst] = cost;
                    parent[dst] = i as i16;
                }
            }
            // k = 2: exact (z + 1)-bit algebraic invariant
            if max_k >= 2 {
                let z = cz[i];
                let (ok2, extra_bits) = if z == 6 {
                    (t == v1[i + 1], 0.0)
                } else {
                    let mask = (1u8 << (z + 1)) - 1;
                    (
                        ((t ^ v1[i + 1]) & mask) == (1u8 << z),
                        f64::from(6 - (z + 1)),
                    )
                };
                if ok2 {
                    let cost = base + (2.0 + extra_bits) * LN2;
                    let dst = nxt_off + i + 2;
                    if cost < dp[dst] {
                        dp[dst] = cost;
                        parent[dst] = i as i16;
                    }
                }
            }
            // k >= 3: exact bit-0 XOR parity + generalized min-ctz invariant
            if max_k >= 3 {
                let mut z_min = cz[i];
                for k in 3..=max_k {
                    if cz[i + k - 2] < z_min {
                        z_min = cz[i + k - 2];
                    }
                    let par = 1 ^ (px1[i + k] ^ px1[i]);
                    if t_bit0 != par {
                        continue;
                    }
                    let constrained = if z_min > 0 {
                        let mask = (1u8 << z_min) - 1;
                        if ((t ^ v1[i + k - 1]) & mask) != 0 {
                            continue;
                        }
                        z_min
                    } else {
                        1
                    };
                    let cost = base + (k as f64 + f64::from(6 - constrained)) * LN2;
                    let dst = nxt_off + i + k;
                    if cost < dp[dst] {
                        dp[dst] = cost;
                        parent[dst] = i as i16;
                    }
                }
            }
        }
    }

    // 1. Exact full-span alignment dp[l2][l1].
    let full = dp[l2 * stride + l1];
    if full < INF * 0.5 {
        let mut ks = Vec::with_capacity(l2);
        let mut ci = l1;
        for j in (1..=l2).rev() {
            let pi = parent[j * stride + ci] as usize;
            ks.push(ci - pi);
            ci = pi;
        }
        ks.reverse();
        return ViterbiDecode {
            decoded: true,
            ks,
            nll_per_h1: full / l1.max(1) as f64,
            saturated_tail: false,
        };
    }

    // 2. Saturated H1 (L1 == 64) or rare roll_sum == 0 tail fallback.
    let p_lim = if l1 == 64 { 63 } else { l1 };
    let mut best: Option<(f64, usize, usize, f64)> = None; // (total_c, m, p, raw_c)
    for m in (1..=l2).rev() {
        let tail_p2 = px2[l2] ^ px2[m];
        for p in m..=p_lim {
            let c = dp[m * stride + p];
            if c >= INF * 0.5 {
                continue;
            }
            let tail_p1 = px1[l1] ^ px1[p];
            if l1 == 64 && m < l2 && tail_p1 != tail_p2 {
                continue;
            }
            let rem_h1 = p_lim - p;
            let total_c = c + rem_h1 as f64 * LN2 + (l2 - m) as f64 * 5.0 * LN2;
            let better = match best {
                None => true,
                Some((bt, bm, bp, _)) => {
                    total_c < bt || (total_c == bt && (m > bm || (m == bm && p < bp)))
                }
            };
            if better {
                best = Some((total_c, m, p, c));
            }
        }
    }
    if let Some((_, m, p, c)) = best {
        let mut ks = Vec::with_capacity(m);
        let mut ci = p;
        for j in (1..=m).rev() {
            let pi = parent[j * stride + ci] as usize;
            ks.push(ci - pi);
            ci = pi;
        }
        ks.reverse();
        return ViterbiDecode {
            decoded: true,
            ks,
            nll_per_h1: c / p.max(1) as f64,
            saturated_tail: true,
        };
    }

    ViterbiDecode {
        decoded: false,
        ks: Vec::new(),
        nll_per_h1: 3.0 * LN2,
        saturated_tail: false,
    }
}

/// Length-invariant compressibility using C-zlib level 6:
/// `len(zlib(raw, 6)) / (len(raw) + 8.0)`.
///
/// An incompressible base64 string of any length `L ∈ 1..=64` produces `L + 8`
/// bytes under C-zlib level 6 (`zlib_rel ≈ 1.0`), removing the `1 / L` header
/// proxy present in raw `len(zlib) / L`.
fn zlib_rel(raw: &[u8]) -> f64 {
    let l = raw.len();
    if l == 0 {
        return 1.0;
    }
    let mut enc = ZlibEncoder::new(Vec::new(), Compression::new(6));
    enc.write_all(raw).expect("write to vec");
    let compressed = enc.finish().expect("finish zlib");
    compressed.len() as f64 / (l as f64 + 8.0)
}

/// Shannon entropy in bits over byte values.
fn entropy_u8(vals: &[u8]) -> f64 {
    let n = vals.len();
    if n == 0 {
        return 0.0;
    }
    let mut counts = [0u32; 256];
    for &b in vals {
        counts[usize::from(b)] += 1;
    }
    let nf = n as f64;
    let mut h = 0.0;
    for &c in &counts {
        if c > 0 {
            let p = f64::from(c) / nf;
            h -= p * p.log2();
        }
    }
    h
}

/// Longest common subsequence length over byte slices (exact DP).
fn lcs_len(a: &[u8], b: &[u8]) -> usize {
    if a.is_empty() || b.is_empty() {
        return 0;
    }
    let (long, short) = if a.len() < b.len() { (b, a) } else { (a, b) };
    let mut prev = vec![0usize; short.len() + 1];
    let mut curr = vec![0usize; short.len() + 1];
    for &ca in long {
        curr[0] = 0;
        for (j, &cb) in short.iter().enumerate() {
            curr[j + 1] = if ca == cb {
                prev[j] + 1
            } else {
                prev[j + 1].max(curr[j])
            };
        }
        std::mem::swap(&mut prev, &mut curr);
    }
    prev[short.len()]
}

/// The 17 symmetric length-invariant statistics of one raw ssdeep channel.
fn channel_clean_stats(raw: &[u8], norm_len: usize) -> [f64; 17] {
    let l = raw.len();
    let denom = l.max(1) as f64;

    let mut dig = 0u32;
    let mut up = 0u32;
    let mut lo = 0u32;
    let mut sym = 0u32;
    let mut zero_coset = 0u32;
    let mut b0_ones = 0u32;
    let mut vals = Vec::with_capacity(l);
    let mut pops = Vec::with_capacity(l);
    let mut classes = Vec::with_capacity(l);

    for &ch in raw {
        if let Some(v) = b64_val(ch) {
            vals.push(v);
            pops.push(v.count_ones() as u8);
            if (ZERO_COSET_MASK & (1u64 << v)) != 0 {
                zero_coset += 1;
            }
            b0_ones += u32::from(v & 1);
        }
        if ch.is_ascii_digit() {
            dig += 1;
            classes.push(0u8);
        } else if ch.is_ascii_uppercase() {
            up += 1;
            classes.push(1u8);
        } else if ch.is_ascii_lowercase() {
            lo += 1;
            classes.push(2u8);
        } else {
            sym += 1;
            classes.push(3u8);
        }
    }

    let adj_rep = if l > 1 {
        raw.windows(2).filter(|w| w[0] == w[1]).count() as f64 / (l - 1) as f64
    } else {
        0.0
    };
    let skip1_rep = if l > 2 {
        (0..l - 2).filter(|&i| raw[i] == raw[i + 2]).count() as f64 / (l - 2) as f64
    } else {
        0.0
    };
    let mut n_runs = 0usize;
    if l > 0 {
        n_runs = 1;
        for i in 1..l {
            if raw[i] != raw[i - 1] {
                n_runs += 1;
            }
        }
    }
    let mean_run = if n_runs > 0 {
        l as f64 / n_runs as f64
    } else {
        0.0
    };
    let collapsed = (l.saturating_sub(norm_len)) as f64 / denom;
    let zrel = zlib_rel(raw);

    let trans_rate = if l > 1 {
        classes.windows(2).filter(|w| w[0] != w[1]).count() as f64 / (l - 1) as f64
    } else {
        0.0
    };

    let (v_mean, v_std, p_mean, abs_diff, b0_trans) = if vals.is_empty() {
        (0.0, 0.0, 0.0, 0.0, 0.0)
    } else {
        let nv = vals.len() as f64;
        let v_mean = vals.iter().map(|&v| f64::from(v)).sum::<f64>() / nv;
        let v_var = vals
            .iter()
            .map(|&v| {
                let d = f64::from(v) - v_mean;
                d * d
            })
            .sum::<f64>()
            / nv;
        let p_mean = pops.iter().map(|&p| f64::from(p)).sum::<f64>() / nv;
        let abs_diff = if vals.len() > 1 {
            vals.windows(2)
                .map(|w| f64::from(w[1].abs_diff(w[0])))
                .sum::<f64>()
                / (vals.len() - 1) as f64
        } else {
            0.0
        };
        let b0_trans = if vals.len() > 1 {
            vals.windows(2).filter(|w| (w[0] & 1) != (w[1] & 1)).count() as f64
                / (vals.len() - 1) as f64
        } else {
            0.0
        };
        (v_mean, v_var.sqrt(), p_mean, abs_diff, b0_trans)
    };

    [
        adj_rep,
        skip1_rep,
        mean_run,
        collapsed,
        zrel,
        f64::from(dig) / denom,
        f64::from(up) / denom,
        f64::from(lo) / denom,
        f64::from(sym) / denom,
        trans_rate,
        v_mean,
        v_std,
        p_mean,
        abs_diff,
        f64::from(b0_ones) / denom,
        b0_trans,
        f64::from(zero_coset) / denom,
    ]
}

/// Computes the 53 deterministic `store-evidence-v2` reverse-unpacked and
/// length-invariant intrinsic features of `digest`.
pub fn unpack_features(digest: &Digest) -> [f64; UNPACK_FEATURE_COUNT] {
    unpack_features_with_decode(digest).0
}

/// The `store-evidence-v2` features together with the `store-evidence-v3`
/// decoded merge-order features, sharing one Viterbi decode.
pub fn unpack_and_sequence_features(
    digest: &Digest,
) -> ([f64; UNPACK_FEATURE_COUNT], [f64; SEQUENCE_FEATURE_COUNT]) {
    let (unpack, vit) = unpack_features_with_decode(digest);
    (unpack, sequence_features_from_decode(&vit))
}

/// Number of decoded merge-order features added by `store-evidence-v3`
/// (research report 26, validated against production in report 33).
pub const SEQUENCE_FEATURE_COUNT: usize = 104;

/// Ordered names of the 104 features produced by [`sequence_features`]:
/// `kpos_{i}_log1p` (8), `kpos_{i}_cat_{c}` (8 × 4), `ktr_{q}_from_{a}_to_{b}`
/// (4 × 4 × 4).
#[must_use]
pub fn sequence_feature_names() -> Vec<String> {
    let mut names = Vec::with_capacity(SEQUENCE_FEATURE_COUNT);
    names.extend((0..8).map(|i| format!("kpos_{i:02}_log1p")));
    for i in 0..8 {
        names.extend((0..4).map(|c| format!("kpos_{i:02}_cat_{c}")));
    }
    for q in 0..4 {
        for a in 0..4 {
            names.extend((0..4).map(|b| format!("ktr_{q}_from_{a}_to_{b}")));
        }
    }
    names
}

/// Decoded merge-order features of `digest` (`store-evidence-v3`).
pub fn sequence_features(digest: &Digest) -> [f64; SEQUENCE_FEATURE_COUNT] {
    unpack_and_sequence_features(digest).1
}

/// Position-aware but length-normalized features of the decoded merge sizes.
///
/// The path `k_0 … k_{n-1}` is resampled at eight relative positions; its
/// 4-state categories are `k = 1, 2, 3, ≥ 4`. Transition frequencies are
/// counted in four relative position quarters; an empty quarter receives the
/// global transition histogram, so no flag exposes the sequence length. An
/// undecodable digest yields zeros (matches `26_viterbi_sequence.py`).
fn sequence_features_from_decode(vit: &ViterbiDecode) -> [f64; SEQUENCE_FEATURE_COUNT] {
    let mut out = [0.0f64; SEQUENCE_FEATURE_COUNT];
    if !vit.decoded || vit.ks.is_empty() {
        return out;
    }
    let ks = &vit.ks;
    let n = ks.len();
    let cats: Vec<usize> = ks.iter().map(|&k| k.clamp(1, 4) - 1).collect();
    let ln65 = 65.0f64.ln();
    for i in 0..8 {
        let idx = (((i as f64 + 0.5) * n as f64 / 8.0) as usize).min(n - 1);
        out[i] = (ks[idx] as f64).ln_1p() / ln65;
        out[8 + i * 4 + cats[idx]] = 1.0;
    }
    let mut global = [0.0f64; 16];
    let mut by_quarter = [[0.0f64; 16]; 4];
    let span = (n - 1).max(1) as f64;
    for i in 0..n.saturating_sub(1) {
        let cell = cats[i] * 4 + cats[i + 1];
        let pos = (i as f64 + 0.5) / span;
        let q = ((pos * 4.0) as usize).min(3);
        global[cell] += 1.0;
        by_quarter[q][cell] += 1.0;
    }
    let total: f64 = global.iter().sum();
    if total == 0.0 {
        global = [1.0 / 16.0; 16];
    } else {
        for x in &mut global {
            *x /= total;
        }
    }
    for (q, counts) in by_quarter.iter().enumerate() {
        let qt: f64 = counts.iter().sum();
        let base = 40 + q * 16;
        for (j, &c) in counts.iter().enumerate() {
            out[base + j] = if qt > 0.0 { c / qt } else { global[j] };
        }
    }
    out
}

fn unpack_features_with_decode(digest: &Digest) -> ([f64; UNPACK_FEATURE_COUNT], ViterbiDecode) {
    let raw1 = digest.hash_1().as_bytes();
    let raw2 = digest.hash_2().as_bytes();
    let norm1_len = digest.normalized_hash_1().len();
    let norm2_len = digest.normalized_hash_2().len();

    let v1: Vec<u8> = raw1.iter().filter_map(|&c| b64_val(c)).collect();
    let v2: Vec<u8> = raw2.iter().filter_map(|&c| b64_val(c)).collect();
    let l1 = v1.len();
    let l2 = v2.len();

    let vit = viterbi_decode_exact(&v1, &v2);
    let (
        k_max_over_mean,
        frac_k2,
        frac_k3,
        k1_max_run_frac,
        k_half_diff,
        k1_half_diff,
        mean_warp,
        max_warp,
        trig_b0_diff,
    ) = if vit.decoded && !vit.ks.is_empty() {
        let nk = vit.ks.len();
        let nkf = nk as f64;
        let sum_k: usize = vit.ks.iter().sum();
        let k_mean = sum_k as f64 / nkf;
        let k_max = *vit.ks.iter().max().unwrap_or(&0) as f64;
        let k_max_over_mean = k_max / k_mean.max(1e-6);
        let frac_k2 = vit.ks.iter().filter(|&&k| k == 2).count() as f64 / nkf;
        let frac_k3 = vit.ks.iter().filter(|&&k| k == 3).count() as f64 / nkf;

        let mut max_k1_run = 0usize;
        let mut cur = 0usize;
        for &k in &vit.ks {
            if k == 1 {
                cur += 1;
                if cur > max_k1_run {
                    max_k1_run = cur;
                }
            } else {
                cur = 0;
            }
        }
        let k1_max_run_frac = max_k1_run as f64 / nkf;

        let (k_half_diff, k1_half_diff) = if nk >= 2 {
            let mid = nk / 2;
            let first = &vit.ks[..mid];
            let second = &vit.ks[mid..];
            let m_first = first.iter().sum::<usize>() as f64 / first.len() as f64;
            let m_second = second.iter().sum::<usize>() as f64 / second.len() as f64;
            let f1_first = first.iter().filter(|&&k| k == 1).count() as f64 / first.len() as f64;
            let f1_second = second.iter().filter(|&&k| k == 1).count() as f64 / second.len() as f64;
            (m_second - m_first, f1_second - f1_first)
        } else {
            (0.0, 0.0)
        };

        let tot_span = sum_k.max(1) as f64;
        let mut pos = 0usize;
        let mut warp_sum = 0.0f64;
        let mut max_warp = 0.0f64;
        let mut trig_ones = 0usize;
        let mut trig_n = 0usize;
        let mut inter_ones = 0usize;
        let mut inter_n = 0usize;
        for (j, &k) in vit.ks.iter().enumerate() {
            let center = (pos as f64 + 0.5 * k as f64) / tot_span;
            let expected = (j as f64 + 0.5) / nkf;
            let w = (center - expected).abs();
            warp_sum += w;
            if w > max_warp {
                max_warp = w;
            }
            for r in 0..k {
                if pos + r < l1 {
                    let b0 = usize::from(v1[pos + r] & 1);
                    if r + 1 == k {
                        trig_ones += b0;
                        trig_n += 1;
                    } else {
                        inter_ones += b0;
                        inter_n += 1;
                    }
                }
            }
            pos += k;
        }
        let trig_b0_diff = if trig_n > 0 && inter_n > 0 {
            trig_ones as f64 / trig_n as f64 - inter_ones as f64 / inter_n as f64
        } else {
            0.0
        };
        (
            k_max_over_mean,
            frac_k2,
            frac_k3,
            k1_max_run_frac,
            k_half_diff,
            k1_half_diff,
            warp_sum / nkf,
            max_warp,
            trig_b0_diff,
        )
    } else {
        (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    };

    let s1 = channel_clean_stats(raw1, norm1_len);
    let s2 = channel_clean_stats(raw2, norm2_len);

    let min_l = l1.min(l2);
    let min_l_denom = min_l.max(1) as f64;
    let lcs_rate = if l1 > 0 && l2 > 0 {
        lcs_len(raw1, raw2) as f64 / min_l_denom
    } else {
        0.0
    };
    let first_eq = if l1 > 0 && l2 > 0 && v1[0] == v2[0] {
        1.0
    } else {
        0.0
    };
    let last_eq = if l1 > 0 && l2 > 0 && v1[l1 - 1] == v2[l2 - 1] {
        1.0
    } else {
        0.0
    };
    let mut pref = 0usize;
    while pref < min_l && v1[pref] == v2[pref] {
        pref += 1;
    }
    let mut suff = 0usize;
    while suff < min_l && v1[l1 - 1 - suff] == v2[l2 - 1 - suff] {
        suff += 1;
    }
    let pref_frac = pref as f64 / min_l_denom;
    let suff_frac = suff as f64 / min_l_denom;
    let b0_diff = (s1[14] - s2[14]).abs();

    let (ent_half_diff, zrel_half_diff, rep_half_diff) = if raw1.len() >= 4 {
        let m1 = raw1.len() / 2;
        let h1a = &raw1[..m1];
        let h1b = &raw1[m1..];
        let ent_d = entropy_u8(h1b) - entropy_u8(h1a);
        let zrel_d = zlib_rel(h1b) - zlib_rel(h1a);
        let ra = if h1a.len() > 1 {
            h1a.windows(2).filter(|w| w[0] == w[1]).count() as f64 / (h1a.len() - 1) as f64
        } else {
            0.0
        };
        let rb = if h1b.len() > 1 {
            h1b.windows(2).filter(|w| w[0] == w[1]).count() as f64 / (h1b.len() - 1) as f64
        } else {
            0.0
        };
        (ent_d, zrel_d, rb - ra)
    } else {
        (0.0, 0.0, 0.0)
    };

    let mut out = [0.0f64; UNPACK_FEATURE_COUNT];
    out[0] = vit.nll_per_h1;
    out[1] = k_max_over_mean;
    out[2] = frac_k2;
    out[3] = frac_k3;
    out[4] = k1_max_run_frac;
    out[5] = k_half_diff;
    out[6] = k1_half_diff;
    out[7] = mean_warp;
    out[8] = max_warp;
    out[9] = trig_b0_diff;
    out[10] = lcs_rate;
    out[11] = first_eq;
    out[12] = last_eq;
    out[13] = pref_frac;
    out[14] = suff_frac;
    out[15] = b0_diff;
    out[16] = ent_half_diff;
    out[17] = zrel_half_diff;
    out[18] = rep_half_diff;
    out[19..36].copy_from_slice(&s1);
    out[36..53].copy_from_slice(&s2);
    (out, vit)
}

#[cfg(test)]
mod tests {
    use super::*;
    use komainu_av_digest::FuzzyHasher;
    use std::collections::HashSet;

    #[test]
    fn names_are_unique_and_match_count() {
        let unique: HashSet<&str> = UNPACK_FEATURE_NAMES.iter().copied().collect();
        assert_eq!(unique.len(), UNPACK_FEATURE_COUNT);
    }

    #[test]
    fn viterbi_decodes_real_and_synthetic_digests() {
        // Real non-saturated and synthetic digests produced by FuzzyHasher.
        let d1: Digest = "1536:zzyPTO6LG1YVOklShzbJBl6SHo6AxjLuLr:zaTRTOkgzbBpHBAVu/"
            .parse()
            .expect("digest");
        let v1: Vec<u8> = d1.hash_1().bytes().filter_map(b64_val).collect();
        let v2: Vec<u8> = d1.hash_2().bytes().filter_map(b64_val).collect();
        let res = viterbi_decode_exact(&v1, &v2);
        assert!(res.decoded, "expected valid FNV-6 Viterbi alignment");
        assert_eq!(res.ks.iter().sum::<usize>(), v1.len());

        // Hash several deterministic byte buffers of different sizes via FuzzyHasher.
        for (seed, len) in [
            (11u64, 4096usize),
            (17, 16_384),
            (23, 65_536),
            (31, 200_000),
        ] {
            let data = crate::test_support::xorshift_star(seed, len);
            let mut h = FuzzyHasher::new();
            h.update(&data).expect("update");
            let d = h.finalize().expect("finalize");
            let fv1: Vec<u8> = d.hash_1().bytes().filter_map(b64_val).collect();
            let fv2: Vec<u8> = d.hash_2().bytes().filter_map(b64_val).collect();
            let dec = viterbi_decode_exact(&fv1, &fv2);
            assert!(
                dec.decoded,
                "failed to decode digest for seed={seed} len={len}: {d}"
            );
            let feats = unpack_features(&d);
            assert!(feats.iter().all(|x| x.is_finite()));
        }
    }

    #[test]
    fn sequence_features_are_normalized_and_named() {
        let names = sequence_feature_names();
        assert_eq!(names.len(), SEQUENCE_FEATURE_COUNT);
        assert_eq!(
            names.iter().collect::<HashSet<_>>().len(),
            SEQUENCE_FEATURE_COUNT
        );
        assert_eq!(names[0], "kpos_00_log1p");
        assert_eq!(names[8], "kpos_00_cat_0");
        assert_eq!(names[103], "ktr_3_from_3_to_3");

        let d: Digest = "1536:zzyPTO6LG1YVOklShzbJBl6SHo6AxjLuLr:zaTRTOkgzbBpHBAVu/"
            .parse()
            .expect("digest");
        let f = sequence_features(&d);
        assert_eq!(unpack_and_sequence_features(&d), (unpack_features(&d), f));
        // One category per sampled position, and every quarter histogram sums to 1.
        for i in 0..8 {
            assert_eq!(f[8 + i * 4..12 + i * 4].iter().sum::<f64>(), 1.0);
        }
        for q in 0..4 {
            let sum: f64 = f[40 + q * 16..56 + q * 16].iter().sum();
            assert!((sum - 1.0).abs() < 1e-12, "quarter {q} sums to {sum}");
        }
        assert!(f[..8].iter().all(|&x| (0.0..=1.0).contains(&x)));
    }

    #[test]
    fn sequence_features_match_python_golden() {
        // 26_viterbi_sequence.sequence_features (Python) for the same digest.
        let d: Digest = "1536:zzyPTO6LG1YVOklShzbJBl6SHo6AxjLuLr:zaTRTOkgzbBpHBAVu/"
            .parse()
            .expect("digest");
        let f = sequence_features(&d);
        // Non-zero entries; every other feature is exactly zero.
        let golden: [(usize, f64); 33] = [
            (0, 0.3320952924318757),
            (1, 0.2631792925852746),
            (2, 0.16604764621593784),
            (3, 0.3320952924318757),
            (4, 0.3320952924318757),
            (5, 0.16604764621593784),
            (6, 0.16604764621593784),
            (7, 0.16604764621593784),
            (10, 1.0),
            (13, 1.0),
            (16, 1.0),
            (22, 1.0),
            (26, 1.0),
            (28, 1.0),
            (32, 1.0),
            (36, 1.0),
            (41, 0.25),
            (42, 0.25),
            (47, 0.25),
            (48, 0.25),
            (56, 0.25),
            (58, 0.25),
            (64, 0.25),
            (68, 0.25),
            (72, 0.2),
            (73, 0.2),
            (74, 0.2),
            (76, 0.2),
            (81, 0.2),
            (89, 0.25),
            (90, 0.25),
            (92, 0.25),
            (96, 0.25),
        ];
        let mut expected = [0.0f64; SEQUENCE_FEATURE_COUNT];
        for (i, v) in golden {
            expected[i] = v;
        }
        for (i, (got, want)) in f.iter().zip(expected).enumerate() {
            assert_eq!(
                got.to_bits(),
                want.to_bits(),
                "feature {i}: {got} != {want}"
            );
        }
    }

    #[test]
    fn zero_coset_has_exact_order_16() {
        assert_eq!(ZERO_COSET_MASK.count_ones(), 16);
        assert_ne!(ZERO_COSET_MASK & (1u64 << HASH_INIT), 0);
    }
}
