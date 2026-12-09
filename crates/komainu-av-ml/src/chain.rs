//! Collinear 2D seed-and-chain alignment over ssdeep channels (`store-evidence-v4`,
//! research reports 57, 61 and 62).
//!
//! `fuzzy_compare` returns `0` whenever edits break every contiguous 7-gram.
//! Yet Layer A's fallback tiers (`index_4gram` and `index_gapped`, 4-of-5 spaced
//! seeds) already retrieve candidate references for those queries, and
//! `store_model` already reads each candidate's digest. This module runs a
//! lightweight `minimap2`-style 2D dynamic program over masked 4-gram and
//! spaced 4-of-5 seed hits between the query and each candidate reference:
//!
//! - requires strict collinearity in both coordinates (`q_i > q_j`, `r_i > r_j`),
//! - tolerates indels up to `|Δq − Δr| ≤ 4` within a gap of `≤ 24` positions,
//! - masks periodic 3-grams and homopolymers inside each channel,
//! - avoids double-counting overlapping seeds,
//! - separates general chains (`mal` / `ben`) from private-malicious chains
//!   built strictly from seeds with `benign_df == 0` and `df <= 256`,
//! - censors short collision chains below noise floors (report 61) so benign
//!   distribution libraries sharing 1–2 short anchors do not shift calibration `τ`.
//!
//! Strictly ssdeep-only (spec §6); requires zero extra index RAM and zero
//! changes to the `.sidx` memory-mapped index format.

use std::collections::{HashMap, HashSet};

use komainu_av_digest::Digest;

use crate::postings::{pack, pack_seed};

/// Maximum coordinate step between chained seed hits along either sequence.
const MAX_GAP: u8 = 24;

/// Maximum indel tolerance `|Δq − Δr|` between consecutive chained hits.
const MAX_INDEL: i16 = 4;

/// Effective information characters per 4-gram or 4-of-5 spaced seed.
const SEED_LEN: f32 = 4.0;

/// Maximum posting-list document frequency of a seed eligible for the
/// private-malicious chain (matches `MAX_FALLBACK_POSTING_LEN` /
/// `MAX_GAPPED_POSTING_LEN` in `crate::index`).
pub(crate) const MAX_CHAIN_POSTING_DF: u32 = 256;

/// Number of floored 2D chaining features appended by `store-evidence-v4`.
pub const CHAIN_FEATURE_COUNT: usize = 6;

/// Ordered feature names appended by `store-evidence-v4` (indices 315..321).
pub const CHAIN_FEATURE_NAMES: [&str; CHAIN_FEATURE_COUNT] = [
    "chain_priv_ex54",
    "chain_priv_a2_ex48",
    "chain_priv_a3_ex42",
    "chain_marg_ex36",
    "chain_ben_max",
    "chain_priv_anc_ge2",
];

/// Bit flag separating spaced 4-of-5 keys (`pack_seed`, bits 0..34) from
/// contiguous 4-gram keys (`pack`, bits 0..32).
const GAPPED_KEY_BIT: u64 = 1u64 << 40;

/// Packs a contiguous 4-gram into the chain seed key namespace.
#[inline]
pub(crate) fn chain_key_4gram(packed_4g: u64) -> u64 {
    packed_4g
}

/// Packs a spaced 4-of-5 seed (`pack_seed(template, seed)`) into the chain
/// seed key namespace without colliding with contiguous 4-grams.
#[inline]
pub(crate) fn chain_key_gapped(packed_seed: u64) -> u64 {
    GAPPED_KEY_BIT | packed_seed
}

/// Bitmask of periodic/homopolymer positions for sequences up to 64 bytes
/// (all valid ssdeep channels fit in 64 bytes) with zero heap allocations.
#[inline]
fn periodic_mask_u64(seq: &[u8]) -> u64 {
    debug_assert!(seq.len() <= 64);
    let len = seq.len();
    if len < 3 {
        return 0;
    }
    // Each packed 3-gram uses bits 0..24; bit 24 is always set so 0 stays empty,
    // and bit 31 marks a repeated 3-gram. 128 slots hold <= 62 entries at <50% load.
    const PRESENT: u32 = 1 << 24;
    const DUP: u32 = 1 << 31;
    const VAL_MASK: u32 = 0x01ff_ffff;

    let mut table = [0u32; 128];
    let n = len - 2;
    let mut trigrams = [0u32; 64];

    for i in 0..n {
        let t = PRESENT
            | u32::from(seq[i])
            | (u32::from(seq[i + 1]) << 8)
            | (u32::from(seq[i + 2]) << 16);
        trigrams[i] = t;
        let mut slot = (t.wrapping_mul(0x9e37_79b1) >> 25) as usize;
        loop {
            let cur = table[slot];
            if cur == 0 {
                table[slot] = t;
                break;
            }
            if (cur & VAL_MASK) == t {
                table[slot] = cur | DUP;
                break;
            }
            slot = (slot + 1) & 127;
        }
    }

    let mut mask = 0u64;
    for i in 0..n {
        let is_homo = seq[i] == seq[i + 1] && seq[i + 1] == seq[i + 2];
        let is_dup = if is_homo {
            true
        } else {
            let t = trigrams[i];
            let mut slot = (t.wrapping_mul(0x9e37_79b1) >> 25) as usize;
            loop {
                let cur = table[slot];
                if (cur & VAL_MASK) == t {
                    break (cur & DUP) != 0;
                }
                slot = (slot + 1) & 127;
            }
        };
        if is_dup {
            mask |= 0b111u64 << i;
        }
    }
    mask
}

/// Fallback periodic mask for sequences longer than 64 bytes.
fn periodic_mask_long(seq: &[u8]) -> Vec<bool> {
    let mut mask = vec![false; seq.len()];
    if seq.len() < 3 {
        return mask;
    }
    let mut counts: HashMap<[u8; 3], u8> = HashMap::with_capacity(seq.len());
    for w in seq.windows(3) {
        let key = [w[0], w[1], w[2]];
        let e = counts.entry(key).or_insert(0);
        *e = e.saturating_add(1);
    }
    for (i, w) in seq.windows(3).enumerate() {
        let key = [w[0], w[1], w[2]];
        if counts[&key] > 1 || (w[0] == w[1] && w[1] == w[2]) {
            mask[i] = true;
            mask[i + 1] = true;
            mask[i + 2] = true;
        }
    }
    mask
}

/// Invokes `f(chain_key, position, span)` for every unmasked contiguous 4-gram
/// and spaced 4-of-5 seed in `seq`, without allocating on standard channels.
#[inline]
fn for_each_masked_seed(seq: &[u8], mut f: impl FnMut(u64, u8, u8)) {
    let len = seq.len();
    if len < 4 {
        return;
    }
    if len <= 64 {
        let mask = periodic_mask_u64(seq);
        for (i, w) in seq.windows(4).enumerate() {
            if (mask & (0b1111u64 << i)) != 0 {
                continue;
            }
            f(chain_key_4gram(pack(w)), i as u8, 4);
        }
        if len >= 5 {
            for (i, w) in seq.windows(5).enumerate() {
                if (mask & (0b1_1111u64 << i)) != 0 {
                    continue;
                }
                let pos = i as u8;
                f(
                    chain_key_gapped(pack_seed(0, [w[0], w[2], w[3], w[4]])),
                    pos,
                    5,
                );
                f(
                    chain_key_gapped(pack_seed(1, [w[0], w[1], w[3], w[4]])),
                    pos,
                    5,
                );
                f(
                    chain_key_gapped(pack_seed(2, [w[0], w[1], w[2], w[4]])),
                    pos,
                    5,
                );
            }
        }
        return;
    }

    let mask = periodic_mask_long(seq);
    for (i, w) in seq.windows(4).enumerate() {
        if mask[i] || mask[i + 1] || mask[i + 2] || mask[i + 3] {
            continue;
        }
        let pos = u8::try_from(i).unwrap_or(u8::MAX);
        f(chain_key_4gram(pack(w)), pos, 4);
    }
    if len >= 5 {
        for (i, w) in seq.windows(5).enumerate() {
            if mask[i] || mask[i + 1] || mask[i + 2] || mask[i + 3] || mask[i + 4] {
                continue;
            }
            let pos = u8::try_from(i).unwrap_or(u8::MAX);
            f(
                chain_key_gapped(pack_seed(0, [w[0], w[2], w[3], w[4]])),
                pos,
                5,
            );
            f(
                chain_key_gapped(pack_seed(1, [w[0], w[1], w[3], w[4]])),
                pos,
                5,
            );
            f(
                chain_key_gapped(pack_seed(2, [w[0], w[1], w[2], w[4]])),
                pos,
                5,
            );
        }
    }
}

/// Collapses runs of identical bytes to at most 3 directly into `out`,
/// matching `komainu_av_digest::Digest::normalized_hash_{1,2}` with zero heap
/// allocations for valid ssdeep channels (`<= 64` bytes).
#[inline]
fn normalize_into_stack(src: &[u8], out: &mut [u8; 64]) -> usize {
    let mut len = 0usize;
    let mut prev = 0u8;
    let mut run = 0usize;
    for &b in src {
        if len > 0 && b == prev {
            run += 1;
        } else {
            prev = b;
            run = 1;
        }
        if run <= 3 && len < 64 {
            out[len] = b;
            len += 1;
        }
    }
    len
}

/// 2D collinear DP chaining over `(qpos, rpos, span)` hits, reusing `dp`/`anc`
/// scratch vectors across candidates.
///
/// Returns `(best_bits, non_overlapping_anchors)`.
fn dp_chain(hits: &mut Vec<(u8, u8, u8)>, dp: &mut Vec<f32>, anc: &mut Vec<u8>) -> (f32, u8) {
    let base_bits = 6.0 * SEED_LEN;
    match hits.len() {
        0 => return (0.0, 0),
        1 => return (base_bits, 1),
        _ => {}
    }
    hits.sort_unstable();
    // Keeps the first element of each `(qpos, rpos)` run (smallest `span`),
    // matching the sequential deduplication order.
    hits.dedup_by(|b, a| a.0 == b.0 && a.1 == b.1);

    let m = hits.len();
    if m == 1 {
        return (base_bits, 1);
    }
    dp.clear();
    dp.resize(m, base_bits);
    anc.clear();
    anc.resize(m, 1u8);
    let mut best_s = base_bits;
    let mut best_a = 1u8;

    for i in 0..m {
        let (qi, ri, _) = hits[i];
        let mut bi = base_bits;
        let mut ba = 1u8;
        for j in (0..i).rev() {
            let (qj, rj, sp_j) = hits[j];
            if qi <= qj {
                continue;
            }
            let dq = qi - qj;
            if dq > MAX_GAP {
                break;
            }
            if ri <= rj {
                continue;
            }
            let dr = ri - rj;
            if dr > MAX_GAP {
                continue;
            }
            let dd = (i16::from(dq) - i16::from(dr)).abs();
            if dd > MAX_INDEL {
                continue;
            }
            let step = dq.min(dr);
            let new_chars = f32::from(step).min(SEED_LEN);
            let gap = (i32::from(step) - i32::from(sp_j)).max(0) as f32;
            let cand = dp[j] + 6.0 * new_chars - 2.0 * f32::from(dd) - 0.5 * gap;
            let add_anc = u8::from(dq >= sp_j && dr >= sp_j);
            let cand_a = anc[j].saturating_add(add_anc);
            if cand > bi || (cand == bi && cand_a > ba) {
                bi = cand;
                ba = cand_a;
            }
        }
        dp[i] = bi;
        anc[i] = ba;
        if bi > best_s || (bi == best_s && ba > best_a) {
            best_s = bi;
            best_a = ba;
        }
    }
    (best_s, best_a)
}

/// Flat open-addressed bucket for O(1) non-cryptographic query seed lookup.
#[derive(Clone, Copy, Default)]
struct SeedBucket {
    ebs: u64,
    key: u64,
    start: u16,
    len: u16,
    is_priv: bool,
}

#[inline]
fn hash_ebs_key(ebs: u64, key: u64) -> usize {
    let mixed = (key ^ ebs.wrapping_mul(0x9e37_79b9_7f4a_7c15)).wrapping_mul(0x517c_c1b7_2722_0a95);
    (mixed ^ (mixed >> 32)) as usize
}

/// Precomputed masked seed positions of one query digest and its private
/// malicious seed flags (`benign_df == 0` and `1 <= df <= 256`).
pub(crate) struct QueryChainState {
    ebs: [u64; 2],
    buckets: Vec<SeedBucket>,
    bucket_mask: usize,
    qpos_pool: Vec<u8>,
}

impl QueryChainState {
    /// Builds the query-side state once per query digest.
    pub(crate) fn new(query: &Digest, priv_keys: HashSet<(u64, u64)>) -> Self {
        let channels = query.channels();
        let ebs = [
            channels[0].effective_block_size,
            channels[1].effective_block_size,
        ];
        let mut raw: Vec<(u64, u64, u8)> = Vec::with_capacity(256);
        for ch in &channels {
            let ch_ebs = ch.effective_block_size;
            for_each_masked_seed(ch.sequence.as_bytes(), |k, qpos, _| {
                raw.push((ch_ebs, k, qpos));
            });
        }
        if raw.is_empty() {
            return Self {
                ebs,
                buckets: Vec::new(),
                bucket_mask: 0,
                qpos_pool: Vec::new(),
            };
        }

        raw.sort_unstable();
        let mut unique = 1usize;
        for w in raw.windows(2) {
            if w[0].0 != w[1].0 || w[0].1 != w[1].1 {
                unique += 1;
            }
        }
        let cap = (unique.saturating_mul(2)).next_power_of_two().max(16);
        let bucket_mask = cap - 1;
        let mut buckets = vec![SeedBucket::default(); cap];
        let mut qpos_pool = Vec::with_capacity(raw.len());

        let mut i = 0;
        while i < raw.len() {
            let (e, k, _) = raw[i];
            let start = qpos_pool.len();
            while i < raw.len() && raw[i].0 == e && raw[i].1 == k {
                qpos_pool.push(raw[i].2);
                i += 1;
            }
            let len = qpos_pool.len() - start;
            let is_priv = priv_keys.contains(&(e, k));
            let mut slot = hash_ebs_key(e, k) & bucket_mask;
            while buckets[slot].len != 0 {
                slot = (slot + 1) & bucket_mask;
            }
            buckets[slot] = SeedBucket {
                ebs: e,
                key: k,
                start: u16::try_from(start).unwrap_or(u16::MAX),
                len: u16::try_from(len).unwrap_or(u16::MAX),
                is_priv,
            };
        }

        Self {
            ebs,
            buckets,
            bucket_mask,
            qpos_pool,
        }
    }

    #[inline]
    fn lookup(&self, ebs: u64, key: u64) -> Option<(&[u8], bool)> {
        if self.buckets.is_empty() {
            return None;
        }
        let mut slot = hash_ebs_key(ebs, key) & self.bucket_mask;
        loop {
            let b = self.buckets[slot];
            if b.len == 0 {
                return None;
            }
            if b.ebs == ebs && b.key == key {
                let start = usize::from(b.start);
                let end = start + usize::from(b.len);
                return Some((&self.qpos_pool[start..end], b.is_priv));
            }
            slot = (slot + 1) & self.bucket_mask;
        }
    }

    /// Scores one candidate reference digest against the query using caller
    /// scratch buffers to avoid per-candidate heap allocations.
    ///
    /// Returns `(best_all_bits, best_private_bits, best_private_anchors)`.
    fn score_candidate(
        &self,
        target: &Digest,
        want_priv: bool,
        hits_all: &mut Vec<(u8, u8, u8)>,
        hits_priv: &mut Vec<(u8, u8, u8)>,
        dp: &mut Vec<f32>,
        anc: &mut Vec<u8>,
    ) -> (f32, f32, u8) {
        hits_all.clear();
        hits_priv.clear();
        if self.buckets.is_empty() {
            return (0.0, 0.0, 0);
        }

        let b1 = target.block_size();
        let channels = [
            (b1, target.hash_1()),
            (b1.saturating_mul(2), target.hash_2()),
        ];
        let mut norm_buf = [0u8; 64];

        for (ebs, raw_seq) in channels {
            if ebs != self.ebs[0] && ebs != self.ebs[1] {
                continue;
            }
            let n = normalize_into_stack(raw_seq.as_bytes(), &mut norm_buf);
            for_each_masked_seed(&norm_buf[..n], |k, rpos, span| {
                let Some((qps, is_priv)) = self.lookup(ebs, k) else {
                    return;
                };
                for &qpos in qps {
                    hits_all.push((qpos, rpos, span));
                    if want_priv && is_priv {
                        hits_priv.push((qpos, rpos, span));
                    }
                }
            });
        }

        let all_priv = want_priv && !hits_priv.is_empty() && hits_priv.len() == hits_all.len();
        let (sc_all, anc_all) = dp_chain(hits_all, dp, anc);
        let (sc_priv, anc_priv) = if !want_priv || hits_priv.is_empty() {
            (0.0, 0)
        } else if all_priv {
            (sc_all, anc_all)
        } else {
            dp_chain(hits_priv, dp, anc)
        };
        (sc_all, sc_priv, anc_priv)
    }
}

/// Accumulates the strongest malicious, benign and private-malicious 2D chains
/// across the candidate set of one query and produces the 6 floored
/// `store-evidence-v4` features.
#[derive(Debug, Default)]
pub(crate) struct ChainAccumulator {
    mal_max: f32,
    ben_max: f32,
    priv_mal_max: f32,
    priv_anc_max: u8,
    hits_all: Vec<(u8, u8, u8)>,
    hits_priv: Vec<(u8, u8, u8)>,
    dp: Vec<f32>,
    anc: Vec<u8>,
}

impl ChainAccumulator {
    /// Updates the accumulator with one candidate reference.
    pub(crate) fn observe(&mut self, state: &QueryChainState, target: &Digest, is_malicious: bool) {
        let (sc_all, sc_priv, anc_priv) = state.score_candidate(
            target,
            is_malicious,
            &mut self.hits_all,
            &mut self.hits_priv,
            &mut self.dp,
            &mut self.anc,
        );
        if is_malicious {
            if sc_all > self.mal_max {
                self.mal_max = sc_all;
            }
            if sc_priv > self.priv_mal_max
                || (sc_priv == self.priv_mal_max && anc_priv > self.priv_anc_max)
            {
                self.priv_mal_max = sc_priv;
                self.priv_anc_max = anc_priv;
            }
        } else if sc_all > self.ben_max {
            self.ben_max = sc_all;
        }
    }

    /// Emits the 6 floored `store-evidence-v4` features (`floor54` representation,
    /// which also deterministically contains the stricter `floor60` thresholds).
    pub(crate) fn features(&self) -> [f64; CHAIN_FEATURE_COUNT] {
        let mal = f64::from(self.mal_max);
        let ben = f64::from(self.ben_max);
        let priv_mal = f64::from(self.priv_mal_max);
        let anc = self.priv_anc_max;
        let margin = mal - ben;

        let priv_ex54 = (priv_mal - 54.0).max(0.0);
        let priv_a2_ex48 = if anc >= 2 {
            (priv_mal - 48.0).max(0.0)
        } else {
            0.0
        };
        let priv_a3_ex42 = if anc >= 3 {
            (priv_mal - 42.0).max(0.0)
        } else {
            0.0
        };
        let marg_ex36 = (margin - 36.0).max(0.0);
        let anc_ge2 = f64::from(anc.saturating_sub(1));

        [
            priv_ex54,
            priv_a2_ex48,
            priv_a3_ex42,
            marg_ex36,
            ben,
            anc_ge2,
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mutated_digest_without_7gram_forms_long_multi_anchor_chain() {
        // Two 32-char channels with a substitution every 6th char plus a 1-char indel:
        // zero shared 7-grams (fuzzy_compare == 0), yet strong collinear chain.
        let q: Digest = "96:AbCdEfGhIjKlMnOpQrStUvWxYz012345:AbCdEfGhIjKlMnOp"
            .parse()
            .expect("q");
        let r: Digest = "96:AbCdExGhIjKlYnOpQrZStUvW1Yz019345:AbCdExGhIjKlYn9p"
            .parse()
            .expect("r");
        assert_eq!(komainu_av_digest::fuzzy_compare(&q, &r), 0);

        // Treat all query seeds as private malicious.
        let mut priv_keys = HashSet::new();
        for ch in &q.channels() {
            for_each_masked_seed(ch.sequence.as_bytes(), |k, _, _| {
                priv_keys.insert((ch.effective_block_size, k));
            });
        }
        let state = QueryChainState::new(&q, priv_keys);
        let mut acc = ChainAccumulator::default();
        acc.observe(&state, &r, true);

        assert!(
            acc.mal_max >= 120.0,
            "expected long chain, got {}",
            acc.mal_max
        );
        assert!(acc.priv_mal_max >= 120.0);
        assert!(
            acc.priv_anc_max >= 3,
            "expected >=3 anchors, got {}",
            acc.priv_anc_max
        );
        let f = acc.features();
        assert!(f[0] > 60.0, "chain_priv_ex54 should be positive");
        assert!(f[1] > 60.0, "chain_priv_a2_ex48 should be positive");
        assert!(f[2] > 60.0, "chain_priv_a3_ex42 should be positive");
        assert!(f[3] > 60.0, "chain_marg_ex36 should be positive");
        assert_eq!(f[4], 0.0, "chain_ben_max should be zero");
        assert!(f[5] >= 2.0, "chain_priv_anc_ge2 should reflect >=3 anchors");
    }

    #[test]
    fn short_single_anchor_match_is_censored_below_floor() {
        let q: Digest = "96:AbCdEfGhIjKlMnOpQrStUvWx:1234567890".parse().expect("q");
        // Shares only one 6-char window ("AbCdEf" = 36 bits, 1 anchor).
        let r: Digest = "96:AbCdEf9876543210zyxwvuts:abcdefghij".parse().expect("r");
        let mut priv_keys = HashSet::new();
        for ch in &q.channels() {
            for_each_masked_seed(ch.sequence.as_bytes(), |k, _, _| {
                priv_keys.insert((ch.effective_block_size, k));
            });
        }
        let state = QueryChainState::new(&q, priv_keys);
        let mut acc = ChainAccumulator::default();
        acc.observe(&state, &r, true);

        assert!((acc.priv_mal_max - 36.0).abs() < 1e-3);
        assert_eq!(acc.priv_anc_max, 1);
        let f = acc.features();
        assert_eq!(f, [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
    }

    #[test]
    fn periodic_padding_is_masked_out() {
        let q: Digest = "96:ABCABCABCABCABCABC:DEFDEFDEF".parse().expect("q");
        let r: Digest = "96:ABCABCABCABCABCABC:DEFDEFDEF".parse().expect("r");
        let state = QueryChainState::new(&q, HashSet::new());
        let mut acc = ChainAccumulator::default();
        acc.observe(&state, &r, true);
        assert_eq!(acc.mal_max, 0.0);
        assert_eq!(acc.priv_mal_max, 0.0);
        assert_eq!(acc.priv_anc_max, 0);
    }

    #[test]
    fn cross_channel_alignment_works_when_block_size_doubles() {
        // q.H2 (2 * 96 = 192) aligns with r.H1 (192).
        let q: Digest = "96:zzzzzzzzzzzzzzzzzzzz:AbCdEfGhIjKlMnOpQrStUvWx"
            .parse()
            .expect("q");
        let r: Digest = "192:AbCdExGhIjKlYnOpQrZStUvWx:yyyyyyyyyy"
            .parse()
            .expect("r");
        let state = QueryChainState::new(&q, HashSet::new());
        let mut acc = ChainAccumulator::default();
        acc.observe(&state, &r, true);
        assert!(
            acc.mal_max >= 90.0,
            "expected cross-channel chain, got {}",
            acc.mal_max
        );
    }

    #[test]
    fn fast_periodic_mask_matches_reference_on_tricky_sequences() {
        let samples: &[&[u8]] = &[
            b"",
            b"AB",
            b"AAA",
            b"ABCABC",
            b"AbCdEfGhIjKlMnOpQrStUvWxYz012345AbCdEfGhIjKlMnOpQrStUvWxYz012345",
            b"aaabbbcccXYZ123456XYZ7890+/=+/=abcdef",
            b"0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz+/",
        ];
        for &s in samples {
            let bits = periodic_mask_u64(s);
            let ref_mask = periodic_mask_long(s);
            for (i, &expected) in ref_mask.iter().enumerate() {
                assert_eq!(
                    ((bits >> i) & 1) != 0,
                    expected,
                    "mask mismatch at pos {i} for {:?}",
                    std::str::from_utf8(s)
                );
            }
        }
    }

    #[test]
    fn stack_normalize_matches_digest_normalized_channels() {
        let d: Digest = "96:AAAAABBBCCCDDDDEEEEffff111122223333:zzzzzzYYYxxWWWWW"
            .parse()
            .expect("d");
        let mut buf = [0u8; 64];
        let n1 = normalize_into_stack(d.hash_1().as_bytes(), &mut buf);
        assert_eq!(&buf[..n1], d.normalized_hash_1().as_bytes());
        let n2 = normalize_into_stack(d.hash_2().as_bytes(), &mut buf);
        assert_eq!(&buf[..n2], d.normalized_hash_2().as_bytes());
    }
}
