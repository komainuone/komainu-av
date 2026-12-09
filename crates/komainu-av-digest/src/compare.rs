//! `fuzzy_compare`: similarity of two ssdeep digests on the official 0–100
//! scale, ported from the reference implementation.

use crate::digest::{Digest, MAX_SEQUENCE_LEN, MIN_BLOCK_SIZE, ROLLING_WINDOW};

/// Maximum score the comparator can return.
pub const MAX_SCORE: u8 = 100;

/// Compares two digests exactly like the reference `fuzzy_compare`.
///
/// Returns a score in `0..=100`:
///
/// - `100` for identical digests,
/// - `0` when the block sizes are incompatible (neither equal nor a factor
///   of two apart) or when the sequences share no common 7-character
///   substring,
/// - otherwise the scaled edit-distance score.
///
/// The result mirrors the reference implementation, including its run
/// elimination and small-blocksize score cap. All intermediate buffers live
/// on the stack (zero heap allocations per comparison).
pub fn fuzzy_compare(a: &Digest, b: &Digest) -> u8 {
    let bs1 = a.block_size();
    let bs2 = b.block_size();

    // Block-size compatibility: equal, or one exactly twice the other.
    if bs1 != bs2 && bs1 != bs2 * 2 && bs2 != bs1 * 2 {
        return 0;
    }

    // Comparator-normalized sequences in stack buffers (each <= 64 bytes).
    let mut buf_a1 = [0u8; MAX_SEQUENCE_LEN];
    let mut buf_a2 = [0u8; MAX_SEQUENCE_LEN];
    let mut buf_b1 = [0u8; MAX_SEQUENCE_LEN];
    let mut buf_b2 = [0u8; MAX_SEQUENCE_LEN];
    let s1b1 = eliminate_sequences_stack(a.hash_1().as_bytes(), &mut buf_a1);
    let s1b2 = eliminate_sequences_stack(a.hash_2().as_bytes(), &mut buf_a2);
    let s2b1 = eliminate_sequences_stack(b.hash_1().as_bytes(), &mut buf_b1);
    let s2b2 = eliminate_sequences_stack(b.hash_2().as_bytes(), &mut buf_b2);

    // Identical digests score 100 outright.
    if bs1 == bs2 && s1b1 == s2b1 && s1b2 == s2b2 {
        return MAX_SCORE;
    }

    if bs1 == bs2 {
        let score1 = score_bytes(s1b1, s2b1, bs1);
        let score2 = score_bytes(s1b2, s2b2, bs1 * 2);
        score1.max(score2)
    } else if bs1 * 2 == bs2 {
        score_bytes(s2b1, s1b2, bs2)
    } else {
        score_bytes(s1b1, s2b2, bs1)
    }
}

/// Collapses runs of more than 3 identical bytes into 3 bytes (identical to
/// `digest::eliminate_sequences`), writing into a caller-owned stack buffer.
fn eliminate_sequences_stack<'a>(input: &[u8], out: &'a mut [u8; MAX_SEQUENCE_LEN]) -> &'a [u8] {
    let mut len = 0usize;
    let mut prev = 0u8;
    let mut run = 0u8;
    for &b in input {
        if len > 0 && b == prev {
            run = run.saturating_add(1);
            if run > 3 {
                continue;
            }
        } else {
            prev = b;
            run = 1;
        }
        out[len] = b;
        len += 1;
    }
    &out[..len]
}

/// Low-level sequence scoring (reference `score_strings`).
fn score_bytes(a: &[u8], b: &[u8], block_size: u64) -> u8 {
    if a.len() < ROLLING_WINDOW || b.len() < ROLLING_WINDOW {
        return 0;
    }
    if !has_common_substring(a, b) {
        return 0;
    }

    let distance = edit_distance(a, b);
    let total = (a.len() + b.len()) as u64;
    // Scale to a 0..SPAMSUM_LENGTH mismatch measure, then to 0..100.
    let mut score = (distance as u64 * MAX_SEQUENCE_LEN as u64) / total;
    score = (100 * score) / MAX_SEQUENCE_LEN as u64;
    score = 100 - score;

    // Small blocksizes must not exaggerate the match (reference cap).
    let small_block_threshold =
        ((99 + ROLLING_WINDOW as u64) / (ROLLING_WINDOW as u64)) * MIN_BLOCK_SIZE;
    if block_size >= small_block_threshold {
        return score as u8;
    }
    let minlen = a.len().min(b.len()) as u64;
    let cap = (block_size / MIN_BLOCK_SIZE) * minlen;
    if score > cap {
        score = cap;
    }
    score as u8
}

/// Packs 7 bytes into a non-zero `u64` (bit 63 set as occupied sentinel).
#[inline(always)]
fn pack_7gram(w: &[u8]) -> u64 {
    (1u64 << 63)
        | (w[0] as u64)
        | ((w[1] as u64) << 8)
        | ((w[2] as u64) << 16)
        | ((w[3] as u64) << 24)
        | ((w[4] as u64) << 32)
        | ((w[5] as u64) << 40)
        | ((w[6] as u64) << 48)
}

/// True when the sequences share any substring of length
/// [`ROLLING_WINDOW`] (equivalent to the reference `has_common_substring`).
/// Uses a 128-slot stack open-addressed table (at most 58 7-grams for
/// 64-byte digests), avoiding heap allocations.
fn has_common_substring(a: &[u8], b: &[u8]) -> bool {
    if a.len() < ROLLING_WINDOW || b.len() < ROLLING_WINDOW {
        return false;
    }
    if b.len() > MAX_SEQUENCE_LEN {
        return a
            .windows(ROLLING_WINDOW)
            .any(|wa| b.windows(ROLLING_WINDOW).any(|wb| wa == wb));
    }
    const TABLE_SIZE: usize = 128;
    const TABLE_MASK: usize = TABLE_SIZE - 1;
    let mut table = [0u64; TABLE_SIZE];
    for w in b.windows(ROLLING_WINDOW) {
        let key = pack_7gram(w);
        let mut idx = (key.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 57) as usize;
        loop {
            let slot = table[idx];
            if slot == 0 {
                table[idx] = key;
                break;
            }
            if slot == key {
                break;
            }
            idx = (idx + 1) & TABLE_MASK;
        }
    }
    for w in a.windows(ROLLING_WINDOW) {
        let key = pack_7gram(w);
        let mut idx = (key.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 57) as usize;
        loop {
            let slot = table[idx];
            if slot == 0 {
                break;
            }
            if slot == key {
                return true;
            }
            idx = (idx + 1) & TABLE_MASK;
        }
    }
    false
}

/// Modified Levenshtein distance used by the reference implementation:
/// insert cost 1, remove cost 1, replace cost 2.
///
/// Replace costs exactly insert+remove, so an optimal alignment never needs
/// it and the distance is the indel distance `a.len() + b.len() - 2 * LCS`.
/// Hash sequences are at most [`MAX_SEQUENCE_LEN`] bytes, so the LCS fits one
/// `u64` and runs as a bit-parallel scan instead of a 64x64 DP table.
fn edit_distance(a: &[u8], b: &[u8]) -> usize {
    if a.len() <= MAX_SEQUENCE_LEN && b.len() <= MAX_SEQUENCE_LEN {
        return a.len() + b.len() - 2 * lcs_bit_parallel(a, b);
    }
    edit_distance_dp(a, b)
}

/// Bit-parallel LCS length (Hyyrö's scan): one `u64` of match masks per
/// pattern byte, then a single pass over the text. Zero bits inside the
/// pattern width count the matched positions.
fn lcs_bit_parallel(pattern: &[u8], text: &[u8]) -> usize {
    let m = pattern.len();
    if m == 0 || text.is_empty() {
        return 0;
    }
    let mut matches = [0u64; 256];
    for (i, &c) in pattern.iter().enumerate() {
        matches[c as usize] |= 1u64 << i;
    }
    let mask = if m == MAX_SEQUENCE_LEN {
        u64::MAX
    } else {
        (1u64 << m) - 1
    };
    let mut state = mask;
    for &c in text {
        let matched = state & matches[c as usize];
        // `matched` is a subset of `state`, so the subtraction cannot borrow.
        state = state.wrapping_add(matched) | (state - matched);
    }
    (mask & !state).count_ones() as usize
}

/// Reference DP for the same distance: the oracle the bit-parallel scan is
/// verified against, and the path for sequences longer than one word.
fn edit_distance_dp(a: &[u8], b: &[u8]) -> usize {
    let mut previous: Vec<u32> = (0..=b.len() as u32).collect();
    let mut current = vec![0u32; b.len() + 1];
    for (i, ca) in a.iter().enumerate() {
        current[0] = (i + 1) as u32;
        for (j, cb) in b.iter().enumerate() {
            let insert = previous[j + 1] + 1;
            let remove = current[j] + 1;
            let replace = previous[j] + if ca == cb { 0 } else { 2 };
            current[j + 1] = insert.min(remove).min(replace);
        }
        std::mem::swap(&mut previous, &mut current);
    }
    previous[b.len()] as usize
}

/// True when two digest block sizes can be compared at all (equal or a
/// factor of two apart), mirroring the comparator's rejection rule.
pub fn block_sizes_compatible(a: u64, b: u64) -> bool {
    a == b || a == b * 2 || b == a * 2
}

#[cfg(test)]
mod tests {
    use super::*;

    fn digest(s: &str) -> Digest {
        s.parse().expect("valid digest")
    }

    #[test]
    fn identical_digests_score_max() {
        let d = digest("24:GF5Bga310YkAtnnq4kf+/oE3QCt4crqiScJBRoO0:GT31xksq4CUN3vqiS8l0");
        assert_eq!(fuzzy_compare(&d, &d), 100);
    }

    #[test]
    fn incompatible_block_sizes_score_zero() {
        let a = digest("24:GF5Bga310YkAtnnq4kf+/oE3QCt4crqiScJBRoO0:GT31xksq4CUN3vqiS8l0");
        let b = digest("96:MDK3crRRkJ2KlVj2uor54w0rwNv7vd0Y2ZfG/MXcePIg90sXt1hPP:MWDXrj29r5/0sNvzd0YMcew8v91RP");
        assert_eq!(fuzzy_compare(&a, &b), 0);
    }

    #[test]
    fn empty_digests_compare_equal() {
        let a = digest("3::");
        let b = digest("3::");
        assert_eq!(fuzzy_compare(&a, &b), 100);
    }

    #[test]
    fn short_sequences_without_common_substring_score_zero() {
        let a = digest("3:abcdefghij:xyz");
        let b = digest("3:klmnopqrst:xyz");
        assert_eq!(fuzzy_compare(&a, &b), 0);
    }

    #[test]
    fn small_block_size_caps_score() {
        // Reference behaviour: for block_size < 45 the score is capped at
        // (block_size / 3) * minlen. Identical 10-char first sequences with
        // block_size 6 would score 100, the cap reduces it to (6/3)*10 = 20.
        let a = digest("6:ABCDEFGHIJ:x");
        let b = digest("6:ABCDEFGHIJ:y");
        assert_eq!(fuzzy_compare(&a, &b), 20);
    }

    #[test]
    fn edit_distance_reference_semantics() {
        // Insert/remove cost 1, replace cost 2 (reference unit tests).
        assert_eq!(edit_distance(b"Hello world", b"Hell world"), 1);
        assert_eq!(edit_distance(b"Hell world", b"Hello world"), 1);
        assert_eq!(edit_distance(b"Hello world", b"Hello owrld"), 2);
        assert_eq!(edit_distance(b"Hello world", b"HellX world"), 2);
        assert_eq!(edit_distance(b"same", b"same"), 0);
    }

    /// Deterministic LCG so the parity sweep is reproducible without a rand
    /// dependency.
    struct Lcg(u64);

    impl Lcg {
        fn next(&mut self) -> u64 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            self.0 >> 11
        }

        fn bytes(&mut self, len: usize, alphabet: &[u8]) -> Vec<u8> {
            (0..len)
                .map(|_| alphabet[(self.next() % alphabet.len() as u64) as usize])
                .collect()
        }
    }

    /// The bit-parallel scan must return exactly the reference DP distance,
    /// including the full 64-byte width where the mask is the whole word.
    #[test]
    fn bit_parallel_distance_matches_reference_dp() {
        let mut rng = Lcg(0x5EED_1234);
        // A narrow alphabet forces dense matches; the wide one forces sparse.
        for alphabet in [
            b"ABab01+/".as_slice(),
            b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/".as_slice(),
        ] {
            for case in 0..3000 {
                let len_a = (rng.next() % 65) as usize;
                let len_b = (rng.next() % 65) as usize;
                let a = rng.bytes(len_a, alphabet);
                let b = rng.bytes(len_b, alphabet);
                assert_eq!(
                    edit_distance(&a, &b),
                    edit_distance_dp(&a, &b),
                    "case {case}: a={:?} b={:?}",
                    String::from_utf8_lossy(&a),
                    String::from_utf8_lossy(&b)
                );
            }
        }
    }

    #[test]
    fn bit_parallel_distance_edge_widths() {
        for len in [0usize, 1, 6, 7, 31, 32, 63, 64] {
            let a = vec![b'A'; len];
            let b = vec![b'A'; len];
            assert_eq!(edit_distance(&a, &b), 0, "identical len {len}");
            let c = vec![b'B'; len];
            assert_eq!(
                edit_distance(&a, &c),
                edit_distance_dp(&a, &c),
                "disjoint len {len}"
            );
            let mut d = a.clone();
            if len > 0 {
                d[len / 2] = b'B';
            }
            assert_eq!(
                edit_distance(&a, &d),
                edit_distance_dp(&a, &d),
                "one substitution len {len}"
            );
        }
        // Longer than one word still uses the DP path.
        let long_a = vec![b'A'; 130];
        let long_b = vec![b'B'; 129];
        assert_eq!(
            edit_distance(&long_a, &long_b),
            edit_distance_dp(&long_a, &long_b)
        );
    }

    #[test]
    fn compatibility_helper_matches_official_rule() {
        assert!(block_sizes_compatible(3, 3));
        assert!(block_sizes_compatible(3, 6));
        assert!(block_sizes_compatible(6, 3));
        assert!(!block_sizes_compatible(3, 12));
        assert!(!block_sizes_compatible(96, 1536));
    }
}
