//! ssdeep digest type: strict parsing, run elimination, channels, q-grams.

use std::fmt;
use std::str::FromStr;

use serde::{Deserialize, Serialize};

/// Base64 alphabet used by ssdeep digests.
pub const B64_ALPHABET: &[u8; 64] =
    b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

/// Smallest block size any ssdeep digest can carry (`MIN_BLOCKSIZE`).
pub const MIN_BLOCK_SIZE: u64 = 3;

/// Rolling window of the ssdeep algorithm; also the length of the common
/// substring two sequences must share before they can score.
pub const ROLLING_WINDOW: usize = 7;

/// Number of block sizes ssdeep can produce (`NUM_BLOCKHASHES`); the largest
/// block size is `MIN_BLOCK_SIZE << (BLOCK_SIZE_SLOTS - 1)`.
pub const BLOCK_SIZE_SLOTS: u32 = 31;

/// Maximum length of one hash sequence (`SPAMSUM_LENGTH`).
pub const MAX_SEQUENCE_LEN: usize = 64;

/// A parsed `block_size:hash_1:hash_2` ssdeep digest.
///
/// Parsing is strict: exactly three parts, the block size must be
/// `3 * 2^k` with `k < 31`, hash characters must come from the ssdeep base64
/// alphabet and each sequence is at most 64 characters.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Digest {
    block_size: u64,
    hash_1: String,
    hash_2: String,
}

impl Digest {
    /// Validates and assembles a digest from its parts.
    ///
    /// # Errors
    ///
    /// Returns [`DigestError`] when the block size is not a valid ssdeep
    /// block size or a sequence contains invalid characters or exceeds
    /// [`MAX_SEQUENCE_LEN`].
    pub fn new(block_size: u64, hash_1: &str, hash_2: &str) -> Result<Self, DigestError> {
        validate_block_size(block_size)?;
        validate_sequence(hash_1)?;
        validate_sequence(hash_2)?;
        Ok(Self {
            block_size,
            hash_1: hash_1.to_owned(),
            hash_2: hash_2.to_owned(),
        })
    }

    /// Block size of the first channel.
    pub fn block_size(&self) -> u64 {
        self.block_size
    }

    /// First hash sequence, raw as written in the digest.
    pub fn hash_1(&self) -> &str {
        &self.hash_1
    }

    /// Second hash sequence, raw as written in the digest.
    pub fn hash_2(&self) -> &str {
        &self.hash_2
    }

    /// First sequence with runs of identical characters capped at three
    /// (the comparator's normalization).
    pub fn normalized_hash_1(&self) -> String {
        eliminate_sequences(&self.hash_1)
    }

    /// Second sequence, comparator-normalized.
    pub fn normalized_hash_2(&self) -> String {
        eliminate_sequences(&self.hash_2)
    }

    /// Effective retrieval channels (spec §6): `(B, hash_1)` and
    /// `(2B, hash_2)`.
    ///
    /// The effective block size of the second channel is `2B`, which is the
    /// block size a digest's first channel would have if the content doubled
    /// in size; this makes cross-block-size candidate lookup a pure
    /// `(effective_block_size, q-gram)` match.
    pub fn channels(&self) -> [Channel; 2] {
        [
            Channel {
                effective_block_size: self.block_size,
                sequence: self.normalized_hash_1(),
            },
            Channel {
                effective_block_size: self.block_size * 2,
                sequence: self.normalized_hash_2(),
            },
        ]
    }

    /// All distinct 7-grams of a sequence, in first-appearance order.
    ///
    /// Returns an empty vector for sequences shorter than 7 characters.
    pub fn seven_grams(sequence: &str) -> Vec<[u8; 7]> {
        qgrams::<7>(sequence.as_bytes())
    }

    /// All distinct 5-grams of a sequence, in first-appearance order.
    ///
    /// Used by the secondary fallback candidate index when 7-gram matches are
    /// broken by minor edits between trigger points.
    pub fn five_grams(sequence: &str) -> Vec<[u8; 5]> {
        qgrams::<5>(sequence.as_bytes())
    }

    /// All distinct 4-grams of a sequence, in first-appearance order.
    ///
    /// Used by the tertiary fallback candidate index when edits break every
    /// 7-gram and 5-gram match (Phase 6B, issue #15).
    pub fn four_grams(sequence: &str) -> Vec<[u8; 4]> {
        qgrams::<4>(sequence.as_bytes())
    }
}

impl fmt::Display for Digest {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}:{}:{}", self.block_size, self.hash_1, self.hash_2)
    }
}

impl TryFrom<String> for Digest {
    type Error = DigestError;

    fn try_from(value: String) -> Result<Self, Self::Error> {
        value.parse()
    }
}

impl From<Digest> for String {
    fn from(digest: Digest) -> Self {
        digest.to_string()
    }
}

impl Serialize for Digest {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(&self.to_string())
    }
}

impl<'de> Deserialize<'de> for Digest {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let raw = String::deserialize(deserializer)?;
        raw.parse().map_err(serde::de::Error::custom)
    }
}

impl FromStr for Digest {
    type Err = DigestError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let (block_size, rest) = s.split_once(':').ok_or(DigestError::MissingSeparator)?;
        let block_size: u64 = block_size.parse().map_err(|_| DigestError::BadBlockSize)?;
        let (hash_1, hash_2) = rest.split_once(':').ok_or(DigestError::MissingSeparator)?;
        Self::new(block_size, hash_1, hash_2)
    }
}

/// One effective retrieval channel of a digest.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Channel {
    /// Block size a first-channel digest of equivalent coverage would carry.
    pub effective_block_size: u64,
    /// Comparator-normalized hash sequence.
    pub sequence: String,
}

impl Channel {
    /// Distinct 7-grams of the channel sequence, first-appearance order.
    pub fn seven_grams(&self) -> Vec<[u8; 7]> {
        Digest::seven_grams(&self.sequence)
    }

    /// Distinct 5-grams of the channel sequence, first-appearance order.
    pub fn five_grams(&self) -> Vec<[u8; 5]> {
        Digest::five_grams(&self.sequence)
    }

    /// Distinct 4-grams of the channel sequence, first-appearance order.
    pub fn four_grams(&self) -> Vec<[u8; 4]> {
        Digest::four_grams(&self.sequence)
    }
}

/// A digest did not pass strict validation.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum DigestError {
    /// The string did not have the `block:hash1:hash2` shape.
    #[error("digest must have the form block:hash1:hash2")]
    MissingSeparator,
    /// The block size is not `3 * 2^k` with `k < 31`.
    #[error("invalid ssdeep block size (must be 3 * 2^k with k < 31)")]
    BadBlockSize,
    /// A sequence holds a character outside the ssdeep base64 alphabet.
    #[error("invalid character in hash sequence")]
    InvalidCharacter,
    /// A sequence is longer than [`MAX_SEQUENCE_LEN`].
    #[error("hash sequence longer than {MAX_SEQUENCE_LEN} characters")]
    SequenceTooLong,
}

fn validate_block_size(block_size: u64) -> Result<(), DigestError> {
    if block_size < MIN_BLOCK_SIZE || !block_size.is_multiple_of(MIN_BLOCK_SIZE) {
        return Err(DigestError::BadBlockSize);
    }
    let mut value = block_size / MIN_BLOCK_SIZE;
    let mut slot = 0u32;
    while value > 1 {
        if !value.is_multiple_of(2) {
            return Err(DigestError::BadBlockSize);
        }
        value /= 2;
        slot += 1;
    }
    if slot >= BLOCK_SIZE_SLOTS {
        return Err(DigestError::BadBlockSize);
    }
    Ok(())
}

fn validate_sequence(sequence: &str) -> Result<(), DigestError> {
    if sequence.len() > MAX_SEQUENCE_LEN {
        return Err(DigestError::SequenceTooLong);
    }
    if !sequence.bytes().all(|b| B64_ALPHABET.contains(&b)) {
        return Err(DigestError::InvalidCharacter);
    }
    Ok(())
}

/// Caps runs of identical characters at three, like the ssdeep comparator.
pub(crate) fn eliminate_sequences(sequence: &str) -> String {
    let bytes = sequence.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut run = 0usize;
    for &b in bytes {
        if out.last() == Some(&b) {
            run += 1;
        } else {
            run = 1;
        }
        if run <= 3 {
            out.push(b);
        }
    }
    // The input is pure ASCII (validated), so this cannot fail.
    String::from_utf8(out).unwrap_or_default()
}

/// Distinct `N`-grams of `data` in first-appearance order.
pub(crate) fn qgrams<const N: usize>(data: &[u8]) -> Vec<[u8; N]> {
    if N == 0 || data.len() < N {
        return Vec::new();
    }
    let mut seen: Vec<[u8; N]> = Vec::new();
    for window in data.windows(N) {
        let gram: [u8; N] = window.try_into().expect("window length matches N");
        if !seen.contains(&gram) {
            seen.push(gram);
        }
    }
    seen
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_valid_digest() {
        let digest: Digest = "1536:zzyPTO6LG1YVOklShzbJBl6SHo6AxjLuLr:zaTRTOkgzbBpHBAVu/"
            .parse()
            .expect("valid digest");
        assert_eq!(digest.block_size(), 1536);
        assert_eq!(digest.hash_1(), "zzyPTO6LG1YVOklShzbJBl6SHo6AxjLuLr");
        assert_eq!(digest.hash_2(), "zaTRTOkgzbBpHBAVu/");
        assert_eq!(
            digest.to_string(),
            "1536:zzyPTO6LG1YVOklShzbJBl6SHo6AxjLuLr:zaTRTOkgzbBpHBAVu/"
        );
    }

    #[test]
    fn parses_empty_digests() {
        let digest: Digest = "3::".parse().expect("empty digest is official output");
        assert_eq!(digest.block_size(), 3);
        assert_eq!(digest.hash_1(), "");
        assert_eq!(digest.hash_2(), "");
        let digest: Digest = "3:4:4".parse().expect("tiny digest is official output");
        assert_eq!(digest.hash_1(), "4");
    }

    #[test]
    fn rejects_malformed_digests() {
        for bad in [
            "",
            "1536",
            "1536:",
            "1536:abc",
            ":abc:def",
            "abc:def:ghi",
            "7:abc:def",
            "10:abc:def",
            "0::",
            "6144:abc:def:extra",
            "3:abc$:def",
            "3:aBc~:def",
            "3:??:##",
        ] {
            assert!(bad.parse::<Digest>().is_err(), "expected rejection: {bad}");
        }
    }

    #[test]
    fn accepts_valid_block_sizes() {
        for good in [
            "3:a:b",
            "6:a:b",
            "12:a:b",
            "24:a:b",
            "6144:a:b",
            "3221225472:a:b",
        ] {
            assert!(
                good.parse::<Digest>().is_ok(),
                "expected acceptance: {good}"
            );
        }
    }

    #[test]
    fn rejects_non_power_of_two_block_sizes() {
        assert!("7:a:b".parse::<Digest>().is_err());
        assert!("9:a:b".parse::<Digest>().is_err());
        assert!("10:a:b".parse::<Digest>().is_err());
        assert!("5:a:b".parse::<Digest>().is_err());
        // 3 * 2^31 exceeds the last slot.
        assert!("6442450944:a:b".parse::<Digest>().is_err());
        // Valid boundaries.
        assert!("3:a:b".parse::<Digest>().is_ok());
        assert!("3221225472:a:b".parse::<Digest>().is_ok());
    }

    #[test]
    fn rejects_invalid_sequence_characters() {
        assert!("3:abc=:def".parse::<Digest>().is_err());
        assert!("3:ab c:def".parse::<Digest>().is_err());
        assert!("3:héllo:def".parse::<Digest>().is_err());
    }

    #[test]
    fn rejects_oversized_sequences() {
        let long = "A".repeat(65);
        let candidate = format!("3:{long}:x");
        assert!(matches!(
            candidate.parse::<Digest>(),
            Err(DigestError::SequenceTooLong)
        ));
    }

    #[test]
    fn elimination_caps_runs_at_three() {
        assert_eq!(eliminate_sequences("AAAAAB"), "AAAB");
        assert_eq!(eliminate_sequences("ABBBBB"), "ABBB");
        assert_eq!(eliminate_sequences("AAABBBCCC"), "AAABBBCCC");
        assert_eq!(eliminate_sequences("ABABAB"), "ABABAB");
        assert_eq!(eliminate_sequences(""), "");
        assert_eq!(eliminate_sequences("kkkkkkkkkk"), "kkk");
    }

    #[test]
    fn normalized_sequences_match_comparator_behaviour() {
        // run_aaa.bin digest from the golden set contains a long run.
        let digest: Digest =
            "3:Wttkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkw:Yu"
                .parse()
                .expect("golden digest");
        assert_eq!(digest.normalized_hash_1(), "Wttkkkw");
        assert_eq!(digest.normalized_hash_2(), "Yu");
    }

    #[test]
    fn channels_use_effective_block_sizes() {
        let digest: Digest = "1536:abc:def".parse().expect("valid");
        let channels = digest.channels();
        assert_eq!(channels[0].effective_block_size, 1536);
        assert_eq!(channels[1].effective_block_size, 3072);
        assert_eq!(channels[0].sequence, "abc");
        assert_eq!(channels[1].sequence, "def");
    }

    #[test]
    fn seven_grams_are_distinct_windows() {
        let grams = Digest::seven_grams("AAAAAAAAB");
        assert_eq!(grams, vec![[b'A'; 7], *b"AAAAAAB"]);
        assert!(Digest::seven_grams("short").is_empty());
        let five = Digest::five_grams("AAAAAB");
        assert_eq!(five, vec![[b'A'; 5], *b"AAAAB"]);
        assert!(Digest::five_grams("tiny").is_empty());
        let four = Digest::four_grams("AAAAB");
        assert_eq!(four, vec![[b'A'; 4], *b"AAAB"]);
        assert!(Digest::four_grams("abc").is_empty());
    }
}
