//! # komainu-av-digest
//!
//! Pure-Rust ssdeep support for Komainu AV (spec §6, Phase 1):
//!
//! - [`Digest`]: strict parsing of `block_size:hash_1:hash_2`,
//!   comparator-normalized sequences, effective channels `(B, hash_1)` and
//!   `(2B, hash_2)`, and 7-gram extraction,
//! - [`FuzzyHasher`] / [`hash_bytes`] / [`hash_reader`]: streaming ssdeep
//!   hashing, a faithful port of the reference state machine,
//! - [`fuzzy_compare`]: official 0–100 similarity with run elimination,
//!   the common-substring requirement and the small-blocksize score cap.
//!
//! No C code is linked and no `unsafe` is used; compatibility with the
//! official implementation is pinned by golden tests generated with ssdeep
//! 2.14.1 (`tests/golden_digests/`, see ADR-0002).

pub mod compare;
pub mod digest;
pub mod hasher;
#[cfg(test)]
mod sum_table;

pub use compare::{block_sizes_compatible, fuzzy_compare, MAX_SCORE};
pub use digest::{
    Channel, Digest, DigestError, B64_ALPHABET, BLOCK_SIZE_SLOTS, MAX_SEQUENCE_LEN, MIN_BLOCK_SIZE,
};
pub use hasher::{hash_bytes, hash_reader, FuzzyHasher, HashError, HasherError, TOTAL_INPUT_MAX};
