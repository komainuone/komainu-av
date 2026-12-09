//! Documented engineering defaults for the Phase 1 audit-only baseline.
//!
//! These are **not** calibrated model outputs. They are explicit, reviewable
//! defaults that keep the audit-only retrieval honest until the signed
//! model/policy manifest with calibration and approved thresholds arrives in
//! Phase 3 (spec §5, §8). Nothing here may be presented as a detection rate.

/// Minimum official `fuzzy_compare` score for a neighbour to be considered
/// relevant. 0 since Phase 6B (issue #15): 5-gram/4-gram fallback matches
/// typically score below the old threshold of 50, which killed the fallback
/// entirely. Safety is carried by the calibrated Layer B (`high_conf` 0.8),
/// Layer C and the family policy instead — evaluation evidence in #12
/// (`FMAR_benign@0.8 = 0`, `benign_allow_rate@0.8 = 1.0`, adversarial
/// `FFAR@clean_WP = 0`).
pub const DEFAULT_RELEVANCE_MIN: u8 = 0;

/// Minimum score of the best neighbour for a `KNOWN_VARIANT` or
/// `BENIGN_SIMILAR` verdict; weaker matches stay `UNKNOWN`.
pub const DEFAULT_VARIANT_MIN: u8 = 80;

/// A conflict is reported when the best benign family total reaches at
/// least `1 / ratio` of the best malicious family total (and vice versa).
pub const DEFAULT_FAMILY_CONFLICT_RATIO: f64 = 2.0;

/// Default candidate cap `M` (spec §6).
pub const DEFAULT_MAX_CANDIDATES: usize = 200;

/// Default neighbour count `k` (spec §6).
pub const DEFAULT_MAX_NEIGHBORS: usize = 20;

/// Default maximum contributions one family may place in the neighbour list.
pub const DEFAULT_FAMILY_CAP: usize = 5;

/// Default number of neighbour slots reserved for gapped-only candidates
/// (Phase 7 admission, issue #18 note_1828): slots `max_neighbors − 5 ..`
/// of the neighbour list may only be filled by references that no
/// contiguous 7/5/4-gram matched, so the spaced-seed tier can never crowd
/// out an exact candidate.
pub const DEFAULT_GAPPED_SLOTS: usize = 5;

/// Minimum official `fuzzy_compare` score for a gapped-only candidate to
/// enter its reserved slot. **Default 0 — no floor** (issue #18, architect
/// note_1846): the earlier `fc >= 80` floor was a design error — spaced
/// seeds survive exactly the mutations that push `fuzzy_compare` below 80
/// (max gapped fc on the locked set is 49), so the floor made every
/// reserved slot dead. Attribution is decided by the calibrated Layer B
/// score plus the family consensus in `compose()`, not by this floor.
/// A non-zero value remains available as an operator knob.
pub const DEFAULT_GAPPED_MIN_SIMILARITY: u8 = 0;

/// Default: rank every tier of the candidate pool by summed IDF weight
/// (Phase 7, issue #18) rather than by shared-key count.
pub const DEFAULT_USE_IDF: bool = true;

/// Default maximum document frequency of a spaced seed in the gapped
/// table (the prototype's `cap_gap`). A seed shared by more documents is
/// noise and never produces a useful candidate.
pub const DEFAULT_GAPPED_MAX_DF: usize = 256;
