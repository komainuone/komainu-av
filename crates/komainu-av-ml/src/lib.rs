//! # komainu-av-ml
//!
//! Layer A of the strictly ssdeep-only model stack (spec §6):
//!
//! - [`ReferenceIndex`]: inverted `(effective_block_size, 7-gram)` index over
//!   a reference snapshot,
//! - [`retrieve`]: candidate lookup capped at `M`, official
//!   [`fuzzy_compare`] scoring, `k`-neighbour selection with a per-family
//!   contribution cap, family aggregation, and explicit conflict/empty
//!   outcomes,
//! - [`brute_force_neighbors`]: exhaustive reference used by the recall
//!   tests,
//! - [`classify`]: deterministic mapping of a retrieval outcome to a
//!   [`Decision`] with reason codes and a heuristic uncertainty score.
//!
//! The only model input is the ssdeep digest and what it contains (spec §6).
//! Thresholds in [`defaults`] are documented engineering defaults for the
//! audit-only Phase 1 baseline; the signed model/policy manifest of Phase 3
//! supersedes them (spec §5: there is no universal 0.5 threshold).
//!
//! Phase 3 adds the calibrated model bundle on top (issue #6):
//! [`bundle`] parses the compact SYLM payload, [`manifest`] verifies the
//! model/policy manifest (`sha256` integrity, signature block, spec §5
//! `audit_only` safety), [`features`] recomputes the strictly ssdeep-only
//! Layer C n-gram and Layer B pair features, and [`evaluate`] scores both
//! layers with Platt calibration — pure Rust, no Python/C LightGBM runtime.

pub mod bundle;
pub mod bundle_v2;
pub mod chain;
pub mod classify;
pub mod convert;
pub mod defaults;
pub mod evaluate;
pub mod features;
pub mod features_v2;
pub mod idf;
pub mod index;
pub mod index_file;
pub mod layer_c;
pub mod layered;
pub mod manifest;
pub mod model_id;
pub mod pipeline;
mod postings;
pub mod retro;
pub mod sidecar;
pub mod signing;
pub mod store_model;
pub mod unpack;
pub mod veto;

#[doc(hidden)]
pub mod testkit;

pub use bundle::FORMAT_VERSION_V2;
pub use bundle::{load_payload_bytes, BundleError, Payload, TreeNode};
pub use classify::{classify, Classification};
pub use convert::{
    convert_bundle, ConvertError, ConvertOptions, ConvertReport, ConvertedFile, FileRole,
};
pub use defaults::{
    DEFAULT_FAMILY_CONFLICT_RATIO, DEFAULT_MAX_CANDIDATES, DEFAULT_MAX_NEIGHBORS,
    DEFAULT_RELEVANCE_MIN, DEFAULT_VARIANT_MIN,
};
pub use defaults::{
    DEFAULT_GAPPED_MAX_DF, DEFAULT_GAPPED_MIN_SIMILARITY, DEFAULT_GAPPED_SLOTS, DEFAULT_USE_IDF,
};
pub use evaluate::{linear_verdict, pair_verdict, LinearVerdict, PairVerdict};
pub use features::{linear_features, pair_features_f64, LinearFeature, PAIR_FEATURE_COUNT};
pub use features_v2::{
    align_channels, pair_features_v2_f64, pair_features_v2_model_input, AlignedChannels, Alignment,
    PAIR_FEATURE_COUNT_V2, RAW_LEN_COLS,
};
pub use idf::{IdfError, IdfTables};
pub use index::{
    brute_force_neighbors, gapped_seeds, retrieve, Candidate, FamilyAggregate, NeighborHit,
    ReferenceIndex, ReferenceRef, ReferenceSource, RetrievalOutcome, RetrievalParams,
};
pub use index_file::{
    base_path_for_store, build_base_from_store, check_base_for_store, write_base_index, BaseHeader,
    BaseIndex, BaseSource, IndexFileError,
};
pub use layered::{layered_model_digest, LayeredError, LayeredRecords, LayeredSnapshot};
pub use manifest::{Bundle, EnforcementMode, Manifest, MANIFEST_FILE};
pub use model_id::{model_digest, FEATURE_SCHEMA};
pub use pipeline::{
    compose, compose_with_store, compose_with_store_veto, shadow_alarm, CalibratedThresholds,
    PipelineVerdict, StageScores, StoreContext, DEFAULT_HIGH_CONFIDENCE,
    DEFAULT_LAYER_B_ATTRIBUTION, DEFAULT_REVIEW,
};
pub use sidecar::{digest_guard, layer_c_sidecar, DigestGuard, SidecarScore};
pub use signing::{
    canonical_message, verify_signature, KeyRing, SignatureStatus, SigningError,
    SIGNATURE_ALGORITHM, SIGNED_MESSAGE_DOMAIN,
};
pub use veto::{veto_fuse, VetoModel};

/// Deterministic byte generators shared by the unit tests (mirrors
/// `tests/golden_digests/generate_inputs.py`).
#[cfg(test)]
pub(crate) mod test_support {
    pub fn xorshift_star(seed: u64, n: usize) -> Vec<u8> {
        let mut state = seed;
        let mut out = Vec::with_capacity(n);
        while out.len() < n {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let hashed = state.wrapping_mul(0x2545_F491_4F6C_DD1D);
            out.push((hashed >> 33) as u8);
        }
        out
    }

    /// Seed 11 buffer from the golden family set (family-a base content).
    pub fn family_base_bytes() -> Vec<u8> {
        xorshift_star(11, 65_536)
    }

    /// A near-duplicate of the family base (two byte flips), analogous to
    /// the golden `family_edit1` input.
    pub fn family_query_bytes() -> Vec<u8> {
        let mut data = family_base_bytes();
        data[100] ^= 0xFF;
        data[2000] ^= 0xFF;
        data
    }
}
