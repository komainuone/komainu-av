//! Content-addressed identity of everything that shapes a retrieval verdict.
//!
//! The digest covers the feature schema tag, the retrieval parameters, the
//! reference epoch and every reference record (identifier, ssdeep digest,
//! label, family). Two components that computed the same digest over the
//! same inputs produced the same verdict; changing any input (for example a
//! reference revocation bumping the epoch) changes the digest and thereby
//! invalidates every content-cache entry bound to it (spec §4 cache key).
//!
//! For the empty reference set the digest is the SHA-256 of the schema tag
//! and an empty record list — a well-defined value, documented as such.

use sha2::{Digest, Sha256};

use crate::index::RetrievalParams;
use komainu_av_store::ReferenceRecord;

/// Feature schema tag: ssdeep channels with the Phase 1 retrieval
/// parameters. Bump when the feature computation or retrieval semantics
/// change in an incompatible way.
///
/// `ssdeep7gram-v2` added the Phase 7 spaced 4-of-5 seed candidate tier
/// (issue #18). `ssdeep7gram-v3` adds the gapped-slot admission and the
/// Phase 7 Layer B (SYLM v2, 60 pair features with the unified IDF and the
/// calibrated attribution threshold). The tag is part of the model digest,
/// so every content-cache entry produced by an earlier schema is
/// invalidated — verdicts of the old and the new retrieval are never mixed.
pub const FEATURE_SCHEMA: &str = "ssdeep7gram-v4";

/// Computes the `sha256:<64 hex>` model digest for a reference snapshot.
pub fn model_digest(epoch: u64, records: &[ReferenceRecord], params: &RetrievalParams) -> String {
    let mut hasher = Sha256::new();
    hasher.update(FEATURE_SCHEMA.as_bytes());
    hasher.update(b"\0");
    hasher.update(params.max_candidates.to_le_bytes());
    hasher.update(params.max_neighbors.to_le_bytes());
    hasher.update(params.family_cap.to_le_bytes());
    hasher.update([params.relevance_min]);
    hasher.update([params.variant_min]);
    hasher.update(params.family_conflict_ratio.to_le_bytes());
    hasher.update(params.gapped_slots.to_le_bytes());
    hasher.update([params.gapped_min_similarity]);
    hasher.update([u8::from(params.use_idf)]);
    hasher.update(params.gapped_max_df.to_le_bytes());
    hasher.update(epoch.to_le_bytes());
    hasher.update(records.len().to_le_bytes());
    for record in records {
        hasher.update(record.reference_id.as_bytes());
        hasher.update(b"\0");
        hasher.update(record.ssdeep_digest.to_string().as_bytes());
        hasher.update(b"\0");
        hasher.update(record.label.as_str().as_bytes());
        hasher.update(b"\0");
        hasher.update(record.family_or_project.as_bytes());
        hasher.update(b"\0");
        hasher.update(record.label_confidence.get().to_le_bytes());
        hasher.update(b"\0");
        hasher.update(record.source_manifest.as_bytes());
        hasher.update(b"\0");
        hasher.update(record.available_at.to_le_bytes());
        hasher.update(b"\0");
        hasher.update(
            record
                .revoked_at
                .map(|ts| ts.to_le_bytes())
                .unwrap_or([0; 8]),
        );
        hasher.update(b"\0");
    }
    format!("sha256:{:x}", hasher.finalize())
}

#[cfg(test)]
mod tests {
    use super::*;
    use komainu_av_core::ReferenceLabel;
    use komainu_av_digest::Digest as SsdeepDigest;

    #[test]
    fn empty_set_is_stable_and_documented() {
        let params = RetrievalParams::default();
        let a = model_digest(0, &[], &params);
        let b = model_digest(0, &[], &params);
        assert_eq!(a, b);
        assert!(a.starts_with("sha256:"));
        assert_eq!(a.len(), "sha256:".len() + 64);
    }

    #[test]
    fn epoch_and_records_change_the_digest() {
        let params = RetrievalParams::default();
        let digest = SsdeepDigest::new(3, "abcdefgh", "ijklmnop").expect("valid ssdeep digest");
        let record = ReferenceRecord {
            reference_id: "ref-1".to_owned(),
            ssdeep_digest: digest,
            label: ReferenceLabel::Malicious,
            family_or_project: "FamA".to_owned(),
            label_confidence: komainu_av_core::Score::new(1.0).expect("valid"),
            source_manifest: "manifest-a".to_owned(),
            available_at: 0,
            revoked_at: None,
        };
        let base = model_digest(1, std::slice::from_ref(&record), &params);
        assert_ne!(
            base,
            model_digest(2, std::slice::from_ref(&record), &params)
        );
        assert_ne!(base, model_digest(1, &[], &params));
        let mut other = record.clone();
        other.family_or_project = "FamB".to_owned();
        assert_ne!(base, model_digest(1, &[other], &params));
    }

    #[test]
    fn params_change_the_digest() {
        let mut params = RetrievalParams::default();
        let base = model_digest(1, &[], &params);
        params.max_neighbors = 5;
        assert_ne!(base, model_digest(1, &[], &params));
    }
}
