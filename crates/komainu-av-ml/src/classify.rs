//! Deterministic mapping of a retrieval outcome to a calibrated-style
//! decision with reason codes (audit-only Phase 1 baseline).
//!
//! The mapping is deliberately conservative and fully documented:
//! ambiguity stays `UNKNOWN`, conflicts become `ABSTAIN`, and only strong
//! family matches (see [`crate::defaults::DEFAULT_VARIANT_MIN`]) produce
//! `KNOWN_VARIANT` or `BENIGN_SIMILAR`. The `unknown_score` is a transparent
//! heuristic (`1 - best_similarity`), **not** a calibrated probability; the
//! calibrated model of Phase 3 replaces it (spec §5, §6).

use komainu_av_core::{Decision, ReasonCode, ReferenceLabel, Score};
use komainu_av_digest::MAX_SCORE;

use crate::index::RetrievalOutcome;

/// Decision-level output of classification.
#[derive(Debug, Clone, PartialEq)]
pub struct Classification {
    /// Pipeline decision.
    pub decision: Decision,
    /// Reason codes explaining the decision.
    pub reason_codes: Vec<ReasonCode>,
    /// Heuristic uncertainty: `1 - best similarity`, or `1.0` when nothing
    /// matched at all. Present for `UNKNOWN`/`ABSTAIN`.
    pub unknown_score: Option<Score>,
}

/// Classifies a retrieval outcome using the documented default thresholds.
pub fn classify(outcome: &RetrievalOutcome) -> Classification {
    if outcome.empty {
        return Classification {
            decision: Decision::Unknown,
            reason_codes: vec![ReasonCode::NoSimilarReference],
            unknown_score: Some(Score::new(1.0).expect("1.0 is valid")),
        };
    }
    if outcome.conflict {
        return Classification {
            decision: Decision::Abstain,
            reason_codes: vec![ReasonCode::NeighborLabelConflict, ReasonCode::ModelAbstain],
            unknown_score: Some(Score::new(1.0).expect("1.0 is valid")),
        };
    }

    let best_similarity = outcome
        .neighbors
        .first()
        .map(|hit| hit.similarity)
        .unwrap_or(0);
    let unknown = || {
        let heuristic = 1.0 - f64::from(best_similarity.min(MAX_SCORE)) / 100.0;
        Some(Score::new(heuristic).expect("heuristic stays within 0.0..=1.0"))
    };

    let top = &outcome.families[0];
    if top.label == ReferenceLabel::Ambiguous {
        return Classification {
            decision: Decision::Unknown,
            reason_codes: vec![ReasonCode::AmbiguousReferenceDominant],
            unknown_score: unknown(),
        };
    }
    if top.best < crate::defaults::DEFAULT_VARIANT_MIN {
        return Classification {
            decision: Decision::Unknown,
            reason_codes: vec![ReasonCode::NoSimilarReference],
            unknown_score: unknown(),
        };
    }
    match top.label {
        ReferenceLabel::Malicious => Classification {
            decision: Decision::KnownVariant,
            reason_codes: vec![ReasonCode::KnownFamilyMatch],
            unknown_score: None,
        },
        ReferenceLabel::Benign => Classification {
            decision: Decision::BenignSimilar,
            reason_codes: vec![ReasonCode::BenignNeighborDominant],
            unknown_score: None,
        },
        ReferenceLabel::Ambiguous => unreachable!("handled above"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::index::{FamilyAggregate, NeighborHit, RetrievalParams};

    fn outcome(
        neighbors: Vec<NeighborHit>,
        families: Vec<FamilyAggregate>,
        conflict: bool,
    ) -> RetrievalOutcome {
        let empty = neighbors.is_empty();
        RetrievalOutcome {
            neighbors,
            families,
            empty,
            conflict,
        }
    }

    fn hit(label: ReferenceLabel, similarity: u8, family: &str) -> NeighborHit {
        NeighborHit {
            reference_id: format!("{family}-1"),
            family_or_project: family.to_owned(),
            label,
            similarity,
            gapped_weight: 0,
        }
    }

    fn family(label: ReferenceLabel, total: u64, best: u8, family_name: &str) -> FamilyAggregate {
        FamilyAggregate {
            family_or_project: family_name.to_owned(),
            label,
            total,
            neighbor_count: 1,
            best,
        }
    }

    #[test]
    fn empty_retrieval_is_unknown_with_full_uncertainty() {
        let result = classify(&outcome(vec![], vec![], false));
        assert_eq!(result.decision, Decision::Unknown);
        assert_eq!(result.reason_codes, vec![ReasonCode::NoSimilarReference]);
        assert_eq!(result.unknown_score.map(Score::get), Some(1.0));
    }

    #[test]
    fn conflict_is_abstain() {
        let result = classify(&outcome(
            vec![
                hit(ReferenceLabel::Malicious, 90, "m"),
                hit(ReferenceLabel::Benign, 90, "b"),
            ],
            vec![
                family(ReferenceLabel::Malicious, 180, 90, "m"),
                family(ReferenceLabel::Benign, 180, 90, "b"),
            ],
            true,
        ));
        assert_eq!(result.decision, Decision::Abstain);
        assert!(result
            .reason_codes
            .contains(&ReasonCode::NeighborLabelConflict));
    }

    #[test]
    fn ambiguous_dominance_is_unknown_not_benign() {
        let result = classify(&outcome(
            vec![hit(ReferenceLabel::Ambiguous, 95, "amb")],
            vec![family(ReferenceLabel::Ambiguous, 95, 95, "amb")],
            false,
        ));
        assert_eq!(result.decision, Decision::Unknown);
        assert_eq!(
            result.reason_codes,
            vec![ReasonCode::AmbiguousReferenceDominant]
        );
    }

    #[test]
    fn strong_malicious_family_is_known_variant() {
        let result = classify(&outcome(
            vec![hit(ReferenceLabel::Malicious, 96, "fam")],
            vec![family(ReferenceLabel::Malicious, 96, 96, "fam")],
            false,
        ));
        assert_eq!(result.decision, Decision::KnownVariant);
        assert_eq!(result.reason_codes, vec![ReasonCode::KnownFamilyMatch]);
        assert!(result.unknown_score.is_none());
    }

    #[test]
    fn strong_benign_family_is_benign_similar() {
        let result = classify(&outcome(
            vec![hit(ReferenceLabel::Benign, 88, "proj")],
            vec![family(ReferenceLabel::Benign, 88, 88, "proj")],
            false,
        ));
        assert_eq!(result.decision, Decision::BenignSimilar);
    }

    #[test]
    fn weak_matches_stay_unknown() {
        let result = classify(&outcome(
            vec![hit(ReferenceLabel::Malicious, 60, "fam")],
            vec![family(ReferenceLabel::Malicious, 60, 60, "fam")],
            false,
        ));
        assert_eq!(result.decision, Decision::Unknown);
        // 1 - 0.6 = 0.4 heuristic uncertainty.
        assert!((result.unknown_score.expect("present").get() - 0.4).abs() < 1e-9);
    }

    #[test]
    fn default_params_stay_within_spec_constants() {
        let params = RetrievalParams::default();
        assert_eq!(
            params.max_candidates,
            crate::defaults::DEFAULT_MAX_CANDIDATES
        );
        assert_eq!(params.max_neighbors, crate::defaults::DEFAULT_MAX_NEIGHBORS);
        assert!(params.max_neighbors <= params.max_candidates);
    }
}
