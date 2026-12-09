//! Composition of the ssdeep ML pipeline into one calibrated decision.
//!
//! The pipeline has three stages that all run over the strict ssdeep feature
//! boundary ([`crate::FEATURE_SCHEMA`]):
//!
//! 1. **Stage 1 retrieval** — [`crate::retrieve`] over the reference index
//!    (family aggregates, label conflicts, ambiguity),
//! 2. **Layer C** — the direct hashed n-gram logistic model over the digest
//!    ([`linear_verdict`]), one probability per digest,
//! 3. **Layer B** — the pair GBDT reranker over the query and each retained
//!    neighbor ([`pair_verdict`]).
//!
//! [`compose`] folds them into a single [`Classification`] following the
//! spec §5 table. The rules are deliberately conservative and documented
//! here, because the pipeline never claims more than its evidence:
//!
//! - an empty retrieval is `UNKNOWN` with full uncertainty,
//! - opposing benign/malicious families are `ABSTAIN`,
//! - Layer C above its calibrated high-confidence threshold is
//!   `DIRECT_SUSPICIOUS` (it is direct evidence, never a family claim) and
//!   wins over a strong malicious family,
//! - a strong malicious family below that Layer C confidence is
//!   `KNOWN_VARIANT`,
//! - a strong benign family is `BENIGN_SIMILAR` and never a safety
//!   certificate,
//! - everything weaker stays `UNKNOWN`, with the calibrated uncertainty of
//!   the best available score.
//!
//! Whether the resulting decision may *block* is not decided here: that is
//! [`crate::manifest::Bundle::effective_mode`] plus the daemon policy.

use komainu_av_core::{Decision, ReasonCode, ReferenceLabel, Score};

use crate::classify::{classify, Classification};
use crate::evaluate::{linear_verdict, pair_verdict, LinearVerdict};
use crate::index::{ReferenceIndex, RetrievalOutcome, RetrievalParams};
use crate::manifest::EnforcementMode;
use crate::store_model::{store_features_for, StoreEvidence, StoreModel};
use crate::Payload;

/// Fallback thresholds used when the manifest policy carries none.
///
/// The export tooling writes `calibrated_high_conf: 0.8` and
/// `calibrated_review: 0.5`; these are the same values so a manifest without
/// a thresholds object behaves identically to a documented artefact.
pub const DEFAULT_HIGH_CONFIDENCE: f64 = 0.8;
/// Review threshold, also the fallback when the manifest omits it.
pub const DEFAULT_REVIEW: f64 = 0.5;
/// Fallback attribution threshold of Layer B (Phase 7, issue #18
/// note_1831): the calibrated Layer B probability at which a pair counts as
/// a confident same-family attribution for the diagnostics. Layer B's Platt
/// calibration is shallow (`cal_prob` ≈ 0.16–0.62), so the 0.8
/// high-confidence threshold is structurally unreachable for it.
pub const DEFAULT_LAYER_B_ATTRIBUTION: f64 = 0.35;

/// Thresholds read from the manifest policy block.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CalibratedThresholds {
    /// Layer C probability at which the direct model decides.
    pub high_confidence: f64,
    /// Lower bound at which a score still feeds the review path.
    pub review: f64,
    /// Layer B calibrated probability at which a pair counts as a confident
    /// same-family attribution (diagnostics and audit; the family verdict
    /// itself stays a consensus of the retained neighbours).
    pub layer_b_attribution: f64,
    /// Store meta-model probability at which it decides
    /// `DIRECT_SUSPICIOUS` (policy `store_high_conf`); `None` keeps the
    /// Layer C rule even when a store model is present.
    pub store_high_confidence: Option<f64>,
}

impl Default for CalibratedThresholds {
    fn default() -> Self {
        Self {
            high_confidence: DEFAULT_HIGH_CONFIDENCE,
            review: DEFAULT_REVIEW,
            layer_b_attribution: DEFAULT_LAYER_B_ATTRIBUTION,
            store_high_confidence: None,
        }
    }
}

impl CalibratedThresholds {
    /// Reads all thresholds from the manifest policy JSON object.
    ///
    /// A malformed or missing value falls back to the documented default
    /// rather than failing the scan; the manifest signature pins the policy
    /// block, so a bad threshold is a policy choice we surface, not a crash.
    #[must_use]
    pub fn from_policy_json(policy: &serde_json::Value) -> Self {
        let read = |key: &str, fallback: f64| {
            policy
                .get(key)
                .and_then(serde_json::Value::as_f64)
                .filter(|value| value.is_finite() && (0.0..=1.0).contains(value))
                .unwrap_or(fallback)
        };
        Self {
            high_confidence: read("calibrated_high_conf", DEFAULT_HIGH_CONFIDENCE),
            review: read("calibrated_review", DEFAULT_REVIEW),
            layer_b_attribution: read("layer_b_attribution", DEFAULT_LAYER_B_ATTRIBUTION),
            store_high_confidence: policy
                .get("store_high_conf")
                .and_then(serde_json::Value::as_f64)
                .filter(|value| value.is_finite() && (0.0..=1.0).contains(value)),
        }
    }
}

/// Per-stage scores of one pipeline run, kept next to the decision.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct StageScores {
    /// Layer C calibrated probability, when the direct model ran.
    pub direct: Option<LinearVerdict>,
    /// Best Layer B calibrated probability over malicious-labelled neighbors.
    pub pair_malicious: Option<f64>,
    /// Best Layer B calibrated probability over benign-labelled neighbors.
    pub pair_benign: Option<f64>,
    /// Number of retained malicious neighbours whose Layer B probability
    /// reached the attribution threshold `τ_B`.
    pub pair_attributed_malicious: usize,
    /// Number of retained neighbours that entered through a reserved
    /// gapped slot (Phase 7 admission), whatever their label.
    pub gapped_neighbors: usize,
    /// Store meta-model calibrated probability, when the bundle carries one
    /// and its threshold is set.
    pub store: Option<f64>,
    /// Calibrated logit behind [`Self::store`] (`platt_a · margin + platt_b`).
    pub store_logit: Option<f64>,
    /// Fused veto logit of the audit-only shadow model (research 70), when
    /// the bundle carries one and the store model ran. Never read by the
    /// decision rules.
    pub veto_logit: Option<f64>,
}

/// The reference snapshot a store meta model reads its evidence from (the
/// same records, index and evidence that produced the retrieval outcome).
#[derive(Clone, Copy)]
pub struct StoreContext<'a> {
    /// The verified meta model of the bundle.
    pub model: &'a StoreModel,
    /// Label statistics of the snapshot.
    pub evidence: &'a StoreEvidence,
    /// Layer A index of the snapshot.
    pub index: &'a ReferenceIndex,
    /// Snapshot records in index order (in-memory records or a layered
    /// store, see [`crate::index::ReferenceSource`]).
    pub records: &'a dyn crate::index::ReferenceSource,
    /// Retrieval parameters used for `outcome`.
    pub params: &'a RetrievalParams,
}

/// Everything one classified digest needs to carry.
#[derive(Debug, Clone, PartialEq)]
pub struct PipelineVerdict {
    /// The composed decision with its reason codes.
    pub classification: Classification,
    /// Stage scores, for audit and `policy show`.
    pub scores: StageScores,
    /// Effective mode of the bundle that produced the verdict.
    pub effective_mode: EnforcementMode,
    /// True when the bundle may drive blocking decisions.
    pub enforce_eligible: bool,
    /// True when the bundle policy declares a calibrated model.
    pub calibrated: bool,
}

/// True when a benign family clearly dominates the retrieval.
pub(crate) fn benign_dominant(outcome: &RetrievalOutcome) -> bool {
    matches!(
        family_verdict(outcome),
        Some(classification) if classification.decision == Decision::BenignSimilar
    )
}

/// The decision a strong family produces, if there is one.
fn strong_family(outcome: &RetrievalOutcome) -> Option<Classification> {
    family_verdict(outcome).filter(|classification| {
        matches!(
            classification.decision,
            Decision::KnownVariant | Decision::BenignSimilar
        )
    })
}

/// Classifies the family aggregates alone (no Layer C, no Layer B).
fn family_verdict(outcome: &RetrievalOutcome) -> Option<Classification> {
    if outcome.empty || outcome.conflict {
        return None;
    }
    let top = &outcome.families[0];
    if top.best < crate::defaults::DEFAULT_VARIANT_MIN {
        return None;
    }
    Some(match top.label {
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
        ReferenceLabel::Ambiguous => Classification {
            decision: Decision::Unknown,
            reason_codes: vec![ReasonCode::AmbiguousReferenceDominant],
            unknown_score: Some(Score::new(1.0).expect("1.0 is valid")),
        },
    })
}

/// Composes the three pipeline stages into one calibrated decision.
///
/// `outcome` is Stage 1 retrieval, `digest` is the query ssdeep digest and
/// `payload` the verified SYLM bundle payload.
///
/// # Errors
///
/// Returns [`crate::bundle::BundleError`] when a digest is not a strict
/// ssdeep digest; the caller must surface it as a degraded scan, never as a
/// silent allow.
pub fn compose(
    outcome: &RetrievalOutcome,
    digest: &str,
    payload: &Payload,
    thresholds: CalibratedThresholds,
    effective_mode: EnforcementMode,
) -> Result<PipelineVerdict, crate::bundle::BundleError> {
    compose_with_store(outcome, digest, payload, None, thresholds, effective_mode)
}

/// [`compose`] with the store-evidence meta model: when `store` is given and
/// the policy sets `store_high_conf`, the meta model's probability replaces
/// the Layer C probability in the `DIRECT_SUSPICIOUS` rule (same
/// eligibility: non-empty retrieval, no conflict, no dominant benign
/// family). Every other rule is unchanged.
///
/// # Errors
///
/// As [`compose`].
pub fn compose_with_store(
    outcome: &RetrievalOutcome,
    digest: &str,
    payload: &Payload,
    store: Option<StoreContext<'_>>,
    thresholds: CalibratedThresholds,
    effective_mode: EnforcementMode,
) -> Result<PipelineVerdict, crate::bundle::BundleError> {
    compose_with_store_veto(
        outcome,
        digest,
        payload,
        store,
        None,
        thresholds,
        effective_mode,
    )
}

/// [`compose_with_store`] plus the audit-only veto model (research 70):
/// when `veto` is given and the store model ran, its fused logit is
/// recorded in [`StageScores::veto_logit`]. The classification is exactly
/// the one of [`compose_with_store`]; the shadow score never changes it.
///
/// # Errors
///
/// As [`compose`].
pub fn compose_with_store_veto(
    outcome: &RetrievalOutcome,
    digest: &str,
    payload: &Payload,
    store: Option<StoreContext<'_>>,
    veto: Option<&crate::veto::VetoModel>,
    thresholds: CalibratedThresholds,
    effective_mode: EnforcementMode,
) -> Result<PipelineVerdict, crate::bundle::BundleError> {
    let mut scores = StageScores::default();

    // Layer C always answers first: it is one model pass over the digest
    // and, without a store model, the only source of DIRECT_SUSPICIOUS.
    let direct = linear_verdict(payload, digest)?;
    scores.direct = Some(direct);
    if let (Some(ctx), Some(_)) = (store, thresholds.store_high_confidence) {
        let query = crate::features_v2::parse_digest(digest)?;
        let features = store_features_for(
            ctx.model.schema(),
            ctx.evidence,
            ctx.index,
            ctx.records,
            &query,
            outcome,
            ctx.params,
            direct.logit,
        );
        let z = ctx.model.platt_a * ctx.model.margin(&features) + ctx.model.platt_b;
        scores.store = Some(1.0 / (1.0 + (-z).exp()));
        scores.store_logit = Some(z);
        if let Some(v) = veto.filter(|v| v.schema() == ctx.model.schema()) {
            scores.veto_logit = Some(v.fuse(z, v.logit(&features)));
        }
    }

    // Layer B reranks every retained neighbor that carries a label.
    // When `reference_id` is an opaque store identifier (e.g. `ref-001`)
    // rather than a raw digest string, skip pairwise scoring instead of
    // aborting the scan.
    let mut best_malicious: Option<f64> = None;
    let mut best_benign: Option<f64> = None;
    let mut attributed_malicious = 0usize;
    for hit in &outcome.neighbors {
        let Ok(verdict) = pair_verdict(payload, digest, &hit.reference_id) else {
            continue;
        };
        let probability = verdict.cal_prob;
        match hit.label {
            ReferenceLabel::Malicious => {
                best_malicious = keep_max(best_malicious, probability);
                if probability >= thresholds.layer_b_attribution {
                    attributed_malicious += 1;
                }
            }
            ReferenceLabel::Benign => {
                best_benign = keep_max(best_benign, probability);
            }
            ReferenceLabel::Ambiguous => {}
        }
    }
    scores.pair_malicious = best_malicious;
    scores.pair_benign = best_benign;
    scores.pair_attributed_malicious = attributed_malicious;
    scores.gapped_neighbors = outcome
        .neighbors
        .iter()
        .filter(|h| h.gapped_weight > 0)
        .count();

    // Ambiguity and conflict dominate every score (spec §5: a conflict is
    // never resolved by a strong-looking probability).
    let classification = classify(outcome);
    let classification = if outcome.conflict {
        classification
    } else {
        compose_from_scores(&classification, outcome, &scores, thresholds)
    };

    Ok(PipelineVerdict {
        classification,
        scores,
        effective_mode,
        enforce_eligible: effective_mode == EnforcementMode::Enforce,
        calibrated: true,
    })
}

impl std::fmt::Debug for StoreContext<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("StoreContext")
            .field("records", &self.records.slot_count())
            .finish_non_exhaustive()
    }
}

/// Keeps the larger of two optional probabilities.
fn keep_max(current: Option<f64>, candidate: f64) -> Option<f64> {
    Some(match current {
        Some(existing) => existing.max(candidate),
        None => candidate,
    })
}

/// Applies the Layer C / Layer B rules to a non-confident Stage 1 result.
/// Alarm of the audit-only shadow rule (research 70) for a fused veto
/// logit: a strong malicious family alarms as in the live rule, otherwise
/// the fused logit must reach `threshold_logit` on an eligible retrieval
/// (non-empty, no conflict, not benign dominated). Mirrors the research
/// harness: `kv | (eligible & fused >= τ)`.
#[must_use]
pub fn shadow_alarm(outcome: &RetrievalOutcome, fused_logit: f64, threshold_logit: f64) -> bool {
    let base = classify(outcome);
    let known_variant = if outcome.conflict || outcome.empty {
        base.decision == Decision::KnownVariant
    } else {
        strong_family(outcome).is_some_and(|c| c.decision == Decision::KnownVariant)
    };
    let eligible = !outcome.conflict && !outcome.empty && !benign_dominant(outcome);
    known_variant || (eligible && fused_logit >= threshold_logit)
}

fn compose_from_scores(
    base: &Classification,
    outcome: &RetrievalOutcome,
    scores: &StageScores,
    thresholds: CalibratedThresholds,
) -> Classification {
    let direct = scores.direct.map_or(0.0, |verdict| verdict.cal_prob);
    let pair_malicious = scores.pair_malicious.unwrap_or(0.0);
    let direct_suspicious = || Classification {
        decision: Decision::DirectSuspicious,
        reason_codes: vec![ReasonCode::DirectScoreAboveThreshold],
        unknown_score: None,
    };

    // No usable direct evidence and no family: UNKNOWN by definition.
    if outcome.empty {
        return base.clone();
    }

    // A strong benign family may not be overridden by Layer C: benign
    // evidence is allowed to stand, a benign label is never a safety
    // certificate and the direct model may still be recorded for review.
    //
    // Direct evidence is evaluated BEFORE the strong-family rule: a
    // high-confidence Layer C score reports DIRECT_SUSPICIOUS even when a
    // strong malicious family points elsewhere, because misattributing such
    // queries to KNOWN_VARIANT measurably degraded family attribution
    // (KnownVariant FFAR 0.75 -> 0.85 on kfg_1500, issue #12 note_1682).
    //
    // With a store meta model (research S4) its probability and threshold
    // decide whether the query alarms at all; the label keeps the family
    // attribution: a strong malicious family stays KNOWN_VARIANT unless
    // Layer C alone is high-confidence (the rule above, kept for FFAR).
    // The alarm set is exactly "meta >= τ and eligible, or strong family".
    match (scores.store, thresholds.store_high_confidence) {
        (Some(p), Some(t)) => {
            if p >= t && !benign_dominant(outcome) {
                let strong_malicious =
                    strong_family(outcome).is_some_and(|c| c.decision == Decision::KnownVariant);
                if direct >= thresholds.high_confidence || !strong_malicious {
                    return direct_suspicious();
                }
            }
        }
        _ => {
            if direct >= thresholds.high_confidence && !benign_dominant(outcome) {
                return direct_suspicious();
            }
        }
    }

    if let Some(classification) = strong_family(outcome) {
        return classification;
    }

    // Weak evidence stays UNKNOWN; the calibrated uncertainty of the best
    // score is reported instead of an invented certainty.
    let uncertainty = 1.0 - direct.max(pair_malicious).clamp(0.0, 1.0);
    Classification {
        decision: Decision::Unknown,
        reason_codes: if direct >= thresholds.review || pair_malicious >= thresholds.review {
            vec![ReasonCode::DirectScoreAboveThreshold]
        } else {
            base.reason_codes.clone()
        },
        unknown_score: Score::new(uncertainty).ok(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::index::{FamilyAggregate, RetrievalOutcome};

    fn base_unknown() -> Classification {
        Classification {
            decision: Decision::Unknown,
            reason_codes: vec![],
            unknown_score: None,
        }
    }

    fn outcome_with_family(label: ReferenceLabel, best: u8) -> RetrievalOutcome {
        RetrievalOutcome {
            neighbors: vec![],
            families: vec![FamilyAggregate {
                family_or_project: "test-family".to_string(),
                label,
                total: u64::from(best),
                neighbor_count: 1,
                best,
            }],
            empty: false,
            conflict: false,
        }
    }

    fn scores_with_direct(cal_prob: f64) -> StageScores {
        StageScores {
            direct: Some(LinearVerdict {
                logit: 0.0,
                raw_prob: cal_prob,
                cal_prob,
            }),
            pair_malicious: None,
            pair_benign: None,
            ..StageScores::default()
        }
    }

    /// Regression test for issue #14: a high-confidence Layer C score must
    /// win over a strong malicious family (KnownVariant FFAR regressed
    /// 0.75 -> 0.85 on kfg_1500 when the order was flipped, #12 note_1682).
    #[test]
    fn high_confidence_direct_beats_strong_malicious_family() {
        let outcome = outcome_with_family(ReferenceLabel::Malicious, 90);
        let scores = scores_with_direct(0.9);
        let classification = compose_from_scores(
            &base_unknown(),
            &outcome,
            &scores,
            CalibratedThresholds::default(),
        );
        assert_eq!(classification.decision, Decision::DirectSuspicious);
        assert_eq!(
            classification.reason_codes,
            vec![ReasonCode::DirectScoreAboveThreshold]
        );
    }

    /// The boundary itself: `direct == high_confidence` already decides.
    #[test]
    fn direct_at_threshold_still_beats_strong_malicious_family() {
        let outcome = outcome_with_family(ReferenceLabel::Malicious, 85);
        let scores = scores_with_direct(DEFAULT_HIGH_CONFIDENCE);
        let classification = compose_from_scores(
            &base_unknown(),
            &outcome,
            &scores,
            CalibratedThresholds::default(),
        );
        assert_eq!(classification.decision, Decision::DirectSuspicious);
    }

    /// A dominant benign family still holds: the direct score is recorded,
    /// never turned into a malicious label.
    #[test]
    fn benign_dominant_family_stays_benign_similar() {
        let outcome = outcome_with_family(ReferenceLabel::Benign, 95);
        let scores = scores_with_direct(0.95);
        let classification = compose_from_scores(
            &base_unknown(),
            &outcome,
            &scores,
            CalibratedThresholds::default(),
        );
        assert_eq!(classification.decision, Decision::BenignSimilar);
        assert_eq!(
            classification.reason_codes,
            vec![ReasonCode::BenignNeighborDominant]
        );
    }

    fn store_thresholds() -> CalibratedThresholds {
        CalibratedThresholds {
            store_high_confidence: Some(0.6),
            ..CalibratedThresholds::default()
        }
    }

    fn scores_with_store(c: f64, store: f64) -> StageScores {
        StageScores {
            store: Some(store),
            ..scores_with_direct(c)
        }
    }

    /// The store meta model alarms where Layer C stays below its threshold.
    #[test]
    fn store_model_decides_direct_without_family() {
        let outcome = outcome_with_family(
            ReferenceLabel::Malicious,
            crate::defaults::DEFAULT_VARIANT_MIN - 30,
        );
        let c = compose_from_scores(
            &base_unknown(),
            &outcome,
            &scores_with_store(0.3, 0.7),
            store_thresholds(),
        );
        assert_eq!(c.decision, Decision::DirectSuspicious);
        let c = compose_from_scores(
            &base_unknown(),
            &outcome,
            &scores_with_store(0.3, 0.5),
            store_thresholds(),
        );
        assert_eq!(c.decision, Decision::Unknown);
    }

    /// With a store model, Layer C alone no longer alarms ...
    #[test]
    fn store_model_replaces_layer_c_rule() {
        let outcome = outcome_with_family(
            ReferenceLabel::Malicious,
            crate::defaults::DEFAULT_VARIANT_MIN - 30,
        );
        let c = compose_from_scores(
            &base_unknown(),
            &outcome,
            &scores_with_store(0.95, 0.2),
            store_thresholds(),
        );
        assert_eq!(c.decision, Decision::Unknown);
        // ... and without a store threshold the Layer C rule stays.
        let c = compose_from_scores(
            &base_unknown(),
            &outcome,
            &scores_with_store(0.95, 0.2),
            CalibratedThresholds::default(),
        );
        assert_eq!(c.decision, Decision::DirectSuspicious);
    }

    /// A strong malicious family keeps its attribution unless Layer C is
    /// high-confidence; a dominant benign family is never overridden.
    #[test]
    fn store_model_keeps_family_labels() {
        let strong = outcome_with_family(ReferenceLabel::Malicious, 95);
        let c = compose_from_scores(
            &base_unknown(),
            &strong,
            &scores_with_store(0.3, 0.9),
            store_thresholds(),
        );
        assert_eq!(c.decision, Decision::KnownVariant);
        let c = compose_from_scores(
            &base_unknown(),
            &strong,
            &scores_with_store(0.9, 0.9),
            store_thresholds(),
        );
        assert_eq!(c.decision, Decision::DirectSuspicious);
        let benign = outcome_with_family(ReferenceLabel::Benign, 95);
        let c = compose_from_scores(
            &base_unknown(),
            &benign,
            &scores_with_store(0.9, 0.99),
            store_thresholds(),
        );
        assert_eq!(c.decision, Decision::BenignSimilar);
    }

    /// A weak malicious family does not change the direct path.
    #[test]
    fn weak_family_with_high_direct_stays_direct_suspicious() {
        let outcome = outcome_with_family(
            ReferenceLabel::Malicious,
            crate::defaults::DEFAULT_VARIANT_MIN - 1,
        );
        let scores = scores_with_direct(0.9);
        let classification = compose_from_scores(
            &base_unknown(),
            &outcome,
            &scores,
            CalibratedThresholds::default(),
        );
        assert_eq!(classification.decision, Decision::DirectSuspicious);
    }

    /// Below the high-confidence threshold a strong malicious family is
    /// still reported as a known variant.
    #[test]
    fn low_direct_with_strong_malicious_family_is_known_variant() {
        let outcome = outcome_with_family(ReferenceLabel::Malicious, 90);
        let scores = scores_with_direct(0.4);
        let classification = compose_from_scores(
            &base_unknown(),
            &outcome,
            &scores,
            CalibratedThresholds::default(),
        );
        assert_eq!(classification.decision, Decision::KnownVariant);
    }
}
