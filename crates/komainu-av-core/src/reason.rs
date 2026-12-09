//! Reason codes: stable, machine-readable explanations attached to verdicts.

use std::fmt;
use std::str::FromStr;

use serde::{Deserialize, Serialize};

/// Stable reason codes carried in `reason_codes` arrays (spec §10).
///
/// Reason codes explain a verdict or policy action to CLI, UI and audit log.
/// They never change meaning; new codes may be added with a schema version
/// bump.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum ReasonCode {
    /// Retrieval found no similar reference; a legitimate outcome (spec §6).
    NoSimilarReference,
    /// Aggregated neighbors match a known malware family.
    KnownFamilyMatch,
    /// Direct model probability crossed its calibrated threshold.
    DirectScoreAboveThreshold,
    /// Benign references dominate the neighborhood.
    BenignNeighborDominant,
    /// Neighbors conflict between malware and benign labels.
    NeighborLabelConflict,
    /// The dominant neighbors carry ambiguous labels; treated as
    /// not-decidable, never as benign.
    AmbiguousReferenceDominant,
    /// The model explicitly abstained due to conflicting or weak evidence.
    ModelAbstain,
    /// The active model lacks calibration; ML blocking is not permitted.
    ModelNotCalibrated,
    /// The active model or model manifest is invalid.
    ModelInvalid,
    /// The scanner worker is unreachable or crashed.
    WorkerUnavailable,
    /// The scanner worker exceeded its deadline.
    WorkerDeadlineExceeded,
    /// The reference index/epoch is unavailable for inference.
    ReferenceIndexUnavailable,
    /// File metadata changed between checks during the snapshot.
    SnapshotInconsistent,
    /// The object exceeds the snapshot size cap; no verdict was computed.
    SnapshotTooLarge,
    /// The verdict was served from the content cache.
    CacheHit,
    /// Action shaped by `audit` protection mode.
    PolicyAuditMode,
    /// Action shaped by an approved `enforce` gate.
    PolicyEnforceGate,
    /// Policy chose review because the evidence arrived degraded.
    PolicyFailSafeReview,
}

impl ReasonCode {
    /// All reason codes defined by this schema version.
    pub const ALL: [ReasonCode; 18] = [
        ReasonCode::NoSimilarReference,
        ReasonCode::KnownFamilyMatch,
        ReasonCode::DirectScoreAboveThreshold,
        ReasonCode::BenignNeighborDominant,
        ReasonCode::NeighborLabelConflict,
        ReasonCode::AmbiguousReferenceDominant,
        ReasonCode::ModelAbstain,
        ReasonCode::ModelNotCalibrated,
        ReasonCode::ModelInvalid,
        ReasonCode::WorkerUnavailable,
        ReasonCode::WorkerDeadlineExceeded,
        ReasonCode::ReferenceIndexUnavailable,
        ReasonCode::SnapshotInconsistent,
        ReasonCode::SnapshotTooLarge,
        ReasonCode::CacheHit,
        ReasonCode::PolicyAuditMode,
        ReasonCode::PolicyEnforceGate,
        ReasonCode::PolicyFailSafeReview,
    ];

    /// Stable wire representation, e.g. `"NO_SIMILAR_REFERENCE"`.
    pub fn as_str(self) -> &'static str {
        match self {
            ReasonCode::NoSimilarReference => "NO_SIMILAR_REFERENCE",
            ReasonCode::KnownFamilyMatch => "KNOWN_FAMILY_MATCH",
            ReasonCode::DirectScoreAboveThreshold => "DIRECT_SCORE_ABOVE_THRESHOLD",
            ReasonCode::BenignNeighborDominant => "BENIGN_NEIGHBOR_DOMINANT",
            ReasonCode::NeighborLabelConflict => "NEIGHBOR_LABEL_CONFLICT",
            ReasonCode::AmbiguousReferenceDominant => "AMBIGUOUS_REFERENCE_DOMINANT",
            ReasonCode::ModelAbstain => "MODEL_ABSTAIN",
            ReasonCode::ModelNotCalibrated => "MODEL_NOT_CALIBRATED",
            ReasonCode::ModelInvalid => "MODEL_INVALID",
            ReasonCode::WorkerUnavailable => "WORKER_UNAVAILABLE",
            ReasonCode::WorkerDeadlineExceeded => "WORKER_DEADLINE_EXCEEDED",
            ReasonCode::ReferenceIndexUnavailable => "REFERENCE_INDEX_UNAVAILABLE",
            ReasonCode::SnapshotInconsistent => "SNAPSHOT_INCONSISTENT",
            ReasonCode::SnapshotTooLarge => "SNAPSHOT_TOO_LARGE",
            ReasonCode::CacheHit => "CACHE_HIT",
            ReasonCode::PolicyAuditMode => "POLICY_AUDIT_MODE",
            ReasonCode::PolicyEnforceGate => "POLICY_ENFORCE_GATE",
            ReasonCode::PolicyFailSafeReview => "POLICY_FAIL_SAFE_REVIEW",
        }
    }

    /// True when this code describes a degraded pipeline; a verdict with
    /// `degraded = true` must carry at least one such code.
    pub fn is_degraded(self) -> bool {
        matches!(
            self,
            ReasonCode::ModelInvalid
                | ReasonCode::WorkerUnavailable
                | ReasonCode::WorkerDeadlineExceeded
                | ReasonCode::ReferenceIndexUnavailable
                | ReasonCode::SnapshotInconsistent
                | ReasonCode::SnapshotTooLarge
        )
    }
}

impl fmt::Display for ReasonCode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for ReasonCode {
    type Err = UnknownReasonCode;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        ReasonCode::ALL
            .iter()
            .copied()
            .find(|code| code.as_str() == s)
            .ok_or_else(|| UnknownReasonCode(s.to_owned()))
    }
}

/// A reason code string is not part of this schema version.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("unknown reason code: {0}")]
pub struct UnknownReasonCode(pub String);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wire_names_roundtrip() {
        for code in ReasonCode::ALL {
            assert_eq!(code.as_str().parse::<ReasonCode>(), Ok(code));
            let json = serde_json::to_string(&code).expect("serialize code");
            assert_eq!(json, format!("\"{code}\""));
        }
    }

    #[test]
    fn rejects_unknown_code() {
        assert!("BECAUSE_I_SAY_SO".parse::<ReasonCode>().is_err());
    }

    #[test]
    fn degraded_set_is_explicit() {
        let degraded: Vec<ReasonCode> = ReasonCode::ALL
            .iter()
            .copied()
            .filter(|code| code.is_degraded())
            .collect();
        assert_eq!(
            degraded,
            vec![
                ReasonCode::ModelInvalid,
                ReasonCode::WorkerUnavailable,
                ReasonCode::WorkerDeadlineExceeded,
                ReasonCode::ReferenceIndexUnavailable,
                ReasonCode::SnapshotInconsistent,
                ReasonCode::SnapshotTooLarge,
            ]
        );
        // An uncalibrated development model is an expected audit-mode state,
        // not a pipeline degradation.
        assert!(!ReasonCode::ModelNotCalibrated.is_degraded());
    }
}
