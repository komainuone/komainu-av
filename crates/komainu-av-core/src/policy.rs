//! Policy contracts: evidence in, response action out (spec §5).
//!
//! The ML decision is never a response command. The pipeline produces
//! [`ScanEvidence`]; a [`Policy`] implementation turns it into a
//! [`PolicyDecision`] containing a [`PolicyAction`] and reason codes.
//! [`BalancedPolicy`] is the reference implementation of the *Balanced*
//! columns of the decision table in spec §5.

use std::fmt;
use std::str::FromStr;

use serde::{Deserialize, Serialize};

use crate::decision::Decision;
use crate::reason::ReasonCode;
use crate::score::Score;

/// What the protection layer does with an execution attempt.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum PolicyAction {
    /// Allow execution, nothing recorded beyond the audit trail.
    Allow,
    /// Allow execution and write an audit record (hypothetical block in
    /// `audit` mode, quiet audit for `UNKNOWN`).
    AllowAudit,
    /// Block execution because a calibrated malware verdict says so.
    Block,
    /// Policy denies an object class (e.g. unknown exec objects under
    /// high security); not a malware claim.
    Deny,
    /// Hold the object for a human decision; execution does not proceed
    /// until the review is done.
    Review,
}

impl PolicyAction {
    /// All actions in a stable order.
    pub const ALL: [PolicyAction; 5] = [
        PolicyAction::Allow,
        PolicyAction::AllowAudit,
        PolicyAction::Block,
        PolicyAction::Deny,
        PolicyAction::Review,
    ];

    /// Stable wire representation, e.g. `"ALLOW_AUDIT"`.
    pub fn as_str(self) -> &'static str {
        match self {
            PolicyAction::Allow => "ALLOW",
            PolicyAction::AllowAudit => "ALLOW_AUDIT",
            PolicyAction::Block => "BLOCK",
            PolicyAction::Deny => "DENY",
            PolicyAction::Review => "REVIEW",
        }
    }

    /// True when execution may proceed.
    pub fn allows_execution(self) -> bool {
        matches!(self, PolicyAction::Allow | PolicyAction::AllowAudit)
    }
}

impl fmt::Display for PolicyAction {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for PolicyAction {
    type Err = UnknownPolicyAction;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        PolicyAction::ALL
            .iter()
            .copied()
            .find(|action| action.as_str() == s)
            .ok_or_else(|| UnknownPolicyAction(s.to_owned()))
    }
}

/// A policy action string was not one of the known actions.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("unknown policy action: {0}")]
pub struct UnknownPolicyAction(pub String);

/// Protection mode (spec §5): default is `audit`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ProtectionMode {
    /// Observe and record only; never block on ML output.
    #[default]
    Audit,
    /// Block on calibrated verdicts; requires a calibrated model manifest.
    Enforce,
}

impl ProtectionMode {
    /// Stable wire representation: `"audit"` / `"enforce"`.
    pub fn as_str(self) -> &'static str {
        match self {
            ProtectionMode::Audit => "audit",
            ProtectionMode::Enforce => "enforce",
        }
    }

    /// True only in `enforce` mode with a calibrated model manifest.
    ///
    /// Spec §5: ML blocking may be enabled only with a trusted calibrated
    /// model; an uncalibrated development model stays audit-only even when
    /// the mode is `enforce`.
    pub fn ml_blocking_permitted(self, model_calibrated: bool) -> bool {
        matches!(self, ProtectionMode::Enforce) && model_calibrated
    }
}

impl fmt::Display for ProtectionMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for ProtectionMode {
    type Err = UnknownProtectionMode;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "audit" => Ok(ProtectionMode::Audit),
            "enforce" => Ok(ProtectionMode::Enforce),
            other => Err(UnknownProtectionMode(other.to_owned())),
        }
    }
}

/// A protection mode string was neither `audit` nor `enforce`.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("unknown protection mode: {0}")]
pub struct UnknownProtectionMode(pub String);

/// Label of a stored reference (spec §8).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ReferenceLabel {
    /// Reference comes from a malware family.
    Malicious,
    /// Reference comes from a benign project or package line.
    Benign,
    /// Label could not be decided; must not be treated as benign.
    Ambiguous,
}

impl ReferenceLabel {
    /// Stable wire representation.
    pub fn as_str(self) -> &'static str {
        match self {
            ReferenceLabel::Malicious => "malicious",
            ReferenceLabel::Benign => "benign",
            ReferenceLabel::Ambiguous => "ambiguous",
        }
    }
}

impl fmt::Display for ReferenceLabel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for ReferenceLabel {
    type Err = UnknownReferenceLabel;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "malicious" => Ok(ReferenceLabel::Malicious),
            "benign" => Ok(ReferenceLabel::Benign),
            "ambiguous" => Ok(ReferenceLabel::Ambiguous),
            other => Err(UnknownReferenceLabel(other.to_owned())),
        }
    }
}

/// A reference label string was not recognized.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("unknown reference label: {0}")]
pub struct UnknownReferenceLabel(pub String);

/// One reference neighbor attached to evidence (spec §6, §8).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Neighbor {
    /// Identifier of the stored reference.
    pub reference_id: String,
    /// Malware family or benign project the reference belongs to.
    pub family_or_project: String,
    /// Label of the reference.
    pub label: ReferenceLabel,
    /// Official `fuzzy_compare` similarity to the scanned digest, `0.0..=1.0`.
    pub similarity: Score,
}

/// Structured evidence handed to a policy (spec §5).
///
/// The evidence is what the pipeline actually measured; it deliberately
/// carries no path, size, hash or other forbidden feature (spec §6).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ScanEvidence {
    /// Calibrated pipeline decision.
    pub decision: Decision,
    /// Direct model probability, when the direct model ran.
    pub direct_malicious_probability: Option<Score>,
    /// Uncertainty score, when the pipeline computed one.
    pub unknown_score: Option<Score>,
    /// Reference neighbors that shaped the decision.
    pub neighbors: Vec<Neighbor>,
    /// True when any pipeline stage reported a degraded condition.
    pub degraded: bool,
    /// Reason codes describing the evidence itself.
    pub reason_codes: Vec<ReasonCode>,
    /// Verdict of an audit-only shadow model, recorded next to the live
    /// decision for evaluation. No policy reads it. Absent without a
    /// shadow model and in records written before this field existed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub shadow: Option<ShadowVerdict>,
}

/// Verdict of an audit-only shadow model (research 70: veto fusion of the
/// store meta model with a second model). It never drives a response: the
/// policy decides from the live evidence only.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ShadowVerdict {
    /// Identifier of the shadow model (`[A-Za-z0-9._-]`, 1–64 chars).
    pub model_id: String,
    /// Calibrated probability of the fused score.
    pub score: Score,
    /// Whether the shadow rule would alarm on this digest.
    pub alarm: bool,
}

/// Outcome of applying a policy to evidence.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PolicyDecision {
    /// Action for the execution attempt.
    pub action: PolicyAction,
    /// Why this action was taken; includes the evidence reason codes.
    pub reason_codes: Vec<ReasonCode>,
}

/// Turns scan evidence into a response action (spec §5).
pub trait Policy: Send + Sync {
    /// Decides the response action for `evidence`.
    fn decide(&self, evidence: &ScanEvidence) -> PolicyDecision;
}

/// Reference implementation of the *Balanced* policy columns (spec §5).
///
/// The *High-security* column is intentionally not implemented here; it will
/// arrive with the profiled policy work in a later phase.
///
/// Rules:
///
/// - degraded evidence never silently allows: both modes hold the object for
///   review ([`PolicyAction::Review`] with
///   [`ReasonCode::PolicyFailSafeReview`]),
/// - `audit` never blocks; `enforce` blocks on `KNOWN_VARIANT` only with a
///   calibrated model, otherwise it falls back to audit behaviour and records
///   [`ReasonCode::ModelNotCalibrated`],
/// - `DIRECT_SUSPICIOUS` in `enforce` defaults to review; blocking requires a
///   separately approved direct gate, which no profile provides yet.
pub struct BalancedPolicy {
    mode: ProtectionMode,
    model_calibrated: bool,
}

impl BalancedPolicy {
    /// Creates the policy for `mode`; `model_calibrated` mirrors the
    /// calibration state of the active model manifest.
    pub fn new(mode: ProtectionMode, model_calibrated: bool) -> Self {
        Self {
            mode,
            model_calibrated,
        }
    }

    /// Configured protection mode.
    pub fn mode(&self) -> ProtectionMode {
        self.mode
    }
}

impl Policy for BalancedPolicy {
    fn decide(&self, evidence: &ScanEvidence) -> PolicyDecision {
        let mut reason_codes = evidence.reason_codes.clone();

        if evidence.degraded {
            // Spec §5, error row: explicit error policy, never a silent "all
            // clear". Review keeps the object out of execution until a human
            // or a healthy pipeline decides.
            reason_codes.push(ReasonCode::PolicyFailSafeReview);
            return PolicyDecision {
                action: PolicyAction::Review,
                reason_codes,
            };
        }

        let calibrated = self.mode.ml_blocking_permitted(self.model_calibrated);
        if matches!(self.mode, ProtectionMode::Enforce) && !calibrated {
            reason_codes.push(ReasonCode::ModelNotCalibrated);
        }

        let action = match evidence.decision {
            Decision::KnownVariant => {
                reason_codes.push(ReasonCode::KnownFamilyMatch);
                if calibrated {
                    if matches!(self.mode, ProtectionMode::Enforce) {
                        reason_codes.push(ReasonCode::PolicyEnforceGate);
                    }
                    PolicyAction::Block
                } else {
                    // Audit behaviour: allow and record a hypothetical block.
                    reason_codes.push(ReasonCode::PolicyAuditMode);
                    PolicyAction::AllowAudit
                }
            }
            Decision::DirectSuspicious => {
                reason_codes.push(ReasonCode::DirectScoreAboveThreshold);
                match self.mode {
                    ProtectionMode::Audit => {
                        reason_codes.push(ReasonCode::PolicyAuditMode);
                        PolicyAction::AllowAudit
                    }
                    ProtectionMode::Enforce => PolicyAction::Review,
                }
            }
            Decision::BenignSimilar => {
                reason_codes.push(ReasonCode::BenignNeighborDominant);
                match self.mode {
                    ProtectionMode::Audit => {
                        reason_codes.push(ReasonCode::PolicyAuditMode);
                        PolicyAction::AllowAudit
                    }
                    ProtectionMode::Enforce => PolicyAction::Allow,
                }
            }
            Decision::Unknown => {
                // Allow in both modes, with a quiet audit record (spec §5).
                reason_codes.push(ReasonCode::PolicyAuditMode);
                PolicyAction::AllowAudit
            }
            Decision::Abstain => match self.mode {
                ProtectionMode::Audit => {
                    reason_codes.push(ReasonCode::PolicyAuditMode);
                    PolicyAction::AllowAudit
                }
                ProtectionMode::Enforce => PolicyAction::Review,
            },
        };

        PolicyDecision {
            action,
            reason_codes,
        }
    }
}

/// Fail-closed policy for the *High-security* column of spec §5.
///
/// High security only makes sense with a working pipeline: degraded
/// evidence and pipeline errors hold or deny the object, unknown exec
/// objects are denied until approved, and even a benign verdict may be sent
/// to review. There is no `audit` variant: this profile exists to block, so
/// enabling it is an explicit operator decision recorded in the audit log.
///
/// Rules (spec §5, high-security column):
///
/// - `KNOWN_VARIANT` — [`PolicyAction::Block`] (with a calibrated model,
///   same gate as enforce),
/// - `DIRECT_SUSPICIOUS` — [`PolicyAction::Review`] (temporary deny or
///   review per policy; review is chosen so a human can release it),
/// - `BENIGN_SIMILAR` — [`PolicyAction::Allow`] with an audit record; not a
///   safety certificate,
/// - `UNKNOWN` — [`PolicyAction::Deny`] for unapproved new exec objects,
/// - `ABSTAIN`/conflict — [`PolicyAction::Deny`]/review; deny chosen,
/// - degraded/error — [`PolicyAction::Deny`] after the recovery path was
///   exercised (fail-closed), recorded with
///   [`ReasonCode::PolicyFailSafeReview`].
pub struct HighSecurityPolicy {
    model_calibrated: bool,
}

impl HighSecurityPolicy {
    /// Creates the policy; `model_calibrated` mirrors the active model
    /// manifest. An uncalibrated model never blocks on ML output.
    pub fn new(model_calibrated: bool) -> Self {
        Self { model_calibrated }
    }
}

impl Policy for HighSecurityPolicy {
    fn decide(&self, evidence: &ScanEvidence) -> PolicyDecision {
        let mut reason_codes = evidence.reason_codes.clone();

        if evidence.degraded {
            // Fail-closed for unknown objects (spec §5, error row). Deny is
            // a policy denial, not a malware claim; the reason codes carry
            // the degradation so the audit trail shows why.
            reason_codes.push(ReasonCode::PolicyFailSafeReview);
            return PolicyDecision {
                action: PolicyAction::Deny,
                reason_codes,
            };
        }

        let action = match evidence.decision {
            Decision::KnownVariant => {
                reason_codes.push(ReasonCode::KnownFamilyMatch);
                if self.model_calibrated {
                    reason_codes.push(ReasonCode::PolicyEnforceGate);
                    PolicyAction::Block
                } else {
                    reason_codes.push(ReasonCode::ModelNotCalibrated);
                    PolicyAction::Review
                }
            }
            Decision::DirectSuspicious => {
                reason_codes.push(ReasonCode::DirectScoreAboveThreshold);
                PolicyAction::Review
            }
            Decision::BenignSimilar => {
                reason_codes.push(ReasonCode::BenignNeighborDominant);
                PolicyAction::AllowAudit
            }
            Decision::Unknown => {
                reason_codes.push(ReasonCode::NoSimilarReference);
                PolicyAction::Deny
            }
            Decision::Abstain => {
                reason_codes.push(ReasonCode::ModelAbstain);
                PolicyAction::Deny
            }
        };

        PolicyDecision {
            action,
            reason_codes,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn evidence(decision: Decision) -> ScanEvidence {
        ScanEvidence {
            shadow: None,
            decision,
            direct_malicious_probability: None,
            unknown_score: Some(Score::new(0.91).expect("valid score")),
            neighbors: Vec::new(),
            degraded: false,
            reason_codes: Vec::new(),
        }
    }

    fn action_of(policy: &dyn Policy, decision: Decision) -> PolicyAction {
        policy.decide(&evidence(decision)).action
    }

    #[test]
    fn audit_mode_never_blocks() {
        let policy = BalancedPolicy::new(ProtectionMode::Audit, true);
        for decision in Decision::ALL {
            let action = action_of(&policy, decision);
            assert!(
                action.allows_execution(),
                "audit must allow {decision}, got {action}"
            );
        }
    }

    #[test]
    fn enforce_with_calibrated_model_follows_spec_table() {
        let policy = BalancedPolicy::new(ProtectionMode::Enforce, true);
        assert_eq!(
            action_of(&policy, Decision::KnownVariant),
            PolicyAction::Block
        );
        assert_eq!(
            action_of(&policy, Decision::DirectSuspicious),
            PolicyAction::Review
        );
        assert_eq!(
            action_of(&policy, Decision::BenignSimilar),
            PolicyAction::Allow
        );
        assert_eq!(
            action_of(&policy, Decision::Unknown),
            PolicyAction::AllowAudit
        );
        assert_eq!(action_of(&policy, Decision::Abstain), PolicyAction::Review);
    }

    #[test]
    fn enforce_with_uncalibrated_model_never_blocks() {
        // ML blocking needs a calibrated model (spec §5). Uncalibrated
        // enforce still allows Review holds — a fail-safe pause, not an ML
        // block — for DIRECT_SUSPICIOUS and ABSTAIN.
        let policy = BalancedPolicy::new(ProtectionMode::Enforce, false);
        for decision in Decision::ALL {
            let outcome = policy.decide(&evidence(decision));
            assert!(
                !matches!(outcome.action, PolicyAction::Block | PolicyAction::Deny),
                "uncalibrated enforce must not block on {decision}, got {}",
                outcome.action
            );
            assert!(outcome
                .reason_codes
                .contains(&ReasonCode::ModelNotCalibrated));
        }
    }

    #[test]
    fn degraded_evidence_is_held_for_review_in_both_modes() {
        for mode in [ProtectionMode::Audit, ProtectionMode::Enforce] {
            let policy = BalancedPolicy::new(mode, true);
            let mut degraded = evidence(Decision::BenignSimilar);
            degraded.degraded = true;
            let outcome = policy.decide(&degraded);
            assert_eq!(outcome.action, PolicyAction::Review);
            assert!(outcome
                .reason_codes
                .contains(&ReasonCode::PolicyFailSafeReview));
        }
    }

    #[test]
    fn decision_reason_codes_are_carried_into_outcome() {
        let policy = BalancedPolicy::new(ProtectionMode::Audit, true);
        let mut with_codes = evidence(Decision::KnownVariant);
        with_codes.reason_codes.push(ReasonCode::KnownFamilyMatch);
        let outcome = policy.decide(&with_codes);
        assert!(outcome.reason_codes.contains(&ReasonCode::KnownFamilyMatch));
        assert_eq!(outcome.action, PolicyAction::AllowAudit);
    }

    #[test]
    fn ml_blocking_gate_matrix() {
        assert!(!ProtectionMode::Audit.ml_blocking_permitted(true));
        assert!(!ProtectionMode::Audit.ml_blocking_permitted(false));
        assert!(ProtectionMode::Enforce.ml_blocking_permitted(true));
        assert!(!ProtectionMode::Enforce.ml_blocking_permitted(false));
    }

    #[test]
    fn high_security_is_fail_closed() {
        let policy = HighSecurityPolicy::new(true);
        // KNOWN_VARIANT blocks; everything unknown or conflicting denies or
        // holds for review; benign allows with an audit record.
        assert_eq!(
            action_of(&policy, Decision::KnownVariant),
            PolicyAction::Block
        );
        assert_eq!(
            action_of(&policy, Decision::DirectSuspicious),
            PolicyAction::Review
        );
        assert_eq!(
            action_of(&policy, Decision::BenignSimilar),
            PolicyAction::AllowAudit
        );
        assert_eq!(action_of(&policy, Decision::Unknown), PolicyAction::Deny);
        assert_eq!(action_of(&policy, Decision::Abstain), PolicyAction::Deny);

        // Degraded evidence denies instead of silently allowing.
        let mut degraded = evidence(Decision::BenignSimilar);
        degraded.degraded = true;
        let outcome = policy.decide(&degraded);
        assert_eq!(outcome.action, PolicyAction::Deny);
        assert!(outcome
            .reason_codes
            .contains(&ReasonCode::PolicyFailSafeReview));
    }

    #[test]
    fn high_security_never_blocks_on_uncalibrated_model() {
        let policy = HighSecurityPolicy::new(false);
        let outcome = policy.decide(&evidence(Decision::KnownVariant));
        assert_eq!(outcome.action, PolicyAction::Review);
        assert!(outcome
            .reason_codes
            .contains(&ReasonCode::ModelNotCalibrated));
    }

    #[test]
    fn wire_names_roundtrip() {
        for action in PolicyAction::ALL {
            assert_eq!(action.as_str().parse::<PolicyAction>(), Ok(action));
        }
        assert_eq!("audit".parse::<ProtectionMode>(), Ok(ProtectionMode::Audit));
        assert_eq!(
            "enforce".parse::<ProtectionMode>(),
            Ok(ProtectionMode::Enforce)
        );
        assert!("loud".parse::<ProtectionMode>().is_err());
        assert_eq!(
            "malicious".parse::<ReferenceLabel>(),
            Ok(ReferenceLabel::Malicious)
        );
        assert!("unknown".parse::<ReferenceLabel>().is_err());
    }

    #[test]
    fn audit_mode_is_the_default() {
        assert_eq!(ProtectionMode::default(), ProtectionMode::Audit);
    }
}
