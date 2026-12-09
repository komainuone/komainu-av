//! User-visible protection state and its state machine (spec §3).
//!
//! The three states are:
//!
//! - [`ProtectionState::Protected`] — fanotify sensor active, scanner worker
//!   healthy, model and references valid, no pending threat,
//! - [`ProtectionState::Attention`] — a blocked threat awaits review, the
//!   model is invalid, or scan errors repeat,
//! - [`ProtectionState::Unprotected`] — the daemon or sensor is not running,
//!   or the pre-execution check is not functional.
//!
//! The state is a pure function of the set of active [`DegradationCause`]s
//! ([`state_for_causes`]). Recovery to `PROTECTED` happens only when the last
//! cause has been resolved ([`ProtectionMachine::resolve`]); there is no
//! time-based auto-recovery, as required by spec §3.

use std::collections::BTreeSet;
use std::fmt;
use std::str::FromStr;

use serde::{Deserialize, Serialize};

/// User-visible protection state (spec §3).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum ProtectionState {
    /// Green shield: protection fully functional.
    Protected,
    /// Red shield: a threat awaits review or protection quality is degraded.
    Attention,
    /// Pre-execution protection is not working.
    Unprotected,
}

impl ProtectionState {
    /// Stable wire representation, e.g. `"PROTECTED"`.
    pub fn as_str(self) -> &'static str {
        match self {
            ProtectionState::Protected => "PROTECTED",
            ProtectionState::Attention => "ATTENTION",
            ProtectionState::Unprotected => "UNPROTECTED",
        }
    }
}

impl fmt::Display for ProtectionState {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for ProtectionState {
    type Err = UnknownProtectionState;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "PROTECTED" => Ok(ProtectionState::Protected),
            "ATTENTION" => Ok(ProtectionState::Attention),
            "UNPROTECTED" => Ok(ProtectionState::Unprotected),
            other => Err(UnknownProtectionState(other.to_owned())),
        }
    }
}

/// A protection state string was not one of the three known states.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("unknown protection state: {0}")]
pub struct UnknownProtectionState(pub String);

/// A concrete reason why protection is not fully green (spec §3).
///
/// `UNPROTECTED` causes mean the pre-execution gate cannot work at all;
/// `ATTENTION` causes mean the gate works but needs a human decision or
/// quality is reduced.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum DegradationCause {
    /// The daemon or the fanotify sensor is not running.
    SensorInactive,
    /// The pre-execution check itself is not functional (e.g. worker down).
    PreExecCheckNonFunctional,
    /// A blocked threat waits for a human review.
    ThreatAwaitingReview,
    /// The active model or reference index is invalid.
    ModelInvalid,
    /// Scan requests keep failing.
    RepeatedScanErrors,
    /// The fanotify event queue overflowed; events may have been lost and
    /// the gate cannot claim full coverage (spec §11).
    SensorOverflow,
}

impl DegradationCause {
    /// Stable wire representation, e.g. `"SENSOR_INACTIVE"`.
    pub fn as_str(self) -> &'static str {
        match self {
            DegradationCause::SensorInactive => "SENSOR_INACTIVE",
            DegradationCause::PreExecCheckNonFunctional => "PRE_EXEC_CHECK_NON_FUNCTIONAL",
            DegradationCause::ThreatAwaitingReview => "THREAT_AWAITING_REVIEW",
            DegradationCause::ModelInvalid => "MODEL_INVALID",
            DegradationCause::RepeatedScanErrors => "REPEATED_SCAN_ERRORS",
            DegradationCause::SensorOverflow => "SENSOR_OVERFLOW",
        }
    }

    /// True when this cause alone forces `UNPROTECTED`.
    pub fn is_unprotected_cause(self) -> bool {
        matches!(
            self,
            DegradationCause::SensorInactive | DegradationCause::PreExecCheckNonFunctional
        )
    }

    /// True when this cause degrades an otherwise functional gate to
    /// `ATTENTION`.
    pub fn is_attention_cause(self) -> bool {
        matches!(
            self,
            DegradationCause::ThreatAwaitingReview
                | DegradationCause::ModelInvalid
                | DegradationCause::RepeatedScanErrors
                | DegradationCause::SensorOverflow
        )
    }
}

impl fmt::Display for DegradationCause {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Computes the protection state implied by a set of active causes.
///
/// `UNPROTECTED` causes dominate `ATTENTION` causes; an empty cause set is
/// `PROTECTED`.
pub fn state_for_causes(causes: &BTreeSet<DegradationCause>) -> ProtectionState {
    if causes.iter().any(|cause| cause.is_unprotected_cause()) {
        ProtectionState::Unprotected
    } else if causes.iter().any(|cause| cause.is_attention_cause()) {
        ProtectionState::Attention
    } else {
        ProtectionState::Protected
    }
}

/// Validates that entering `target` is consistent with the active causes.
///
/// # Errors
///
/// - [`TransitionError::CausesUnresolved`] — entering `PROTECTED` while
///   causes remain active,
/// - [`TransitionError::NoCauseForState`] — entering `ATTENTION` or
///   `UNPROTECTED` without a matching cause,
/// - [`TransitionError::CauseNotActive`] is never returned here; it is
///   produced by [`ProtectionMachine::resolve`].
pub fn can_transition(
    target: ProtectionState,
    causes: &BTreeSet<DegradationCause>,
) -> Result<(), TransitionError> {
    match target {
        ProtectionState::Protected if !causes.is_empty() => Err(TransitionError::CausesUnresolved),
        ProtectionState::Attention
            if !causes
                .iter()
                .any(|cause| cause.is_attention_cause() || cause.is_unprotected_cause()) =>
        {
            Err(TransitionError::NoCauseForState {
                target,
                detail: "entering ATTENTION requires an attention or unprotected cause",
            })
        }
        ProtectionState::Unprotected
            if !causes.iter().any(|cause| cause.is_unprotected_cause()) =>
        {
            Err(TransitionError::NoCauseForState {
                target,
                detail: "entering UNPROTECTED requires an unprotected cause",
            })
        }
        _ => Ok(()),
    }
}

/// A state transition was rejected by the state machine.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum TransitionError {
    /// Entering `PROTECTED` while degradation causes are still active.
    #[error("cannot enter PROTECTED while causes remain active")]
    CausesUnresolved,
    /// The target state contradicts the active causes.
    #[error("cannot enter {target}: {detail}")]
    NoCauseForState {
        /// Rejected target state.
        target: ProtectionState,
        /// Why the target contradicts the causes.
        detail: &'static str,
    },
    /// Resolving a cause that is not active.
    #[error("cause is not active: {0}")]
    CauseNotActive(DegradationCause),
}

/// Protection state machine: tracks degradation causes and derives the state.
///
/// The machine starts `UNPROTECTED` with [`DegradationCause::SensorInactive`],
/// because a daemon that has not yet armed its sensor must not claim
/// protection. The only way back to `PROTECTED` is resolving every active
/// cause — there is deliberately no timeout-based recovery (spec §3).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProtectionMachine {
    state: ProtectionState,
    causes: BTreeSet<DegradationCause>,
}

impl ProtectionMachine {
    /// Creates a machine in the honest initial state: `UNPROTECTED`, sensor
    /// inactive.
    pub fn new() -> Self {
        let mut causes = BTreeSet::new();
        causes.insert(DegradationCause::SensorInactive);
        Self {
            state: state_for_causes(&causes),
            causes,
        }
    }

    /// Current protection state.
    pub fn state(&self) -> ProtectionState {
        self.state
    }

    /// Currently active degradation causes.
    pub fn causes(&self) -> &BTreeSet<DegradationCause> {
        &self.causes
    }

    /// Activates a cause and recomputes the state.
    ///
    /// # Errors
    ///
    /// Returns a [`TransitionError`] when the resulting state would contradict
    /// the cause set; the machine is left unchanged in that case.
    pub fn raise(&mut self, cause: DegradationCause) -> Result<ProtectionState, TransitionError> {
        self.causes.insert(cause);
        let next = state_for_causes(&self.causes);
        if let Err(err) = can_transition(next, &self.causes) {
            self.causes.remove(&cause);
            return Err(err);
        }
        self.state = next;
        Ok(next)
    }

    /// Resolves an active cause and recomputes the state.
    ///
    /// # Errors
    ///
    /// Returns [`TransitionError::CauseNotActive`] when `cause` is not
    /// active, or a contradiction error that leaves the machine unchanged.
    pub fn resolve(&mut self, cause: DegradationCause) -> Result<ProtectionState, TransitionError> {
        if !self.causes.remove(&cause) {
            return Err(TransitionError::CauseNotActive(cause));
        }
        let next = state_for_causes(&self.causes);
        if let Err(err) = can_transition(next, &self.causes) {
            self.causes.insert(cause);
            return Err(err);
        }
        self.state = next;
        Ok(next)
    }
}

impl Default for ProtectionMachine {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn causes(items: &[DegradationCause]) -> BTreeSet<DegradationCause> {
        items.iter().copied().collect()
    }

    #[test]
    fn state_is_a_function_of_causes() {
        assert_eq!(state_for_causes(&causes(&[])), ProtectionState::Protected);
        assert_eq!(
            state_for_causes(&causes(&[DegradationCause::ThreatAwaitingReview])),
            ProtectionState::Attention
        );
        assert_eq!(
            state_for_causes(&causes(&[DegradationCause::RepeatedScanErrors])),
            ProtectionState::Attention
        );
        assert_eq!(
            state_for_causes(&causes(&[DegradationCause::SensorInactive])),
            ProtectionState::Unprotected
        );
    }

    #[test]
    fn unprotected_causes_dominate_attention_causes() {
        let set = causes(&[
            DegradationCause::ThreatAwaitingReview,
            DegradationCause::SensorInactive,
        ]);
        assert_eq!(state_for_causes(&set), ProtectionState::Unprotected);
    }

    #[test]
    fn protected_requires_empty_cause_set() {
        assert!(can_transition(ProtectionState::Protected, &causes(&[])).is_ok());
        assert_eq!(
            can_transition(
                ProtectionState::Protected,
                &causes(&[DegradationCause::ModelInvalid])
            ),
            Err(TransitionError::CausesUnresolved)
        );
    }

    #[test]
    fn attention_and_unprotected_require_matching_causes() {
        assert_eq!(
            can_transition(ProtectionState::Attention, &causes(&[])),
            Err(TransitionError::NoCauseForState {
                target: ProtectionState::Attention,
                detail: "entering ATTENTION requires an attention or unprotected cause",
            })
        );
        assert_eq!(
            can_transition(
                ProtectionState::Unprotected,
                &causes(&[DegradationCause::ModelInvalid])
            ),
            Err(TransitionError::NoCauseForState {
                target: ProtectionState::Unprotected,
                detail: "entering UNPROTECTED requires an unprotected cause",
            })
        );
        assert!(can_transition(
            ProtectionState::Attention,
            &causes(&[DegradationCause::ThreatAwaitingReview])
        )
        .is_ok());
        assert!(can_transition(
            ProtectionState::Unprotected,
            &causes(&[DegradationCause::PreExecCheckNonFunctional])
        )
        .is_ok());
    }

    #[test]
    fn machine_starts_unprotected_with_sensor_inactive() {
        let machine = ProtectionMachine::new();
        assert_eq!(machine.state(), ProtectionState::Unprotected);
        assert!(machine.causes().contains(&DegradationCause::SensorInactive));
    }

    #[test]
    fn machine_returns_to_protected_only_after_all_causes_resolve() {
        let mut machine = ProtectionMachine::new();
        machine
            .raise(DegradationCause::ThreatAwaitingReview)
            .expect("raise threat");
        assert_eq!(machine.state(), ProtectionState::Unprotected);

        machine
            .resolve(DegradationCause::SensorInactive)
            .expect("sensor restored");
        assert_eq!(machine.state(), ProtectionState::Attention);

        machine
            .resolve(DegradationCause::ThreatAwaitingReview)
            .expect("threat reviewed");
        assert_eq!(machine.state(), ProtectionState::Protected);
    }

    #[test]
    fn machine_rejects_resolving_inactive_cause() {
        let mut machine = ProtectionMachine::new();
        assert_eq!(
            machine.resolve(DegradationCause::ThreatAwaitingReview),
            Err(TransitionError::CauseNotActive(
                DegradationCause::ThreatAwaitingReview
            ))
        );
    }

    #[test]
    fn machine_drops_to_unprotected_when_sensor_lost_under_attention() {
        let mut machine = ProtectionMachine::new();
        machine
            .resolve(DegradationCause::SensorInactive)
            .expect("sensor restored");
        machine
            .raise(DegradationCause::ModelInvalid)
            .expect("model invalid");
        assert_eq!(machine.state(), ProtectionState::Attention);

        machine
            .raise(DegradationCause::SensorInactive)
            .expect("sensor lost");
        assert_eq!(machine.state(), ProtectionState::Unprotected);

        // Sensor back: the model cause still pins the state to ATTENTION.
        machine
            .resolve(DegradationCause::SensorInactive)
            .expect("sensor restored again");
        assert_eq!(machine.state(), ProtectionState::Attention);
    }

    #[test]
    fn machine_rejects_protected_while_causes_active() {
        let set = causes(&[DegradationCause::RepeatedScanErrors]);
        assert_eq!(
            can_transition(ProtectionState::Protected, &set),
            Err(TransitionError::CausesUnresolved)
        );
    }

    #[test]
    fn wire_names_roundtrip() {
        for state in [
            ProtectionState::Protected,
            ProtectionState::Attention,
            ProtectionState::Unprotected,
        ] {
            assert_eq!(state.as_str().parse::<ProtectionState>(), Ok(state));
        }
        assert!("GREEN".parse::<ProtectionState>().is_err());
        for cause in [
            DegradationCause::SensorInactive,
            DegradationCause::PreExecCheckNonFunctional,
            DegradationCause::ThreatAwaitingReview,
            DegradationCause::ModelInvalid,
            DegradationCause::RepeatedScanErrors,
            DegradationCause::SensorOverflow,
        ] {
            let json = serde_json::to_string(&cause).expect("serialize cause");
            assert_eq!(json, format!("\"{cause}\""));
        }
    }
}
