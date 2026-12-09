//! Retro rescan rule: how a re-classification against a newer reference
//! store changes the alarm state of a file that already ran (report 50).
//!
//! The live alarm rule (`compose_with_store`) is the baseline: a file that
//! did not alarm and now decides `KNOWN_VARIANT` or `DIRECT_SUSPICIOUS` is a
//! detection. A retro pass additionally knows the store meta model
//! probability from the time of the first scan, and benign files barely
//! move between store versions while malware jumps once its relatives
//! arrive. Two retro-only rules follow:
//!
//! - **Rising score** (`retro_store_conf`, `retro_min_rise`): no alarm
//!   before, but the probability is now at least `retro_store_conf` and rose
//!   by at least `retro_min_rise` since the first scan, with the same
//!   eligibility as the live rule (no dominant benign family). Report 54
//!   (benign drift on stores of 1 March, 1 June and 1 September 2026,
//!   16 666 independent held-out benign files): the defaults 0.8 / 0.1 are
//!   the strongest point with no benign alarm in any window after 1, 7 and
//!   30 days; +46 / +70 / +105 detections on 9 385 June–October malware on
//!   top of the live rule (+229 / +458 / +565). On the November holdout
//!   (heavy store inflow) +12 / +17 at 0 / 1 benign alarms. The earlier
//!   0.5 / 0.05 (report 50) was measured in a window with a store outage and
//!   flags 5–14 benign files a week.
//! - **Hysteresis** (`retro_clear_margin`): an alarm is withdrawn only when
//!   the evidence falls clearly below the level that raised it, not when a
//!   probability flickers just under the threshold. Without it, 3 / 9 / 27
//!   real malware alarms would have been withdrawn after 1 / 7 / 30 days,
//!   all with probabilities still above 0.81.
//!
//! The thresholds come from the bundle policy (`policy.thresholds`) with
//! the measured defaults below; without a store meta model only the live
//! alarm decides, in both directions.

use komainu_av_core::{Decision, RetroChange};

use crate::index::RetrievalOutcome;

/// Default `retro_store_conf`.
pub const DEFAULT_RETRO_STORE_CONF: f64 = 0.8;
/// Default `retro_min_rise`.
pub const DEFAULT_RETRO_MIN_RISE: f64 = 0.1;
/// Default `retro_clear_margin`.
pub const DEFAULT_RETRO_CLEAR_MARGIN: f64 = 0.1;

/// Retro thresholds from the bundle policy.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RetroThresholds {
    /// Minimum store probability of a rising-score detection.
    pub store_conf: f64,
    /// Minimum rise of the store probability since the first scan.
    pub min_rise: f64,
    /// How far below an alarm level the evidence must fall before the
    /// alarm is withdrawn.
    pub clear_margin: f64,
}

impl Default for RetroThresholds {
    fn default() -> Self {
        Self {
            store_conf: DEFAULT_RETRO_STORE_CONF,
            min_rise: DEFAULT_RETRO_MIN_RISE,
            clear_margin: DEFAULT_RETRO_CLEAR_MARGIN,
        }
    }
}

impl RetroThresholds {
    /// Reads `retro_store_conf`, `retro_min_rise` and `retro_clear_margin`
    /// from `policy.thresholds`; absent or out-of-range values keep the
    /// defaults.
    pub fn from_policy_json(policy: &serde_json::Value) -> Self {
        let read = |key: &str, fallback: f64| {
            policy
                .get(key)
                .and_then(serde_json::Value::as_f64)
                .filter(|v| v.is_finite() && (0.0..=1.0).contains(v))
                .unwrap_or(fallback)
        };
        Self {
            store_conf: read("retro_store_conf", DEFAULT_RETRO_STORE_CONF),
            min_rise: read("retro_min_rise", DEFAULT_RETRO_MIN_RISE),
            clear_margin: read("retro_clear_margin", DEFAULT_RETRO_CLEAR_MARGIN),
        }
    }
}

/// The current classification of a file, as the retro rule needs it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RetroNow {
    /// Live decision against the current store.
    pub decision: Decision,
    /// Store meta model probability, when a store model ran.
    pub store_score: Option<f64>,
    /// The live rule's eligibility: retrieval not dominated by a benign
    /// family.
    pub eligible: bool,
}

/// What the journal knows about the file.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RetroPrior {
    /// The file currently has an outstanding alarm (scan or retro).
    pub alarmed: bool,
    /// Store probability at the first scan, when known.
    pub first_score: Option<f64>,
}

/// True for decisions that raise an alarm.
pub fn is_alarm(decision: Decision) -> bool {
    matches!(
        decision,
        Decision::KnownVariant | Decision::DirectSuspicious
    )
}

/// The live rule's eligibility for one retrieval outcome.
pub fn eligible(outcome: &RetrievalOutcome) -> bool {
    !crate::pipeline::benign_dominant(outcome)
}

/// Applies the retro rule. `store_high_conf` is the live threshold of the
/// bundle (`None` without a store model).
pub fn retro_change(
    prior: RetroPrior,
    now: RetroNow,
    store_high_conf: Option<f64>,
    thresholds: &RetroThresholds,
) -> RetroChange {
    let live = is_alarm(now.decision);
    let rising = |level: f64| match (now.store_score, prior.first_score) {
        (Some(p), Some(p0)) if now.eligible => p >= level && p - p0.max(0.0) >= thresholds.min_rise,
        _ => false,
    };
    if !prior.alarmed {
        if live {
            RetroChange::Detected
        } else if rising(thresholds.store_conf) {
            RetroChange::DetectedRising
        } else {
            RetroChange::Unchanged
        }
    } else {
        // Keep the alarm while any rule still holds within the margin.
        let near_live = match (now.store_score, store_high_conf) {
            (Some(p), Some(tau)) => now.eligible && p >= tau - thresholds.clear_margin,
            _ => false,
        };
        let keep = live || near_live || rising(thresholds.store_conf - thresholds.clear_margin);
        if keep {
            RetroChange::Unchanged
        } else {
            RetroChange::Cleared
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const TAU: Option<f64> = Some(0.9135);

    fn now(decision: Decision, p: f64) -> RetroNow {
        RetroNow {
            decision,
            store_score: Some(p),
            eligible: true,
        }
    }

    fn prior(alarmed: bool, p0: f64) -> RetroPrior {
        RetroPrior {
            alarmed,
            first_score: Some(p0),
        }
    }

    #[test]
    fn live_alarm_is_a_detection() {
        let t = RetroThresholds::default();
        let c = retro_change(
            prior(false, 0.2),
            now(Decision::DirectSuspicious, 0.95),
            TAU,
            &t,
        );
        assert_eq!(c, RetroChange::Detected);
    }

    #[test]
    fn rising_score_detects_only_with_level_rise_and_eligibility() {
        let t = RetroThresholds::default();
        let unk = Decision::Unknown;
        assert_eq!(
            retro_change(prior(false, 0.1), now(unk, 0.85), TAU, &t),
            RetroChange::DetectedRising
        );
        // Below the level, or not risen enough, or benign dominated.
        assert_eq!(
            retro_change(prior(false, 0.1), now(unk, 0.75), TAU, &t),
            RetroChange::Unchanged
        );
        assert_eq!(
            retro_change(prior(false, 0.78), now(unk, 0.85), TAU, &t),
            RetroChange::Unchanged
        );
        let mut n = now(unk, 0.9);
        n.eligible = false;
        assert_eq!(
            retro_change(prior(false, 0.1), n, TAU, &t),
            RetroChange::Unchanged
        );
        // Unknown first score (journal without it): no rising rule.
        let p = RetroPrior {
            alarmed: false,
            first_score: None,
        };
        assert_eq!(
            retro_change(p, now(unk, 0.9), TAU, &t),
            RetroChange::Unchanged
        );
    }

    #[test]
    fn hysteresis_keeps_flickering_alarms_and_clears_real_drops() {
        let t = RetroThresholds::default();
        let unk = Decision::Unknown;
        // Report 50: real malware falling from 0.92 to 0.875 stays alarmed.
        assert_eq!(
            retro_change(prior(true, 0.92), now(unk, 0.875), TAU, &t),
            RetroChange::Unchanged
        );
        // A revoked reference drops the probability far below: cleared.
        assert_eq!(
            retro_change(prior(true, 0.92), now(unk, 0.2), TAU, &t),
            RetroChange::Cleared
        );
        // Benign references arrived: benign dominated, cleared despite p.
        let mut n = now(unk, 0.88);
        n.eligible = false;
        assert_eq!(
            retro_change(prior(true, 0.92), n, TAU, &t),
            RetroChange::Cleared
        );
        // A rising-score alarm is kept while it still rose and sits above
        // its level minus the margin, cleared below.
        assert_eq!(
            retro_change(prior(true, 0.1), now(unk, 0.75), TAU, &t),
            RetroChange::Unchanged
        );
        assert_eq!(
            retro_change(prior(true, 0.1), now(unk, 0.65), TAU, &t),
            RetroChange::Cleared
        );
    }

    #[test]
    fn without_store_model_only_the_live_decision_counts() {
        let t = RetroThresholds::default();
        let none = |decision| RetroNow {
            decision,
            store_score: None,
            eligible: true,
        };
        let p = RetroPrior {
            alarmed: false,
            first_score: None,
        };
        assert_eq!(
            retro_change(p, none(Decision::KnownVariant), None, &t),
            RetroChange::Detected
        );
        let p = RetroPrior {
            alarmed: true,
            first_score: None,
        };
        assert_eq!(
            retro_change(p, none(Decision::Unknown), None, &t),
            RetroChange::Cleared
        );
    }

    #[test]
    fn thresholds_read_from_policy_with_defaults() {
        let t = RetroThresholds::from_policy_json(&serde_json::json!({
            "retro_store_conf": 0.6, "retro_min_rise": 2.0
        }));
        assert_eq!(t.store_conf, 0.6);
        assert_eq!(
            t.min_rise, DEFAULT_RETRO_MIN_RISE,
            "out of range keeps the default"
        );
        assert_eq!(t.clear_margin, DEFAULT_RETRO_CLEAR_MARGIN);
    }
}
