//! Calibrated decision outcomes of the detection pipeline (spec §2, §5, §6).

use std::fmt;
use std::str::FromStr;

use serde::{Deserialize, Serialize};

/// What a retro rescan concluded about a file it re-classified against a
/// newer reference store, compared with the alarm state the file had.
/// Evidence, not a command: the daemon only records it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RetroChange {
    /// The alarm state stays as it was.
    Unchanged,
    /// No alarm before; the file now decides as an alarm.
    Detected,
    /// No alarm before; the store meta model probability rose from the
    /// scan-time value past the retro thresholds (retro-only rule).
    DetectedRising,
    /// An alarm before; the evidence fell clearly below the alarm level.
    Cleared,
}

impl RetroChange {
    /// True for both detection kinds.
    pub fn is_detection(self) -> bool {
        matches!(self, Self::Detected | Self::DetectedRising)
    }
}

/// Decision produced from evidence, never a response command by itself.
///
/// The ML pipeline emits one of five calibrated outcomes; the policy layer
/// ([`crate::policy`]) decides what to do with it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum Decision {
    /// Confidently matches a known malicious family in the reference store.
    KnownVariant,
    /// The direct linear model flags the digest as suspicious.
    DirectSuspicious,
    /// Nearest references are confidently benign; not a safety certificate.
    BenignSimilar,
    /// No reference or model output was strong enough to decide.
    Unknown,
    /// Evidence conflicted or was unusable; the model refuses to decide.
    Abstain,
}

impl Decision {
    /// All decisions in spec order.
    pub const ALL: [Decision; 5] = [
        Decision::KnownVariant,
        Decision::DirectSuspicious,
        Decision::BenignSimilar,
        Decision::Unknown,
        Decision::Abstain,
    ];

    /// Stable wire representation, e.g. `"KNOWN_VARIANT"`.
    pub fn as_str(self) -> &'static str {
        match self {
            Decision::KnownVariant => "KNOWN_VARIANT",
            Decision::DirectSuspicious => "DIRECT_SUSPICIOUS",
            Decision::BenignSimilar => "BENIGN_SIMILAR",
            Decision::Unknown => "UNKNOWN",
            Decision::Abstain => "ABSTAIN",
        }
    }
}

impl fmt::Display for Decision {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for Decision {
    type Err = UnknownDecision;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Decision::ALL
            .iter()
            .copied()
            .find(|decision| decision.as_str() == s)
            .ok_or_else(|| UnknownDecision(s.to_owned()))
    }
}

/// A decision string was not one of the five known decisions.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("unknown decision: {0}")]
pub struct UnknownDecision(pub String);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wire_names_roundtrip() {
        for decision in Decision::ALL {
            assert_eq!(decision.as_str().parse::<Decision>(), Ok(decision));
            let json = serde_json::to_string(&decision).expect("serialize decision");
            assert_eq!(json, format!("\"{decision}\""));
        }
    }

    #[test]
    fn rejects_unknown_decision() {
        assert!("DEFINITELY_MALWARE".parse::<Decision>().is_err());
        assert!("known_variant".parse::<Decision>().is_err());
    }
}
