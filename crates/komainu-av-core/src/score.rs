//! Probability and similarity scores with strict `0.0..=1.0` validation.
//!
//! Every score that crosses an IPC boundary or feeds a policy decision must be
//! a [`Score`], so an out-of-range or non-finite value is rejected at the type
//! boundary instead of silently propagating (spec §10).

use std::fmt;
use std::str::FromStr;

use serde::{Deserialize, Serialize};

/// A finite value in the closed interval `0.0..=1.0`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(try_from = "f64", into = "f64")]
pub struct Score(f64);

impl Score {
    /// Smallest valid score.
    pub const MIN: f64 = 0.0;
    /// Largest valid score.
    pub const MAX: f64 = 1.0;

    /// Validates `value` and returns a [`Score`].
    ///
    /// # Errors
    ///
    /// Returns [`ScoreError`] when `value` is NaN, infinite or outside
    /// `0.0..=1.0`.
    pub fn new(value: f64) -> Result<Self, ScoreError> {
        if value.is_finite() && (Self::MIN..=Self::MAX).contains(&value) {
            Ok(Self(value))
        } else {
            Err(ScoreError(value))
        }
    }

    /// The underlying value; always finite and within `0.0..=1.0`.
    pub fn get(self) -> f64 {
        self.0
    }
}

impl TryFrom<f64> for Score {
    type Error = ScoreError;

    fn try_from(value: f64) -> Result<Self, Self::Error> {
        Self::new(value)
    }
}

impl From<Score> for f64 {
    fn from(score: Score) -> Self {
        score.0
    }
}

impl fmt::Display for Score {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

impl FromStr for Score {
    type Err = ScoreError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let value: f64 = s.parse().map_err(|_| ScoreError(f64::NAN))?;
        Self::new(value)
    }
}

/// A score value was not a finite number in `0.0..=1.0`.
#[derive(Debug, Clone, Copy, PartialEq, thiserror::Error)]
#[error("score must be a finite number in 0.0..=1.0, got {0}")]
pub struct ScoreError(pub f64);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn accepts_boundaries_and_valid_range() {
        assert!(Score::new(0.0).is_ok());
        assert!(Score::new(1.0).is_ok());
        assert!(Score::new(0.5).is_ok());
        assert!(Score::new(0.91).is_ok());
    }

    #[test]
    fn rejects_out_of_range_and_non_finite() {
        assert!(Score::new(-0.01).is_err());
        assert!(Score::new(1.01).is_err());
        assert!(Score::new(f64::NAN).is_err());
        assert!(Score::new(f64::INFINITY).is_err());
        assert!(Score::new(f64::NEG_INFINITY).is_err());
    }

    #[test]
    fn roundtrips_through_json() {
        let score = Score::new(0.25).expect("valid score");
        let json = serde_json::to_string(&score).expect("serialize");
        assert_eq!(json, "0.25");
        let back: Score = serde_json::from_str(&json).expect("deserialize");
        assert_eq!(back, score);
    }

    #[test]
    fn json_rejection_reports_out_of_range() {
        let err = serde_json::from_str::<Score>("1.5").expect_err("must reject 1.5");
        assert!(err.to_string().contains("0.0..=1.0"));
    }

    #[test]
    fn parses_from_string_and_rejects_garbage() {
        assert_eq!(
            "0.7".parse::<Score>().expect("valid"),
            Score::new(0.7).expect("valid")
        );
        assert!("abc".parse::<Score>().is_err());
        assert!("1.2".parse::<Score>().is_err());
    }
}
