//! Layer C / Layer B scoring over the verified bundle.
//!
//! Mirrors `training/export/model_evaluator.py` numerically:
//!
//! - Layer C: `logit = intercept + Σ weight_f16 * ln(1+tf) * idf`, sigmoid
//!   for the raw probability, Platt `sigmoid(a * logit + b)` for the
//!   calibrated one.
//! - Layer B: 38 pair features cast to the training dtype
//!   (f64 → f32 → f64), GBDT walk with `<=` thresholds, sigmoid, clip to
//!   `[1e-7, 1-1e-7]`, logit of the clipped value, Platt calibration.
//!
//! Every verdict carries the calibrated probability; whether it may drive
//! enforcement is decided by [`crate::manifest::Bundle::effective_mode`],
//! never by the score alone.

use crate::bundle::{BundleError, Payload, TreeNode};
use crate::features::{linear_features, pair_features_f64, LB_CLIP};

/// Layer C verdict for a single digest.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LinearVerdict {
    /// Raw logit (intercept + weighted n-gram sum).
    pub logit: f64,
    /// `sigmoid(logit)` — uncalibrated probability.
    pub raw_prob: f64,
    /// Platt-calibrated probability, the reported score.
    pub cal_prob: f64,
}

/// Layer B verdict for a digest pair.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PairVerdict {
    /// Sum of leaf values over all trees (raw score).
    pub leaf_sum: f64,
    /// `sigmoid(leaf_sum)` — uncalibrated probability.
    pub raw_prob: f64,
    /// Platt-calibrated probability (over the clipped logit), the reported score.
    pub cal_prob: f64,
}

#[inline]
fn sigmoid(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

/// Layer C verdict for one ssdeep digest — the **production direct detector**.
///
/// Always scores the baseline f16 linear model (hashed n-gram logistic +
/// Platt), for every payload version. The Phase 7 SYLM v3 blend block is
/// **not** read here: per the architect's verdict on MR !18 (issue #18,
/// note_1950, variant b) the new C is a sidecar/diagnostic signal only and
/// must never enter [`crate::compose`] or influence a verdict. It is consumed
/// exclusively by [`crate::sidecar::layer_c_sidecar`].
///
/// A v3 payload carries the same baseline f16 header as v2, so the production
/// verdict is bit-identical between an A+B v2 bundle and an A+B+C v3 bundle.
///
/// # Errors
///
/// Returns [`BundleError::InvalidDigest`] for a non-ssdeep input.
pub fn linear_verdict(payload: &Payload, digest: &str) -> Result<LinearVerdict, BundleError> {
    let mut logit = payload.lc_intercept;
    for f in linear_features(payload, digest)? {
        logit += f64::from(f.weight) * f.ltf * f.idf;
    }
    Ok(LinearVerdict {
        logit,
        raw_prob: sigmoid(logit),
        cal_prob: sigmoid(payload.lc_platt_a * logit + payload.lc_platt_b),
    })
}

/// Walks one Layer B tree with `feature <= threshold → left` semantics.
fn walk_tree(nodes: &[TreeNode], feats: &[f64]) -> f64 {
    let mut idx: usize = 0;
    loop {
        let node = &nodes[idx];
        if node.is_leaf() {
            return node.leaf_value;
        }
        idx = if feats[usize::from(node.feature)] <= node.threshold {
            usize::from(node.left)
        } else {
            usize::from(node.right)
        };
    }
}

/// Layer B verdict for a digest pair.
///
/// The feature vector follows the payload's format: SYLM v1 scores the
/// 38 Phase 6B features, SYLM v2 the 60 Phase 7 features (38 + 22 new over
/// the aligned channels, with the IDF tables carried by the payload).
///
/// # Errors
///
/// Returns [`BundleError::InvalidDigest`] when either input is not a strict
/// ssdeep digest.
pub fn pair_verdict(payload: &Payload, a: &str, b: &str) -> Result<PairVerdict, BundleError> {
    let feats64 = if payload.is_phase7() {
        crate::features_v2::pair_features_v2_model_input(a, b, &payload.idf)?
    } else {
        pair_features_f64(a, b)?
    };
    // Mirror the training input dtype: float64 → float32 → float64.
    let feats: Vec<f64> = feats64
        .iter()
        .map(|&x| {
            if payload.is_phase7() {
                x
            } else {
                f64::from(x as f32)
            }
        })
        .collect();
    let mut leaf_sum = 0.0;
    for tree in &payload.trees {
        leaf_sum += walk_tree(tree, &feats);
    }
    let raw = sigmoid(leaf_sum);
    let clipped = raw.clamp(LB_CLIP, 1.0 - LB_CLIP);
    let logit = (clipped / (1.0 - clipped)).ln();
    Ok(PairVerdict {
        leaf_sum,
        raw_prob: raw,
        cal_prob: sigmoid(payload.lb_platt_a * logit + payload.lb_platt_b),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sigmoid_extremes_are_stable() {
        assert!(sigmoid(0.0) - 0.5 < 1e-15);
        assert!(sigmoid(-800.0) < 1e-12);
        assert!(sigmoid(800.0) > 1.0 - 1e-12);
    }
}
