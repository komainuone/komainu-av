//! Phase 7 Layer C **sidecar** (diagnostic) score — issue #18, note_1950.
//!
//! The architect's verdict on MR !18 (variant b): the SYLM v3 blend model is
//! **not** a direct detector. The production verdict keeps the baseline f16
//! linear Layer C ([`crate::linear_verdict`] → [`crate::compose`]); the new
//! blend is shipped only as a *sidecar / diagnostic* signal.
//!
//! [`layer_c_sidecar`] is the single consumption point of the v3 blend block.
//! It is deliberately **outside** [`crate::compose`] and never influences a
//! verdict: it returns a separate [`SidecarScore`] that reports and harnesses
//! may display, audit and calibrate, but which no decision rule reads.
//!
//! Point 3 of note_1950 adds a language guard: empty (`3::`) and
//! single-channel digests must never produce a suspicious diagnostic score.
//! [`digest_guard`] classifies them and the usable
//! [`SidecarScore::diagnostic_prob`] is forced to `0.0` when a guard fires, so
//! an empty file can never leak into a future verdict through this signal.
//! The raw model outputs are still reported for transparency.

use komainu_av_digest::Digest;

use crate::bundle::{BundleError, Payload};
use crate::features::parse_digest;

/// Why a digest is excluded from a suspicious diagnostic score (point 3).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DigestGuard {
    /// Both hash channels are empty — the empty-file digest, e.g. `3::`.
    EmptyDigest,
    /// Exactly one hash channel is empty (a single-channel digest).
    SingleChannel,
}

impl DigestGuard {
    /// Stable tag for reports and logs.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::EmptyDigest => "empty_digest",
            Self::SingleChannel => "single_channel",
        }
    }
}

/// The diagnostic Layer C blend outputs for one digest.
///
/// Raw model outputs are kept for transparency and calibration; the *usable*
/// signal is [`SidecarScore::diagnostic_prob`], which the guard zeroes out.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SidecarScore {
    /// Zone linear logit.
    pub zone_logit: f64,
    /// Summary GBDT logit.
    pub summary_logit: f64,
    /// Blend logit (`intercept + coef·[zone, summary]`).
    pub blend_logit: f64,
    /// Raw blend probability `sigmoid(blend_logit)` (model output).
    pub blend_prob: f64,
    /// Zone Platt-calibrated probability.
    pub zone_cal_prob: f64,
    /// Guard reason, when the digest must not yield a suspicious score.
    pub guard: Option<DigestGuard>,
    /// Usable diagnostic probability: `0.0` when guarded, else `blend_prob`.
    /// This is the only field a consumer should threshold; it never feeds
    /// [`crate::compose`].
    pub diagnostic_prob: f64,
}

/// Classifies empty / single-channel digests (issue #18, point 3).
///
/// Uses the **raw** channels exactly as written in the digest: `3::` (both
/// empty) is [`DigestGuard::EmptyDigest`]; one empty channel is
/// [`DigestGuard::SingleChannel`]. A digest with two non-empty channels is
/// `None` and scores normally.
#[must_use]
pub fn digest_guard(digest: &Digest) -> Option<DigestGuard> {
    match (digest.hash_1().is_empty(), digest.hash_2().is_empty()) {
        (true, true) => Some(DigestGuard::EmptyDigest),
        (true, false) | (false, true) => Some(DigestGuard::SingleChannel),
        (false, false) => None,
    }
}

/// Computes the Phase 7 Layer C blend as a sidecar / diagnostic score.
///
/// Returns `Ok(None)` for v1/v2 payloads, which carry no blend block — the
/// sidecar simply does not exist for them. For a v3 payload it returns the
/// blend outputs with the empty/single-channel guard applied.
///
/// This function is **never** called by [`crate::compose`]; it is the dedicated
/// consumption point of the v3 bundle so the artifact is not dead code, while
/// the verdict stays on the baseline Layer C.
///
/// # Errors
///
/// Returns [`BundleError::InvalidDigest`] for a non-ssdeep input.
pub fn layer_c_sidecar(
    payload: &Payload,
    digest: &str,
) -> Result<Option<SidecarScore>, BundleError> {
    let Some(blend) = &payload.layer_c else {
        return Ok(None);
    };
    let parsed = parse_digest(digest)?;
    let guard = digest_guard(&parsed);
    let (zone_logit, summary_logit, blend_logit) = blend.logits(&parsed);
    let blend_prob = sigmoid(blend_logit);
    let zone_cal_prob = blend.zone_cal(&parsed);
    let diagnostic_prob = if guard.is_some() { 0.0 } else { blend_prob };
    Ok(Some(SidecarScore {
        zone_logit,
        summary_logit,
        blend_logit,
        blend_prob,
        zone_cal_prob,
        guard,
        diagnostic_prob,
    }))
}

#[inline]
fn sigmoid(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn guard_classifies_empty_and_single_channel() {
        let empty: Digest = "3::".parse().unwrap();
        assert_eq!(digest_guard(&empty), Some(DigestGuard::EmptyDigest));
        let single: Digest = "3:abcdef:".parse().unwrap();
        assert_eq!(digest_guard(&single), Some(DigestGuard::SingleChannel));
        let single2: Digest = "3::abcdef".parse().unwrap();
        assert_eq!(digest_guard(&single2), Some(DigestGuard::SingleChannel));
        let full: Digest = "3:abcdef:ghijkl".parse().unwrap();
        assert_eq!(digest_guard(&full), None);
    }
}
