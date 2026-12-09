//! # komainu-av-core
//!
//! Core domain types and contracts shared by every Komainu AV component:
//!
//! - [`ProtectionState`] with the protection state machine
//!   ([`protection`]) — `PROTECTED`, `ATTENTION`, `UNPROTECTED` (spec §3),
//! - [`Decision`] — calibrated model outcomes `KNOWN_VARIANT`,
//!   `DIRECT_SUSPICIOUS`, `BENIGN_SIMILAR`, `UNKNOWN`, `ABSTAIN` (spec §5, §6),
//! - [`PolicyAction`], [`ProtectionMode`] and the [`policy::Policy`] trait
//!   that turns evidence into a response action (spec §5),
//! - [`ReasonCode`] — stable machine-readable explanations,
//! - [`Score`] — probability/similarity values validated to `0.0..=1.0`,
//! - [`config::KomainuAvConfig`] — the `/etc/komainu-av/komainu-av.toml` structure
//!   with validation (spec §8).
//!
//! This crate contains no I/O, no parsing of untrusted content and no
//! detection logic. Wire formats live in `komainu-av-proto`.

pub mod config;
pub mod decision;
pub mod policy;
pub mod protection;
pub mod reason;
pub mod score;

pub use config::{KomainuAvConfig, RetroConfig, SecurityProfile};
pub use decision::{Decision, RetroChange};
pub use policy::{
    BalancedPolicy, HighSecurityPolicy, Neighbor, Policy, PolicyAction, PolicyDecision,
    ProtectionMode, ReferenceLabel, ScanEvidence, ShadowVerdict,
};
pub use protection::{DegradationCause, ProtectionMachine, ProtectionState, TransitionError};
pub use reason::ReasonCode;
pub use score::{Score, ScoreError};
