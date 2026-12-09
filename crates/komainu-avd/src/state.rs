//! Shared, lock-protected snapshot of daemon status consumed by the IPC
//! server (`komainu-av status` / `doctor` / `events`) and kept fresh by the
//! gate loop.

use std::sync::{Arc, Mutex};

use komainu_av_core::{
    DegradationCause, ProtectionMachine, ProtectionMode, ProtectionState, SecurityProfile,
};
use komainu_av_proto::ModelDigest;

/// Mutable status shared between the gate thread and the IPC server.
#[derive(Debug)]
pub struct DaemonState {
    inner: Mutex<Inner>,
}

#[derive(Debug)]
struct Inner {
    machine: ProtectionMachine,
    worker_healthy: bool,
    sensor_active: bool,
    model_digest: String,
    /// Whether the active model bundle is verified, calibrated and
    /// enforce-allowed; `false` keeps ML blocking off (spec §5).
    model_ml_ready: bool,
    reference_epoch: u64,
    policy_epoch: u64,
    cache_entries: usize,
    mode: ProtectionMode,
    profile: SecurityProfile,
    retro: RetroStatus,
}

/// What `komainu-av doctor` reports about the retro rescan.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct RetroStatus {
    /// The retro thread runs.
    pub enabled: bool,
    /// Files in the journal after the last flush or pass.
    pub journal_entries: u64,
    /// Summary of the last completed pass.
    pub last_pass: Option<String>,
    /// Why the last pass or journal write failed, until the next success.
    pub last_error: Option<String>,
    /// Observations dropped because the queue to the retro thread was full.
    pub dropped_observations: u64,
}

impl DaemonState {
    /// Creates the state from the starting conditions.
    pub fn new(mode: ProtectionMode, profile: SecurityProfile) -> Self {
        Self {
            inner: Mutex::new(Inner {
                machine: ProtectionMachine::new(),
                worker_healthy: false,
                sensor_active: false,
                model_digest: String::new(),
                model_ml_ready: false,
                reference_epoch: 0,
                policy_epoch: 1,
                cache_entries: 0,
                mode,
                profile,
                retro: RetroStatus::default(),
            }),
        }
    }

    /// Snapshot of the protection state and causes.
    ///
    /// # Panics
    ///
    /// Panics only on lock poisoning (a bug elsewhere crashed a thread).
    pub fn protection(&self) -> (ProtectionState, Vec<DegradationCause>) {
        let inner = self.inner.lock().expect("state lock");
        (
            inner.machine.state(),
            inner.machine.causes().iter().copied().collect(),
        )
    }

    /// Applies a cause change through the protection machine.
    pub fn raise_cause(&self, cause: DegradationCause) -> ProtectionState {
        let mut inner = self.inner.lock().expect("state lock");
        inner.machine.raise(cause).unwrap_or(inner.machine.state())
    }

    /// Resolves a cause through the protection machine.
    pub fn resolve_cause(&self, cause: DegradationCause) -> ProtectionState {
        let mut inner = self.inner.lock().expect("state lock");
        inner
            .machine
            .resolve(cause)
            .unwrap_or(inner.machine.state())
    }

    /// Worker health flag setter; returns the state after the change.
    pub fn set_worker_healthy(&self, healthy: bool) -> ProtectionState {
        let mut inner = self.inner.lock().expect("state lock");
        inner.worker_healthy = healthy;
        let cause = DegradationCause::PreExecCheckNonFunctional;
        if healthy {
            inner
                .machine
                .resolve(cause)
                .unwrap_or(inner.machine.state())
        } else {
            inner.machine.raise(cause).unwrap_or(inner.machine.state())
        }
    }

    /// Marks the fanotify sensor armed; resolves `SENSOR_INACTIVE`.
    pub fn set_sensor_active(&self, active: bool) -> ProtectionState {
        let mut inner = self.inner.lock().expect("state lock");
        inner.sensor_active = active;
        let cause = DegradationCause::SensorInactive;
        if active {
            inner
                .machine
                .resolve(cause)
                .unwrap_or(inner.machine.state())
        } else {
            inner.machine.raise(cause).unwrap_or(inner.machine.state())
        }
    }

    /// Records the model identity reported by the worker.
    pub fn set_model(&self, model_digest: String, reference_epoch: u64) {
        let mut inner = self.inner.lock().expect("state lock");
        inner.model_digest = model_digest;
        inner.reference_epoch = reference_epoch;
    }

    /// Records whether the active model bundle is verified, calibrated and
    /// enforce-allowed (ML blocking eligibility, spec §5).
    pub fn set_ml_ready(&self, ready: bool) {
        let mut inner = self.inner.lock().expect("state lock");
        inner.model_ml_ready = ready;
    }

    /// Whether the active model bundle may drive ML blocking.
    pub fn ml_ready(&self) -> bool {
        self.inner.lock().expect("state lock").model_ml_ready
    }

    /// The model digest the worker reported last (empty before any scan).
    pub fn model_digest(&self) -> String {
        self.inner.lock().expect("state lock").model_digest.clone()
    }

    /// Updates the retro rescan status.
    pub fn update_retro(&self, update: impl FnOnce(&mut RetroStatus)) {
        update(&mut self.inner.lock().expect("state lock").retro);
    }

    /// Snapshot of the retro rescan status.
    pub fn retro(&self) -> RetroStatus {
        self.inner.lock().expect("state lock").retro.clone()
    }

    /// Current cache size (display only).
    pub fn set_cache_entries(&self, entries: usize) {
        let mut inner = self.inner.lock().expect("state lock");
        inner.cache_entries = entries;
    }

    /// Bumps the policy epoch (cache invalidation on policy change).
    pub fn bump_policy_epoch(&self) -> u64 {
        let mut inner = self.inner.lock().expect("state lock");
        inner.policy_epoch += 1;
        inner.policy_epoch
    }

    /// Everything `komainu-av status` reports.
    ///
    /// # Panics
    ///
    /// Panics only on lock poisoning.
    pub fn status(self: &Arc<Self>) -> komainu_av_proto::StatusResponse {
        let inner = self.inner.lock().expect("state lock");
        let model_digest = if inner.model_digest.is_empty() {
            ModelDigest::new(format!("sha256:{}", "00".repeat(32)))
                .expect("well-formed placeholder")
        } else {
            ModelDigest::new(inner.model_digest.clone()).expect("worker supplied valid digest")
        };
        komainu_av_proto::StatusResponse {
            schema_version: komainu_av_proto::SCHEMA_VERSION,
            protection_state: inner.machine.state(),
            causes: inner.machine.causes().iter().copied().collect(),
            mode: inner.mode,
            profile: inner.profile,
            sensor_active: inner.sensor_active,
            worker_healthy: inner.worker_healthy,
            model_digest,
            reference_epoch: inner.reference_epoch,
            policy_epoch: inner.policy_epoch,
            cache_entries: inner.cache_entries as u64,
            version: format!("komainu-avd {}", env!("CARGO_PKG_VERSION")),
        }
    }
}
