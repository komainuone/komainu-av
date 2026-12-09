//! The pre-execution gate: fanotify event → fd checks → content cache →
//! scanner worker → policy → `FAN_ALLOW`/`FAN_DENY` → audit (spec §4 flow).
//!
//! The gate owns every degradation decision (spec §11: a degrade state is
//! audited and visible):
//!
//! - worker unreachable → `PreExecCheckNonFunctional` → `UNPROTECTED`,
//! - three consecutive scan errors/timeouts → `RepeatedScanErrors` →
//!   `ATTENTION`,
//! - queue overflow event → `SensorOverflow` → `ATTENTION`,
//! - recovery resolves the cause; nothing recovers by timeout alone.
//!
//! The §5 error row is implemented explicitly: degraded evidence in
//! `audit` mode allows **with an audit record** (audit never blocks), in
//! `enforce` mode it holds the object (`FAN_DENY` as a fail-safe pause),
//! and the high-security profile denies. No error path silently allows
//! without a record.

use std::collections::HashMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::ops::Deref;
use std::os::fd::{AsRawFd, OwnedFd};
use std::path::PathBuf;
use std::sync::{mpsc, Arc, Condvar, Mutex, MutexGuard};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use komainu_av_core::{
    Decision, DegradationCause, Policy, PolicyAction, ProtectionMode, ReasonCode, ScanEvidence,
    SecurityProfile,
};
use komainu_av_proto::{
    AuditEventKind, FileMeta, WorkerErrorCode, WorkerRequest, WorkerResponse, SCHEMA_VERSION,
};
use sha2::{Digest as _, Sha256};

use crate::audit::AuditLog;
use crate::cache::{CacheKey, CachedVerdict, ContentCache, MetaHashCache};
use crate::engine::{ExecEngine, ExecEvent, ExecResponder};
use crate::state::DaemonState;
use crate::worker::{WorkerEndpoint, WorkerError};

/// Prefix of quarantine-related audit details (spec §4: quarantine
/// failures are audited, never silently swallowed).
const QUARANTINE_DETAIL_PREFIX: &str = "quarantine";

/// Consecutive scan failures before `RepeatedScanErrors` is raised.
const SCAN_ERROR_STREAK_LIMIT: u32 = 3;

/// Unknown inodes up to this size (2 MiB) are hashed in the daemon first so
/// copied small binaries can hit `ContentCache` without contacting the worker.
/// Larger unknown inodes (e.g. 120 MiB Node binaries) go straight to the
/// scanner, which reads the file once and computes `ssdeep` + `SHA-256` in
/// parallel, returning the verified `sha256` for `meta_hash_cache` and
/// `ContentCache`.
const DAEMON_PREHASH_MAX_BYTES: u64 = 2 * 1024 * 1024;

/// Bounded queue of cold-scan jobs between the fast gate thread and the
/// background scan pool. If full, the gate thread falls back to handling the
/// overflow job synchronously (backpressure, never drops a permission event).
const SLOW_QUEUE_CAP: usize = 256;

/// Upper bound on tracked `(sha256, path)` keys for cached benign audit
/// coalescing (bounds RAM to ~1 MiB even on hosts with huge process churn).
const CACHED_AUDIT_MAP_CAP: usize = 8_192;

/// Upper bound on inode identities in the zero-I/O fast path. Eviction is
/// one entry per insert (LRU), so a hot working set survives churn.
const META_HASH_CACHE_CAP: usize = 4_096;

/// Coalescing bookkeeping for one `(sha256, path)` cached benign execution.
struct CachedAuditEntry {
    last_logged: Instant,
    suppressed: u64,
}

/// Decision returned by cached benign audit coalescing.
enum CoalesceAction {
    /// Append the audit record without any coalescing note.
    Log,
    /// Append the audit record and record how many identical cached hits were
    /// suppressed since the last logged record.
    LogWithSummary { suppressed: u64, window_secs: u64 },
    /// Skip writing this identical cached benign hit (already counted).
    Suppress,
}

/// Synchronization slot shared by concurrent cold scans of the same inode
/// (`FileMeta`) so only one worker thread hashes/scans the binary while peers
/// wait and reuse the populated cache entry.
struct InFlightSlot {
    done: Mutex<bool>,
    ready: Condvar,
}

impl InFlightSlot {
    fn new() -> Self {
        Self {
            done: Mutex::new(false),
            ready: Condvar::new(),
        }
    }

    fn wait(&self) {
        let mut done = self.done.lock().unwrap_or_else(|e| e.into_inner());
        while !*done {
            done = self.ready.wait(done).unwrap_or_else(|e| e.into_inner());
        }
    }

    fn finish(&self) {
        let mut done = self.done.lock().unwrap_or_else(|e| e.into_inner());
        *done = true;
        self.ready.notify_all();
    }
}

/// RAII guard ensuring an in-flight single-flight slot is always removed and
/// waiters are always woken, even on early return or panic.
struct InFlightGuard<'a> {
    shared: &'a Mutex<GateShared>,
    meta: FileMeta,
    slot: Arc<InFlightSlot>,
    detached: bool,
    notified: bool,
}

impl InFlightGuard<'_> {
    /// Removes this slot from `GateShared::in_flight` while the caller already
    /// holds the `GateShared` lock (atomic with inserting the cache entry).
    fn detach_under_lock(&mut self, guard: &mut GateShared) {
        if self.detached {
            return;
        }
        self.detached = true;
        if guard
            .in_flight
            .get(&self.meta)
            .is_some_and(|current| Arc::ptr_eq(current, &self.slot))
        {
            guard.in_flight.remove(&self.meta);
        }
    }

    /// Wakes all waiting threads after the `GateShared` lock has been released.
    fn notify(&mut self) {
        if self.notified {
            return;
        }
        self.notified = true;
        self.slot.finish();
    }
}

impl Drop for InFlightGuard<'_> {
    fn drop(&mut self) {
        if !self.detached {
            if let Ok(mut guard) = self.shared.lock() {
                self.detach_under_lock(&mut guard);
            }
        }
        self.notify();
    }
}

/// Errors that stop the gate loop (engine I/O failures).
#[derive(Debug, thiserror::Error)]
pub enum GateError {
    /// The engine failed to deliver an event.
    #[error("engine error: {0}")]
    Engine(String),
    /// The engine could not deliver its allow/deny answer.
    #[error("engine respond error: {0}")]
    Respond(String),
}

/// Read-only view of [`ContentCache`] returned by [`Gate::cache`].
pub struct CacheGuard<'a>(MutexGuard<'a, GateShared>);

impl Deref for CacheGuard<'_> {
    type Target = ContentCache;

    fn deref(&self) -> &Self::Target {
        &self.0.cache
    }
}

/// Immutable gate environment shared across the fast gate thread and the
/// background scan worker pool.
struct GateEnv {
    worker: WorkerEndpoint,
    audit: Arc<AuditLog>,
    state: Arc<DaemonState>,
    mode: ProtectionMode,
    profile: SecurityProfile,
    worker_deadline_ms: u64,
    max_snapshot_bytes: u64,
    quarantine_dir: PathBuf,
}

/// Mutable in-memory caches, policy and bookkeeping protected by a short-lived
/// mutex (never held across worker IPC, file reads, or audit writes).
struct GateShared {
    policy: Box<dyn Policy>,
    cache: ContentCache,
    meta_hash_cache: MetaHashCache,
    model_digest: Option<String>,
    feature_schema: Option<String>,
    /// Whether the worker's model bundle is verified, calibrated and
    /// allowed to enforce (spec §5). The policy object is rebuilt the
    /// first time a scanned verdict reports this state.
    model_ml_ready: bool,
    reference_epoch: u64,
    store_path: Option<PathBuf>,
    store_stamp: Option<StoreStamp>,
    store: Option<komainu_av_store::ReferenceStore>,
    scan_error_streak: u32,
    request_counter: u64,
    /// Last `WorkerLost` detail written during the current outage; `None`
    /// while the worker is healthy or before any connect failure.
    worker_lost_detail: Option<String>,
    retro: Option<crate::retro::RetroSink>,
    /// Active single-flight cold scans keyed by inode metadata.
    in_flight: HashMap<FileMeta, Arc<InFlightSlot>>,
    /// Optional coalescing window for repeated identical cached benign
    /// `ExecScan` audit records (`None` by default so unit tests observe 1:1
    /// records; enabled in production by `komainu_avd::run`).
    cached_audit_coalesce: Option<Duration>,
    cached_audit_state: HashMap<(String, String), CachedAuditEntry>,
}

/// One cache-miss execution handed off to the background scan pool.
struct SlowJob {
    fd: OwnedFd,
    expected_meta: FileMeta,
}

/// Bounded pool of threads handling cache-miss scans concurrently so cached
/// executions never wait behind a slow cold scan.
struct SlowPool {
    tx: Option<mpsc::SyncSender<SlowJob>>,
    handles: Vec<JoinHandle<()>>,
    respond_error: Arc<Mutex<Option<String>>>,
}

impl SlowPool {
    fn spawn(
        workers: usize,
        env: Arc<GateEnv>,
        shared: Arc<Mutex<GateShared>>,
        responder: Arc<dyn ExecResponder>,
    ) -> Self {
        let workers = workers.max(1);
        let (tx, rx) = mpsc::sync_channel::<SlowJob>(SLOW_QUEUE_CAP);
        let rx = Arc::new(Mutex::new(rx));
        let respond_error = Arc::new(Mutex::new(None));
        let mut handles = Vec::with_capacity(workers);
        for idx in 0..workers {
            let env = Arc::clone(&env);
            let shared = Arc::clone(&shared);
            let responder = Arc::clone(&responder);
            let rx = Arc::clone(&rx);
            let respond_error = Arc::clone(&respond_error);
            if let Ok(handle) = std::thread::Builder::new()
                .name(format!("komainu-avd-scan-{idx}"))
                .spawn(move || {
                    let mut hash_buf = vec![0u8; 256 * 1024];
                    loop {
                        let next = match rx.lock() {
                            Ok(guard) => guard.recv(),
                            Err(_) => break,
                        };
                        let Ok(job) = next else {
                            break;
                        };
                        if let Err(err) =
                            process_slow_job(job, &env, &shared, &mut hash_buf, |fd_num, allow| {
                                responder.respond(fd_num, allow)
                            })
                        {
                            eprintln!("komainu-avd: background respond failed: {err}");
                            if let Ok(mut slot) = respond_error.lock() {
                                if slot.is_none() {
                                    *slot = Some(err.to_string());
                                }
                            }
                        }
                    }
                })
            {
                handles.push(handle);
            }
        }
        Self {
            tx: Some(tx),
            handles,
            respond_error,
        }
    }

    fn take_respond_error(&self) -> Option<String> {
        self.respond_error
            .lock()
            .ok()
            .and_then(|mut slot| slot.take())
    }

    fn try_dispatch(&self, job: SlowJob) -> Result<(), SlowJob> {
        let Some(tx) = &self.tx else {
            return Err(job);
        };
        match tx.try_send(job) {
            Ok(()) => Ok(()),
            Err(mpsc::TrySendError::Full(job) | mpsc::TrySendError::Disconnected(job)) => Err(job),
        }
    }
}

impl Drop for SlowPool {
    fn drop(&mut self) {
        // Close the channel first so worker threads drain queued events and
        // exit cleanly before the engine (and fanotify fd) is dropped.
        self.tx.take();
        for handle in self.handles.drain(..) {
            let _ = handle.join();
        }
    }
}

/// Outcome of evaluating one execution event (local to one event, safe to run
/// concurrently across threads).
struct EvalOutcome {
    verdict: ScanEvidence,
    action: PolicyAction,
    cached: bool,
    request_id: String,
    sha256: Option<String>,
    ssdeep: Option<String>,
    store_score: Option<f64>,
    worker_detail: Option<String>,
    model_digest: Option<String>,
    reference_epoch: u64,
    retro: Option<crate::retro::RetroSink>,
    cache_entries: usize,
}

/// The wired gate over one engine, one worker endpoint and shared state.
pub struct Gate {
    engine: Box<dyn ExecEngine>,
    audit: Arc<AuditLog>,
    env: Arc<GateEnv>,
    shared: Arc<Mutex<GateShared>>,
    /// Reusable read buffer for synchronous/fallback hashing on the gate thread.
    hash_buf: Vec<u8>,
    pool: Option<SlowPool>,
}

/// Filesystem stamp of `references.db` (and its WAL when present) so the hot
/// path skips querying SQLite when the store file has not changed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct StoreStamp {
    dev: u64,
    ino: u64,
    size: u64,
    mtime_ns: i64,
    ctime_ns: i64,
    wal_size: Option<u64>,
    wal_mtime_ns: Option<i64>,
}

fn stat_store(path: &std::path::Path) -> Option<StoreStamp> {
    use std::os::unix::fs::MetadataExt;
    let meta = std::fs::metadata(path).ok()?;
    let mut wal_os = path.as_os_str().to_os_string();
    wal_os.push("-wal");
    let wal_meta = std::fs::metadata(PathBuf::from(wal_os)).ok();
    Some(StoreStamp {
        dev: meta.dev(),
        ino: meta.ino(),
        size: meta.size(),
        mtime_ns: meta.mtime() * 1_000_000_000 + meta.mtime_nsec(),
        ctime_ns: meta.ctime() * 1_000_000_000 + meta.ctime_nsec(),
        wal_size: wal_meta.as_ref().map(|m| m.size()),
        wal_mtime_ns: wal_meta
            .as_ref()
            .map(|m| m.mtime() * 1_000_000_000 + m.mtime_nsec()),
    })
}

impl Gate {
    /// Assembles the gate. `policy` follows the configured mode/profile;
    /// `model_calibrated` is `false` until the signed Phase 3 manifest
    /// says otherwise (spec §5).
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        engine: Box<dyn ExecEngine>,
        worker: WorkerEndpoint,
        audit: Arc<AuditLog>,
        state: Arc<DaemonState>,
        policy: Box<dyn Policy>,
        mode: ProtectionMode,
        profile: SecurityProfile,
        cache_capacity: usize,
        worker_deadline_ms: u64,
        max_snapshot_bytes: u64,
        store_path: Option<&std::path::Path>,
        quarantine_dir: PathBuf,
    ) -> Self {
        // The daemon tracks the reference epoch itself (read-only store
        // handle) so a cache entry can never outlive an import or
        // revocation: every evaluation checks the store stamp before lookup.
        let store_path = store_path.map(PathBuf::from);
        let store_stamp = store_path.as_deref().and_then(stat_store);
        let store = store_path
            .as_deref()
            .and_then(|path| komainu_av_store::ReferenceStore::open_read_only(path).ok());
        let reference_epoch = store
            .as_ref()
            .and_then(|store| store.current_epoch().ok())
            .unwrap_or(0);
        let env = Arc::new(GateEnv {
            worker,
            audit: Arc::clone(&audit),
            state,
            mode,
            profile,
            worker_deadline_ms,
            max_snapshot_bytes,
            quarantine_dir,
        });
        let shared = Arc::new(Mutex::new(GateShared {
            policy,
            cache: ContentCache::new(cache_capacity),
            meta_hash_cache: MetaHashCache::new(META_HASH_CACHE_CAP),
            model_digest: None,
            feature_schema: None,
            model_ml_ready: false,
            reference_epoch,
            store_path,
            store_stamp,
            store,
            scan_error_streak: 0,
            request_counter: 0,
            worker_lost_detail: None,
            retro: None,
            in_flight: HashMap::new(),
            cached_audit_coalesce: None,
            cached_audit_state: HashMap::new(),
        }));
        Self {
            engine,
            audit,
            env,
            shared,
            hash_buf: vec![0u8; 256 * 1024],
            pool: None,
        }
    }

    /// Enables the background scan worker pool when the engine exposes a
    /// thread-safe responder (`FanotifyEngine` in production, or
    /// `MockExecEngine::new_concurrent` in tests). Cache hits stay on the fast
    /// gate thread and never wait behind cold scans.
    pub fn enable_concurrent_pool(&mut self, workers: usize) {
        if self.pool.is_some() {
            return;
        }
        if let Some(responder) = self.engine.responder() {
            self.pool = Some(SlowPool::spawn(
                workers,
                Arc::clone(&self.env),
                Arc::clone(&self.shared),
                responder,
            ));
        }
    }

    /// Processes at most one event; `Ok(false)` when the engine is
    /// exhausted (tests), `Ok(true)` after processing one event.
    ///
    /// # Errors
    ///
    /// [`GateError::Engine`] for engine delivery failures; per-event
    /// failures are handled inside the gate (degraded verdict + audit).
    pub fn run_once(&mut self) -> Result<bool, GateError> {
        if let Some(err) = self.pool.as_ref().and_then(SlowPool::take_respond_error) {
            return Err(GateError::Respond(err));
        }
        let event = self
            .engine
            .next_event()
            .map_err(|err| GateError::Engine(err.to_string()))?;
        let Some(event) = event else {
            return Ok(false);
        };
        self.handle_event(event)
            .map_err(|err| GateError::Respond(err.to_string()))?;
        Ok(true)
    }

    fn handle_event(&mut self, exec_event: ExecEvent) -> Result<(), std::io::Error> {
        let Some(fd) = exec_event.fd else {
            // Overflow notification: coverage was lost; record, degrade and
            // continue (there is nothing to answer for overflow events).
            let protection_state = self.env.state.raise_cause(DegradationCause::SensorOverflow);
            let _ = self.audit.append({
                let mut e = crate::audit::event(AuditEventKind::QueueOverflow);
                e.protection_state = protection_state;
                e.degraded = true;
                e.reason_codes = vec![ReasonCode::ReferenceIndexUnavailable];
                e.detail = Some("fanotify queue overflow: events may have been lost".to_owned());
                e
            });
            return Ok(());
        };

        let fd_number = fd.as_raw_fd();
        // Fast metadata check: fstat on the open descriptor (~1 µs).
        let expected_meta = match fstat_owned_fd(&fd) {
            Ok(meta) => meta,
            Err(detail) => {
                let outcome = {
                    let mut shared = self.shared.lock().expect("gate shared lock");
                    shared.degraded_outcome(
                        &self.env,
                        ReasonCode::SnapshotInconsistent,
                        detail,
                        true,
                        None,
                    )
                };
                return finish_event(
                    &fd,
                    fd_number,
                    outcome,
                    &self.env,
                    &self.shared,
                    |num, allow| self.engine.respond(num, allow),
                );
            }
        };

        if expected_meta.size > self.env.max_snapshot_bytes {
            let detail = format!(
                "object is {} bytes, cap is {}",
                expected_meta.size, self.env.max_snapshot_bytes
            );
            let outcome = {
                let mut shared = self.shared.lock().expect("gate shared lock");
                shared.degraded_outcome(
                    &self.env,
                    ReasonCode::SnapshotTooLarge,
                    detail,
                    false,
                    None,
                )
            };
            return finish_event(
                &fd,
                fd_number,
                outcome,
                &self.env,
                &self.shared,
                |num, allow| self.engine.respond(num, allow),
            );
        }

        // Fast path: check stat-gated epoch, meta_hash_cache and ContentCache
        // under a microsecond lock — zero disk I/O, zero worker IPC.
        if let Some(outcome) = {
            let mut shared = self.shared.lock().expect("gate shared lock");
            shared.try_fast_cache_hit(&expected_meta, &self.env)
        } {
            return finish_event(
                &fd,
                fd_number,
                outcome,
                &self.env,
                &self.shared,
                |num, allow| self.engine.respond(num, allow),
            );
        }

        // Slow path (cache miss): dispatch to background scan pool when active
        // so subsequent cached executions keep answering immediately.
        let job = SlowJob { fd, expected_meta };
        if let Some(pool) = &self.pool {
            match pool.try_dispatch(job) {
                Ok(()) => return Ok(()),
                Err(overflow_job) => {
                    return process_slow_job(
                        overflow_job,
                        &self.env,
                        &self.shared,
                        &mut self.hash_buf,
                        |num, allow| self.engine.respond(num, allow),
                    );
                }
            }
        }
        process_slow_job(
            job,
            &self.env,
            &self.shared,
            &mut self.hash_buf,
            |num, allow| self.engine.respond(num, allow),
        )
    }

    /// Connects the gate to the retro rescan thread.
    pub fn set_retro(&mut self, sink: Option<crate::retro::RetroSink>) {
        self.shared.lock().expect("gate shared lock").retro = sink;
    }

    /// Enables or disables coalescing of repeated identical cached benign
    /// `ExecScan` audit records for the same `(sha256, path)` within `window`.
    /// Alarms (live or shadow), degraded verdicts, non-allow actions and
    /// unknown paths are never coalesced.
    pub fn set_cached_audit_coalesce(&mut self, window: Option<Duration>) {
        self.shared
            .lock()
            .expect("gate shared lock")
            .cached_audit_coalesce = window;
    }

    /// Cache handle for tests and status reporting.
    pub fn cache(&self) -> CacheGuard<'_> {
        CacheGuard(self.shared.lock().expect("gate shared lock"))
    }
}

impl GateShared {
    /// Re-reads the reference epoch from the store only when the store file
    /// (or its WAL) changed on disk (spec §4: the cache key binds the index
    /// epoch; a revocation or import invalidates instantly without a SQLite
    /// query on every execve).
    fn refresh_reference_epoch(&mut self, state: &DaemonState) {
        let Some(path) = self.store_path.as_deref() else {
            return;
        };
        let current_stamp = stat_store(path);
        if current_stamp == self.store_stamp && self.store.is_some() {
            return;
        }
        let inode_changed = match (self.store_stamp, current_stamp) {
            (Some(old), Some(new)) => old.dev != new.dev || old.ino != new.ino,
            _ => true,
        };
        if self.store.is_none() || inode_changed {
            self.store = komainu_av_store::ReferenceStore::open_read_only(path).ok();
        }
        if let Some(store) = &self.store {
            if let Ok(epoch) = store.current_epoch() {
                if epoch != self.reference_epoch {
                    self.reference_epoch = epoch;
                    state.set_model(self.model_digest.clone().unwrap_or_default(), epoch);
                }
            }
        }
        self.store_stamp = current_stamp;
    }

    /// Attempts an O(1) fast-path cache hit using `meta_hash_cache` +
    /// `ContentCache`, with zero file reads and zero worker contact.
    fn try_fast_cache_hit(
        &mut self,
        expected_meta: &FileMeta,
        env: &GateEnv,
    ) -> Option<EvalOutcome> {
        self.refresh_reference_epoch(&env.state);
        let sha256 = self.meta_hash_cache.get(expected_meta)?.clone();
        self.try_content_cache_hit(&sha256, env)
    }

    /// Looks up `sha256` in `ContentCache` under the active model/policy/index
    /// epoch.
    fn try_content_cache_hit(&mut self, sha256: &str, env: &GateEnv) -> Option<EvalOutcome> {
        let model_digest = self.model_digest.as_deref()?;
        let feature_schema = self.feature_schema.as_deref()?;
        let policy_epoch = env.state.status().policy_epoch;
        let index_epoch = self.reference_epoch;
        let hit = self.cache.get_by(
            sha256,
            model_digest,
            feature_schema,
            policy_epoch,
            index_epoch,
        )?;
        let mut evidence = hit.evidence.clone();
        if !evidence.reason_codes.contains(&ReasonCode::CacheHit) {
            evidence.reason_codes.push(ReasonCode::CacheHit);
        }
        let action = self.decide_action_only(&evidence, env);
        Some(EvalOutcome {
            verdict: evidence,
            action,
            cached: true,
            request_id: format!("gate-{}", self.request_counter),
            sha256: Some(sha256.to_owned()),
            ssdeep: None,
            store_score: None,
            worker_detail: None,
            model_digest: self.model_digest.clone(),
            reference_epoch: self.reference_epoch,
            retro: self.retro.clone(),
            cache_entries: self.cache.len(),
        })
    }

    fn next_request_id(&mut self) -> String {
        self.request_counter += 1;
        format!("gate-{}", self.request_counter)
    }

    fn insert_meta_hash(&mut self, meta: FileMeta, sha256: String) {
        self.meta_hash_cache.insert(meta, sha256);
    }

    /// Evaluates whether a cached benign `ExecScan` for `(sha256, path)` should
    /// be logged now or suppressed into the per-key counter until the window
    /// expires.
    fn check_cached_audit_coalesce(&mut self, sha256: &str, path: &str) -> CoalesceAction {
        let Some(window) = self.cached_audit_coalesce else {
            return CoalesceAction::Log;
        };
        let now = Instant::now();
        let key = (sha256.to_owned(), path.to_owned());
        if let Some(entry) = self.cached_audit_state.get_mut(&key) {
            let elapsed = now.saturating_duration_since(entry.last_logged);
            if elapsed < window {
                entry.suppressed = entry.suppressed.saturating_add(1);
                return CoalesceAction::Suppress;
            }
            let suppressed = std::mem::take(&mut entry.suppressed);
            entry.last_logged = now;
            if suppressed > 0 {
                return CoalesceAction::LogWithSummary {
                    suppressed,
                    window_secs: elapsed.as_secs().max(1),
                };
            }
            return CoalesceAction::Log;
        }
        if self.cached_audit_state.len() >= CACHED_AUDIT_MAP_CAP {
            self.cached_audit_state
                .retain(|_, entry| now.saturating_duration_since(entry.last_logged) < window);
            if self.cached_audit_state.len() >= CACHED_AUDIT_MAP_CAP {
                self.cached_audit_state.clear();
            }
        }
        self.cached_audit_state.insert(
            key,
            CachedAuditEntry {
                last_logged: now,
                suppressed: 0,
            },
        );
        CoalesceAction::Log
    }

    /// Marks that a fresh benign `ExecScan` for `(sha256, path)` was just
    /// logged so immediate cached replays of the exact same `(sha256, path)`
    /// coalesce from the first hit instead of emitting a duplicate line right
    /// after the cold scan.
    fn note_fresh_benign_logged(&mut self, sha256: &str, path: &str) {
        let Some(window) = self.cached_audit_coalesce else {
            return;
        };
        let now = Instant::now();
        if self.cached_audit_state.len() >= CACHED_AUDIT_MAP_CAP {
            self.cached_audit_state
                .retain(|_, entry| now.saturating_duration_since(entry.last_logged) < window);
            if self.cached_audit_state.len() >= CACHED_AUDIT_MAP_CAP {
                self.cached_audit_state.clear();
            }
        }
        self.cached_audit_state.insert(
            (sha256.to_owned(), path.to_owned()),
            CachedAuditEntry {
                last_logged: now,
                suppressed: 0,
            },
        );
    }

    /// Evaluates the policy table on one evidence (including the §5 error row)
    /// without mutating the cache.
    fn decide_action_only(&self, evidence: &ScanEvidence, env: &GateEnv) -> PolicyAction {
        if evidence.degraded {
            return match env.profile {
                SecurityProfile::Balanced => match env.mode {
                    ProtectionMode::Audit => PolicyAction::AllowAudit,
                    ProtectionMode::Enforce => PolicyAction::Review,
                },
                SecurityProfile::HighSecurity => PolicyAction::Deny,
            };
        }
        self.policy.decide(evidence).action
    }

    fn degraded_outcome(
        &mut self,
        env: &GateEnv,
        reason: ReasonCode,
        detail: String,
        count_streak: bool,
        sha256: Option<String>,
    ) -> EvalOutcome {
        if count_streak {
            self.scan_error_streak += 1;
            if self.scan_error_streak >= SCAN_ERROR_STREAK_LIMIT {
                env.state.raise_cause(DegradationCause::RepeatedScanErrors);
            }
        }
        let verdict = ScanEvidence {
            shadow: None,
            decision: Decision::Unknown,
            direct_malicious_probability: None,
            unknown_score: None,
            neighbors: Vec::new(),
            degraded: true,
            reason_codes: vec![reason],
        };
        let action = self.decide_action_only(&verdict, env);
        EvalOutcome {
            verdict,
            action,
            cached: false,
            request_id: format!("gate-{}", self.request_counter),
            sha256,
            ssdeep: None,
            store_score: None,
            worker_detail: Some(detail),
            model_digest: self.model_digest.clone(),
            reference_epoch: self.reference_epoch,
            retro: self.retro.clone(),
            cache_entries: self.cache.len(),
        }
    }

    fn record_scanned_outcome(
        &mut self,
        env: &GateEnv,
        expected_meta: FileMeta,
        request_id: String,
        daemon_sha: Option<String>,
        response: WorkerResponse,
    ) -> EvalOutcome {
        match response {
            WorkerResponse::Scanned {
                evidence,
                index_epoch,
                model_digest,
                feature_schema,
                calibrated,
                enforce_eligible,
                sha256: worker_sha,
                ssdeep,
                store_score,
                ..
            } => {
                self.scan_error_streak = 0;
                let _ = env
                    .state
                    .resolve_cause(DegradationCause::RepeatedScanErrors);
                let protection_state = env.state.set_worker_healthy(true);
                if self.worker_lost_detail.take().is_some() {
                    let _ = env.audit.append({
                        let mut e = crate::audit::event(AuditEventKind::WorkerRestored);
                        e.protection_state = protection_state;
                        e.detail = Some("scanner worker reachable again".to_owned());
                        e
                    });
                }
                let model_digest_str = model_digest.to_string();
                self.model_digest = Some(model_digest_str.clone());
                self.feature_schema = Some(feature_schema.clone());
                self.reference_epoch = index_epoch;
                env.state.set_model(model_digest_str.clone(), index_epoch);
                // ML blocking needs a bundle whose signature was verified
                // AND whose policy is calibrated and enforce-allowed; an
                // unverified or uncalibrated bundle keeps it off (spec §5).
                let ml_ready = calibrated.unwrap_or(false) && enforce_eligible.unwrap_or(false);
                if ml_ready != self.model_ml_ready {
                    self.model_ml_ready = ml_ready;
                    self.policy = crate::build_policy(env.mode, env.profile, ml_ready);
                    env.state.set_ml_ready(ml_ready);
                }

                let sha256 = daemon_sha.unwrap_or(worker_sha);
                let action = self.decide_action_only(&evidence, env);
                if !evidence.degraded {
                    self.insert_meta_hash(expected_meta, sha256.clone());
                    let policy_epoch = env.state.status().policy_epoch;
                    self.cache.put(
                        CacheKey {
                            sha256: sha256.clone(),
                            model_digest: model_digest_str.clone(),
                            feature_schema,
                            policy_epoch,
                            index_epoch,
                        },
                        CachedVerdict {
                            evidence: evidence.clone(),
                            action,
                        },
                    );
                }
                EvalOutcome {
                    verdict: evidence,
                    action,
                    cached: false,
                    request_id,
                    sha256: Some(sha256),
                    ssdeep: Some(ssdeep),
                    store_score,
                    worker_detail: None,
                    model_digest: Some(model_digest_str),
                    reference_epoch: index_epoch,
                    retro: self.retro.clone(),
                    cache_entries: self.cache.len(),
                }
            }
            // Unreachable: the endpoint converts Error responses into
            // Reported. Kept as a defensive arm so a future protocol
            // change cannot turn into an unhandled payload.
            WorkerResponse::Error { detail, .. } => self.degraded_outcome(
                env,
                ReasonCode::WorkerUnavailable,
                format!("worker error response: {detail}"),
                true,
                daemon_sha,
            ),
            // A digest batch answer to a scan job is a protocol violation.
            WorkerResponse::Classified { .. } => self.degraded_outcome(
                env,
                ReasonCode::WorkerUnavailable,
                "worker answered a scan job with a digest batch".to_owned(),
                true,
                daemon_sha,
            ),
        }
    }

    fn record_worker_error_outcome(
        &mut self,
        env: &GateEnv,
        daemon_sha: Option<String>,
        err: WorkerError,
    ) -> EvalOutcome {
        match err {
            WorkerError::Reported { code, detail } => {
                let reason = match code {
                    WorkerErrorCode::SnapshotInconsistent => ReasonCode::SnapshotInconsistent,
                    WorkerErrorCode::SnapshotTooLarge => ReasonCode::SnapshotTooLarge,
                    WorkerErrorCode::ReadFailed => ReasonCode::SnapshotInconsistent,
                    WorkerErrorCode::DeadlineExceeded => ReasonCode::WorkerDeadlineExceeded,
                    WorkerErrorCode::InvalidRequest | WorkerErrorCode::InternalError => {
                        ReasonCode::WorkerUnavailable
                    }
                };
                self.degraded_outcome(env, reason, format!("worker: {detail}"), true, daemon_sha)
            }
            err @ WorkerError::Connect { .. } => {
                let protection_state = env.state.set_worker_healthy(false);
                let detail = err.to_string();
                if self.worker_lost_detail.as_deref() != Some(detail.as_str()) {
                    let _ = env.audit.append({
                        let mut e = crate::audit::event(AuditEventKind::WorkerLost);
                        e.protection_state = protection_state;
                        e.degraded = true;
                        e.reason_codes = vec![ReasonCode::WorkerUnavailable];
                        e.detail = Some(detail.clone());
                        e
                    });
                    self.worker_lost_detail = Some(detail.clone());
                }
                self.degraded_outcome(env, ReasonCode::WorkerUnavailable, detail, true, daemon_sha)
            }
            err => self.degraded_outcome(
                env,
                match &err {
                    WorkerError::Timeout { .. } => ReasonCode::WorkerDeadlineExceeded,
                    _ => ReasonCode::WorkerUnavailable,
                },
                err.to_string(),
                true,
                daemon_sha,
            ),
        }
    }
}

/// Evaluates one cache-miss job (either on a background scan thread or
/// synchronously on the gate thread), answers the kernel, and finishes audit,
/// quarantine and retro bookkeeping.
fn process_slow_job(
    job: SlowJob,
    env: &GateEnv,
    shared: &Mutex<GateShared>,
    hash_buf: &mut [u8],
    respond: impl FnOnce(i32, bool) -> std::io::Result<()>,
) -> std::io::Result<()> {
    let SlowJob { fd, expected_meta } = job;
    let fd_number = fd.as_raw_fd();

    // Re-check cache and apply single-flight deduplication: if another pool
    // thread is already scanning this exact inode, wait for it to populate the
    // cache instead of running duplicate worker scans in parallel.
    let (existing_sha, mut in_flight_guard) = {
        let mut waited_slot: Option<Arc<InFlightSlot>> = None;
        loop {
            if let Some(slot) = waited_slot.take() {
                slot.wait();
            }
            let mut guard = shared.lock().expect("gate shared lock");
            if let Some(outcome) = guard.try_fast_cache_hit(&expected_meta, env) {
                drop(guard);
                return finish_event(&fd, fd_number, outcome, env, shared, respond);
            }
            if let Some(slot) = guard.in_flight.get(&expected_meta).cloned() {
                waited_slot = Some(slot);
                continue;
            }
            let slot = Arc::new(InFlightSlot::new());
            guard.in_flight.insert(expected_meta, Arc::clone(&slot));
            let existing_sha = guard.meta_hash_cache.get(&expected_meta).cloned();
            break (
                existing_sha,
                InFlightGuard {
                    shared,
                    meta: expected_meta,
                    slot,
                    detached: false,
                    notified: false,
                },
            );
        }
    };

    // For unknown small inodes (<= 2 MiB), compute SHA-256 in the daemon first
    // so copies of already-scanned binaries hit ContentCache without worker IPC.
    // For larger unknown inodes (> 2 MiB), skip redundant daemon-side hashing
    // and let the worker read the file once (computing ssdeep + SHA-256 in
    // parallel).
    let daemon_sha = if let Some(sha) = existing_sha {
        Some(sha)
    } else if expected_meta.size <= DAEMON_PREHASH_MAX_BYTES {
        match hash_owned_fd(&fd, &expected_meta, hash_buf) {
            Ok(sha) => {
                let hit = {
                    let mut guard = shared.lock().expect("gate shared lock");
                    guard.insert_meta_hash(expected_meta, sha.clone());
                    let hit = guard.try_content_cache_hit(&sha, env);
                    if hit.is_some() {
                        in_flight_guard.detach_under_lock(&mut guard);
                    }
                    hit
                };
                if let Some(outcome) = hit {
                    in_flight_guard.notify();
                    return finish_event(&fd, fd_number, outcome, env, shared, respond);
                }
                Some(sha)
            }
            Err(detail) => {
                let outcome = {
                    let mut guard = shared.lock().expect("gate shared lock");
                    let outcome = guard.degraded_outcome(
                        env,
                        ReasonCode::SnapshotInconsistent,
                        detail,
                        true,
                        None,
                    );
                    in_flight_guard.detach_under_lock(&mut guard);
                    outcome
                };
                in_flight_guard.notify();
                return finish_event(&fd, fd_number, outcome, env, shared, respond);
            }
        }
    } else {
        None
    };

    let request_id = shared.lock().expect("gate shared lock").next_request_id();
    let request = WorkerRequest {
        schema_version: SCHEMA_VERSION,
        request_id: request_id.clone(),
        max_snapshot_bytes: env.max_snapshot_bytes,
        deadline_ms: env.worker_deadline_ms,
        expected_meta,
    };
    let worker_result = env.worker.scan(&fd, &request);

    let outcome = {
        let mut guard = shared.lock().expect("gate shared lock");
        let outcome = match worker_result {
            Ok(response) => {
                guard.record_scanned_outcome(env, expected_meta, request_id, daemon_sha, response)
            }
            Err(err) => guard.record_worker_error_outcome(env, daemon_sha, err),
        };
        in_flight_guard.detach_under_lock(&mut guard);
        outcome
    };
    in_flight_guard.notify();

    finish_event(&fd, fd_number, outcome, env, shared, respond)
}

/// Answers the kernel permission event first, then resolves `/proc/self/fd`,
/// quarantines blocked objects, writes the audit record and notifies retro.
fn finish_event(
    fd: &OwnedFd,
    fd_number: i32,
    outcome: EvalOutcome,
    env: &GateEnv,
    shared: &Mutex<GateShared>,
    respond: impl FnOnce(i32, bool) -> std::io::Result<()>,
) -> std::io::Result<()> {
    let allow = outcome.action.allows_execution();
    respond(fd_number, allow)?;

    // Resolve the best-effort path only after the kernel has been answered so
    // `/proc/self/fd` readlink never adds latency to execve.
    let path = fd_path(fd_number);
    let path_str = path.as_ref().and_then(|p| p.to_str());

    // Coalesce repeated identical cached benign executions of the exact same
    // `(sha256, path)` within the configured window. Alarms (live or shadow),
    // degraded verdicts, non-allow actions and unknown paths are never coalesced.
    let benign_non_alarm = allow
        && !outcome.verdict.degraded
        && !is_alarm_evidence(&outcome.verdict)
        && outcome.worker_detail.is_none();
    let mut coalesce_note: Option<String> = None;
    if benign_non_alarm {
        if let (Some(sha), Some(p)) = (outcome.sha256.as_deref(), path_str) {
            let mut guard = shared.lock().expect("gate shared lock");
            if outcome.cached {
                match guard.check_cached_audit_coalesce(sha, p) {
                    CoalesceAction::Suppress => {
                        return Ok(());
                    }
                    CoalesceAction::Log => {}
                    CoalesceAction::LogWithSummary {
                        suppressed,
                        window_secs,
                    } => {
                        coalesce_note = Some(format!(
                            "suppressed {suppressed} identical cached hits in {window_secs}s"
                        ));
                    }
                }
            } else {
                guard.note_fresh_benign_logged(sha, p);
            }
        }
    }

    // A confirmed malicious match isolates the object: copy it into the
    // quarantine vault, then remove the original. The vault manifest is bound
    // to the event id this scan's audit record will receive; any failure is
    // recorded in that record, never swallowed (spec §4).
    let event_id = env.audit.reserve_event_id().ok();
    let quarantine_note = match (outcome.action == PolicyAction::Block, &event_id) {
        (true, Some(event_id)) => quarantine_blocked(
            &env.quarantine_dir,
            fd,
            path.as_deref(),
            outcome.sha256.as_deref(),
            outcome.ssdeep.as_deref(),
            &outcome.verdict,
            event_id,
        ),
        (true, None) => Some(format!(
            "{QUARANTINE_DETAIL_PREFIX} failed: no audit event id could be reserved"
        )),
        (false, _) => None,
    };

    env.state.set_cache_entries(outcome.cache_entries);
    let (protection_state, _) = env.state.protection();
    let record = {
        let mut e = crate::audit::event(AuditEventKind::ExecScan);
        e.request_id = Some(outcome.request_id.clone());
        e.path = path_str.map(str::to_owned);
        e.decision = Some(outcome.verdict.decision);
        e.policy_action = Some(outcome.action);
        e.protection_state = protection_state;
        e.reason_codes = outcome.verdict.reason_codes.clone();
        e.degraded = outcome.verdict.degraded;
        e.sha256 = outcome.sha256.clone();
        e.cached = outcome.cached;
        e.detail = match (
            outcome.worker_detail.as_deref(),
            quarantine_note,
            coalesce_note,
        ) {
            (Some(detail), Some(note), _) => Some(format!("{detail}; {note}")),
            (Some(detail), None, _) => Some(detail.to_owned()),
            (None, Some(note), _) => Some(note),
            (None, None, note) => note,
        };
        // ExecScan events carry the full evidence on fresh scans and on alarms
        // so `komainu-av explain` can show neighbors, scores and reason codes
        // (spec §3). Replayed cached non-alarm verdicts omit the repeated
        // neighbor list (already logged on the fresh scan) to keep the audit
        // log compact under high exec rates, while keeping scores, reason
        // codes and the shadow verdict intact.
        let mut audit_evidence = outcome.verdict.clone();
        if outcome.cached && !outcome.verdict.degraded && !is_alarm_evidence(&outcome.verdict) {
            audit_evidence.neighbors.clear();
        }
        e.evidence = Some(audit_evidence);
        e
    };
    let _ = match event_id {
        Some(event_id) => env.audit.append_reserved(event_id, record),
        None => env.audit.append(record),
    };
    observe_for_retro(path.as_deref(), &outcome);
    Ok(())
}

/// Hands the scan to the retro rescan journal: a fresh verdict with its
/// digest, epoch and model, or a touch for a replayed cached verdict.
/// Degraded verdicts are not recorded; the queue never blocks the gate.
fn observe_for_retro(path: Option<&std::path::Path>, outcome: &EvalOutcome) {
    let (Some(sink), Some(sha256)) = (&outcome.retro, outcome.sha256.clone()) else {
        return;
    };
    if outcome.verdict.degraded {
        return;
    }
    let path = path.and_then(|p| p.to_str()).map(str::to_owned);
    let seen_at_ms = crate::audit::timestamp_ms();
    if outcome.cached {
        sink.observe(crate::retro::Observation::Touched(
            komainu_av_store::seen::SeenTouch {
                sha256,
                path,
                seen_at_ms,
            },
        ));
    } else if let (Some(ssdeep), Some(model_digest)) =
        (outcome.ssdeep.clone(), outcome.model_digest.clone())
    {
        sink.observe(crate::retro::Observation::Scanned(
            komainu_av_store::seen::SeenScan {
                sha256,
                ssdeep,
                path,
                seen_at_ms,
                decision: outcome.verdict.decision,
                index_epoch: outcome.reference_epoch,
                model_digest,
                store_score: outcome.store_score,
            },
        ));
    }
}

fn fstat_owned_fd(fd: &OwnedFd) -> Result<FileMeta, String> {
    let file = fd
        .try_clone()
        .map(File::from)
        .map_err(|err| format!("cloning the event fd failed: {err}"))?;
    fd_wire_meta(&file).map_err(|err| format!("fstat failed: {err}"))
}

fn hash_owned_fd(
    fd: &OwnedFd,
    expected_meta: &FileMeta,
    hash_buf: &mut [u8],
) -> Result<String, String> {
    let mut reader = fd
        .try_clone()
        .map(File::from)
        .map_err(|err| format!("cloning the event fd failed: {err}"))?;
    reader
        .seek(SeekFrom::Start(0))
        .map_err(|err| format!("seek to start failed: {err}"))?;
    let mut hasher = Sha256::new();
    loop {
        match reader.read(hash_buf) {
            Ok(0) => break,
            Ok(n) => hasher.update(&hash_buf[..n]),
            Err(err) => return Err(format!("daemon hash read failed: {err}")),
        }
    }
    match fd_wire_meta(&reader) {
        Ok(after) if after == *expected_meta => Ok(format!("sha256:{:x}", hasher.finalize())),
        Ok(_) => Err("fd metadata changed during daemon hash read".to_owned()),
        Err(err) => Err(format!("fstat after daemon hash failed: {err}")),
    }
}

/// Copies the blocked object into the quarantine vault and removes the
/// original (move semantics), verifying `(dev, ino)` against the open
/// event descriptor before and after ingest to prevent TOCTOU swaps.
/// Returns an audit note on any failure or skip, `None` on success.
fn quarantine_blocked(
    quarantine_dir: &std::path::Path,
    fd: &OwnedFd,
    path: Option<&std::path::Path>,
    sha256: Option<&str>,
    ssdeep: Option<&str>,
    verdict: &ScanEvidence,
    event_id: &str,
) -> Option<String> {
    let Some(path) = path else {
        return Some(format!(
            "{QUARANTINE_DETAIL_PREFIX} skipped: no path for the blocked object"
        ));
    };
    let Some(sha256) = sha256 else {
        return Some(format!(
            "{QUARANTINE_DETAIL_PREFIX} failed: no content hash for {}",
            path.display()
        ));
    };
    // The event descriptor is foreign input: a clone failure is an
    // audited degrade note, never a panic in the daemon (issue #13).
    let fd_file = match fd.try_clone() {
        Ok(cloned) => File::from(cloned),
        Err(err) => {
            return Some(format!(
                "{QUARANTINE_DETAIL_PREFIX} failed: cloning the event fd failed: {err}"
            ));
        }
    };
    let fd_meta = match fd_wire_meta(&fd_file) {
        Ok(meta) => meta,
        Err(err) => {
            return Some(format!(
                "{QUARANTINE_DETAIL_PREFIX} failed: fstat on event fd failed: {err}"
            ));
        }
    };
    if !path_matches_fd_inode(path, &fd_meta) {
        return Some(format!(
            "{QUARANTINE_DETAIL_PREFIX} failed: path {} no longer matches event fd inode",
            path.display()
        ));
    }
    let request = komainu_av_store::quarantine::QuarantineRequest {
        event_id,
        sha256,
        ssdeep,
        decision: verdict.decision,
        reason_codes: verdict.reason_codes.clone(),
        quarantined_at_ms: crate::audit::timestamp_ms(),
    };
    match komainu_av_store::quarantine::quarantine_file(quarantine_dir, path, request) {
        Ok(entry) => {
            if !path_matches_fd_inode(path, &fd_meta) {
                return Some(format!(
                    "{QUARANTINE_DETAIL_PREFIX} stored as {} but path inode changed before unlink",
                    entry.event_id
                ));
            }
            if let Err(err) = std::fs::remove_file(path) {
                return Some(format!(
                    "{QUARANTINE_DETAIL_PREFIX} stored as {} but removing the original failed: {err}",
                    entry.event_id
                ));
            }
            None
        }
        Err(err) => Some(format!("{QUARANTINE_DETAIL_PREFIX} failed: {err}")),
    }
}

/// True when either the live decision or the shadow model raised an alarm.
fn is_alarm_evidence(evidence: &ScanEvidence) -> bool {
    matches!(
        evidence.decision,
        Decision::KnownVariant | Decision::DirectSuspicious
    ) || evidence.shadow.as_ref().is_some_and(|s| s.alarm)
}

/// Reads `fstat` metadata in the wire format (shared with tests).
fn fd_wire_meta(file: &File) -> std::io::Result<FileMeta> {
    use std::os::unix::fs::MetadataExt;
    let meta = file.metadata()?;
    Ok(FileMeta {
        dev: meta.dev(),
        ino: meta.ino(),
        size: meta.size(),
        mtime_ns: meta.mtime() * 1_000_000_000 + meta.mtime_nsec(),
        ctime_ns: meta.ctime() * 1_000_000_000 + meta.ctime_nsec(),
    })
}

/// Best-effort readlink of `/proc/self/fd/N` for the audit trail.
fn fd_path(fd: i32) -> Option<PathBuf> {
    let link = format!("/proc/self/fd/{fd}");
    std::fs::read_link(link).ok().map(|p| p.to_path_buf())
}

/// True when `path` is a non-symlink regular file with the same `(dev, ino)`
/// as the event descriptor `fd_meta`.
fn path_matches_fd_inode(path: &std::path::Path, fd_meta: &FileMeta) -> bool {
    use std::os::unix::fs::MetadataExt;
    match std::fs::symlink_metadata(path) {
        Ok(meta) => {
            !meta.file_type().is_symlink()
                && meta.is_file()
                && meta.dev() == fd_meta.dev
                && meta.ino() == fd_meta.ino
        }
        Err(_) => false,
    }
}

#[cfg(test)]
mod tests {
    use std::io::{BufReader, Seek, SeekFrom, Write as _};
    use std::os::fd::{AsRawFd, OwnedFd};
    use std::sync::mpsc::Receiver;

    use komainu_av_core::{
        Decision, Neighbor, PolicyAction, ProtectionMode, ReasonCode, ReferenceLabel, ScanEvidence,
        Score, SecurityProfile,
    };
    use komainu_av_proto::{
        frame, read_frame_as, ModelDigest, WorkerRequest, WorkerResponse, SCHEMA_VERSION,
    };

    use super::*;
    use crate::engine::MockExecEngine;

    struct Fixture {
        dir: PathBuf,
        answers: Receiver<(i32, bool)>,
    }

    impl Drop for Fixture {
        fn drop(&mut self) {
            std::fs::remove_dir_all(&self.dir).ok();
        }
    }

    /// In-process fake worker: accepts one request and answers with a
    /// `KNOWN_VARIANT` scan, the verdict that blocks under
    /// enforce + calibrated.
    fn spawn_known_variant_worker(socket: &std::path::Path) {
        spawn_worker(socket, None)
    }

    /// Answers one worker connection with a `KNOWN_VARIANT` scan whose
    /// model bundle state is `ml_ready` (`calibrated`/`enforce_eligible`).
    fn serve_known_variant(mut stream: std::os::unix::net::UnixStream, ml_ready: Option<bool>) {
        let request: WorkerRequest = match read_frame_as(&mut stream) {
            Ok(request) => request,
            Err(_) => return,
        };
        let evidence = ScanEvidence {
            shadow: None,
            decision: Decision::KnownVariant,
            direct_malicious_probability: None,
            unknown_score: None,
            neighbors: vec![Neighbor {
                reference_id: "mal-001".to_owned(),
                family_or_project: "family-a".to_owned(),
                label: ReferenceLabel::Malicious,
                similarity: Score::new(0.99).expect("valid"),
            }],
            degraded: false,
            reason_codes: vec![ReasonCode::KnownFamilyMatch],
        };
        let response = WorkerResponse::Scanned {
            schema_version: SCHEMA_VERSION,
            request_id: request.request_id.clone(),
            sha256: format!("sha256:{}", "0a".repeat(32)),
            ssdeep: "24:AAAA:BBBB".to_owned(),
            size: 64,
            evidence,
            index_epoch: 1,
            model_digest: ModelDigest::new(format!("sha256:{}", "0b".repeat(32))).expect("valid"),
            feature_schema: "ssdeep-v1".to_owned(),
            calibrated: ml_ready,
            enforce_eligible: ml_ready,
            store_score: None,
        };
        let frame = frame::encode_frame(&response).expect("encode");
        stream.write_all(&frame).expect("answer");
    }

    /// Fake worker answering `KNOWN_VARIANT` with an optional model
    /// bundle state (`calibrated`/`enforce_eligible` of the wire answer).
    fn spawn_worker(socket: &std::path::Path, ml_ready: Option<bool>) {
        let socket = socket.to_path_buf();
        std::thread::spawn(move || {
            let listener = std::os::unix::net::UnixListener::bind(&socket).expect("bind worker");
            for stream in listener.incoming() {
                let stream = match stream {
                    Ok(stream) => stream,
                    Err(_) => continue,
                };
                serve_known_variant(stream, ml_ready);
            }
        });
    }

    /// Fake calibrated worker that counts the scan jobs it served — proof
    /// of whether a later evaluation reached the worker or was shortcut
    /// by a cache (issue #13).
    fn spawn_counting_worker(socket: &std::path::Path) -> Arc<std::sync::atomic::AtomicUsize> {
        let socket = socket.to_path_buf();
        let served = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let served_worker = Arc::clone(&served);
        std::thread::spawn(move || {
            let listener = std::os::unix::net::UnixListener::bind(&socket).expect("bind worker");
            for stream in listener.incoming() {
                let stream = match stream {
                    Ok(stream) => stream,
                    Err(_) => continue,
                };
                served_worker.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                serve_known_variant(stream, Some(true));
            }
        });
        served
    }

    /// Waits until the fake worker's socket exists so the gate's first
    /// connect cannot race the test thread.
    fn wait_for_socket(socket: &std::path::Path) {
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        while !socket.exists() && std::time::Instant::now() < deadline {
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        assert!(socket.exists(), "fake worker socket must appear");
    }

    /// Assembles a gate in enforce mode with a calibrated model (so
    /// `KNOWN_VARIANT` blocks) plus one exec event for `file`.
    fn blocking_gate(
        dir: &std::path::Path,
        file: std::fs::File,
        quarantine_dir: PathBuf,
    ) -> (Gate, Fixture) {
        let socket = dir.join("worker.sock");
        spawn_known_variant_worker(&socket);
        wait_for_socket(&socket);

        let fd: OwnedFd = file.into();
        let engine = MockExecEngine::new(vec![ExecEvent {
            pid: 4242,
            fd: Some(fd),
        }]);
        let (engine, answers) = engine;
        let audit = Arc::new(AuditLog::open(&dir.join("events.jsonl")).expect("audit"));
        let state = Arc::new(DaemonState::new(
            ProtectionMode::Enforce,
            SecurityProfile::Balanced,
        ));
        state.set_sensor_active(true);
        let worker = WorkerEndpoint::new(socket, std::time::Duration::from_secs(5));
        let gate = Gate::new(
            Box::new(engine),
            worker,
            audit,
            state,
            crate::build_policy(ProtectionMode::Enforce, SecurityProfile::Balanced, true),
            ProtectionMode::Enforce,
            SecurityProfile::Balanced,
            16,
            4_000,
            64 * 1024 * 1024,
            None,
            quarantine_dir,
        );
        (
            gate,
            Fixture {
                dir: dir.to_path_buf(),
                answers,
            },
        )
    }

    fn temp_dir(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("sylence-gate-{name}-{}", std::process::id()));
        std::fs::remove_dir_all(&dir).ok();
        std::fs::create_dir_all(&dir).expect("mkdir");
        dir
    }

    #[test]
    fn block_denies_quarantines_and_audits_evidence() {
        let dir = temp_dir("block");
        let target = dir.join("mal.bin");
        std::fs::write(&target, b"evil bytes").expect("write");
        let file = std::fs::File::open(&target).expect("open");
        let quarantine_dir = dir.join("quarantine");
        let (mut gate, fixture) = blocking_gate(&dir, file, quarantine_dir.clone());

        assert!(
            gate.run_once().expect("one event"),
            "gate handled the event"
        );

        // The exec attempt was denied.
        let (_, allow) = fixture
            .answers
            .recv_timeout(std::time::Duration::from_secs(5))
            .expect("answer recorded");
        assert!(!allow, "KNOWN_VARIANT in enforce must be denied");

        // The object moved into the vault.
        assert!(!target.exists(), "blocked object must be removed");
        let manifest =
            komainu_av_store::quarantine::list_quarantine(&quarantine_dir).expect("vault list");
        assert_eq!(manifest.len(), 1);
        assert_eq!(manifest[0].decision, Decision::KnownVariant);
        assert_eq!(manifest[0].ssdeep.as_deref(), Some("24:AAAA:BBBB"));

        // The audit record carries the evidence and the same event id as
        // the quarantine manifest.
        let events = gate.audit.newest(1).expect("audit");
        let event = &events[0];
        assert_eq!(event.policy_action, Some(PolicyAction::Block));
        assert!(matches!(
            event.kind,
            komainu_av_proto::AuditEventKind::ExecScan
        ));
        assert_eq!(event.event_id, manifest[0].event_id);
        let evidence = event.evidence.as_ref().expect("evidence recorded");
        assert_eq!(evidence.decision, Decision::KnownVariant);
        assert_eq!(evidence.neighbors.len(), 1);
        // No quarantine failure to report.
        assert!(event.detail.is_none());
    }

    #[test]
    fn quarantine_failure_is_audited_not_swallowed() {
        let dir = temp_dir("qfail");
        let target = dir.join("mal.bin");
        std::fs::write(&target, b"evil bytes").expect("write");
        let file = std::fs::File::open(&target).expect("open");
        // The vault path collides with a regular file: create_dir_all
        // fails and the quarantine must be reported in the audit record.
        let blocked_vault = dir.join("not-a-dir");
        std::fs::write(&blocked_vault, b"x").expect("block the vault path");
        let (mut gate, fixture) = blocking_gate(&dir, file, blocked_vault);

        assert!(gate.run_once().expect("one event"));

        let (_, allow) = fixture
            .answers
            .recv_timeout(std::time::Duration::from_secs(5))
            .expect("answer recorded");
        assert!(!allow, "the exec is still denied");
        // The object could not be quarantined, so it stays in place.
        assert!(target.exists());

        let events = gate.audit.newest(1).expect("audit");
        let detail = events[0].detail.as_deref().expect("failure audited");
        assert!(
            detail.contains("quarantine failed"),
            "audit detail must name the quarantine failure: {detail}"
        );
        assert!(events[0].evidence.is_some());
    }

    /// `fd_path` resolves open descriptors of this process.
    #[test]
    fn fd_path_resolves_this_process() {
        let dir = temp_dir("fdpath");
        let file_path = dir.join("resolve.me");
        std::fs::write(&file_path, b"x").expect("write");
        let file = std::fs::File::open(&file_path).expect("open");
        let fd = file.as_raw_fd();
        assert_eq!(fd_path(fd), Some(file_path.clone()));
        // Reading through the same fd used by the gate must not break the
        // resolution.
        let mut content = String::new();
        let mut reader = BufReader::new(&file);
        reader.seek(SeekFrom::Start(0)).expect("seek");
        reader.read_to_string(&mut content).expect("read");
        assert_eq!(content, "x");
        assert_eq!(fd_path(fd), Some(file_path));
    }

    #[test]
    fn worker_model_state_flips_ml_eligibility() {
        let dir = temp_dir("mlready");
        let target = dir.join("any.bin");
        std::fs::write(&target, b"any bytes").expect("write");
        let file = std::fs::File::open(&target).expect("open");

        let socket = dir.join("worker.sock");
        spawn_worker(&socket, Some(true));
        wait_for_socket(&socket);

        let fd: OwnedFd = file.into();
        let engine = MockExecEngine::new(vec![ExecEvent {
            pid: 4343,
            fd: Some(fd),
        }]);
        let (engine, _answers) = engine;
        let audit = Arc::new(AuditLog::open(&dir.join("events.jsonl")).expect("audit"));
        let state = Arc::new(DaemonState::new(
            ProtectionMode::Enforce,
            SecurityProfile::Balanced,
        ));
        state.set_sensor_active(true);
        let worker = WorkerEndpoint::new(socket, std::time::Duration::from_secs(5));
        let mut gate = Gate::new(
            Box::new(engine),
            worker,
            audit,
            state.clone(),
            // The gate starts uncalibrated; the worker's answer must
            // rebuild the policy without a restart.
            crate::build_policy(ProtectionMode::Enforce, SecurityProfile::Balanced, false),
            ProtectionMode::Enforce,
            SecurityProfile::Balanced,
            16,
            4_000,
            64 * 1024 * 1024,
            None,
            dir.join("quarantine"),
        );

        assert!(!state.ml_ready(), "starts uncalibrated");
        assert!(
            gate.run_once().expect("one event"),
            "gate handled the event"
        );
        assert!(
            state.ml_ready(),
            "a verified calibrated bundle in the worker answer must flip ML eligibility"
        );
    }

    /// Issue #13 regression: rewriting a file with the same size and
    /// forging `mtime` back via `utimens` must not hit `meta_hash_cache`.
    /// The kernel bumps `ctime` on the rewrite and on the `utimens` call
    /// itself, and `ctime` is unforgeable without `CAP_SYS_TIME`, so the
    /// second evaluation re-hashes the current bytes and re-scans them.
    #[test]
    fn utimens_mtime_forgery_does_not_bypass_rescan() {
        let dir = temp_dir("utimens");
        let target = dir.join("suspect.bin");
        std::fs::write(&target, b"AAAAAAAA").expect("write");
        let original_mtime_ns = {
            use std::os::unix::fs::MetadataExt;
            let meta = std::fs::metadata(&target).expect("meta");
            meta.mtime() * 1_000_000_000 + meta.mtime_nsec()
        };

        let socket = dir.join("worker.sock");
        let served = spawn_counting_worker(&socket);
        wait_for_socket(&socket);

        // Two exec events for the same path; the attack lands between them.
        // Audit mode: the verdict is cached but nothing is quarantined, so
        // the path survives for the second scan.
        let fd1: OwnedFd = std::fs::File::open(&target).expect("open 1").into();
        let fd2: OwnedFd = std::fs::File::open(&target).expect("open 2").into();
        let (engine, _answers) = MockExecEngine::new(vec![
            ExecEvent {
                pid: 1001,
                fd: Some(fd1),
            },
            ExecEvent {
                pid: 1002,
                fd: Some(fd2),
            },
        ]);
        let audit = Arc::new(AuditLog::open(&dir.join("events.jsonl")).expect("audit"));
        let state = Arc::new(DaemonState::new(
            ProtectionMode::Audit,
            SecurityProfile::Balanced,
        ));
        state.set_sensor_active(true);
        let worker = WorkerEndpoint::new(socket, std::time::Duration::from_secs(5));
        let mut gate = Gate::new(
            Box::new(engine),
            worker,
            audit,
            state,
            crate::build_policy(ProtectionMode::Audit, SecurityProfile::Balanced, true),
            ProtectionMode::Audit,
            SecurityProfile::Balanced,
            16,
            4_000,
            64 * 1024 * 1024,
            None,
            dir.join("quarantine"),
        );

        // Scan 1 fills the meta hash cache and the verdict cache under
        // sha256("AAAAAAAA").
        assert!(gate.run_once().expect("first event"));
        assert_eq!(served.load(std::sync::atomic::Ordering::SeqCst), 1);

        // The attack: same-size rewrite, then `mtime` forged back to the
        // original value. The wall-clock pause makes the ctime bump
        // deterministic even on coarse-timestamp filesystems.
        std::thread::sleep(std::time::Duration::from_millis(20));
        {
            let mut file = std::fs::OpenOptions::new()
                .write(true)
                .truncate(true)
                .open(&target)
                .expect("rewrite");
            file.write_all(b"BBBBBBBB").expect("write new content");
            file.set_times(std::fs::FileTimes::new().set_modified(
                std::time::SystemTime::UNIX_EPOCH
                    + std::time::Duration::from_nanos(original_mtime_ns as u64),
            ))
            .expect("forge mtime back");
        }
        // Sanity: the forgery really restored mtime (the bypass premise).
        let after = fd_wire_meta(&std::fs::File::open(&target).expect("reopen")).expect("meta");
        assert_eq!(after.mtime_ns, original_mtime_ns);

        // Scan 2 must re-hash and re-scan: no cache hit, the worker served
        // a second job, and the audit record carries the hash of the
        // *current* bytes. Pre-fix this was a meta_hash_cache hit followed
        // by a cached ALLOW without any worker contact.
        assert!(gate.run_once().expect("second event"));
        assert_eq!(
            served.load(std::sync::atomic::Ordering::SeqCst),
            2,
            "the forged mtime must not spare the second scan"
        );
        let events = gate.audit.newest(2).expect("audit");
        let second = &events[0];
        assert!(
            !second.cached,
            "the verdict must not come from the content cache"
        );
        let expected_sha = format!("sha256:{:x}", Sha256::digest(b"BBBBBBBB"));
        assert_eq!(
            second.sha256.as_deref(),
            Some(expected_sha.as_str()),
            "the recorded hash must be of the rewritten content"
        );
    }

    /// Issue #13: a descriptor the daemon cannot clone is an audited
    /// degrade note, never a panic (the previous `.expect("fd is valid")`
    /// panicked on foreign input).
    #[test]
    fn quarantine_with_unclonable_fd_is_audited_not_panicked() {
        use std::os::fd::FromRawFd;
        let dir = temp_dir("qclone");
        let target = dir.join("mal.bin");
        std::fs::write(&target, b"evil bytes").expect("write");
        let file = std::fs::File::open(&target).expect("open");
        let (gate, _fixture) = blocking_gate(&dir, file, dir.join("quarantine"));

        // A descriptor number nothing can hold: `try_clone` fails with
        // EBADF. `forget` keeps Drop from closing a number we never owned.
        let bogus = unsafe { OwnedFd::from_raw_fd(i32::MAX - 42) };
        let verdict = ScanEvidence {
            shadow: None,
            decision: Decision::KnownVariant,
            direct_malicious_probability: None,
            unknown_score: None,
            neighbors: Vec::new(),
            degraded: false,
            reason_codes: vec![ReasonCode::KnownFamilyMatch],
        };
        let sha = format!("sha256:{}", "ab".repeat(32));
        let note = quarantine_blocked(
            &gate.env.quarantine_dir,
            &bogus,
            Some(target.as_path()),
            Some(sha.as_str()),
            None,
            &verdict,
            "ev_00000001",
        )
        .expect("an audit note is returned, not a panic");
        std::mem::forget(bogus);
        assert!(
            note.contains("quarantine failed") && note.contains("cloning the event fd"),
            "the note must describe the clone failure: {note}"
        );
    }

    #[test]
    fn worker_lost_is_audited_once_per_outage_and_restored_on_recovery() {
        let dir = temp_dir("worker-lost-dedup");
        let target = dir.join("prog.bin");
        std::fs::write(&target, b"program bytes").expect("write");

        let socket = dir.join("missing-worker.sock");
        let open_event = |pid: i32| ExecEvent {
            pid,
            fd: Some(std::fs::File::open(&target).expect("open").into()),
        };
        let (engine, _answers) = MockExecEngine::new(vec![
            open_event(1),
            open_event(2),
            open_event(3),
            open_event(4),
        ]);
        let audit = Arc::new(AuditLog::open(&dir.join("events.jsonl")).expect("audit"));
        let state = Arc::new(DaemonState::new(
            ProtectionMode::Audit,
            SecurityProfile::Balanced,
        ));
        state.set_sensor_active(true);
        let worker = WorkerEndpoint::new(socket.clone(), std::time::Duration::from_secs(5));
        let mut gate = Gate::new(
            Box::new(engine),
            worker,
            audit.clone(),
            state.clone(),
            crate::build_policy(ProtectionMode::Audit, SecurityProfile::Balanced, false),
            ProtectionMode::Audit,
            SecurityProfile::Balanced,
            16,
            4_000,
            64 * 1024 * 1024,
            None,
            dir.join("quarantine"),
        );

        // Three failed scans while the socket is absent must emit only one
        // WorkerLost event (with non-PROTECTED state) plus three ExecScans.
        for _ in 0..3 {
            assert!(gate.run_once().expect("degraded event"));
        }
        let events = audit.newest(20).expect("audit");
        let lost: Vec<_> = events
            .iter()
            .filter(|e| e.kind == AuditEventKind::WorkerLost)
            .collect();
        assert_eq!(lost.len(), 1, "one WorkerLost per outage, not one per exec");
        assert_eq!(
            lost[0].protection_state,
            komainu_av_core::ProtectionState::Unprotected
        );
        assert!(lost[0].degraded);
        assert_eq!(
            events
                .iter()
                .filter(|e| e.kind == AuditEventKind::ExecScan)
                .count(),
            3
        );

        // Once a worker binds and serves one scan, WorkerRestored is recorded
        // and protection returns to Protected.
        spawn_worker(&socket, Some(true));
        wait_for_socket(&socket);
        assert!(gate.run_once().expect("recovered event"));
        let events = audit.newest(20).expect("audit");
        let restored: Vec<_> = events
            .iter()
            .filter(|e| e.kind == AuditEventKind::WorkerRestored)
            .collect();
        assert_eq!(restored.len(), 1, "recovery logs WorkerRestored once");
        assert_eq!(
            restored[0].protection_state,
            komainu_av_core::ProtectionState::Protected
        );
        assert_eq!(
            state.protection().0,
            komainu_av_core::ProtectionState::Protected
        );

        std::fs::remove_dir_all(&dir).ok();
    }

    /// Regression for the quadratic `CACHE_HIT` growth bug found in production:
    /// repeated cached executions of the same binary must keep exactly one
    /// `CACHE_HIT` reason code per audit record, never accumulate duplicates.
    #[test]
    fn repeated_cache_hits_never_duplicate_cache_hit_reason_code() {
        let dir = temp_dir("cache-hit-dedup");
        let target = dir.join("hot.bin");
        std::fs::write(&target, b"hot binary content").expect("write");

        let socket = dir.join("worker.sock");
        let served = spawn_counting_worker(&socket);
        wait_for_socket(&socket);

        let events_in: Vec<ExecEvent> = (1..=10)
            .map(|pid| ExecEvent {
                pid,
                fd: Some(std::fs::File::open(&target).expect("open").into()),
            })
            .collect();
        let (engine, _answers) = MockExecEngine::new(events_in);
        let audit = Arc::new(AuditLog::open(&dir.join("events.jsonl")).expect("audit"));
        let state = Arc::new(DaemonState::new(
            ProtectionMode::Audit,
            SecurityProfile::Balanced,
        ));
        state.set_sensor_active(true);
        let worker = WorkerEndpoint::new(socket, std::time::Duration::from_secs(5));
        let mut gate = Gate::new(
            Box::new(engine),
            worker,
            audit.clone(),
            state,
            crate::build_policy(ProtectionMode::Audit, SecurityProfile::Balanced, false),
            ProtectionMode::Audit,
            SecurityProfile::Balanced,
            16,
            4_000,
            64 * 1024 * 1024,
            None,
            dir.join("quarantine"),
        );

        for _ in 0..10 {
            assert!(gate.run_once().expect("event"));
        }
        assert_eq!(
            served.load(std::sync::atomic::Ordering::SeqCst),
            1,
            "worker runs once; the remaining 9 executions are cache hits"
        );

        let recorded = audit.newest(20).expect("audit");
        assert_eq!(recorded.len(), 10);
        // Newest 9 are cache hits: each must carry exactly one CacheHit code.
        for event in &recorded[..9] {
            assert!(event.cached);
            let count = event
                .reason_codes
                .iter()
                .filter(|r| **r == ReasonCode::CacheHit)
                .count();
            assert_eq!(
                count, 1,
                "repeated cache hit must carry exactly one CACHE_HIT, got {count}"
            );
            let ev = event.evidence.as_ref().expect("evidence");
            let ev_count = ev
                .reason_codes
                .iter()
                .filter(|r| **r == ReasonCode::CacheHit)
                .count();
            assert_eq!(ev_count, 1);
        }
        // Oldest is the fresh scan: zero CacheHit codes.
        assert!(!recorded[9].cached);
        assert!(!recorded[9].reason_codes.contains(&ReasonCode::CacheHit));

        std::fs::remove_dir_all(&dir).ok();
    }

    /// Proves that cached executions on the fast gate thread are answered
    /// immediately without waiting behind a slow cold scan running on the
    /// background pool.
    #[test]
    fn cached_exec_answers_immediately_while_slow_scan_blocks() {
        let dir = temp_dir("concurrent-fast-path");
        let fast_bin = dir.join("fast.bin");
        let slow_bin = dir.join("slow.bin");
        std::fs::write(&fast_bin, b"fast cached binary").expect("write fast");
        std::fs::write(&slow_bin, b"slow uncached binary").expect("write slow");

        let socket = dir.join("worker.sock");
        let sock_clone = socket.clone();
        // Fake worker: 1st request (fast.bin) answers immediately; 2nd request
        // (slow.bin) sleeps 350 ms to simulate a large cold scan.
        std::thread::spawn(move || {
            let listener = std::os::unix::net::UnixListener::bind(&sock_clone).expect("bind");
            for (idx, stream) in listener.incoming().enumerate() {
                let Ok(stream) = stream else { continue };
                if idx == 1 {
                    std::thread::sleep(std::time::Duration::from_millis(350));
                }
                serve_known_variant(stream, Some(true));
            }
        });
        wait_for_socket(&socket);

        let f1: OwnedFd = std::fs::File::open(&fast_bin).expect("open f1").into();
        let f2: OwnedFd = std::fs::File::open(&slow_bin).expect("open f2").into();
        let f3: OwnedFd = std::fs::File::open(&fast_bin).expect("open f3").into();
        let fd_f1 = f1.as_raw_fd();
        let fd_f2 = f2.as_raw_fd();
        let fd_f3 = f3.as_raw_fd();

        let (engine, answers) = MockExecEngine::new_concurrent(vec![
            ExecEvent {
                pid: 1,
                fd: Some(f1),
            },
            ExecEvent {
                pid: 2,
                fd: Some(f2),
            },
            ExecEvent {
                pid: 3,
                fd: Some(f3),
            },
        ]);
        let audit = Arc::new(AuditLog::open(&dir.join("events.jsonl")).expect("audit"));
        let state = Arc::new(DaemonState::new(
            ProtectionMode::Audit,
            SecurityProfile::Balanced,
        ));
        state.set_sensor_active(true);
        let worker = WorkerEndpoint::new(socket, std::time::Duration::from_secs(5));
        let mut gate = Gate::new(
            Box::new(engine),
            worker,
            audit.clone(),
            state,
            crate::build_policy(ProtectionMode::Audit, SecurityProfile::Balanced, false),
            ProtectionMode::Audit,
            SecurityProfile::Balanced,
            16,
            4_000,
            64 * 1024 * 1024,
            None,
            dir.join("quarantine"),
        );
        gate.enable_concurrent_pool(2);

        // Event 1: cold scan of fast.bin; wait until cached.
        assert!(gate.run_once().expect("ev1"));
        let a1 = answers
            .recv_timeout(std::time::Duration::from_secs(5))
            .expect("a1");
        assert_eq!(a1, (fd_f1, true));

        // Event 2: cold scan of slow.bin dispatched to background pool (does
        // not block run_once!).
        let t0 = std::time::Instant::now();
        assert!(gate.run_once().expect("ev2"));
        // Event 3: cached fast.bin must answer immediately on the fast thread
        // BEFORE slow.bin's 350 ms sleep completes.
        assert!(gate.run_once().expect("ev3"));
        let a_next = answers
            .recv_timeout(std::time::Duration::from_secs(5))
            .expect("fast answer");
        let fast_elapsed = t0.elapsed();
        assert_eq!(
            a_next,
            (fd_f3, true),
            "cached fast.bin must overtake slow.bin"
        );
        assert!(
            fast_elapsed < std::time::Duration::from_millis(200),
            "cached exec waited too long: {fast_elapsed:?}"
        );

        // Slow scan finishes cleanly afterwards.
        let a_slow = answers
            .recv_timeout(std::time::Duration::from_secs(5))
            .expect("slow answer");
        assert_eq!(a_slow, (fd_f2, true));

        drop(gate);
        std::fs::remove_dir_all(&dir).ok();
    }

    /// Files larger than `DAEMON_PREHASH_MAX_BYTES` skip redundant daemon-side
    /// SHA-256 on first scan and populate `meta_hash_cache` + `ContentCache`
    /// from the worker's verified `sha256`.
    #[test]
    fn large_unknown_inode_caches_worker_sha256_without_rescan() {
        let dir = temp_dir("large-no-prehash");
        let big = dir.join("big.bin");
        let payload = vec![0x5au8; (DAEMON_PREHASH_MAX_BYTES as usize) + 65_536];
        std::fs::write(&big, &payload).expect("write big");

        let socket = dir.join("worker.sock");
        let served = spawn_counting_worker(&socket);
        wait_for_socket(&socket);

        let f1: OwnedFd = std::fs::File::open(&big).expect("open 1").into();
        let f2: OwnedFd = std::fs::File::open(&big).expect("open 2").into();
        let (engine, _answers) = MockExecEngine::new(vec![
            ExecEvent {
                pid: 10,
                fd: Some(f1),
            },
            ExecEvent {
                pid: 11,
                fd: Some(f2),
            },
        ]);
        let audit = Arc::new(AuditLog::open(&dir.join("events.jsonl")).expect("audit"));
        let state = Arc::new(DaemonState::new(
            ProtectionMode::Audit,
            SecurityProfile::Balanced,
        ));
        state.set_sensor_active(true);
        let worker = WorkerEndpoint::new(socket, std::time::Duration::from_secs(5));
        let mut gate = Gate::new(
            Box::new(engine),
            worker,
            audit.clone(),
            state,
            crate::build_policy(ProtectionMode::Audit, SecurityProfile::Balanced, false),
            ProtectionMode::Audit,
            SecurityProfile::Balanced,
            16,
            4_000,
            64 * 1024 * 1024,
            None,
            dir.join("quarantine"),
        );

        assert!(gate.run_once().expect("first big scan"));
        assert!(gate.run_once().expect("second big scan"));
        assert_eq!(
            served.load(std::sync::atomic::Ordering::SeqCst),
            1,
            "second execution of large file must hit cache via worker-supplied sha256"
        );
        let events = audit.newest(5).expect("audit");
        assert!(events[0].cached);
        assert!(!events[1].cached);
        assert!(events[0].sha256.is_some());
        assert_eq!(events[0].sha256, events[1].sha256);

        std::fs::remove_dir_all(&dir).ok();
    }

    fn serve_benign(mut stream: std::os::unix::net::UnixStream) {
        let request: WorkerRequest = match read_frame_as(&mut stream) {
            Ok(request) => request,
            Err(_) => return,
        };
        let evidence = ScanEvidence {
            shadow: None,
            decision: Decision::BenignSimilar,
            direct_malicious_probability: None,
            unknown_score: None,
            neighbors: vec![Neighbor {
                reference_id: "ben-001".to_owned(),
                family_or_project: "coreutils".to_owned(),
                label: ReferenceLabel::Benign,
                similarity: Score::new(0.95).expect("valid"),
            }],
            degraded: false,
            reason_codes: vec![ReasonCode::BenignNeighborDominant],
        };
        let response = WorkerResponse::Scanned {
            schema_version: SCHEMA_VERSION,
            request_id: request.request_id.clone(),
            sha256: format!("sha256:{}", "1c".repeat(32)),
            ssdeep: "24:CCCC:DDDD".to_owned(),
            size: 64,
            evidence,
            index_epoch: 1,
            model_digest: ModelDigest::new(format!("sha256:{}", "0b".repeat(32))).expect("valid"),
            feature_schema: "ssdeep-v1".to_owned(),
            calibrated: Some(true),
            enforce_eligible: Some(true),
            store_score: None,
        };
        let frame = frame::encode_frame(&response).expect("encode");
        stream.write_all(&frame).expect("answer");
    }

    /// Repeated cached benign hits of the same `(sha256, path)` coalesce within
    /// the configured window and report the suppressed count once the window
    /// expires, while a different path with identical content logs immediately
    /// and alarms are never coalesced.
    #[test]
    fn cached_benign_audit_coalesces_identical_path_and_reports_count() {
        let dir = temp_dir("audit-coalesce");
        let target_a = dir.join("a.bin");
        let target_b = dir.join("b.bin");
        std::fs::write(&target_a, b"shared benign payload").expect("write a");
        std::fs::write(&target_b, b"shared benign payload").expect("write b");

        let socket = dir.join("worker.sock");
        let sock_clone = socket.clone();
        std::thread::spawn(move || {
            let listener = std::os::unix::net::UnixListener::bind(&sock_clone).expect("bind");
            for stream in listener.incoming().flatten() {
                serve_benign(stream);
            }
        });
        wait_for_socket(&socket);

        let open_ev = |pid: i32, path: &std::path::Path| ExecEvent {
            pid,
            fd: Some(std::fs::File::open(path).expect("open").into()),
        };
        let (engine, _answers) = MockExecEngine::new(vec![
            open_ev(1, &target_a),
            open_ev(2, &target_a),
            open_ev(3, &target_a),
            open_ev(4, &target_a),
            open_ev(5, &target_b),
            open_ev(6, &target_a),
        ]);
        let audit = Arc::new(AuditLog::open(&dir.join("events.jsonl")).expect("audit"));
        let state = Arc::new(DaemonState::new(
            ProtectionMode::Audit,
            SecurityProfile::Balanced,
        ));
        state.set_sensor_active(true);
        let worker = WorkerEndpoint::new(socket, std::time::Duration::from_secs(5));
        let mut gate = Gate::new(
            Box::new(engine),
            worker,
            audit.clone(),
            state,
            crate::build_policy(ProtectionMode::Audit, SecurityProfile::Balanced, false),
            ProtectionMode::Audit,
            SecurityProfile::Balanced,
            16,
            4_000,
            64 * 1024 * 1024,
            None,
            dir.join("quarantine"),
        );
        gate.set_cached_audit_coalesce(Some(Duration::from_millis(80)));

        // Event 1: cold scan of target_a -> logged.
        assert!(gate.run_once().expect("ev1"));
        // Events 2..=4: immediate cached replays of target_a -> suppressed.
        for _ in 0..3 {
            assert!(gate.run_once().expect("suppressed cached replay"));
        }
        assert_eq!(
            audit.newest(20).expect("audit").len(),
            1,
            "identical cached benign hits within window must coalesce"
        );

        // Event 5: same sha256 at a distinct path (target_b) -> logged immediately.
        assert!(gate.run_once().expect("ev5 distinct path"));
        let after_b = audit.newest(20).expect("audit");
        assert_eq!(after_b.len(), 2, "distinct path must log immediately");
        assert!(after_b[0].cached);
        assert_eq!(after_b[0].path.as_deref(), target_b.to_str());

        // Wait past the coalesce window; next replay of target_a must log with
        // the suppressed count.
        std::thread::sleep(Duration::from_millis(100));
        assert!(gate.run_once().expect("ev6 after window"));
        let after_window = audit.newest(20).expect("audit");
        assert_eq!(after_window.len(), 3);
        let detail = after_window[0]
            .detail
            .as_deref()
            .expect("summary detail expected");
        assert!(
            detail.contains("suppressed 3 identical cached hits"),
            "unexpected coalesce detail: {detail}"
        );

        // Sanity: alarms are NEVER coalesced even when coalescing is enabled.
        let alarm_dir = temp_dir("audit-coalesce-alarm");
        let alarm_bin = alarm_dir.join("alarm.bin");
        std::fs::write(&alarm_bin, b"alarm payload").expect("write alarm");
        let alarm_sock = alarm_dir.join("worker.sock");
        spawn_worker(&alarm_sock, Some(true));
        wait_for_socket(&alarm_sock);
        let (a_engine, _a_answers) = MockExecEngine::new(vec![
            open_ev(10, &alarm_bin),
            open_ev(11, &alarm_bin),
            open_ev(12, &alarm_bin),
        ]);
        let a_audit = Arc::new(AuditLog::open(&alarm_dir.join("events.jsonl")).expect("audit"));
        let a_state = Arc::new(DaemonState::new(
            ProtectionMode::Audit,
            SecurityProfile::Balanced,
        ));
        a_state.set_sensor_active(true);
        let mut a_gate = Gate::new(
            Box::new(a_engine),
            WorkerEndpoint::new(alarm_sock, std::time::Duration::from_secs(5)),
            a_audit.clone(),
            a_state,
            crate::build_policy(ProtectionMode::Audit, SecurityProfile::Balanced, false),
            ProtectionMode::Audit,
            SecurityProfile::Balanced,
            16,
            4_000,
            64 * 1024 * 1024,
            None,
            alarm_dir.join("quarantine"),
        );
        a_gate.set_cached_audit_coalesce(Some(Duration::from_secs(60)));
        for _ in 0..3 {
            assert!(a_gate.run_once().expect("alarm event"));
        }
        assert_eq!(
            a_audit.newest(10).expect("alarm audit").len(),
            3,
            "alarm verdicts must never be coalesced"
        );

        std::fs::remove_dir_all(&dir).ok();
        std::fs::remove_dir_all(&alarm_dir).ok();
    }

    /// Four concurrent cold executions of the same uncached binary on a
    /// 4-thread scan pool must trigger only ONE worker scan via single-flight
    /// deduplication while answering all four executions promptly.
    #[test]
    fn single_flight_deduplicates_concurrent_cold_scans_of_same_binary() {
        let dir = temp_dir("single-flight");
        let big = dir.join("concurrent.bin");
        let payload = vec![0x3cu8; (DAEMON_PREHASH_MAX_BYTES as usize) + 32_768];
        std::fs::write(&big, &payload).expect("write concurrent bin");

        let socket = dir.join("worker.sock");
        let sock_clone = socket.clone();
        let served = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let served_worker = Arc::clone(&served);
        // Multi-threaded slow worker (180 ms per scan): without single-flight
        // all 4 pool threads would hit this worker concurrently (served == 4).
        std::thread::spawn(move || {
            let listener = std::os::unix::net::UnixListener::bind(&sock_clone).expect("bind");
            for stream in listener.incoming() {
                let Ok(stream) = stream else { continue };
                let counter = Arc::clone(&served_worker);
                std::thread::spawn(move || {
                    counter.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                    std::thread::sleep(Duration::from_millis(180));
                    serve_benign(stream);
                });
            }
        });
        wait_for_socket(&socket);

        let fds: Vec<OwnedFd> = (0..4)
            .map(|_| std::fs::File::open(&big).expect("open").into())
            .collect();
        let raw_fds: Vec<i32> = fds.iter().map(AsRawFd::as_raw_fd).collect();
        let events: Vec<ExecEvent> = fds
            .into_iter()
            .enumerate()
            .map(|(idx, fd)| ExecEvent {
                pid: 2000 + idx as i32,
                fd: Some(fd),
            })
            .collect();

        let (engine, answers) = MockExecEngine::new_concurrent(events);
        let audit = Arc::new(AuditLog::open(&dir.join("events.jsonl")).expect("audit"));
        let state = Arc::new(DaemonState::new(
            ProtectionMode::Audit,
            SecurityProfile::Balanced,
        ));
        state.set_sensor_active(true);
        let worker = WorkerEndpoint::new(socket, Duration::from_secs(5));
        let mut gate = Gate::new(
            Box::new(engine),
            worker,
            audit.clone(),
            state,
            crate::build_policy(ProtectionMode::Audit, SecurityProfile::Balanced, false),
            ProtectionMode::Audit,
            SecurityProfile::Balanced,
            16,
            4_000,
            64 * 1024 * 1024,
            None,
            dir.join("quarantine"),
        );
        gate.enable_concurrent_pool(4);

        for _ in 0..4 {
            assert!(gate.run_once().expect("dispatch cold event"));
        }

        let mut answered_fds = Vec::new();
        for _ in 0..4 {
            let (fd_num, allow) = answers
                .recv_timeout(Duration::from_secs(5))
                .expect("answer");
            assert!(allow);
            answered_fds.push(fd_num);
        }
        answered_fds.sort_unstable();
        let mut expected_fds = raw_fds;
        expected_fds.sort_unstable();
        assert_eq!(answered_fds, expected_fds);
        assert_eq!(
            served.load(std::sync::atomic::Ordering::SeqCst),
            1,
            "single-flight must collapse 4 concurrent cold scans of the same inode into 1 worker call"
        );

        drop(gate);
        std::fs::remove_dir_all(&dir).ok();
    }
}
