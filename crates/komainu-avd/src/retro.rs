//! Retro rescan (zpětné přeskenování) of recently scanned files.
//!
//! A file can run before its malware relatives reach the reference store.
//! The gate therefore hands every fresh scan (SHA-256, ssdeep digest, path,
//! decision, epoch, model) to this thread through a bounded queue; the
//! thread keeps them in the [`SeenJournal`] in `storage.database`.
//!
//! Every `retro.check_interval_s` the thread compares the store epoch (and
//! the model the worker reported) with its last pass. When they moved, it
//! sends the files seen within `retro.retention_days` whose retro verdict
//! belongs to an older epoch or model to the worker in batches
//! ([`komainu_av_proto::DigestClassifyRequest`]: the digest, the outstanding
//! alarm and the first store probability; no path, no descriptor). Each
//! batch holds the worker for at most `retro.batch_budget_ms`, with
//! `retro.batch_pause_ms` between batches, so live execution scans wait at
//! most one batch.
//!
//! The worker applies the retro rule of the bundle (`komainu_av_ml::retro`:
//! the live alarm rule, a rising store probability, hysteresis before an
//! alarm is withdrawn) and answers with a [`RetroChange`]; this thread only
//! records it. Outcomes, all in the audit log:
//!
//! - [`AuditEventKind::RetroDetection`]: no outstanding alarm, an alarm now
//!   (`KNOWN_VARIANT` or `DIRECT_SUSPICIOUS`, or the rising-score rule).
//!   The file has already run, so this is an alert; nothing is blocked or
//!   moved. Its next execution is scanned afresh (the verdict cache is
//!   bound to the epoch) and the policy acts then.
//! - [`AuditEventKind::RetroCleared`]: an outstanding alarm whose evidence
//!   fell clearly below the alarm level (benign references or a revocation
//!   arrived).
//! - [`AuditEventKind::RetroPass`]: one summary per pass that checked
//!   anything, or why a pass stopped. A stopped pass is retried at the next
//!   check; its error stays visible in `komainu-av doctor` until a pass
//!   succeeds.
//!
//! Measured value (report 39, temporal protocol 2026): rescanning against
//! the store one day later catches 3.6 percentage points more malware than
//! the scan-time verdict, seven days later 5.5 points, for one extra false
//! alarm on 82.6 thousand benign files. The rising-score rule adds 37–44 %
//! more retro detections at no extra benign alarm (report 50).

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::mpsc::{Receiver, RecvTimeoutError, SyncSender, TryRecvError, TrySendError};
use std::sync::Arc;
use std::time::{Duration, Instant};

use komainu_av_core::{RetroChange, RetroConfig};
use komainu_av_proto::{
    AuditEventKind, DigestClassifyRequest, ModelDigest, RetroItem, RetroVerdict, WorkerResponse,
    MAX_CLASSIFY_DIGESTS, SCHEMA_VERSION,
};
use komainu_av_store::seen::{SeenCheck, SeenEntry, SeenJournal, SeenScan, SeenTouch};
use komainu_av_store::ReferenceStore;

use crate::audit::AuditLog;
use crate::state::DaemonState;
use crate::worker::WorkerEndpoint;

/// Capacity of the queue from the gate. A full queue drops observations
/// (counted in `komainu-av doctor`) instead of slowing executions down.
const OBSERVATION_QUEUE: usize = 4096;

/// Timeout of one retro batch: it may wait behind a live scan and behind
/// the worker rebuilding its view after a large store update.
const RETRO_WORKER_TIMEOUT: Duration = Duration::from_secs(30);

/// How often queued observations are written to the journal.
const FLUSH_INTERVAL: Duration = Duration::from_secs(1);

/// Minimum spacing between SQLite `last_seen_ms` touch updates for the same
/// `sha256` (10 minutes). Retention is measured in days (default 30), so
/// coalescing hot-binary touches eliminates > 99 % of WAL write churn.
const TOUCH_COALESCE_MS: i64 = 10 * 60 * 1000;

/// Cap on the in-memory touch-coalescing map.
const MAX_TOUCH_TRACKED: usize = 16_384;

const DAY_MS: i64 = 86_400_000;

/// What the gate reports about one execution.
#[derive(Debug, Clone, PartialEq)]
pub enum Observation {
    /// A fresh worker verdict.
    Scanned(SeenScan),
    /// A replayed cached verdict.
    Touched(SeenTouch),
}

/// The gate's end of the queue.
#[derive(Clone)]
pub struct RetroSink {
    tx: SyncSender<Observation>,
    state: Arc<DaemonState>,
}

impl RetroSink {
    /// Queues one observation without ever blocking.
    pub fn observe(&self, observation: Observation) {
        if let Err(TrySendError::Full(_)) = self.tx.try_send(observation) {
            self.state.update_retro(|r| r.dropped_observations += 1);
        }
    }
}

/// Creates the queue between the gate and the retro thread.
pub fn channel(state: Arc<DaemonState>) -> (RetroSink, Receiver<Observation>) {
    let (tx, rx) = std::sync::mpsc::sync_channel(OBSERVATION_QUEUE);
    (RetroSink { tx, state }, rx)
}

/// Result of one retro pass.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PassSummary {
    /// Reference epoch the files were checked against.
    pub epoch: u64,
    /// Files re-classified.
    pub checked: usize,
    /// New alarms.
    pub detections: usize,
    /// Withdrawn alarms.
    pub cleared: usize,
    /// Journal entries dropped (retention, cap).
    pub pruned: usize,
    /// Wall time of the pass.
    pub elapsed_ms: u64,
}

impl PassSummary {
    fn detail(&self) -> String {
        format!(
            "retro pass at reference epoch {}: {} files checked, {} new alarms, {} alarms withdrawn, {} journal entries expired, {} ms",
            self.epoch, self.checked, self.detections, self.cleared, self.pruned, self.elapsed_ms
        )
    }
}

/// The retro rescan thread.
pub struct RetroScanner {
    config: RetroConfig,
    journal: SeenJournal,
    worker: WorkerEndpoint,
    worker_timeout: Duration,
    audit: Arc<AuditLog>,
    state: Arc<DaemonState>,
    store_path: PathBuf,
    store: Option<ReferenceStore>,
    rx: Receiver<Observation>,
    pending_scans: Vec<SeenScan>,
    pending_touches: Vec<SeenTouch>,
    /// Last `seen_at_ms` flushed to SQLite per `sha256`, to coalesce repeated
    /// cache-hit touches of hot binaries.
    last_touch_flushed: HashMap<String, i64>,
    /// Store epoch of the last completed pass and the model the gate had
    /// reported at that time. A new bundle shows up as a new gate model;
    /// the baseline's model digest follows the epoch, so the worker's own
    /// answer cannot serve as the trigger.
    last_pass: Option<(u64, String)>,
    requests: u64,
}

impl RetroScanner {
    /// Opens the journal at `journal_path`; the reference store is opened
    /// read-only on demand (it may appear after the daemon started).
    ///
    /// # Errors
    ///
    /// A message when the journal cannot be opened.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        config: RetroConfig,
        journal_path: &std::path::Path,
        store_path: PathBuf,
        rx: Receiver<Observation>,
        worker: WorkerEndpoint,
        audit: Arc<AuditLog>,
        state: Arc<DaemonState>,
    ) -> Result<Self, String> {
        let journal = SeenJournal::open(journal_path)
            .map_err(|err| format!("retro journal {}: {err}", journal_path.display()))?;
        Self::with_journal(config, journal, store_path, rx, worker, audit, state)
    }

    /// Like [`RetroScanner::new`] over an already opened journal (tests).
    ///
    /// # Errors
    ///
    /// A message when the journal cannot be read.
    #[allow(clippy::too_many_arguments)]
    pub fn with_journal(
        config: RetroConfig,
        journal: SeenJournal,
        store_path: PathBuf,
        rx: Receiver<Observation>,
        worker: WorkerEndpoint,
        audit: Arc<AuditLog>,
        state: Arc<DaemonState>,
    ) -> Result<Self, String> {
        let entries = journal.len().map_err(|err| err.to_string())?;
        state.update_retro(|r| {
            r.enabled = true;
            r.journal_entries = entries;
        });
        Ok(Self {
            config,
            journal,
            worker,
            worker_timeout: RETRO_WORKER_TIMEOUT,
            audit,
            state,
            store_path,
            store: None,
            rx,
            pending_scans: Vec::new(),
            pending_touches: Vec::new(),
            last_touch_flushed: HashMap::new(),
            last_pass: None,
            requests: 0,
        })
    }

    /// Runs until the gate side of the queue is gone (daemon shutdown):
    /// journal writes at most every [`FLUSH_INTERVAL`], a store check every
    /// `retro.check_interval_s`. The first check comes one interval after
    /// the start (the worker may still be loading its view) and catches up
    /// on updates that arrived while the daemon was down.
    pub fn run(mut self) {
        let interval = Duration::from_secs(self.config.check_interval_s);
        let mut next_check = Instant::now() + interval;
        let mut last_flush = Instant::now();
        loop {
            let now = Instant::now();
            let wait = next_check
                .saturating_duration_since(now)
                .min(FLUSH_INTERVAL.saturating_sub(last_flush.elapsed()));
            let connected = self.wait_and_drain(wait);
            if !connected || last_flush.elapsed() >= FLUSH_INTERVAL {
                self.flush_or_record();
                last_flush = Instant::now();
            }
            if !connected {
                return;
            }
            if Instant::now() >= next_check {
                self.tick(crate::audit::timestamp_ms());
                next_check = Instant::now() + interval;
            }
        }
    }

    /// One check: runs a pass when the store epoch or the model moved and
    /// records the outcome. Returns the summary of a pass that ran.
    pub fn tick(&mut self, now_ms: i64) -> Option<PassSummary> {
        if !self.pass_due() {
            return None;
        }
        match self.pass(now_ms) {
            Ok(summary) => {
                let entries = self.journal.len().unwrap_or(0);
                self.state.update_retro(|r| {
                    r.journal_entries = entries;
                    r.last_error = None;
                    if summary.checked > 0 || summary.pruned > 0 {
                        r.last_pass = Some(summary.detail());
                    }
                });
                if summary.checked > 0 || summary.pruned > 0 {
                    let mut e = crate::audit::event(AuditEventKind::RetroPass);
                    e.protection_state = self.state.protection().0;
                    e.detail = Some(summary.detail());
                    let _ = self.audit.append(e);
                }
                Some(summary)
            }
            Err(err) => {
                let detail = format!("retro pass stopped, retrying at the next check: {err}");
                // One audit record per distinct failure, not one per check.
                if self.state.retro().last_error.as_deref() != Some(detail.as_str()) {
                    let mut e = crate::audit::event(AuditEventKind::RetroPass);
                    e.protection_state = self.state.protection().0;
                    e.detail = Some(detail.clone());
                    let _ = self.audit.append(e);
                }
                self.state.update_retro(|r| r.last_error = Some(detail));
                None
            }
        }
    }

    /// Waits up to `timeout` for observations and queues everything that
    /// arrived. Returns `false` when the gate side is gone.
    fn wait_and_drain(&mut self, timeout: Duration) -> bool {
        match self.rx.recv_timeout(timeout) {
            Ok(observation) => self.push(observation),
            Err(RecvTimeoutError::Timeout) => return true,
            Err(RecvTimeoutError::Disconnected) => return false,
        }
        self.drain_ready()
    }

    /// Queues what is already waiting. Returns `false` when disconnected.
    fn drain_ready(&mut self) -> bool {
        loop {
            match self.rx.try_recv() {
                Ok(observation) => self.push(observation),
                Err(TryRecvError::Empty) => return true,
                Err(TryRecvError::Disconnected) => return false,
            }
        }
    }

    fn push(&mut self, observation: Observation) {
        match observation {
            Observation::Scanned(scan) => self.pending_scans.push(scan),
            Observation::Touched(touch) => self.pending_touches.push(touch),
        }
    }

    /// Writes queued observations to the journal.
    ///
    /// # Errors
    ///
    /// The journal error; the observations stay queued for the next try.
    pub fn flush(&mut self) -> Result<(), String> {
        if !self.pending_scans.is_empty() {
            self.journal
                .record_scans(&self.pending_scans)
                .map_err(|err| err.to_string())?;
            for scan in self.pending_scans.drain(..) {
                record_flushed_touch(&mut self.last_touch_flushed, &scan.sha256, scan.seen_at_ms);
            }
        }
        if !self.pending_touches.is_empty() {
            // Deduplicate pending touches by sha256 (keeping the newest
            // timestamp and path) and skip entries already flushed within
            // TOUCH_COALESCE_MS.
            let mut coalesced: HashMap<String, SeenTouch> = HashMap::new();
            for touch in self.pending_touches.drain(..) {
                coalesced
                    .entry(touch.sha256.clone())
                    .and_modify(|existing| {
                        if touch.seen_at_ms >= existing.seen_at_ms {
                            existing.seen_at_ms = touch.seen_at_ms;
                            if touch.path.is_some() {
                                existing.path = touch.path.clone();
                            }
                        }
                    })
                    .or_insert(touch);
            }
            let due: Vec<SeenTouch> = coalesced
                .into_values()
                .filter(|t| {
                    self.last_touch_flushed
                        .get(&t.sha256)
                        .is_none_or(|&prev| t.seen_at_ms.saturating_sub(prev) >= TOUCH_COALESCE_MS)
                })
                .collect();
            if !due.is_empty() {
                if let Err(err) = self.journal.touch(&due) {
                    // Put unsaved touches back so the next flush retries.
                    self.pending_touches.extend(due);
                    return Err(err.to_string());
                }
                for touch in &due {
                    record_flushed_touch(
                        &mut self.last_touch_flushed,
                        &touch.sha256,
                        touch.seen_at_ms,
                    );
                }
            }
        }
        Ok(())
    }

    fn flush_or_record(&mut self) {
        if let Err(err) = self.flush() {
            self.state.update_retro(|r| {
                r.last_error = Some(format!("retro journal write failed: {err}"))
            });
            // Keep memory bounded if the journal stays unwritable.
            let cap = OBSERVATION_QUEUE * 4;
            if self.pending_scans.len() > cap {
                self.pending_scans.drain(..self.pending_scans.len() - cap);
            }
            if self.pending_touches.len() > cap {
                self.pending_touches
                    .drain(..self.pending_touches.len() - cap);
            }
        }
    }

    /// Current store epoch; the store is opened read-only on first use.
    fn store_epoch(&mut self) -> Option<u64> {
        if self.store.is_none() {
            self.store = ReferenceStore::open_read_only(&self.store_path).ok();
        }
        let epoch = self.store.as_ref()?.current_epoch();
        match epoch {
            Ok(epoch) => Some(epoch),
            Err(_) => {
                // A replaced or broken file: reopen at the next check.
                self.store = None;
                None
            }
        }
    }

    fn pass_due(&mut self) -> bool {
        let Some(epoch) = self.store_epoch() else {
            return false;
        };
        let model = self.state.model_digest();
        match &self.last_pass {
            None => true,
            Some((last_epoch, last_model)) => {
                *last_epoch != epoch || (!model.is_empty() && *last_model != model)
            }
        }
    }

    /// One pass: re-classifies every due journal entry.
    ///
    /// # Errors
    ///
    /// A message when the journal or the worker fails; the entries checked
    /// so far keep their new verdict, the rest stay due.
    pub fn pass(&mut self, now_ms: i64) -> Result<PassSummary, String> {
        let started = Instant::now();
        let since_ms = now_ms - i64::from(self.config.retention_days) * DAY_MS;
        self.flush()?;
        let pruned = self
            .journal
            .prune(since_ms, self.config.max_entries)
            .map_err(|err| err.to_string())?;

        // Target verdict identity: the store epoch and the model the worker
        // ran last; the first answer replaces both with what the worker
        // actually used.
        let mut epoch = self.store_epoch().unwrap_or(0);
        let mut model = self.state.model_digest();
        if model.is_empty() {
            model = self
                .journal
                .latest_model()
                .map_err(|err| err.to_string())?
                .unwrap_or_default();
        }
        // Safety stop against a store that changes faster than the pass
        // converges.
        let limit =
            self.journal.len().map_err(|err| err.to_string())? as usize * 3 + MAX_CLASSIFY_DIGESTS;
        let mut summary = PassSummary {
            epoch,
            checked: 0,
            detections: 0,
            cleared: 0,
            pruned,
            elapsed_ms: 0,
        };
        loop {
            // Executions keep arriving during a long pass.
            self.drain_ready();
            self.flush()?;
            let batch = self
                .journal
                .due(epoch, &model, since_ms, MAX_CLASSIFY_DIGESTS)
                .map_err(|err| err.to_string())?;
            if batch.is_empty() {
                break;
            }
            let (answer_epoch, answer_model, results) = self.classify(&batch, &model)?;
            epoch = answer_epoch;
            model = answer_model;
            let mut checks = Vec::with_capacity(results.len());
            for (entry, result) in batch.iter().zip(results) {
                // The worker decided from the alarm state it was sent; a
                // change that contradicts it is not acted on.
                let alarmed = match result.change {
                    change if change.is_detection() && !entry.alarmed => {
                        self.report(
                            AuditEventKind::RetroDetection,
                            entry,
                            &result,
                            epoch,
                            now_ms,
                        );
                        summary.detections += 1;
                        true
                    }
                    RetroChange::Cleared if entry.alarmed => {
                        self.report(AuditEventKind::RetroCleared, entry, &result, epoch, now_ms);
                        summary.cleared += 1;
                        false
                    }
                    _ => entry.alarmed,
                };
                checks.push(SeenCheck {
                    sha256: entry.sha256.clone(),
                    decision: result.evidence.decision,
                    epoch,
                    model_digest: model.clone(),
                    alarmed,
                    store_score: result.store_score,
                });
            }
            summary.checked += checks.len();
            self.journal
                .mark_checked(&checks)
                .map_err(|err| err.to_string())?;
            if summary.checked > limit {
                return Err(format!(
                    "pass did not converge after {} files (the store keeps changing)",
                    summary.checked
                ));
            }
            if self.config.batch_pause_ms > 0 {
                std::thread::sleep(Duration::from_millis(self.config.batch_pause_ms));
            }
        }
        summary.epoch = epoch;
        summary.elapsed_ms = started.elapsed().as_millis() as u64;
        self.last_pass = Some((epoch, self.state.model_digest()));
        Ok(summary)
    }

    /// Sends one batch; returns the epoch, model and results of the
    /// classified prefix. First scores travel only for entries whose score
    /// belongs to `model`, the model the pass expects the worker to run.
    fn classify(
        &mut self,
        batch: &[SeenEntry],
        model: &str,
    ) -> Result<(u64, String, Vec<RetroVerdict>), String> {
        self.requests += 1;
        let request = DigestClassifyRequest {
            schema_version: SCHEMA_VERSION,
            request_id: format!("retro-{}", self.requests),
            items: batch
                .iter()
                .map(|entry| RetroItem {
                    ssdeep: entry.ssdeep.clone(),
                    alarmed: entry.alarmed,
                    first_score: entry
                        .first_score
                        .filter(|_| entry.score_model.as_deref() == Some(model)),
                })
                .collect(),
            score_model: ModelDigest::new(model.to_owned()).ok(),
            budget_ms: self.config.batch_budget_ms,
        };
        match self.worker.classify(&request, self.worker_timeout) {
            Ok(WorkerResponse::Classified {
                results,
                index_epoch,
                model_digest,
                ..
            }) => {
                if let Some(degraded) = results.iter().find(|r| r.evidence.degraded) {
                    return Err(format!(
                        "worker returned degraded evidence ({:?})",
                        degraded.evidence.reason_codes
                    ));
                }
                Ok((index_epoch, model_digest.to_string(), results))
            }
            Ok(_) => Err("worker answered a digest batch with a scan result".to_owned()),
            Err(err) => Err(err.to_string()),
        }
    }

    fn report(
        &self,
        kind: AuditEventKind,
        entry: &SeenEntry,
        result: &RetroVerdict,
        epoch: u64,
        now_ms: i64,
    ) {
        let hours = (now_ms - entry.last_seen_ms).max(0) / 3_600_000;
        let evidence = &result.evidence;
        let score = |p: Option<f64>| p.map_or_else(|| "-".to_owned(), |p| format!("{p:.3}"));
        let rule = match result.change {
            RetroChange::DetectedRising => " (rising store score rule)",
            _ => "",
        };
        let mut e = crate::audit::event(kind);
        e.path = entry.path.clone();
        e.sha256 = Some(entry.sha256.clone());
        e.decision = Some(evidence.decision);
        e.protection_state = self.state.protection().0;
        e.reason_codes = evidence.reason_codes.clone();
        e.detail = Some(format!(
            "retro: {} at reference epoch {} -> {} at reference epoch {epoch}; store score first {} now {}{rule}; last executed {hours} h ago",
            entry.decision,
            entry.checked_epoch,
            evidence.decision,
            score(entry.first_score),
            score(result.store_score),
        ));
        e.evidence = Some(evidence.clone());
        let _ = self.audit.append(e);
    }
}

fn record_flushed_touch(map: &mut HashMap<String, i64>, sha256: &str, seen_at_ms: i64) {
    if map.len() >= MAX_TOUCH_TRACKED {
        let cutoff = seen_at_ms.saturating_sub(TOUCH_COALESCE_MS);
        map.retain(|_, &mut ts| ts >= cutoff);
        if map.len() >= MAX_TOUCH_TRACKED {
            map.clear();
        }
    }
    map.entry(sha256.to_owned())
        .and_modify(|prev| {
            if seen_at_ms > *prev {
                *prev = seen_at_ms;
            }
        })
        .or_insert(seen_at_ms);
}

#[cfg(test)]
mod tests {
    use std::os::unix::net::UnixListener;
    use std::sync::mpsc;

    use komainu_av_core::{Decision, ProtectionMode, ScanEvidence, SecurityProfile};
    use komainu_av_proto::{frame, read_frame_as, AuditEvent};

    use super::*;

    const M1: &str = "sha256:1111111111111111111111111111111111111111111111111111111111111111";
    const M2: &str = "sha256:2222222222222222222222222222222222222222222222222222222222222222";

    /// One scripted worker answer: the change and store score for every
    /// item, at the given epoch and model.
    type Script = (RetroChange, Option<f64>, u64, &'static str);

    /// Fake worker: answers each digest batch from `script` and reports
    /// the items it received.
    fn fake_worker(
        socket: &std::path::Path,
        script: mpsc::Receiver<Script>,
        seen: mpsc::Sender<DigestClassifyRequest>,
    ) {
        let listener = UnixListener::bind(socket).expect("bind");
        std::thread::spawn(move || {
            for stream in listener.incoming() {
                let Ok(mut stream) = stream else { return };
                let Ok(request) = read_frame_as::<_, DigestClassifyRequest>(&mut stream) else {
                    continue;
                };
                let Ok((change, store_score, epoch, model)) = script.recv() else {
                    return;
                };
                let results = request
                    .items
                    .iter()
                    .map(|_| RetroVerdict {
                        evidence: ScanEvidence {
                            shadow: None,
                            decision: Decision::Unknown,
                            direct_malicious_probability: None,
                            unknown_score: None,
                            neighbors: Vec::new(),
                            degraded: false,
                            reason_codes: Vec::new(),
                        },
                        store_score,
                        change,
                    })
                    .collect();
                let response = WorkerResponse::Classified {
                    schema_version: SCHEMA_VERSION,
                    request_id: request.request_id.clone(),
                    results,
                    index_epoch: epoch,
                    model_digest: ModelDigest::new(model.to_owned()).expect("digest"),
                    feature_schema: "test".to_owned(),
                };
                let _ = seen.send(request);
                let _ = frame::write_frame(&mut stream, &response);
            }
        });
    }

    fn import(store: &std::path::Path, id: &str) {
        let manifest = komainu_av_store::ReferenceManifest::from_json_str(&format!(
            r#"{{"manifest_version":1,"source":"t","created_at":0,"references":[
                {{"reference_id":"{id}","ssdeep_digest":"96:zzzzzzzz{id}:zzzz","label":"malicious","family_or_project":"F"}}]}}"#
        ))
        .expect("manifest");
        ReferenceStore::open(store)
            .expect("store")
            .import_manifest(&manifest)
            .expect("import");
    }

    fn events(audit: &AuditLog, kind: AuditEventKind) -> Vec<AuditEvent> {
        audit
            .newest(100)
            .expect("audit")
            .into_iter()
            .filter(|e| e.kind == kind)
            .collect()
    }

    #[test]
    fn records_the_workers_retro_rule_with_alarm_state_and_first_score() {
        let dir =
            std::env::temp_dir().join(format!("komainu-avd-retro-rule-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("dir");
        let store_path = dir.join("references.db");
        drop(ReferenceStore::open(&store_path).expect("store"));
        let socket = dir.join("worker.sock");
        let (script, script_rx) = mpsc::channel();
        let (seen_tx, seen) = mpsc::channel();
        fake_worker(&socket, script_rx, seen_tx);

        let state = Arc::new(DaemonState::new(
            ProtectionMode::Audit,
            SecurityProfile::Balanced,
        ));
        state.set_model(M1.to_owned(), 0);
        let audit = Arc::new(AuditLog::open(&dir.join("events.jsonl")).expect("audit"));
        let (sink, rx) = channel(state.clone());
        let config = RetroConfig {
            batch_pause_ms: 0,
            ..RetroConfig::default()
        };
        let mut retro = RetroScanner::with_journal(
            config,
            SeenJournal::open_in_memory().expect("journal"),
            store_path.clone(),
            rx,
            WorkerEndpoint::new(socket, Duration::from_secs(5)),
            audit.clone(),
            state.clone(),
        )
        .expect("retro");
        let now = crate::audit::timestamp_ms();
        sink.observe(Observation::Scanned(SeenScan {
            sha256: format!("sha256:{}", "ab".repeat(32)),
            ssdeep: "96:abcdefghijklmnop:abcdefgh".to_owned(),
            path: Some("/usr/bin/tool".to_owned()),
            seen_at_ms: now,
            decision: Decision::Unknown,
            index_epoch: 0,
            model_digest: M1.to_owned(),
            store_score: Some(0.1),
        }));
        assert_eq!(retro.tick(now).expect("first pass").checked, 0);

        // Epoch 1: the worker's rising-score rule fires; the batch carried
        // no alarm and the first score of the same model.
        import(&store_path, "r1");
        script
            .send((RetroChange::DetectedRising, Some(0.62), 1, M1))
            .expect("script");
        let pass = retro.tick(now).expect("pass 1");
        assert_eq!((pass.epoch, pass.detections), (1, 1));
        let item = &seen.recv().expect("batch").items[0];
        assert_eq!((item.alarmed, item.first_score), (false, Some(0.1)));
        let found = events(&audit, AuditEventKind::RetroDetection);
        assert_eq!(found.len(), 1);
        assert_eq!(found[0].decision, Some(Decision::Unknown));
        assert!(found[0].policy_action.is_none());
        let detail = found[0].detail.as_deref().expect("detail");
        assert!(
            detail.contains("first 0.100 now 0.620 (rising store score rule)"),
            "{detail}"
        );

        // Epoch 2: the alarm is outstanding; a repeated detection answer is
        // not reported twice.
        import(&store_path, "r2");
        script
            .send((RetroChange::DetectedRising, Some(0.64), 2, M1))
            .expect("script");
        assert_eq!(retro.tick(now).expect("pass 2").detections, 0);
        assert!(seen.recv().expect("batch").items[0].alarmed);
        assert_eq!(events(&audit, AuditEventKind::RetroDetection).len(), 1);

        // A new bundle: first scores of the old model are not sent, and the
        // first answer under the new model becomes the baseline.
        state.set_model(M2.to_owned(), 2);
        script
            .send((RetroChange::Unchanged, Some(0.7), 2, M2))
            .expect("script");
        assert_eq!(retro.tick(now).expect("pass after model swap").checked, 1);
        let batch = seen.recv().expect("batch");
        assert_eq!(batch.items[0].first_score, None);
        assert_eq!(batch.score_model.as_ref().map(|m| m.as_str()), Some(M2));

        // Epoch 3: the evidence fell clearly; the alarm is withdrawn.
        import(&store_path, "r3");
        script
            .send((RetroChange::Cleared, Some(0.2), 3, M2))
            .expect("script");
        assert_eq!(retro.tick(now).expect("pass 3").cleared, 1);
        let item = &seen.recv().expect("batch").items[0];
        assert_eq!((item.alarmed, item.first_score), (true, Some(0.7)));
        assert_eq!(events(&audit, AuditEventKind::RetroCleared).len(), 1);

        // A withdrawn alarm is not withdrawn again.
        import(&store_path, "r4");
        script
            .send((RetroChange::Cleared, Some(0.1), 4, M2))
            .expect("script");
        assert_eq!(retro.tick(now).expect("pass 4").cleared, 0);
        assert!(!seen.recv().expect("batch").items[0].alarmed);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
