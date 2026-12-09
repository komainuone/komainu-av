//! Append-only JSONL audit log (spec §4: audit; spec §10: versioned).
//!
//! Every event the daemon answers — scans, worker state transitions,
//! protection state changes, queue overflows — is one JSON line. The file
//! is append-only; readers never modify it. `komainu-av events` reads the
//! newest records through the daemon's IPC interface.

use std::collections::VecDeque;
use std::ffi::OsStr;
use std::fs::{File, OpenOptions};
use std::io::{BufRead, BufReader, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use komainu_av_core::{Decision, PolicyAction};
use komainu_av_proto::{AuditEvent, AuditEventKind, SCHEMA_VERSION};

/// Maximum number of recent events cached in memory for fast IPC queries
/// (matches the `ClientRequest::Events` maximum limit of 1000).
const MAX_RECENT_EVENTS: usize = 1000;

/// Rotate `events.jsonl` once it reaches this size (100 MiB) so an active
/// server never fills its disk with audit logs.
const DEFAULT_MAX_FILE_BYTES: u64 = 100 * 1024 * 1024;

/// Rotate the companion durable `alerts.jsonl` log at 50 MiB (× 4 files =
/// 200 MiB cap), retaining alarms, shadow alarms, degradations, retro hits
/// and daemon lifecycle transitions long after high-volume benign execution
/// logs have rotated out of `events.jsonl`.
const DEFAULT_MAX_ALERTS_BYTES: u64 = 50 * 1024 * 1024;

/// Number of rotated backup files kept alongside each log (`.1`..`.3`,
/// bounding `events.jsonl` to 4 × 100 MiB = 400 MiB).
const MAX_ROTATED_FILES: usize = 3;

/// Tail window scanned on startup to recover the last sequence number and
/// in-memory recent buffer in O(1) time regardless of file size.
const STARTUP_TAIL_SCAN_BYTES: u64 = 4 * 1024 * 1024;

/// Errors of the audit log.
#[derive(Debug, thiserror::Error)]
pub enum AuditError {
    /// The log file could not be opened or created.
    #[error("cannot open audit log {path}: {source}")]
    Open {
        /// The log path.
        path: PathBuf,
        /// The underlying I/O error.
        source: std::io::Error,
    },
    /// Writing or flushing failed.
    #[error("audit write error: {0}")]
    Write(String),
    /// Reading events back failed.
    #[error("audit read error: {0}")]
    Read(String),
}

struct WriterState {
    file: File,
    bytes_written: u64,
}

/// Shared append-only audit log with bounded size-based rotation, a durable
/// companion `alerts.jsonl` stream for significant events, and an in-memory
/// tail buffer for O(1) recent event queries.
pub struct AuditLog {
    path: PathBuf,
    alerts_path: PathBuf,
    max_file_bytes: u64,
    max_alerts_bytes: u64,
    writer: Mutex<WriterState>,
    alerts_writer: Mutex<Option<WriterState>>,
    next_sequence: Mutex<u64>,
    recent: Mutex<VecDeque<AuditEvent>>,
}

impl AuditLog {
    /// Opens (or creates) the log at `path` with the default 100 MiB rotation
    /// threshold.
    ///
    /// # Errors
    ///
    /// Returns [`AuditError::Open`] when the file cannot be created or
    /// opened for append.
    pub fn open(path: &Path) -> Result<Self, AuditError> {
        Self::open_with_max_bytes(path, DEFAULT_MAX_FILE_BYTES)
    }

    /// Opens (or creates) the log at `path`, rotating to `.1`..`.3` once the
    /// active file reaches `max_file_bytes`.
    ///
    /// # Errors
    ///
    /// Returns [`AuditError::Open`] when the file cannot be created or
    /// opened for append.
    pub fn open_with_max_bytes(path: &Path, max_file_bytes: u64) -> Result<Self, AuditError> {
        let file = open_append(path)?;
        let bytes_written = file.metadata().map(|m| m.len()).unwrap_or(0);
        let alerts_path = alerts_log_path(path);
        let alerts_state = open_append(&alerts_path).ok().map(|alerts_file| {
            let alerts_bytes = alerts_file.metadata().map(|m| m.len()).unwrap_or(0);
            WriterState {
                file: alerts_file,
                bytes_written: alerts_bytes,
            }
        });
        // Sequence numbers continue where the file left off, so ids stay
        // monotonic across restarts.
        let (last, recent) = load_initial_state(path);
        Ok(Self {
            path: path.to_owned(),
            alerts_path,
            max_file_bytes: max_file_bytes.max(1),
            max_alerts_bytes: DEFAULT_MAX_ALERTS_BYTES,
            writer: Mutex::new(WriterState {
                file,
                bytes_written,
            }),
            alerts_writer: Mutex::new(alerts_state),
            next_sequence: Mutex::new(last + 1),
            recent: Mutex::new(recent),
        })
    }

    /// The log file path.
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// The durable companion alerts log path.
    pub fn alerts_path(&self) -> &Path {
        &self.alerts_path
    }

    /// Appends one event, assigning its `event_id` and timestamp.
    ///
    /// # Errors
    ///
    /// Returns [`AuditError::Write`] on write or flush failures.
    pub fn append(&self, event: AuditEvent) -> Result<String, AuditError> {
        let event_id = self.reserve_event_id()?;
        self.append_reserved(event_id, event)
    }

    /// Allocates the next event identifier without writing anything. The
    /// gate binds a quarantine manifest to it before the ExecScan record is
    /// appended with [`AuditLog::append_reserved`]; other threads (the retro
    /// rescan) appending meanwhile get later identifiers.
    ///
    /// # Errors
    ///
    /// Returns [`AuditError::Write`] when the sequence lock is poisoned.
    pub fn reserve_event_id(&self) -> Result<String, AuditError> {
        let mut sequence = self
            .next_sequence
            .lock()
            .map_err(|_| AuditError::Write("sequence lock poisoned".to_owned()))?;
        let event_id = format!("ev_{sequence:08}");
        *sequence += 1;
        Ok(event_id)
    }

    /// Appends one event under an identifier from
    /// [`AuditLog::reserve_event_id`], assigning its timestamp.
    ///
    /// # Errors
    ///
    /// Returns [`AuditError::Write`] on write or flush failures.
    pub fn append_reserved(
        &self,
        event_id: String,
        mut event: AuditEvent,
    ) -> Result<String, AuditError> {
        event.event_id = event_id.clone();
        event.schema_version = SCHEMA_VERSION;
        event.timestamp_ms = now_ms();
        let mut line = serde_json::to_string(&event)
            .map_err(|err| AuditError::Write(format!("serialize: {err}")))?;
        line.push('\n');
        let line_bytes = line.as_bytes();
        {
            let mut state = self
                .writer
                .lock()
                .map_err(|_| AuditError::Write("writer lock poisoned".to_owned()))?;
            if state.bytes_written > 0
                && state.bytes_written.saturating_add(line_bytes.len() as u64) > self.max_file_bytes
            {
                rotate_files(&self.path, MAX_ROTATED_FILES);
                state.file =
                    open_append(&self.path).map_err(|e| AuditError::Write(e.to_string()))?;
                state.bytes_written = 0;
            }
            state
                .file
                .write_all(line_bytes)
                .map_err(|err| AuditError::Write(err.to_string()))?;
            state.bytes_written = state.bytes_written.saturating_add(line_bytes.len() as u64);
        }
        if is_significant_event(&event) {
            self.append_alert_line(line_bytes);
        }
        if let Ok(mut recent) = self.recent.lock() {
            if recent.len() == MAX_RECENT_EVENTS {
                recent.pop_front();
            }
            recent.push_back(event);
        }
        Ok(event_id)
    }

    /// Best-effort mirror of significant events to the durable `alerts.jsonl`
    /// stream so alarms and operational transitions outlive `events.jsonl`
    /// rotations.
    fn append_alert_line(&self, line_bytes: &[u8]) {
        let Ok(mut guard) = self.alerts_writer.lock() else {
            return;
        };
        if guard.is_none() {
            *guard = open_append(&self.alerts_path).ok().map(|file| {
                let bytes_written = file.metadata().map(|m| m.len()).unwrap_or(0);
                WriterState {
                    file,
                    bytes_written,
                }
            });
        }
        let Some(state) = guard.as_mut() else {
            return;
        };
        if state.bytes_written > 0
            && state.bytes_written.saturating_add(line_bytes.len() as u64) > self.max_alerts_bytes
        {
            rotate_files(&self.alerts_path, MAX_ROTATED_FILES);
            if let Ok(file) = open_append(&self.alerts_path) {
                state.file = file;
                state.bytes_written = 0;
            }
        }
        if state.file.write_all(line_bytes).is_ok() {
            state.bytes_written = state.bytes_written.saturating_add(line_bytes.len() as u64);
        }
    }

    /// Reads the newest `limit` events (newest first).
    ///
    /// Served directly from the in-memory ring buffer when `limit <= 1000`,
    /// falling back to a disk scan only for larger limits.
    ///
    /// # Errors
    ///
    /// Returns [`AuditError::Read`] when the file cannot be read.
    pub fn newest(&self, limit: usize) -> Result<Vec<AuditEvent>, AuditError> {
        if limit <= MAX_RECENT_EVENTS {
            if let Ok(recent) = self.recent.lock() {
                return Ok(recent.iter().rev().take(limit).cloned().collect());
            }
        }
        let file = File::open(&self.path).map_err(|err| AuditError::Read(err.to_string()))?;
        let reader = BufReader::new(file);
        let mut events: Vec<AuditEvent> = Vec::new();
        for line in reader.lines() {
            let line = line.map_err(|err| AuditError::Read(err.to_string()))?;
            if line.trim().is_empty() {
                continue;
            }
            if let Ok(event) = serde_json::from_str::<AuditEvent>(&line) {
                events.push(event);
            }
        }
        events.reverse(); // newest first
        events.truncate(limit);
        Ok(events)
    }

    /// Finds one event by its identifier; the newest match wins.
    ///
    /// Checks the in-memory ring buffer first, then the active `events.jsonl`
    /// log, and finally falls back to the durable `alerts.jsonl` stream (and
    /// its rotated backups) so `komainu-av explain` can still resolve alarms and
    /// degradations after `events.jsonl` has rotated.
    ///
    /// # Errors
    ///
    /// Returns [`AuditError::Read`] when the active log cannot be read.
    pub fn find(&self, event_id: &str) -> Result<Option<AuditEvent>, AuditError> {
        let scan_active_log = if let Ok(recent) = self.recent.lock() {
            if let Some(found) = recent.iter().rev().find(|e| e.event_id == event_id) {
                return Ok(Some(found.clone()));
            }
            recent.len() >= MAX_RECENT_EVENTS
        } else {
            true
        };
        if scan_active_log {
            if let Some(found) = scan_file_for_id(&self.path, event_id, false)? {
                return Ok(Some(found));
            }
        }
        if let Some(found) = scan_file_for_id(&self.alerts_path, event_id, true)? {
            return Ok(Some(found));
        }
        for gen in 1..=MAX_ROTATED_FILES {
            let backup = rotated_path(&self.alerts_path, gen);
            if let Some(found) = scan_file_for_id(&backup, event_id, true)? {
                return Ok(Some(found));
            }
        }
        Ok(None)
    }
}

/// Returns `true` when `event` is operationally significant and must be
/// mirrored to the durable `alerts.jsonl` companion log (everything except
/// routine non-degraded benign `ExecScan` records).
pub fn is_significant_event(event: &AuditEvent) -> bool {
    if event.kind != AuditEventKind::ExecScan {
        return true;
    }
    if event.degraded {
        return true;
    }
    if matches!(
        event.decision,
        Some(Decision::KnownVariant | Decision::DirectSuspicious)
    ) {
        return true;
    }
    if matches!(
        event.policy_action,
        Some(PolicyAction::Block | PolicyAction::Deny | PolicyAction::Review)
    ) {
        return true;
    }
    if event
        .evidence
        .as_ref()
        .and_then(|ev| ev.shadow.as_ref())
        .is_some_and(|shadow| shadow.alarm)
    {
        return true;
    }
    if event
        .detail
        .as_deref()
        .is_some_and(|detail| detail.contains("quarantine"))
    {
        return true;
    }
    false
}

/// Derives the durable companion alerts log path from the main `events` path.
/// For `.../events.jsonl` this produces `.../alerts.jsonl`; for custom/test
/// filenames it appends `.alerts` so parallel test files stay isolated.
pub fn alerts_log_path(events_path: &Path) -> PathBuf {
    if events_path.file_name() == Some(OsStr::new("events.jsonl")) {
        return events_path.with_file_name("alerts.jsonl");
    }
    let mut os = events_path.as_os_str().to_os_string();
    os.push(".alerts");
    PathBuf::from(os)
}

fn scan_file_for_id(
    path: &Path,
    event_id: &str,
    allow_missing: bool,
) -> Result<Option<AuditEvent>, AuditError> {
    let file = match File::open(path) {
        Ok(file) => file,
        Err(err) if allow_missing && err.kind() == std::io::ErrorKind::NotFound => {
            return Ok(None);
        }
        Err(err) => return Err(AuditError::Read(err.to_string())),
    };
    let reader = BufReader::new(file);
    let mut found = None;
    for line in reader.lines() {
        let line = line.map_err(|err| AuditError::Read(err.to_string()))?;
        if let Ok(event) = serde_json::from_str::<AuditEvent>(&line) {
            if event.event_id == event_id {
                found = Some(event);
            }
        }
    }
    Ok(found)
}

fn open_append(path: &Path) -> Result<File, AuditError> {
    OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .map_err(|source| AuditError::Open {
            path: path.to_owned(),
            source,
        })
}

fn rotated_path(path: &Path, generation: usize) -> PathBuf {
    let mut os = path.as_os_str().to_os_string();
    os.push(format!(".{generation}"));
    PathBuf::from(os)
}

/// Shifts `path.2 -> path.3`, `path.1 -> path.2`, `path -> path.1`.
/// Best-effort: if a rename fails, the caller reopens `path` for append so
/// auditing never stops.
fn rotate_files(path: &Path, keep: usize) {
    if keep == 0 {
        let _ = std::fs::remove_file(path);
        return;
    }
    for gen in (1..keep).rev() {
        let src = rotated_path(path, gen);
        let dst = rotated_path(path, gen + 1);
        if src.exists() {
            let _ = std::fs::rename(&src, &dst);
        }
    }
    let _ = std::fs::rename(path, rotated_path(path, 1));
}

fn load_initial_state(path: &Path) -> (u64, VecDeque<AuditEvent>) {
    let mut recent = VecDeque::with_capacity(MAX_RECENT_EVENTS);
    let mut last = 0u64;
    let Ok(mut file) = File::open(path) else {
        return (0, recent);
    };
    let len = file.metadata().map(|m| m.len()).unwrap_or(0);
    let seek_offset = len.saturating_sub(STARTUP_TAIL_SCAN_BYTES);
    if seek_offset > 0 && file.seek(SeekFrom::Start(seek_offset)).is_err() {
        return (0, recent);
    }
    let mut reader = BufReader::new(file);
    if seek_offset > 0 {
        // Drop the partial line starting at `seek_offset`.
        let mut discard = String::new();
        let _ = reader.read_line(&mut discard);
    }
    for line in reader.lines().map_while(Result::ok) {
        if let Ok(event) = serde_json::from_str::<AuditEvent>(&line) {
            // Reserved identifiers can be written out of order (a retro
            // event between a reservation and its ExecScan record), so the
            // sequence continues after the largest one, not the last line.
            if let Some(number) = event.event_id.strip_prefix("ev_") {
                if let Ok(parsed) = number.parse::<u64>() {
                    last = last.max(parsed);
                }
            }
            if recent.len() == MAX_RECENT_EVENTS {
                recent.pop_front();
            }
            recent.push_back(event);
        }
    }
    (last, recent)
}

fn now_ms() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis() as i64)
        .unwrap_or(0)
}

/// Current Unix timestamp in milliseconds (shared with the gate).
pub(crate) fn timestamp_ms() -> i64 {
    now_ms()
}

/// Convenience builder used across the daemon.
pub fn event(kind: AuditEventKind) -> AuditEvent {
    AuditEvent {
        schema_version: SCHEMA_VERSION,
        event_id: String::new(),
        timestamp_ms: 0,
        kind,
        request_id: None,
        path: None,
        decision: None,
        policy_action: None,
        protection_state: komainu_av_core::ProtectionState::Protected,
        reason_codes: Vec::new(),
        degraded: false,
        sha256: None,
        cached: false,
        detail: None,
        evidence: None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_path(name: &str) -> PathBuf {
        std::env::temp_dir().join(format!("sylence-audit-{name}-{}", std::process::id()))
    }

    #[test]
    fn append_assigns_monotonic_ids_and_newest_reads_back() {
        let path = temp_path("monotonic");
        let _ = std::fs::remove_file(&path);
        let log = AuditLog::open(&path).expect("open");
        let first = log
            .append(event(AuditEventKind::DaemonStart))
            .expect("append");
        let second = log
            .append(event(AuditEventKind::WorkerLost))
            .expect("append");
        assert!(first < second, "ids must be monotonic: {first} vs {second}");

        let newest = log.newest(10).expect("newest");
        assert_eq!(newest.len(), 2);
        assert_eq!(newest[0].kind, AuditEventKind::WorkerLost, "newest first");
        std::fs::remove_file(&path).ok();
        std::fs::remove_file(alerts_log_path(&path)).ok();
    }

    #[test]
    fn sequence_continues_across_restarts() {
        let path = temp_path("restart");
        let _ = std::fs::remove_file(&path);
        let _ = std::fs::remove_file(alerts_log_path(&path));
        {
            let log = AuditLog::open(&path).expect("open");
            log.append(event(AuditEventKind::DaemonStart)).expect("a1");
            log.append(event(AuditEventKind::DaemonStart)).expect("a2");
        }
        let reopened = AuditLog::open(&path).expect("reopen");
        let third = reopened
            .append(event(AuditEventKind::DaemonStart))
            .expect("a3");
        assert_eq!(third, "ev_00000003");
        std::fs::remove_file(&path).ok();
        std::fs::remove_file(alerts_log_path(&path)).ok();
    }

    #[test]
    fn rotates_when_max_file_bytes_exceeded_and_keeps_sequence_monotonic() {
        let path = temp_path("rotate");
        let alerts = alerts_log_path(&path);
        let _ = std::fs::remove_file(&path);
        let _ = std::fs::remove_file(&alerts);
        for g in 1..=MAX_ROTATED_FILES {
            let _ = std::fs::remove_file(rotated_path(&path, g));
            let _ = std::fs::remove_file(rotated_path(&alerts, g));
        }

        // Tiny threshold (~500 bytes) forces multiple rotations across 12 writes.
        let log = AuditLog::open_with_max_bytes(&path, 500).expect("open");
        let mut last_id = String::new();
        for i in 0..12 {
            let mut ev = event(AuditEventKind::DaemonStart);
            ev.detail = Some(format!("rotation test payload {i}"));
            let id = log.append(ev).expect("append");
            if !last_id.is_empty() {
                assert!(id > last_id, "sequence must stay monotonic across rotation");
            }
            last_id = id;
        }
        assert!(rotated_path(&path, 1).exists(), "first rotated file exists");
        assert!(
            !rotated_path(&path, MAX_ROTATED_FILES + 1).exists(),
            "backups stay bounded at MAX_ROTATED_FILES"
        );
        assert_eq!(log.newest(12).expect("newest").len(), 12);

        let _ = std::fs::remove_file(&path);
        let _ = std::fs::remove_file(&alerts);
        for g in 1..=MAX_ROTATED_FILES {
            let _ = std::fs::remove_file(rotated_path(&path, g));
            let _ = std::fs::remove_file(rotated_path(&alerts, g));
        }
    }

    #[test]
    fn significant_events_survive_events_rotation_in_alerts_log() {
        let dir = std::env::temp_dir().join(format!("sylence-audit-alerts-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("mkdir");
        let path = dir.join("events.jsonl");
        let expected_alerts = dir.join("alerts.jsonl");
        assert_eq!(alerts_log_path(&path), expected_alerts);

        // Rotate `events.jsonl` aggressively (~600 bytes) while keeping alerts
        // intact.
        let log = AuditLog::open_with_max_bytes(&path, 600).expect("open");
        let mut alarm = event(AuditEventKind::ExecScan);
        alarm.decision = Some(Decision::KnownVariant);
        alarm.policy_action = Some(PolicyAction::AllowAudit);
        alarm.path = Some("/tmp/suspect.bin".to_owned());
        let alarm_id = log.append(alarm).expect("append alarm");

        // Flood with enough routine benign ExecScans to evict `alarm_id` from
        // both the in-memory ring buffer (1000) and all rotated `events.jsonl`
        // backups (4 × ~600 bytes).
        for i in 0..(MAX_RECENT_EVENTS + 40) {
            let mut benign = event(AuditEventKind::ExecScan);
            benign.decision = Some(Decision::BenignSimilar);
            benign.policy_action = Some(PolicyAction::Allow);
            benign.cached = true;
            benign.path = Some(format!("/usr/bin/benign-{i}"));
            log.append(benign).expect("append benign");
        }

        // Only the significant alarm must live in `alerts.jsonl`.
        let alerts_raw = std::fs::read_to_string(&expected_alerts).expect("read alerts.jsonl");
        let alert_lines: Vec<&str> = alerts_raw.lines().collect();
        assert_eq!(
            alert_lines.len(),
            1,
            "routine benign ExecScan records must not pollute alerts.jsonl"
        );
        assert!(alert_lines[0].contains(&alarm_id));

        // `find()` resolves the rotated-out alarm through `alerts.jsonl`.
        let recovered = log
            .find(&alarm_id)
            .expect("find")
            .expect("alarm must remain findable via alerts.jsonl");
        assert_eq!(recovered.event_id, alarm_id);
        assert_eq!(recovered.decision, Some(Decision::KnownVariant));

        let _ = std::fs::remove_dir_all(&dir);
    }
}
