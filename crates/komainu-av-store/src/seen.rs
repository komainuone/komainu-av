//! Journal of scanned files: the input of the retro rescan.
//!
//! The daemon records every fresh scan (content SHA-256, ssdeep digest,
//! best-effort path, decision, store meta model probability and the
//! reference epoch and model it was decided with) and touches the entry
//! when a cached verdict is replayed. After a reference store update the
//! retro rescan re-classifies the entries seen within the retention window
//! whose retro verdict belongs to an older epoch or model
//! ([`SeenJournal::due`]) and stores the new verdict
//! ([`SeenJournal::mark_checked`]).
//!
//! Two pieces of state feed the retro rule (`komainu_av_ml::retro`):
//!
//! - `alarmed`: the file has an outstanding alarm, from a scan or a retro
//!   detection, until a retro pass withdraws it;
//! - `first_score` / `score_model`: the store probability of the first
//!   scan under the current model, the baseline of the rising-score rule.
//!   A model change rebases it.
//!
//! A fresh scan of a file already in the journal (the gate re-scans after
//! every epoch change, the cache key holds the epoch) refreshes it but does
//! not count as a retro check: the retro rule, which the gate does not
//! apply, still sees the file at the new epoch.
//!
//! The journal lives in the daemon's state database (`storage.database`)
//! and holds only what the audit log already holds about a scan; the
//! digest is the same ssdeep string the worker computed.

use std::path::Path;

use komainu_av_core::Decision;
use rusqlite::{params, Connection, OptionalExtension};

use crate::StoreError;

/// One fresh scan to record.
#[derive(Debug, Clone, PartialEq)]
pub struct SeenScan {
    /// `sha256:<hex>` content identity.
    pub sha256: String,
    /// ssdeep digest the worker computed.
    pub ssdeep: String,
    /// Best-effort path at scan time.
    pub path: Option<String>,
    /// Scan time, Unix milliseconds.
    pub seen_at_ms: i64,
    /// Decision of the scan.
    pub decision: Decision,
    /// Reference epoch the decision is bound to.
    pub index_epoch: u64,
    /// Model digest the decision is bound to.
    pub model_digest: String,
    /// Store meta model probability of the scan, when a store model ran.
    pub store_score: Option<f64>,
}

/// A replayed (cached) verdict: the file ran again, the entry stays fresh.
#[derive(Debug, Clone, PartialEq)]
pub struct SeenTouch {
    /// `sha256:<hex>` content identity.
    pub sha256: String,
    /// Best-effort path of this execution.
    pub path: Option<String>,
    /// Execution time, Unix milliseconds.
    pub seen_at_ms: i64,
}

/// A journal entry.
#[derive(Debug, Clone, PartialEq)]
pub struct SeenEntry {
    /// `sha256:<hex>` content identity.
    pub sha256: String,
    /// ssdeep digest.
    pub ssdeep: String,
    /// Most recent known path.
    pub path: Option<String>,
    /// First scan, Unix milliseconds.
    pub first_seen_ms: i64,
    /// Most recent execution, Unix milliseconds.
    pub last_seen_ms: i64,
    /// Decision at `checked_epoch`: the first scan or the latest retro
    /// check.
    pub decision: Decision,
    /// Reference epoch of the latest retro check (or of the first scan).
    pub checked_epoch: u64,
    /// Model digest of that check.
    pub checked_model: String,
    /// The file has an outstanding alarm.
    pub alarmed: bool,
    /// Store probability of the first scan under `score_model`.
    pub first_score: Option<f64>,
    /// Model digest `first_score` belongs to.
    pub score_model: Option<String>,
}

/// A retro verdict to store.
#[derive(Debug, Clone, PartialEq)]
pub struct SeenCheck {
    /// `sha256:<hex>` of the entry.
    pub sha256: String,
    /// New decision.
    pub decision: Decision,
    /// Reference epoch of the new decision.
    pub epoch: u64,
    /// Model digest of the new decision.
    pub model_digest: String,
    /// Alarm state after the check.
    pub alarmed: bool,
    /// Store probability of the check; becomes the first score when the
    /// entry has none for `model_digest` yet.
    pub store_score: Option<f64>,
}

/// SQLite journal of scanned files.
pub struct SeenJournal {
    conn: Connection,
}

impl SeenJournal {
    /// Opens (or creates) the journal in the database at `path`.
    ///
    /// # Errors
    ///
    /// [`StoreError::Open`] when the database cannot be opened or initialized.
    pub fn open(path: &Path) -> Result<Self, StoreError> {
        let conn = Connection::open(path).map_err(StoreError::Open)?;
        // WAL keeps the batched writes cheap; NORMAL durability is enough
        // for a journal whose loss only costs retro coverage, never safety.
        conn.pragma_update(None, "journal_mode", "WAL")
            .map_err(StoreError::Open)?;
        conn.pragma_update(None, "synchronous", "NORMAL")
            .map_err(StoreError::Open)?;
        Self::init(conn)
    }

    /// An in-memory journal (tests).
    ///
    /// # Errors
    ///
    /// [`StoreError::Open`] on initialization failure.
    pub fn open_in_memory() -> Result<Self, StoreError> {
        Self::init(Connection::open_in_memory().map_err(StoreError::Open)?)
    }

    fn init(conn: Connection) -> Result<Self, StoreError> {
        conn.execute_batch(
            "CREATE TABLE IF NOT EXISTS seen_files (
                 sha256         TEXT PRIMARY KEY,
                 ssdeep         TEXT NOT NULL,
                 path           TEXT,
                 first_seen_ms  INTEGER NOT NULL,
                 last_seen_ms   INTEGER NOT NULL,
                 decision       TEXT NOT NULL,
                 checked_epoch  INTEGER NOT NULL,
                 checked_model  TEXT NOT NULL,
                 alarmed        INTEGER NOT NULL DEFAULT 0,
                 first_score    REAL,
                 score_model    TEXT
             );
             CREATE INDEX IF NOT EXISTS idx_seen_files_last_seen
                 ON seen_files(last_seen_ms);",
        )
        .map_err(StoreError::Open)?;
        // Journals written before the retro rule lack the alarm state and
        // the first score: add them, deriving the alarm from the decision.
        let mut columns = Vec::new();
        {
            let mut stmt = conn
                .prepare("SELECT name FROM pragma_table_info('seen_files')")
                .map_err(StoreError::Open)?;
            let rows = stmt
                .query_map([], |row| row.get::<_, String>(0))
                .map_err(StoreError::Open)?;
            for name in rows {
                columns.push(name.map_err(StoreError::Open)?);
            }
        }
        if !columns.iter().any(|c| c == "alarmed") {
            conn.execute_batch(
                "ALTER TABLE seen_files ADD COLUMN alarmed INTEGER NOT NULL DEFAULT 0;
                 UPDATE seen_files
                     SET alarmed = decision IN ('KNOWN_VARIANT', 'DIRECT_SUSPICIOUS');",
            )
            .map_err(StoreError::Open)?;
        }
        if !columns.iter().any(|c| c == "first_score") {
            conn.execute_batch(
                "ALTER TABLE seen_files ADD COLUMN first_score REAL;
                 ALTER TABLE seen_files ADD COLUMN score_model TEXT;",
            )
            .map_err(StoreError::Open)?;
        }
        Ok(Self { conn })
    }

    /// Records fresh scans in one transaction. A new entry takes the scan
    /// as its first check. An existing entry keeps its first-seen time, its
    /// retro check state and its first score (unless that belongs to
    /// another model or is missing); an alarming scan marks it alarmed.
    ///
    /// A digest that does not parse is not recorded: the worker refuses a
    /// whole batch over one bad digest, so a single corrupt entry would
    /// stall every later pass. Returns how many scans were recorded.
    ///
    /// # Errors
    ///
    /// [`StoreError::Query`] on database failure.
    pub fn record_scans(&mut self, scans: &[SeenScan]) -> Result<usize, StoreError> {
        let tx = self.conn.transaction()?;
        let mut recorded = 0;
        {
            let mut stmt = tx.prepare_cached(
                "INSERT INTO seen_files (sha256, ssdeep, path, first_seen_ms, last_seen_ms,
                                         decision, checked_epoch, checked_model, alarmed,
                                         first_score, score_model)
                 VALUES (?1, ?2, ?3, ?4, ?4, ?5, ?6, ?7, ?8, ?9,
                         CASE WHEN ?9 IS NULL THEN NULL ELSE ?7 END)
                 ON CONFLICT(sha256) DO UPDATE SET
                     ssdeep        = excluded.ssdeep,
                     path          = COALESCE(excluded.path, seen_files.path),
                     first_seen_ms = MIN(seen_files.first_seen_ms, excluded.first_seen_ms),
                     last_seen_ms  = MAX(seen_files.last_seen_ms, excluded.last_seen_ms),
                     alarmed       = MAX(seen_files.alarmed, excluded.alarmed),
                     first_score   = CASE
                         WHEN seen_files.first_score IS NOT NULL
                              AND seen_files.score_model = excluded.checked_model
                              THEN seen_files.first_score
                         WHEN excluded.first_score IS NOT NULL THEN excluded.first_score
                         ELSE seen_files.first_score END,
                     score_model   = CASE
                         WHEN seen_files.first_score IS NOT NULL
                              AND seen_files.score_model = excluded.checked_model
                              THEN seen_files.score_model
                         WHEN excluded.first_score IS NOT NULL THEN excluded.score_model
                         ELSE seen_files.score_model END",
            )?;
            for scan in scans {
                if scan.ssdeep.parse::<komainu_av_digest::Digest>().is_err() {
                    continue;
                }
                recorded += 1;
                stmt.execute(params![
                    scan.sha256,
                    scan.ssdeep,
                    scan.path,
                    scan.seen_at_ms,
                    scan.decision.as_str(),
                    scan.index_epoch as i64,
                    scan.model_digest,
                    is_alarm(scan.decision),
                    scan.store_score.filter(|p| p.is_finite()),
                ])?;
            }
        }
        tx.commit()?;
        Ok(recorded)
    }

    /// Refreshes the last-seen time (and path) of known entries; unknown
    /// hashes are ignored. Returns how many entries were touched.
    ///
    /// # Errors
    ///
    /// [`StoreError::Query`] on database failure.
    pub fn touch(&mut self, touches: &[SeenTouch]) -> Result<usize, StoreError> {
        let tx = self.conn.transaction()?;
        let mut touched = 0;
        {
            let mut stmt = tx.prepare_cached(
                "UPDATE seen_files
                 SET last_seen_ms = MAX(last_seen_ms, ?2), path = COALESCE(?3, path)
                 WHERE sha256 = ?1",
            )?;
            for touch in touches {
                touched += stmt.execute(params![touch.sha256, touch.seen_at_ms, touch.path])?;
            }
        }
        tx.commit()?;
        Ok(touched)
    }

    /// Entries seen at or after `since_ms` whose verdict is not bound to
    /// (`epoch`, `model_digest`), most recently seen first, at most `limit`.
    ///
    /// # Errors
    ///
    /// [`StoreError::Query`] on database failure, [`StoreError::Manifest`]
    /// for a stored decision that does not parse.
    pub fn due(
        &self,
        epoch: u64,
        model_digest: &str,
        since_ms: i64,
        limit: usize,
    ) -> Result<Vec<SeenEntry>, StoreError> {
        let mut stmt = self.conn.prepare_cached(
            "SELECT sha256, ssdeep, path, first_seen_ms, last_seen_ms, decision,
                    checked_epoch, checked_model, alarmed, first_score, score_model
             FROM seen_files
             WHERE (checked_epoch != ?1 OR checked_model != ?2) AND last_seen_ms >= ?3
             ORDER BY last_seen_ms DESC
             LIMIT ?4",
        )?;
        let rows = stmt.query_map(
            params![epoch as i64, model_digest, since_ms, limit as i64],
            |row| {
                Ok((
                    row.get::<_, String>(0)?,
                    row.get::<_, String>(1)?,
                    row.get::<_, Option<String>>(2)?,
                    row.get::<_, i64>(3)?,
                    row.get::<_, i64>(4)?,
                    row.get::<_, String>(5)?,
                    row.get::<_, i64>(6)?,
                    row.get::<_, String>(7)?,
                    row.get::<_, bool>(8)?,
                    row.get::<_, Option<f64>>(9)?,
                    row.get::<_, Option<String>>(10)?,
                ))
            },
        )?;
        let mut out = Vec::new();
        for row in rows {
            let (
                sha256,
                ssdeep,
                path,
                first,
                last,
                decision,
                epoch,
                model,
                alarmed,
                first_score,
                score_model,
            ) = row?;
            let decision = decision
                .parse::<Decision>()
                .map_err(|_| StoreError::Manifest(format!("stored decision {decision:?}")))?;
            out.push(SeenEntry {
                sha256,
                ssdeep,
                path,
                first_seen_ms: first,
                last_seen_ms: last,
                decision,
                checked_epoch: epoch as u64,
                checked_model: model,
                alarmed,
                first_score,
                score_model,
            });
        }
        Ok(out)
    }

    /// Stores retro verdicts in one transaction; a check under a model
    /// that has no first score yet rebases it to the check's probability.
    ///
    /// # Errors
    ///
    /// [`StoreError::Query`] on database failure.
    pub fn mark_checked(&mut self, checks: &[SeenCheck]) -> Result<(), StoreError> {
        let tx = self.conn.transaction()?;
        {
            let mut stmt = tx.prepare_cached(
                "UPDATE seen_files SET
                     decision = ?2, checked_epoch = ?3, checked_model = ?4, alarmed = ?5,
                     first_score = CASE
                         WHEN first_score IS NOT NULL AND score_model = ?4 THEN first_score
                         WHEN ?6 IS NOT NULL THEN ?6 ELSE first_score END,
                     score_model = CASE
                         WHEN first_score IS NOT NULL AND score_model = ?4 THEN score_model
                         WHEN ?6 IS NOT NULL THEN ?4 ELSE score_model END
                 WHERE sha256 = ?1",
            )?;
            for check in checks {
                stmt.execute(params![
                    check.sha256,
                    check.decision.as_str(),
                    check.epoch as i64,
                    check.model_digest,
                    check.alarmed,
                    check.store_score.filter(|p| p.is_finite()),
                ])?;
            }
        }
        tx.commit()?;
        Ok(())
    }

    /// Drops entries last seen before `before_ms`, then the least recently
    /// seen ones above `max_entries`. Returns how many were dropped.
    ///
    /// # Errors
    ///
    /// [`StoreError::Query`] on database failure.
    pub fn prune(&mut self, before_ms: i64, max_entries: usize) -> Result<usize, StoreError> {
        let tx = self.conn.transaction()?;
        let mut dropped = tx.execute(
            "DELETE FROM seen_files WHERE last_seen_ms < ?1",
            params![before_ms],
        )?;
        dropped += tx.execute(
            "DELETE FROM seen_files WHERE sha256 IN (
                 SELECT sha256 FROM seen_files ORDER BY last_seen_ms DESC LIMIT -1 OFFSET ?1)",
            params![max_entries as i64],
        )?;
        tx.commit()?;
        Ok(dropped)
    }

    /// Number of entries.
    ///
    /// # Errors
    ///
    /// [`StoreError::Query`] on database failure.
    pub fn len(&self) -> Result<u64, StoreError> {
        let n: i64 = self
            .conn
            .query_row("SELECT COUNT(*) FROM seen_files", [], |row| row.get(0))?;
        Ok(n as u64)
    }

    /// True when the journal holds no entry.
    ///
    /// # Errors
    ///
    /// [`StoreError::Query`] on database failure.
    pub fn is_empty(&self) -> Result<bool, StoreError> {
        Ok(self.len()? == 0)
    }

    /// Model digest of the most recently decided entry: the model the
    /// worker ran last, a good guess before the first retro answer.
    ///
    /// # Errors
    ///
    /// [`StoreError::Query`] on database failure.
    pub fn latest_model(&self) -> Result<Option<String>, StoreError> {
        Ok(self
            .conn
            .query_row(
                "SELECT checked_model FROM seen_files
                 ORDER BY checked_epoch DESC, last_seen_ms DESC LIMIT 1",
                [],
                |row| row.get(0),
            )
            .optional()?)
    }
}

fn is_alarm(decision: Decision) -> bool {
    matches!(
        decision,
        Decision::KnownVariant | Decision::DirectSuspicious
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scan(sha: &str, at: i64, decision: Decision, epoch: u64) -> SeenScan {
        SeenScan {
            sha256: format!("sha256:{sha}"),
            ssdeep: format!("3:{sha}:{sha}"),
            path: Some(format!("/bin/{sha}")),
            seen_at_ms: at,
            decision,
            index_epoch: epoch,
            model_digest: "m1".to_owned(),
            store_score: Some(0.1),
        }
    }

    fn check(sha: &str, epoch: u64, alarmed: bool, score: Option<f64>, model: &str) -> SeenCheck {
        SeenCheck {
            sha256: format!("sha256:{sha}"),
            decision: Decision::Unknown,
            epoch,
            model_digest: model.to_owned(),
            alarmed,
            store_score: score,
        }
    }

    #[test]
    fn records_upserts_and_keeps_first_seen() {
        let mut journal = SeenJournal::open_in_memory().expect("journal");
        journal
            .record_scans(&[scan("a", 100, Decision::Unknown, 1)])
            .expect("record");
        let mut later = scan("a", 300, Decision::KnownVariant, 2);
        later.path = None;
        later.store_score = Some(0.95);
        journal.record_scans(&[later]).expect("record");
        let due = journal.due(9, "m1", 0, 10).expect("due");
        assert_eq!(due.len(), 1);
        let e = &due[0];
        assert_eq!((e.first_seen_ms, e.last_seen_ms), (100, 300));
        assert_eq!(
            e.path.as_deref(),
            Some("/bin/a"),
            "a missing path keeps the old one"
        );
        // A re-scan is not a retro check: the check state stays at the
        // first scan, the alarm and the first score are kept.
        assert_eq!((e.decision, e.checked_epoch), (Decision::Unknown, 1));
        assert!(e.alarmed, "an alarming scan marks the entry alarmed");
        assert_eq!(
            (e.first_score, e.score_model.as_deref()),
            (Some(0.1), Some("m1"))
        );
        // So the gate re-scan at epoch 2 leaves the entry due at epoch 2.
        assert_eq!(journal.due(2, "m1", 0, 10).expect("due").len(), 1);
    }

    #[test]
    fn non_alarming_rescan_keeps_an_alarm_and_retro_checks_set_it() {
        let mut journal = SeenJournal::open_in_memory().expect("journal");
        journal
            .record_scans(&[scan("a", 100, Decision::Unknown, 1)])
            .expect("record");
        journal
            .mark_checked(&[check("a", 5, true, Some(0.6), "m1")])
            .expect("check");
        journal
            .record_scans(&[scan("a", 200, Decision::Unknown, 6)])
            .expect("rescan");
        let e = &journal.due(9, "m1", 0, 10).expect("due")[0];
        assert_eq!((e.checked_epoch, e.last_seen_ms), (5, 200));
        assert!(e.alarmed, "only a retro check withdraws an alarm");
        assert_eq!(e.first_score, Some(0.1), "same model keeps the baseline");
        journal
            .mark_checked(&[check("a", 7, false, Some(0.2), "m1")])
            .expect("clear");
        assert!(!journal.due(9, "m1", 0, 10).expect("due")[0].alarmed);
    }

    #[test]
    fn first_score_rebases_on_model_change() {
        let mut journal = SeenJournal::open_in_memory().expect("journal");
        let mut first = scan("a", 100, Decision::Unknown, 1);
        first.store_score = None; // baseline without a store model
        journal.record_scans(&[first]).expect("record");
        let e = &journal.due(9, "m1", 0, 10).expect("due")[0];
        assert_eq!((e.first_score, e.score_model.as_deref()), (None, None));
        // The first retro check with a store model sets the baseline.
        journal
            .mark_checked(&[check("a", 2, false, Some(0.3), "m2")])
            .expect("check");
        journal
            .mark_checked(&[check("a", 3, false, Some(0.4), "m2")])
            .expect("check");
        let e = &journal.due(9, "m2", 0, 10).expect("due")[0];
        assert_eq!(
            (e.first_score, e.score_model.as_deref()),
            (Some(0.3), Some("m2"))
        );
        // A new bundle: the next check rebases, as does a scan under it.
        journal
            .mark_checked(&[check("a", 4, false, Some(0.7), "m3")])
            .expect("check");
        let e = &journal.due(9, "m3", 0, 10).expect("due")[0];
        assert_eq!(
            (e.first_score, e.score_model.as_deref()),
            (Some(0.7), Some("m3"))
        );
        let mut rescan = scan("a", 200, Decision::Unknown, 5);
        rescan.model_digest = "m4".to_owned();
        rescan.store_score = Some(0.05);
        journal.record_scans(&[rescan]).expect("rescan");
        let e = &journal.due(9, "m4", 0, 10).expect("due")[0];
        assert_eq!(
            (e.first_score, e.score_model.as_deref()),
            (Some(0.05), Some("m4"))
        );
    }

    #[test]
    fn journals_without_retro_columns_are_migrated() {
        let conn = Connection::open_in_memory().expect("conn");
        conn.execute_batch(
            "CREATE TABLE seen_files (
                 sha256 TEXT PRIMARY KEY, ssdeep TEXT NOT NULL, path TEXT,
                 first_seen_ms INTEGER NOT NULL, last_seen_ms INTEGER NOT NULL,
                 decision TEXT NOT NULL, checked_epoch INTEGER NOT NULL,
                 checked_model TEXT NOT NULL);
             INSERT INTO seen_files VALUES
                 ('sha256:a', '3:a:a', NULL, 1, 1, 'KNOWN_VARIANT', 1, 'm1'),
                 ('sha256:b', '3:b:b', NULL, 1, 1, 'UNKNOWN', 1, 'm1');",
        )
        .expect("old schema");
        let journal = SeenJournal::init(conn).expect("migrate");
        let due = journal.due(9, "m1", 0, 10).expect("due");
        let alarmed: Vec<_> = due.iter().map(|e| (e.sha256.as_str(), e.alarmed)).collect();
        assert!(alarmed.contains(&("sha256:a", true)));
        assert!(alarmed.contains(&("sha256:b", false)));
        assert!(due.iter().all(|e| e.first_score.is_none()));
    }

    #[test]
    fn due_filters_epoch_model_and_window() {
        let mut journal = SeenJournal::open_in_memory().expect("journal");
        journal
            .record_scans(&[
                scan("old", 10, Decision::Unknown, 1),
                scan("cur", 500, Decision::Unknown, 3),
                scan("stale", 400, Decision::Unknown, 2),
            ])
            .expect("record");
        let due = journal.due(3, "m1", 100, 10).expect("due");
        let ids: Vec<_> = due.iter().map(|e| e.sha256.as_str()).collect();
        assert_eq!(
            ids,
            ["sha256:stale"],
            "current epoch and outside window are not due"
        );
        // Another model makes the current-epoch entry due too.
        assert_eq!(journal.due(3, "m2", 100, 10).expect("due").len(), 2);
        assert_eq!(
            journal.due(3, "m2", 100, 1).expect("due")[0].sha256,
            "sha256:cur"
        );
    }

    #[test]
    fn unparsable_digests_are_not_recorded() {
        let mut journal = SeenJournal::open_in_memory().expect("journal");
        let mut bad = scan("bad", 100, Decision::Unknown, 1);
        bad.ssdeep = "7:abc:def".to_owned(); // 7 is not a valid block size
        let recorded = journal
            .record_scans(&[bad, scan("good", 100, Decision::Unknown, 1)])
            .expect("record");
        assert_eq!(recorded, 1);
        assert_eq!(journal.len().expect("len"), 1);
    }

    #[test]
    fn touch_and_prune() {
        let mut journal = SeenJournal::open_in_memory().expect("journal");
        journal
            .record_scans(&[
                scan("a", 100, Decision::Unknown, 1),
                scan("b", 200, Decision::Unknown, 1),
                scan("c", 300, Decision::Unknown, 1),
            ])
            .expect("record");
        let touched = journal
            .touch(&[
                SeenTouch {
                    sha256: "sha256:a".to_owned(),
                    path: Some("/usr/bin/a".to_owned()),
                    seen_at_ms: 1_000,
                },
                SeenTouch {
                    sha256: "sha256:zzz".to_owned(),
                    path: None,
                    seen_at_ms: 1_000,
                },
            ])
            .expect("touch");
        assert_eq!(touched, 1);
        // b is below the window, then the cap keeps the newest one (a).
        assert_eq!(journal.prune(250, 1).expect("prune"), 2);
        let left = journal.due(9, "m1", 0, 10).expect("due");
        assert_eq!(left.len(), 1);
        assert_eq!(left[0].path.as_deref(), Some("/usr/bin/a"));
        assert_eq!(
            journal.latest_model().expect("model").as_deref(),
            Some("m1")
        );
    }
}
