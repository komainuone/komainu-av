//! # komainu-av-store
//!
//! SQLite-backed reference store (spec §8, ADR-0004):
//!
//! - [`ReferenceRecord`]: one stored reference with all §8 fields,
//! - [`ReferenceManifest`]: importable JSON manifest of references,
//! - [`ReferenceStore`]: SQLite persistence with epoch management,
//! - [`ReferenceSnapshot`]: immutable read-only view of one epoch
//!   (revoked references excluded), the only form inference may use,
//! - [`quarantine`]: the unprivileged quarantine vault of blocked objects
//!   (spec §3, §8),
//! - [`seen`]: the daemon's journal of scanned files, input of the retro
//!   rescan after a store update.
//!
//! Every content change (manifest import, revocation) starts a new epoch;
//! snapshots of older epochs remain reproducible. Signature verification of
//! manifests is deliberately not implemented yet — Phase 1 treats every
//! manifest as a development (audit-only) artifact; signing arrives with
//! the model/policy manifest work of Phase 3 (ADR-0004).

pub mod quarantine;
pub mod seen;

use std::path::Path;

use komainu_av_core::{ReferenceLabel, Score};
use komainu_av_digest::Digest;
use rusqlite::{params, Connection, OptionalExtension};
use serde::{Deserialize, Serialize};

/// One reference in the store (spec §8).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ReferenceRecord {
    /// Stable identifier of the reference.
    pub reference_id: String,
    /// ssdeep digest of the reference sample.
    pub ssdeep_digest: Digest,
    /// `malicious`, `benign` or `ambiguous`.
    pub label: ReferenceLabel,
    /// Malware family or benign project/package line.
    pub family_or_project: String,
    /// Confidence of the label, `0.0..=1.0`.
    pub label_confidence: Score,
    /// Manifest the reference came from.
    pub source_manifest: String,
    /// Unix timestamp when the reference became usable.
    pub available_at: i64,
    /// Unix timestamp of revocation, if revoked.
    pub revoked_at: Option<i64>,
}

/// Importable manifest of references (JSON).
///
/// `label_confidence` defaults to `1.0` and `available_at` to the manifest's
/// `created_at` when omitted.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ReferenceManifest {
    /// Manifest schema version; currently 1.
    pub manifest_version: u32,
    /// Name of the source corpus or tool that produced the manifest.
    pub source: String,
    /// Unix timestamp of manifest creation.
    pub created_at: i64,
    /// References to import.
    pub references: Vec<ManifestReference>,
}

/// One reference as written in a manifest.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ManifestReference {
    /// Stable identifier of the reference.
    pub reference_id: String,
    /// ssdeep digest, `block:hash1:hash2`.
    pub ssdeep_digest: Digest,
    /// Label of the reference.
    pub label: ReferenceLabel,
    /// Malware family or benign project.
    pub family_or_project: String,
    /// Label confidence, `0.0..=1.0` (defaults to 1.0).
    #[serde(default = "one_confidence")]
    pub label_confidence: Score,
    /// Available since (defaults to manifest `created_at`).
    #[serde(default)]
    pub available_at: Option<i64>,
}

fn one_confidence() -> Score {
    Score::new(1.0).expect("1.0 is a valid score")
}

impl ReferenceManifest {
    /// Parses and validates a manifest from JSON.
    ///
    /// # Errors
    ///
    /// Returns [`StoreError::Manifest`] when the JSON does not parse or a
    /// field violates its constraints.
    pub fn from_json_str(input: &str) -> Result<Self, StoreError> {
        let manifest: ReferenceManifest =
            serde_json::from_str(input).map_err(|err| StoreError::Manifest(err.to_string()))?;
        if manifest.manifest_version != 1 {
            return Err(StoreError::Manifest(format!(
                "unsupported manifest_version {} (expected 1)",
                manifest.manifest_version
            )));
        }
        if manifest.source.trim().is_empty() {
            return Err(StoreError::Manifest("source must not be empty".to_owned()));
        }
        for reference in &manifest.references {
            if reference.reference_id.trim().is_empty() {
                return Err(StoreError::Manifest(
                    "reference_id must not be empty".to_owned(),
                ));
            }
            if reference.family_or_project.trim().is_empty() {
                return Err(StoreError::Manifest(
                    "family_or_project must not be empty".to_owned(),
                ));
            }
        }
        Ok(manifest)
    }
}

/// Result of [`ReferenceStore::revoke_many`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RevokeSummary {
    /// Epoch after the call (new epoch, or the unchanged current one).
    pub epoch: u64,
    /// References revoked by this call.
    pub revoked: usize,
    /// Identifiers skipped (unknown or already revoked).
    pub skipped: usize,
}

/// Immutable read-only view of one epoch (the only input to inference).
#[derive(Debug, Clone, PartialEq)]
pub struct ReferenceSnapshot {
    /// Epoch number of the snapshot.
    pub epoch: u64,
    /// Active (non-revoked) references of the epoch.
    pub records: Vec<ReferenceRecord>,
}

impl ReferenceSnapshot {
    /// Returns an empty snapshot of epoch 0 (the state before any import).
    pub fn empty() -> Self {
        Self {
            epoch: 0,
            records: Vec::new(),
        }
    }
}

/// SQLite-backed reference store.
pub struct ReferenceStore {
    conn: Connection,
}

impl ReferenceStore {
    /// Opens (or creates) a store database at `path`.
    ///
    /// # Errors
    ///
    /// Returns [`StoreError::Open`] when the database cannot be opened or
    /// initialized.
    pub fn open(path: &Path) -> Result<Self, StoreError> {
        let conn = Connection::open(path).map_err(StoreError::Open)?;
        Self::init(conn)
    }

    /// Opens an in-memory store (tests, on-demand scans).
    ///
    /// # Errors
    ///
    /// Returns [`StoreError::Open`] on initialization failure.
    pub fn open_in_memory() -> Result<Self, StoreError> {
        let conn = Connection::open_in_memory().map_err(StoreError::Open)?;
        Self::init(conn)
    }

    /// Opens an existing store database read-only (scanner worker).
    ///
    /// Every later mutating call fails with a SQLite error; the worker must
    /// not be able to modify references (spec §4: read-only access to
    /// models and references).
    ///
    /// # Errors
    ///
    /// Returns [`StoreError::Open`] when the database does not exist or
    /// cannot be opened.
    pub fn open_read_only(path: &Path) -> Result<Self, StoreError> {
        let conn = Connection::open_with_flags(path, rusqlite::OpenFlags::SQLITE_OPEN_READ_ONLY)
            .map_err(StoreError::Open)?;
        // Verify the schema is present so a wrong file fails fast.
        conn.query_row("SELECT MAX(epoch) FROM epochs", [], |_| Ok(()))
            .map_err(StoreError::Open)?;
        Ok(Self { conn })
    }

    fn init(conn: Connection) -> Result<Self, StoreError> {
        conn.execute_batch(
            "CREATE TABLE IF NOT EXISTS epochs (
                 epoch        INTEGER PRIMARY KEY,
                 created_at   INTEGER NOT NULL,
                 change_kind  TEXT NOT NULL,
                 detail       TEXT NOT NULL
             );
             CREATE TABLE IF NOT EXISTS references_ (
                 reference_id     TEXT PRIMARY KEY,
                 ssdeep_digest    TEXT NOT NULL,
                 label            TEXT NOT NULL CHECK (label IN ('malicious','benign','ambiguous')),
                 family_or_project TEXT NOT NULL,
                 label_confidence REAL NOT NULL,
                 source_manifest  TEXT NOT NULL,
                 available_at     INTEGER NOT NULL,
                 revoked_at       INTEGER
             );
             CREATE TABLE IF NOT EXISTS reference_history (
                 seq              INTEGER PRIMARY KEY AUTOINCREMENT,
                 epoch            INTEGER NOT NULL,
                 reference_id     TEXT NOT NULL,
                 action           TEXT NOT NULL CHECK (action IN ('upsert','revoke')),
                 ssdeep_digest    TEXT,
                 label            TEXT,
                 family_or_project TEXT,
                 label_confidence REAL,
                 source_manifest  TEXT,
                 available_at     INTEGER
             );
             CREATE INDEX IF NOT EXISTS idx_reference_history_epoch
                 ON reference_history(epoch, seq);",
        )
        .map_err(StoreError::Open)?;
        Ok(Self { conn })
    }

    /// Current epoch number (0 before any change).
    ///
    /// # Errors
    ///
    /// Returns [`StoreError::Query`] on database failure.
    pub fn current_epoch(&self) -> Result<u64, StoreError> {
        let epoch: Option<i64> = self
            .conn
            .query_row("SELECT MAX(epoch) FROM epochs", [], |row| {
                row.get::<_, Option<i64>>(0)
            })
            .optional()
            .map_err(StoreError::Query)?
            .flatten();
        Ok(epoch.unwrap_or(0) as u64)
    }

    /// Imports a manifest atomically and starts a new epoch.
    ///
    /// Existing references with the same `reference_id` are replaced.
    ///
    /// # Errors
    ///
    /// Returns [`StoreError::Query`] on database failure.
    pub fn import_manifest(&mut self, manifest: &ReferenceManifest) -> Result<u64, StoreError> {
        let tx = self.conn.transaction().map_err(StoreError::Query)?;

        let mut new_epoch: i64 = 1;
        if let Some(max) = tx
            .query_row("SELECT MAX(epoch) FROM epochs", [], |row| {
                row.get::<_, Option<i64>>(0)
            })
            .optional()
            .map_err(StoreError::Query)?
            .flatten()
        {
            new_epoch = max + 1;
        }

        for reference in &manifest.references {
            let available_at = reference.available_at.unwrap_or(manifest.created_at);
            tx.execute(
                "INSERT INTO references_
                     (reference_id, ssdeep_digest, label, family_or_project,
                      label_confidence, source_manifest, available_at, revoked_at)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, NULL)
                 ON CONFLICT(reference_id) DO UPDATE SET
                     ssdeep_digest = excluded.ssdeep_digest,
                     label = excluded.label,
                     family_or_project = excluded.family_or_project,
                     label_confidence = excluded.label_confidence,
                     source_manifest = excluded.source_manifest,
                     available_at = excluded.available_at,
                     revoked_at = NULL",
                params![
                    reference.reference_id,
                    reference.ssdeep_digest.to_string(),
                    reference.label.as_str(),
                    reference.family_or_project,
                    f64::from(reference.label_confidence),
                    manifest.source,
                    available_at,
                ],
            )
            .map_err(StoreError::Query)?;
            tx.execute(
                "INSERT INTO reference_history
                     (epoch, reference_id, action, ssdeep_digest, label,
                      family_or_project, label_confidence, source_manifest, available_at)
                 VALUES (?1, ?2, 'upsert', ?3, ?4, ?5, ?6, ?7, ?8)",
                params![
                    new_epoch,
                    reference.reference_id,
                    reference.ssdeep_digest.to_string(),
                    reference.label.as_str(),
                    reference.family_or_project,
                    f64::from(reference.label_confidence),
                    manifest.source,
                    available_at,
                ],
            )
            .map_err(StoreError::Query)?;
        }

        tx.execute(
            "INSERT INTO epochs (epoch, created_at, change_kind, detail) VALUES (?1, ?2, 'import', ?3)",
            params![new_epoch, manifest.created_at, manifest.source],
        )
        .map_err(StoreError::Query)?;

        tx.commit().map_err(StoreError::Query)?;
        Ok(new_epoch as u64)
    }

    /// Revokes a reference and starts a new epoch.
    ///
    /// # Errors
    ///
    /// Returns [`StoreError::UnknownReference`] when `reference_id` is not
    /// present, or [`StoreError::Query`] on database failure.
    pub fn revoke(&mut self, reference_id: &str, revoked_at: i64) -> Result<u64, StoreError> {
        let tx = self.conn.transaction().map_err(StoreError::Query)?;

        let updated = tx
            .execute(
                "UPDATE references_ SET revoked_at = ?2 WHERE reference_id = ?1 AND revoked_at IS NULL",
                params![reference_id, revoked_at],
            )
            .map_err(StoreError::Query)?;
        if updated == 0 {
            // Distinguish "never existed" from "already revoked".
            let known: Option<i64> = tx
                .query_row(
                    "SELECT 1 FROM references_ WHERE reference_id = ?1",
                    params![reference_id],
                    |row| row.get(0),
                )
                .optional()
                .map_err(StoreError::Query)?;
            if known.is_none() {
                return Err(StoreError::UnknownReference(reference_id.to_owned()));
            }
            return Err(StoreError::AlreadyRevoked(reference_id.to_owned()));
        }

        let mut new_epoch: i64 = 1;
        if let Some(max) = tx
            .query_row("SELECT MAX(epoch) FROM epochs", [], |row| {
                row.get::<_, Option<i64>>(0)
            })
            .optional()
            .map_err(StoreError::Query)?
            .flatten()
        {
            new_epoch = max + 1;
        }
        tx.execute(
            "INSERT INTO epochs (epoch, created_at, change_kind, detail) VALUES (?1, ?2, 'revoke', ?3)",
            params![new_epoch, revoked_at, reference_id],
        )
        .map_err(StoreError::Query)?;
        tx.execute(
            "INSERT INTO reference_history (epoch, reference_id, action) VALUES (?1, ?2, 'revoke')",
            params![new_epoch, reference_id],
        )
        .map_err(StoreError::Query)?;

        tx.commit().map_err(StoreError::Query)?;
        Ok(new_epoch as u64)
    }

    /// Revokes several references in one epoch (one atomic transaction).
    ///
    /// Unknown and already revoked identifiers are skipped and counted. When
    /// nothing is revoked, no epoch is created and the current epoch is
    /// returned.
    ///
    /// # Errors
    ///
    /// Returns [`StoreError::Query`] on database failure.
    pub fn revoke_many(
        &mut self,
        reference_ids: &[String],
        revoked_at: i64,
        detail: &str,
    ) -> Result<RevokeSummary, StoreError> {
        let tx = self.conn.transaction().map_err(StoreError::Query)?;
        let current: i64 = tx
            .query_row("SELECT COALESCE(MAX(epoch), 0) FROM epochs", [], |row| {
                row.get(0)
            })
            .map_err(StoreError::Query)?;
        let new_epoch = current + 1;
        let mut revoked = 0usize;
        for id in reference_ids {
            let updated = tx
                .execute(
                    "UPDATE references_ SET revoked_at = ?2 WHERE reference_id = ?1 AND revoked_at IS NULL",
                    params![id, revoked_at],
                )
                .map_err(StoreError::Query)?;
            if updated > 0 {
                tx.execute(
                    "INSERT INTO reference_history (epoch, reference_id, action) VALUES (?1, ?2, 'revoke')",
                    params![new_epoch, id],
                )
                .map_err(StoreError::Query)?;
                revoked += 1;
            }
        }
        if revoked == 0 {
            tx.rollback().map_err(StoreError::Query)?;
            return Ok(RevokeSummary {
                epoch: current as u64,
                revoked: 0,
                skipped: reference_ids.len(),
            });
        }
        tx.execute(
            "INSERT INTO epochs (epoch, created_at, change_kind, detail) VALUES (?1, ?2, 'revoke', ?3)",
            params![new_epoch, revoked_at, detail],
        )
        .map_err(StoreError::Query)?;
        tx.commit().map_err(StoreError::Query)?;
        Ok(RevokeSummary {
            epoch: new_epoch as u64,
            revoked,
            skipped: reference_ids.len() - revoked,
        })
    }

    /// Takes a read-only snapshot of `epoch` (references active at that
    /// epoch). With `None`, snapshots the current epoch.
    ///
    /// A reference revoked in epoch R is visible in snapshots of epochs
    /// `< R` and hidden from epochs `>= R`, so older snapshots stay
    /// reproducible.
    ///
    /// # Errors
    ///
    /// Returns [`StoreError::UnknownEpoch`] for a nonexistent epoch or
    /// [`StoreError::Query`] on database failure.
    pub fn snapshot(&self, epoch: Option<u64>) -> Result<ReferenceSnapshot, StoreError> {
        let epoch = match epoch {
            Some(e) => e,
            None => self.current_epoch()?,
        };
        if epoch == 0 {
            return Ok(ReferenceSnapshot::empty());
        }
        let exists: Option<i64> = self
            .conn
            .query_row(
                "SELECT 1 FROM epochs WHERE epoch = ?1",
                params![epoch as i64],
                |row| row.get(0),
            )
            .optional()
            .map_err(StoreError::Query)?;
        if exists.is_none() {
            return Err(StoreError::UnknownEpoch(epoch));
        }

        let has_history: bool = self
            .conn
            .query_row(
                "SELECT EXISTS(SELECT 1 FROM sqlite_master WHERE type='table' AND name='reference_history')",
                [],
                |row| row.get(0),
            )
            .unwrap_or(false)
            && self
                .conn
                .query_row("SELECT EXISTS(SELECT 1 FROM reference_history)", [], |row| {
                    row.get(0)
                })
                .unwrap_or(false);

        if has_history {
            let mut statement = self
                .conn
                .prepare(
                    "SELECT reference_id, action, ssdeep_digest, label,
                            family_or_project, label_confidence, source_manifest, available_at
                     FROM reference_history
                     WHERE epoch <= ?1
                     ORDER BY seq ASC",
                )
                .map_err(StoreError::Query)?;
            let rows = statement
                .query_map(params![epoch as i64], |row| {
                    Ok((
                        row.get::<_, String>(0)?,
                        row.get::<_, String>(1)?,
                        row.get::<_, Option<String>>(2)?,
                        row.get::<_, Option<String>>(3)?,
                        row.get::<_, Option<String>>(4)?,
                        row.get::<_, Option<f64>>(5)?,
                        row.get::<_, Option<String>>(6)?,
                        row.get::<_, Option<i64>>(7)?,
                    ))
                })
                .map_err(StoreError::Query)?;

            // First-seen order of identifiers; `seen` makes the membership
            // test O(1) (a `Vec::contains` here made snapshots quadratic:
            // minutes for a few hundred thousand references).
            let mut order: Vec<String> = Vec::new();
            let mut seen: std::collections::HashSet<String> = std::collections::HashSet::new();
            let mut active: std::collections::HashMap<String, ReferenceRecord> =
                std::collections::HashMap::new();
            for row in rows {
                let (reference_id, action, digest, label, family, confidence, source, available) =
                    row.map_err(StoreError::Query)?;
                if action == "revoke" {
                    active.remove(&reference_id);
                    continue;
                }
                let record = ReferenceRecord {
                    reference_id: reference_id.clone(),
                    ssdeep_digest: digest
                        .unwrap_or_default()
                        .parse()
                        .map_err(StoreError::Digest)?,
                    label: label
                        .unwrap_or_default()
                        .parse()
                        .map_err(StoreError::Label)?,
                    family_or_project: family.unwrap_or_default(),
                    label_confidence: Score::new(confidence.unwrap_or(1.0))
                        .map_err(StoreError::Score)?,
                    source_manifest: source.unwrap_or_default(),
                    available_at: available.unwrap_or(0),
                    revoked_at: None,
                };
                if seen.insert(reference_id.clone()) {
                    order.push(reference_id.clone());
                }
                active.insert(reference_id, record);
            }
            let records = order
                .into_iter()
                .filter_map(|id| active.remove(&id))
                .collect();
            return Ok(ReferenceSnapshot { epoch, records });
        }

        // Fallback for legacy databases created before `reference_history`.
        // Epoch number in which each reference was revoked (latest wins).
        let mut revoke_epoch: std::collections::HashMap<String, i64> =
            std::collections::HashMap::new();
        {
            let mut statement = self
                .conn
                .prepare(
                    "SELECT detail, MAX(epoch) FROM epochs
                     WHERE change_kind = 'revoke' GROUP BY detail",
                )
                .map_err(StoreError::Query)?;
            let rows = statement
                .query_map([], |row| {
                    Ok((row.get::<_, String>(0)?, row.get::<_, i64>(1)?))
                })
                .map_err(StoreError::Query)?;
            for row in rows {
                let (reference_id, at_epoch) = row.map_err(StoreError::Query)?;
                revoke_epoch.insert(reference_id, at_epoch);
            }
        }

        let mut statement = self
            .conn
            .prepare(
                "SELECT reference_id, ssdeep_digest, label, family_or_project,
                        label_confidence, source_manifest, available_at, revoked_at
                 FROM references_",
            )
            .map_err(StoreError::Query)?;
        let rows = statement
            .query_map([], |row| {
                Ok((
                    row.get::<_, String>(0)?,
                    row.get::<_, String>(1)?,
                    row.get::<_, String>(2)?,
                    row.get::<_, String>(3)?,
                    row.get::<_, f64>(4)?,
                    row.get::<_, String>(5)?,
                    row.get::<_, i64>(6)?,
                    row.get::<_, Option<i64>>(7)?,
                ))
            })
            .map_err(StoreError::Query)?;

        let mut records = Vec::new();
        for row in rows {
            let (reference_id, digest, label, family, confidence, source, available, revoked) =
                row.map_err(StoreError::Query)?;
            if let Some(revoked_at) = revoked {
                // Hidden from the epoch of its revocation onward.
                let hidden = revoke_epoch
                    .get(&reference_id)
                    .is_some_and(|at_epoch| *at_epoch <= epoch as i64);
                if hidden {
                    continue;
                }
                let _ = revoked_at;
            }
            records.push(ReferenceRecord {
                reference_id,
                ssdeep_digest: digest.parse().map_err(StoreError::Digest)?,
                label: label.parse().map_err(StoreError::Label)?,
                family_or_project: family,
                label_confidence: Score::new(confidence).map_err(StoreError::Score)?,
                source_manifest: source,
                available_at: available,
                revoked_at: None,
            });
        }
        Ok(ReferenceSnapshot { epoch, records })
    }
}

/// Size marker of the history up to an epoch: the number of history rows
/// and the largest sequence number. A layered index base records it so a
/// worker can tell cheaply whether the base was built from this store's
/// history (see `komainu_av_ml::index_file`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HistoryMarker {
    /// History rows with `epoch <= E`.
    pub rows: u64,
    /// Largest `seq` among them (0 when there are none).
    pub max_seq: i64,
    /// SHA-256 over the epoch log up to `E` (number, creation time, kind,
    /// detail) and the last history row: tells a foreign store with the
    /// same row count apart without reading the whole history.
    pub fingerprint: [u8; 32],
}

/// Every reference ever seen up to an epoch, in first-seen order.
///
/// The order is exactly the order of [`ReferenceStore::snapshot`]; a
/// reference revoked at the epoch keeps its slot with `None`, because a
/// later re-import puts it back into that same slot.
#[derive(Debug, Clone, PartialEq)]
pub struct SlotSnapshot {
    /// Epoch of the slots.
    pub epoch: u64,
    /// `(reference_id, active record or None when revoked)`.
    pub slots: Vec<(String, Option<ReferenceRecord>)>,
    /// History marker at `epoch`.
    pub marker: HistoryMarker,
}

/// History changes in `(from_epoch, epoch]`, in sequence order: an upsert
/// carries the new record, a revocation `None`.
#[derive(Debug, Clone, PartialEq)]
pub struct ChangeSet {
    /// Exclusive lower epoch bound (the base epoch).
    pub from_epoch: u64,
    /// Inclusive upper epoch bound.
    pub epoch: u64,
    /// `(reference_id, Some(record) for an upsert, None for a revocation)`.
    pub changes: Vec<(String, Option<ReferenceRecord>)>,
}

impl ReferenceStore {
    /// True when the store keeps the per-epoch reference history that
    /// slot snapshots and change sets need (every store created by this
    /// version does; legacy databases may not).
    pub fn has_history(&self) -> bool {
        self.conn
            .query_row(
                "SELECT EXISTS(SELECT 1 FROM sqlite_master WHERE type='table' AND name='reference_history')",
                [],
                |row| row.get(0),
            )
            .unwrap_or(false)
    }

    fn resolve_epoch(&self, epoch: Option<u64>) -> Result<u64, StoreError> {
        let epoch = match epoch {
            Some(epoch) => epoch,
            None => self.current_epoch()?,
        };
        if epoch == 0 {
            return Ok(0);
        }
        let exists: bool = self
            .conn
            .query_row(
                "SELECT EXISTS(SELECT 1 FROM epochs WHERE epoch = ?1)",
                params![epoch as i64],
                |row| row.get(0),
            )
            .map_err(StoreError::Query)?;
        if exists {
            Ok(epoch)
        } else {
            Err(StoreError::UnknownEpoch(epoch))
        }
    }

    /// History marker at `epoch`.
    ///
    /// # Errors
    ///
    /// Returns [`StoreError::Query`] when the history cannot be read.
    pub fn history_marker(&self, epoch: u64) -> Result<HistoryMarker, StoreError> {
        use sha2::{Digest as _, Sha256};
        let mut h = Sha256::new();
        let field = |h: &mut Sha256, bytes: &[u8]| {
            h.update((bytes.len() as u64).to_le_bytes());
            h.update(bytes);
        };
        {
            let mut statement = self
                .conn
                .prepare(
                    "SELECT epoch, created_at, change_kind, detail FROM epochs
                     WHERE epoch <= ?1 ORDER BY epoch",
                )
                .map_err(StoreError::Query)?;
            let rows = statement
                .query_map(params![epoch as i64], |row| {
                    Ok((
                        row.get::<_, i64>(0)?,
                        row.get::<_, i64>(1)?,
                        row.get::<_, String>(2)?,
                        row.get::<_, String>(3)?,
                    ))
                })
                .map_err(StoreError::Query)?;
            for row in rows {
                let (e, created, kind, detail) = row.map_err(StoreError::Query)?;
                field(&mut h, &e.to_le_bytes());
                field(&mut h, &created.to_le_bytes());
                field(&mut h, kind.as_bytes());
                field(&mut h, detail.as_bytes());
            }
        }
        if !self.has_history() {
            return Ok(HistoryMarker {
                rows: 0,
                max_seq: 0,
                fingerprint: h.finalize().into(),
            });
        }
        let (rows, max_seq): (u64, i64) = self
            .conn
            .query_row(
                "SELECT COUNT(*), COALESCE(MAX(seq), 0) FROM reference_history WHERE epoch <= ?1",
                params![epoch as i64],
                |row| Ok((row.get::<_, i64>(0)? as u64, row.get(1)?)),
            )
            .map_err(StoreError::Query)?;
        let last: Option<(i64, String, String, String, String, String)> = self
            .conn
            .query_row(
                "SELECT epoch, reference_id, action, COALESCE(ssdeep_digest, ''),
                        COALESCE(label, ''), COALESCE(family_or_project, '')
                 FROM reference_history WHERE seq = ?1",
                params![max_seq],
                |row| {
                    Ok((
                        row.get(0)?,
                        row.get(1)?,
                        row.get(2)?,
                        row.get(3)?,
                        row.get(4)?,
                        row.get(5)?,
                    ))
                },
            )
            .optional()
            .map_err(StoreError::Query)?;
        field(&mut h, &rows.to_le_bytes());
        field(&mut h, &max_seq.to_le_bytes());
        if let Some((e, id, action, digest, label, family)) = last {
            field(&mut h, &e.to_le_bytes());
            for s in [id, action, digest, label, family] {
                field(&mut h, s.as_bytes());
            }
        }
        Ok(HistoryMarker {
            rows,
            max_seq,
            fingerprint: h.finalize().into(),
        })
    }

    /// History rows with `lo < epoch <= hi`, in sequence order.
    fn history_rows(
        &self,
        lo: u64,
        hi: u64,
    ) -> Result<Vec<(String, Option<ReferenceRecord>)>, StoreError> {
        if !self.has_history() {
            return Err(StoreError::NoHistory);
        }
        let mut statement = self
            .conn
            .prepare(
                "SELECT reference_id, action, ssdeep_digest, label,
                        family_or_project, label_confidence, source_manifest, available_at
                 FROM reference_history
                 WHERE epoch > ?1 AND epoch <= ?2
                 ORDER BY seq ASC",
            )
            .map_err(StoreError::Query)?;
        let rows = statement
            .query_map(params![lo as i64, hi as i64], |row| {
                Ok((
                    row.get::<_, String>(0)?,
                    row.get::<_, String>(1)?,
                    row.get::<_, Option<String>>(2)?,
                    row.get::<_, Option<String>>(3)?,
                    row.get::<_, Option<String>>(4)?,
                    row.get::<_, Option<f64>>(5)?,
                    row.get::<_, Option<String>>(6)?,
                    row.get::<_, Option<i64>>(7)?,
                ))
            })
            .map_err(StoreError::Query)?;
        let mut out = Vec::new();
        for row in rows {
            let (reference_id, action, digest, label, family, confidence, source, available) =
                row.map_err(StoreError::Query)?;
            if action == "revoke" {
                out.push((reference_id, None));
                continue;
            }
            let record = ReferenceRecord {
                reference_id: reference_id.clone(),
                ssdeep_digest: digest
                    .unwrap_or_default()
                    .parse()
                    .map_err(StoreError::Digest)?,
                label: label
                    .unwrap_or_default()
                    .parse()
                    .map_err(StoreError::Label)?,
                family_or_project: family.unwrap_or_default(),
                label_confidence: Score::new(confidence.unwrap_or(1.0))
                    .map_err(StoreError::Score)?,
                source_manifest: source.unwrap_or_default(),
                available_at: available.unwrap_or(0),
                revoked_at: None,
            };
            out.push((reference_id, Some(record)));
        }
        Ok(out)
    }

    /// Every reference seen up to `epoch` (`None` = current) in first-seen
    /// order, revoked ones as `None`: the slot layout of a layered index
    /// base. Filtering the `Some` slots gives exactly
    /// [`ReferenceStore::snapshot`].
    ///
    /// # Errors
    ///
    /// [`StoreError::NoHistory`] for a legacy database without history,
    /// [`StoreError::UnknownEpoch`] for a nonexistent epoch, otherwise
    /// query and parse errors.
    pub fn slots(&self, epoch: Option<u64>) -> Result<SlotSnapshot, StoreError> {
        let epoch = self.resolve_epoch(epoch)?;
        let marker = self.history_marker(epoch)?;
        let mut position: std::collections::HashMap<String, usize> =
            std::collections::HashMap::new();
        let mut slots: Vec<(String, Option<ReferenceRecord>)> = Vec::new();
        for (reference_id, change) in self.history_rows(0, epoch)? {
            match (change, position.get(&reference_id)) {
                (Some(record), Some(&i)) => slots[i].1 = Some(record),
                (Some(record), None) => {
                    position.insert(reference_id.clone(), slots.len());
                    slots.push((reference_id, Some(record)));
                }
                (None, Some(&i)) => slots[i].1 = None,
                // A revocation of a never-imported id changes nothing.
                (None, None) => {}
            }
        }
        Ok(SlotSnapshot {
            epoch,
            slots,
            marker,
        })
    }

    /// History changes after `from_epoch` up to `epoch` (`None` = current).
    ///
    /// # Errors
    ///
    /// As [`ReferenceStore::slots`].
    pub fn changes_since(
        &self,
        from_epoch: u64,
        epoch: Option<u64>,
    ) -> Result<ChangeSet, StoreError> {
        let epoch = self.resolve_epoch(epoch)?;
        let changes = if epoch > from_epoch {
            self.history_rows(from_epoch, epoch)?
        } else {
            Vec::new()
        };
        Ok(ChangeSet {
            from_epoch,
            epoch,
            changes,
        })
    }
}

/// Store operation failed.
#[derive(Debug, thiserror::Error)]
pub enum StoreError {
    /// The database could not be opened or initialized.
    #[error("cannot open reference store: {0}")]
    Open(rusqlite::Error),
    /// A query or transaction failed.
    #[error("reference store query failed: {0}")]
    Query(rusqlite::Error),
    /// The manifest is malformed.
    #[error("invalid manifest: {0}")]
    Manifest(String),
    /// A stored digest does not parse.
    #[error("stored digest is invalid: {0}")]
    Digest(komainu_av_digest::DigestError),
    /// A stored label is unknown.
    #[error("stored label is unknown: {0}")]
    Label(komainu_av_core::policy::UnknownReferenceLabel),
    /// A stored confidence is out of range.
    #[error("stored label_confidence is invalid")]
    Score(#[from] komainu_av_core::ScoreError),
    /// The database predates the per-epoch reference history.
    #[error("reference store has no history table (legacy database)")]
    NoHistory,
    /// The reference does not exist.
    #[error("unknown reference: {0}")]
    UnknownReference(String),
    /// The reference was already revoked.
    #[error("reference already revoked: {0}")]
    AlreadyRevoked(String),
    /// The epoch does not exist.
    #[error("unknown epoch: {0}")]
    UnknownEpoch(u64),
}

impl From<rusqlite::Error> for StoreError {
    fn from(err: rusqlite::Error) -> Self {
        StoreError::Query(err)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn revoke_many_uses_one_epoch_and_skips_unknown() {
        let mut store = ReferenceStore::open_in_memory().expect("store");
        store.import_manifest(&manifest()).expect("import");
        let ids = vec![
            "mal-001".to_owned(),
            "nope".to_owned(),
            "ben-001".to_owned(),
        ];
        let summary = store
            .revoke_many(&ids, 1_770_000_000, "review")
            .expect("revoke");
        assert_eq!(summary.epoch, 2);
        assert_eq!((summary.revoked, summary.skipped), (2, 1));
        assert!(store.snapshot(None).expect("snapshot").records.is_empty());
        // Epoch 1 stays reproducible.
        assert_eq!(store.snapshot(Some(1)).expect("snapshot").records.len(), 2);
        // Nothing left to revoke: no new epoch.
        let again = store
            .revoke_many(&ids, 1_770_000_001, "review")
            .expect("revoke");
        assert_eq!((again.epoch, again.revoked, again.skipped), (2, 0, 3));
        assert_eq!(store.current_epoch().expect("epoch"), 2);
    }

    fn manifest() -> ReferenceManifest {
        ReferenceManifest {
            manifest_version: 1,
            source: "test-corpus".to_owned(),
            created_at: 1_760_000_000,
            references: vec![
                ManifestReference {
                    reference_id: "mal-001".to_owned(),
                    ssdeep_digest: "1536:zzyPTO6LG1YVOklShzbJBl6SHo6AxjLuLr:zaTRTOkgzbBpHBAVu/"
                        .parse()
                        .expect("valid digest"),
                    label: ReferenceLabel::Malicious,
                    family_or_project: "family-a".to_owned(),
                    label_confidence: one_confidence(),
                    available_at: None,
                },
                ManifestReference {
                    reference_id: "ben-001".to_owned(),
                    ssdeep_digest: "1536:ouyPTO6LG1YVOklShzbJBl6SHo6AxjLuLr:ohTRTOkgzbBpHBAVu/"
                        .parse()
                        .expect("valid digest"),
                    label: ReferenceLabel::Benign,
                    family_or_project: "project-x".to_owned(),
                    label_confidence: Score::new(0.9).expect("valid"),
                    available_at: Some(1_750_000_000),
                },
            ],
        }
    }

    #[test]
    fn import_creates_epoch_one_and_snapshot() {
        let mut store = ReferenceStore::open_in_memory().expect("open");
        assert_eq!(store.current_epoch().expect("epoch"), 0);
        assert!(store.snapshot(None).expect("snapshot").records.is_empty());

        let epoch = store.import_manifest(&manifest()).expect("import");
        assert_eq!(epoch, 1);
        let snapshot = store.snapshot(None).expect("snapshot");
        assert_eq!(snapshot.epoch, 1);
        assert_eq!(snapshot.records.len(), 2);
        let ben = snapshot
            .records
            .iter()
            .find(|r| r.reference_id == "ben-001")
            .expect("benign record");
        assert_eq!(ben.available_at, 1_750_000_000);
        assert_eq!(ben.source_manifest, "test-corpus");
    }

    #[test]
    fn reimport_upserts_records_and_bumps_epoch() {
        let mut store = ReferenceStore::open_in_memory().expect("open");
        store.import_manifest(&manifest()).expect("first import");
        // Re-import is an upsert: records absent from the new manifest stay
        // (removal is revocation, not import); records present are replaced.
        let mut changed = manifest();
        changed.references[0].family_or_project = "family-a-v2".to_owned();
        let epoch = store.import_manifest(&changed).expect("second import");
        assert_eq!(epoch, 2);
        let snapshot = store.snapshot(None).expect("snapshot");
        assert_eq!(snapshot.records.len(), 2);
        assert!(snapshot
            .records
            .iter()
            .any(|r| r.family_or_project == "family-a-v2"));
    }

    #[test]
    fn revocation_hides_reference_and_bumps_epoch() {
        let mut store = ReferenceStore::open_in_memory().expect("open");
        store.import_manifest(&manifest()).expect("import");

        let epoch = store.revoke("mal-001", 1_761_000_000).expect("revoke");
        assert_eq!(epoch, 2);
        let current = store.snapshot(None).expect("snapshot");
        assert!(current.records.iter().all(|r| r.reference_id != "mal-001"));

        // The old epoch remains reproducible with the reference present.
        let old = store.snapshot(Some(1)).expect("old snapshot");
        assert!(old.records.iter().any(|r| r.reference_id == "mal-001"));

        assert!(matches!(
            store.revoke("mal-001", 1_762_000_000),
            Err(StoreError::AlreadyRevoked(_))
        ));
        assert!(matches!(
            store.revoke("nope", 0),
            Err(StoreError::UnknownReference(_))
        ));
    }

    #[test]
    fn reimport_after_revocation_preserves_intermediate_revoked_epoch() {
        let mut store = ReferenceStore::open_in_memory().expect("open");
        store.import_manifest(&manifest()).expect("epoch 1 import");
        store
            .revoke("mal-001", 1_761_000_000)
            .expect("epoch 2 revoke");
        store
            .import_manifest(&manifest())
            .expect("epoch 3 re-import");

        let ep1 = store.snapshot(Some(1)).expect("epoch 1");
        let ep2 = store.snapshot(Some(2)).expect("epoch 2");
        let ep3 = store.snapshot(Some(3)).expect("epoch 3");

        assert!(ep1.records.iter().any(|r| r.reference_id == "mal-001"));
        assert!(
            ep2.records.iter().all(|r| r.reference_id != "mal-001"),
            "epoch 2 snapshot must still hide the revoked reference after epoch 3 re-import"
        );
        assert!(ep3.records.iter().any(|r| r.reference_id == "mal-001"));
    }

    #[test]
    fn unknown_epoch_is_rejected() {
        let store = ReferenceStore::open_in_memory().expect("open");
        assert!(matches!(
            store.snapshot(Some(9)),
            Err(StoreError::UnknownEpoch(9))
        ));
    }

    #[test]
    fn manifest_json_roundtrip_and_validation() {
        let manifest = manifest();
        let json = serde_json::to_string(&manifest).expect("serialize");
        let back = ReferenceManifest::from_json_str(&json).expect("parse");
        assert_eq!(back, manifest);

        let bad_version = json.replace("\"manifest_version\":1", "\"manifest_version\":2");
        assert!(ReferenceManifest::from_json_str(&bad_version).is_err());
        assert!(ReferenceManifest::from_json_str("not json").is_err());
    }

    #[test]
    fn manifest_defaults_confidence_and_availability() {
        let json = r#"{
            "manifest_version": 1,
            "source": "s",
            "created_at": 100,
            "references": [{
                "reference_id": "r1",
                "ssdeep_digest": "3:4:4",
                "label": "benign",
                "family_or_project": "p"
            }]
        }"#;
        let manifest = ReferenceManifest::from_json_str(json).expect("valid");
        assert_eq!(
            manifest.references[0].label_confidence,
            Score::new(1.0).expect("valid")
        );
        // Availability defaults at import time, not in the manifest itself.
        assert_eq!(manifest.references[0].available_at, None);

        let mut store = ReferenceStore::open_in_memory().expect("open");
        store.import_manifest(&manifest).expect("import");
        let snapshot = store.snapshot(None).expect("snapshot");
        assert_eq!(snapshot.records[0].available_at, 100);
    }

    #[test]
    fn file_backed_store_persists() {
        let dir =
            std::env::temp_dir().join(format!("komainu-av-store-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("mkdir");
        let path = dir.join("refs.db");
        {
            let mut store = ReferenceStore::open(&path).expect("open");
            store.import_manifest(&manifest()).expect("import");
        }
        let store = ReferenceStore::open(&path).expect("reopen");
        assert_eq!(store.current_epoch().expect("epoch"), 1);
        assert_eq!(store.snapshot(None).expect("snapshot").records.len(), 2);
        std::fs::remove_file(&path).expect("cleanup");
    }
}
