//! # Quarantine vault (spec §3, §4, §8)
//!
//! Unprivileged, directory-backed vault under `quarantine_dir` holding
//! objects the daemon blocked. One quarantined object is exactly two
//! files:
//!
//! - `<EVENT_ID>.json` — the manifest: where the object came from, its
//!   SHA-256 (computed during ingestion), optional ssdeep digest, the
//!   original mode and the decision context,
//! - `<EVENT_ID>.bin` — the payload, stored **without execute bits**
//!   (`0o400`) so a quarantined object can never be executed in place.
//!
//! Security properties:
//!
//! - symlinks are rejected on ingest (the vault must contain bytes, not
//!   links to attacker-controlled content),
//! - the payload written is hashed while copied and compared with the
//!   expected SHA-256 — a file changed between scan and quarantine never
//!   enters the vault,
//! - restore re-verifies the stored payload against the manifest before
//!   writing anything, never overwrites an existing file and restores the
//!   original permission bits,
//! - vault entries are never deleted by this module; restoring keeps the
//!   quarantined copy as evidence.

use std::fs::{File, OpenOptions};
use std::io::{Read, Write};
use std::os::unix::fs::{MetadataExt, OpenOptionsExt, PermissionsExt};
use std::path::{Path, PathBuf};

use komainu_av_core::{Decision, ReasonCode};
use serde::{Deserialize, Serialize};
use sha2::{Digest as _, Sha256};

/// Manifest schema version written by this module.
const MANIFEST_VERSION: u32 = 1;
/// Permission bits of stored payloads and manifests: owner-read only, no
/// execute bits (spec §8: `0o400`/`0o000`).
const VAULT_FILE_MODE: u32 = 0o400;
/// Ingest cap; matches the scanner snapshot default so an object the
/// pipeline scanned can always be quarantined.
const MAX_INGEST_BYTES: u64 = 256 * 1024 * 1024;

/// One quarantined object's manifest (spec §3, §8).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct QuarantineEntry {
    /// Manifest schema version; currently 1.
    pub manifest_version: u32,
    /// Audit event identifier that caused the quarantine (also the vault
    /// file name stem, e.g. `ev_000042`).
    pub event_id: String,
    /// Where the object lived before quarantine.
    pub original_path: String,
    /// `sha256:<64 hex>` of the stored payload, computed during ingest.
    pub sha256: String,
    /// ssdeep digest when the worker computed one (absent for cached
    /// verdicts).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ssdeep: Option<String>,
    /// Unix timestamp (ms) of the quarantine.
    pub quarantined_at_ms: i64,
    /// Permission bits (`0o7777` mask) of the original file.
    pub original_mode: u32,
    /// Pipeline decision that led to the block.
    pub decision: Decision,
    /// Reason codes attached to the decision.
    pub reason_codes: Vec<ReasonCode>,
}

/// What the daemon submits when quarantining an object.
#[derive(Debug, Clone, PartialEq)]
pub struct QuarantineRequest<'a> {
    /// Audit event identifier; becomes the vault file name stem.
    pub event_id: &'a str,
    /// Expected `sha256:<64 hex>` of the content (from the daemon-side
    /// hash); the copied bytes are verified against it.
    pub sha256: &'a str,
    /// ssdeep digest when the worker computed one.
    pub ssdeep: Option<&'a str>,
    /// Pipeline decision that led to the block.
    pub decision: Decision,
    /// Reason codes attached to the decision.
    pub reason_codes: Vec<ReasonCode>,
    /// Unix timestamp (ms) of the quarantine.
    pub quarantined_at_ms: i64,
}

/// Quarantine vault operation failed.
#[derive(Debug, thiserror::Error)]
pub enum QuarantineError {
    /// An I/O operation failed.
    #[error("quarantine I/O error: {0}")]
    Io(#[from] std::io::Error),
    /// The source (or destination) is a symlink; the vault only accepts
    /// regular files.
    #[error("quarantine refuses symlink: {0}")]
    SymlinkRejected(PathBuf),
    /// The source is not a regular file.
    #[error("quarantine refuses non-regular file: {0}")]
    NotARegularFile(PathBuf),
    /// The event id cannot be used as a vault file name.
    #[error("invalid quarantine event id {0:?}")]
    InvalidEventId(String),
    /// A vault file for this event id already exists; entries are never
    /// overwritten.
    #[error("quarantine entry already exists: {0}")]
    AlreadyExists(PathBuf),
    /// No entry with this event id.
    #[error("unknown quarantine event id: {0}")]
    UnknownEvent(String),
    /// The stored payload does not match the manifest hash.
    #[error("quarantine hash mismatch: expected {expected}, stored payload hashes to {actual}")]
    HashMismatch {
        /// Hash recorded in the manifest.
        expected: String,
        /// Hash of the bytes actually found in the vault.
        actual: String,
    },
    /// The payload file referenced by a manifest is missing.
    #[error("quarantine payload missing: {0}")]
    PayloadMissing(PathBuf),
    /// A manifest could not be parsed.
    #[error("corrupt quarantine manifest {path}: {message}")]
    CorruptManifest {
        /// Path of the offending manifest.
        path: PathBuf,
        /// What went wrong.
        message: String,
    },
    /// The object exceeds the ingest cap.
    #[error("quarantine object is {size} bytes, cap is {cap}")]
    TooLarge {
        /// Object size in bytes.
        size: u64,
        /// Maximum accepted size in bytes.
        cap: u64,
    },
}

/// Lists all quarantine entries, oldest first.
///
/// # Errors
///
/// Returns [`QuarantineError::Io`] when the directory cannot be read and
/// [`QuarantineError::CorruptManifest`] when a `*.json` file does not
/// parse as a manifest. A missing directory is an empty vault.
pub fn list_quarantine(dir: &Path) -> Result<Vec<QuarantineEntry>, QuarantineError> {
    let mut entries = Vec::new();
    let read_dir = match std::fs::read_dir(dir) {
        Ok(read_dir) => read_dir,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(entries),
        Err(err) => return Err(err.into()),
    };
    for item in read_dir {
        let item = item?;
        let path = item.path();
        if path.extension().and_then(|e| e.to_str()) != Some("json") {
            continue;
        }
        let raw = std::fs::read_to_string(&path)?;
        let entry: QuarantineEntry =
            serde_json::from_str(&raw).map_err(|err| QuarantineError::CorruptManifest {
                path: path.clone(),
                message: err.to_string(),
            })?;
        entries.push(entry);
    }
    entries.sort_by(|a, b| {
        (a.quarantined_at_ms, &a.event_id).cmp(&(b.quarantined_at_ms, &b.event_id))
    });
    Ok(entries)
}

/// Copies `source` into the vault as `EVENT_ID.bin` and writes its
/// manifest `EVENT_ID.json`. The original file is left in place; moving
/// (removing the original) is the caller's decision.
///
/// # Errors
///
/// - [`QuarantineError::SymlinkRejected`] / [`QuarantineError::NotARegularFile`]
///   for anything but a regular file,
/// - [`QuarantineError::InvalidEventId`] for ids that are not `[A-Za-z0-9_.-]+`,
/// - [`QuarantineError::AlreadyExists`] when either vault file exists,
/// - [`QuarantineError::HashMismatch`] when the copied content does not
///   match `request.sha256` (the partial payload is removed),
/// - [`QuarantineError::TooLarge`] beyond [`MAX_INGEST_BYTES`].
pub fn quarantine_file(
    dir: &Path,
    source: &Path,
    request: QuarantineRequest<'_>,
) -> Result<QuarantineEntry, QuarantineError> {
    validate_vault_event_id(request.event_id)?;

    let meta = std::fs::symlink_metadata(source)?;
    if meta.file_type().is_symlink() {
        return Err(QuarantineError::SymlinkRejected(source.to_path_buf()));
    }
    if !meta.is_file() {
        return Err(QuarantineError::NotARegularFile(source.to_path_buf()));
    }
    if meta.len() > MAX_INGEST_BYTES {
        return Err(QuarantineError::TooLarge {
            size: meta.len(),
            cap: MAX_INGEST_BYTES,
        });
    }

    std::fs::create_dir_all(dir)?;
    let manifest_path = vault_path(dir, request.event_id, "json")?;
    let payload_path = vault_path(dir, request.event_id, "bin")?;

    // Stream the content into the vault while hashing it; the hash check
    // at the end guarantees the vault never stores bytes that differ from
    // what the daemon scanned.
    let mut reader = File::open(source)?;
    let mut writer = vault_writer(&payload_path, VAULT_FILE_MODE)?;
    let mut hasher = Sha256::new();
    let mut chunk = vec![0u8; 256 * 1024];
    let write_result = loop {
        match reader.read(&mut chunk) {
            Ok(0) => break Ok(()),
            Ok(n) => {
                hasher.update(&chunk[..n]);
                if let Err(err) = writer.write_all(&chunk[..n]) {
                    break Err(err);
                }
            }
            Err(err) => break Err(err),
        }
    };
    if let Err(err) = write_result {
        let _ = std::fs::remove_file(&payload_path);
        return Err(err.into());
    }
    writer.flush()?;
    drop(writer);
    std::fs::set_permissions(
        &payload_path,
        std::fs::Permissions::from_mode(VAULT_FILE_MODE),
    )?;

    let actual = format!("sha256:{:x}", hasher.finalize());
    if actual != request.sha256 {
        let _ = std::fs::remove_file(&payload_path);
        return Err(QuarantineError::HashMismatch {
            expected: request.sha256.to_owned(),
            actual,
        });
    }

    let entry = QuarantineEntry {
        manifest_version: MANIFEST_VERSION,
        event_id: request.event_id.to_owned(),
        original_path: source.to_string_lossy().into_owned(),
        sha256: actual,
        ssdeep: request.ssdeep.map(str::to_owned),
        quarantined_at_ms: request.quarantined_at_ms,
        original_mode: meta.mode() & 0o7777,
        decision: request.decision,
        reason_codes: request.reason_codes,
    };

    // Manifest last and atomically: an entry only becomes listable when
    // its payload is already complete.
    let rendered =
        serde_json::to_string_pretty(&entry).map_err(|err| QuarantineError::CorruptManifest {
            path: manifest_path.clone(),
            message: err.to_string(),
        })?;
    let tmp_manifest = manifest_path.with_extension("json.tmp");
    {
        let mut writer = vault_writer(&tmp_manifest, VAULT_FILE_MODE)?;
        writer.write_all(rendered.as_bytes())?;
        writer.write_all(b"\n")?;
        writer.flush()?;
    }
    std::fs::set_permissions(
        &tmp_manifest,
        std::fs::Permissions::from_mode(VAULT_FILE_MODE),
    )?;
    if let Err(err) = std::fs::rename(&tmp_manifest, &manifest_path) {
        let _ = std::fs::remove_file(&tmp_manifest);
        let _ = std::fs::remove_file(&payload_path);
        return Err(err.into());
    }

    Ok(entry)
}

/// Restores the payload of `event_id` to its original path (or
/// `destination` when given) after re-verifying its SHA-256 against the
/// manifest. The vault copy is kept as evidence.
///
/// This works directly on the vault directory with the caller's own
/// permissions; it deliberately never goes through the daemon's read-only
/// IPC socket (spec §3: restore needs write access to both the vault and
/// the destination).
///
/// # Errors
///
/// - [`QuarantineError::UnknownEvent`] when no manifest exists,
/// - [`QuarantineError::PayloadMissing`] when the payload file is gone,
/// - [`QuarantineError::HashMismatch`] when the stored bytes were tampered
///   with,
/// - [`QuarantineError::AlreadyExists`] when the destination exists
///   (including as a symlink: restore never overwrites).
pub fn restore_quarantine(
    dir: &Path,
    event_id: &str,
    destination: Option<&Path>,
) -> Result<PathBuf, QuarantineError> {
    validate_vault_event_id(event_id)?;
    let manifest_path = dir.join(format!("{event_id}.json"));
    let payload_path = dir.join(format!("{event_id}.bin"));

    let raw = std::fs::read_to_string(&manifest_path).map_err(|err| match err.kind() {
        std::io::ErrorKind::NotFound => QuarantineError::UnknownEvent(event_id.to_owned()),
        _ => err.into(),
    })?;
    let entry: QuarantineEntry =
        serde_json::from_str(&raw).map_err(|err| QuarantineError::CorruptManifest {
            path: manifest_path,
            message: err.to_string(),
        })?;

    let mut payload = Vec::new();
    File::open(&payload_path)
        .map_err(|err| match err.kind() {
            std::io::ErrorKind::NotFound => QuarantineError::PayloadMissing(payload_path.clone()),
            _ => err.into(),
        })?
        .read_to_end(&mut payload)?;
    let actual = format!("sha256:{:x}", Sha256::digest(&payload));
    if actual != entry.sha256 {
        return Err(QuarantineError::HashMismatch {
            expected: entry.sha256,
            actual,
        });
    }

    let destination = destination
        .map(Path::to_path_buf)
        .unwrap_or_else(|| PathBuf::from(&entry.original_path));
    if let Ok(meta) = std::fs::symlink_metadata(&destination) {
        // Exists — even a dangling symlink blocks restore.
        let _ = meta;
        return Err(QuarantineError::AlreadyExists(destination));
    }
    if let Some(parent) = destination.parent() {
        std::fs::create_dir_all(parent)?;
    }
    // Never restore setuid/setgid/sticky bits from quarantine.
    let safe_mode = entry.original_mode & 0o0777;
    let mut writer = vault_writer(&destination, safe_mode)?;
    writer.write_all(&payload)?;
    writer.flush()?;
    drop(writer);
    std::fs::set_permissions(&destination, std::fs::Permissions::from_mode(safe_mode))?;
    Ok(destination)
}

/// Fresh vault file path for `event_id` + extension; refuses to overwrite
/// (only meaningful while quarantining, not while restoring).
fn vault_path(dir: &Path, event_id: &str, extension: &str) -> Result<PathBuf, QuarantineError> {
    let path = dir.join(format!("{event_id}.{extension}"));
    if std::fs::symlink_metadata(&path).is_ok() {
        return Err(QuarantineError::AlreadyExists(path));
    }
    Ok(path)
}

/// Opens a fresh file with the requested permission bits; callers
/// re-assert the mode after writing so a restrictive umask can never
/// loosen it and `create_new` prevents any overwrite.
fn vault_writer(path: &Path, mode: u32) -> Result<File, QuarantineError> {
    let file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(mode)
        .open(path)?;
    Ok(file)
}

/// Vault event ids become file names: `[A-Za-z0-9_.-]+`, 1..=64 chars,
/// and must not be `.`/`..`-like. Audit ids (`ev_000042`) trivially pass.
fn validate_vault_event_id(event_id: &str) -> Result<(), QuarantineError> {
    let ok = (1..=64).contains(&event_id.len())
        && event_id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'.' | b'-'))
        && !event_id.starts_with('.');
    if ok {
        Ok(())
    } else {
        Err(QuarantineError::InvalidEventId(event_id.to_owned()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_vault(name: &str) -> PathBuf {
        std::env::temp_dir().join(format!(
            "sylence-quarantine-{name}-{}-{}",
            std::process::id(),
            line!()
        ))
    }

    fn write_source(dir: &Path, name: &str, content: &[u8]) -> (PathBuf, String) {
        let path = dir.join(name);
        std::fs::write(&path, content).expect("write source");
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o751)).expect("set mode");
        let sha = format!("sha256:{:x}", Sha256::digest(content));
        (path, sha)
    }

    fn request<'a>(event_id: &'a str, sha256: &'a str) -> QuarantineRequest<'a> {
        QuarantineRequest {
            event_id,
            sha256,
            ssdeep: Some("1536:abc:def"),
            decision: Decision::KnownVariant,
            reason_codes: vec![ReasonCode::KnownFamilyMatch, ReasonCode::PolicyEnforceGate],
            quarantined_at_ms: 1_760_000_000_000,
        }
    }

    #[test]
    fn quarantine_list_and_restore_roundtrip() {
        let vault = temp_vault("roundtrip");
        let src_dir = temp_vault("roundtrip-src");
        std::fs::create_dir_all(&src_dir).expect("mkdir");
        let _ = std::fs::remove_dir_all(&vault);
        let (source, sha) = write_source(&src_dir, "malware.elf", b"payload-bytes");

        let entry =
            quarantine_file(&vault, &source, request("ev_000042", &sha)).expect("quarantine");
        assert_eq!(entry.event_id, "ev_000042");
        assert_eq!(entry.original_mode, 0o751);
        assert_eq!(entry.sha256, sha);

        // Payload stored without execute bits, manifest present.
        let payload_mode = std::fs::metadata(vault.join("ev_000042.bin"))
            .expect("payload")
            .permissions()
            .mode()
            & 0o777;
        assert_eq!(payload_mode, 0o400);

        let listed = list_quarantine(&vault).expect("list");
        assert_eq!(listed, vec![entry.clone()]);

        // Remove the original and restore it back with its mode.
        std::fs::remove_file(&source).expect("remove original");
        let restored = restore_quarantine(&vault, "ev_000042", None).expect("restore");
        assert_eq!(restored, source);
        assert_eq!(std::fs::read(&restored).expect("content"), b"payload-bytes");
        let mode = std::fs::metadata(&restored)
            .expect("meta")
            .permissions()
            .mode()
            & 0o777;
        assert_eq!(mode, 0o751);

        // Vault keeps the evidence after restore.
        assert!(vault.join("ev_000042.json").exists());
        assert!(vault.join("ev_000042.bin").exists());
        std::fs::remove_dir_all(&vault).ok();
        std::fs::remove_dir_all(&src_dir).ok();
    }

    #[test]
    fn quarantine_refuses_symlinks_and_bad_ids() {
        let vault = temp_vault("refuse");
        let src_dir = temp_vault("refuse-src");
        std::fs::create_dir_all(&src_dir).expect("mkdir");
        let (real, sha) = write_source(&src_dir, "real", b"x");
        let link = src_dir.join("link");
        std::os::unix::fs::symlink(&real, &link).expect("symlink");

        assert!(matches!(
            quarantine_file(&vault, &link, request("ev_1", &sha)),
            Err(QuarantineError::SymlinkRejected(_))
        ));
        for bad in ["", "../escape", "ev/42", ".hidden", &"x".repeat(65)] {
            assert!(
                quarantine_file(&vault, &real, request(bad, &sha)).is_err(),
                "{bad:?} must be rejected as vault id"
            );
        }
        std::fs::remove_dir_all(&vault).ok();
        std::fs::remove_dir_all(&src_dir).ok();
    }

    #[test]
    fn quarantine_never_overwrites_entries() {
        let vault = temp_vault("nooverwrite");
        let src_dir = temp_vault("nooverwrite-src");
        std::fs::create_dir_all(&src_dir).expect("mkdir");
        let (source, sha) = write_source(&src_dir, "m", b"content");

        quarantine_file(&vault, &source, request("ev_000001", &sha)).expect("first");
        assert!(matches!(
            quarantine_file(&vault, &source, request("ev_000001", &sha)),
            Err(QuarantineError::AlreadyExists(_))
        ));
        std::fs::remove_dir_all(&vault).ok();
        std::fs::remove_dir_all(&src_dir).ok();
    }

    #[test]
    fn quarantine_verifies_hash_during_ingest() {
        let vault = temp_vault("ingesthash");
        let src_dir = temp_vault("ingesthash-src");
        std::fs::create_dir_all(&src_dir).expect("mkdir");
        let (source, _sha) = write_source(&src_dir, "m", b"actual content");

        // Expected hash of *different* bytes: the file changed between
        // scan and quarantine; nothing may land in the vault.
        let wrong = format!("sha256:{:x}", Sha256::digest(b"scanned content"));
        assert!(matches!(
            quarantine_file(&vault, &source, request("ev_000007", &wrong)),
            Err(QuarantineError::HashMismatch { .. })
        ));
        assert!(list_quarantine(&vault).expect("list").is_empty());
        assert!(!vault.join("ev_000007.bin").exists());
        assert!(!vault.join("ev_000007.json").exists());
        std::fs::remove_dir_all(&vault).ok();
        std::fs::remove_dir_all(&src_dir).ok();
    }

    #[test]
    fn restore_detects_tampering_and_refuses_overwrite() {
        let vault = temp_vault("tamper");
        let src_dir = temp_vault("tamper-src");
        std::fs::create_dir_all(&src_dir).expect("mkdir");
        let (source, sha) = write_source(&src_dir, "m", b"original bytes");
        quarantine_file(&vault, &source, request("ev_000003", &sha)).expect("quarantine");

        // Tamper with the stored payload.
        let payload = vault.join("ev_000003.bin");
        let mut perms = std::fs::metadata(&payload).expect("meta").permissions();
        perms.set_mode(0o600);
        std::fs::set_permissions(&payload, perms).expect("writable");
        std::fs::write(&payload, b"tampered bytes").expect("tamper");
        assert!(matches!(
            restore_quarantine(&vault, "ev_000003", None),
            Err(QuarantineError::HashMismatch { .. })
        ));

        // Untampered again, but the destination already exists.
        std::fs::write(&payload, b"original bytes").expect("restore bytes");
        assert!(matches!(
            restore_quarantine(&vault, "ev_000003", Some(&source)),
            Err(QuarantineError::AlreadyExists(_))
        ));

        // Explicit destination that does not exist works.
        let dest = src_dir.join("restored-copy");
        let restored = restore_quarantine(&vault, "ev_000003", Some(&dest)).expect("restore");
        assert_eq!(restored, dest);
        assert_eq!(std::fs::read(&dest).expect("content"), b"original bytes");

        assert!(matches!(
            restore_quarantine(&vault, "ev_999999", None),
            Err(QuarantineError::UnknownEvent(_))
        ));
        std::fs::remove_dir_all(&vault).ok();
        std::fs::remove_dir_all(&src_dir).ok();
    }

    #[test]
    fn manifest_carries_the_decision_context() {
        let vault = temp_vault("manifest");
        let src_dir = temp_vault("manifest-src");
        std::fs::create_dir_all(&src_dir).expect("mkdir");
        let (source, sha) = write_source(&src_dir, "m", b"ctx");
        quarantine_file(&vault, &source, request("ev_000005", &sha)).expect("quarantine");

        let raw = std::fs::read_to_string(vault.join("ev_000005.json")).expect("manifest");
        assert!(raw.contains("\"event_id\": \"ev_000005\""));
        assert!(raw.contains("\"ssdeep\""));
        assert!(raw.contains("\"original_mode\""));
        assert!(raw.contains("\"decision\": \"KNOWN_VARIANT\""));
        assert!(raw.contains("KNOWN_FAMILY_MATCH"));

        let listed = list_quarantine(&vault).expect("list");
        assert_eq!(listed[0].ssdeep.as_deref(), Some("1536:abc:def"));
        assert_eq!(
            listed[0].reason_codes,
            vec![ReasonCode::KnownFamilyMatch, ReasonCode::PolicyEnforceGate]
        );
        std::fs::remove_dir_all(&vault).ok();
        std::fs::remove_dir_all(&src_dir).ok();
    }

    #[test]
    fn missing_vault_lists_empty() {
        assert!(list_quarantine(Path::new("/nonexistent-sylence-vault"))
            .expect("missing dir is empty")
            .is_empty());
    }

    #[test]
    fn restore_strips_setuid_and_setgid_bits() {
        let vault = temp_vault("suid");
        let src_dir = temp_vault("suid-src");
        std::fs::create_dir_all(&src_dir).expect("mkdir");
        let _ = std::fs::remove_dir_all(&vault);
        let (source, sha) = write_source(&src_dir, "suid.elf", b"suid-payload");
        std::fs::set_permissions(&source, std::fs::Permissions::from_mode(0o6755))
            .expect("set suid/sgid");

        let entry =
            quarantine_file(&vault, &source, request("ev_000099", &sha)).expect("quarantine");
        assert_eq!(entry.original_mode & 0o0777, 0o0755);

        std::fs::remove_file(&source).expect("remove original");
        let restored = restore_quarantine(&vault, "ev_000099", None).expect("restore");
        let restored_mode = std::fs::metadata(&restored)
            .expect("meta")
            .permissions()
            .mode()
            & 0o7777;
        assert_eq!(
            restored_mode, 0o0755,
            "SUID/SGID bits must be stripped on restore"
        );
        std::fs::remove_dir_all(&vault).ok();
        std::fs::remove_dir_all(&src_dir).ok();
    }
}
