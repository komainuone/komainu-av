//! # komainu-av-cli
//!
//! The `komainu-av` server CLI, Phase 1 scope: `scan PATH [--json]` with
//! `--manifest`/`--store` reference sources (spec §3, §12).
//!
//! Exit codes (spec §3): `0` no confirmed threat, `10` confirmed malicious
//! match, `11` suspicious/unknown/abstain, `20` operational error,
//! `21` degraded protection (reserved for the daemon-backed path).
//!
//! The scanned file is opened read-only and never executed.

pub mod progress;

use std::fmt;
use std::io::{BufRead, BufWriter, IsTerminal, Read, Write as _};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::time::Instant;

use progress::{Palette, ProgressMode, ScanProgress, ScanSummary};

use komainu_av_core::{
    BalancedPolicy, Decision, HighSecurityPolicy, KomainuAvConfig, Neighbor, Policy, PolicyAction,
    ProtectionMode, ProtectionState, ReferenceLabel, ScanEvidence, Score, SecurityProfile,
};
use komainu_av_digest::{hash_reader, FuzzyHasher, HasherError};
use komainu_av_ml::{classify, retrieve, ReferenceIndex, RetrievalParams};
use komainu_av_proto::{
    AuditEvent, CheckStatus, ClientRequest, DaemonResponse, DoctorResponse, EventsResponse,
    ExplainResponse, ModelDigest, PolicyRule, PolicyShowResponse, PolicySource, ScanVerdict,
    StatusResponse, SCHEMA_VERSION,
};
use komainu_av_store::{
    quarantine::{list_quarantine, restore_quarantine, QuarantineEntry},
    ReferenceManifest, ReferenceRecord, ReferenceSnapshot, ReferenceStore,
};

/// Exit code: no confirmed threat (spec §3).
pub const EXIT_CLEAN: u8 = 0;
/// Exit code: confirmed malicious match (spec §3).
pub const EXIT_MALICIOUS: u8 = 10;
/// Exit code: suspicious, unknown or abstain (spec §3).
pub const EXIT_INCONCLUSIVE: u8 = 11;
/// Exit code: operational error (spec §3).
pub const EXIT_OPERATIONAL: u8 = 20;
/// Exit code: protection degraded (spec §3; daemon path, Phase 2).
pub const EXIT_DEGRADED: u8 = 21;

/// Parsed command line.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Cli {
    command: Command,
}

/// Supported command with its arguments.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Command {
    /// On-demand scan of a file or directory.
    Scan {
        /// File or directory to scan (read-only, never executed).
        path: PathBuf,
        /// Emit machine-readable JSON (schema version 1).
        json: bool,
        /// Reference manifest files to import (repeatable).
        manifests: Vec<PathBuf>,
        /// Reference store database to read.
        store: Option<PathBuf>,
        /// Verified model bundle directory (Layer C/B); default none.
        model_dir: Option<PathBuf>,
        /// Trust store for the bundle signature (JSON ring or hex key).
        trust_store: Option<PathBuf>,
        /// Do not cross filesystem mount boundaries (`-x`, `--one-file-system`).
        one_file_system: bool,
        /// Paths or path components to exclude during recursive scans (repeatable).
        excludes: Vec<PathBuf>,
        /// Skip unreadable/vanished paths with a warning on stderr instead of aborting.
        continue_on_error: bool,
        /// Skip regular files larger than this byte cap when set.
        max_file_bytes: Option<u64>,
        /// Only emit alarm verdicts (`KNOWN_VARIANT`, `DIRECT_SUSPICIOUS`).
        alerts_only: bool,
        /// Progress bar and boxed summary mode (`auto`, `--progress`, `--no-progress`).
        progress: ProgressMode,
        /// Print per-file verdicts even in interactive terminal mode (`-v`, `--verbose`).
        verbose: bool,
        /// Write detailed per-file JSONL verdicts to this file instead of flooding the terminal.
        log_file: Option<PathBuf>,
        /// Scan every regular file in a directory instead of only executable (`+x`) and ELF files (`-a`, `--all-files`).
        all_files: bool,
    },
    /// Current protection status from the daemon.
    Status {
        /// Emit machine-readable JSON.
        json: bool,
        /// Daemon IPC socket (default from config, then
        /// /run/komainu-av/komainu-avd.sock).
        socket: Option<PathBuf>,
    },
    /// Self-checks from the daemon.
    Doctor {
        /// Emit machine-readable JSON.
        json: bool,
        /// Daemon IPC socket.
        socket: Option<PathBuf>,
    },
    /// Recent audit events from the daemon.
    Events {
        /// Maximum number of events to print.
        limit: u32,
        /// Emit machine-readable JSON.
        json: bool,
        /// Daemon IPC socket.
        socket: Option<PathBuf>,
    },
    /// Explain one audit event by identifier (daemon IPC, offline audit log fallback).
    Explain {
        /// Audit event identifier, e.g. `ev_000042`.
        event_id: String,
        /// Emit machine-readable JSON.
        json: bool,
        /// Daemon IPC socket (default from config, then /run/komainu-av/komainu-avd.sock).
        socket: Option<PathBuf>,
        /// Offline audit log to consult when the daemon is down.
        audit_log: Option<PathBuf>,
    },
    /// List quarantined objects in the vault.
    QuarantineList {
        /// Emit machine-readable JSON.
        json: bool,
        /// Quarantine vault directory.
        quarantine_dir: PathBuf,
    },
    /// Restore a quarantined object to its original path.
    QuarantineRestore {
        /// Audit event identifier of the vault entry.
        event_id: String,
        /// Quarantine vault directory.
        quarantine_dir: PathBuf,
    },
    /// Show the active policy (daemon IPC, config file fallback).
    PolicyShow {
        /// Emit machine-readable JSON.
        json: bool,
        /// Daemon IPC socket (default from config, then /run/komainu-av/komainu-avd.sock).
        socket: Option<PathBuf>,
    },
    /// Local-only version check (`update --check` / `update check`): no network calls.
    UpdateCheck {
        /// Emit machine-readable JSON.
        json: bool,
    },
    /// Synchronize reference store (database) and/or ML model bundle via `komainu-av-sync`.
    Update {
        /// Scope to sync (`all`, `store`, or `model`).
        only: UpdateTarget,
        /// Download and verify SHA-256 without importing or installing.
        dry_run: bool,
        /// Emit machine-readable JSON.
        json: bool,
        /// Path to `komainu-av-sync.py`.
        sync_script: PathBuf,
        /// Path to `sync.json`.
        sync_config: PathBuf,
        /// Path to `sync.env` containing `KOMAINU_API_KEY`.
        env_file: PathBuf,
    },
    /// Show the installed model bundle (`model info`, spec §3, §8).
    ModelInfo {
        /// Emit machine-readable JSON.
        json: bool,
        /// Bundle directory (default from config `storage.models_dir`).
        models_dir: Option<PathBuf>,
        /// Trust store for the signature check (JSON ring or hex key).
        trust_store: Option<PathBuf>,
        /// Daemon IPC socket for the live model line.
        socket: Option<PathBuf>,
    },
    /// Install a verified bundle into the models directory (`model
    /// install`, spec §8).
    ModelInstall {
        /// Source bundle directory (manifest + payload).
        bundle_dir: PathBuf,
        /// Target models directory (default from config).
        models_dir: Option<PathBuf>,
        /// Trust store for the signature check (JSON ring or hex key).
        trust_store: Option<PathBuf>,
        /// Explicit operator key for this install (plain hex file).
        pubkey: Option<PathBuf>,
        /// Allow an unsigned development bundle (stays audit-only).
        allow_unsigned: bool,
        /// Emit machine-readable JSON.
        json: bool,
    },
    /// Import reference manifests into the persistent store, one epoch per
    /// manifest (`store import`, ADR 0004).
    StoreImport {
        /// Reference manifest files (repeatable).
        manifests: Vec<PathBuf>,
        /// Store database (default `storage.references_dir/references.db`).
        store: Option<PathBuf>,
        /// Emit machine-readable JSON.
        json: bool,
    },
    /// Revoke references listed in a file (one identifier per line) in one
    /// epoch (`store revoke`).
    StoreRevoke {
        /// File with reference identifiers, one per line (`#` comments).
        ids_file: PathBuf,
        /// Short reason recorded with the epoch.
        reason: String,
        /// Store database (default `storage.references_dir/references.db`).
        store: Option<PathBuf>,
        /// Emit machine-readable JSON.
        json: bool,
    },
    /// Show the current epoch and reference counts (`store info`).
    StoreInfo {
        /// Store database (default `storage.references_dir/references.db`).
        store: Option<PathBuf>,
        /// Emit machine-readable JSON.
        json: bool,
    },
    /// Build, inspect or verify the memory-mapped index base
    /// (`index build|info|verify`, [`komainu_av_ml::index_file`]).
    Index {
        /// `build`, `info` or `verify`.
        action: IndexAction,
        /// Store database (default `storage.references_dir/references.db`).
        store: Option<PathBuf>,
        /// Index base file (default `references.idx` next to the store).
        index: Option<PathBuf>,
        /// Emit machine-readable JSON.
        json: bool,
    },
    /// Print top-level command help (`help`, `--help`, `-h`).
    Help,
}

/// Subcommand of `komainu-av index`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IndexAction {
    /// Build the base of the current store epoch.
    Build,
    /// Show the base header and whether it serves the store.
    Info,
    /// Recompute the base checksum.
    Verify,
}

/// Sync target for `komainu-av update`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UpdateTarget {
    /// Update both reference store (database) and ML model bundle.
    All,
    /// Update only the reference store (snapshots/deltas/revocations).
    Store,
    /// Update only the ML model bundle.
    Model,
}

impl UpdateTarget {
    fn as_str(self) -> &'static str {
        match self {
            Self::All => "all",
            Self::Store => "store",
            Self::Model => "model",
        }
    }
}

const DEFAULT_SYNC_SCRIPT: &str = "/opt/komainu-av-sync/komainu-av-sync.py";
const DEFAULT_SYNC_CONFIG: &str = "/etc/komainu-av/sync.json";
const DEFAULT_SYNC_ENV: &str = "/etc/komainu-av/sync.env";
const DEFAULT_SYNC_STATE: &str = "/var/lib/komainu-av/sync-state.json";

/// CLI parsing or execution failure.
#[derive(Debug, thiserror::Error)]
pub enum CliError {
    /// Invalid usage; the message is user-facing.
    #[error("{0}")]
    Usage(String),
    /// An I/O operation failed.
    #[error("{0}")]
    Io(#[from] std::io::Error),
    /// A manifest could not be loaded.
    #[error("invalid manifest {path}: {message}")]
    Manifest {
        /// Path of the offending manifest.
        path: PathBuf,
        /// What went wrong.
        message: String,
    },
    /// The reference store failed.
    #[error("reference store: {0}")]
    Store(String),
    /// The model bundle failed verification or install rules.
    #[error("model: {0}")]
    Model(String),
}

impl Cli {
    /// Parses command-line arguments (without the program name).
    ///
    /// # Errors
    ///
    /// Returns [`CliError::Usage`] with a helpful message on bad input.
    pub fn parse<I, S>(args: I) -> Result<Self, CliError>
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        let args: Vec<String> = args.into_iter().map(Into::into).collect();
        let mut iter = args.into_iter();
        let Some(command) = iter.next() else {
            return Err(CliError::Usage(CLI_HELP.to_owned()));
        };
        match command.as_str() {
            "help" | "--help" | "-h" => Ok(Self {
                command: Command::Help,
            }),
            "scan" => Self::parse_scan(iter.collect()),
            "status" => Self::parse_daemonless(iter.collect(), DaemonCommand::Status),
            "doctor" => Self::parse_daemonless(iter.collect(), DaemonCommand::Doctor),
            "events" => Self::parse_events(iter.collect()),
            "explain" => Self::parse_explain(iter.collect()),
            "quarantine" => match iter.next().as_deref() {
                Some("list") => Self::parse_quarantine_list(iter.collect()),
                Some("restore") => Self::parse_quarantine_restore(iter.collect()),
                other => Err(CliError::Usage(format!(
                    "unknown quarantine subcommand '{other:?}'\nsubcommands: list, restore\n{USAGE_TAIL}"
                ))),
            },
            "policy" => match iter.next().as_deref() {
                Some("show") => Self::parse_policy_show(iter.collect()),
                other => Err(CliError::Usage(format!(
                    "unknown policy subcommand '{other:?}'\nsubcommands: show\n{USAGE_TAIL}"
                ))),
            },
            "update" => Self::parse_update(iter.collect()),
            "model" => match iter.next().as_deref() {
                Some("info") => Self::parse_model_info(iter.collect()),
                Some("install") => Self::parse_model_install(iter.collect()),
                other => Err(CliError::Usage(format!(
                    "unknown model subcommand '{other:?}'\nsubcommands: info, install\n{USAGE_TAIL}"
                ))),
            },
            "index" => match iter.next().as_deref() {
                Some("build") => Self::parse_index(IndexAction::Build, iter.collect()),
                Some("info") => Self::parse_index(IndexAction::Info, iter.collect()),
                Some("verify") => Self::parse_index(IndexAction::Verify, iter.collect()),
                other => Err(CliError::Usage(format!(
                    "unknown index subcommand '{other:?}'\nsubcommands: build, info, verify\n{USAGE_TAIL}"
                ))),
            },
            "store" => match iter.next().as_deref() {
                Some(sub @ ("import" | "revoke" | "info")) => {
                    Self::parse_store(sub, iter.collect())
                }
                other => Err(CliError::Usage(format!(
                    "unknown store subcommand '{other:?}'\nsubcommands: import, revoke, info\n{USAGE_TAIL}"
                ))),
            },
            other => Err(CliError::Usage(format!(
                "unknown command '{other}'\n\n{CLI_HELP}"
            ))),
        }
    }

    fn parse_scan(args: Vec<String>) -> Result<Self, CliError> {
        let iter = args.into_iter();
        let mut path: Option<PathBuf> = None;
        let mut json = false;
        let mut manifests = Vec::new();
        let mut store: Option<PathBuf> = None;
        let mut model_dir: Option<PathBuf> = None;
        let mut trust_store: Option<PathBuf> = None;
        let mut one_file_system = false;
        let mut excludes = Vec::new();
        let mut continue_on_error = false;
        let mut max_file_bytes: Option<u64> = None;
        let mut alerts_only = false;
        let mut progress = ProgressMode::Auto;
        let mut verbose = false;
        let mut log_file: Option<PathBuf> = None;
        let mut all_files = false;
        let mut pending_flag: Option<&'static str> = None;
        for arg in iter {
            if let Some(flag) = pending_flag.take() {
                match flag {
                    "--manifest" => manifests.push(PathBuf::from(arg)),
                    "--store" => store = Some(PathBuf::from(arg)),
                    "--model-dir" => model_dir = Some(PathBuf::from(arg)),
                    "--trust-store" => trust_store = Some(PathBuf::from(arg)),
                    "--exclude" => excludes.push(PathBuf::from(arg)),
                    "--log-file" => log_file = Some(PathBuf::from(arg)),
                    "--max-file-bytes" => {
                        let parsed = arg.parse::<u64>().map_err(|_| {
                            CliError::Usage(format!(
                                "--max-file-bytes requires a positive integer, got '{arg}'"
                            ))
                        })?;
                        if parsed == 0 {
                            return Err(CliError::Usage(
                                "--max-file-bytes must be greater than zero".to_owned(),
                            ));
                        }
                        max_file_bytes = Some(parsed);
                    }
                    _ => unreachable!("pending flags are enumerated above"),
                }
                continue;
            }
            match arg.as_str() {
                "--json" => json = true,
                "--manifest" => pending_flag = Some("--manifest"),
                "--store" => pending_flag = Some("--store"),
                "--model-dir" => pending_flag = Some("--model-dir"),
                "--trust-store" => pending_flag = Some("--trust-store"),
                "--one-file-system" | "-x" => one_file_system = true,
                "--exclude" => pending_flag = Some("--exclude"),
                "--continue-on-error" => continue_on_error = true,
                "--max-file-bytes" => pending_flag = Some("--max-file-bytes"),
                "--alerts-only" => alerts_only = true,
                "--progress" => progress = ProgressMode::Always,
                "--no-progress" => progress = ProgressMode::Never,
                "--verbose" | "-v" => verbose = true,
                "--log-file" => pending_flag = Some("--log-file"),
                "--all-files" | "-a" => all_files = true,
                "--help" | "-h" => {
                    return Err(CliError::Usage(
                        "usage: komainu-av scan PATH [--json] [--manifest FILE]... [--store FILE] [--model-dir DIR] [--trust-store FILE] [--one-file-system|-x] [--exclude PATH]... [--continue-on-error] [--max-file-bytes BYTES] [--all-files|-a] [--alerts-only] [--verbose|-v] [--log-file FILE] [--progress|--no-progress]"
                            .to_owned(),
                    ))
                }
                other if other.starts_with('-') => {
                    return Err(CliError::Usage(format!("unknown option '{other}'")));
                }
                other => {
                    if path.is_some() {
                        return Err(CliError::Usage(format!(
                            "unexpected extra argument '{other}'"
                        )));
                    }
                    path = Some(PathBuf::from(other));
                }
            }
        }
        if let Some(flag) = pending_flag {
            return Err(CliError::Usage(format!("{flag} requires a value")));
        }
        let Some(path) = path else {
            return Err(CliError::Usage("scan requires a PATH argument".to_owned()));
        };
        Ok(Self {
            command: Command::Scan {
                path,
                json,
                manifests,
                store,
                model_dir,
                trust_store,
                one_file_system,
                excludes,
                continue_on_error,
                max_file_bytes,
                alerts_only,
                progress,
                verbose,
                log_file,
                all_files,
            },
        })
    }

    fn parse_model_info(args: Vec<String>) -> Result<Self, CliError> {
        let mut json = false;
        let mut models_dir: Option<PathBuf> = None;
        let mut trust_store: Option<PathBuf> = None;
        let mut socket: Option<PathBuf> = None;
        let mut pending_flag: Option<&'static str> = None;
        for arg in args {
            if let Some(flag) = pending_flag.take() {
                match flag {
                    "--models-dir" => models_dir = Some(PathBuf::from(arg)),
                    "--trust-store" => trust_store = Some(PathBuf::from(arg)),
                    "--socket" => socket = Some(PathBuf::from(arg)),
                    _ => unreachable!("pending flags are enumerated above"),
                }
                continue;
            }
            match arg.as_str() {
                "--json" => json = true,
                "--models-dir" => pending_flag = Some("--models-dir"),
                "--trust-store" => pending_flag = Some("--trust-store"),
                "--socket" => pending_flag = Some("--socket"),
                "--help" | "-h" => {
                    return Err(CliError::Usage(
                        "usage: komainu-av model info [--json] [--models-dir DIR] [--trust-store FILE] [--socket PATH]"
                            .to_owned(),
                    ))
                }
                other => {
                    return Err(CliError::Usage(format!("unknown option '{other}'")));
                }
            }
        }
        if let Some(flag) = pending_flag {
            return Err(CliError::Usage(format!("{flag} requires a path")));
        }
        Ok(Self {
            command: Command::ModelInfo {
                json,
                models_dir,
                trust_store,
                socket,
            },
        })
    }

    fn parse_index(action: IndexAction, args: Vec<String>) -> Result<Self, CliError> {
        let usage = match action {
            IndexAction::Build => {
                "usage: komainu-av index build [--store FILE] [--index FILE] [--json]"
            }
            IndexAction::Info => {
                "usage: komainu-av index info [--store FILE] [--index FILE] [--json]"
            }
            IndexAction::Verify => {
                "usage: komainu-av index verify [--store FILE] [--index FILE] [--json]"
            }
        };
        let mut store: Option<PathBuf> = None;
        let mut index: Option<PathBuf> = None;
        let mut json = false;
        let mut pending_flag: Option<&'static str> = None;
        for arg in args {
            if let Some(flag) = pending_flag.take() {
                match flag {
                    "--store" => store = Some(PathBuf::from(arg)),
                    "--index" => index = Some(PathBuf::from(arg)),
                    _ => unreachable!("pending flags are enumerated above"),
                }
                continue;
            }
            match arg.as_str() {
                "--json" => json = true,
                "--store" => pending_flag = Some("--store"),
                "--index" => pending_flag = Some("--index"),
                "--help" | "-h" => return Err(CliError::Usage(usage.to_owned())),
                other => {
                    return Err(CliError::Usage(format!(
                        "unexpected argument '{other}'\n{usage}"
                    )))
                }
            }
        }
        if let Some(flag) = pending_flag {
            return Err(CliError::Usage(format!("{flag} requires a value")));
        }
        Ok(Self {
            command: Command::Index {
                action,
                store,
                index,
                json,
            },
        })
    }

    fn parse_store(sub: &str, args: Vec<String>) -> Result<Self, CliError> {
        let usage = match sub {
            "import" => "usage: komainu-av store import --manifest FILE [--manifest FILE]... [--store FILE] [--json]",
            "revoke" => "usage: komainu-av store revoke --ids-file FILE --reason TEXT [--store FILE] [--json]",
            _ => "usage: komainu-av store info [--store FILE] [--json]",
        };
        let mut manifests = Vec::new();
        let mut store: Option<PathBuf> = None;
        let mut ids_file: Option<PathBuf> = None;
        let mut reason: Option<String> = None;
        let mut json = false;
        let mut pending_flag: Option<&'static str> = None;
        for arg in args {
            if let Some(flag) = pending_flag.take() {
                match flag {
                    "--manifest" => manifests.push(PathBuf::from(arg)),
                    "--store" => store = Some(PathBuf::from(arg)),
                    "--ids-file" => ids_file = Some(PathBuf::from(arg)),
                    "--reason" => reason = Some(arg),
                    _ => unreachable!("pending flags are enumerated above"),
                }
                continue;
            }
            match (sub, arg.as_str()) {
                (_, "--json") => json = true,
                (_, "--store") => pending_flag = Some("--store"),
                ("import", "--manifest") => pending_flag = Some("--manifest"),
                ("revoke", "--ids-file") => pending_flag = Some("--ids-file"),
                ("revoke", "--reason") => pending_flag = Some("--reason"),
                (_, "--help" | "-h") => return Err(CliError::Usage(usage.to_owned())),
                (_, other) => {
                    return Err(CliError::Usage(format!(
                        "unexpected argument '{other}'\n{usage}"
                    )))
                }
            }
        }
        if let Some(flag) = pending_flag {
            return Err(CliError::Usage(format!("{flag} requires a value")));
        }
        let command = match sub {
            "import" => {
                if manifests.is_empty() {
                    return Err(CliError::Usage(format!(
                        "store import requires at least one --manifest\n{usage}"
                    )));
                }
                Command::StoreImport {
                    manifests,
                    store,
                    json,
                }
            }
            "revoke" => {
                let (Some(ids_file), Some(reason)) = (ids_file, reason) else {
                    return Err(CliError::Usage(format!(
                        "store revoke requires --ids-file and --reason\n{usage}"
                    )));
                };
                if reason.trim().is_empty() {
                    return Err(CliError::Usage("--reason must not be empty".to_owned()));
                }
                Command::StoreRevoke {
                    ids_file,
                    reason,
                    store,
                    json,
                }
            }
            _ => Command::StoreInfo { store, json },
        };
        Ok(Self { command })
    }

    fn parse_model_install(args: Vec<String>) -> Result<Self, CliError> {
        let mut bundle_dir: Option<PathBuf> = None;
        let mut models_dir: Option<PathBuf> = None;
        let mut trust_store: Option<PathBuf> = None;
        let mut pubkey: Option<PathBuf> = None;
        let mut allow_unsigned = false;
        let mut json = false;
        let mut pending_flag: Option<&'static str> = None;
        for arg in args {
            if let Some(flag) = pending_flag.take() {
                match flag {
                    "--models-dir" => models_dir = Some(PathBuf::from(arg)),
                    "--trust-store" => trust_store = Some(PathBuf::from(arg)),
                    "--pubkey" => pubkey = Some(PathBuf::from(arg)),
                    _ => unreachable!("pending flags are enumerated above"),
                }
                continue;
            }
            match arg.as_str() {
                "--allow-unsigned" => allow_unsigned = true,
                "--json" => json = true,
                "--models-dir" => pending_flag = Some("--models-dir"),
                "--trust-store" => pending_flag = Some("--trust-store"),
                "--pubkey" => pending_flag = Some("--pubkey"),
                "--help" | "-h" => {
                    return Err(CliError::Usage(
                        "usage: komainu-av model install BUNDLE_DIR [--models-dir DIR] [--trust-store FILE] [--pubkey FILE] [--allow-unsigned] [--json]"
                            .to_owned(),
                    ))
                }
                other if other.starts_with('-') => {
                    return Err(CliError::Usage(format!("unknown option '{other}'")));
                }
                other => {
                    if bundle_dir.is_some() {
                        return Err(CliError::Usage(format!(
                            "unexpected extra argument '{other}'"
                        )));
                    }
                    bundle_dir = Some(PathBuf::from(other));
                }
            }
        }
        if let Some(flag) = pending_flag {
            return Err(CliError::Usage(format!("{flag} requires a path")));
        }
        let Some(bundle_dir) = bundle_dir else {
            return Err(CliError::Usage(
                "model install requires a BUNDLE_DIR argument".to_owned(),
            ));
        };
        Ok(Self {
            command: Command::ModelInstall {
                bundle_dir,
                models_dir,
                trust_store,
                pubkey,
                allow_unsigned,
                json,
            },
        })
    }

    fn parse_daemonless(args: Vec<String>, variant: DaemonCommand) -> Result<Self, CliError> {
        let mut json = false;
        let mut socket: Option<PathBuf> = None;
        let mut iter = args.into_iter();
        while let Some(arg) = iter.next() {
            match arg.as_str() {
                "--json" => json = true,
                "--socket" => match iter.next() {
                    Some(path) => socket = Some(PathBuf::from(path)),
                    None => return Err(CliError::Usage("--socket requires a path".to_owned())),
                },
                "--help" | "-h" => {
                    return Err(CliError::Usage(format!(
                        "usage: komainu-av {} [--json] [--socket PATH]",
                        variant.name()
                    )))
                }
                other => {
                    return Err(CliError::Usage(format!("unknown option '{other}'")));
                }
            }
        }
        Ok(Self {
            command: variant.command(json, socket),
        })
    }

    fn parse_events(args: Vec<String>) -> Result<Self, CliError> {
        let mut json = false;
        let mut socket: Option<PathBuf> = None;
        let mut limit: u32 = 20;
        let mut iter = args.into_iter();
        while let Some(arg) = iter.next() {
            match arg.as_str() {
                "--json" => json = true,
                "--limit" | "-n" => match iter.next().and_then(|v| v.parse().ok()) {
                    Some(parsed) if (1..=1000).contains(&parsed) => limit = parsed,
                    _ => {
                        return Err(CliError::Usage(
                            "--limit requires a number between 1 and 1000".to_owned(),
                        ))
                    }
                },
                "--socket" => match iter.next() {
                    Some(path) => socket = Some(PathBuf::from(path)),
                    None => return Err(CliError::Usage("--socket requires a path".to_owned())),
                },
                "--help" | "-h" => {
                    return Err(CliError::Usage(
                        "usage: komainu-av events [--limit N] [--json] [--socket PATH]".to_owned(),
                    ))
                }
                other => {
                    return Err(CliError::Usage(format!("unknown option '{other}'")));
                }
            }
        }
        Ok(Self {
            command: Command::Events {
                limit,
                json,
                socket,
            },
        })
    }

    fn parse_explain(args: Vec<String>) -> Result<Self, CliError> {
        let mut event_id: Option<String> = None;
        let mut json = false;
        let mut socket: Option<PathBuf> = None;
        let mut audit_log: Option<PathBuf> = None;
        let mut iter = args.into_iter();
        while let Some(arg) = iter.next() {
            match arg.as_str() {
                "--json" => json = true,
                "--socket" => match iter.next() {
                    Some(path) => socket = Some(PathBuf::from(path)),
                    None => return Err(CliError::Usage("--socket requires a path".to_owned())),
                },
                "--audit-log" => match iter.next() {
                    Some(path) => audit_log = Some(PathBuf::from(path)),
                    None => return Err(CliError::Usage("--audit-log requires a path".to_owned())),
                },
                "--help" | "-h" => return Err(CliError::Usage(
                    "usage: komainu-av explain EVENT_ID [--json] [--socket PATH] [--audit-log PATH]"
                        .to_owned(),
                )),
                other if other.starts_with('-') => {
                    return Err(CliError::Usage(format!("unknown option '{other}'")))
                }
                other => {
                    if event_id.is_some() {
                        return Err(CliError::Usage(format!(
                            "unexpected extra argument '{other}'"
                        )));
                    }
                    event_id = Some(other.to_owned());
                }
            }
        }
        let event_id =
            event_id.ok_or_else(|| CliError::Usage("explain requires an EVENT_ID".to_owned()))?;
        Ok(Self {
            command: Command::Explain {
                event_id,
                json,
                socket,
                audit_log,
            },
        })
    }

    fn parse_quarantine_list(args: Vec<String>) -> Result<Self, CliError> {
        let mut json = false;
        let mut quarantine_dir = PathBuf::from("/var/lib/komainu-av/quarantine");
        let mut iter = args.into_iter();
        while let Some(arg) = iter.next() {
            match arg.as_str() {
                "--json" => json = true,
                "--quarantine-dir" => match iter.next() {
                    Some(path) => quarantine_dir = PathBuf::from(path),
                    None => {
                        return Err(CliError::Usage(
                            "--quarantine-dir requires a path".to_owned(),
                        ))
                    }
                },
                "--help" | "-h" => {
                    return Err(CliError::Usage(
                        "usage: komainu-av quarantine list [--json] [--quarantine-dir PATH]"
                            .to_owned(),
                    ))
                }
                other if other.starts_with('-') => {
                    return Err(CliError::Usage(format!("unknown option '{other}'")))
                }
                other => return Err(CliError::Usage(format!("unexpected argument '{other}'"))),
            }
        }
        Ok(Self {
            command: Command::QuarantineList {
                json,
                quarantine_dir,
            },
        })
    }

    fn parse_quarantine_restore(args: Vec<String>) -> Result<Self, CliError> {
        let mut event_id: Option<String> = None;
        let mut quarantine_dir = PathBuf::from("/var/lib/komainu-av/quarantine");
        let mut iter = args.into_iter();
        while let Some(arg) = iter.next() {
            match arg.as_str() {
                "--quarantine-dir" => match iter.next() {
                    Some(path) => quarantine_dir = PathBuf::from(path),
                    None => {
                        return Err(CliError::Usage(
                            "--quarantine-dir requires a path".to_owned(),
                        ))
                    }
                },
                "--help" | "-h" => {
                    return Err(CliError::Usage(
                        "usage: komainu-av quarantine restore EVENT_ID [--quarantine-dir PATH]"
                            .to_owned(),
                    ))
                }
                other if other.starts_with('-') => {
                    return Err(CliError::Usage(format!("unknown option '{other}'")))
                }
                other => {
                    if event_id.is_some() {
                        return Err(CliError::Usage(format!(
                            "unexpected extra argument '{other}'"
                        )));
                    }
                    event_id = Some(other.to_owned());
                }
            }
        }
        let event_id = event_id
            .ok_or_else(|| CliError::Usage("quarantine restore requires an EVENT_ID".to_owned()))?;
        Ok(Self {
            command: Command::QuarantineRestore {
                event_id,
                quarantine_dir,
            },
        })
    }

    fn parse_policy_show(args: Vec<String>) -> Result<Self, CliError> {
        let mut json = false;
        let mut socket: Option<PathBuf> = None;
        let mut iter = args.into_iter();
        while let Some(arg) = iter.next() {
            match arg.as_str() {
                "--json" => json = true,
                "--socket" => match iter.next() {
                    Some(path) => socket = Some(PathBuf::from(path)),
                    None => return Err(CliError::Usage("--socket requires a path".to_owned())),
                },
                "--help" | "-h" => {
                    return Err(CliError::Usage(
                        "usage: komainu-av policy show [--json] [--socket PATH]".to_owned(),
                    ))
                }
                other if other.starts_with('-') => {
                    return Err(CliError::Usage(format!("unknown option '{other}'")))
                }
                other => return Err(CliError::Usage(format!("unexpected argument '{other}'"))),
            }
        }
        Ok(Self {
            command: Command::PolicyShow { json, socket },
        })
    }

    fn parse_update(args: Vec<String>) -> Result<Self, CliError> {
        let mut check_only = false;
        let mut only = UpdateTarget::All;
        let mut dry_run = false;
        let mut json = false;
        let mut sync_script = PathBuf::from(DEFAULT_SYNC_SCRIPT);
        let mut sync_config = PathBuf::from(DEFAULT_SYNC_CONFIG);
        let mut env_file = PathBuf::from(DEFAULT_SYNC_ENV);
        let mut pending_flag: Option<&'static str> = None;

        for arg in args {
            if let Some(flag) = pending_flag.take() {
                match flag {
                    "--only" => {
                        only = match arg.as_str() {
                            "all" => UpdateTarget::All,
                            "store" | "db" | "database" => UpdateTarget::Store,
                            "model" => UpdateTarget::Model,
                            other => {
                                return Err(CliError::Usage(format!(
                                    "--only expects 'all', 'store' or 'model', got '{other}'"
                                )))
                            }
                        };
                    }
                    "--sync-script" => sync_script = PathBuf::from(arg),
                    "--sync-config" => sync_config = PathBuf::from(arg),
                    "--env-file" => env_file = PathBuf::from(arg),
                    _ => unreachable!("pending flags are enumerated above"),
                }
                continue;
            }
            match arg.as_str() {
                "check" | "--check" => check_only = true,
                "--only" => pending_flag = Some("--only"),
                "--dry-run" => dry_run = true,
                "--json" => json = true,
                "--sync-script" => pending_flag = Some("--sync-script"),
                "--sync-config" => pending_flag = Some("--sync-config"),
                "--env-file" => pending_flag = Some("--env-file"),
                "--help" | "-h" => {
                    return Err(CliError::Usage(
                        "usage: komainu-av update [--only all|store|model] [--dry-run] [--check] [--json] [--sync-config FILE] [--env-file FILE]"
                            .to_owned(),
                    ))
                }
                other if other.starts_with('-') => {
                    return Err(CliError::Usage(format!("unknown option '{other}'")))
                }
                other => return Err(CliError::Usage(format!("unexpected argument '{other}'"))),
            }
        }
        if let Some(flag) = pending_flag {
            return Err(CliError::Usage(format!("{flag} requires a value")));
        }
        if check_only {
            Ok(Self {
                command: Command::UpdateCheck { json },
            })
        } else {
            Ok(Self {
                command: Command::Update {
                    only,
                    dry_run,
                    json,
                    sync_script,
                    sync_config,
                    env_file,
                },
            })
        }
    }

    /// Runs the parsed command and returns the process exit code.
    ///
    /// # Errors
    ///
    /// Returns [`CliError`] for operational failures; the caller maps them
    /// to [`EXIT_OPERATIONAL`].
    pub fn run<W: fmt::Write>(&self, out: &mut W) -> Result<u8, CliError> {
        match &self.command {
            Command::Help => {
                writeln!(out, "{CLI_HELP}").map_err(write_failed)?;
                Ok(EXIT_CLEAN)
            }
            Command::Scan {
                path,
                json,
                manifests,
                store,
                model_dir,
                trust_store,
                one_file_system,
                excludes,
                continue_on_error,
                max_file_bytes,
                alerts_only,
                progress,
                verbose,
                log_file,
                all_files,
            } => {
                let effective_store = resolve_default_store(manifests, store.as_deref())?;
                let effective_model_dir =
                    resolve_default_model_dir(manifests, model_dir.as_deref())?;
                let show_progress = match progress {
                    ProgressMode::Always => true,
                    ProgressMode::Never => false,
                    ProgressMode::Auto => !*json && std::io::stderr().is_terminal(),
                };
                let show_summary_box = progress.show_summary_box(*json);
                let err_palette = Palette::for_stderr();
                let out_palette = Palette::for_stdout();

                if path.is_dir() {
                    let max_workers = std::thread::available_parallelism()
                        .map(|n| n.get())
                        .unwrap_or(1)
                        .clamp(1, 16);
                    if show_progress {
                        progress::print_banner(path, max_workers, *all_files, err_palette);
                        progress::print_phase_start(
                            1,
                            3,
                            if *all_files {
                                "Discovering regular files..."
                            } else {
                                "Discovering executable & ELF files..."
                            },
                            err_palette,
                        );
                    }
                    let walk_start = Instant::now();
                    let walk_opts = ScanWalkOptions {
                        one_file_system: *one_file_system,
                        excludes,
                        continue_on_error: *continue_on_error,
                        max_file_bytes: *max_file_bytes,
                        all_files: *all_files,
                    };
                    let walked = collect_scan_files_with_options(path, &walk_opts)?;
                    let walk_duration = walk_start.elapsed();
                    let mut skipped_errors = walked.skipped_errors;
                    let skipped_oversized = walked.skipped_oversized;
                    let skipped_non_exec = walked.skipped_non_exec;
                    if show_progress {
                        let msg = if skipped_non_exec > 0 {
                            format!(
                                "Discovered {} executables ({}, skipped {} non-exec) in {}",
                                progress::format_count(walked.files.len()),
                                progress::format_bytes(walked.total_bytes),
                                progress::format_count(skipped_non_exec),
                                progress::format_duration(walk_duration)
                            )
                        } else {
                            format!(
                                "Discovered {} files ({}) in {}",
                                progress::format_count(walked.files.len()),
                                progress::format_bytes(walked.total_bytes),
                                progress::format_duration(walk_duration)
                            )
                        };
                        progress::print_phase_done(1, 3, &msg, err_palette);
                    }
                    if walked.files.is_empty() {
                        if *json {
                            writeln!(out, "[]").map_err(write_failed)?;
                        } else if !*all_files && skipped_non_exec > 0 {
                            writeln!(
                                out,
                                "no executable or ELF files found in {} (skipped {} non-executable files; pass --all-files to scan everything)",
                                path.display(),
                                skipped_non_exec
                            )
                            .map_err(write_failed)?;
                        } else {
                            writeln!(out, "no regular files found in {}", path.display())
                                .map_err(write_failed)?;
                        }
                        if skipped_errors > 0 {
                            eprintln!(
                                "komainu-av: scan completed with {skipped_errors} skipped path(s) due to I/O errors"
                            );
                            return Ok(EXIT_DEGRADED);
                        }
                        return Ok(EXIT_CLEAN);
                    }

                    if show_progress {
                        progress::print_phase_start(
                            2,
                            3,
                            "Loading reference index and model...",
                            err_palette,
                        );
                    }
                    let index_start = Instant::now();
                    let model =
                        load_model_bundle(effective_model_dir.as_deref(), trust_store.as_deref())?;
                    let params = RetrievalParams::default();
                    let view = build_local_view(
                        manifests,
                        effective_store.as_deref(),
                        model.as_ref(),
                        &params,
                    )?;
                    let index_duration = index_start.elapsed();
                    if show_progress {
                        progress::print_phase_done(
                            2,
                            3,
                            &format!(
                                "Index ready (epoch {}, {})",
                                view.epoch,
                                progress::format_duration(index_duration)
                            ),
                            err_palette,
                        );
                    }

                    // In interactive terminal mode (summary box active) avoid
                    // scrolling thousands of clean/inconclusive records across
                    // the screen unless `--verbose` was requested; send full
                    // per-file records to `--log-file` when provided.
                    let emit_alerts_only = *alerts_only || (show_summary_box && !*verbose);
                    let collect_alerts_only = emit_alerts_only && log_file.is_none();

                    let tracker = show_progress
                        .then(|| ScanProgress::new(walked.files.len(), walked.total_bytes));
                    let scan_start = Instant::now();
                    let scan_out = scan_directory_with_view(
                        &walked.files,
                        &view,
                        &params,
                        model.as_ref(),
                        *continue_on_error,
                        collect_alerts_only,
                        tracker.as_ref(),
                        err_palette,
                    )?;
                    let scan_duration = scan_start.elapsed();
                    skipped_errors += scan_out.skipped_errors;
                    let mut worst = scan_out.worst_exit;
                    if skipped_errors > 0 {
                        worst = merge_exit_code(worst, EXIT_DEGRADED);
                    }
                    let mut log_writer = match log_file {
                        Some(log_path) => {
                            if let Some(parent) = log_path.parent() {
                                if !parent.as_os_str().is_empty() {
                                    std::fs::create_dir_all(parent)?;
                                }
                            }
                            Some(BufWriter::new(std::fs::File::create(log_path)?))
                        }
                        None => None,
                    };
                    let mut json_items = Vec::new();
                    for (idx, file_digest, verdict) in scan_out.items {
                        let target = &walked.files[idx];
                        if let Some(writer) = log_writer.as_mut() {
                            write_scan_log_line(writer, target, &file_digest, &verdict)?;
                        }
                        if emit_alerts_only && !is_alarm_decision(verdict.decision) {
                            continue;
                        }
                        if *json {
                            json_items.push(verdict);
                        } else {
                            writeln!(out, "path: {}", target.display()).map_err(write_failed)?;
                            render_text(out, &file_digest, &verdict).map_err(write_failed)?;
                        }
                    }
                    if let Some(writer) = log_writer.as_mut() {
                        writer.flush()?;
                    }
                    if *json {
                        let encoded = serde_json::to_string(&json_items)
                            .map_err(|err| CliError::Usage(err.to_string()))?;
                        writeln!(out, "{encoded}").map_err(write_failed)?;
                    } else if show_summary_box {
                        let model_short = model
                            .as_ref()
                            .map(|b| progress::short_digest(&b.identity_digest()))
                            .unwrap_or_else(|| progress::short_digest(&view.model_digest));
                        let summary = ScanSummary {
                            target: path,
                            scanned: scan_out.scanned,
                            bytes_scanned: scan_out.bytes_scanned,
                            alerts: scan_out.alerts,
                            known_variants: scan_out.known_variants,
                            direct_suspicious: scan_out.direct_suspicious,
                            benign: scan_out.benign,
                            inconclusive: scan_out.inconclusive,
                            skipped_errors,
                            skipped_oversized,
                            skipped_non_exec,
                            reference_epoch: view.epoch,
                            model_short,
                            workers: scan_out.workers,
                            walk_duration,
                            index_duration,
                            scan_duration,
                            log_file: log_file.as_deref(),
                        };
                        progress::render_summary_box(out, &summary, out_palette)
                            .map_err(write_failed)?;
                    } else if *alerts_only {
                        writeln!(
                            out,
                            "summary: scanned {} files ({} alerts, {} benign, {} inconclusive, {} skipped_errors, {} skipped_oversized)",
                            scan_out.scanned,
                            scan_out.alerts,
                            scan_out.benign,
                            scan_out.inconclusive,
                            skipped_errors,
                            skipped_oversized,
                        )
                        .map_err(write_failed)?;
                    }
                    if skipped_errors > 0 {
                        eprintln!(
                            "komainu-av: scan completed with {skipped_errors} skipped path(s) due to I/O errors"
                        );
                    }
                    Ok(worst)
                } else {
                    let model =
                        load_model_bundle(effective_model_dir.as_deref(), trust_store.as_deref())?;
                    let (file_digest, verdict) = scan_to_verdict_with_model(
                        path,
                        manifests,
                        effective_store.as_deref(),
                        model.as_ref(),
                    )?;
                    if let Some(log_path) = log_file {
                        if let Some(parent) = log_path.parent() {
                            if !parent.as_os_str().is_empty() {
                                std::fs::create_dir_all(parent)?;
                            }
                        }
                        let mut writer = BufWriter::new(std::fs::File::create(log_path)?);
                        write_scan_log_line(&mut writer, path, &file_digest, &verdict)?;
                        writer.flush()?;
                    }
                    let show = !*alerts_only || is_alarm_decision(verdict.decision);
                    if *json {
                        if show {
                            let encoded = verdict
                                .to_json_string()
                                .map_err(|err| CliError::Usage(err.to_string()))?;
                            writeln!(out, "{encoded}").map_err(write_failed)?;
                        } else {
                            writeln!(out, "null").map_err(write_failed)?;
                        }
                    } else if show {
                        render_text(out, &file_digest, &verdict).map_err(write_failed)?;
                    }
                    Ok(exit_code_for(&verdict.decision))
                }
            }
            Command::Status { json, socket } => {
                let response = daemon_query(socket, ClientRequest::Status);
                match response {
                    Ok(DaemonResponse::Status(status)) => {
                        render_status(out, &status, *json).map_err(write_failed)?;
                        Ok(exit_code_for_state(status.protection_state))
                    }
                    Ok(other) => Err(CliError::Usage(format!(
                        "daemon answered an unexpected response: {other:?}"
                    ))),
                    Err(err) => {
                        render_daemon_down(out, *json).map_err(write_failed)?;
                        let _ = err;
                        Ok(EXIT_DEGRADED)
                    }
                }
            }
            Command::Doctor { json, socket } => {
                let response = daemon_query(socket, ClientRequest::Doctor);
                match response {
                    Ok(DaemonResponse::Doctor(report)) => {
                        render_doctor(out, &report, *json).map_err(write_failed)?;
                        Ok(exit_code_for_state(report.protection_state))
                    }
                    Ok(other) => Err(CliError::Usage(format!(
                        "daemon answered an unexpected response: {other:?}"
                    ))),
                    Err(_) => {
                        render_daemon_down(out, *json).map_err(write_failed)?;
                        Ok(EXIT_DEGRADED)
                    }
                }
            }
            Command::Events {
                limit,
                json,
                socket,
            } => {
                let response = daemon_query(socket, ClientRequest::Events { limit: *limit });
                match response {
                    Ok(DaemonResponse::Events(events)) => {
                        render_events(out, &events, *json).map_err(write_failed)?;
                        let (state, _) = latest_state(&events);
                        Ok(exit_code_for_state(state))
                    }
                    Ok(other) => Err(CliError::Usage(format!(
                        "daemon answered an unexpected response: {other:?}"
                    ))),
                    Err(_) => {
                        render_daemon_down(out, *json).map_err(write_failed)?;
                        Ok(EXIT_DEGRADED)
                    }
                }
            }
            Command::Explain {
                event_id,
                json,
                socket,
                audit_log,
            } => {
                let request = ClientRequest::Explain {
                    event_id: event_id.clone(),
                };
                match daemon_query(socket, request) {
                    Ok(DaemonResponse::Explain(explain)) => {
                        if *json || explain.event.is_some() {
                            render_explain(out, &explain, *json).map_err(write_failed)?;
                        } else {
                            writeln!(out, "event '{event_id}' not found").map_err(write_failed)?;
                        }
                        Ok(EXIT_CLEAN)
                    }
                    Ok(other) => Err(CliError::Usage(format!(
                        "daemon answered an unexpected response: {other:?}"
                    ))),
                    Err(_) => match audit_log {
                        Some(path) => match explain_offline(path, event_id) {
                            Ok(event) => {
                                let has_event = event.is_some();
                                let explain = ExplainResponse {
                                    schema_version: SCHEMA_VERSION,
                                    event,
                                };
                                if *json || has_event {
                                    render_explain(out, &explain, *json).map_err(write_failed)?;
                                } else {
                                    writeln!(out, "event '{event_id}' not found")
                                        .map_err(write_failed)?;
                                }
                                Ok(EXIT_CLEAN)
                            }
                            Err(err) => Err(CliError::Io(err)),
                        },
                        None => Err(CliError::Io(std::io::Error::new(
                            std::io::ErrorKind::NotConnected,
                            "daemon unreachable; pass --audit-log PATH for offline explain",
                        ))),
                    },
                }
            }
            Command::QuarantineList {
                json,
                quarantine_dir,
            } => {
                let entries = list_quarantine(quarantine_dir)
                    .map_err(|err| CliError::Store(format!("quarantine list: {err}")))?;
                render_quarantine_list(out, &entries, *json).map_err(write_failed)?;
                Ok(EXIT_CLEAN)
            }
            Command::QuarantineRestore {
                event_id,
                quarantine_dir,
            } => {
                let restored = restore_quarantine(quarantine_dir, event_id, None)
                    .map_err(|err| CliError::Store(format!("quarantine restore: {err}")))?;
                writeln!(out, "restored: {}", restored.display()).map_err(write_failed)?;
                Ok(EXIT_CLEAN)
            }
            Command::PolicyShow { json, socket } => {
                match daemon_query(socket, ClientRequest::PolicyShow) {
                    Ok(DaemonResponse::PolicyShow(policy)) => {
                        render_policy_show(out, &policy, *json).map_err(write_failed)?;
                        Ok(EXIT_CLEAN)
                    }
                    Ok(other) => Err(CliError::Usage(format!(
                        "daemon answered an unexpected response: {other:?}"
                    ))),
                    Err(_) => {
                        let policy = fallback_policy_show()?;
                        render_policy_show(out, &policy, *json).map_err(write_failed)?;
                        Ok(EXIT_CLEAN)
                    }
                }
            }
            Command::UpdateCheck { json } => {
                let info = UpdateCheckInfo {
                    version: env!("CARGO_PKG_VERSION").to_owned(),
                    auto_updater_active: false,
                    network_calls: 0,
                    detail: "network auto-updater without a signed update proposal is not active; this is a local-only version check".to_owned(),
                };
                let sync_state = read_sync_state(Path::new(DEFAULT_SYNC_STATE));
                if *json {
                    let mut payload = serde_json::json!({
                        "version": info.version,
                        "auto_updater_active": info.auto_updater_active,
                        "network_calls": info.network_calls,
                        "detail": info.detail,
                    });
                    if let Some(state) = sync_state {
                        payload["sync_state"] = state;
                    }
                    let encoded = serde_json::to_string(&payload)
                        .map_err(|err| CliError::Io(std::io::Error::other(err.to_string())))?;
                    writeln!(out, "{encoded}").map_err(write_failed)?;
                } else {
                    writeln!(out, "version: {}", info.version).map_err(write_failed)?;
                    writeln!(out, "auto_updater_active: {}", info.auto_updater_active)
                        .map_err(write_failed)?;
                    writeln!(out, "network_calls: {}", info.network_calls).map_err(write_failed)?;
                    writeln!(out, "detail: {}", info.detail).map_err(write_failed)?;
                    if let Some(state) = sync_state.as_ref() {
                        render_sync_state_lines(out, state).map_err(write_failed)?;
                    }
                }
                Ok(EXIT_CLEAN)
            }
            Command::Update {
                only,
                dry_run,
                json,
                sync_script,
                sync_config,
                env_file,
            } => run_update(
                out,
                *only,
                *dry_run,
                *json,
                sync_script,
                sync_config,
                env_file,
            ),
            Command::ModelInfo {
                json,
                models_dir,
                trust_store,
                socket,
            } => model_info(out, *json, models_dir, trust_store, socket),
            Command::ModelInstall {
                bundle_dir,
                models_dir,
                trust_store,
                pubkey,
                allow_unsigned,
                json,
            } => model_install(
                out,
                bundle_dir,
                models_dir,
                trust_store,
                pubkey,
                *allow_unsigned,
                *json,
            ),
            Command::StoreImport {
                manifests,
                store,
                json,
            } => store_import(out, manifests, store, *json),
            Command::StoreRevoke {
                ids_file,
                reason,
                store,
                json,
            } => store_revoke(out, ids_file, reason, store, *json),
            Command::StoreInfo { store, json } => store_info(out, store, *json),
            Command::Index {
                action,
                store,
                index,
                json,
            } => index_command(out, *action, store, index, *json),
        }
    }
}

/// Answer of `komainu-av update check` (zero network calls).
struct UpdateCheckInfo {
    /// CLI binary version.
    version: String,
    /// Whether a signed network auto-updater is active.
    auto_updater_active: bool,
    /// Network calls performed by this command (always 0).
    network_calls: u64,
    /// Human-readable explanation.
    detail: String,
}

/// Which daemon-backed command the parser is building (internal helper).
#[derive(Debug, Clone, Copy)]
enum DaemonCommand {
    Status,
    Doctor,
}

impl DaemonCommand {
    fn name(self) -> &'static str {
        match self {
            DaemonCommand::Status => "status",
            DaemonCommand::Doctor => "doctor",
        }
    }

    fn command(self, json: bool, socket: Option<PathBuf>) -> Command {
        match self {
            DaemonCommand::Status => Command::Status { json, socket },
            DaemonCommand::Doctor => Command::Doctor { json, socket },
        }
    }
}

fn exit_code_for_state(state: ProtectionState) -> u8 {
    match state {
        ProtectionState::Protected => EXIT_CLEAN,
        ProtectionState::Attention | ProtectionState::Unprotected => EXIT_DEGRADED,
    }
}

fn daemon_socket_path(socket: &Option<PathBuf>) -> PathBuf {
    komainu_av_proto::client::default_socket_path(socket.as_deref())
}

fn daemon_query(
    socket: &Option<PathBuf>,
    request: ClientRequest,
) -> Result<DaemonResponse, String> {
    let path = daemon_socket_path(socket);
    komainu_av_proto::client::query(&path, &request).map_err(|err| err.to_string())
}

fn latest_state(events: &EventsResponse) -> (ProtectionState, ()) {
    let state = events
        .events
        .first()
        .map(|event| event.protection_state)
        .unwrap_or(ProtectionState::Unprotected);
    (state, ())
}

fn render_status<W: fmt::Write>(out: &mut W, status: &StatusResponse, json: bool) -> fmt::Result {
    if json {
        let encoded = serde_json::to_string(status).map_err(|_| fmt::Error)?;
        writeln!(out, "{encoded}")
    } else {
        writeln!(out, "protection:  {}", status.protection_state)?;
        writeln!(out, "mode:        {}", status.mode)?;
        writeln!(out, "profile:     {}", status.profile)?;
        writeln!(
            out,
            "sensor:      {}",
            if status.sensor_active {
                "active"
            } else {
                "inactive"
            }
        )?;
        writeln!(
            out,
            "worker:      {}",
            if status.worker_healthy {
                "healthy"
            } else {
                "unreachable"
            }
        )?;
        writeln!(out, "model:       {}", status.model_digest)?;
        writeln!(
            out,
            "epoch:       reference {} / policy {}",
            status.reference_epoch, status.policy_epoch
        )?;
        writeln!(out, "cache:       {} entries", status.cache_entries)?;
        writeln!(out, "version:     {}", status.version)?;
        if !status.causes.is_empty() {
            writeln!(
                out,
                "causes:      {}",
                status
                    .causes
                    .iter()
                    .map(|c| c.to_string())
                    .collect::<Vec<_>>()
                    .join(", ")
            )?;
        }
        Ok(())
    }
}

fn render_doctor<W: fmt::Write>(out: &mut W, report: &DoctorResponse, json: bool) -> fmt::Result {
    if json {
        let encoded = serde_json::to_string(report).map_err(|_| fmt::Error)?;
        writeln!(out, "{encoded}")
    } else {
        writeln!(out, "protection: {}", report.protection_state)?;
        for check in &report.checks {
            writeln!(
                out,
                "{:>14}  {:>4}  {}",
                check.name,
                match check.status {
                    CheckStatus::Ok => "ok",
                    CheckStatus::Warn => "warn",
                    CheckStatus::Fail => "FAIL",
                },
                check.detail
            )?;
        }
        Ok(())
    }
}

fn render_events<W: fmt::Write>(out: &mut W, events: &EventsResponse, json: bool) -> fmt::Result {
    if json {
        let encoded = serde_json::to_string(events).map_err(|_| fmt::Error)?;
        writeln!(out, "{encoded}")
    } else {
        for event in &events.events {
            let decision = event
                .decision
                .map(|d| d.to_string())
                .unwrap_or_else(|| "-".to_owned());
            let action = event
                .policy_action
                .map(|a| a.to_string())
                .unwrap_or_else(|| "-".to_owned());
            // Events without a path (retro pass summaries, state changes)
            // show their detail instead.
            let subject = event
                .path
                .as_deref()
                .or(event.detail.as_deref())
                .unwrap_or("");
            writeln!(
                out,
                "{} {:>10} {:>14} -> {:>10} {}{}{}",
                event.event_id,
                kind_str(event),
                decision,
                action,
                subject,
                if event.cached { " (cached)" } else { "" },
                shadow_disagreement(event),
            )?;
        }
        Ok(())
    }
}

/// Marks events where the audit-only shadow model disagrees with the live
/// decision (research 70): those are what the pilot evaluates.
fn shadow_disagreement(event: &komainu_av_proto::AuditEvent) -> &'static str {
    let Some(shadow) = event.evidence.as_ref().and_then(|e| e.shadow.as_ref()) else {
        return "";
    };
    let live = matches!(
        event.decision,
        Some(Decision::KnownVariant | Decision::DirectSuspicious)
    );
    match (live, shadow.alarm) {
        (false, true) => " (shadow: alarm)",
        (true, false) => " (shadow: clear)",
        _ => "",
    }
}

fn kind_str(event: &komainu_av_proto::AuditEvent) -> String {
    serde_json::to_string(&event.kind)
        .unwrap_or_else(|_| "\"?\"".to_owned())
        .trim_matches('"')
        .to_owned()
}

fn render_daemon_down<W: fmt::Write>(out: &mut W, json: bool) -> fmt::Result {
    if json {
        writeln!(
            out,
            "{{\"schema_version\":1,\"protection_state\":\"UNPROTECTED\",\"causes\":[\"SENSOR_INACTIVE\"],\"daemon\":\"unreachable\"}}"
        )
    } else {
        writeln!(out, "protection:  UNPROTECTED")?;
        writeln!(out, "causes:      SENSOR_INACTIVE")?;
        writeln!(out, "daemon:      unreachable")
    }
}

/// Explains one audit event from an offline JSONL audit log (daemon down).
/// The newest matching event wins, mirroring [`AuditLog::find`].
fn explain_offline(path: &Path, event_id: &str) -> Result<Option<AuditEvent>, std::io::Error> {
    let file = std::fs::File::open(path)?;
    let reader = std::io::BufReader::new(file);
    let mut found = None;
    for line in reader.lines() {
        let line = line?;
        if let Ok(event) = serde_json::from_str::<AuditEvent>(&line) {
            if event.event_id == event_id {
                found = Some(event);
            }
        }
    }
    Ok(found)
}

/// Reconstructs `policy show` from `/etc/komainu-av/komainu-av.toml` when the
/// daemon is unreachable. Epochs and the model digest are defaults since no
/// model manifest is loaded; ML blocking stays off (uncalibrated).
fn fallback_policy_show() -> Result<PolicyShowResponse, CliError> {
    let config = KomainuAvConfig::load(Path::new(komainu_av_proto::client::DEFAULT_CONFIG_PATH))
        .map_err(|err| CliError::Io(std::io::Error::other(err.to_string())))?;
    let mode = config.protection.mode;
    let profile = config.protection.profile;
    let calibrated = false;
    let policy: Box<dyn Policy> = match profile {
        SecurityProfile::Balanced => Box::new(BalancedPolicy::new(mode, calibrated)),
        SecurityProfile::HighSecurity => Box::new(HighSecurityPolicy::new(calibrated)),
    };
    let empty_evidence = |decision: Decision| ScanEvidence {
        shadow: None,
        decision,
        direct_malicious_probability: None,
        unknown_score: None,
        neighbors: Vec::new(),
        degraded: false,
        reason_codes: Vec::new(),
    };
    let rules = Decision::ALL
        .iter()
        .map(|&decision| {
            let outcome = policy.decide(&empty_evidence(decision));
            PolicyRule {
                decision,
                action: outcome.action,
                reason_codes: outcome.reason_codes,
            }
        })
        .collect();
    let model_digest = ModelDigest::new(format!("sha256:{}", "0".repeat(64)))
        .expect("placeholder digest is valid");
    Ok(PolicyShowResponse {
        schema_version: SCHEMA_VERSION,
        mode,
        profile,
        ml_blocking_permitted: mode.ml_blocking_permitted(calibrated),
        reference_epoch: 0,
        policy_epoch: 0,
        model_digest,
        rules,
        source: PolicySource::ConfigFile,
    })
}

fn render_explain<W: fmt::Write>(
    out: &mut W,
    explain: &ExplainResponse,
    json: bool,
) -> fmt::Result {
    if json {
        let encoded = serde_json::to_string(explain).map_err(|_| fmt::Error)?;
        writeln!(out, "{encoded}")
    } else {
        match &explain.event {
            Some(event) => {
                writeln!(out, "event: {}", event.event_id)?;
                writeln!(out, "kind: {}", kind_str(event))?;
                writeln!(out, "timestamp_ms: {}", event.timestamp_ms)?;
                if let Some(path) = &event.path {
                    writeln!(out, "path: {path}")?;
                }
                if let Some(decision) = event.decision {
                    writeln!(out, "decision: {decision}")?;
                }
                if let Some(action) = event.policy_action {
                    writeln!(out, "policy_action: {action}")?;
                }
                if !event.reason_codes.is_empty() {
                    writeln!(
                        out,
                        "reason_codes: {}",
                        event
                            .reason_codes
                            .iter()
                            .map(ToString::to_string)
                            .collect::<Vec<_>>()
                            .join(", ")
                    )?;
                }
                if let Some(evidence) = &event.evidence {
                    writeln!(out, "evidence:")?;
                    writeln!(out, "  decision: {}", evidence.decision)?;
                    if let Some(score) = evidence.direct_malicious_probability {
                        writeln!(out, "  direct_malicious_probability: {score}")?;
                    }
                    if let Some(score) = evidence.unknown_score {
                        writeln!(out, "  unknown_score: {score}")?;
                    }
                    if let Some(shadow) = &evidence.shadow {
                        writeln!(
                            out,
                            "  shadow (audit only): {} score={} alarm={}",
                            shadow.model_id, shadow.score, shadow.alarm
                        )?;
                    }
                    writeln!(out, "  degraded: {}", evidence.degraded)?;
                    if !evidence.reason_codes.is_empty() {
                        writeln!(
                            out,
                            "  reason_codes: {}",
                            evidence
                                .reason_codes
                                .iter()
                                .map(ToString::to_string)
                                .collect::<Vec<_>>()
                                .join(", ")
                        )?;
                    }
                    if !evidence.neighbors.is_empty() {
                        writeln!(out, "  neighbors:")?;
                        for neighbor in &evidence.neighbors {
                            writeln!(
                                out,
                                "    {} {} {} {:.2}",
                                neighbor.reference_id,
                                neighbor.family_or_project,
                                neighbor.label,
                                f64::from(neighbor.similarity)
                            )?;
                        }
                    }
                }
                Ok(())
            }
            None => writeln!(out, "event not found"),
        }
    }
}

fn render_quarantine_list<W: fmt::Write>(
    out: &mut W,
    entries: &[QuarantineEntry],
    json: bool,
) -> fmt::Result {
    if json {
        let encoded = serde_json::to_string(entries).map_err(|_| fmt::Error)?;
        writeln!(out, "{encoded}")
    } else {
        writeln!(out, "event_id           original_path                         mode   decision         reason_codes")?;
        for entry in entries {
            writeln!(
                out,
                "{} {} {:o} {} {}",
                entry.event_id,
                entry.original_path,
                entry.original_mode,
                entry.decision,
                entry
                    .reason_codes
                    .iter()
                    .map(ToString::to_string)
                    .collect::<Vec<_>>()
                    .join(", ")
            )?;
        }
        Ok(())
    }
}

fn render_policy_show<W: fmt::Write>(
    out: &mut W,
    policy: &PolicyShowResponse,
    json: bool,
) -> fmt::Result {
    if json {
        let encoded = serde_json::to_string(policy).map_err(|_| fmt::Error)?;
        writeln!(out, "{encoded}")
    } else {
        writeln!(out, "mode:              {}", policy.mode)?;
        writeln!(out, "profile:           {}", policy.profile)?;
        writeln!(
            out,
            "ml_blocking_permitted: {}",
            policy.ml_blocking_permitted
        )?;
        writeln!(out, "reference_epoch:   {}", policy.reference_epoch)?;
        writeln!(out, "policy_epoch:      {}", policy.policy_epoch)?;
        writeln!(out, "model_digest:      {}", policy.model_digest)?;
        writeln!(
            out,
            "source:            {}",
            match policy.source {
                PolicySource::Daemon => "daemon",
                PolicySource::ConfigFile => "config-file",
            }
        )?;
        writeln!(out, "rules:")?;
        for rule in &policy.rules {
            writeln!(
                out,
                "  {} -> {} [{}]",
                rule.decision,
                rule.action,
                rule.reason_codes
                    .iter()
                    .map(ToString::to_string)
                    .collect::<Vec<_>>()
                    .join(", ")
            )?;
        }
        Ok(())
    }
}

const USAGE_TAIL: &str =
    "exit codes: 0 clean, 10 malicious match, 11 inconclusive, 20 operational error, 21 degraded";

const CLI_HELP: &str = "\
Komainu AV — minimalistický linuxový antivir (ssdeep-only)

Použití:
  komainu-av <PŘÍKAZ> [VOLBY]

Příkazy:
  scan PATH           Jednorázový sken souboru nebo adresáře (výchozí: +x a ELF; -a vše)
  status              Aktuální stav ochrany, modelu, epochy store a cache daemona
  doctor              Diagnostika služeb, fanotify, pokrytí mountů, store a modelu
  events              Poslední auditní události z daemona (--limit N)
  explain EVENT_ID    Podrobné vysvětlení události včetně sousedů a skóre
  quarantine list     Seznam izolovaných souborů v karanténě
  quarantine restore  Obnovení souboru z karantény po opakované kontrole (EVENT_ID)
  policy show         Aktivní režim (audit/enforce), profil a tabulka pravidel
  update              Aktualizace databáze referencí i ML modelu (--only store|model, --check)
  model info          Informace o nainstalovaném ML bundlu a podpisu
  model install DIR   Ověření a atomická instalace ML bundlu
  store info          Epocha a počty referencí v SQLite store
  store import FILE   Import referenčního manifestu do store
  store revoke FILE   Revokace referencí podle seznamu ID (--reason TEXT)
  index build         Sestavení mmap indexové báze (references.idx) ze store
  index info          Informace o hlavičce indexové báze a jejím stavu
  index verify        Ověření kontrolního součtu indexové báze
  help                Zobrazí tuto nápovědu (--help, -h)

Nápověda pro konkrétní příkaz: komainu-av <PŘÍKAZ> --help
exit codes: 0 clean, 10 malicious match, 11 inconclusive, 20 operational error, 21 degraded";

fn write_failed(_: std::fmt::Error) -> CliError {
    CliError::Usage("cannot write output".to_owned())
}

/// Exit code for a decision (spec §3).
pub fn exit_code_for(decision: &Decision) -> u8 {
    match decision {
        Decision::KnownVariant => EXIT_MALICIOUS,
        Decision::BenignSimilar => EXIT_CLEAN,
        Decision::DirectSuspicious | Decision::Unknown | Decision::Abstain => EXIT_INCONCLUSIVE,
    }
}

/// Full on-demand scan pipeline: hash → references → retrieval → classify →
/// policy (audit mode) → versioned verdict. Returns the scanned file's
/// digest alongside the verdict. Shared by the CLI `scan` command and the
/// desktop UI's *Zkontrolovat soubor…* action (spec §3, §12 Phase 4) so the
/// classification logic exists exactly once.
///
/// The file is only read, never executed.
pub fn scan_to_verdict(
    path: &Path,
    manifests: &[PathBuf],
    store_path: Option<&Path>,
) -> Result<(komainu_av_digest::Digest, ScanVerdict), CliError> {
    scan_to_verdict_with_model(path, manifests, store_path, None)
}

/// Like [`scan_to_verdict`], but classifies with a verified model bundle
/// (Layer C direct + Layer B pair scores, spec §5) when one is handed
/// over. The on-demand CLI scan always reports — blocking is the
/// daemon's decision — so the bundle only enriches the evidence.
///
/// # Errors
///
/// Same failure classes as [`scan_to_verdict`], plus
/// [`CliError::Model`] when the bundle cannot classify the digest.
pub fn scan_to_verdict_with_model(
    path: &Path,
    manifests: &[PathBuf],
    store_path: Option<&Path>,
    model: Option<&komainu_av_ml::Bundle>,
) -> Result<(komainu_av_digest::Digest, ScanVerdict), CliError> {
    let mut buf = vec![0u8; 256 * 1024];
    let (digest, _bytes) = hash_file_with_buf(path, &mut buf)?;
    let params = RetrievalParams::default();
    let view = build_local_view(manifests, store_path, model, &params)?;
    classify_digest_with_view(digest, &view, &params, model)
}

fn hash_file_with_buf(
    path: &Path,
    buf: &mut [u8],
) -> Result<(komainu_av_digest::Digest, u64), CliError> {
    let mut file = std::fs::File::open(path)?;
    let fixed_len = file
        .metadata()
        .ok()
        .filter(|m| m.is_file() && m.len() > 0 && m.len() <= komainu_av_digest::TOTAL_INPUT_MAX)
        .map(|m| m.len());
    let mut hasher = FuzzyHasher::new();
    if let Some(len) = fixed_len {
        let _ = hasher.set_total_input_length(len);
    }
    let mut remaining = komainu_av_digest::TOTAL_INPUT_MAX;
    let mut bytes_read = 0u64;
    while remaining > 0 {
        let to_read = (buf.len() as u64).min(remaining) as usize;
        let n = file.read(&mut buf[..to_read])?;
        if n == 0 {
            break;
        }
        hasher
            .update(&buf[..n])
            .map_err(|err| CliError::Usage(err.to_string()))?;
        bytes_read = bytes_read.saturating_add(n as u64);
        remaining -= n as u64;
    }
    match hasher.finalize() {
        Ok(digest) => Ok((digest, bytes_read)),
        Err(HasherError::ConflictingLength) => {
            // File grew or shrank concurrently during an on-demand scan: fall
            // back to streaming mode without a fixed-length hint.
            let file = std::fs::File::open(path)?;
            let fallback_len = file.metadata().map(|m| m.len()).unwrap_or(bytes_read);
            let mut limited = file.take(komainu_av_digest::TOTAL_INPUT_MAX);
            let digest =
                hash_reader(&mut limited).map_err(|err| CliError::Usage(err.to_string()))?;
            Ok((digest, fallback_len.min(komainu_av_digest::TOTAL_INPUT_MAX)))
        }
        Err(err) => Err(CliError::Usage(err.to_string())),
    }
}

fn build_local_view(
    manifests: &[PathBuf],
    store_path: Option<&Path>,
    model: Option<&komainu_av_ml::Bundle>,
    params: &RetrievalParams,
) -> Result<LocalView, CliError> {
    let with_evidence = model.is_some_and(|bundle| bundle.store_model.is_some());
    // A store alone with a usable index base next to it: map the base and
    // build only the changes since its epoch (as the worker does) instead
    // of the whole index in memory.
    if manifests.is_empty() {
        if let Some(path) = store_path {
            if let Some(view) = layered_view(path, params, with_evidence) {
                return Ok(view);
            }
        }
    }
    let snapshot = load_snapshot(manifests, store_path)?;
    let digest = komainu_av_ml::model_digest(snapshot.epoch, &snapshot.records, params);
    let index = ReferenceIndex::build(&snapshot.records);
    let evidence =
        with_evidence.then(|| komainu_av_ml::store_model::StoreEvidence::build(&snapshot.records));
    Ok(LocalView {
        epoch: snapshot.epoch,
        model_digest: digest,
        index,
        evidence,
        records: LocalRecords::Memory(snapshot.records),
    })
}

type ScanItemResult = Result<Option<(komainu_av_digest::Digest, ScanVerdict)>, CliError>;

struct DirectoryScanOutput {
    items: Vec<(usize, komainu_av_digest::Digest, ScanVerdict)>,
    worst_exit: u8,
    scanned: usize,
    bytes_scanned: u64,
    alerts: usize,
    known_variants: usize,
    direct_suspicious: usize,
    benign: usize,
    inconclusive: usize,
    skipped_errors: usize,
    workers: usize,
}

fn is_alarm_decision(decision: Decision) -> bool {
    matches!(
        decision,
        Decision::KnownVariant | Decision::DirectSuspicious
    )
}

struct WorkerBatch {
    items: Vec<(usize, ScanItemResult)>,
    worst_exit: u8,
    scanned: usize,
    bytes_scanned: u64,
    alerts: usize,
    known_variants: usize,
    direct_suspicious: usize,
    benign: usize,
    inconclusive: usize,
    skipped_errors: usize,
}

#[allow(clippy::too_many_arguments)]
fn tally_and_filter(
    batch: &mut WorkerBatch,
    idx: usize,
    res: Result<(komainu_av_digest::Digest, ScanVerdict, u64), CliError>,
    path: &Path,
    continue_on_error: bool,
    alerts_only: bool,
    progress: Option<&ScanProgress>,
) {
    match res {
        Ok((digest, verdict, bytes)) => {
            batch.scanned += 1;
            batch.bytes_scanned = batch.bytes_scanned.saturating_add(bytes);
            batch.worst_exit = merge_exit_code(batch.worst_exit, exit_code_for(&verdict.decision));
            match verdict.decision {
                Decision::KnownVariant => {
                    batch.alerts += 1;
                    batch.known_variants += 1;
                }
                Decision::DirectSuspicious => {
                    batch.alerts += 1;
                    batch.direct_suspicious += 1;
                }
                Decision::BenignSimilar => batch.benign += 1,
                Decision::Unknown | Decision::Abstain => batch.inconclusive += 1,
            }
            if let Some(tracker) = progress {
                tracker.record_file(bytes, Some(verdict.decision), path);
            }
            if !alerts_only || is_alarm_decision(verdict.decision) {
                batch.items.push((idx, Ok(Some((digest, verdict)))));
            }
        }
        Err(CliError::Io(err)) if continue_on_error => {
            if progress.is_some() && std::io::stderr().is_terminal() {
                eprintln!("\r\x1b[2Kkomainu-av: skipped {}: {err}", path.display());
            } else {
                eprintln!("komainu-av: skipped {}: {err}", path.display());
            }
            batch.skipped_errors += 1;
            if let Some(tracker) = progress {
                tracker.record_file(0, None, path);
            }
        }
        Err(err) => {
            batch.items.push((idx, Err(err)));
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn scan_directory_with_view(
    targets: &[PathBuf],
    view: &LocalView,
    params: &RetrievalParams,
    model: Option<&komainu_av_ml::Bundle>,
    continue_on_error: bool,
    alerts_only: bool,
    progress: Option<&ScanProgress>,
    progress_palette: Palette,
) -> Result<DirectoryScanOutput, CliError> {
    let workers = if targets.len() <= 1 {
        1
    } else {
        std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
            .min(targets.len())
            .clamp(1, 16)
    };

    let batches: Vec<WorkerBatch> = if workers == 1 {
        std::thread::scope(|scope| {
            let ui_handle = progress.map(|p| scope.spawn(move || p.render_loop(progress_palette)));
            let mut buf = vec![0u8; 256 * 1024];
            let mut batch = WorkerBatch {
                items: Vec::new(),
                worst_exit: EXIT_CLEAN,
                scanned: 0,
                bytes_scanned: 0,
                alerts: 0,
                known_variants: 0,
                direct_suspicious: 0,
                benign: 0,
                inconclusive: 0,
                skipped_errors: 0,
            };
            for (idx, target) in targets.iter().enumerate() {
                let res = hash_file_with_buf(target, &mut buf).and_then(|(digest, bytes)| {
                    classify_digest_with_view(digest, view, params, model)
                        .map(|(d, v)| (d, v, bytes))
                });
                tally_and_filter(
                    &mut batch,
                    idx,
                    res,
                    target,
                    continue_on_error,
                    alerts_only,
                    progress,
                );
                if matches!(batch.items.last(), Some((_, Err(_)))) {
                    break;
                }
            }
            if let Some(p) = progress {
                p.mark_finished();
            }
            if let Some(h) = ui_handle {
                let _ = h.join();
            }
            vec![batch]
        })
    } else {
        let next_idx = AtomicUsize::new(0);
        std::thread::scope(|scope| {
            let ui_handle = progress.map(|p| scope.spawn(move || p.render_loop(progress_palette)));
            let mut handles = Vec::with_capacity(workers);
            for _ in 0..workers {
                let next_idx = &next_idx;
                handles.push(scope.spawn(move || {
                    let mut buf = vec![0u8; 256 * 1024];
                    let mut batch = WorkerBatch {
                        items: Vec::new(),
                        worst_exit: EXIT_CLEAN,
                        scanned: 0,
                        bytes_scanned: 0,
                        alerts: 0,
                        known_variants: 0,
                        direct_suspicious: 0,
                        benign: 0,
                        inconclusive: 0,
                        skipped_errors: 0,
                    };
                    loop {
                        let idx = next_idx.fetch_add(1, Ordering::Relaxed);
                        if idx >= targets.len() {
                            break;
                        }
                        let target = &targets[idx];
                        let res =
                            hash_file_with_buf(target, &mut buf).and_then(|(digest, bytes)| {
                                classify_digest_with_view(digest, view, params, model)
                                    .map(|(d, v)| (d, v, bytes))
                            });
                        tally_and_filter(
                            &mut batch,
                            idx,
                            res,
                            target,
                            continue_on_error,
                            alerts_only,
                            progress,
                        );
                    }
                    batch
                }));
            }
            let out: Vec<WorkerBatch> = handles
                .into_iter()
                .map(|h| h.join().expect("scan worker thread panicked"))
                .collect();
            if let Some(p) = progress {
                p.mark_finished();
            }
            if let Some(h) = ui_handle {
                let _ = h.join();
            }
            out
        })
    };

    let mut worst_exit = EXIT_CLEAN;
    let mut scanned = 0usize;
    let mut bytes_scanned = 0u64;
    let mut alerts = 0usize;
    let mut known_variants = 0usize;
    let mut direct_suspicious = 0usize;
    let mut benign = 0usize;
    let mut inconclusive = 0usize;
    let mut skipped_errors = 0usize;
    let mut collected: Vec<(usize, ScanItemResult)> = Vec::new();
    for batch in batches {
        worst_exit = merge_exit_code(worst_exit, batch.worst_exit);
        scanned += batch.scanned;
        bytes_scanned = bytes_scanned.saturating_add(batch.bytes_scanned);
        alerts += batch.alerts;
        known_variants += batch.known_variants;
        direct_suspicious += batch.direct_suspicious;
        benign += batch.benign;
        inconclusive += batch.inconclusive;
        skipped_errors += batch.skipped_errors;
        collected.extend(batch.items);
    }
    collected.sort_by_key(|(idx, _)| *idx);

    let mut items = Vec::with_capacity(collected.len());
    for (idx, res) in collected {
        if let Some((digest, verdict)) = res? {
            items.push((idx, digest, verdict));
        }
    }
    Ok(DirectoryScanOutput {
        items,
        worst_exit,
        scanned,
        bytes_scanned,
        alerts,
        known_variants,
        direct_suspicious,
        benign,
        inconclusive,
        skipped_errors,
        workers,
    })
}

fn classify_digest_with_view(
    digest: komainu_av_digest::Digest,
    view: &LocalView,
    params: &RetrievalParams,
    model: Option<&komainu_av_ml::Bundle>,
) -> Result<(komainu_av_digest::Digest, ScanVerdict), CliError> {
    let baseline_model_digest = ModelDigest::new(view.model_digest.clone())
        .expect("digest format is constructed correctly");
    let epoch = view.epoch;
    let index = &view.index;
    let records = view.records.source();
    let outcome = retrieve(index, &digest, records, params);

    let (classification, direct_probability, model_digest) = match model {
        Some(bundle) => {
            let thresholds = komainu_av_ml::CalibratedThresholds::from_policy_json(
                &bundle.manifest.policy.thresholds,
            );
            let ssdeep = digest.to_string();
            let store = match (&bundle.store_model, &view.evidence) {
                (Some(model), Some(evidence)) => Some(komainu_av_ml::StoreContext {
                    model,
                    evidence,
                    index,
                    records,
                    params,
                }),
                _ => None,
            };
            let verdict = komainu_av_ml::compose_with_store(
                &outcome,
                &ssdeep,
                &bundle.payload,
                store,
                thresholds,
                bundle.effective_mode(),
            )
            .map_err(|err| CliError::Model(err.to_string()))?;
            let direct = verdict
                .scores
                .store
                .or(verdict.scores.direct.map(|stage| stage.cal_prob))
                .and_then(|p| Score::new(p).ok());
            (
                verdict.classification,
                direct,
                ModelDigest::new(bundle.identity_digest())
                    .expect("bundle digest is pinned by verification"),
            )
        }
        None => (classify(&outcome), None, baseline_model_digest),
    };

    let ml_ready = model
        .map(|bundle| bundle.calibrated() && bundle.enforce_eligible())
        .unwrap_or(false);
    let policy = BalancedPolicy::new(ProtectionMode::Audit, ml_ready);
    let evidence = ScanEvidence {
        shadow: None,
        decision: classification.decision,
        direct_malicious_probability: direct_probability,
        unknown_score: classification.unknown_score,
        neighbors: outcome
            .neighbors
            .iter()
            .map(|hit| Neighbor {
                reference_id: hit.reference_id.clone(),
                family_or_project: hit.family_or_project.clone(),
                label: hit.label,
                similarity: Score::new(f64::from(hit.similarity) / 100.0)
                    .expect("0..=100 maps into 0.0..=1.0"),
            })
            .collect(),
        degraded: false,
        reason_codes: classification.reason_codes.clone(),
    };
    let decision_outcome = policy.decide(&evidence);

    let verdict = ScanVerdict {
        schema_version: komainu_av_proto::SCHEMA_VERSION,
        request_id: next_request_id(),
        decision: classification.decision,
        policy_action: decision_outcome.action,
        protection_state: ProtectionState::Unprotected,
        model_digest,
        reference_epoch: epoch,
        direct_malicious_probability: direct_probability,
        unknown_score: classification.unknown_score,
        neighbors: evidence.neighbors,
        reason_codes: merge_reasons(classification.reason_codes, &decision_outcome.reason_codes),
        degraded: false,
    };
    verdict
        .validate()
        .map_err(|err| CliError::Usage(format!("internal verdict validation failed: {err}")))?;
    Ok((digest, verdict))
}

struct ScanWalkOptions<'a> {
    one_file_system: bool,
    excludes: &'a [PathBuf],
    continue_on_error: bool,
    max_file_bytes: Option<u64>,
    all_files: bool,
}

struct WalkedFiles {
    files: Vec<PathBuf>,
    total_bytes: u64,
    skipped_errors: usize,
    skipped_oversized: usize,
    skipped_non_exec: usize,
}

fn has_elf_magic(path: &Path) -> std::io::Result<bool> {
    let mut file = std::fs::File::open(path)?;
    let mut magic = [0u8; 4];
    let n = file.read(&mut magic)?;
    Ok(n == 4 && magic == [0x7f, b'E', b'L', b'F'])
}

fn is_excluded(path: &Path, excludes: &[PathBuf]) -> bool {
    let norm_path = path.strip_prefix(".").unwrap_or(path);
    for excl in excludes {
        let norm_excl = excl.strip_prefix(".").unwrap_or(excl);
        if norm_path.starts_with(norm_excl) || path.starts_with(excl) {
            return true;
        }
        let mut comps = norm_excl.components();
        if let (Some(std::path::Component::Normal(name)), None) = (comps.next(), comps.next()) {
            if path.file_name() == Some(name) {
                return true;
            }
        }
    }
    false
}

fn collect_scan_files_with_options(
    root: &Path,
    opts: &ScanWalkOptions<'_>,
) -> Result<WalkedFiles, CliError> {
    use std::os::unix::fs::{MetadataExt, PermissionsExt};

    if is_excluded(root, opts.excludes) {
        return Ok(WalkedFiles {
            files: Vec::new(),
            total_bytes: 0,
            skipped_errors: 0,
            skipped_oversized: 0,
            skipped_non_exec: 0,
        });
    }
    let root_dev = if opts.one_file_system {
        Some(std::fs::metadata(root)?.dev())
    } else {
        None
    };

    let mut files = Vec::new();
    let mut elf_candidates: Vec<(PathBuf, u64)> = Vec::new();
    let mut total_bytes = 0u64;
    let mut skipped_errors = 0usize;
    let mut skipped_oversized = 0usize;
    let mut skipped_non_exec = 0usize;
    let mut stack = vec![root.to_path_buf()];
    while let Some(dir) = stack.pop() {
        let entries = match std::fs::read_dir(&dir) {
            Ok(entries) => entries,
            Err(err) if opts.continue_on_error => {
                eprintln!("komainu-av: skipped {}: {err}", dir.display());
                skipped_errors += 1;
                continue;
            }
            Err(err) => return Err(err.into()),
        };
        for entry in entries {
            let entry = match entry {
                Ok(entry) => entry,
                Err(err) if opts.continue_on_error => {
                    eprintln!("komainu-av: skipped entry in {}: {err}", dir.display());
                    skipped_errors += 1;
                    continue;
                }
                Err(err) => return Err(err.into()),
            };
            let entry_path = entry.path();
            if is_excluded(&entry_path, opts.excludes) {
                continue;
            }
            let meta = match std::fs::symlink_metadata(&entry_path) {
                Ok(meta) => meta,
                Err(err) if opts.continue_on_error => {
                    eprintln!("komainu-av: skipped {}: {err}", entry_path.display());
                    skipped_errors += 1;
                    continue;
                }
                Err(err) => return Err(err.into()),
            };
            if meta.file_type().is_symlink() {
                continue;
            }
            if let Some(dev) = root_dev {
                if meta.dev() != dev {
                    continue;
                }
            }
            if meta.is_dir() {
                stack.push(entry_path);
            } else if meta.is_file() {
                let len = meta.len();
                if let Some(limit) = opts.max_file_bytes {
                    if len > limit {
                        skipped_oversized += 1;
                        continue;
                    }
                }
                if opts.all_files || (meta.permissions().mode() & 0o111 != 0) {
                    total_bytes = total_bytes.saturating_add(len);
                    files.push(entry_path);
                } else if len < 4 {
                    skipped_non_exec += 1;
                } else {
                    elf_candidates.push((entry_path, len));
                }
            }
        }
    }

    // Parallel 4-byte ELF magic peek for non-+x files so shared libraries and
    // dropped ELF binaries are still discovered while data/docs/model blobs
    // are filtered out quickly.
    if !elf_candidates.is_empty() {
        let continue_on_error = opts.continue_on_error;
        let check_one =
            |(path, len): &(PathBuf, u64)| -> Result<Option<(PathBuf, u64)>, std::io::Error> {
                match has_elf_magic(path) {
                    Ok(true) => Ok(Some((path.clone(), *len))),
                    Ok(false) => Ok(None),
                    Err(err) => Err(err),
                }
            };
        let mut matched: Vec<(PathBuf, u64)> = Vec::new();
        if elf_candidates.len() <= 32 {
            for cand in &elf_candidates {
                match check_one(cand) {
                    Ok(Some(hit)) => matched.push(hit),
                    Ok(None) => skipped_non_exec += 1,
                    Err(err) if continue_on_error => {
                        eprintln!("komainu-av: skipped {}: {err}", cand.0.display());
                        skipped_errors += 1;
                    }
                    Err(err) => return Err(err.into()),
                }
            }
        } else {
            let workers = std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(1)
                .min(elf_candidates.len())
                .clamp(1, 16);
            let next_idx = AtomicUsize::new(0);
            struct ElfBatch {
                hits: Vec<(PathBuf, u64)>,
                non_exec: usize,
                skipped_err: usize,
                fatal: Option<std::io::Error>,
            }
            let batches: Vec<ElfBatch> = std::thread::scope(|scope| {
                let mut handles = Vec::with_capacity(workers);
                for _ in 0..workers {
                    let next_idx = &next_idx;
                    let elf_candidates = &elf_candidates;
                    handles.push(scope.spawn(move || {
                        let mut b = ElfBatch {
                            hits: Vec::new(),
                            non_exec: 0,
                            skipped_err: 0,
                            fatal: None,
                        };
                        loop {
                            let idx = next_idx.fetch_add(1, Ordering::Relaxed);
                            if idx >= elf_candidates.len() {
                                break;
                            }
                            let cand = &elf_candidates[idx];
                            match check_one(cand) {
                                Ok(Some(hit)) => b.hits.push(hit),
                                Ok(None) => b.non_exec += 1,
                                Err(err) if continue_on_error => {
                                    eprintln!("komainu-av: skipped {}: {err}", cand.0.display());
                                    b.skipped_err += 1;
                                }
                                Err(err) => {
                                    b.fatal = Some(err);
                                    break;
                                }
                            }
                        }
                        b
                    }));
                }
                handles
                    .into_iter()
                    .map(|h| h.join().expect("elf probe thread panicked"))
                    .collect()
            });
            for b in batches {
                if let Some(err) = b.fatal {
                    return Err(err.into());
                }
                skipped_non_exec += b.non_exec;
                skipped_errors += b.skipped_err;
                matched.extend(b.hits);
            }
        }
        for (path, len) in matched {
            total_bytes = total_bytes.saturating_add(len);
            files.push(path);
        }
    }

    files.sort();
    Ok(WalkedFiles {
        files,
        total_bytes,
        skipped_errors,
        skipped_oversized,
        skipped_non_exec,
    })
}

fn merge_exit_code(a: u8, b: u8) -> u8 {
    let rank = |code: u8| match code {
        EXIT_MALICIOUS => 3,
        EXIT_INCONCLUSIVE => 2,
        EXIT_DEGRADED => 1,
        _ => 0,
    };
    if rank(b) > rank(a) {
        b
    } else {
        a
    }
}

/// Loads the model bundle for `scan --model-dir`: integrity always, the
/// Ed25519 signature when a trust store is available. An unproven
/// signature degrades to audit-only instead of failing the scan.
///
/// # Errors
///
/// Returns [`CliError::Model`] when the directory exists but is not a
/// verifiable bundle.
pub fn load_model_bundle(
    models_dir: Option<&Path>,
    trust_store: Option<&Path>,
) -> Result<Option<komainu_av_ml::Bundle>, CliError> {
    let Some(dir) = models_dir else {
        return Ok(None);
    };
    if !dir.exists() {
        return Err(CliError::Model(format!(
            "model directory {} does not exist",
            dir.display()
        )));
    }
    let ring = match trust_store {
        Some(path) => komainu_av_ml::KeyRing::from_file(path)
            .map_err(|err| CliError::Model(format!("trust store {}: {err}", path.display())))?,
        None => komainu_av_ml::KeyRing::new(),
    };
    match komainu_av_ml::Bundle::verify_signed(dir, &ring) {
        Ok(bundle) => Ok(Some(bundle)),
        Err(komainu_av_ml::BundleError::Signing(_detail)) => komainu_av_ml::Bundle::verify(dir)
            .map(Some)
            .map_err(|err| CliError::Model(err.to_string())),
        Err(err) => Err(CliError::Model(err.to_string())),
    }
}

/// Default reference store: `storage.references_dir/references.db` from the
/// config, falling back to the built-in default (the daemon reads the same
/// file read-only).
fn default_store_path() -> PathBuf {
    KomainuAvConfig::load(Path::new(komainu_av_proto::client::DEFAULT_CONFIG_PATH))
        .map(|config| config.storage.references_dir)
        .unwrap_or_else(|_| PathBuf::from("/var/lib/komainu-av/references"))
        .join("references.db")
}

/// Resolves the reference store for `komainu-av scan`: explicit `--store` wins;
/// otherwise, when no ad-hoc `--manifest` was given, uses the host's installed
/// `references.db` when present, failing explicitly on `PermissionDenied`
/// instead of silently scanning against an empty store (spec §11).
fn resolve_default_store(
    manifests: &[PathBuf],
    explicit: Option<&Path>,
) -> Result<Option<PathBuf>, CliError> {
    if let Some(path) = explicit {
        return Ok(Some(path.to_path_buf()));
    }
    if !manifests.is_empty() {
        return Ok(None);
    }
    let candidate = default_store_path();
    match std::fs::File::open(&candidate) {
        Ok(_) => Ok(Some(candidate)),
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(err) if err.kind() == std::io::ErrorKind::PermissionDenied => Err(CliError::Store(
            format!(
                "cannot read installed reference store {} ({err}); run with sudo, add your user to group 'komainu-av', or pass --store/--manifest",
                candidate.display()
            ),
        )),
        Err(_) => Ok(None),
    }
}

/// Resolves the model bundle directory for `komainu-av scan`: explicit
/// `--model-dir` wins; otherwise, when no ad-hoc `--manifest` was given, uses
/// the host's installed models directory when present, failing explicitly on
/// `PermissionDenied` instead of silently disabling the model.
fn resolve_default_model_dir(
    manifests: &[PathBuf],
    explicit: Option<&Path>,
) -> Result<Option<PathBuf>, CliError> {
    if let Some(path) = explicit {
        return Ok(Some(path.to_path_buf()));
    }
    if !manifests.is_empty() {
        return Ok(None);
    }
    let candidate = default_models_dir();
    let manifest = candidate.join(komainu_av_ml::MANIFEST_FILE);
    match std::fs::File::open(&manifest) {
        Ok(_) => Ok(Some(candidate)),
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(err) if err.kind() == std::io::ErrorKind::PermissionDenied => Err(CliError::Model(
            format!(
                "cannot read installed model bundle {} ({err}); run with sudo, add your user to group 'komainu-av', or pass --model-dir",
                candidate.display()
            ),
        )),
        Err(_) => Ok(None),
    }
}

fn write_scan_log_line<W: std::io::Write>(
    writer: &mut W,
    path: &Path,
    digest: &komainu_av_digest::Digest,
    verdict: &ScanVerdict,
) -> Result<(), CliError> {
    let record = serde_json::json!({
        "path": path.display().to_string(),
        "ssdeep": digest.to_string(),
        "verdict": verdict,
    });
    serde_json::to_writer(&mut *writer, &record)
        .map_err(|err| CliError::Io(std::io::Error::other(err.to_string())))?;
    writer.write_all(b"\n")?;
    Ok(())
}

fn emit_json<W: fmt::Write>(out: &mut W, value: &serde_json::Value) -> Result<(), CliError> {
    let encoded = serde_json::to_string(value)
        .map_err(|err| CliError::Io(std::io::Error::other(err.to_string())))?;
    writeln!(out, "{encoded}").map_err(write_failed)
}

/// `komainu-av store import`: each manifest becomes one atomic epoch.
fn store_import<W: fmt::Write>(
    out: &mut W,
    manifests: &[PathBuf],
    store: &Option<PathBuf>,
    json: bool,
) -> Result<u8, CliError> {
    let path = store.clone().unwrap_or_else(default_store_path);
    // Validate every manifest before touching the store.
    let mut parsed = Vec::with_capacity(manifests.len());
    for manifest_path in manifests {
        let raw = std::fs::read_to_string(manifest_path)?;
        let manifest =
            ReferenceManifest::from_json_str(&raw).map_err(|err| CliError::Manifest {
                path: manifest_path.clone(),
                message: err.to_string(),
            })?;
        parsed.push((manifest_path, manifest));
    }
    let mut db = ReferenceStore::open(&path).map_err(|err| CliError::Store(err.to_string()))?;
    let mut imported = Vec::new();
    for (manifest_path, manifest) in &parsed {
        let epoch = db
            .import_manifest(manifest)
            .map_err(|err| CliError::Store(err.to_string()))?;
        imported.push(serde_json::json!({
            "manifest": manifest_path.display().to_string(),
            "source": manifest.source,
            "references": manifest.references.len(),
            "epoch": epoch,
        }));
        if !json {
            writeln!(
                out,
                "imported {} references from {} (source {}) as epoch {epoch}",
                manifest.references.len(),
                manifest_path.display(),
                manifest.source
            )
            .map_err(write_failed)?;
        }
    }
    let index = ensure_index_base(&db, &path);
    if json {
        emit_json(
            out,
            &serde_json::json!({"store": path.display().to_string(), "imports": imported,
                "index": index}),
        )?;
    } else {
        writeln!(out, "store: {}", path.display()).map_err(write_failed)?;
        writeln!(
            out,
            "index base: {}",
            index["status"].as_str().unwrap_or("?")
        )
        .map_err(write_failed)?;
    }
    Ok(EXIT_CLEAN)
}

/// Changes since the base epoch above which an import rebuilds the base
/// right away instead of waiting for the nightly timer (a full manifest
/// imported again, a large backfill).
const INDEX_DELTA_REBUILD: usize = 100_000;

/// After an import: builds the index base next to the store when it is
/// missing, does not belong to the store, or lags too far behind. Without
/// a base a worker builds the whole index in memory, which does not fit
/// its memory ceiling on a full store. A failure is reported, the import
/// itself stands.
fn ensure_index_base(db: &ReferenceStore, store_path: &Path) -> serde_json::Value {
    let base_path = komainu_av_ml::base_path_for_store(store_path);
    let reason = match db.current_epoch() {
        Err(err) => return serde_json::json!({"status": format!("not checked: {err}")}),
        Ok(epoch) => match komainu_av_ml::BaseIndex::open(&base_path) {
            Err(_) if !base_path.exists() => Some("missing".to_owned()),
            Err(err) => Some(err.to_string()),
            Ok(base) => match komainu_av_ml::check_base_for_store(
                db,
                &base,
                epoch,
                komainu_av_ml::DEFAULT_GAPPED_MAX_DF,
            ) {
                Err(reason) => Some(reason),
                Ok(()) => {
                    let delta = db
                        .changes_since(base.header().epoch, Some(epoch))
                        .map(|c| c.changes.len())
                        .unwrap_or(usize::MAX);
                    (delta > INDEX_DELTA_REBUILD).then(|| format!("{delta} changes since the base"))
                }
            },
        },
    };
    let Some(reason) = reason else {
        return serde_json::json!({"status": "kept", "index": base_path.display().to_string()});
    };
    let started = std::time::Instant::now();
    match komainu_av_ml::build_base_from_store(
        db,
        None,
        &base_path,
        komainu_av_ml::DEFAULT_GAPPED_MAX_DF,
        Some(store_path),
    ) {
        Ok(header) => serde_json::json!({
            "status": format!("built ({reason})"),
            "index": base_path.display().to_string(),
            "epoch": header.epoch,
            "build_seconds": started.elapsed().as_secs_f64(),
        }),
        Err(err) => serde_json::json!({
            "status": format!("build failed ({reason}): {err}"),
            "index": base_path.display().to_string(),
        }),
    }
}

/// `komainu-av store revoke`: revoke the listed references in one epoch.
fn store_revoke<W: fmt::Write>(
    out: &mut W,
    ids_file: &Path,
    reason: &str,
    store: &Option<PathBuf>,
    json: bool,
) -> Result<u8, CliError> {
    let path = store.clone().unwrap_or_else(default_store_path);
    if !path.exists() {
        return Err(CliError::Store(format!(
            "{} does not exist",
            path.display()
        )));
    }
    let ids: Vec<String> = std::fs::read_to_string(ids_file)?
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty() && !l.starts_with('#'))
        .map(str::to_owned)
        .collect();
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_secs() as i64);
    let mut db = ReferenceStore::open(&path).map_err(|err| CliError::Store(err.to_string()))?;
    let summary = db
        .revoke_many(&ids, now, reason)
        .map_err(|err| CliError::Store(err.to_string()))?;
    if json {
        emit_json(
            out,
            &serde_json::json!({"store": path.display().to_string(), "epoch": summary.epoch,
                "revoked": summary.revoked, "skipped": summary.skipped, "reason": reason}),
        )?;
    } else {
        writeln!(
            out,
            "revoked {} references ({} skipped: unknown or already revoked), epoch {}",
            summary.revoked, summary.skipped, summary.epoch
        )
        .map_err(write_failed)?;
    }
    Ok(EXIT_CLEAN)
}

/// `komainu-av store info`: current epoch and active reference counts.
fn store_info<W: fmt::Write>(
    out: &mut W,
    store: &Option<PathBuf>,
    json: bool,
) -> Result<u8, CliError> {
    let path = store.clone().unwrap_or_else(default_store_path);
    if !path.exists() {
        return Err(CliError::Store(format!(
            "{} does not exist",
            path.display()
        )));
    }
    let db =
        ReferenceStore::open_read_only(&path).map_err(|err| CliError::Store(err.to_string()))?;
    let snapshot = db
        .snapshot(None)
        .map_err(|err| CliError::Store(err.to_string()))?;
    let mut counts: std::collections::BTreeMap<&str, usize> = std::collections::BTreeMap::new();
    for record in &snapshot.records {
        *counts.entry(record.label.as_str()).or_default() += 1;
    }
    if json {
        emit_json(
            out,
            &serde_json::json!({"store": path.display().to_string(), "epoch": snapshot.epoch,
                "active_references": snapshot.records.len(), "by_label": counts}),
        )?;
    } else {
        writeln!(out, "store: {}", path.display()).map_err(write_failed)?;
        writeln!(out, "epoch: {}", snapshot.epoch).map_err(write_failed)?;
        writeln!(out, "active references: {}", snapshot.records.len()).map_err(write_failed)?;
        for (label, n) in &counts {
            writeln!(out, "  {label}: {n}").map_err(write_failed)?;
        }
    }
    Ok(EXIT_CLEAN)
}

/// `komainu-av index build|info|verify`: the memory-mapped index base next to
/// the store (`references.idx`). Workers map it and build only the changes
/// since its epoch; `build` runs outside the sandboxed worker (timer unit
/// or by hand) and replaces the file atomically.
fn index_command<W: fmt::Write>(
    out: &mut W,
    action: IndexAction,
    store: &Option<PathBuf>,
    index: &Option<PathBuf>,
    json: bool,
) -> Result<u8, CliError> {
    let store_path = store.clone().unwrap_or_else(default_store_path);
    let index_path = index
        .clone()
        .unwrap_or_else(|| komainu_av_ml::base_path_for_store(&store_path));
    let open_store = || {
        if !store_path.exists() {
            return Err(CliError::Store(format!(
                "{} does not exist",
                store_path.display()
            )));
        }
        ReferenceStore::open_read_only(&store_path).map_err(|err| CliError::Store(err.to_string()))
    };
    let header_json = |h: &komainu_av_ml::BaseHeader, bytes: usize| {
        serde_json::json!({
            "index": index_path.display().to_string(),
            "epoch": h.epoch,
            "slots": h.slot_count,
            "live_references": h.live_count,
            "malicious": h.n_malicious,
            "gapped_max_df": h.gapped_max_df,
            "distinct_7grams": h.distinct_seven,
            "history_rows": h.history_rows,
            "history_max_seq": h.history_max_seq,
            "checksum": h.checksum_hex(),
            "bytes": bytes,
        })
    };
    match action {
        IndexAction::Build => {
            let db = open_store()?;
            let started = std::time::Instant::now();
            let header = komainu_av_ml::build_base_from_store(
                &db,
                None,
                &index_path,
                komainu_av_ml::DEFAULT_GAPPED_MAX_DF,
                Some(&store_path),
            )
            .map_err(CliError::Store)?;
            let base = komainu_av_ml::BaseIndex::open(&index_path)
                .map_err(|err| CliError::Store(err.to_string()))?;
            base.verify()
                .map_err(|err| CliError::Store(err.to_string()))?;
            let secs = started.elapsed().as_secs_f64();
            if json {
                let mut v = header_json(&header, base.mapped_bytes());
                v["build_seconds"] = serde_json::json!(secs);
                emit_json(out, &v)?;
            } else {
                writeln!(
                    out,
                    "index base {}: epoch {}, {} live references ({} slots), {:.1} MiB, {secs:.1} s",
                    index_path.display(),
                    header.epoch,
                    header.live_count,
                    header.slot_count,
                    base.mapped_bytes() as f64 / (1024.0 * 1024.0)
                )
                .map_err(write_failed)?;
            }
            Ok(EXIT_CLEAN)
        }
        IndexAction::Info | IndexAction::Verify => {
            let base = komainu_av_ml::BaseIndex::open(&index_path)
                .map_err(|err| CliError::Store(err.to_string()))?;
            let header = *base.header();
            if action == IndexAction::Verify {
                base.verify()
                    .map_err(|err| CliError::Store(err.to_string()))?;
                if json {
                    let mut v = header_json(&header, base.mapped_bytes());
                    v["checksum_ok"] = serde_json::json!(true);
                    emit_json(out, &v)?;
                } else {
                    writeln!(out, "index base {}: checksum ok", index_path.display())
                        .map_err(write_failed)?;
                }
                return Ok(EXIT_CLEAN);
            }
            // Whether the base serves the store, and the delta size.
            let (store_epoch, usable, delta) = match open_store() {
                Ok(db) => {
                    let epoch = db
                        .current_epoch()
                        .map_err(|err| CliError::Store(err.to_string()))?;
                    let usable = komainu_av_ml::check_base_for_store(
                        &db,
                        &base,
                        epoch,
                        komainu_av_ml::DEFAULT_GAPPED_MAX_DF,
                    );
                    let delta = match &usable {
                        Ok(()) => db
                            .changes_since(header.epoch, Some(epoch))
                            .map(|c| c.changes.len())
                            .ok(),
                        Err(_) => None,
                    };
                    (Some(epoch), usable, delta)
                }
                Err(err) => (None, Err(err.to_string()), None),
            };
            if json {
                let mut v = header_json(&header, base.mapped_bytes());
                v["store_epoch"] = serde_json::json!(store_epoch);
                v["usable"] = serde_json::json!(usable.is_ok());
                v["reason"] = serde_json::json!(usable.as_ref().err());
                v["delta_changes"] = serde_json::json!(delta);
                emit_json(out, &v)?;
            } else {
                writeln!(out, "index base: {}", index_path.display()).map_err(write_failed)?;
                writeln!(out, "epoch: {}", header.epoch).map_err(write_failed)?;
                writeln!(
                    out,
                    "live references: {} ({} malicious, {} slots)",
                    header.live_count, header.n_malicious, header.slot_count
                )
                .map_err(write_failed)?;
                writeln!(
                    out,
                    "size: {:.1} MiB, checksum {}",
                    base.mapped_bytes() as f64 / (1024.0 * 1024.0),
                    header.checksum_hex()
                )
                .map_err(write_failed)?;
                match (&usable, store_epoch, delta) {
                    (Ok(()), Some(epoch), Some(n)) => writeln!(
                        out,
                        "store epoch {epoch}: usable, {n} changes since the base"
                    ),
                    (Err(reason), _, _) => writeln!(out, "not usable: {reason}"),
                    _ => writeln!(out, "usable"),
                }
                .map_err(write_failed)?;
            }
            Ok(EXIT_CLEAN)
        }
    }
}

/// Default models directory: config value, falling back to the built-in
/// default when no config file exists.
fn default_models_dir() -> PathBuf {
    KomainuAvConfig::load(Path::new(komainu_av_proto::client::DEFAULT_CONFIG_PATH))
        .map(|config| config.storage.models_dir)
        .unwrap_or_else(|_| PathBuf::from("/var/lib/komainu-av/models"))
}

/// `komainu-av model info`: verified view of the installed bundle (spec §3,
/// §8). The bundle directory is the source of truth; a reachable daemon
/// adds its live model line.
fn model_info<W: fmt::Write>(
    out: &mut W,
    json: bool,
    models_dir: &Option<PathBuf>,
    trust_store: &Option<PathBuf>,
    socket: &Option<PathBuf>,
) -> Result<u8, CliError> {
    let dir = models_dir.clone().unwrap_or_else(default_models_dir);
    if !dir.exists() {
        return Err(CliError::Model(format!(
            "no model bundle in {} (install one with: komainu-av model install BUNDLE_DIR)",
            dir.display()
        )));
    }
    let bundle = load_model_bundle(Some(&dir), trust_store.as_deref())?.ok_or_else(|| {
        CliError::Model(format!(
            "no model bundle in {} (install one with: komainu-av model install BUNDLE_DIR)",
            dir.display()
        ))
    })?;
    let manifest = &bundle.manifest;
    let signature = match &bundle.signature_status {
        komainu_av_ml::SignatureStatus::Verified { key_id } => {
            format!("verified (key {key_id})")
        }
        other => other.to_string(),
    };
    let daemon_line = match daemon_query(socket, ClientRequest::Status) {
        Ok(DaemonResponse::Status(status)) => {
            format!(
                "model {} / reference epoch {}",
                status.model_digest, status.reference_epoch
            )
        }
        _ => "unreachable".to_owned(),
    };
    if json {
        let encoded = serde_json::to_string(&serde_json::json!({
            "schema_version": 1,
            "source": "bundle-dir",
            "models_dir": dir,
            "model_id": manifest.model_id,
            "model_digest": manifest.model_digest,
            "identity_digest": bundle.identity_digest(),
            "store_model": store_model_line(&bundle),
            "shadow_model": shadow_model_line(&bundle),
            "feature_schema": manifest.feature_schema,
            "effective_mode": bundle.effective_mode().to_string(),
            "calibrated": manifest.policy.calibrated,
            "enforce_allowed": manifest.policy.enforce_allowed,
            "audit_only": manifest.policy.audit_only,
            "signature_status": bundle.signature_status.as_str(),
            "signature_key_id": manifest.signature.key_id,
            "daemon": daemon_line,
        }))
        .map_err(|err| CliError::Io(std::io::Error::other(err.to_string())))?;
        writeln!(out, "{encoded}").map_err(write_failed)?;
    } else {
        writeln!(out, "model_id:        {}", manifest.model_id).map_err(write_failed)?;
        writeln!(out, "model_digest:    {}", manifest.model_digest).map_err(write_failed)?;
        writeln!(out, "identity:        {}", bundle.identity_digest()).map_err(write_failed)?;
        writeln!(out, "store_model:     {}", store_model_line(&bundle)).map_err(write_failed)?;
        writeln!(out, "shadow_model:    {}", shadow_model_line(&bundle)).map_err(write_failed)?;
        writeln!(out, "feature_schema:  {}", manifest.feature_schema).map_err(write_failed)?;
        writeln!(out, "effective_mode:  {}", bundle.effective_mode()).map_err(write_failed)?;
        writeln!(out, "calibrated:      {}", manifest.policy.calibrated).map_err(write_failed)?;
        writeln!(out, "enforce_allowed: {}", manifest.policy.enforce_allowed)
            .map_err(write_failed)?;
        writeln!(out, "audit_only:      {}", manifest.policy.audit_only).map_err(write_failed)?;
        writeln!(out, "signature:       {signature}").map_err(write_failed)?;
        writeln!(out, "models_dir:      {}", dir.display()).map_err(write_failed)?;
        writeln!(out, "daemon:          {daemon_line}").map_err(write_failed)?;
    }
    Ok(EXIT_CLEAN)
}

/// One-line description of the bundle's store meta model: its file digest
/// and decision threshold, or `none`.
fn store_model_line(bundle: &komainu_av_ml::Bundle) -> String {
    let meta = bundle.manifest.layers.store_meta.as_ref();
    match (bundle.store_model.as_ref(), meta) {
        (Some(_), Some(meta)) => format!(
            "{} (threshold {})",
            meta.get("sha256")
                .and_then(serde_json::Value::as_str)
                .unwrap_or("?"),
            bundle
                .manifest
                .policy
                .thresholds
                .get("store_high_conf")
                .and_then(serde_json::Value::as_f64)
                .map_or_else(|| "unset: Layer C rule".to_owned(), |t| format!("{t:.4}"))
        ),
        _ => "none".to_owned(),
    }
}

/// One-line description of the audit-only veto (shadow) model, if any.
fn shadow_model_line(bundle: &komainu_av_ml::Bundle) -> String {
    bundle.veto_model.as_ref().map_or_else(
        || "none".to_owned(),
        |veto| {
            format!(
                "{} (audit only, threshold logit {:.4}, alpha {})",
                veto.model_id(),
                veto.threshold_logit(),
                veto.alpha()
            )
        },
    )
}

/// `komainu-av model install BUNDLE_DIR` (spec §8): verify the source
/// strictly, reject executables and extra files, then swap it into the
/// models directory atomically with read-only permissions. Nothing is
/// ever executed and no IPC path is involved.
fn model_install<W: fmt::Write>(
    out: &mut W,
    bundle_dir: &Path,
    models_dir: &Option<PathBuf>,
    trust_store: &Option<PathBuf>,
    pubkey: &Option<PathBuf>,
    allow_unsigned: bool,
    json: bool,
) -> Result<u8, CliError> {
    use std::os::unix::fs::PermissionsExt;

    let target = models_dir.clone().unwrap_or_else(default_models_dir);

    // 1. Integrity of the source (digest pins, schema, payload parse).
    let bundle = komainu_av_ml::Bundle::verify(bundle_dir)
        .map_err(|err| CliError::Model(format!("{}: {err}", bundle_dir.display())))?;
    if !bundle.manifest.signature.is_signed() && !allow_unsigned {
        return Err(CliError::Model(
            "bundle is unsigned (development artifact); pass --allow-unsigned to install it audit-only"
                .to_owned(),
        ));
    }

    // 2. Signature: signed bundles must verify, unsigned dev bundles are
    //    an explicit operator decision above.
    let installed = if bundle.manifest.signature.is_signed() {
        let ring = match (pubkey, trust_store) {
            (Some(path), _) => komainu_av_ml::KeyRing::from_file(path)
                .map_err(|err| CliError::Model(format!("pubkey {}: {err}", path.display())))?,
            (None, Some(path)) => komainu_av_ml::KeyRing::from_file(path)
                .map_err(|err| CliError::Model(format!("trust store {}: {err}", path.display())))?,
            (None, None) => komainu_av_ml::KeyRing::new(),
        };
        komainu_av_ml::Bundle::verify_signed(bundle_dir, &ring)
            .map_err(|err| CliError::Model(format!("signature check failed: {err}")))?
    } else {
        bundle
    };

    // 3. Strict file set: exactly the manifest and the payload it names,
    //    regular files, no execute bits (spec §8).
    let payload_name = installed.manifest.payload.path.clone();
    let mut allowed = vec![
        komainu_av_ml::MANIFEST_FILE.to_owned(),
        payload_name.clone(),
    ];
    if let Some(store_file) = installed.store_model_file() {
        allowed.push(store_file.to_owned());
    }
    if let Some(veto_file) = installed.veto_model_file() {
        allowed.push(veto_file.to_owned());
    }
    let to_copy = allowed.clone();
    for entry in std::fs::read_dir(bundle_dir)? {
        let entry = entry?;
        let name = entry.file_name().to_string_lossy().to_string();
        let meta = std::fs::symlink_metadata(entry.path())?;
        if !meta.file_type().is_file() {
            return Err(CliError::Model(format!(
                "bundle contains non-regular entry {name:?}"
            )));
        }
        if meta.permissions().mode() & 0o111 != 0 {
            return Err(CliError::Model(format!(
                "bundle file {name:?} is executable (mode {:o}); refusing to install",
                meta.permissions().mode() & 0o777
            )));
        }
        if !allowed.contains(&name) {
            return Err(CliError::Model(format!(
                "bundle contains unexpected file {name:?}; only {to_copy:?} are allowed"
            )));
        }
        allowed.retain(|allowed_name| allowed_name != &name);
    }
    if !allowed.is_empty() {
        return Err(CliError::Model(format!(
            "bundle is missing required file(s) {allowed:?}"
        )));
    }

    // 4. Atomic install: stage next to the target, fsync, swap by rename.
    let parent = target
        .parent()
        .ok_or_else(|| CliError::Model(format!("invalid models dir {}", target.display())))?
        .to_owned();
    std::fs::create_dir_all(&parent)?;
    let staging = parent.join(format!(
        ".{}.staging-{}",
        target
            .file_name()
            .and_then(|name| name.to_str())
            .unwrap_or("models"),
        std::process::id()
    ));
    if staging.exists() {
        std::fs::remove_dir_all(&staging)?;
    }
    std::fs::create_dir(&staging)?;
    for name in &to_copy {
        let mut source = std::fs::File::open(bundle_dir.join(name))?;
        let mut sink = std::fs::File::create(staging.join(name))?;
        std::io::copy(&mut source, &mut sink)?;
        sink.sync_all()?;
        drop(sink);
        std::fs::set_permissions(staging.join(name), std::fs::Permissions::from_mode(0o444))?;
    }
    std::fs::set_permissions(&staging, std::fs::Permissions::from_mode(0o555))?;

    let backup = if target.exists() {
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|since| since.as_millis())
            .unwrap_or(0);
        let backup = parent.join(format!(
            "{}.prev-{stamp}",
            target
                .file_name()
                .and_then(|name| name.to_str())
                .unwrap_or("models")
        ));
        std::fs::rename(&target, &backup)?;
        Some(backup)
    } else {
        None
    };
    if let Err(err) = std::fs::rename(&staging, &target) {
        if let Some(backup) = &backup {
            // Put the previous bundle back; leaving the operator without
            // a model is worse than a failed install.
            std::fs::rename(backup, &target).ok();
        }
        return Err(CliError::Io(err));
    }
    if let Some(backup) = backup {
        // The bundle was installed read-only (0o555); make the backup
        // writable by its owner before deleting it.
        let mut mode = std::fs::metadata(&backup)?.permissions();
        mode.set_mode(0o755);
        std::fs::set_permissions(&backup, mode).ok();
        std::fs::remove_dir_all(&backup).ok();
    }

    let signature = match &installed.signature_status {
        komainu_av_ml::SignatureStatus::Verified { key_id } => {
            format!("verified (key {key_id})")
        }
        other => other.to_string(),
    };
    if json {
        let encoded = serde_json::to_string(&serde_json::json!({
            "schema_version": 1,
            "installed": true,
            "models_dir": target,
            "model_id": installed.manifest.model_id,
            "model_digest": installed.manifest.model_digest,
            "identity_digest": installed.identity_digest(),
            "store_model": store_model_line(&installed),
            "shadow_model": shadow_model_line(&installed),
            "effective_mode": installed.effective_mode().to_string(),
            "signature_status": installed.signature_status.as_str(),
        }))
        .map_err(|err| CliError::Io(std::io::Error::other(err.to_string())))?;
        writeln!(out, "{encoded}").map_err(write_failed)?;
    } else {
        writeln!(out, "installed:       {}", target.display()).map_err(write_failed)?;
        writeln!(out, "model_id:        {}", installed.manifest.model_id).map_err(write_failed)?;
        writeln!(out, "model_digest:    {}", installed.manifest.model_digest)
            .map_err(write_failed)?;
        writeln!(out, "store_model:     {}", store_model_line(&installed)).map_err(write_failed)?;
        writeln!(out, "shadow_model:    {}", shadow_model_line(&installed))
            .map_err(write_failed)?;
        writeln!(out, "effective_mode:  {}", installed.effective_mode()).map_err(write_failed)?;
        writeln!(out, "signature:       {signature}").map_err(write_failed)?;
    }
    Ok(EXIT_CLEAN)
}

fn merge_reasons(
    classification: Vec<komainu_av_core::ReasonCode>,
    policy: &[komainu_av_core::ReasonCode],
) -> Vec<komainu_av_core::ReasonCode> {
    let mut merged = classification;
    for code in policy {
        if !merged.contains(code) {
            merged.push(*code);
        }
    }
    merged
}

struct LoadedSnapshot {
    epoch: u64,
    records: Vec<ReferenceRecord>,
}

/// References of an on-demand scan: loaded into memory, or a mapped index
/// base plus the store changes since its epoch.
enum LocalRecords {
    Memory(Vec<ReferenceRecord>),
    Layered(komainu_av_ml::LayeredRecords),
}

impl LocalRecords {
    fn source(&self) -> &dyn komainu_av_ml::ReferenceSource {
        match self {
            Self::Memory(records) => records,
            Self::Layered(records) => records,
        }
    }
}

/// Index, records and evidence of an on-demand scan.
struct LocalView {
    epoch: u64,
    model_digest: String,
    index: ReferenceIndex,
    evidence: Option<komainu_av_ml::store_model::StoreEvidence>,
    records: LocalRecords,
}

/// The layered view of `store_path` when `references.idx` next to it
/// serves the store; `None` (in-memory build) otherwise.
fn layered_view(
    store_path: &Path,
    params: &RetrievalParams,
    with_evidence: bool,
) -> Option<LocalView> {
    let base_path = komainu_av_ml::base_path_for_store(store_path);
    if !base_path.exists() {
        return None;
    }
    let store = ReferenceStore::open_read_only(store_path).ok()?;
    let epoch = store.current_epoch().ok()?;
    let base = komainu_av_ml::BaseIndex::open(&base_path).ok()?;
    if let Err(reason) = komainu_av_ml::check_base_for_store(
        &store,
        &base,
        epoch,
        komainu_av_ml::DEFAULT_GAPPED_MAX_DF,
    ) {
        eprintln!(
            "komainu-av: index base {} not used: {reason}",
            base_path.display()
        );
        return None;
    }
    let changes = store.changes_since(base.header().epoch, Some(epoch)).ok()?;
    let layered = komainu_av_ml::LayeredSnapshot::build(
        std::sync::Arc::new(base),
        &changes,
        params,
        with_evidence,
    )
    .ok()?;
    Some(LocalView {
        epoch: layered.epoch,
        model_digest: layered.model_digest,
        index: layered.index,
        evidence: layered.evidence,
        records: LocalRecords::Layered(layered.records),
    })
}

fn load_snapshot(
    manifests: &[PathBuf],
    store_path: Option<&Path>,
) -> Result<LoadedSnapshot, CliError> {
    let mut combined: Vec<ReferenceRecord> = Vec::new();
    let mut epoch = 0u64;

    if let Some(store_path) = store_path {
        let store =
            ReferenceStore::open(store_path).map_err(|err| CliError::Store(err.to_string()))?;
        let snapshot: ReferenceSnapshot = store
            .snapshot(None)
            .map_err(|err| CliError::Store(err.to_string()))?;
        epoch = epoch.max(snapshot.epoch);
        combined.extend(snapshot.records);
    }
    for manifest_path in manifests {
        let raw = std::fs::read_to_string(manifest_path)?;
        let manifest =
            ReferenceManifest::from_json_str(&raw).map_err(|err| CliError::Manifest {
                path: manifest_path.clone(),
                message: err.to_string(),
            })?;
        let mut store =
            ReferenceStore::open_in_memory().map_err(|err| CliError::Store(err.to_string()))?;
        let imported = store
            .import_manifest(&manifest)
            .map_err(|err| CliError::Store(err.to_string()))?;
        let snapshot = store
            .snapshot(None)
            .map_err(|err| CliError::Store(err.to_string()))?;
        epoch = epoch.max(imported.max(snapshot.epoch));
        combined.extend(snapshot.records);
    }

    Ok(LoadedSnapshot {
        epoch,
        records: combined,
    })
}

fn next_request_id() -> String {
    static REQUEST_SEQ: AtomicU64 = AtomicU64::new(1);
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis())
        .unwrap_or(0);
    let seq = REQUEST_SEQ.fetch_add(1, Ordering::Relaxed);
    format!("scan-{now}-{}-{seq}", std::process::id())
}

fn render_text<W: fmt::Write>(
    out: &mut W,
    file_digest: &komainu_av_digest::Digest,
    verdict: &ScanVerdict,
) -> Result<(), std::fmt::Error> {
    writeln!(out, "ssdeep: {file_digest}")?;
    writeln!(
        out,
        "decision: {} (action: {})",
        verdict.decision, verdict.policy_action
    )?;
    writeln!(
        out,
        "reasons: {}",
        verdict
            .reason_codes
            .iter()
            .map(|code| code.as_str())
            .collect::<Vec<_>>()
            .join(", ")
    )?;
    writeln!(
        out,
        "reference epoch: {}, neighbors: {}",
        verdict.reference_epoch,
        verdict.neighbors.len()
    )?;
    for neighbor in verdict.neighbors.iter().take(5) {
        writeln!(
            out,
            "  {} {} {} {:.2}",
            neighbor.reference_id,
            neighbor.family_or_project,
            label_str(neighbor.label),
            neighbor.similarity.get() * 100.0
        )?;
    }
    Ok(())
}

fn label_str(label: ReferenceLabel) -> &'static str {
    label.as_str()
}

/// Policy action helper for tests and downstream users.
pub fn action_allows(action: PolicyAction) -> bool {
    action.allows_execution()
}

/// Parses a `systemd EnvironmentFile`-style `.env` file (`KEY=VALUE`,
/// optional `export `, `#` comments, optional matching single/double quotes).
fn parse_env_file(raw: &str) -> Vec<(String, String)> {
    let mut pairs = Vec::new();
    for line in raw.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let body = trimmed.strip_prefix("export ").unwrap_or(trimmed).trim();
        let Some((k, v)) = body.split_once('=') else {
            continue;
        };
        let key = k.trim();
        if key.is_empty() {
            continue;
        }
        let val_trimmed = v.trim();
        let val = if (val_trimmed.starts_with('"')
            && val_trimmed.ends_with('"')
            && val_trimmed.len() >= 2)
            || (val_trimmed.starts_with('\'')
                && val_trimmed.ends_with('\'')
                && val_trimmed.len() >= 2)
        {
            &val_trimmed[1..val_trimmed.len() - 1]
        } else {
            val_trimmed
        };
        pairs.push((key.to_owned(), val.to_owned()));
    }
    pairs
}

fn read_sync_state(path: &Path) -> Option<serde_json::Value> {
    let raw = std::fs::read_to_string(path).ok()?;
    serde_json::from_str(&raw).ok()
}

fn render_sync_state_lines<W: fmt::Write>(out: &mut W, state: &serde_json::Value) -> fmt::Result {
    if let Some(epoch) = state.get("store_snapshot_epoch").and_then(|v| v.as_i64()) {
        let seq = state
            .get("store_delta_seq")
            .and_then(|v| v.as_i64())
            .unwrap_or(0);
        let synced = state
            .get("store_synced_utc")
            .and_then(|v| v.as_str())
            .unwrap_or("-");
        writeln!(
            out,
            "store_sync: snapshot epoch {epoch}, delta_seq {seq} (synced {synced})"
        )?;
    }
    if let Some(model_ver) = state.get("model_version").and_then(|v| v.as_str()) {
        let synced = state
            .get("model_synced_utc")
            .and_then(|v| v.as_str())
            .unwrap_or("-");
        writeln!(out, "model_sync: {model_ver} (synced {synced})")?;
    }
    Ok(())
}

/// Runs the installed `komainu-av-sync.py` agent to update the Reference Store
/// (database) and/or ML model bundle. Passes API credentials exclusively via
/// child process environment (never CLI args, never echoed to output).
fn run_update<W: fmt::Write>(
    out: &mut W,
    only: UpdateTarget,
    dry_run: bool,
    json: bool,
    sync_script: &Path,
    sync_config: &Path,
    env_file: &Path,
) -> Result<u8, CliError> {
    if !sync_script.exists() {
        return Err(CliError::Store(format!(
            "komainu-av-sync script not found at {}; use 'komainu-av update --check' for offline version info",
            sync_script.display()
        )));
    }
    let cfg_raw = std::fs::read_to_string(sync_config).map_err(|err| {
        if err.kind() == std::io::ErrorKind::PermissionDenied {
            CliError::Store(format!(
                "cannot read sync config {} ({err}); run 'sudo komainu-av update'",
                sync_config.display()
            ))
        } else {
            CliError::Store(format!(
                "cannot read sync config {}: {err}",
                sync_config.display()
            ))
        }
    })?;
    let cfg_json: serde_json::Value = serde_json::from_str(&cfg_raw).map_err(|err| {
        CliError::Store(format!(
            "invalid sync config {}: {err}",
            sync_config.display()
        ))
    })?;
    let api_key_env = cfg_json
        .get("api_key_env")
        .and_then(|v| v.as_str())
        .unwrap_or("KOMAINU_API_KEY");
    let state_path = cfg_json
        .get("state_file")
        .and_then(|v| v.as_str())
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(DEFAULT_SYNC_STATE));
    let config_has_inline_key = cfg_json
        .get("api_key")
        .and_then(|v| v.as_str())
        .is_some_and(|s| !s.is_empty());

    let mut extra_env: Vec<(String, String)> = Vec::new();
    let has_process_key = std::env::var(api_key_env)
        .ok()
        .is_some_and(|v| !v.is_empty());
    let mut env_file_err: Option<std::io::Error> = None;
    match std::fs::read_to_string(env_file) {
        Ok(raw) => {
            for (k, v) in parse_env_file(&raw) {
                if std::env::var_os(&k).is_none() {
                    extra_env.push((k, v));
                }
            }
        }
        Err(err) => {
            env_file_err = Some(err);
        }
    }
    let has_file_key = extra_env
        .iter()
        .any(|(k, v)| k == api_key_env && !v.is_empty());
    if !has_process_key && !has_file_key && !config_has_inline_key {
        return Err(match env_file_err {
            Some(err) if err.kind() == std::io::ErrorKind::PermissionDenied => CliError::Store(
                format!(
                    "cannot read {} ({err}); run 'sudo komainu-av update'",
                    env_file.display()
                ),
            ),
            Some(err) if err.kind() == std::io::ErrorKind::NotFound => CliError::Store(format!(
                "missing API key {api_key_env} and {} does not exist; create it (chmod 0600) with {api_key_env}=... or run 'komainu-av update --check'",
                env_file.display()
            )),
            Some(err) => CliError::Store(format!(
                "cannot read {} ({err}) and {api_key_env} is not set",
                env_file.display()
            )),
            None => CliError::Store(format!(
                "{api_key_env} is not set in {} or environment",
                env_file.display()
            )),
        });
    }

    let mut cmd = std::process::Command::new("python3");
    cmd.arg(sync_script)
        .arg("--config")
        .arg(sync_config)
        .arg("--only")
        .arg(only.as_str());
    if dry_run {
        cmd.arg("--dry-run");
    }
    for (k, v) in &extra_env {
        cmd.env(k, v);
    }

    let output = cmd.output().map_err(|err| {
        CliError::Store(format!(
            "failed to execute python3 {}: {err}",
            sync_script.display()
        ))
    })?;
    let stdout_str = String::from_utf8_lossy(&output.stdout);
    let stderr_str = String::from_utf8_lossy(&output.stderr);
    if !output.status.success() {
        let code = output.status.code().unwrap_or(-1);
        let detail = if !stderr_str.trim().is_empty() {
            stderr_str.trim()
        } else {
            stdout_str.trim()
        };
        return Err(CliError::Store(format!(
            "komainu-av-sync failed (rc={code}): {detail}"
        )));
    }

    let sync_state = read_sync_state(&state_path);
    let log_lines: Vec<&str> = stdout_str
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .collect();
    if json {
        let payload = serde_json::json!({
            "ok": true,
            "only": only.as_str(),
            "dry_run": dry_run,
            "sync_state": sync_state,
            "log": log_lines,
        });
        emit_json(out, &payload)?;
    } else {
        for line in &log_lines {
            writeln!(out, "{line}").map_err(write_failed)?;
        }
        if let Some(state) = sync_state.as_ref() {
            render_sync_state_lines(out, state).map_err(write_failed)?;
        }
    }
    Ok(EXIT_CLEAN)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn args(items: &[&str]) -> Vec<String> {
        items.iter().map(|s| (*s).to_owned()).collect()
    }

    #[test]
    fn parses_scan_command() {
        let cli = Cli::parse(args(&["scan", "/tmp/x", "--json"])).expect("parses");
        assert!(matches!(
            cli.command,
            Command::Scan { ref path, json: true, .. } if path == &PathBuf::from("/tmp/x")
        ));
    }

    #[test]
    fn parses_manifest_and_store_flags() {
        let cli = Cli::parse(args(&[
            "scan",
            "/tmp/x",
            "--manifest",
            "a.json",
            "--manifest",
            "b.json",
            "--store",
            "s.db",
        ]))
        .expect("parses");
        let (manifests, store) = match &cli.command {
            Command::Scan {
                manifests, store, ..
            } => (manifests.clone(), store.clone()),
            _ => panic!("scan command expected"),
        };
        assert_eq!(manifests.len(), 2);
        assert_eq!(store, Some(PathBuf::from("s.db")));
    }

    #[test]
    fn parses_full_disk_scan_flags() {
        let cli = Cli::parse(args(&[
            "scan",
            "/",
            "-x",
            "--exclude",
            "/var/lib/docker",
            "--exclude",
            ".git",
            "--continue-on-error",
            "--max-file-bytes",
            "67108864",
            "--alerts-only",
            "--json",
        ]))
        .expect("parses");
        match cli.command {
            Command::Scan {
                path,
                json,
                one_file_system,
                excludes,
                continue_on_error,
                max_file_bytes,
                alerts_only,
                ..
            } => {
                assert_eq!(path, PathBuf::from("/"));
                assert!(json);
                assert!(one_file_system);
                assert_eq!(
                    excludes,
                    vec![PathBuf::from("/var/lib/docker"), PathBuf::from(".git")]
                );
                assert!(continue_on_error);
                assert_eq!(max_file_bytes, Some(67_108_864));
                assert!(alerts_only);
            }
            _ => panic!("scan command expected"),
        }
        assert!(Cli::parse(args(&["scan", "/", "--max-file-bytes", "0"])).is_err());
        assert!(Cli::parse(args(&["scan", "/", "--max-file-bytes", "abc"])).is_err());
        assert!(Cli::parse(args(&["scan", "/", "--exclude"])).is_err());

        let always = Cli::parse(args(&["scan", "/", "--progress"])).expect("progress");
        assert!(matches!(
            always.command,
            Command::Scan {
                progress: ProgressMode::Always,
                ..
            }
        ));
        let never = Cli::parse(args(&["scan", "/", "--no-progress"])).expect("no-progress");
        assert!(matches!(
            never.command,
            Command::Scan {
                progress: ProgressMode::Never,
                ..
            }
        ));
        let verbose_log = Cli::parse(args(&[
            "scan",
            "/usr/bin",
            "-v",
            "-a",
            "--log-file",
            "/tmp/scan.jsonl",
        ]))
        .expect("verbose + all-files + log-file");
        assert!(matches!(
            verbose_log.command,
            Command::Scan {
                verbose: true,
                all_files: true,
                ref log_file,
                ..
            } if log_file == &Some(PathBuf::from("/tmp/scan.jsonl"))
        ));
        assert!(Cli::parse(args(&["scan", "/", "--log-file"])).is_err());
    }

    #[test]
    fn exclude_matches_prefix_and_component_without_false_prefix() {
        let excludes = vec![PathBuf::from("/var/lib/docker"), PathBuf::from(".git")];
        assert!(is_excluded(Path::new("/var/lib/docker"), &excludes));
        assert!(is_excluded(
            Path::new("/var/lib/docker/overlay2/x"),
            &excludes
        ));
        assert!(!is_excluded(Path::new("/var/lib/docker2/x"), &excludes));
        assert!(is_excluded(Path::new("/srv/repo/.git"), &excludes));
        assert!(!is_excluded(Path::new("/srv/repo/.gitignore"), &excludes));
    }

    #[test]
    fn rejects_unknown_command_and_missing_path() {
        assert!(Cli::parse(args(&["frobnicate"])).is_err());
        assert!(Cli::parse(args(&["scan"])).is_err());
        assert!(Cli::parse(args(&["scan", "p", "--wat"])).is_err());
        assert!(Cli::parse(args(&["scan", "p", "--manifest"])).is_err());
        assert!(Cli::parse(args(&[])).is_err());
    }

    #[test]
    fn exit_codes_follow_spec() {
        assert_eq!(exit_code_for(&Decision::BenignSimilar), 0);
        assert_eq!(exit_code_for(&Decision::KnownVariant), 10);
        assert_eq!(exit_code_for(&Decision::Unknown), 11);
        assert_eq!(exit_code_for(&Decision::Abstain), 11);
        assert_eq!(exit_code_for(&Decision::DirectSuspicious), 11);
    }

    #[test]
    fn parses_explain_command() {
        let cli = Cli::parse(args(&["explain", "ev_000042", "--json"])).expect("parses");
        assert!(matches!(
            cli.command,
            Command::Explain { ref event_id, json: true, .. } if event_id == "ev_000042"
        ));
    }

    #[test]
    fn parses_explain_with_audit_log_and_socket() {
        let cli = Cli::parse(args(&[
            "explain",
            "ev_000042",
            "--socket",
            "/tmp/s.sock",
            "--audit-log",
            "/tmp/audit.jsonl",
        ]))
        .expect("parses");
        assert!(matches!(
            cli.command,
            Command::Explain {
                ref event_id, ref socket, ref audit_log, ..
            } if event_id == "ev_000042"
                && socket == &Some(PathBuf::from("/tmp/s.sock"))
                && audit_log == &Some(PathBuf::from("/tmp/audit.jsonl"))
        ));
    }

    #[test]
    fn explain_rejects_missing_event_id() {
        assert!(Cli::parse(args(&["explain"])).is_err());
        assert!(Cli::parse(args(&["explain", "--json"])).is_err());
    }

    #[test]
    fn parses_quarantine_list_and_restore() {
        let cli = Cli::parse(args(&["quarantine", "list", "--json"])).expect("parses");
        assert!(matches!(
            cli.command,
            Command::QuarantineList { json: true, .. }
        ));

        let cli = Cli::parse(args(&["quarantine", "restore", "ev_000042"])).expect("parses");
        assert!(matches!(
            cli.command,
            Command::QuarantineRestore { ref event_id, .. } if event_id == "ev_000042"
        ));
    }

    #[test]
    fn quarantine_restore_requires_event_id() {
        assert!(Cli::parse(args(&["quarantine", "restore"])).is_err());
        assert!(Cli::parse(args(&["quarantine", "bogus"])).is_err());
    }

    #[test]
    fn parses_policy_show_and_update_check() {
        let cli = Cli::parse(args(&["policy", "show", "--json"])).expect("parses");
        assert!(matches!(
            cli.command,
            Command::PolicyShow { json: true, .. }
        ));

        let cli = Cli::parse(args(&["update", "--json"])).expect("parses");
        assert!(matches!(
            cli.command,
            Command::Update {
                only: UpdateTarget::All,
                dry_run: false,
                json: true,
                ..
            }
        ));

        let cli = Cli::parse(args(&["update", "--only", "store", "--dry-run"])).expect("parses");
        assert!(matches!(
            cli.command,
            Command::Update {
                only: UpdateTarget::Store,
                dry_run: true,
                json: false,
                ..
            }
        ));

        let cli = Cli::parse(args(&["update", "--only", "model"])).expect("parses");
        assert!(matches!(
            cli.command,
            Command::Update {
                only: UpdateTarget::Model,
                ..
            }
        ));
        assert!(Cli::parse(args(&["update", "--only", "bogus"])).is_err());

        let cli = Cli::parse(args(&["update", "--check", "--json"])).expect("check parses");
        assert!(matches!(cli.command, Command::UpdateCheck { json: true }));

        let cli = Cli::parse(args(&["update", "check", "--json"])).expect("legacy parses");
        assert!(matches!(cli.command, Command::UpdateCheck { json: true }));

        let cli = Cli::parse(args(&["--help"])).expect("help parses");
        assert!(matches!(cli.command, Command::Help));
        let cli = Cli::parse(args(&["help"])).expect("help cmd parses");
        assert!(matches!(cli.command, Command::Help));

        let parsed_env =
            parse_env_file("# comment\n\nKOMAINU_API_KEY=\"abc123\"\nexport OTHER='val=ue'\n");
        assert_eq!(
            parsed_env,
            vec![
                ("KOMAINU_API_KEY".to_owned(), "abc123".to_owned()),
                ("OTHER".to_owned(), "val=ue".to_owned()),
            ]
        );
    }

    #[test]
    fn render_policy_show_text_contains_mode_and_rules() {
        let policy = PolicyShowResponse {
            schema_version: SCHEMA_VERSION,
            mode: ProtectionMode::Audit,
            profile: SecurityProfile::Balanced,
            ml_blocking_permitted: false,
            reference_epoch: 3,
            policy_epoch: 3,
            model_digest: ModelDigest::new(
                "sha256:0000000000000000000000000000000000000000000000000000000000000000",
            )
            .expect("valid"),
            rules: vec![],
            source: PolicySource::Daemon,
        };
        let mut out = String::new();
        render_policy_show(&mut out, &policy, false).expect("renders");
        assert!(out.contains("mode:              audit"));
        assert!(out.contains("ml_blocking_permitted: false"));
        assert!(out.contains("reference_epoch:   3"));
        assert!(out.contains("source:            daemon"));
    }

    #[test]
    fn render_policy_show_json_is_valid() {
        let policy = PolicyShowResponse {
            schema_version: SCHEMA_VERSION,
            mode: ProtectionMode::Audit,
            profile: SecurityProfile::Balanced,
            ml_blocking_permitted: false,
            reference_epoch: 0,
            policy_epoch: 0,
            model_digest: ModelDigest::new(
                "sha256:0000000000000000000000000000000000000000000000000000000000000000",
            )
            .expect("valid"),
            rules: vec![],
            source: PolicySource::ConfigFile,
        };
        let mut out = String::new();
        render_policy_show(&mut out, &policy, true).expect("renders");
        let parsed: serde_json::Value = serde_json::from_str(out.trim()).expect("valid JSON");
        assert_eq!(parsed["source"], "config_file");
    }
}
