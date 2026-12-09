//! `/etc/komainu-av/komainu-av.toml` structure with validation (spec §8).
//!
//! The configuration is strict: unknown fields are rejected so that typos
//! cannot silently disable a safety-relevant setting, and every value is
//! validated by [`KomainuAvConfig::validate`] after parsing.

use std::fmt;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::policy::ProtectionMode;

/// Root of the Komainu AV configuration file.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct KomainuAvConfig {
    /// Protection mode; `audit` is the safe default (spec §5).
    #[serde(default)]
    pub protection: ProtectionConfig,
    /// Daemon (privileged component) settings.
    #[serde(default)]
    pub daemon: DaemonConfig,
    /// Scanner worker settings.
    #[serde(default)]
    pub scanner: ScannerConfig,
    /// Retrieval and model inference limits (spec §6: `M` and `k`).
    #[serde(default)]
    pub ml: MlConfig,
    /// On-disk locations (spec §8 recommended paths).
    #[serde(default)]
    pub storage: StorageConfig,
    /// Retro rescan of recently scanned files after a store update.
    #[serde(default)]
    pub retro: RetroConfig,
}

impl KomainuAvConfig {
    /// Parses configuration from a TOML string and validates it.
    ///
    /// # Errors
    ///
    /// Returns [`ConfigError::Parse`] for malformed TOML or type mismatches
    /// and [`ConfigError::Validation`] for a parsed but invalid value.
    pub fn from_toml_str(input: &str) -> Result<Self, ConfigError> {
        let config: KomainuAvConfig = toml::from_str(input)?;
        config.validate()?;
        Ok(config)
    }

    /// Loads and validates the configuration from `path`.
    ///
    /// # Errors
    ///
    /// Returns [`ConfigError::Io`] when the file cannot be read, plus the
    /// parse and validation errors of [`KomainuAvConfig::from_toml_str`].
    pub fn load(path: &Path) -> Result<Self, ConfigError> {
        let raw = std::fs::read_to_string(path)?;
        Self::from_toml_str(&raw)
    }

    /// Validates every section and cross-section invariant.
    ///
    /// # Errors
    ///
    /// Returns the first violated rule as a [`ConfigError::Validation`].
    pub fn validate(&self) -> Result<(), ConfigError> {
        self.protection.validate()?;
        self.daemon.validate()?;
        self.scanner.validate()?;
        self.ml.validate()?;
        self.storage.validate()?;
        self.retro.validate()?;

        // The worker deadline must fit inside the daemon request timeout,
        // otherwise the daemon would cut requests off before the worker could
        // ever answer.
        // A retro batch holds the worker for at most its budget; it must
        // stay well inside the request timeout of the live scans waiting
        // behind it.
        if self.retro.batch_budget_ms * 2 > self.daemon.request_timeout_ms {
            return Err(ConfigError::Validation(format!(
                "retro.batch_budget_ms ({}) must be at most half of daemon.request_timeout_ms ({})",
                self.retro.batch_budget_ms, self.daemon.request_timeout_ms
            )));
        }
        if self.scanner.deadline_ms >= self.daemon.request_timeout_ms {
            return Err(ConfigError::Validation(format!(
                "scanner.deadline_ms ({}) must be smaller than daemon.request_timeout_ms ({})",
                self.scanner.deadline_ms, self.daemon.request_timeout_ms
            )));
        }
        Ok(())
    }
}

/// Protection mode settings.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ProtectionConfig {
    /// `audit` (default) or `enforce`; enforce blocks only with a calibrated
    /// model manifest (spec §5).
    #[serde(default)]
    pub mode: ProtectionMode,
    /// Security profile selecting the policy implementation: `balanced`
    /// (default) or `high-security` (fail-closed, spec §5).
    #[serde(default)]
    pub profile: SecurityProfile,
}

impl ProtectionConfig {
    fn validate(&self) -> Result<(), ConfigError> {
        Ok(())
    }
}

/// Which policy implementation evaluates evidence (spec §5 columns).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum SecurityProfile {
    /// The *Balanced* columns of the spec §5 table.
    #[default]
    Balanced,
    /// The fail-closed *High-security* column: unknown exec objects and
    /// pipeline errors deny or hold instead of allowing.
    HighSecurity,
}

impl SecurityProfile {
    /// Stable wire representation: `"balanced"` / `"high-security"`.
    pub fn as_str(self) -> &'static str {
        match self {
            SecurityProfile::Balanced => "balanced",
            SecurityProfile::HighSecurity => "high-security",
        }
    }
}

impl fmt::Display for SecurityProfile {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl std::str::FromStr for SecurityProfile {
    type Err = UnknownSecurityProfile;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "balanced" => Ok(SecurityProfile::Balanced),
            "high-security" => Ok(SecurityProfile::HighSecurity),
            other => Err(UnknownSecurityProfile(other.to_owned())),
        }
    }
}

/// A security profile string was neither `balanced` nor `high-security`.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("unknown security profile: {0}")]
pub struct UnknownSecurityProfile(pub String);

/// Privileged daemon settings.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DaemonConfig {
    /// Unix socket path for client IPC.
    pub ipc_socket: PathBuf,
    /// Per-request timeout in milliseconds.
    pub request_timeout_ms: u64,
    /// Maximum accepted IPC message size in bytes (spec §10).
    pub max_message_bytes: usize,
    /// Maximum entries kept in the content cache; the cache is bounded so a
    /// busy host cannot grow it without limit.
    pub cache_max_entries: usize,
    /// Delay between attempts to reconnect to the scanner worker, in
    /// milliseconds.
    pub worker_retry_ms: u64,
}

impl DaemonConfig {
    fn validate(&self) -> Result<(), ConfigError> {
        validate_absolute_path("daemon.ipc_socket", &self.ipc_socket)?;
        validate_positive_u64("daemon.request_timeout_ms", self.request_timeout_ms)?;
        validate_positive_u64("daemon.worker_retry_ms", self.worker_retry_ms)?;
        if self.cache_max_entries < 16 {
            return Err(ConfigError::Validation(format!(
                "daemon.cache_max_entries ({}) must be at least 16",
                self.cache_max_entries
            )));
        }
        if !(1024..=16_777_216).contains(&self.max_message_bytes) {
            return Err(ConfigError::Validation(format!(
                "daemon.max_message_bytes ({}) must be between 1024 and 16777216 bytes",
                self.max_message_bytes
            )));
        }
        Ok(())
    }
}

impl Default for DaemonConfig {
    fn default() -> Self {
        Self {
            ipc_socket: PathBuf::from("/run/komainu-av/komainu-avd.sock"),
            request_timeout_ms: 2000,
            max_message_bytes: 1_048_576,
            cache_max_entries: 4096,
            worker_retry_ms: 2000,
        }
    }
}

/// Scanner worker settings.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ScannerConfig {
    /// Unix socket the worker listens on (daemon connects and passes fds).
    pub socket_path: PathBuf,
    /// Hard deadline for one scan job in milliseconds.
    pub deadline_ms: u64,
    /// Maximum snapshot size the worker will read from a passed descriptor.
    pub max_snapshot_bytes: u64,
}

impl ScannerConfig {
    fn validate(&self) -> Result<(), ConfigError> {
        validate_positive_u64("scanner.deadline_ms", self.deadline_ms)?;
        validate_positive_u64("scanner.max_snapshot_bytes", self.max_snapshot_bytes)?;
        Ok(())
    }
}

impl Default for ScannerConfig {
    fn default() -> Self {
        Self {
            socket_path: PathBuf::from("/run/komainu-av/scanner.sock"),
            deadline_ms: 500,
            max_snapshot_bytes: 256 * 1024 * 1024,
        }
    }
}

/// Retrieval and inference limits (spec §6).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MlConfig {
    /// Maximum candidate set `M` fetched from the index; default 200.
    pub max_candidates: u32,
    /// Final neighbor count `k`; default 20.
    pub max_neighbors: u32,
}

impl MlConfig {
    fn validate(&self) -> Result<(), ConfigError> {
        validate_positive_u32("ml.max_candidates", self.max_candidates)?;
        validate_positive_u32("ml.max_neighbors", self.max_neighbors)?;
        if self.max_neighbors > self.max_candidates {
            return Err(ConfigError::Validation(format!(
                "ml.max_neighbors ({}) must not exceed ml.max_candidates ({})",
                self.max_neighbors, self.max_candidates
            )));
        }
        if self.max_candidates > 10_000 {
            return Err(ConfigError::Validation(format!(
                "ml.max_candidates ({}) must not exceed 10000",
                self.max_candidates
            )));
        }
        Ok(())
    }
}

impl Default for MlConfig {
    fn default() -> Self {
        Self {
            max_candidates: 200,
            max_neighbors: 20,
        }
    }
}

/// On-disk locations (spec §8).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StorageConfig {
    /// SQLite database with events and state.
    pub database: PathBuf,
    /// Append-only JSONL audit log of daemon events (spec §4 audit).
    pub events_log: PathBuf,
    /// Model bundles, one directory per generation.
    pub models_dir: PathBuf,
    /// Reference store epochs.
    pub references_dir: PathBuf,
    /// Quarantine area (noexec, least privilege).
    pub quarantine_dir: PathBuf,
}

impl StorageConfig {
    fn validate(&self) -> Result<(), ConfigError> {
        validate_absolute_path("storage.database", &self.database)?;
        validate_absolute_path("storage.events_log", &self.events_log)?;
        validate_absolute_path("storage.models_dir", &self.models_dir)?;
        validate_absolute_path("storage.references_dir", &self.references_dir)?;
        validate_absolute_path("storage.quarantine_dir", &self.quarantine_dir)?;
        Ok(())
    }
}

impl Default for StorageConfig {
    fn default() -> Self {
        Self {
            database: PathBuf::from("/var/lib/komainu-av/komainu-av.db"),
            events_log: PathBuf::from("/var/lib/komainu-av/events.jsonl"),
            models_dir: PathBuf::from("/var/lib/komainu-av/models"),
            references_dir: PathBuf::from("/var/lib/komainu-av/references"),
            quarantine_dir: PathBuf::from("/var/lib/komainu-av/quarantine"),
        }
    }
}

/// Retro rescan settings: after every reference store update the daemon
/// re-classifies the files it scanned within the retention window, so a
/// file that ran before its malware relatives reached the store is
/// reported later (`retro_detection`), and an alarm the new store no longer
/// supports is withdrawn (`retro_cleared`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RetroConfig {
    /// Run the retro rescan; default `true`.
    pub enabled: bool,
    /// How many days a scanned file stays eligible; default 30 (report 50:
    /// +30 days catches about a third more than +7 at no extra benign
    /// alarm).
    pub retention_days: u32,
    /// Journal cap; the least recently seen files are dropped first.
    pub max_entries: usize,
    /// How often the daemon checks for a new store epoch, in seconds.
    pub check_interval_s: u64,
    /// Worker time budget of one batch in milliseconds.
    pub batch_budget_ms: u64,
    /// Pause between batches in milliseconds, leaving the worker to live
    /// execution scans.
    pub batch_pause_ms: u64,
}

impl RetroConfig {
    fn validate(&self) -> Result<(), ConfigError> {
        if !(1..=90).contains(&self.retention_days) {
            return Err(ConfigError::Validation(format!(
                "retro.retention_days ({}) must be between 1 and 90",
                self.retention_days
            )));
        }
        if !(1_000..=10_000_000).contains(&self.max_entries) {
            return Err(ConfigError::Validation(format!(
                "retro.max_entries ({}) must be between 1000 and 10000000",
                self.max_entries
            )));
        }
        if !(5..=86_400).contains(&self.check_interval_s) {
            return Err(ConfigError::Validation(format!(
                "retro.check_interval_s ({}) must be between 5 and 86400",
                self.check_interval_s
            )));
        }
        if !(1..=1_000).contains(&self.batch_budget_ms) {
            return Err(ConfigError::Validation(format!(
                "retro.batch_budget_ms ({}) must be between 1 and 1000",
                self.batch_budget_ms
            )));
        }
        if self.batch_pause_ms > 10_000 {
            return Err(ConfigError::Validation(format!(
                "retro.batch_pause_ms ({}) must not exceed 10000",
                self.batch_pause_ms
            )));
        }
        Ok(())
    }
}

impl Default for RetroConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            retention_days: 30,
            max_entries: 200_000,
            check_interval_s: 60,
            batch_budget_ms: 50,
            batch_pause_ms: 50,
        }
    }
}

fn validate_absolute_path(field: &str, path: &Path) -> Result<(), ConfigError> {
    if path.is_absolute() && path.components().count() > 1 {
        Ok(())
    } else {
        Err(ConfigError::Validation(format!(
            "{field} must be an absolute path, got {}",
            path.display()
        )))
    }
}

fn validate_positive_u64(field: &str, value: u64) -> Result<(), ConfigError> {
    if value > 0 {
        Ok(())
    } else {
        Err(ConfigError::Validation(format!(
            "{field} must be greater than 0"
        )))
    }
}

fn validate_positive_u32(field: &str, value: u32) -> Result<(), ConfigError> {
    if value > 0 {
        Ok(())
    } else {
        Err(ConfigError::Validation(format!(
            "{field} must be greater than 0"
        )))
    }
}

/// Configuration could not be loaded, parsed or validated.
#[derive(Debug, thiserror::Error)]
pub enum ConfigError {
    /// The file could not be read.
    #[error("configuration I/O error: {0}")]
    Io(#[from] std::io::Error),
    /// The TOML structure or a value did not match the schema.
    #[error("configuration parse error: {0}")]
    Parse(#[from] toml::de::Error),
    /// A parsed value violates a validation rule.
    #[error("configuration invalid: {0}")]
    Validation(String),
}

impl fmt::Display for KomainuAvConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match toml::to_string_pretty(self) {
            Ok(rendered) => f.write_str(&rendered),
            Err(_) => f.write_str("KomainuAvConfig(<unserializable>)"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const MINIMAL_TOML: &str = r#"
[protection]
mode = "audit"

[daemon]
ipc_socket = "/run/komainu-av/komainu-avd.sock"
request_timeout_ms = 2000
max_message_bytes = 1048576
cache_max_entries = 4096
worker_retry_ms = 2000

[scanner]
socket_path = "/run/komainu-av/scanner.sock"
deadline_ms = 500
max_snapshot_bytes = 268435456

[ml]
max_candidates = 200
max_neighbors = 20

[storage]
database = "/var/lib/komainu-av/komainu-av.db"
events_log = "/var/lib/komainu-av/events.jsonl"
models_dir = "/var/lib/komainu-av/models"
references_dir = "/var/lib/komainu-av/references"
quarantine_dir = "/var/lib/komainu-av/quarantine"
"#;

    #[test]
    fn defaults_are_valid_and_match_recommended_paths() {
        let config = KomainuAvConfig::default();
        config.validate().expect("default config must validate");
        assert_eq!(config.protection.mode, ProtectionMode::Audit);
        assert_eq!(
            config.daemon.ipc_socket,
            PathBuf::from("/run/komainu-av/komainu-avd.sock")
        );
        assert_eq!(
            config.storage.database,
            PathBuf::from("/var/lib/komainu-av/komainu-av.db")
        );
        assert_eq!(config.ml.max_candidates, 200);
        assert_eq!(config.ml.max_neighbors, 20);
    }

    #[test]
    fn minimal_toml_parses_and_roundtrips() {
        let config = KomainuAvConfig::from_toml_str(MINIMAL_TOML).expect("valid config");
        assert_eq!(config, KomainuAvConfig::default());
        let serialized = toml::to_string_pretty(&config).expect("serialize");
        assert_eq!(
            KomainuAvConfig::from_toml_str(&serialized).expect("roundtrip"),
            config
        );
    }

    #[test]
    fn packaged_pilot_config_is_valid_audit() {
        // packaging/komainu-av.toml ships to /etc/komainu-av: it must pass the
        // strict validation and keep the pilot in audit mode.
        let raw = include_str!("../../../packaging/komainu-av.toml");
        let config = KomainuAvConfig::from_toml_str(raw).expect("packaged config must validate");
        assert_eq!(config.protection.mode, ProtectionMode::Audit);
        assert_eq!(
            config.scanner.socket_path,
            PathBuf::from("/run/komainu-av-scanner/scanner.sock")
        );
        assert_eq!(config.retro, RetroConfig::default());
    }

    #[test]
    fn unknown_fields_are_rejected() {
        let with_typo = MINIMAL_TOML.replace("request_timeout_ms", "request_timeout");
        let err = KomainuAvConfig::from_toml_str(&with_typo).expect_err("typo must fail");
        assert!(err.to_string().contains("parse error"), "got: {err}");
    }

    #[test]
    fn relative_paths_are_rejected() {
        let bad = MINIMAL_TOML.replace("/run/komainu-av/komainu-avd.sock", "komainu-avd.sock");
        let err = KomainuAvConfig::from_toml_str(&bad).expect_err("relative path must fail");
        assert!(err.to_string().contains("daemon.ipc_socket"), "got: {err}");
    }

    #[test]
    fn zero_timeout_is_rejected() {
        let bad = MINIMAL_TOML.replace("request_timeout_ms = 2000", "request_timeout_ms = 0");
        let err = KomainuAvConfig::from_toml_str(&bad).expect_err("zero timeout must fail");
        assert!(
            err.to_string().contains("daemon.request_timeout_ms"),
            "got: {err}"
        );
    }

    #[test]
    fn scanner_deadline_must_fit_request_timeout() {
        let bad = MINIMAL_TOML.replace("deadline_ms = 500", "deadline_ms = 5000");
        let err = KomainuAvConfig::from_toml_str(&bad).expect_err("deadline must fit timeout");
        assert!(
            err.to_string()
                .contains("must be smaller than daemon.request_timeout_ms"),
            "got: {err}"
        );
    }

    #[test]
    fn neighbors_must_not_exceed_candidates() {
        let bad = MINIMAL_TOML.replace("max_neighbors = 20", "max_neighbors = 201");
        let err = KomainuAvConfig::from_toml_str(&bad).expect_err("k > M must fail");
        assert!(err.to_string().contains("ml.max_neighbors"), "got: {err}");
    }

    #[test]
    fn oversized_candidate_cap_is_rejected() {
        let bad = MINIMAL_TOML.replace("max_candidates = 200", "max_candidates = 100000");
        let err = KomainuAvConfig::from_toml_str(&bad).expect_err("huge M must fail");
        assert!(err.to_string().contains("ml.max_candidates"), "got: {err}");
    }

    #[test]
    fn unknown_mode_is_rejected() {
        let bad = MINIMAL_TOML.replace("mode = \"audit\"", "mode = \"loud\"");
        assert!(KomainuAvConfig::from_toml_str(&bad).is_err());
    }

    #[test]
    fn retro_section_defaults_and_validates() {
        // Configs written before the section existed keep working.
        let config = KomainuAvConfig::from_toml_str(MINIMAL_TOML).expect("minimal");
        assert_eq!(config.retro, RetroConfig::default());
        assert!(config.retro.enabled);

        let custom = format!(
            "{MINIMAL_TOML}\n[retro]\nenabled = false\nretention_days = 3\nmax_entries = 5000\n\
             check_interval_s = 30\nbatch_budget_ms = 20\nbatch_pause_ms = 0\n"
        );
        let config = KomainuAvConfig::from_toml_str(&custom).expect("custom retro");
        assert!(!config.retro.enabled);
        assert_eq!(config.retro.retention_days, 3);

        for (field, bad) in [
            ("retention_days", "0"),
            ("max_entries", "10"),
            ("check_interval_s", "1"),
            ("batch_budget_ms", "0"),
            ("batch_pause_ms", "99999"),
        ] {
            let retro = RetroConfig::default();
            let toml = format!(
                "{MINIMAL_TOML}\n[retro]\nenabled = true\nretention_days = {}\nmax_entries = {}\n\
                 check_interval_s = {}\nbatch_budget_ms = {}\nbatch_pause_ms = {}\n",
                if field == "retention_days" {
                    bad.to_owned()
                } else {
                    retro.retention_days.to_string()
                },
                if field == "max_entries" {
                    bad.to_owned()
                } else {
                    retro.max_entries.to_string()
                },
                if field == "check_interval_s" {
                    bad.to_owned()
                } else {
                    retro.check_interval_s.to_string()
                },
                if field == "batch_budget_ms" {
                    bad.to_owned()
                } else {
                    retro.batch_budget_ms.to_string()
                },
                if field == "batch_pause_ms" {
                    bad.to_owned()
                } else {
                    retro.batch_pause_ms.to_string()
                },
            );
            assert!(
                KomainuAvConfig::from_toml_str(&toml).is_err(),
                "{field} = {bad} must be rejected"
            );
        }

        // The batch budget must leave room inside the request timeout.
        let mut config = KomainuAvConfig::default();
        config.retro.batch_budget_ms = config.daemon.request_timeout_ms;
        assert!(config.validate().is_err());

        let typo = format!("{MINIMAL_TOML}\n[retro]\nenabeld = true\n");
        assert!(
            KomainuAvConfig::from_toml_str(&typo).is_err(),
            "unknown fields are refused"
        );
    }
}
