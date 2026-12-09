//! `komainu-av-scanner` binary entry point.
//!
//! Usage: `komainu-av-scanner [--config PATH] [--socket PATH] [--store PATH]
//! [--models-dir PATH] [--trust-store PATH] [--require-peer-uid UID]`
//!
//! The worker is designed to run as a dedicated unprivileged user under
//! systemd with `PrivateNetwork=yes` (see `systemd/komainu-av-scanner.service`);
//! flags exist so the integration tests can drive the same binary with
//! temporary paths.

use std::path::PathBuf;
use std::process::ExitCode;

use komainu_av_core::KomainuAvConfig;
use komainu_av_ml::RetrievalParams;

const EXIT_CONFIG: u8 = 78;

fn main() -> ExitCode {
    let mut config_path: Option<PathBuf> = None;
    let mut socket_path: Option<PathBuf> = None;
    let mut store_path: Option<PathBuf> = None;
    let mut models_dir: Option<PathBuf> = None;
    let mut trust_store: Option<PathBuf> = None;
    let mut required_peer_uid: Option<u32> = None;

    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--config" => config_path = args.next().map(PathBuf::from),
            "--socket" => socket_path = args.next().map(PathBuf::from),
            "--store" => store_path = args.next().map(PathBuf::from),
            "--models-dir" => match args.next() {
                Some(path) => models_dir = Some(PathBuf::from(path)),
                None => {
                    eprintln!("komainu-av-scanner: --models-dir needs a directory path");
                    return ExitCode::from(EXIT_CONFIG);
                }
            },
            "--trust-store" => match args.next() {
                Some(path) => trust_store = Some(PathBuf::from(path)),
                None => {
                    eprintln!("komainu-av-scanner: --trust-store needs a file path");
                    return ExitCode::from(EXIT_CONFIG);
                }
            },
            "--require-peer-uid" => match args.next().and_then(|v| v.parse().ok()) {
                Some(uid) => required_peer_uid = Some(uid),
                None => {
                    eprintln!("komainu-av-scanner: --require-peer-uid needs a numeric UID");
                    return ExitCode::from(EXIT_CONFIG);
                }
            },
            other => {
                eprintln!("komainu-av-scanner: unknown argument {other}");
                return ExitCode::from(EXIT_CONFIG);
            }
        }
    }

    let config_path =
        config_path.unwrap_or_else(|| PathBuf::from("/etc/komainu-av/komainu-av.toml"));
    // A missing default config is not an error: the built-in defaults are
    // safe (audit mode) and explicit flags override every relevant path.
    // A present but invalid config stays a hard error.
    let config = if config_path.exists() {
        match komainu_av_core::KomainuAvConfig::load(&config_path) {
            Ok(config) => config,
            Err(err) => {
                eprintln!("komainu-av-scanner: cannot load config: {err}");
                return ExitCode::from(EXIT_CONFIG);
            }
        }
    } else {
        KomainuAvConfig::default()
    };

    let socket = socket_path.unwrap_or(config.scanner.socket_path.clone());
    let store = store_path.unwrap_or_else(|| config.storage.references_dir.join("references.db"));
    let models = models_dir.unwrap_or(config.storage.models_dir.clone());
    let trust =
        trust_store.unwrap_or_else(|| PathBuf::from(komainu_av_scanner::DEFAULT_TRUST_STORE));

    let mut context = match komainu_av_scanner::ScanContext::open_with_model(
        &store,
        RetrievalParams::default(),
        Some(&models),
        Some(&trust),
    ) {
        Ok(context) => context,
        Err(err) => {
            eprintln!(
                "komainu-av-scanner: reference store at {}: {err}",
                store.display()
            );
            return ExitCode::from(EXIT_CONFIG);
        }
    };

    let server_config = komainu_av_scanner::server::ServerConfig {
        socket_path: socket,
        required_peer_uid,
    };
    match komainu_av_scanner::server::serve(server_config, &mut context) {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("komainu-av-scanner: {err}");
            ExitCode::from(EXIT_CONFIG)
        }
    }
}
