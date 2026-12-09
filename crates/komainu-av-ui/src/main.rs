//! Binary entry point of the Komainu AV desktop UI (spec §3, Phase 4).
//!
//! Runs without any privileges: it only reads the daemon status over the
//! local Unix socket and scans picked files through the shared CLI
//! pipeline. No network access, no telemetry.

use std::path::PathBuf;

fn parse_socket_arg() -> Result<Option<PathBuf>, i32> {
    let mut args = std::env::args().skip(1);
    let mut socket = None;
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--socket" => {
                let Some(value) = args.next() else {
                    eprintln!("komainu-av-ui: --socket requires a path");
                    return Err(2);
                };
                socket = Some(PathBuf::from(value));
            }
            "--help" | "-h" => {
                println!("Usage: komainu-av-ui [--socket PATH]");
                return Err(0);
            }
            "--version" | "-V" => {
                println!("komainu-av-ui {}", env!("CARGO_PKG_VERSION"));
                return Err(0);
            }
            other => {
                eprintln!("komainu-av-ui: unknown argument: {other}");
                return Err(2);
            }
        }
    }
    Ok(socket)
}

fn main() -> std::process::ExitCode {
    let socket = match parse_socket_arg() {
        Ok(socket) => socket,
        Err(0) => return std::process::ExitCode::SUCCESS,
        Err(code) => return std::process::ExitCode::from(code as u8),
    };
    if let Err(err) = komainu_av_ui::app::run_with_socket(socket) {
        eprintln!("komainu-av-ui: failed to start window: {err}");
        return std::process::ExitCode::FAILURE;
    }
    std::process::ExitCode::SUCCESS
}
