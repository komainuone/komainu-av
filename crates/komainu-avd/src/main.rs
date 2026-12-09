//! `komainu-avd` binary entry point.
//!
//! Usage: `komainu-avd [--config PATH] [--mark PATH]...`
//!
//! The daemon needs `CAP_SYS_ADMIN` for the fanotify group and runs as
//! root; see `systemd/komainu-avd.service` for the sandboxed unit.
//!
//! Without `--mark` the daemon marks every filesystem from
//! `/proc/self/mountinfo` as a whole (`FAN_MARK_FILESYSTEM`), so executions
//! from `/tmp`, `/dev/shm` or a separate `/home` are gated too, also when
//! the unit runs in its own mount namespace. `--mark PATH` (repeatable)
//! restricts the sensor to mount marks on the given paths (tests, narrow
//! setups). Filesystems mounted after start are not marked until restart.

use std::path::{Path, PathBuf};
use std::process::ExitCode;

const EXIT_CONFIG: u8 = 78;

fn main() -> ExitCode {
    let mut config_path: Option<PathBuf> = None;
    let mut marks: Vec<PathBuf> = Vec::new();

    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--config" => config_path = args.next().map(PathBuf::from),
            "--mark" => match args.next() {
                Some(mark) => marks.push(PathBuf::from(mark)),
                None => {
                    eprintln!("komainu-avd: --mark needs a path");
                    return ExitCode::from(EXIT_CONFIG);
                }
            },
            other => {
                eprintln!("komainu-avd: unknown argument {other}");
                return ExitCode::from(EXIT_CONFIG);
            }
        }
    }

    let config_path =
        config_path.unwrap_or_else(|| PathBuf::from("/etc/komainu-av/komainu-av.toml"));
    let config = match komainu_av_core::KomainuAvConfig::load(&config_path) {
        Ok(config) => config,
        Err(err) => {
            eprintln!(
                "komainu-avd: cannot load config {}: {err}",
                config_path.display()
            );
            return ExitCode::from(EXIT_CONFIG);
        }
    };

    let armed = if marks.is_empty() {
        arm_all_filesystems()
    } else {
        let mark_refs: Vec<&Path> = marks.iter().map(|m| m.as_path()).collect();
        komainu_avd::engine::FanotifyEngine::arm(&mark_refs)
            .map(|engine| (engine, komainu_avd::engine::SensorCoverage::mounts(&marks)))
    };
    let (engine, coverage) = match armed {
        Ok(armed) => armed,
        Err(err) => {
            eprintln!("komainu-avd: cannot arm fanotify (CAP_SYS_ADMIN required): {err}");
            return ExitCode::from(EXIT_CONFIG);
        }
    };
    for (path, why) in &coverage.unmarked {
        eprintln!(
            "komainu-avd: filesystem {} not marked: {why}",
            path.display()
        );
    }

    match komainu_avd::run(config, Box::new(engine), coverage) {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("komainu-avd: {err}");
            ExitCode::from(EXIT_CONFIG)
        }
    }
}

/// Marks every filesystem listed in `/proc/self/mountinfo` (root first).
fn arm_all_filesystems() -> std::io::Result<(
    komainu_avd::engine::FanotifyEngine,
    komainu_avd::engine::SensorCoverage,
)> {
    use komainu_avd::mounts;
    let text = std::fs::read_to_string("/proc/self/mountinfo")?;
    let (targets, skipped) =
        mounts::select_targets(&mounts::parse_mountinfo(&text), mounts::mount_id_of);
    if targets.first().map(|t| t.path.as_path()) != Some(Path::new("/")) {
        return Err(std::io::Error::new(
            std::io::ErrorKind::NotFound,
            "root filesystem is not reachable through /proc/self/mountinfo",
        ));
    }
    let (engine, mut coverage) = komainu_avd::engine::FanotifyEngine::arm_filesystems(&targets)?;
    coverage.unmarked.extend(
        skipped
            .into_iter()
            .map(|s| (s.mount_point, format!("{}: {}", s.fs_type, s.reason))),
    );
    Ok((engine, coverage))
}
