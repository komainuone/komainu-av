//! Thin binary wrapper: parses arguments, runs the CLI, maps errors to exit
//! codes (spec §3).

use komainu_av_cli::{Cli, CliError, EXIT_OPERATIONAL};

fn main() -> std::process::ExitCode {
    let cli = match Cli::parse(std::env::args().skip(1)) {
        Ok(cli) => cli,
        Err(err) => {
            eprintln!("komainu-av: {err}");
            return code(EXIT_OPERATIONAL);
        }
    };
    let mut out = String::new();
    match cli.run(&mut out) {
        Ok(exit) => {
            print!("{out}");
            code(exit)
        }
        Err(err) => {
            eprintln!("komainu-av: {err}");
            code(match err {
                CliError::Usage(_)
                | CliError::Io(_)
                | CliError::Manifest { .. }
                | CliError::Store(_)
                | CliError::Model(_) => EXIT_OPERATIONAL,
            })
        }
    }
}

fn code(value: u8) -> std::process::ExitCode {
    std::process::ExitCode::from(value)
}
