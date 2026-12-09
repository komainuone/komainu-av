//! Converts a model bundle whose side models are JSON into the compact
//! binary form (`KAVS` / `KAVV`). Build-time tool of the model publisher; the
//! production loader accepts both forms.
//!
//! ```sh
//! cargo run --release -p komainu-av-ml --bin komainu_av_convert_bundle -- \
//!   SOURCE_BUNDLE_DIR OUTPUT_DIR [--drop-signature] [--json]
//! ```
//!
//! `OUTPUT_DIR` must be absent or empty. A signed bundle is refused unless
//! `--drop-signature` is given: the side model digests are part of the signed
//! message, so the converted bundle cannot keep the signature and stays
//! audit-only until it is signed again offline.

use std::path::Path;
use std::process::ExitCode;

use komainu_av_ml::convert::{convert_bundle, ConvertOptions, ConvertReport, FileRole};

const USAGE: &str = "usage: komainu-av-convert-bundle SOURCE_BUNDLE_DIR OUTPUT_DIR \
                     [--drop-signature] [--json]";

fn main() -> ExitCode {
    let mut positional = Vec::new();
    let mut options = ConvertOptions::default();
    let mut json = false;
    for arg in std::env::args().skip(1) {
        match arg.as_str() {
            "--drop-signature" => options.drop_signature = true,
            "--json" => json = true,
            "-h" | "--help" => {
                println!("{USAGE}");
                return ExitCode::SUCCESS;
            }
            flag if flag.starts_with('-') => {
                eprintln!("unknown option {flag}\n{USAGE}");
                return ExitCode::from(2);
            }
            _ => positional.push(arg),
        }
    }
    let [source, output] = positional.as_slice() else {
        eprintln!("{USAGE}");
        return ExitCode::from(2);
    };

    match convert_bundle(Path::new(source), Path::new(output), &options) {
        Ok(report) => {
            print_report(&report, json);
            ExitCode::SUCCESS
        }
        Err(err) => {
            eprintln!("komainu-av-convert-bundle: {err}");
            ExitCode::FAILURE
        }
    }
}

fn print_report(report: &ConvertReport, json: bool) {
    if json {
        println!(
            "{}",
            serde_json::to_string_pretty(report).expect("report encodes")
        );
        return;
    }
    println!("model_id:  {}", report.model_id);
    for file in &report.files {
        let role = match file.role {
            FileRole::Payload => "payload",
            FileRole::StoreModel => "store_model",
            FileRole::VetoModel => "veto_model",
        };
        if file.changed {
            println!(
                "{role:<11} {} -> {} ({} -> {} bytes)",
                file.source_name, file.output_name, file.source_bytes, file.output_bytes
            );
        } else {
            println!(
                "{role:<11} {} ({} bytes, unchanged)",
                file.output_name, file.output_bytes
            );
        }
        println!("{:<11} sha256 {}", "", file.output_sha256);
    }
    println!("identity:  {}", report.identity_before);
    println!("{:<11} -> {}", "", report.identity_after);
    if report.signature_dropped {
        println!(
            "signature: DROPPED — the converted bundle is audit-only until it is signed again"
        );
    }
}
