//! `komainu-av store import` / `store revoke` / `store info` (ADR 0004): one
//! epoch per manifest, revocation of a reviewed list in one epoch, and a
//! scan against the persistent store.

use std::path::PathBuf;

use komainu_av_cli::Cli;

fn temp_dir(tag: &str) -> PathBuf {
    let dir =
        std::env::temp_dir().join(format!("komainu-av-cli-store-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("temp dir");
    dir
}

fn run(args: &[&str]) -> Result<(String, u8), String> {
    let cli = Cli::parse(args.iter().copied()).map_err(|err| err.to_string())?;
    let mut out = String::new();
    let code = cli.run(&mut out).map_err(|err| err.to_string())?;
    Ok((out, code))
}

fn write_manifest(
    dir: &std::path::Path,
    name: &str,
    source: &str,
    refs: &[(&str, &str, &str)],
) -> PathBuf {
    let references: Vec<serde_json::Value> = refs
        .iter()
        .map(|(id, digest, label)| {
            serde_json::json!({
                "reference_id": id,
                "ssdeep_digest": digest,
                "label": label,
                "family_or_project": if *label == "malicious" { "family-a" } else { "project-x" },
            })
        })
        .collect();
    let path = dir.join(name);
    std::fs::write(
        &path,
        serde_json::to_string(&serde_json::json!({
            "manifest_version": 1,
            "source": source,
            "created_at": 1_760_000_000,
            "references": references,
        }))
        .expect("json"),
    )
    .expect("manifest");
    path
}

const MAL: &str = "1536:zzyPTO6LG1YVOklShzbJBl6SHo6AxjLuLr:zaTRTOkgzbBpHBAVu/";
const BEN: &str = "1536:ouyPTO6LG1YVOklShzbJBl6SHo6AxjLuLr:ohTRTOkgzbBpHBAVu/";
const MAL2: &str = "3072:Kb8MnQyVTZp7d2Xh5gLqW:Kb8MnQyVTZp7d2Xh5gLqW";

#[test]
fn import_revoke_info_round_trip() {
    let dir = temp_dir("roundtrip");
    let db = dir.join("references.db");
    let m1 = write_manifest(
        &dir,
        "m1.json",
        "db-malware",
        &[("mal-1", MAL, "malicious"), ("mal-2", MAL2, "malicious")],
    );
    let m2 = write_manifest(
        &dir,
        "m2.json",
        "server-benign",
        &[("ben-1", BEN, "benign")],
    );

    let (out, code) = run(&[
        "store",
        "import",
        "--manifest",
        m1.to_str().unwrap(),
        "--manifest",
        m2.to_str().unwrap(),
        "--store",
        db.to_str().unwrap(),
        "--json",
    ])
    .expect("import");
    assert_eq!(code, 0);
    let v: serde_json::Value = serde_json::from_str(out.trim()).expect("json");
    assert_eq!(v["imports"][0]["epoch"], 1);
    assert_eq!(v["imports"][1]["epoch"], 2);
    assert_eq!(v["imports"][0]["references"], 2);

    let ids = dir.join("revoke.txt");
    std::fs::write(&ids, "# reviewed label noise\nmal-2\nunknown-id\n\n").expect("ids");
    let (out, _) = run(&[
        "store",
        "revoke",
        "--ids-file",
        ids.to_str().unwrap(),
        "--reason",
        "label review",
        "--store",
        db.to_str().unwrap(),
        "--json",
    ])
    .expect("revoke");
    let v: serde_json::Value = serde_json::from_str(out.trim()).expect("json");
    assert_eq!(
        (
            v["epoch"].as_u64(),
            v["revoked"].as_u64(),
            v["skipped"].as_u64()
        ),
        (Some(3), Some(1), Some(1))
    );

    let (out, _) =
        run(&["store", "info", "--store", db.to_str().unwrap(), "--json"]).expect("info");
    let v: serde_json::Value = serde_json::from_str(out.trim()).expect("json");
    assert_eq!(v["epoch"], 3);
    assert_eq!(v["active_references"], 2);
    assert_eq!(v["by_label"]["malicious"], 1);
    assert_eq!(v["by_label"]["benign"], 1);

    // Re-import of the same source replaces references and revives none
    // that the manifest does not list.
    let (out, _) = run(&[
        "store",
        "import",
        "--manifest",
        m2.to_str().unwrap(),
        "--store",
        db.to_str().unwrap(),
    ])
    .expect("re-import");
    assert!(out.contains("as epoch 4"), "{out}");
}

#[test]
fn invalid_manifest_leaves_store_untouched() {
    let dir = temp_dir("invalid");
    let db = dir.join("references.db");
    let good = write_manifest(
        &dir,
        "good.json",
        "db-malware",
        &[("mal-1", MAL, "malicious")],
    );
    let bad = dir.join("bad.json");
    std::fs::write(
        &bad,
        r#"{"manifest_version": 2, "source": "x", "created_at": 0, "references": []}"#,
    )
    .expect("bad");
    let err = run(&[
        "store",
        "import",
        "--manifest",
        good.to_str().unwrap(),
        "--manifest",
        bad.to_str().unwrap(),
        "--store",
        db.to_str().unwrap(),
    ])
    .expect_err("bad manifest is rejected");
    assert!(err.contains("manifest_version"), "{err}");
    assert!(
        !db.exists(),
        "store must not be created when a manifest is invalid"
    );
}

#[test]
fn usage_errors() {
    assert!(Cli::parse(["store", "import"]).is_err());
    assert!(Cli::parse(["store", "revoke", "--ids-file", "x"]).is_err());
    assert!(Cli::parse(["store", "revoke", "--ids-file", "x", "--reason", " "]).is_err());
    assert!(Cli::parse(["store", "frobnicate"]).is_err());
    assert!(Cli::parse(["store", "info", "--manifest", "x"]).is_err());
    let err = run(&["store", "info", "--store", "/nonexistent/references.db"])
        .expect_err("missing store");
    assert!(err.contains("does not exist"), "{err}");
}

#[test]
fn index_build_info_verify() {
    let dir = temp_dir("index");
    let db = dir.join("references.db");
    let m1 = write_manifest(
        &dir,
        "m1.json",
        "db-malware",
        &[("mal-1", MAL, "malicious"), ("ben-1", BEN, "benign")],
    );
    let m2 = write_manifest(
        &dir,
        "m2.json",
        "db-malware",
        &[("mal-2", MAL2, "malicious")],
    );
    let db_s = db.to_str().unwrap();
    run(&[
        "store",
        "import",
        "--manifest",
        m1.to_str().unwrap(),
        "--store",
        db_s,
    ])
    .expect("import");
    // A file to scan whose digest is a relative of MAL.
    let sample = dir.join("sample.bin");
    std::fs::write(
        &sample,
        (0..20_000u32)
            .flat_map(|i| (i * 7919).to_le_bytes())
            .collect::<Vec<u8>>(),
    )
    .expect("sample");
    let scan = || {
        let (_, mut verdict) =
            komainu_av_cli::scan_to_verdict(&sample, &[], Some(&db)).expect("scan");
        verdict.request_id.clear();
        verdict
    };

    // The first import already built the base (the worker needs one).
    let idx = dir.join("references.idx");
    assert!(idx.exists(), "store import builds a missing base");
    std::fs::remove_file(&idx).expect("remove");
    let before = scan();

    let (out, code) = run(&["index", "build", "--store", db_s, "--json"]).expect("build");
    assert_eq!(code, 0);
    let v: serde_json::Value = serde_json::from_str(out.trim()).expect("json");
    assert_eq!(
        (v["epoch"].as_u64(), v["live_references"].as_u64()),
        (Some(1), Some(2))
    );
    assert!(idx.exists(), "the base lies next to the store");
    // The base inherits the store's permissions.
    use std::os::unix::fs::PermissionsExt;
    let mode = |p: &std::path::Path| std::fs::metadata(p).unwrap().permissions().mode() & 0o777;
    assert_eq!(mode(&idx), mode(&db));

    // The on-demand scan over the mapped base decides like the in-memory
    // build (only the model digest names the layered view).
    let after = scan();
    assert_ne!(after.model_digest, before.model_digest);
    assert_eq!(
        (
            after.decision,
            after.reference_epoch,
            &after.neighbors,
            &after.reason_codes
        ),
        (
            before.decision,
            before.reference_epoch,
            &before.neighbors,
            &before.reason_codes
        )
    );

    // A later epoch: the base stays usable with one change on top.
    let (out, _) = run(&[
        "store",
        "import",
        "--manifest",
        m2.to_str().unwrap(),
        "--store",
        db_s,
    ])
    .expect("import");
    assert!(out.contains("index base: kept"), "{out}");
    let (out, _) = run(&["index", "info", "--store", db_s, "--json"]).expect("info");
    let v: serde_json::Value = serde_json::from_str(out.trim()).expect("json");
    assert_eq!(v["usable"], true, "{v}");
    assert_eq!(
        (v["store_epoch"].as_u64(), v["delta_changes"].as_u64()),
        (Some(2), Some(1))
    );

    let (out, _) = run(&["index", "verify", "--store", db_s, "--json"]).expect("verify");
    let v: serde_json::Value = serde_json::from_str(out.trim()).expect("json");
    assert_eq!(v["checksum_ok"], true);

    // A damaged body fails verification.
    let mut bytes = std::fs::read(&idx).expect("read");
    let last = bytes.len() - 1;
    bytes[last] ^= 0x55;
    std::fs::write(&idx, bytes).expect("write");
    let err = run(&["index", "verify", "--store", db_s]).expect_err("checksum");
    assert!(err.contains("checksum"), "{err}");

    assert!(Cli::parse(["index", "rebuild"]).is_err());
    assert!(Cli::parse(["index", "build", "--manifest", "x"]).is_err());
    let _ = std::fs::remove_dir_all(&dir);
}
