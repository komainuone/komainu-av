//! Phase 2 integration tests: the real `komainu-av-scanner` binary driven by
//! the daemon's worker client over a Unix socket with `SCM_RIGHTS`
//! (spec §11: fd passing, snapshot consistency, peer credentials).
//!
//! These tests live in the `komainu-av-scanner` package because they need the
//! `CARGO_BIN_EXE_komainu-av-scanner` binary handle; they exercise the same
//! daemon-side client the production gate uses (`komainu_avd::worker`).

#![allow(dead_code)]

use std::io::Write;
use std::os::fd::OwnedFd;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::Duration;

use komainu_av_proto::{FileMeta, WorkerErrorCode, WorkerRequest, WorkerResponse, SCHEMA_VERSION};
use komainu_avd::worker::{WorkerEndpoint, WorkerError};

struct WorkerProcess {
    child: Child,
    socket: PathBuf,
    dir: PathBuf,
}

impl WorkerProcess {
    fn spawn(name: &str, store: &Path, extra_uid: Option<u32>) -> Self {
        let dir = std::env::temp_dir().join(format!("sylence-it-{name}-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("create dir");
        let socket = dir.join("scanner.sock");
        let _ = std::fs::remove_file(&socket);

        let bin = env!("CARGO_BIN_EXE_komainu-av-scanner");
        let mut command = Command::new(bin);
        command
            .arg("--socket")
            .arg(&socket)
            .arg("--store")
            .arg(store)
            .stdout(Stdio::null())
            .stderr(Stdio::null());
        if let Some(uid) = extra_uid {
            command.arg("--require-peer-uid").arg(uid.to_string());
        }
        let child = command.spawn().expect("spawn komainu-av-scanner");

        let endpoint = WorkerEndpoint::new(socket.clone(), Duration::from_secs(5));
        let deadline = std::time::Instant::now() + Duration::from_secs(10);
        while !endpoint.reachable() {
            if std::time::Instant::now() > deadline {
                panic!("scanner worker did not come up at {}", socket.display());
            }
            std::thread::sleep(Duration::from_millis(25));
        }
        Self { child, socket, dir }
    }

    fn endpoint(&self) -> WorkerEndpoint {
        WorkerEndpoint::new(self.socket.clone(), Duration::from_secs(5))
    }
}

impl Drop for WorkerProcess {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

fn empty_store(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("komainu-av-store-{name}-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("dir");
    let path = dir.join("references.db");
    let store = komainu_av_store::ReferenceStore::open(&path).expect("create store");
    drop(store);
    path
}

fn fixture(name: &str, contents: &[u8]) -> (PathBuf, OwnedFd) {
    let path = std::env::temp_dir().join(format!("sylence-fix-{name}-{}", std::process::id()));
    std::fs::write(&path, contents).expect("write fixture");
    let file = std::fs::File::open(&path).expect("open fixture");
    (path, file.into())
}

fn meta_of(fd: &OwnedFd) -> FileMeta {
    use std::os::unix::fs::MetadataExt;
    let file = std::fs::File::from(fd.try_clone().expect("clone"));
    let meta = file.metadata().expect("meta");
    FileMeta {
        dev: meta.dev(),
        ino: meta.ino(),
        size: meta.size(),
        mtime_ns: meta.mtime() * 1_000_000_000 + meta.mtime_nsec(),
        ctime_ns: meta.ctime() * 1_000_000_000 + meta.ctime_nsec(),
    }
}

fn request(meta: FileMeta) -> WorkerRequest {
    WorkerRequest {
        schema_version: SCHEMA_VERSION,
        request_id: "it-1".to_owned(),
        max_snapshot_bytes: 1024 * 1024,
        deadline_ms: 4_000,
        expected_meta: meta,
    }
}

#[test]
fn full_scan_roundtrip_over_scm_rights() {
    let store = empty_store("roundtrip");
    let worker = WorkerProcess::spawn("roundtrip", &store, None);
    let (_path, fd) = fixture(
        "roundtrip",
        b"the quick brown fixture jumps over the lazy test",
    );

    let response = worker
        .endpoint()
        .scan(&fd, &request(meta_of(&fd)))
        .expect("scan exchange");
    match response {
        WorkerResponse::Scanned {
            evidence,
            sha256,
            ssdeep,
            size,
            index_epoch,
            feature_schema,
            ..
        } => {
            assert_eq!(evidence.decision, komainu_av_core::Decision::Unknown);
            assert!(sha256.starts_with("sha256:"));
            assert!(ssdeep.contains(':'));
            assert_eq!(size, 48);
            assert_eq!(index_epoch, 0);
            assert_eq!(feature_schema, komainu_av_ml::FEATURE_SCHEMA);
        }
        other => panic!("expected Scanned, got {other:?}"),
    }
}

#[test]
fn toctou_metadata_change_is_rejected() {
    let store = empty_store("toctou");
    let worker = WorkerProcess::spawn("toctou", &store, None);
    let (path, fd) = fixture("toctou", b"original content");
    let expected = meta_of(&fd);

    // Rewrite the file between the daemon-side fstat and the worker scan:
    // different size (and mtime) must surface as SNAPSHOT_INCONSISTENT,
    // never as a clean scan.
    std::fs::write(&path, b"rewritten content that differs").expect("rewrite");

    match worker.endpoint().scan(&fd, &request(expected)) {
        Err(WorkerError::Reported { code, .. }) => {
            assert_eq!(code, WorkerErrorCode::SnapshotInconsistent);
        }
        other => panic!("expected SnapshotInconsistent, got {other:?}"),
    }
}

#[test]
fn wrong_peer_uid_is_refused() {
    let store = empty_store("peeruid");
    // UID 424242 does not belong to the test process; the worker must
    // refuse the request (spec §10 peer credentials).
    let worker = WorkerProcess::spawn("peeruid", &store, Some(424_242));
    let (_path, fd) = fixture("peeruid", b"content");

    match worker.endpoint().scan(&fd, &request(meta_of(&fd))) {
        Err(WorkerError::MismatchedRequest { .. } | WorkerError::Protocol(_)) => {}
        other => panic!("expected refusal, got {other:?}"),
    }
}

#[test]
fn oversized_object_is_refused() {
    let store = empty_store("toobig");
    let worker = WorkerProcess::spawn("toobig", &store, None);
    let (_path, fd) = fixture("toobig", &[7u8; 8192]);
    let mut req = request(meta_of(&fd));
    req.max_snapshot_bytes = 1024;

    match worker.endpoint().scan(&fd, &req) {
        Err(WorkerError::Reported { code, .. }) => {
            assert_eq!(code, WorkerErrorCode::SnapshotTooLarge);
        }
        other => panic!("expected SnapshotTooLarge, got {other:?}"),
    }
}

#[test]
fn scan_result_is_deterministic_for_equal_content() {
    let store = empty_store("determinism");
    let worker = WorkerProcess::spawn("determinism", &store, None);
    let (_p1, fd1) = fixture("det-a", b"identical bytes for both descriptors");
    let (_p2, fd2) = fixture("det-b", b"identical bytes for both descriptors");

    let first = worker.endpoint().scan(&fd1, &request(meta_of(&fd1)));
    let second = worker.endpoint().scan(&fd2, &request(meta_of(&fd2)));
    match (first, second) {
        (
            Ok(WorkerResponse::Scanned {
                sha256: sha_a,
                ssdeep: ss_a,
                ..
            }),
            Ok(WorkerResponse::Scanned {
                sha256: sha_b,
                ssdeep: ss_b,
                ..
            }),
        ) => {
            assert_eq!(sha_a, sha_b);
            assert_eq!(ss_a, ss_b);
        }
        (a, b) => panic!("both scans must succeed: {a:?} vs {b:?}"),
    }
}

#[test]
fn flush_stdout_guard() {
    // Keeps the Write import meaningful for future buffered assertions.
    let mut sink = Vec::new();
    sink.write_all(b"ok").expect("write");
    assert_eq!(sink, b"ok");
}

fn classify_request(
    id: &str,
    digests: Vec<String>,
    budget_ms: u64,
) -> komainu_av_proto::DigestClassifyRequest {
    komainu_av_proto::DigestClassifyRequest {
        schema_version: SCHEMA_VERSION,
        request_id: id.to_owned(),
        items: digests
            .into_iter()
            .enumerate()
            .map(|(i, ssdeep)| komainu_av_proto::RetroItem {
                ssdeep,
                // Every other file carries an outstanding alarm.
                alarmed: i % 2 == 1,
                first_score: None,
            })
            .collect(),
        score_model: None,
        budget_ms,
    }
}

#[test]
fn digest_batch_answers_a_prefix_within_its_budget() {
    let store = empty_store("classify");
    let worker = WorkerProcess::spawn("classify", &store, None);
    let endpoint = worker.endpoint();
    let digests: Vec<String> = (0..komainu_av_proto::MAX_CLASSIFY_DIGESTS)
        .map(|i| format!("96:abcdefgh{i:04}ijklmnop:abcd{i:04}"))
        .collect();

    // A generous budget classifies everything, in order.
    let full = endpoint
        .classify(
            &classify_request("retro-full", digests.clone(), 1_000),
            Duration::from_secs(5),
        )
        .expect("classified");
    match full {
        WorkerResponse::Classified {
            results,
            index_epoch,
            ..
        } => {
            assert_eq!(results.len(), digests.len());
            assert_eq!(index_epoch, 0);
            assert!(results
                .iter()
                .all(|r| r.evidence.decision == komainu_av_core::Decision::Unknown));
            // Without a bundle there is no store score and only the live
            // decision counts: an outstanding alarm on an UNKNOWN file is
            // withdrawn, a file without one stays unchanged.
            for (i, r) in results.iter().enumerate() {
                assert_eq!(r.store_score, None);
                let expected = if i % 2 == 1 {
                    komainu_av_core::RetroChange::Cleared
                } else {
                    komainu_av_core::RetroChange::Unchanged
                };
                assert_eq!(r.change, expected, "item {i}");
            }
        }
        other => panic!("expected Classified, got {other:?}"),
    }

    // A 1 ms budget still makes progress: at least one digest.
    match endpoint
        .classify(
            &classify_request("retro-tight", digests.clone(), 1),
            Duration::from_secs(5),
        )
        .expect("classified")
    {
        WorkerResponse::Classified { results, .. } => {
            assert!(!results.is_empty() && results.len() <= digests.len());
        }
        other => panic!("expected Classified, got {other:?}"),
    }

    // A malformed digest is refused as a whole batch, never half-answered.
    let bad = endpoint.classify(
        &classify_request(
            "retro-bad",
            vec!["96:abc:def".to_owned(), "x:y:z".to_owned()],
            50,
        ),
        Duration::from_secs(5),
    );
    assert!(
        matches!(
            bad,
            Err(WorkerError::Reported {
                code: WorkerErrorCode::InternalError,
                ..
            })
        ),
        "got {bad:?}"
    );
    let _ = std::fs::remove_dir_all(store.parent().expect("dir"));
}
