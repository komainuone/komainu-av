//! Accept loop of the scanner worker: one request per connection, framed
//! JSON, descriptor via `SCM_RIGHTS`, peer credential check. Besides scan
//! jobs the worker answers retro rescan batches of digests (no descriptor).

use std::io::Read;
use std::os::fd::OwnedFd;
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::{Duration, Instant};

use komainu_av_proto::{
    frame, DigestClassifyRequest, WorkerErrorCode, WorkerInbound, WorkerRequest, WorkerResponse,
    SCHEMA_VERSION,
};

use crate::{classify_digests_shared, scan_fd_shared, sys, ScanContext};

/// How long the worker waits for a request frame on an accepted connection
/// before dropping it.
const REQUEST_READ_TIMEOUT: Duration = Duration::from_secs(30);

/// Bounded backlog between the accept thread and the scanner worker threads.
const WORKER_QUEUE_CAP: usize = 64;

/// Number of concurrent worker threads serving scan and retro jobs over the
/// shared read-only `Arc<ReferenceView>` (capped at 4 to keep transient scan
/// buffers tiny under `MemoryMax=2G`).
fn worker_thread_count() -> usize {
    std::thread::available_parallelism()
        .map(|n| n.get().clamp(2, 4))
        .unwrap_or(2)
}

/// Errors terminating the worker process (fatal infrastructure problems).
#[derive(Debug, thiserror::Error)]
pub enum ServerError {
    /// The socket path exists but is not a socket, or binding failed.
    #[error("cannot listen on {path}: {source}")]
    Bind {
        /// The socket path.
        path: PathBuf,
        /// The underlying I/O error.
        source: std::io::Error,
    },
    /// A fatal store problem.
    #[error("reference store error: {0}")]
    Store(String),
}

/// Configuration for the accept loop.
pub struct ServerConfig {
    /// Socket path to bind (replaces a stale socket file).
    pub socket_path: PathBuf,
    /// Peer UID required for requests; `None` accepts any local peer
    /// (tests). Production sets this to the daemon's UID (root).
    pub required_peer_uid: Option<u32>,
}

/// Serves requests until the process is stopped.
///
/// # Errors
///
/// Returns [`ServerError`] on fatal setup problems; per-connection errors
/// are answered to the peer and logged to stderr, they do not stop the
/// loop.
pub fn serve(config: ServerConfig, context: &mut ScanContext) -> Result<(), ServerError> {
    let listener = bind_socket(&config.socket_path)?;
    let workers = worker_thread_count();
    eprintln!(
        "komainu-av-scanner: listening on {} (epoch {}, {} workers)",
        config.socket_path.display(),
        context.view_mut().map(|v| v.epoch).unwrap_or(0),
        workers,
    );

    let shared = Mutex::new(context);
    let (tx, rx) = std::sync::mpsc::sync_channel::<UnixStream>(WORKER_QUEUE_CAP);
    let rx = Mutex::new(rx);

    std::thread::scope(|scope| {
        for idx in 0..workers {
            let shared = &shared;
            let rx = &rx;
            let required_peer_uid = config.required_peer_uid;
            let _ = std::thread::Builder::new()
                .name(format!("komainu-av-scan-{idx}"))
                .spawn_scoped(scope, move || {
                    let mut buf = vec![0u8; crate::CHUNK_BYTES];
                    loop {
                        let next = match rx.lock() {
                            Ok(guard) => guard.recv(),
                            Err(_) => break,
                        };
                        let Ok(stream) = next else {
                            break;
                        };
                        if let Err(err) =
                            handle_connection(stream, shared, required_peer_uid, &mut buf)
                        {
                            eprintln!("komainu-av-scanner: connection failed: {err}");
                        }
                    }
                });
        }

        for connection in listener.incoming() {
            let stream = match connection {
                Ok(stream) => stream,
                Err(err) => {
                    eprintln!("komainu-av-scanner: accept failed: {err}");
                    continue;
                }
            };
            if tx.send(stream).is_err() {
                break;
            }
        }
        drop(tx);
    });
    Ok(())
}

fn bind_socket(path: &Path) -> Result<UnixListener, ServerError> {
    if path.exists() {
        // A stale socket file from a previous run would block bind; only
        // remove it when it is actually a socket, never arbitrary files.
        use std::os::unix::fs::FileTypeExt;
        match std::fs::symlink_metadata(path) {
            Ok(meta) if meta.file_type().is_socket() => {
                std::fs::remove_file(path).map_err(|source| ServerError::Bind {
                    path: path.to_owned(),
                    source,
                })?;
            }
            Ok(_) => {
                return Err(ServerError::Bind {
                    path: path.to_owned(),
                    source: std::io::Error::new(
                        std::io::ErrorKind::AlreadyExists,
                        "path exists and is not a socket",
                    ),
                });
            }
            Err(source) => {
                return Err(ServerError::Bind {
                    path: path.to_owned(),
                    source,
                });
            }
        }
    }
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).map_err(|source| ServerError::Bind {
            path: path.to_owned(),
            source,
        })?;
    }
    UnixListener::bind(path).map_err(|source| ServerError::Bind {
        path: path.to_owned(),
        source,
    })
}

fn handle_connection(
    mut stream: UnixStream,
    context: &Mutex<&mut ScanContext>,
    required_peer_uid: Option<u32>,
    buf: &mut [u8],
) -> Result<(), String> {
    stream
        .set_read_timeout(Some(REQUEST_READ_TIMEOUT))
        .map_err(|err| format!("set read timeout: {err}"))?;

    let credentials = sys::peer_credentials(&stream).map_err(|err| format!("peer cred: {err}"))?;
    if let Some(uid) = required_peer_uid {
        if credentials.uid != uid {
            let _ = write_error(
                &mut stream,
                "conn-denied",
                WorkerErrorCode::InvalidRequest,
                format!(
                    "peer uid {} is not the permitted uid {uid}",
                    credentials.uid
                ),
            );
            return Err(format!(
                "refused connection from uid {} (pid {})",
                credentials.uid, credentials.pid
            ));
        }
    }

    let (first_bytes, fd) = sys::recv_with_fd(&stream).map_err(|err| format!("recvmsg: {err}"))?;
    let payload = match complete_frame(&mut stream, first_bytes)? {
        Some(payload) => payload,
        None => return Err("connection closed before a full frame arrived".to_owned()),
    };

    let inbound =
        WorkerInbound::from_json(&payload).map_err(|err| format!("bad request JSON: {err}"))?;
    let invalid = |request_id: &str, detail: String| WorkerResponse::Error {
        schema_version: SCHEMA_VERSION,
        request_id: request_id.to_owned(),
        code: WorkerErrorCode::InvalidRequest,
        detail,
    };
    let response = match inbound {
        WorkerInbound::Scan(request) => match request.validate() {
            Err(err) => invalid(&request.request_id, err.to_string()),
            Ok(()) if fd.is_none() => invalid(
                &request.request_id,
                "no file descriptor arrived with the request".to_owned(),
            ),
            Ok(()) => respond_scan(fd.expect("checked above"), &request, context, buf),
        },
        // A retro batch names digests only; a descriptor sent along with
        // it is a protocol violation (it is closed here, unread).
        WorkerInbound::Classify(request) => match request.validate() {
            Err(err) => invalid(&request.request_id, err.to_string()),
            Ok(()) if fd.is_some() => invalid(
                &request.request_id,
                "a digest batch must not carry a file descriptor".to_owned(),
            ),
            Ok(()) => respond_classify(&request, context),
        },
    };

    frame::write_frame(&mut stream, &response).map_err(|err| format!("write response: {err}"))
}

fn respond_classify(
    request: &DigestClassifyRequest,
    context: &Mutex<&mut ScanContext>,
) -> WorkerResponse {
    match classify_digests_shared(request, context, Instant::now()) {
        Ok(response) => response,
        Err((code, detail)) => WorkerResponse::Error {
            schema_version: SCHEMA_VERSION,
            request_id: request.request_id.clone(),
            code,
            detail,
        },
    }
}

fn respond_scan(
    fd: OwnedFd,
    request: &WorkerRequest,
    context: &Mutex<&mut ScanContext>,
    buf: &mut [u8],
) -> WorkerResponse {
    // File takes ownership of the received descriptor; it is closed exactly
    // once when this function returns.
    let file = std::fs::File::from(fd);
    let started = Instant::now();
    match scan_fd_shared(&file, request, context, started, buf) {
        Ok(response) => response,
        Err((code, detail)) => WorkerResponse::Error {
            schema_version: SCHEMA_VERSION,
            request_id: request.request_id.clone(),
            code,
            detail,
        },
    }
}

/// Reads until the client's 4-byte length prefix is satisfied. Ancillary
/// data (the fd) arrives with the first bytes; the rest is plain reads.
fn complete_frame(
    stream: &mut UnixStream,
    first_bytes: Vec<u8>,
) -> Result<Option<Vec<u8>>, String> {
    if first_bytes.len() < frame::FRAME_PREFIX_BYTES {
        return Err("frame prefix shorter than 4 bytes in first recv".to_owned());
    }
    let mut payload_len = [0u8; 4];
    payload_len.copy_from_slice(&first_bytes[..4]);
    let len = u32::from_be_bytes(payload_len) as usize;
    if len > komainu_av_proto::MAX_MESSAGE_BYTES {
        return Err(format!("frame of {len} bytes exceeds the message cap"));
    }
    let mut payload = Vec::with_capacity(len);
    payload.extend_from_slice(&first_bytes[4..]);
    while payload.len() < len {
        let mut chunk = vec![0u8; (len - payload.len()).min(65_536)];
        let read = stream
            .read(&mut chunk)
            .map_err(|err| format!("reading frame body: {err}"))?;
        if read == 0 {
            return Ok(None);
        }
        payload.extend_from_slice(&chunk[..read]);
    }
    Ok(Some(payload))
}

fn write_error(
    stream: &mut UnixStream,
    request_id: &str,
    code: WorkerErrorCode,
    detail: String,
) -> Result<(), String> {
    let response = WorkerResponse::Error {
        schema_version: SCHEMA_VERSION,
        request_id: request_id.to_owned(),
        code,
        detail,
    };
    frame::write_frame(stream, &response).map_err(|err| err.to_string())
}
