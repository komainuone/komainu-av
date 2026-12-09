//! Client side of the daemon→worker channel: framed request plus the event
//! descriptor via `SCM_RIGHTS`, framed answer with a hard timeout
//! (ADR-0003). The worker is the only component that inspects file content;
//! this module only forwards the fd and decodes the structured answer.

use std::io::Write;
use std::os::fd::OwnedFd;
use std::os::unix::net::UnixStream;
use std::path::PathBuf;
use std::time::Duration;

use komainu_av_proto::{
    frame, read_frame_as, DigestClassifyRequest, WorkerErrorCode, WorkerRequest, WorkerResponse,
};

/// Failures of one worker exchange; every variant maps to an explicit
/// degraded-evidence path in the gate (spec §5 error row), never to a
/// silent allow.
#[derive(Debug, thiserror::Error)]
pub enum WorkerError {
    /// The worker socket could not be connected (worker down or restarting).
    #[error("cannot connect to scanner worker at {path}: {source}")]
    Connect {
        /// The worker socket path.
        path: PathBuf,
        /// The underlying I/O error.
        source: std::io::Error,
    },
    /// The worker did not answer within the request timeout.
    #[error("scanner worker timed out after {timeout_ms} ms")]
    Timeout {
        /// The configured timeout in milliseconds.
        timeout_ms: u64,
    },
    /// The framed exchange violated the protocol (bad frame, bad JSON,
    /// semantic validation failure).
    #[error("worker protocol error: {0}")]
    Protocol(String),
    /// The worker executed the job and reported a failure.
    #[error("worker reported {code:?}: {detail}")]
    Reported {
        /// The machine-readable worker error code.
        code: WorkerErrorCode,
        /// The worker's detail message.
        detail: String,
    },
    /// The answer belonged to a different request id.
    #[error("worker answered request {answered}, expected {expected}")]
    MismatchedRequest {
        /// The answered request id.
        answered: String,
        /// The expected request id.
        expected: String,
    },
}

/// Where and how to talk to the scanner worker.
#[derive(Debug, Clone)]
pub struct WorkerEndpoint {
    socket_path: PathBuf,
    timeout: Duration,
}

impl WorkerEndpoint {
    /// Creates the endpoint for `socket_path` with a `timeout` per request.
    pub fn new(socket_path: PathBuf, timeout: Duration) -> Self {
        Self {
            socket_path,
            timeout,
        }
    }

    /// The socket path.
    pub fn socket_path(&self) -> &std::path::Path {
        &self.socket_path
    }

    /// Sends one scan job: `request` framed plus `fd` via `SCM_RIGHTS`.
    ///
    /// # Errors
    ///
    /// Every failure mode is a [`WorkerError`]; none is silently ok.
    pub fn scan(
        &self,
        fd: &OwnedFd,
        request: &WorkerRequest,
    ) -> Result<WorkerResponse, WorkerError> {
        let outbound = frame::encode_frame(request)
            .map_err(|err| WorkerError::Protocol(format!("encode request: {err}")))?;
        self.exchange(&outbound, &request.request_id, Some(fd), self.timeout)
    }

    /// Sends one retro rescan batch (digests only, no descriptor). The
    /// answer must be [`WorkerResponse::Classified`]; `timeout` covers the
    /// wait behind a live scan plus the batch budget.
    ///
    /// # Errors
    ///
    /// Every failure mode is a [`WorkerError`]; a scan answer to a batch is
    /// a [`WorkerError::Protocol`].
    pub fn classify(
        &self,
        request: &DigestClassifyRequest,
        timeout: Duration,
    ) -> Result<WorkerResponse, WorkerError> {
        let outbound = frame::encode_frame(request)
            .map_err(|err| WorkerError::Protocol(format!("encode request: {err}")))?;
        let response = self.exchange(&outbound, &request.request_id, None, timeout)?;
        match &response {
            WorkerResponse::Classified { results, .. } if results.len() <= request.items.len() => {
                Ok(response)
            }
            WorkerResponse::Classified { .. } => Err(WorkerError::Protocol(
                "worker classified more items than requested".to_owned(),
            )),
            _ => Err(WorkerError::Protocol(
                "worker answered a digest batch with a scan result".to_owned(),
            )),
        }
    }

    fn exchange(
        &self,
        outbound: &[u8],
        request_id: &str,
        fd: Option<&OwnedFd>,
        timeout: Duration,
    ) -> Result<WorkerResponse, WorkerError> {
        let stream =
            UnixStream::connect(&self.socket_path).map_err(|source| WorkerError::Connect {
                path: self.socket_path.clone(),
                source,
            })?;
        stream
            .set_write_timeout(Some(timeout))
            .map_err(|err| WorkerError::Protocol(format!("set write timeout: {err}")))?;
        stream
            .set_read_timeout(Some(timeout))
            .map_err(|err| WorkerError::Protocol(format!("set read timeout: {err}")))?;

        let mut stream = stream;
        match fd {
            Some(fd) => crate::sys::send_with_fd(&stream, outbound, fd)
                .map_err(|err| WorkerError::Protocol(format!("sendmsg: {err}")))?,
            None => stream
                .write_all(outbound)
                .map_err(|err| WorkerError::Protocol(format!("write request: {err}")))?,
        }
        // Half-close so the worker can rely on EOF for short frames; the
        // response still arrives on the same stream.
        stream
            .shutdown(std::net::Shutdown::Write)
            .map_err(|err| WorkerError::Protocol(format!("shutdown write: {err}")))?;
        // Force-flush any pending error state before reading.
        let _ = stream.flush();

        let response: WorkerResponse = read_frame_as(&mut stream).map_err(|err| match err {
            komainu_av_proto::ProtoError::Io(io_err)
                if io_err.kind() == std::io::ErrorKind::WouldBlock
                    || io_err.kind() == std::io::ErrorKind::TimedOut =>
            {
                WorkerError::Timeout {
                    timeout_ms: timeout.as_millis() as u64,
                }
            }
            other => WorkerError::Protocol(format!("read response: {other}")),
        })?;
        response
            .validate()
            .map_err(|err| WorkerError::Protocol(format!("validate response: {err}")))?;

        if response.request_id() != request_id {
            return Err(WorkerError::MismatchedRequest {
                answered: response.request_id().to_owned(),
                expected: request_id.to_owned(),
            });
        }
        match response {
            WorkerResponse::Error { code, detail, .. } => {
                Err(WorkerError::Reported { code, detail })
            }
            answer => Ok(answer),
        }
    }

    /// Cheap reachability probe (connect only); used by doctor and the
    /// health monitor.
    pub fn reachable(&self) -> bool {
        UnixStream::connect(&self.socket_path).is_ok()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use komainu_av_proto::{FileMeta, SCHEMA_VERSION};

    fn request() -> WorkerRequest {
        WorkerRequest {
            schema_version: SCHEMA_VERSION,
            request_id: "req-w1".to_owned(),
            max_snapshot_bytes: 1024,
            deadline_ms: 500,
            expected_meta: FileMeta {
                dev: 1,
                ino: 2,
                size: 3,
                mtime_ns: 4,
                ctime_ns: 5,
            },
        }
    }

    #[test]
    fn connect_failure_is_explicit() {
        let endpoint = WorkerEndpoint::new(
            PathBuf::from("/nonexistent/komainu-av-scanner-test.sock"),
            Duration::from_millis(100),
        );
        let fd: OwnedFd = std::fs::File::open("/dev/null")
            .expect("open /dev/null")
            .into();
        match endpoint.scan(&fd, &request()) {
            Err(WorkerError::Connect { .. }) => {}
            other => panic!("expected Connect, got {other:?}"),
        }
    }

    #[test]
    fn timeout_when_worker_stays_silent() {
        let dir = std::env::temp_dir().join(format!("sylence-wto-{}", std::process::id()));
        std::fs::create_dir_all(&dir).ok();
        let path = dir.join("silent.sock");
        let _ = std::fs::remove_file(&path);
        let listener = std::os::unix::net::UnixListener::bind(&path).expect("bind");

        let endpoint = WorkerEndpoint::new(path.clone(), Duration::from_millis(150));
        let fd: OwnedFd = std::fs::File::open("/dev/null").expect("open").into();
        let result = endpoint.scan(&fd, &request());

        // Accept the connection but never answer.
        let _accepted = listener.accept();
        match result {
            Err(WorkerError::Timeout { .. }) => {}
            other => panic!("expected Timeout, got {other:?}"),
        }
        drop(listener);
        std::fs::remove_dir_all(&dir).ok();
    }
}
