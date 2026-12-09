//! Read-only client side of the client ↔ daemon IPC channel (spec §10,
//! ADR-0003), shared by `komainu-av-cli` and `komainu-av-ui` so every local
//! client speaks the exact same framing, validation and socket discovery.
//!
//! The channel is strictly request/response: one [`ClientRequest`] frame
//! in, one [`DaemonResponse`] frame out, connection closed. No client
//! message can trigger an arbitrary action in the daemon and the socket
//! requires no privileges.

use std::os::unix::net::UnixStream;
use std::path::{Path, PathBuf};

use komainu_av_core::KomainuAvConfig;

use crate::{frame, ClientRequest, DaemonResponse, ProtoError};

/// Default daemon IPC socket (matches `komainu-avd.service`).
pub const DEFAULT_SOCKET_PATH: &str = "/run/komainu-av/komainu-avd.sock";

/// Default config path consulted for socket discovery.
pub const DEFAULT_CONFIG_PATH: &str = "/etc/komainu-av/komainu-av.toml";

/// Resolves the daemon socket path: an explicit override wins, then the
/// system config, then [`DEFAULT_SOCKET_PATH`]. A config file that exists
/// but cannot be parsed is deliberately ignored (the client stays usable
/// and falls back to the default path instead of failing).
pub fn socket_path(explicit: Option<&Path>, config_path: &Path) -> PathBuf {
    if let Some(path) = explicit {
        return path.to_path_buf();
    }
    if let Ok(config) = KomainuAvConfig::load(config_path) {
        return config.daemon.ipc_socket;
    }
    PathBuf::from(DEFAULT_SOCKET_PATH)
}

/// Resolves the daemon socket path using [`DEFAULT_CONFIG_PATH`].
pub fn default_socket_path(explicit: Option<&Path>) -> PathBuf {
    socket_path(explicit, Path::new(DEFAULT_CONFIG_PATH))
}

/// Sends one validated [`ClientRequest`] to the daemon over the Unix
/// socket and reads one [`DaemonResponse`] back.
///
/// # Errors
///
/// - [`ProtoError`] from request validation (e.g. bad events limit),
/// - I/O errors (socket missing → daemon not running, connection refused,
///   broken pipe) surfaced as [`ProtoError::Io`],
/// - framing/JSON errors from [`frame`].
pub fn query(socket: &Path, request: &ClientRequest) -> Result<DaemonResponse, ProtoError> {
    request.validate()?;
    let mut stream = UnixStream::connect(socket)?;
    frame::write_frame(&mut stream, request)?;
    let response: DaemonResponse = frame::read_frame_as(&mut stream)?;
    Ok(response)
}

#[cfg(test)]
mod tests {
    use std::io::Write;

    use super::*;
    use crate::frame::encode_frame;

    #[test]
    fn explicit_socket_override_wins() {
        let path = socket_path(
            Some(Path::new("/tmp/override.sock")),
            Path::new("/nonexistent"),
        );
        assert_eq!(path, Path::new("/tmp/override.sock"));
    }

    #[test]
    fn missing_config_falls_back_to_default() {
        let path = socket_path(None, Path::new("/nonexistent/komainu-av.toml"));
        assert_eq!(path, Path::new(DEFAULT_SOCKET_PATH));
    }

    #[test]
    fn query_rejects_invalid_request_before_connecting() {
        let err = query(
            Path::new("/nonexistent/komainu-avd.sock"),
            &ClientRequest::Events { limit: 0 },
        )
        .expect_err("limit 0 must be rejected");
        assert!(matches!(err, ProtoError::InvalidEventsLimit(0)));
    }

    #[test]
    fn query_round_trips_against_a_stub_daemon() {
        let dir = tempfile::tempdir().expect("tempdir");
        let socket_path = dir.path().join("stub.sock");
        let listener = std::os::unix::net::UnixListener::bind(&socket_path).expect("bind");

        let client = std::thread::spawn({
            let socket_path = socket_path.clone();
            move || {
                query(&socket_path, &ClientRequest::Events { limit: 5 })
                    .expect("query should succeed")
            }
        });

        let (mut conn, _) = listener.accept().expect("accept");
        let request: ClientRequest = frame::read_frame_as(&mut conn).expect("read request");
        assert_eq!(request, ClientRequest::Events { limit: 5 });
        let frame = encode_frame(&DaemonResponse::Events(crate::EventsResponse {
            schema_version: crate::SCHEMA_VERSION,
            events: Vec::new(),
        }))
        .expect("encode response");
        conn.write_all(&frame).expect("write response");
        drop(conn);

        match client.join().expect("client thread") {
            DaemonResponse::Events(events) => assert!(events.events.is_empty()),
            other => panic!("unexpected response: {other:?}"),
        }
    }
}
