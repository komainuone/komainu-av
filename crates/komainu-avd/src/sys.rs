//! Isolated `unsafe` boundary of the privileged daemon: `SCM_RIGHTS`
//! descriptor passing and the raw `fanotify` syscalls (ADR-0001, ADR-0003).
//!
//! # Why `unsafe` is required
//!
//! Neither descriptor-passing control messages nor `fanotify_init`/
//! `fanotify_mark` have safe bindings in the Rust standard library, and
//! spec §4 requires exactly these two mechanisms: a pre-execution hook
//! (`FAN_OPEN_EXEC_PERM` permission events) and handing the event's file
//! descriptor to the scanner worker without a path lookup (TOCTOU).
//!
//! # Safety argument
//!
//! - Every raw pointer dereference lives in this file and references
//!   kernel-defined fixed layouts (`fanotify_event_metadata`,
//!   `fanotify_response`, `cmsghdr`) or caller-owned buffers sized with
//!   `CMSG_SPACE`.
//! - Event buffers are read with a single `read()` into a fixed-size array,
//!   every record of the read is validated (`vers`, `metadata_len`, `event_len`)
//!   and handed on: a skipped permission event would hold its process forever.
//! - Descriptors from events become [`OwnedFd`] exactly once and are closed
//!   by ownership; the response write happens before the fd is dropped.
//! - The daemon contains no parsing of file *content* here — the fd is only
//!   stat-ed, hashed for cache identity and forwarded (spec §4).

use std::io;
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
use std::os::unix::ffi::OsStrExt;
use std::os::unix::net::UnixStream;
use std::path::Path;

/// Sends `bytes` together with `fd` in one `sendmsg` call (`SCM_RIGHTS`).
///
/// # Errors
///
/// I/O errors from `sendmsg`, or a short send (the descriptor is tied to
/// the first bytes, so a partial send is an error, not a retryable state).
pub fn send_with_fd(stream: &UnixStream, bytes: &[u8], fd: &OwnedFd) -> io::Result<()> {
    // SAFETY: cmsg_buffer is CMSG_SPACE(sizeof one c_int) bytes large, as
    // required by cmsg(3).
    let mut cmsg_buffer = {
        let space = unsafe { libc::CMSG_SPACE(std::mem::size_of::<libc::c_int>() as u32) };
        vec![0u8; space as usize]
    };

    // SAFETY: msghdr zero-initialized; iov references the caller's buffer
    // immutably for the duration of the call.
    let mut msg: libc::msghdr = unsafe { std::mem::zeroed() };
    let mut iov = libc::iovec {
        iov_base: bytes.as_ptr() as *mut libc::c_void,
        iov_len: bytes.len(),
    };
    msg.msg_iov = &mut iov;
    msg.msg_iovlen = 1;
    msg.msg_control = cmsg_buffer.as_mut_ptr().cast();
    msg.msg_controllen = cmsg_buffer.len();

    // SAFETY: cmsg points into msg.msg_control with CMSG_SPACE room.
    let cmsg = unsafe { libc::CMSG_FIRSTHDR(&msg) };
    // SAFETY: writing the standard SOL_SOCKET/SCM_RIGHTS header and one int.
    unsafe {
        (*cmsg).cmsg_level = libc::SOL_SOCKET;
        (*cmsg).cmsg_type = libc::SCM_RIGHTS;
        (*cmsg).cmsg_len = libc::CMSG_LEN(std::mem::size_of::<libc::c_int>() as u32) as usize;
        *(libc::CMSG_DATA(cmsg) as *mut libc::c_int) = fd.as_raw_fd();
    }

    // SAFETY: socket fd from a live UnixStream; msg fully initialized.
    let sent = unsafe { libc::sendmsg(stream.as_raw_fd(), &msg, libc::MSG_NOSIGNAL) };
    if sent < 0 {
        return Err(io::Error::last_os_error());
    }
    if sent as usize != bytes.len() {
        return Err(io::Error::new(
            io::ErrorKind::WriteZero,
            "short send with SCM_RIGHTS; the whole frame must be sent at once",
        ));
    }
    Ok(())
}

/// Reads the peer credentials via `SO_PEERCRED` (kernel-guaranteed).
///
/// # Errors
///
/// I/O errors from `getsockopt`.
pub fn peer_credentials(stream: &UnixStream) -> io::Result<(i32, u32, u32)> {
    let mut ucred = libc::ucred {
        pid: 0,
        uid: 0,
        gid: 0,
    };
    let mut len = std::mem::size_of::<libc::ucred>() as libc::socklen_t;
    // SAFETY: socket fd from a live UnixStream; ucred out-buffer is sized
    // to sizeof(ucred) and len carries the size in and out.
    let status = unsafe {
        libc::getsockopt(
            stream.as_raw_fd(),
            libc::SOL_SOCKET,
            libc::SO_PEERCRED,
            &mut ucred as *mut libc::ucred as *mut libc::c_void,
            &mut len,
        )
    };
    if status != 0 {
        return Err(io::Error::last_os_error());
    }
    Ok((ucred.pid, ucred.uid, ucred.gid))
}

/// What one fanotify mark covers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MarkKind {
    /// The mount containing the path (`FAN_MARK_MOUNT`), only in the
    /// daemon's own mount namespace.
    Mount,
    /// The whole filesystem of the path (`FAN_MARK_FILESYSTEM`): every
    /// mount of that superblock, in every mount namespace.
    Filesystem,
}

/// A live fanotify permission-event group.
pub struct FanotifyGroup {
    fd: OwnedFd,
}

/// One raw permission event read from the group.
pub struct RawEvent {
    /// Event mask (`FAN_OPEN_EXEC_PERM` or `FAN_Q_OVERFLOW`).
    pub mask: u64,
    /// Process id that triggered the event (`0` for overflow events).
    pub pid: i32,
    /// The open descriptor of the executed file, when the event carries one
    /// (`FAN_NOFD` for overflow events becomes `None`).
    pub fd: Option<OwnedFd>,
}

/// Read buffer for one `read()` of the group: room for 170 metadata
/// records (24 bytes each, no info records are requested).
const EVENT_BUFFER_BYTES: usize = 4096;

/// One fixed-layout record of a fanotify read buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EventRecord {
    /// Event mask.
    pub mask: u64,
    /// Triggering process id.
    pub pid: i32,
    /// Event descriptor number, `FAN_NOFD` for overflow events.
    pub fd: i32,
}

/// A malformed read buffer: the records before the bad one are kept so
/// their descriptors can still be owned and closed.
#[derive(Debug)]
pub struct ParseError {
    /// Records parsed before the malformed one.
    pub valid: Vec<EventRecord>,
    /// What was wrong.
    pub error: io::Error,
}

impl ParseError {
    fn new(valid: Vec<EventRecord>, detail: &str) -> Self {
        Self {
            valid,
            error: io::Error::new(io::ErrorKind::InvalidData, detail.to_owned()),
        }
    }
}

/// Splits the bytes of one `read()` into **all** event records it holds
/// (the `FAN_EVENT_OK` / `FAN_EVENT_NEXT` walk of fanotify(7)).
///
/// # Errors
///
/// [`ParseError`] for a truncated record, a wrong metadata version, an
/// `event_len`/`metadata_len` outside the buffer, or an invalid negative
/// descriptor; it carries the records parsed so far.
pub fn parse_event_records(buf: &[u8]) -> Result<Vec<EventRecord>, ParseError> {
    let meta_len = std::mem::size_of::<libc::fanotify_event_metadata>();
    let mut records = Vec::new();
    let mut offset = 0;
    while offset < buf.len() {
        let rest = &buf[offset..];
        if rest.len() < meta_len {
            return Err(ParseError::new(records, "short fanotify event read"));
        }
        // SAFETY: at least `meta_len` bytes remain; read_unaligned copies
        // the kernel-defined plain-integer layout out of the byte buffer
        // without an alignment requirement.
        let meta: libc::fanotify_event_metadata =
            unsafe { std::ptr::read_unaligned(rest.as_ptr().cast()) };
        if meta.vers != libc::FANOTIFY_METADATA_VERSION {
            return Err(ParseError::new(
                records,
                "unexpected fanotify metadata version",
            ));
        }
        let metadata_len = meta.metadata_len as usize;
        let event_len = meta.event_len as usize;
        if metadata_len < meta_len || event_len < metadata_len || event_len > rest.len() {
            return Err(ParseError::new(
                records,
                "fanotify event length outside the read buffer",
            ));
        }
        if meta.fd < 0 && meta.fd != libc::FAN_NOFD {
            return Err(ParseError::new(
                records,
                "unexpected negative fanotify descriptor",
            ));
        }
        records.push(EventRecord {
            mask: meta.mask,
            pid: meta.pid,
            fd: meta.fd,
        });
        offset += event_len;
    }
    Ok(records)
}

impl FanotifyGroup {
    /// Initializes a permission-event group with mount marks on `marks`
    /// (explicit `--mark` paths and tests).
    ///
    /// Requires `CAP_SYS_ADMIN`; the failure mode is a normal `io::Error`
    /// the caller reports through doctor and protection state.
    ///
    /// # Errors
    ///
    /// `fanotify_init` or `fanotify_mark` failures.
    pub fn arm(marks: &[&Path]) -> io::Result<Self> {
        let group = Self::init()?;
        for path in marks {
            group.add_mark(path, MarkKind::Mount)?;
        }
        Ok(group)
    }

    /// Initializes an unmarked permission-event group.
    ///
    /// # Errors
    ///
    /// `fanotify_init` failures (requires `CAP_SYS_ADMIN`).
    pub fn init() -> io::Result<Self> {
        // FAN_CLASS_CONTENT: permission events, decisions before the
        // operation proceeds. No FAN_UNLIMITED_QUEUE: an overflowing queue
        // must be visible (SensorOverflow), not silently unbounded.
        // SAFETY: plain syscall with constant flags; the result is checked.
        let fd = unsafe {
            libc::fanotify_init(
                libc::FAN_CLOEXEC | libc::FAN_CLASS_CONTENT,
                (libc::O_RDONLY | libc::O_LARGEFILE | libc::O_CLOEXEC) as u32,
            )
        };
        if fd < 0 {
            return Err(io::Error::last_os_error());
        }
        // SAFETY: init returned a fresh owned descriptor.
        Ok(Self {
            fd: unsafe { OwnedFd::from_raw_fd(fd) },
        })
    }

    /// Adds an exec-permission mark on `path`: the mount containing it
    /// ([`MarkKind::Mount`]) or its whole filesystem ([`MarkKind::Filesystem`],
    /// every mount of the superblock in every mount namespace, Linux 4.20+).
    ///
    /// # Errors
    ///
    /// `fanotify_mark` failures; `EINVAL` on kernels without filesystem marks.
    pub fn add_mark(&self, path: &Path, kind: MarkKind) -> io::Result<()> {
        let flag = match kind {
            MarkKind::Mount => libc::FAN_MARK_MOUNT,
            MarkKind::Filesystem => libc::FAN_MARK_FILESYSTEM,
        };
        let mut cpath = path.as_os_str().as_bytes().to_vec();
        if cpath.contains(&0) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "mark path contains a NUL byte",
            ));
        }
        cpath.push(0);
        // SAFETY: the path buffer is NUL-terminated (no interior NUL, checked
        // above) and outlives the call; the group fd is owned by `self`.
        let status = unsafe {
            libc::fanotify_mark(
                self.fd.as_raw_fd(),
                libc::FAN_MARK_ADD | flag,
                libc::FAN_OPEN_EXEC_PERM,
                libc::AT_FDCWD,
                cpath.as_ptr().cast(),
            )
        };
        if status != 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(())
    }

    /// Blocks until events arrive and returns **every** event of the read.
    ///
    /// One `read()` of a fanotify group returns as many whole events as fit
    /// into the buffer. Each permission event among them already holds its
    /// process in `execve` until it is answered, so none may be skipped: an
    /// event that is read but never answered blocks that process until the
    /// group is closed (found on the first production host, 8. 12. 2026: the
    /// first version answered only the first event of a read and execs hung
    /// under concurrent load).
    ///
    /// # Errors
    ///
    /// I/O errors from `read`; `InvalidData` for a malformed buffer (the
    /// caller then stops the daemon, closing the group releases every
    /// pending event).
    pub fn read_events(&self) -> io::Result<Vec<RawEvent>> {
        let mut buffer = [0u8; EVENT_BUFFER_BYTES];
        let read = loop {
            // SAFETY: single read into a fixed buffer from the group fd; the
            // kernel writes whole fanotify_event_metadata records.
            let n = unsafe {
                libc::read(
                    self.fd.as_raw_fd(),
                    buffer.as_mut_ptr().cast(),
                    buffer.len(),
                )
            };
            if n < 0 {
                let err = io::Error::last_os_error();
                if err.kind() == io::ErrorKind::Interrupted {
                    continue;
                }
                return Err(err);
            }
            break n as usize;
        };
        if read == 0 {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "fanotify group closed",
            ));
        }
        let (raw_records, parse_err) = match parse_event_records(&buffer[..read]) {
            Ok(records) => (records, None),
            Err(err) => (err.valid, Some(err.error)),
        };
        // Descriptors become OwnedFd before any error is returned, so a
        // malformed tail never leaks the descriptors of the valid head.
        let events: Vec<RawEvent> = raw_records
            .into_iter()
            .map(|record| RawEvent {
                mask: record.mask,
                pid: record.pid,
                fd: if record.fd < 0 {
                    None
                } else {
                    // SAFETY: the kernel handed us this non-negative
                    // descriptor with the event; ownership moves to OwnedFd
                    // and is closed exactly once.
                    Some(unsafe { OwnedFd::from_raw_fd(record.fd) })
                },
            })
            .collect();
        if let Some(err) = parse_err {
            drop(events);
            return Err(err);
        }
        Ok(events)
    }

    /// Answers a permission event (`FAN_ALLOW` / `FAN_DENY`).
    ///
    /// Must be called exactly once per permission event, before the fd is
    /// dropped (the response references the event fd number).
    ///
    /// # Errors
    ///
    /// I/O errors from `write`.
    pub fn respond(&self, event_fd: i32, allow: bool) -> io::Result<()> {
        let response = libc::fanotify_response {
            fd: event_fd,
            response: if allow {
                libc::FAN_ALLOW
            } else {
                libc::FAN_DENY
            },
        };
        let written = loop {
            // SAFETY: single write of the fixed fanotify_response layout.
            let n = unsafe {
                libc::write(
                    self.fd.as_raw_fd(),
                    &response as *const libc::fanotify_response as *const libc::c_void,
                    std::mem::size_of::<libc::fanotify_response>(),
                )
            };
            if n < 0 {
                let err = io::Error::last_os_error();
                if err.kind() == io::ErrorKind::Interrupted {
                    continue;
                }
                return Err(err);
            }
            break n as usize;
        };
        if written != std::mem::size_of::<libc::fanotify_response>() {
            return Err(io::Error::new(
                io::ErrorKind::WriteZero,
                "short fanotify response write",
            ));
        }
        Ok(())
    }
}

/// Best-effort free-space probe for the doctor check (statfs).
///
/// # Errors
///
/// I/O errors from `statfs`.
pub fn free_bytes(path: &Path) -> io::Result<u64> {
    let mut cpath = path.as_os_str().as_bytes().to_vec();
    cpath.push(0);
    let mut stat: libc::statfs = unsafe { std::mem::zeroed() };
    // SAFETY: statfs writes into the sized-out struct; path is NUL
    // terminated.
    let status = unsafe { libc::statfs(cpath.as_ptr().cast(), &mut stat) };
    if status != 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(stat.f_bavail as u64 * stat.f_bsize as u64)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn encode_record(meta: libc::fanotify_event_metadata, extra: &[u8]) -> Vec<u8> {
        let size = std::mem::size_of::<libc::fanotify_event_metadata>();
        let mut out = Vec::with_capacity(size + extra.len());
        // SAFETY: fanotify_event_metadata is a plain-old-data C struct.
        let bytes =
            unsafe { std::slice::from_raw_parts(std::ptr::from_ref(&meta).cast::<u8>(), size) };
        out.extend_from_slice(bytes);
        out.extend_from_slice(extra);
        out
    }

    fn meta(mask: u64, fd: i32, pid: i32) -> libc::fanotify_event_metadata {
        let size = std::mem::size_of::<libc::fanotify_event_metadata>();
        libc::fanotify_event_metadata {
            event_len: size as u32,
            vers: libc::FANOTIFY_METADATA_VERSION,
            reserved: 0,
            metadata_len: size as u16,
            mask,
            fd,
            pid,
        }
    }

    #[test]
    fn parse_event_records_reads_every_record_from_one_buffer() {
        let mut buf = Vec::new();
        buf.extend(encode_record(meta(libc::FAN_OPEN_EXEC_PERM, 11, 1001), &[]));
        // Record with trailing info bytes (event_len > metadata_len).
        let mut with_info = meta(libc::FAN_OPEN_EXEC_PERM, 12, 1002);
        with_info.event_len += 8;
        buf.extend(encode_record(with_info, &[0u8; 8]));
        // Queue overflow event carrying FAN_NOFD.
        buf.extend(encode_record(
            meta(libc::FAN_Q_OVERFLOW, libc::FAN_NOFD, 0),
            &[],
        ));
        buf.extend(encode_record(meta(libc::FAN_OPEN_EXEC_PERM, 13, 1003), &[]));

        let parsed = parse_event_records(&buf).expect("all four records parse");
        assert_eq!(
            parsed,
            vec![
                EventRecord {
                    mask: libc::FAN_OPEN_EXEC_PERM,
                    pid: 1001,
                    fd: 11,
                },
                EventRecord {
                    mask: libc::FAN_OPEN_EXEC_PERM,
                    pid: 1002,
                    fd: 12,
                },
                EventRecord {
                    mask: libc::FAN_Q_OVERFLOW,
                    pid: 0,
                    fd: libc::FAN_NOFD,
                },
                EventRecord {
                    mask: libc::FAN_OPEN_EXEC_PERM,
                    pid: 1003,
                    fd: 13,
                },
            ]
        );
    }

    #[test]
    fn parse_event_records_empty_buffer_is_ok() {
        assert_eq!(parse_event_records(&[]).expect("empty"), Vec::new());
    }

    #[test]
    fn parse_event_records_malformed_tail_preserves_valid_head() {
        let mut buf = encode_record(meta(libc::FAN_OPEN_EXEC_PERM, 21, 2001), &[]);
        buf.extend_from_slice(&[0u8; 7]);
        let err = parse_event_records(&buf).expect_err("truncated tail must fail");
        assert_eq!(err.error.kind(), io::ErrorKind::InvalidData);
        assert_eq!(
            err.valid,
            vec![EventRecord {
                mask: libc::FAN_OPEN_EXEC_PERM,
                pid: 2001,
                fd: 21,
            }]
        );
    }

    #[test]
    fn parse_event_records_rejects_bad_version_lengths_and_fd() {
        let head = encode_record(meta(libc::FAN_OPEN_EXEC_PERM, 31, 3001), &[]);

        let mut bad_vers = meta(libc::FAN_OPEN_EXEC_PERM, 32, 3002);
        bad_vers.vers = libc::FANOTIFY_METADATA_VERSION.wrapping_add(1);
        let mut buf = head.clone();
        buf.extend(encode_record(bad_vers, &[]));
        let err = parse_event_records(&buf).expect_err("wrong version");
        assert_eq!(err.valid.len(), 1);

        let mut bad_len = meta(libc::FAN_OPEN_EXEC_PERM, 32, 3002);
        bad_len.event_len = 8;
        let mut buf = head.clone();
        buf.extend(encode_record(bad_len, &[]));
        let err = parse_event_records(&buf).expect_err("short event_len");
        assert_eq!(err.valid.len(), 1);

        let mut huge_len = meta(libc::FAN_OPEN_EXEC_PERM, 32, 3002);
        huge_len.event_len = 1024;
        let mut buf = head.clone();
        buf.extend(encode_record(huge_len, &[]));
        let err = parse_event_records(&buf).expect_err("overflowing event_len");
        assert_eq!(err.valid.len(), 1);

        let mut bad_meta_len = meta(libc::FAN_OPEN_EXEC_PERM, 32, 3002);
        bad_meta_len.metadata_len = 4;
        let mut buf = head.clone();
        buf.extend(encode_record(bad_meta_len, &[]));
        let err = parse_event_records(&buf).expect_err("short metadata_len");
        assert_eq!(err.valid.len(), 1);

        let bad_fd = meta(libc::FAN_OPEN_EXEC_PERM, -2, 3002);
        let mut buf = head;
        buf.extend(encode_record(bad_fd, &[]));
        let err = parse_event_records(&buf).expect_err("invalid negative fd");
        assert_eq!(err.valid.len(), 1);
    }
}
