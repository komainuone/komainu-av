//! Isolated `unsafe` boundary for receiving file descriptors over a Unix
//! stream socket via `SCM_RIGHTS` ancillary data (ADR-0003).
//!
//! # Why `unsafe` is required
//!
//! The Rust standard library can send and receive bytes on Unix sockets but
//! has no stable API for control messages (`sendmsg`/`recvmsg` with
//! `SCM_RIGHTS`). Passing the scanned file descriptor from the daemon to
//! this worker is a spec §4 requirement (fd, never a path), so this module
//! wraps the two raw syscalls and keeps every raw pointer dereference in
//! this single file.
//!
//! # Safety argument
//!
//! - The `msghdr`/`cmsghdr` structures are zero-initialized and every field
//!   is either set from checked Rust values or left null.
//! - The control buffer is sized with `CMSG_SPACE(sizeof(c_int))`, matching
//!   exactly one descriptor; `MSG_CTRUNC` is treated as an error so a peer
//!   trying to smuggle more control data than expected fails loudly.
//! - At most one received descriptor is kept (ownership moves to
//!   [`OwnedFd`]); any extra descriptors in the same control message are
//!   closed immediately instead of leaking.
//! - The iovec points at an immutable borrow of the caller's buffer for
//!   `sendmsg`, and at a preallocated owned buffer for `recvmsg`.

use std::io;
use std::os::fd::{FromRawFd, OwnedFd};
use std::os::unix::net::UnixStream;

/// Identity of the connecting peer, obtained with `SO_PEERCRED`
/// (kernel-guaranteed, not forgeable).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PeerCredentials {
    /// Process id of the peer.
    pub pid: i32,
    /// User id of the peer.
    pub uid: u32,
    /// Group id of the peer.
    pub gid: u32,
}

/// Receives one descriptor together with the first bytes of the message.
///
/// Returns the bytes received in this call (a prefix of the client's frame)
/// and the descriptor, when the peer attached one. Stream sockets do not
/// preserve message boundaries, so the caller must keep reading until the
/// client's length prefix is satisfied; ancillary data always arrives with
/// the first bytes of the send.
///
/// # Errors
///
/// - I/O errors from `recvmsg`,
/// - [`io::ErrorKind::InvalidData`] when the control data is truncated
///   (`MSG_CTRUNC`) or malformed,
/// - [`io::ErrorKind::WouldBlock`] when the socket is non-blocking and no
///   data arrived.
pub fn recv_with_fd(stream: &UnixStream) -> io::Result<(Vec<u8>, Option<OwnedFd>)> {
    use std::os::unix::io::AsRawFd;

    const BUF_CAPACITY: usize = 65_536;
    let mut buffer = vec![0u8; BUF_CAPACITY];

    // SAFETY: cmsg_buffer is CMSG_SPACE(sizeof one c_int) bytes large, as
    // required by cmsg(3); recvmsg writes only within these bounds.
    let mut cmsg_buffer = {
        let space = unsafe { libc::CMSG_SPACE(std::mem::size_of::<libc::c_int>() as u32) };
        vec![0u8; space as usize]
    };

    // SAFETY: msghdr is zero-initialized; all pointers reference live
    // caller-owned storage for the duration of the recvmsg call.
    let mut msg: libc::msghdr = unsafe { std::mem::zeroed() };
    let mut iov = libc::iovec {
        iov_base: buffer.as_mut_ptr().cast(),
        iov_len: buffer.len(),
    };
    msg.msg_iov = &mut iov;
    msg.msg_iovlen = 1;
    msg.msg_control = cmsg_buffer.as_mut_ptr().cast();
    msg.msg_controllen = cmsg_buffer.len();

    // SAFETY: socket fd comes from a live UnixStream; msg is fully
    // initialized above.
    let received = unsafe { libc::recvmsg(stream.as_raw_fd(), &mut msg, 0) };
    if received < 0 {
        return Err(io::Error::last_os_error());
    }
    if msg.msg_flags & libc::MSG_CTRUNC != 0 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "ancillary data truncated; refusing the message",
        ));
    }

    let mut received_fd: Option<OwnedFd> = None;
    let mut extra_fds: Vec<libc::c_int> = Vec::new();

    // SAFETY: walking the control buffer with CMSG_FIRSTHDR/CMSG_NXTHDR is
    // the documented cmsg(3) protocol; controllen was set by the kernel.
    let mut cmsg = unsafe { libc::CMSG_FIRSTHDR(&msg) };
    while !cmsg.is_null() {
        // SAFETY: cmsg points into cmsg_buffer, within bounds validated by
        // the kernel through controllen.
        let (level, kind, len) =
            unsafe { ((*cmsg).cmsg_level, (*cmsg).cmsg_type, (*cmsg).cmsg_len) };
        if level == libc::SOL_SOCKET && kind == libc::SCM_RIGHTS {
            let data_len = len - unsafe { libc::CMSG_LEN(0) } as usize;
            let fd_count = data_len / std::mem::size_of::<libc::c_int>();
            // SAFETY: CMSG_DATA points to the descriptors inside the
            // validated control message.
            let data = unsafe { libc::CMSG_DATA(cmsg) } as *const libc::c_int;
            for i in 0..fd_count {
                // SAFETY: data + i stays within the control message because
                // fd_count was derived from its length.
                let fd = unsafe { *data.add(i) };
                if received_fd.is_none() {
                    // Ownership of this fresh descriptor moves to OwnedFd.
                    received_fd = Some(unsafe { OwnedFd::from_raw_fd(fd) });
                } else {
                    extra_fds.push(fd);
                }
            }
        }
        // SAFETY: cmsg iteration per cmsg(3).
        cmsg = unsafe { libc::CMSG_NXTHDR(&msg, cmsg) };
    }
    for fd in extra_fds {
        // SAFETY: fd is a raw descriptor we own and deliberately close.
        unsafe { libc::close(fd) };
    }

    buffer.truncate(received as usize);
    Ok((buffer, received_fd))
}

/// Sends `bytes` together with `fd` in one `sendmsg` call (`SCM_RIGHTS`).
///
/// # Errors
///
/// I/O errors from `sendmsg`.
pub fn send_with_fd(stream: &UnixStream, bytes: &[u8], fd: &OwnedFd) -> io::Result<()> {
    use std::os::unix::io::AsRawFd;

    // SAFETY: cmsg_buffer is CMSG_SPACE(sizeof one c_int) bytes large.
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

    // SAFETY: cmsg points into msg.msg_control which has CMSG_SPACE room.
    let cmsg = unsafe { libc::CMSG_FIRSTHDR(&msg) };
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
        // SCM_RIGHTS delivery is tied to the first bytes of this send; a
        // partial send would leave the descriptor attached to an ambiguous
        // prefix. Treat it as an error the caller must retry whole.
        return Err(io::Error::new(
            io::ErrorKind::WriteZero,
            "short send with SCM_RIGHTS; the whole frame must be sent at once",
        ));
    }
    Ok(())
}

/// Reads the peer credentials of a connected Unix stream socket using
/// `SO_PEERCRED` (`getsockopt` with a `ucred` buffer; kernel-guaranteed,
/// not forgeable). Part of this module's isolated `unsafe` surface because
/// the std `peer_cred` API is not stable on this toolchain.
///
/// # Errors
///
/// I/O errors from `getsockopt`.
pub fn peer_credentials(stream: &UnixStream) -> io::Result<PeerCredentials> {
    use std::os::unix::io::AsRawFd;

    let mut ucred: libc::ucred = libc::ucred {
        pid: 0,
        uid: 0,
        gid: 0,
    };
    let mut len = std::mem::size_of::<libc::ucred>() as libc::socklen_t;
    // SAFETY: socket fd comes from a live UnixStream; ucred out-buffer is
    // sized to sizeof(ucred) and len carries that size in and out.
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
    Ok(PeerCredentials {
        pid: ucred.pid,
        uid: ucred.uid,
        gid: ucred.gid,
    })
}
