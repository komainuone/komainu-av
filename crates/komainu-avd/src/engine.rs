//! Execution-event engine abstraction (ADR-0001).
//!
//! The gate logic in [`crate::gate`] talks to the kernel through the
//! [`ExecEngine`] trait only. [`FanotifyEngine`] is the production
//! implementation; [`MockExecEngine`] exists exclusively for tests and for
//! running the daemon core in unprivileged CI (spec §11: mock code must be
//! clearly separated — this module marks it `test-only` and production
//! `main` never constructs it).

use std::collections::VecDeque;
use std::io;
use std::os::fd::OwnedFd;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use crate::mounts::MarkTarget;
use crate::sys::{FanotifyGroup, MarkKind, RawEvent};

/// One pre-execution event delivered by the engine.
#[derive(Debug)]
pub struct ExecEvent {
    /// Triggering process id (`0` when unknown).
    pub pid: i32,
    /// The open descriptor of the object being executed. `None` marks a
    /// queue-overflow notification (coverage was lost, spec §11).
    pub fd: Option<OwnedFd>,
}

/// True when the event mask signals `FAN_Q_OVERFLOW`.
fn is_overflow(mask: u64) -> bool {
    mask & libc::FAN_Q_OVERFLOW != 0
}

/// Thread-safe handle for answering permission events (`FAN_ALLOW` /
/// `FAN_DENY`) from background scan worker threads while the main gate loop
/// continues serving cached executions.
pub trait ExecResponder: Send + Sync {
    /// Answers the permission event identified by `event_fd`.
    ///
    /// # Errors
    ///
    /// I/O errors of the underlying kernel interface.
    fn respond(&self, event_fd: i32, allow: bool) -> io::Result<()>;
}

impl ExecResponder for FanotifyGroup {
    fn respond(&self, event_fd: i32, allow: bool) -> io::Result<()> {
        FanotifyGroup::respond(self, event_fd, allow)
    }
}

/// Source of pre-execution events plus the allow/deny answer channel.
pub trait ExecEngine: Send {
    /// Waits for the next event; `Ok(None)` means the engine is exhausted
    /// (used by tests to end a run deterministically).
    ///
    /// # Errors
    ///
    /// I/O errors of the underlying kernel interface.
    fn next_event(&mut self) -> io::Result<Option<ExecEvent>>;

    /// Answers a permission event identified by `event_fd`.
    ///
    /// # Errors
    ///
    /// I/O errors of the underlying kernel interface.
    fn respond(&mut self, event_fd: i32, allow: bool) -> io::Result<()>;

    /// Optional thread-safe responder allowing [`crate::gate::Gate`] to
    /// dispatch cache-miss scans to background worker threads while cached
    /// executions keep answering immediately on the gate thread.
    fn responder(&self) -> Option<Arc<dyn ExecResponder>> {
        None
    }
}

/// Production engine over a real fanotify group (`FAN_OPEN_EXEC_PERM`).
///
/// One `read()` from the group can return multiple events; `pending` holds the
/// remaining events of that batch so every permission event is answered before
/// the next `read()` is issued.
pub struct FanotifyEngine {
    group: Arc<FanotifyGroup>,
    pending: VecDeque<RawEvent>,
}

/// One placed mark, for `komainu-av doctor`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MarkedTarget {
    /// Path the mark was placed on.
    pub path: PathBuf,
    /// Filesystem type (empty for explicit `--mark` paths).
    pub fs_type: String,
    /// Whole filesystem or one mount.
    pub kind: MarkKind,
}

/// What the sensor watches: placed marks and filesystems left unmarked.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SensorCoverage {
    /// Marks in placement order (root first in automatic mode).
    pub marked: Vec<MarkedTarget>,
    /// Filesystems without a mark, with the reason.
    pub unmarked: Vec<(PathBuf, String)>,
}

impl SensorCoverage {
    /// Coverage of explicit mount marks (`--mark`).
    pub fn mounts(paths: &[PathBuf]) -> Self {
        Self {
            marked: paths
                .iter()
                .map(|path| MarkedTarget {
                    path: path.clone(),
                    fs_type: String::new(),
                    kind: MarkKind::Mount,
                })
                .collect(),
            unmarked: Vec::new(),
        }
    }
}

impl FanotifyEngine {
    /// Arms a group with a filesystem mark per target (`mounts::select_targets`).
    ///
    /// A kernel without filesystem marks (`EINVAL`, before Linux 4.20) gets a
    /// mount mark on that path instead, shown as such in the coverage. Any
    /// other failure leaves the filesystem unmarked and reported, except for
    /// the first target (root): without it the daemon does not start.
    ///
    /// # Errors
    ///
    /// `fanotify_init` failures, a failed root mark, or no targets at all.
    pub fn arm_filesystems(targets: &[MarkTarget]) -> io::Result<(Self, SensorCoverage)> {
        let group = FanotifyGroup::init()?;
        let mut coverage = SensorCoverage::default();
        for (i, target) in targets.iter().enumerate() {
            let placed = match group.add_mark(&target.path, MarkKind::Filesystem) {
                Ok(()) => Ok(MarkKind::Filesystem),
                Err(err) if err.raw_os_error() == Some(libc::EINVAL) => group
                    .add_mark(&target.path, MarkKind::Mount)
                    .map(|()| MarkKind::Mount),
                Err(err) => Err(err),
            };
            match placed {
                Ok(kind) => coverage.marked.push(MarkedTarget {
                    path: target.path.clone(),
                    fs_type: target.fs_type.clone(),
                    kind,
                }),
                Err(err) if i == 0 => {
                    return Err(io::Error::new(
                        err.kind(),
                        format!("mark {}: {err}", target.path.display()),
                    ))
                }
                Err(err) => coverage
                    .unmarked
                    .push((target.path.clone(), err.to_string())),
            }
        }
        if coverage.marked.is_empty() {
            return Err(io::Error::new(
                io::ErrorKind::NotFound,
                "no filesystem to mark",
            ));
        }
        Ok((
            Self {
                group: Arc::new(group),
                pending: VecDeque::new(),
            },
            coverage,
        ))
    }

    /// Arms a permission-event group with mount marks on `marks`.
    ///
    /// # Errors
    ///
    /// Propagates `fanotify_init`/`fanotify_mark` failures (requires
    /// `CAP_SYS_ADMIN`).
    pub fn arm(marks: &[&Path]) -> io::Result<Self> {
        Ok(Self {
            group: Arc::new(FanotifyGroup::arm(marks)?),
            pending: VecDeque::new(),
        })
    }
}

impl ExecEngine for FanotifyEngine {
    fn next_event(&mut self) -> io::Result<Option<ExecEvent>> {
        let raw = loop {
            if let Some(next) = self.pending.pop_front() {
                break next;
            }
            self.pending.extend(self.group.read_events()?);
        };
        Ok(Some(raw_to_exec_event(raw)))
    }

    fn respond(&mut self, event_fd: i32, allow: bool) -> io::Result<()> {
        self.group.respond(event_fd, allow)
    }

    fn responder(&self) -> Option<Arc<dyn ExecResponder>> {
        Some(Arc::clone(&self.group) as Arc<dyn ExecResponder>)
    }
}

fn raw_to_exec_event(raw: RawEvent) -> ExecEvent {
    if is_overflow(raw.mask) {
        // Overflow events carry no fd; the gate treats them as a
        // degradation cause, never as an allow.
        ExecEvent { pid: 0, fd: None }
    } else {
        ExecEvent {
            pid: raw.pid,
            fd: raw.fd,
        }
    }
}

/// TEST-ONLY engine with a scripted queue of events; never constructed by
/// production code paths. Used by unit and integration tests to drive the
/// gate without `CAP_SYS_ADMIN` (spec §11).
pub struct MockExecEngine {
    queue: std::collections::VecDeque<ExecEvent>,
    answers: Arc<MockResponder>,
    concurrent: bool,
}

struct MockResponder {
    tx: std::sync::Mutex<std::sync::mpsc::Sender<(i32, bool)>>,
}

impl ExecResponder for MockResponder {
    fn respond(&self, event_fd: i32, allow: bool) -> io::Result<()> {
        let tx = self
            .tx
            .lock()
            .map_err(|_| io::Error::other("mock responder lock poisoned"))?;
        tx.send((event_fd, allow))
            .map_err(|_| io::Error::new(io::ErrorKind::BrokenPipe, "answer channel closed"))
    }
}

impl MockExecEngine {
    /// Creates the mock plus the receiving end recording every
    /// allow/deny answer with the fd number it answered for.
    pub fn new(events: Vec<ExecEvent>) -> (Self, std::sync::mpsc::Receiver<(i32, bool)>) {
        Self::with_mode(events, false)
    }

    /// Like [`MockExecEngine::new`], exposing a thread-safe [`ExecResponder`]
    /// so tests can exercise the concurrent background scan pool without
    /// `CAP_SYS_ADMIN`.
    pub fn new_concurrent(
        events: Vec<ExecEvent>,
    ) -> (Self, std::sync::mpsc::Receiver<(i32, bool)>) {
        Self::with_mode(events, true)
    }

    fn with_mode(
        events: Vec<ExecEvent>,
        concurrent: bool,
    ) -> (Self, std::sync::mpsc::Receiver<(i32, bool)>) {
        let (answers, receiver) = std::sync::mpsc::channel();
        (
            Self {
                queue: events.into(),
                answers: Arc::new(MockResponder {
                    tx: std::sync::Mutex::new(answers),
                }),
                concurrent,
            },
            receiver,
        )
    }

    /// Fd number helper for tests building [`ExecEvent`]s manually.
    pub fn fd_number(fd: &OwnedFd) -> i32 {
        use std::os::fd::AsRawFd;
        fd.as_raw_fd()
    }
}

impl ExecEngine for MockExecEngine {
    fn next_event(&mut self) -> io::Result<Option<ExecEvent>> {
        Ok(self.queue.pop_front())
    }

    fn respond(&mut self, event_fd: i32, allow: bool) -> io::Result<()> {
        self.answers.respond(event_fd, allow)
    }

    fn responder(&self) -> Option<Arc<dyn ExecResponder>> {
        self.concurrent
            .then(|| Arc::clone(&self.answers) as Arc<dyn ExecResponder>)
    }
}
