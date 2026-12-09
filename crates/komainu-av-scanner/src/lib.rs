//! # komainu-av-scanner
//!
//! The unprivileged scanner worker of Phase 2 (spec §4). It receives an open
//! file descriptor from the daemon over `SCM_RIGHTS` together with a
//! [`WorkerRequest`], takes a consistency-checked snapshot of the content,
//! computes the ssdeep digest and SHA-256 (cache identity only, never an ML
//! feature, spec §6), classifies the digest against the reference index and
//! answers with structured evidence ([`WorkerResponse`]).
//!
//! The worker never learns a path from the daemon, never opens files by
//! itself and never decides policy: the answer is evidence, the decision
//! belongs to the daemon (spec §4, §5).
//!
//! ## Snapshot protocol (TOCTOU defence, spec §4)
//!
//! 1. `fstat` the received descriptor and compare against the metadata the
//!    daemon measured right before sending (`expected_meta`),
//! 2. stream the content through the ssdeep hasher and SHA-256 in fixed
//!    chunks — memory stays O(chunk) regardless of file size,
//! 3. `fstat` again and require the metadata to be unchanged,
//! 4. any mismatch is an explicit [`WorkerErrorCode::SnapshotInconsistent`]
//!    error the daemon must surface, never a silent allow.

pub mod server;
pub mod sys;

pub use server::{serve, ServerConfig, ServerError};

use std::fs::File;
use std::io::Read;
use std::os::unix::fs::MetadataExt;
use std::str::FromStr;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use komainu_av_core::{ScanEvidence, Score};
use komainu_av_digest::{FuzzyHasher, TOTAL_INPUT_MAX};
use komainu_av_ml::{
    base_path_for_store, classify, model_digest, retrieve, BaseIndex, Bundle as ModelBundle,
    CalibratedThresholds, LayeredRecords, LayeredSnapshot, ReferenceIndex, ReferenceSource,
    RetrievalParams,
};
use komainu_av_proto::{
    FileMeta, ModelDigest, WorkerErrorCode, WorkerRequest, WorkerResponse, SCHEMA_VERSION,
};
use komainu_av_store::{ReferenceRecord, ReferenceSnapshot, ReferenceStore};
use sha2::{Digest as _, Sha256};

/// Default trust store path checked by the worker binary (JSON key ring
/// or a plain hex public key; see [`komainu_av_ml::KeyRing::from_file`]).
pub const DEFAULT_TRUST_STORE: &str = "/etc/komainu-av/keys/trust-store.json";

/// Snapshot streaming chunk size.
pub(crate) const CHUNK_BYTES: usize = 256 * 1024;

/// Files larger than this threshold stream through `ssdeep` and `SHA-256` on
/// two parallel threads over a single sequential read, hiding SHA-256 behind
/// `ssdeep` on CPUs without SHA-NI.
const PARALLEL_HASH_THRESHOLD_BYTES: u64 = 1024 * 1024;

/// Number of recycled 256 KiB chunk buffers kept in flight during parallel
/// `ssdeep` + `SHA-256` streaming (1 MiB total per active large scan).
const PARALLEL_RING_SLOTS: usize = 4;

/// A snapshot plus both hashes, ready for classification.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Snapshot {
    /// ssdeep digest string (`block:hash1:hash2`).
    pub ssdeep: String,
    /// `sha256:<64 hex>` content identity for the daemon cache.
    pub sha256: String,
    /// Bytes read from the descriptor.
    pub size: u64,
}

/// References behind a [`ReferenceView`]: the full snapshot in memory, or
/// a memory-mapped index base plus the in-memory delta since its epoch
/// (`komainu-av index build`, [`komainu_av_ml::layered`]).
#[derive(Debug)]
pub enum ViewRecords {
    /// Every reference of the snapshot on the heap.
    Memory(Vec<ReferenceRecord>),
    /// Mapped base plus delta.
    Layered(LayeredRecords),
}

impl ViewRecords {
    /// The records as a retrieval source.
    pub fn source(&self) -> &dyn ReferenceSource {
        match self {
            Self::Memory(records) => records,
            Self::Layered(records) => records,
        }
    }

    /// Number of live references.
    pub fn len(&self) -> usize {
        match self {
            Self::Memory(records) => records.len(),
            Self::Layered(records) => records.live_count(),
        }
    }

    /// True when the view holds no live reference.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// Everything the worker needs to classify a digest.
pub struct ReferenceView {
    /// Store epoch the view was built from.
    pub epoch: u64,
    /// Content-addressed model digest of (schema, params, epoch, records);
    /// for a layered view of (schema, params, base checksum, changes).
    pub model_digest: String,
    /// The inverted index for retrieval.
    pub index: ReferenceIndex,
    /// Records for scoring (`retrieve` needs them for verification).
    pub records: ViewRecords,
    /// Label statistics for the store meta model; built only when the
    /// installed bundle carries one.
    pub evidence: Option<komainu_av_ml::store_model::StoreEvidence>,
}

impl ReferenceView {
    /// Builds the view (index and digest) from a store snapshot.
    pub fn build(snapshot: ReferenceSnapshot, params: &RetrievalParams) -> Self {
        Self::build_with_evidence(snapshot, params, false)
    }

    /// Like [`ReferenceView::build`], plus the store evidence when
    /// `with_evidence` (a bundle with a store meta model is installed).
    pub fn build_with_evidence(
        snapshot: ReferenceSnapshot,
        params: &RetrievalParams,
        with_evidence: bool,
    ) -> Self {
        Self {
            epoch: snapshot.epoch,
            model_digest: model_digest(snapshot.epoch, &snapshot.records, params),
            index: ReferenceIndex::build(&snapshot.records),
            evidence: with_evidence
                .then(|| komainu_av_ml::store_model::StoreEvidence::build(&snapshot.records)),
            records: ViewRecords::Memory(snapshot.records),
        }
    }

    /// A view over a mapped base: only the history after the base epoch is
    /// built in memory.
    fn from_layered(layered: LayeredSnapshot) -> Self {
        Self {
            epoch: layered.epoch,
            model_digest: layered.model_digest,
            index: layered.index,
            evidence: layered.evidence,
            records: ViewRecords::Layered(layered.records),
        }
    }

    /// True when the view runs on a memory-mapped base.
    pub fn is_layered(&self) -> bool {
        matches!(self.records, ViewRecords::Layered(_))
    }
}

impl std::fmt::Debug for ReferenceView {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ReferenceView")
            .field("epoch", &self.epoch)
            .field("model_digest", &self.model_digest)
            .field("records", &self.records.len())
            .field("layered", &self.is_layered())
            .finish_non_exhaustive()
    }
}

/// Identity of the base file on disk: a rebuilt base is a new inode
/// (written aside and renamed into place).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct FileIdentity {
    dev: u64,
    ino: u64,
    mtime_ns: i64,
    size: u64,
}

impl FileIdentity {
    fn of(path: &std::path::Path) -> Option<Self> {
        let m = std::fs::metadata(path).ok()?;
        Some(Self {
            dev: m.dev(),
            ino: m.ino(),
            mtime_ns: m.mtime() * 1_000_000_000 + m.mtime_nsec(),
            size: m.size(),
        })
    }
}

/// The mapped base in use and the file identity it was opened from.
struct MappedBase {
    base: std::sync::Arc<BaseIndex>,
    identity: FileIdentity,
}

/// Shared read-only view handle returned by [`ScanContext::snapshot_view`].
pub type ViewSnapshot = (
    Arc<ReferenceView>,
    RetrievalParams,
    Option<Arc<ModelBundle>>,
);

/// Owns the read-only reference store and refreshes the view when the store
/// epoch changes (imports and revocations bump it; spec §8).
pub struct ScanContext {
    store: ReferenceStore,
    view: Arc<ReferenceView>,
    params: RetrievalParams,
    model: Option<Arc<ModelBundle>>,
    /// Where a memory-mapped index base would be (`references.idx` next to
    /// the store); `None` disables the layered view.
    base_path: Option<std::path::PathBuf>,
    base: Option<MappedBase>,
    /// Reusable streaming buffer so single-threaded callers avoid a 256 KiB
    /// heap allocation per file.
    snapshot_buf: Vec<u8>,
}

impl ScanContext {
    /// Opens the store (read-only) and builds the initial view.
    ///
    /// # Errors
    ///
    /// Returns a `String` message when the store cannot be opened or read.
    ///
    /// When a valid index base (`references.idx`, see `komainu-av index
    /// build`) lies next to the store, the view maps it and builds only the
    /// changes since its epoch; otherwise it builds the full index in
    /// memory.
    pub fn open(store_path: &std::path::Path, params: RetrievalParams) -> Result<Self, String> {
        Self::open_inner(store_path, params, None)
    }

    fn open_inner(
        store_path: &std::path::Path,
        params: RetrievalParams,
        model: Option<Arc<ModelBundle>>,
    ) -> Result<Self, String> {
        let store = ReferenceStore::open_read_only(store_path).map_err(|err| err.to_string())?;
        let mut context = Self {
            store,
            view: Arc::new(ReferenceView::build(ReferenceSnapshot::empty(), &params)),
            params,
            model,
            base_path: Some(base_path_for_store(store_path)),
            base: None,
            snapshot_buf: vec![0u8; CHUNK_BYTES],
        };
        let epoch = context
            .store
            .current_epoch()
            .map_err(|err| err.to_string())?;
        context.view = Arc::new(context.build_view(epoch)?);
        Ok(context)
    }

    /// Builds the view of `epoch`: layered over the index base when one is
    /// usable, in memory otherwise.
    fn build_view(&mut self, epoch: u64) -> Result<ReferenceView, String> {
        let with_evidence = self.wants_evidence();
        self.refresh_base();
        if let Some(mapped) = &self.base {
            match komainu_av_ml::check_base_for_store(
                &self.store,
                &mapped.base,
                epoch,
                komainu_av_ml::DEFAULT_GAPPED_MAX_DF,
            ) {
                Ok(()) => {
                    let from = mapped.base.header().epoch;
                    let changes = self
                        .store
                        .changes_since(from, Some(epoch))
                        .map_err(|err| err.to_string())?;
                    match LayeredSnapshot::build(
                        std::sync::Arc::clone(&mapped.base),
                        &changes,
                        &self.params,
                        with_evidence,
                    ) {
                        Ok(layered) => return Ok(ReferenceView::from_layered(layered)),
                        Err(err) => eprintln!("komainu-av-scanner: index base unusable: {err}"),
                    }
                }
                Err(reason) => {
                    eprintln!(
                        "komainu-av-scanner: index base {} not used: {reason}; building the index in memory",
                        mapped.base.path().display()
                    );
                }
            }
        }
        let snapshot = self
            .store
            .snapshot(Some(epoch))
            .map_err(|err| err.to_string())?;
        Ok(ReferenceView::build_with_evidence(
            snapshot,
            &self.params,
            with_evidence,
        ))
    }

    /// (Re)opens the index base when the file appeared or was replaced.
    fn refresh_base(&mut self) {
        let Some(path) = &self.base_path else {
            return;
        };
        let identity = FileIdentity::of(path);
        if self.base.as_ref().map(|m| m.identity) == identity {
            return;
        }
        self.base = identity.and_then(|identity| match BaseIndex::open(path) {
            Ok(base) => Some(MappedBase {
                base: std::sync::Arc::new(base),
                identity,
            }),
            Err(err) => {
                eprintln!("komainu-av-scanner: {err}; building the index in memory");
                None
            }
        });
    }

    /// Like [`ScanContext::open`], plus the verified model bundle from
    /// `models_dir` (spec §8). An absent directory keeps the Stage 1
    /// baseline; a present but corrupt bundle is an explicit error so the
    /// worker never starts silently scoring with a broken model.
    ///
    /// The signature is verified when the trust store (`trust_store_path`)
    /// exists or a key ring is handed over; an unverified-but-intact
    /// bundle still loads, it simply stays audit-only (see
    /// [`komainu_av_ml::manifest::EnforcementMode`]).
    ///
    /// # Errors
    ///
    /// Returns a `String` message when the store or the model bundle
    /// cannot be opened or verified.
    pub fn open_with_model(
        store_path: &std::path::Path,
        params: RetrievalParams,
        models_dir: Option<&std::path::Path>,
        trust_store_path: Option<&std::path::Path>,
    ) -> Result<Self, String> {
        let model = load_model_bundle(models_dir, trust_store_path)?;
        Self::open_inner(store_path, params, model)
    }

    /// The verified model bundle behind a cheap handle, when one is
    /// installed. The handle keeps the borrow checker satisfied while the
    /// reference view is refreshed mutably during a scan.
    pub fn model(&self) -> Option<Arc<ModelBundle>> {
        self.model.clone()
    }

    /// True when the installed bundle scores with a store meta model.
    fn wants_evidence(&self) -> bool {
        self.model
            .as_ref()
            .is_some_and(|bundle| bundle.store_model.is_some())
    }

    /// Current view, refreshed first when the store epoch moved.
    ///
    /// # Errors
    ///
    /// Returns a `String` message when the store cannot be read; the
    /// previous view stays active so callers can report a degraded state.
    ///
    /// On a layered view only the delta since the base epoch is rebuilt;
    /// a replaced base file (`komainu-av index build`) is picked up here too.
    pub fn view_mut(&mut self) -> Result<&ReferenceView, String> {
        self.refresh_view_if_needed()?;
        Ok(&self.view)
    }

    /// Returns a shared read-only snapshot of `(view, params, model)` so
    /// multi-threaded workers can classify outside any lock.
    ///
    /// # Errors
    ///
    /// Returns a `String` message when the store cannot be read.
    pub fn snapshot_view(&mut self) -> Result<ViewSnapshot, String> {
        self.refresh_view_if_needed()?;
        Ok((
            Arc::clone(&self.view),
            self.params.clone(),
            self.model.clone(),
        ))
    }

    fn refresh_view_if_needed(&mut self) -> Result<(), String> {
        let current = self.store.current_epoch().map_err(|err| err.to_string())?;
        if current != self.view.epoch {
            self.view = Arc::new(self.build_view(current)?);
        }
        Ok(())
    }

    /// The retrieval parameters in use.
    pub fn params(&self) -> &RetrievalParams {
        &self.params
    }
}

/// Loads the model bundle from `models_dir`: `None` when the directory is
/// absent, a verified bundle when everything checks out.
///
/// A bundle whose signature cannot be established (missing trust store,
/// unknown key) degrades to [`komainu_av_ml::SignatureStatus::Unverified`] —
/// it still scores, but can never unlock enforce mode. Integrity failures
/// are hard errors: the worker refuses to start rather than scan with a
/// corrupt model.
fn load_model_bundle(
    models_dir: Option<&std::path::Path>,
    trust_store_path: Option<&std::path::Path>,
) -> Result<Option<Arc<ModelBundle>>, String> {
    let Some(dir) = models_dir else {
        return Ok(None);
    };
    if !dir.exists() {
        return Ok(None);
    }
    let keyring = match trust_store_path {
        Some(path) if path.exists() => komainu_av_ml::KeyRing::from_file(path)
            .map_err(|err| format!("model trust store {}: {err}", path.display()))?,
        _ => komainu_av_ml::KeyRing::new(),
    };
    match ModelBundle::verify_signed(dir, &keyring) {
        Ok(bundle) => Ok(Some(bundle.into())),
        Err(komainu_av_ml::BundleError::Signing(detail)) => {
            // Intact but unproven: keep scoring in audit-only mode.
            eprintln!(
                "komainu-av-scanner: model bundle in {} is not signature-verified ({detail}); staying audit-only",
                dir.display()
            );
            ModelBundle::verify(dir)
                .map(|bundle| Some(bundle.into()))
                .map_err(|err| format!("model bundle in {}: {err}", dir.display()))
        }
        Err(err) => Err(format!("model bundle in {}: {err}", dir.display())),
    }
}

/// `fstat`-based metadata of an open file, in the wire format.
///
/// # Errors
///
/// I/O errors from `fstat`.
pub fn fd_meta(file: &File) -> std::io::Result<FileMeta> {
    let meta = file.metadata()?;
    Ok(FileMeta {
        dev: meta.dev(),
        ino: meta.ino(),
        size: meta.size(),
        mtime_ns: meta.mtime() * 1_000_000_000 + meta.mtime_nsec(),
        ctime_ns: meta.ctime() * 1_000_000_000 + meta.ctime_nsec(),
    })
}

/// Streams `file` through both hashers with the size cap and deadline.
///
/// Reads at most `max_snapshot_bytes`; a larger file is
/// [`WorkerErrorCode::SnapshotTooLarge`], not a truncation.
///
/// # Errors
///
/// - [`WorkerErrorCode::SnapshotTooLarge`],
/// - [`WorkerErrorCode::ReadFailed`] on I/O errors,
/// - [`WorkerErrorCode::DeadlineExceeded`] when `deadline` passes between
///   chunks.
pub fn snapshot_stream(
    file: &File,
    max_snapshot_bytes: u64,
    deadline: Instant,
) -> Result<Snapshot, (WorkerErrorCode, String)> {
    let mut chunk = vec![0u8; CHUNK_BYTES];
    snapshot_stream_with_buf(file, max_snapshot_bytes, deadline, &mut chunk)
}

fn snapshot_stream_with_buf(
    file: &File,
    max_snapshot_bytes: u64,
    deadline: Instant,
    chunk: &mut [u8],
) -> Result<Snapshot, (WorkerErrorCode, String)> {
    let file_size = file
        .metadata()
        .map_err(|err| (WorkerErrorCode::ReadFailed, format!("fstat: {err}")))?
        .size();
    if file_size > max_snapshot_bytes {
        return Err((
            WorkerErrorCode::SnapshotTooLarge,
            format!("file is {file_size} bytes, cap is {max_snapshot_bytes} bytes"),
        ));
    }
    if file_size > PARALLEL_HASH_THRESHOLD_BYTES {
        return snapshot_stream_parallel(file, file_size, max_snapshot_bytes, deadline);
    }

    let mut hasher = FuzzyHasher::new();
    let mut sha = Sha256::new();
    // `Read` is implemented for `&File`; the read position is shared with
    // the caller's descriptor, which is exactly the fd we must snapshot.
    let mut reader = file;

    hasher
        .set_total_input_length(file_size.min(TOTAL_INPUT_MAX))
        .map_err(|err| (WorkerErrorCode::ReadFailed, err.to_string()))?;

    let mut read_total: u64 = 0;
    loop {
        if Instant::now() >= deadline {
            return Err((
                WorkerErrorCode::DeadlineExceeded,
                "deadline expired during snapshot read".to_owned(),
            ));
        }
        let read = reader.read(chunk).map_err(|err| {
            (
                WorkerErrorCode::ReadFailed,
                format!("read at offset {read_total}: {err}"),
            )
        })?;
        if read == 0 {
            break;
        }
        read_total += read as u64;
        if read_total > max_snapshot_bytes {
            return Err((
                WorkerErrorCode::SnapshotTooLarge,
                format!("streamed past the cap: {read_total} > {max_snapshot_bytes} bytes"),
            ));
        }
        hasher
            .update(&chunk[..read])
            .map_err(|err| (WorkerErrorCode::ReadFailed, format!("ssdeep update: {err}")))?;
        sha.update(&chunk[..read]);
    }

    let digest = hasher.finalize().map_err(|err| {
        (
            WorkerErrorCode::ReadFailed,
            format!("ssdeep finalize: {err}"),
        )
    })?;
    Ok(Snapshot {
        ssdeep: digest.to_string(),
        sha256: format!("sha256:{:x}", sha.finalize()),
        size: read_total,
    })
}

/// Single-read parallel `ssdeep` + `SHA-256` pipeline for large files: the
/// caller reads sequential 256 KiB chunks into a 4-buffer ring, hands each
/// filled chunk zero-copy via `Arc<Vec<u8>>` to a scoped `Sha256` thread and
/// runs `FuzzyHasher::update` concurrently.
fn snapshot_stream_parallel(
    file: &File,
    file_size: u64,
    max_snapshot_bytes: u64,
    deadline: Instant,
) -> Result<Snapshot, (WorkerErrorCode, String)> {
    let mut hasher = FuzzyHasher::new();
    hasher
        .set_total_input_length(file_size.min(TOTAL_INPUT_MAX))
        .map_err(|err| (WorkerErrorCode::ReadFailed, err.to_string()))?;

    let mut reader = file;
    let (to_sha, rx_sha) =
        std::sync::mpsc::sync_channel::<(Arc<Vec<u8>>, usize)>(PARALLEL_RING_SLOTS);
    let (from_sha, rx_free) = std::sync::mpsc::sync_channel::<Arc<Vec<u8>>>(PARALLEL_RING_SLOTS);
    let mut free_bufs: Vec<Vec<u8>> = (0..PARALLEL_RING_SLOTS)
        .map(|_| vec![0u8; CHUNK_BYTES])
        .collect();

    std::thread::scope(|scope| {
        let sha_handle = scope.spawn(move || {
            let mut sha = Sha256::new();
            while let Ok((chunk, len)) = rx_sha.recv() {
                sha.update(&chunk[..len]);
                // Return the buffer for zero-allocation reuse; if the main
                // thread already exited on error, dropping it is fine.
                let _ = from_sha.send(chunk);
            }
            sha.finalize()
        });

        let mut read_total: u64 = 0;
        let read_result: Result<(), (WorkerErrorCode, String)> = loop {
            if Instant::now() >= deadline {
                break Err((
                    WorkerErrorCode::DeadlineExceeded,
                    "deadline expired during snapshot read".to_owned(),
                ));
            }
            while let Ok(returned) = rx_free.try_recv() {
                if let Ok(buf) = Arc::try_unwrap(returned) {
                    free_bufs.push(buf);
                }
            }
            let mut buf = if let Some(buf) = free_bufs.pop() {
                buf
            } else if let Ok(returned) = rx_free.recv() {
                Arc::try_unwrap(returned).unwrap_or_else(|_| vec![0u8; CHUNK_BYTES])
            } else {
                vec![0u8; CHUNK_BYTES]
            };

            let read = match reader.read(&mut buf) {
                Ok(n) => n,
                Err(err) => {
                    break Err((
                        WorkerErrorCode::ReadFailed,
                        format!("read at offset {read_total}: {err}"),
                    ));
                }
            };
            if read == 0 {
                break Ok(());
            }
            read_total += read as u64;
            if read_total > max_snapshot_bytes {
                break Err((
                    WorkerErrorCode::SnapshotTooLarge,
                    format!("streamed past the cap: {read_total} > {max_snapshot_bytes} bytes"),
                ));
            }
            let arc = Arc::new(buf);
            if to_sha.send((Arc::clone(&arc), read)).is_err() {
                break Err((
                    WorkerErrorCode::InternalError,
                    "sha256 helper thread terminated early".to_owned(),
                ));
            }
            if let Err(err) = hasher.update(&arc[..read]) {
                break Err((WorkerErrorCode::ReadFailed, format!("ssdeep update: {err}")));
            }
            // Drop our Arc clone before reclaiming from `rx_free` so
            // `Arc::try_unwrap` always succeeds without copying.
            drop(arc);
        };

        // Close the input channel so the scoped SHA-256 thread finishes cleanly.
        drop(to_sha);
        drop(rx_free);
        let sha_digest = sha_handle.join().map_err(|_| {
            (
                WorkerErrorCode::InternalError,
                "sha256 helper thread panicked".to_owned(),
            )
        })?;
        read_result?;

        let digest = hasher.finalize().map_err(|err| {
            (
                WorkerErrorCode::ReadFailed,
                format!("ssdeep finalize: {err}"),
            )
        })?;
        Ok(Snapshot {
            ssdeep: digest.to_string(),
            sha256: format!("sha256:{sha_digest:x}"),
            size: read_total,
        })
    })
}

/// Compares two metadata snapshots; any difference is an inconsistency.
pub fn meta_matches(a: &FileMeta, b: &FileMeta) -> bool {
    a == b
}

/// Runs the full scan job for one received descriptor.
///
/// The metadata protocol: `expected` comes from the daemon's own `fstat`
/// before it sent the descriptor. The worker re-measures before and after
/// the snapshot; either mismatch is
/// [`WorkerErrorCode::SnapshotInconsistent`] (spec §4: explicit error, never
/// a silent allow).
///
/// # Errors
///
/// Returns the error pair for [`WorkerResponse::Error`].
pub fn scan_fd(
    file: &File,
    request: &WorkerRequest,
    context: &mut ScanContext,
    started: Instant,
) -> Result<WorkerResponse, (WorkerErrorCode, String)> {
    let snapshot = take_verified_snapshot(file, request, started, &mut context.snapshot_buf)?;
    let (view, params, model) = context.snapshot_view().map_err(|err| {
        (
            WorkerErrorCode::InternalError,
            format!("reference store unavailable: {err}"),
        )
    })?;
    finish_scan(request, snapshot, &view, &params, model.as_deref(), started)
}

/// Concurrent variant of [`scan_fd`] for the multi-threaded server: snapshots
/// the descriptor and runs classification completely outside the `context`
/// lock, acquiring the lock only briefly to borrow an `Arc<ReferenceView>`.
///
/// # Errors
///
/// Returns the error pair for [`WorkerResponse::Error`].
pub fn scan_fd_shared(
    file: &File,
    request: &WorkerRequest,
    context: &Mutex<&mut ScanContext>,
    started: Instant,
    buf: &mut [u8],
) -> Result<WorkerResponse, (WorkerErrorCode, String)> {
    let snapshot = take_verified_snapshot(file, request, started, buf)?;
    let (view, params, model) = {
        let mut guard = context.lock().map_err(|_| {
            (
                WorkerErrorCode::InternalError,
                "scanner context lock poisoned".to_owned(),
            )
        })?;
        guard.snapshot_view().map_err(|err| {
            (
                WorkerErrorCode::InternalError,
                format!("reference store unavailable: {err}"),
            )
        })?
    };
    finish_scan(request, snapshot, &view, &params, model.as_deref(), started)
}

fn take_verified_snapshot(
    mut file: &File,
    request: &WorkerRequest,
    started: Instant,
    buf: &mut [u8],
) -> Result<Snapshot, (WorkerErrorCode, String)> {
    let deadline = started + std::time::Duration::from_millis(request.deadline_ms);

    let before = fd_meta(file).map_err(|err| {
        (
            WorkerErrorCode::ReadFailed,
            format!("fstat before snapshot: {err}"),
        )
    })?;
    if !meta_matches(&before, &request.expected_meta) {
        return Err((
            WorkerErrorCode::SnapshotInconsistent,
            format!(
                "fd metadata differs from the daemon measurement: daemon {:?}, worker {:?}",
                request.expected_meta, before
            ),
        ));
    }

    // The daemon may have read the descriptor before handing it over; copies
    // received via SCM_RIGHTS share that file offset, so the snapshot must
    // always start from byte zero.
    use std::io::Seek;
    file.seek(std::io::SeekFrom::Start(0)).map_err(|err| {
        (
            WorkerErrorCode::ReadFailed,
            format!("seek to snapshot start: {err}"),
        )
    })?;

    let snapshot = snapshot_stream_with_buf(file, request.max_snapshot_bytes, deadline, buf)?;

    let after = fd_meta(file).map_err(|err| {
        (
            WorkerErrorCode::ReadFailed,
            format!("fstat after snapshot: {err}"),
        )
    })?;
    if !meta_matches(&before, &after) {
        return Err((
            WorkerErrorCode::SnapshotInconsistent,
            format!(
                "metadata changed during the snapshot: before {:?}, after {:?}",
                before, after
            ),
        ));
    }

    if Instant::now() >= deadline {
        return Err((
            WorkerErrorCode::DeadlineExceeded,
            "deadline expired before classification".to_owned(),
        ));
    }
    Ok(snapshot)
}

fn finish_scan(
    request: &WorkerRequest,
    snapshot: Snapshot,
    view: &ReferenceView,
    params: &RetrievalParams,
    model: Option<&ModelBundle>,
    started: Instant,
) -> Result<WorkerResponse, (WorkerErrorCode, String)> {
    let deadline = started + std::time::Duration::from_millis(request.deadline_ms);
    let verdict = classify_digest(view, params, model, &snapshot.ssdeep)?;
    if Instant::now() >= deadline {
        return Err((
            WorkerErrorCode::DeadlineExceeded,
            "deadline expired after classification".to_owned(),
        ));
    }
    let DigestVerdict {
        evidence,
        model_digest: model_digest_string,
        feature_schema,
        calibrated,
        enforce_eligible,
        store_score,
        ..
    } = verdict;

    let model_digest = ModelDigest::new(model_digest_string)
        .map_err(|err| (WorkerErrorCode::InternalError, err.to_string()))?;

    Ok(WorkerResponse::Scanned {
        schema_version: SCHEMA_VERSION,
        request_id: request.request_id.clone(),
        sha256: snapshot.sha256,
        ssdeep: snapshot.ssdeep,
        size: snapshot.size,
        evidence,
        index_epoch: view.epoch,
        model_digest,
        feature_schema,
        calibrated,
        enforce_eligible,
        store_score,
    })
}

/// Evidence for one digest plus the identity of the model that produced it.
#[derive(Debug, Clone)]
pub struct DigestVerdict {
    /// Classification evidence, no policy attached.
    pub evidence: ScanEvidence,
    /// Model digest string (bundle identity, or the baseline view digest).
    pub model_digest: String,
    /// Feature schema tag of the retrieval.
    pub feature_schema: String,
    /// Whether the bundle declares a calibrated model (`None`: baseline).
    pub calibrated: Option<bool>,
    /// Whether the bundle may drive blocking (`None`: baseline).
    pub enforce_eligible: Option<bool>,
    /// Store meta model probability, when the bundle's store model ran.
    pub store_score: Option<f64>,
    /// Live threshold of the store meta model (`None`: no store model ran).
    pub store_high_conf: Option<f64>,
    /// The live rule's eligibility (retrieval not benign dominated).
    pub eligible: bool,
    /// Retro thresholds of the bundle policy (defaults without a bundle).
    pub retro_thresholds: komainu_av_ml::retro::RetroThresholds,
}

impl DigestVerdict {
    /// Applies the bundle's retro rule to what the journal knows.
    pub fn retro_change(
        &self,
        prior: komainu_av_ml::retro::RetroPrior,
    ) -> komainu_av_core::RetroChange {
        komainu_av_ml::retro::retro_change(
            prior,
            komainu_av_ml::retro::RetroNow {
                decision: self.evidence.decision,
                store_score: self.store_score,
                eligible: self.eligible,
            },
            self.store_high_conf,
            &self.retro_thresholds,
        )
    }
}

/// Classifies one ssdeep digest against `view`: the three-stage pipeline
/// with a verified bundle (spec §5), the Stage 1 family baseline without.
/// Shared by the execution scan and the retro rescan, so both decide the
/// same digest identically.
///
/// # Errors
///
/// [`WorkerErrorCode::InternalError`] when the digest does not parse or the
/// pipeline fails.
pub fn classify_digest(
    view: &ReferenceView,
    params: &RetrievalParams,
    model: Option<&ModelBundle>,
    ssdeep: &str,
) -> Result<DigestVerdict, (WorkerErrorCode, String)> {
    let query = komainu_av_digest::Digest::from_str(ssdeep).map_err(
        |err: komainu_av_digest::DigestError| (WorkerErrorCode::InternalError, err.to_string()),
    )?;
    let outcome = retrieve(&view.index, &query, view.records.source(), params);

    let mut store_score = None;
    let mut store_high_conf = None;
    let mut shadow = None;
    let mut retro_thresholds = komainu_av_ml::retro::RetroThresholds::default();
    let (
        classification,
        direct_probability,
        model_digest,
        feature_schema,
        calibrated,
        enforce_eligible,
    ) = match model {
        Some(bundle) => {
            let thresholds =
                CalibratedThresholds::from_policy_json(&bundle.manifest.policy.thresholds);
            retro_thresholds = komainu_av_ml::retro::RetroThresholds::from_policy_json(
                &bundle.manifest.policy.thresholds,
            );
            let store = match (&bundle.store_model, &view.evidence) {
                (Some(model), Some(evidence)) => Some(komainu_av_ml::StoreContext {
                    model,
                    evidence,
                    index: &view.index,
                    records: view.records.source(),
                    params,
                }),
                _ => None,
            };
            let verdict = komainu_av_ml::compose_with_store_veto(
                &outcome,
                ssdeep,
                &bundle.payload,
                store,
                bundle.veto_model.as_ref(),
                thresholds,
                bundle.effective_mode(),
            )
            .map_err(|err| (WorkerErrorCode::InternalError, err.to_string()))?;
            // Audit-only shadow model (research 70): recorded next to the
            // live decision, which stays exactly the one computed above.
            if let (Some(fused), Some(veto)) = (
                verdict.scores.veto_logit.filter(|z| z.is_finite()),
                bundle.veto_model.as_ref(),
            ) {
                shadow = Score::new(1.0 / (1.0 + (-fused).exp())).ok().map(|score| {
                    komainu_av_core::ShadowVerdict {
                        model_id: veto.model_id().to_owned(),
                        score,
                        alarm: komainu_av_ml::shadow_alarm(&outcome, fused, veto.threshold_logit()),
                    }
                });
            }
            store_score = verdict.scores.store.filter(|p| p.is_finite());
            if store_score.is_some() {
                store_high_conf = thresholds.store_high_confidence;
            }
            // The probability that decides the direct path is reported:
            // the store meta model when it ran, otherwise Layer C.
            let direct = verdict
                .scores
                .store
                .or(verdict.scores.direct.map(|stage| stage.cal_prob))
                .and_then(|p| Score::new(p).ok());
            (
                verdict.classification,
                direct,
                bundle.identity_digest(),
                bundle.manifest.feature_schema.clone(),
                Some(bundle.calibrated()),
                Some(bundle.enforce_eligible()),
            )
        }
        None => (
            classify(&outcome),
            None,
            view.model_digest.clone(),
            komainu_av_ml::FEATURE_SCHEMA.to_owned(),
            None,
            None,
        ),
    };

    let evidence = ScanEvidence {
        shadow,
        decision: classification.decision,
        direct_malicious_probability: direct_probability,
        unknown_score: classification.unknown_score,
        neighbors: outcome
            .neighbors
            .iter()
            .map(|hit| komainu_av_core::Neighbor {
                reference_id: hit.reference_id.clone(),
                family_or_project: hit.family_or_project.clone(),
                label: hit.label,
                similarity: Score::new(f64::from(hit.similarity) / 100.0)
                    .expect("0..=100 maps into 0.0..=1.0"),
            })
            .collect(),
        degraded: false,
        reason_codes: classification.reason_codes,
    };
    Ok(DigestVerdict {
        evidence,
        model_digest,
        feature_schema,
        calibrated,
        enforce_eligible,
        store_score: store_score.map(|p| p.clamp(0.0, 1.0)),
        store_high_conf,
        eligible: komainu_av_ml::retro::eligible(&outcome),
        retro_thresholds,
    })
}

/// Answers a retro rescan batch: classifies `request.items` in order
/// against the current view until `budget_ms` has elapsed (at least one
/// item, so every batch makes progress) and returns, for that prefix, the
/// evidence (at most [`komainu_av_proto::MAX_CLASSIFY_NEIGHBORS`] neighbors),
/// the store probability and the bundle's retro rule applied to the
/// journal's alarm state ([`komainu_av_ml::retro`]).
///
/// # Errors
///
/// [`WorkerErrorCode::InternalError`] when the store is unavailable or a
/// digest does not parse (the daemon only sends digests this worker
/// produced, so that means a corrupt journal).
pub fn classify_digests(
    request: &komainu_av_proto::DigestClassifyRequest,
    context: &mut ScanContext,
    started: Instant,
) -> Result<WorkerResponse, (WorkerErrorCode, String)> {
    let (view, params, model) = context.snapshot_view().map_err(|err| {
        (
            WorkerErrorCode::InternalError,
            format!("reference store unavailable: {err}"),
        )
    })?;
    classify_digests_with_view(request, &view, &params, model.as_deref(), started)
}

/// Concurrent variant of [`classify_digests`] for the multi-threaded server:
/// borrows an `Arc<ReferenceView>` under a brief lock so retro batches never
/// block live execution scans.
///
/// # Errors
///
/// See [`classify_digests`].
pub fn classify_digests_shared(
    request: &komainu_av_proto::DigestClassifyRequest,
    context: &Mutex<&mut ScanContext>,
    started: Instant,
) -> Result<WorkerResponse, (WorkerErrorCode, String)> {
    let (view, params, model) = {
        let mut guard = context.lock().map_err(|_| {
            (
                WorkerErrorCode::InternalError,
                "scanner context lock poisoned".to_owned(),
            )
        })?;
        guard.snapshot_view().map_err(|err| {
            (
                WorkerErrorCode::InternalError,
                format!("reference store unavailable: {err}"),
            )
        })?
    };
    classify_digests_with_view(request, &view, &params, model.as_deref(), started)
}

fn classify_digests_with_view(
    request: &komainu_av_proto::DigestClassifyRequest,
    view: &ReferenceView,
    params: &RetrievalParams,
    model: Option<&ModelBundle>,
    started: Instant,
) -> Result<WorkerResponse, (WorkerErrorCode, String)> {
    let budget = std::time::Duration::from_millis(request.budget_ms);
    let mut results = Vec::with_capacity(request.items.len());
    let mut identity = None;
    for item in &request.items {
        if !results.is_empty() && started.elapsed() >= budget {
            break;
        }
        let mut verdict = classify_digest(view, params, model, &item.ssdeep)?;
        let same_model = request
            .score_model
            .as_ref()
            .is_some_and(|m| m.as_str() == verdict.model_digest);
        let change = verdict.retro_change(komainu_av_ml::retro::RetroPrior {
            alarmed: item.alarmed,
            first_score: item.first_score.filter(|_| same_model),
        });
        verdict
            .evidence
            .neighbors
            .truncate(komainu_av_proto::MAX_CLASSIFY_NEIGHBORS);
        results.push(komainu_av_proto::RetroVerdict {
            evidence: verdict.evidence,
            store_score: verdict.store_score,
            change,
        });
        identity.get_or_insert((verdict.model_digest, verdict.feature_schema));
    }
    let (model_digest, feature_schema) = identity.expect("at least one digest is classified");
    Ok(WorkerResponse::Classified {
        schema_version: SCHEMA_VERSION,
        request_id: request.request_id.clone(),
        results,
        index_epoch: view.epoch,
        model_digest: ModelDigest::new(model_digest)
            .map_err(|err| (WorkerErrorCode::InternalError, err.to_string()))?,
        feature_schema,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use std::time::Duration;

    fn temp_file(contents: &[u8]) -> File {
        let path = std::env::temp_dir().join(format!(
            "komainu-av-scanner-test-{}-{:p}",
            std::process::id(),
            contents.as_ptr()
        ));
        let mut file = File::create(&path).expect("create temp file");
        file.write_all(contents).expect("write temp file");
        // Return a fresh read-only handle; the writer handle closes here.
        drop(file);
        File::open(&path).expect("reopen temp file")
    }

    fn request_for(meta: FileMeta) -> WorkerRequest {
        WorkerRequest {
            schema_version: SCHEMA_VERSION,
            request_id: "req-test".to_owned(),
            max_snapshot_bytes: 1024 * 1024,
            deadline_ms: 5_000,
            expected_meta: meta,
        }
    }

    #[test]
    fn fd_meta_reads_kernel_metadata() {
        let file = temp_file(b"hello");
        let meta = fd_meta(&file).expect("fd metadata");
        let stat = file.metadata().expect("stat");
        assert_eq!(meta.dev, stat.dev());
        assert_eq!(meta.ino, stat.ino());
        assert_eq!(meta.size, stat.size());
        assert_eq!(meta.size, 5);
    }

    #[test]
    fn snapshot_hashes_content_consistently() {
        let file = temp_file(b"komainu-av snapshot test");
        let snapshot = snapshot_stream(&file, 1024 * 1024, Instant::now() + Duration::from_secs(5))
            .expect("snapshot");
        assert_eq!(snapshot.size, 24);
        assert!(snapshot.ssdeep.contains(':'));
        assert!(snapshot.sha256.starts_with("sha256:"));
        assert_eq!(snapshot.sha256.len(), "sha256:".len() + 64);
    }

    #[test]
    fn oversized_file_is_rejected_not_truncated() {
        let file = temp_file(&vec![0u8; 4096]);
        let err = snapshot_stream(&file, 1024, Instant::now() + Duration::from_secs(5))
            .expect_err("must refuse");
        assert_eq!(err.0, WorkerErrorCode::SnapshotTooLarge);
    }

    #[test]
    fn deadline_expires_between_chunks() {
        let file = temp_file(b"some bytes");
        let err =
            snapshot_stream(&file, 1024 * 1024, Instant::now()).expect_err("deadline in the past");
        assert_eq!(err.0, WorkerErrorCode::DeadlineExceeded);
    }

    #[test]
    fn scan_fd_rejects_stale_expected_meta() {
        let file = temp_file(b"payload");
        let mut meta = fd_meta(&file).expect("meta");
        meta.size += 1; // simulate the daemon having seen a different file
        let request = request_for(meta);
        let mut context = ScanContext::open_in_memory_empty();
        let err =
            scan_fd(&file, &request, &mut context, Instant::now()).expect_err("mismatch must fail");
        assert_eq!(err.0, WorkerErrorCode::SnapshotInconsistent);
    }

    #[test]
    fn scan_fd_unknown_on_empty_index() {
        let file = temp_file(b"a brand new executable");
        let meta = fd_meta(&file).expect("meta");
        let request = request_for(meta);
        let mut context = ScanContext::open_in_memory_empty();
        let response =
            scan_fd(&file, &request, &mut context, Instant::now()).expect("scan must succeed");
        match response {
            WorkerResponse::Scanned {
                evidence,
                index_epoch,
                model_digest,
                feature_schema,
                ..
            } => {
                assert_eq!(feature_schema, komainu_av_ml::FEATURE_SCHEMA);
                assert_eq!(evidence.decision, komainu_av_core::Decision::Unknown);
                assert!(evidence
                    .reason_codes
                    .contains(&komainu_av_core::ReasonCode::NoSimilarReference));
                assert_eq!(index_epoch, 0);
                assert!(model_digest.as_str().starts_with("sha256:"));
            }
            other => panic!("expected Scanned, got {other:?}"),
        }
    }

    impl ScanContext {
        fn open_in_memory_empty() -> Self {
            let store = ReferenceStore::open_in_memory().expect("in-memory store");
            let snapshot = store.snapshot(None).expect("empty snapshot");
            let params = RetrievalParams::default();
            let view = Arc::new(ReferenceView::build(snapshot, &params));
            Self {
                store,
                view,
                params,
                model: None,
                base_path: None,
                base: None,
                snapshot_buf: vec![0u8; CHUNK_BYTES],
            }
        }
    }
}

#[cfg(test)]
mod epoch_refresh_tests {
    use super::*;
    use komainu_av_core::ReferenceLabel;

    #[test]
    fn view_refreshes_when_store_epoch_changes() {
        let dir = std::env::temp_dir().join(format!("sylence-viewmut-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("dir");
        let path = dir.join("refs.db");
        {
            let store = ReferenceStore::open(&path).expect("create");
            drop(store);
        }
        let mut context = ScanContext::open(&path, RetrievalParams::default()).expect("ctx");
        assert_eq!(context.view_mut().expect("view").epoch, 0);

        // Import from a second connection → epoch 1.
        {
            let mut store = ReferenceStore::open(&path).expect("reopen");
            let digest = komainu_av_digest::Digest::new(3, "abcdefgh", "ijklmnop").expect("d");
            let manifest = komainu_av_store::ReferenceManifest::from_json_str(&format!(
                r#"{{"manifest_version":1,"source":"t","created_at":0,"references":[{{"reference_id":"r1","ssdeep_digest":"{digest}","label":"malicious","family_or_project":"F"}}]}}"#
            ))
            .expect("manifest");
            let epoch = store.import_manifest(&manifest).expect("import");
            assert_eq!(epoch, 1);
        }

        let view = context.view_mut().expect("refresh");
        assert_eq!(view.epoch, 1, "worker view must follow the store epoch");
        assert_eq!(view.records.len(), 1);
        let _ = ReferenceLabel::Malicious;
        let _ = std::fs::remove_dir_all(&dir);
    }

    fn import_one(path: &std::path::Path, id: &str, h1: &str) -> u64 {
        let mut store = ReferenceStore::open(path).expect("open");
        let manifest = komainu_av_store::ReferenceManifest::from_json_str(&format!(
            r#"{{"manifest_version":1,"source":"t","created_at":0,"references":[{{"reference_id":"{id}","ssdeep_digest":"96:{h1}:{h1}","label":"malicious","family_or_project":"F"}}]}}"#
        ))
        .expect("manifest");
        store.import_manifest(&manifest).expect("import")
    }

    fn delta_len(view: &ReferenceView) -> Option<usize> {
        match &view.records {
            ViewRecords::Layered(records) => Some(records.delta_len()),
            ViewRecords::Memory(_) => None,
        }
    }

    #[test]
    fn layered_view_follows_epochs_and_base_rebuilds() {
        let dir = std::env::temp_dir().join(format!("sylence-layered-view-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("dir");
        let path = dir.join("references.db");
        import_one(&path, "r1", "abcdefghijklmnopqrstuvwx");
        let base_path = komainu_av_ml::base_path_for_store(&path);
        let build = || {
            let store = ReferenceStore::open_read_only(&path).expect("ro");
            komainu_av_ml::build_base_from_store(
                &store,
                None,
                &base_path,
                komainu_av_ml::DEFAULT_GAPPED_MAX_DF,
                None,
            )
            .expect("base")
        };
        build();

        let mut context = ScanContext::open(&path, RetrievalParams::default()).expect("ctx");
        let view = context.view_mut().expect("view");
        assert!(view.is_layered(), "a matching base must be mapped");
        assert_eq!(
            (view.epoch, view.records.len(), delta_len(view)),
            (1, 1, Some(0))
        );

        // A new epoch: only the delta is built.
        import_one(&path, "r2", "zyxwvutsrqponmlkjihgfedc");
        let view = context.view_mut().expect("view");
        assert_eq!(
            (view.epoch, view.records.len(), delta_len(view)),
            (2, 2, Some(1))
        );

        // A rebuilt base is picked up with the next epoch.
        build();
        import_one(&path, "r3", "ABCDEFGHIJKLMNOPQRSTUVWX");
        let view = context.view_mut().expect("view");
        assert_eq!(
            (view.epoch, view.records.len(), delta_len(view)),
            (3, 3, Some(1))
        );

        // A base of another store history is refused: in-memory fallback.
        let other = dir.join("other.db");
        import_one(&other, "x1", "abcdefghijklmnopqrstuvwx");
        import_one(&other, "x2", "abcdefghijklmnopqrstuvwy");
        import_one(&other, "x3", "abcdefghijklmnopqrstuvwz");
        let store = ReferenceStore::open_read_only(&other).expect("ro");
        let tmp = dir.join("other.idx");
        komainu_av_ml::build_base_from_store(
            &store,
            Some(1),
            &tmp,
            komainu_av_ml::DEFAULT_GAPPED_MAX_DF,
            None,
        )
        .expect("base");
        std::fs::rename(&tmp, &base_path).expect("swap");
        import_one(&path, "r4", "QRSTUVWXYZabcdefghijklmn");
        let view = context.view_mut().expect("view");
        assert!(!view.is_layered(), "a foreign base must not be used");
        assert_eq!((view.epoch, view.records.len()), (4, 4));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn parallel_snapshot_matches_sequential_for_large_file() {
        let dir = std::env::temp_dir().join(format!(
            "komainu-av-scanner-par-snap-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("mkdir");
        let path = dir.join("large.bin");

        // 2.5 MiB deterministic pseudo-random payload (> PARALLEL_HASH_THRESHOLD_BYTES).
        let len = (PARALLEL_HASH_THRESHOLD_BYTES as usize) * 2 + 524_288;
        let mut data = Vec::with_capacity(len);
        let mut x: u64 = 0x9e37_79b9_7f4a_7c15;
        while data.len() < len {
            x ^= x >> 12;
            x ^= x << 25;
            x ^= x >> 27;
            let bytes = x.wrapping_mul(0x2545_f491_4f6c_dd1d).to_le_bytes();
            let take = bytes.len().min(len - data.len());
            data.extend_from_slice(&bytes[..take]);
        }
        std::fs::write(&path, &data).expect("write");

        let expected_ssdeep = komainu_av_digest::hash_bytes(&data)
            .expect("ref ssdeep")
            .to_string();
        let expected_sha = format!("sha256:{:x}", Sha256::digest(&data));

        let file = File::open(&path).expect("open");
        let deadline = Instant::now() + std::time::Duration::from_secs(10);
        let snap = snapshot_stream(&file, (len as u64) + 1024, deadline).expect("parallel snap");
        assert_eq!(snap.size, len as u64);
        assert_eq!(snap.ssdeep, expected_ssdeep);
        assert_eq!(snap.sha256, expected_sha);

        let _ = std::fs::remove_dir_all(&dir);
    }
}
