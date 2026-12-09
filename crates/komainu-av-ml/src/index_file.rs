//! Memory-mapped index base (`SYLX` v1): the Layer A posting tables, the
//! store-evidence anchor counts and the reference records of one store
//! epoch in a single file that a worker maps read-only instead of building
//! the index on its heap.
//!
//! Why: an in-memory index over the full DB (≈ 330 thousand references)
//! costs ≈ 1.3 GB of heap and ≈ 10 s to build in every worker after every
//! store update (`docs/phase7_index_memory.md`). A mapped base costs no
//! build time on start, its pages live in the page cache (shared, evictable
//! under memory pressure instead of an OOM kill) and only the delta since
//! the base epoch is held in memory (`crate::layered`).
//!
//! # Layout
//!
//! All integers little-endian; the format refuses big-endian hosts.
//!
//! | Offset | Size | Field |
//! |---|---|---|
//! | 0 | 8 | magic `SYLXIDX1` |
//! | 8 | 4 | format version `1` |
//! | 12 | 4 | endianness probe `0x01020304` |
//! | 16 | 8 | store epoch of the base |
//! | 24 | 8 | slot count (references ever seen up to the epoch) |
//! | 32 | 8 | live count (slots not revoked) |
//! | 40 | 8 | live malicious count |
//! | 48 | 8 | spaced-seed document-frequency cap |
//! | 56 | 8 | distinct 7-gram keys |
//! | 64 | 8 | store history rows up to the epoch |
//! | 72 | 8 | largest store history sequence number up to the epoch |
//! | 80 | 8 | section count |
//! | 88 | 32 | checksum: `sha256(sha256(body) ‖ header with this field zeroed)` |
//! | 120 | 32 | store history fingerprint up to the epoch |
//! | 152 | 8 | reserved (0) |
//! | 160 | 24 · n | section table: `(id, offset, length)` |
//! | 4096 | … | sections, each 64-byte aligned |
//!
//! Slots are in first-seen order of the store history
//! (`komainu_av_store::ReferenceStore::slots`): a revoked reference keeps its
//! slot (flagged dead, no postings) so a later re-import lands in the same
//! position, exactly as in an in-memory snapshot.
//!
//! # Safety of the mapping
//!
//! The file is mapped read-only and never modified in place: writers create
//! a temporary file, `fsync` it and `rename` it over the old one, so a
//! mapped inode never changes under a reader. Every access goes through
//! bounds-checked slices; a corrupt file yields wrong answers or `None`,
//! never undefined behaviour or a panic. [`BaseIndex::verify`] checks the
//! checksum (done when a base is built or installed).

use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

use komainu_av_core::ReferenceLabel;
use komainu_av_digest::Digest;
use komainu_av_store::ReferenceRecord;
use sha2::{Digest as _, Sha256};

use crate::index::{build_tier, Tier};
use crate::postings::{
    flatten_key_sets, FlatCountsView, FlatKeySetView, FlatPostingsView, PostingTable,
};
use crate::store_model::anchor_counts;

#[cfg(target_endian = "big")]
compile_error!("the SYLX index format is little-endian only");

/// File magic.
pub const MAGIC: &[u8; 8] = b"SYLXIDX1";
/// Format version.
pub const VERSION: u32 = 1;
const ENDIAN_PROBE: u32 = 0x0102_0304;
const HEADER_FIXED: usize = 160;
const BODY_OFFSET: usize = 4096;
const MAX_SECTIONS: usize = (BODY_OFFSET - HEADER_FIXED) / 24;
const ALIGN: usize = 64;

/// Conventional file name of the base next to the store database.
pub const BASE_FILE_NAME: &str = "references.idx";

/// The base file that belongs to a store database (`references.db` →
/// `references.idx` in the same directory).
pub fn base_path_for_store(store: &Path) -> PathBuf {
    store.with_file_name(BASE_FILE_NAME)
}

mod sec {
    // Tier t (0 = 7-gram, 1 = 5-gram, 2 = 4-gram, 3 = spaced seeds) uses
    // 0x10·(t+1) + {0 groups, 1 keys, 2 offsets, 3 postings}.
    pub const SATURATED_GROUPS: u64 = 0x50;
    pub const SATURATED_KEYS: u64 = 0x51;
    pub const ANCHOR_GROUPS: u64 = 0x60;
    pub const ANCHOR_KEYS: u64 = 0x61;
    pub const ANCHOR_COUNTS: u64 = 0x62;
    pub const SLOT_FLAGS: u64 = 0x70;
    pub const SLOT_FAMILY: u64 = 0x71;
    pub const FAMILY_OFFSETS: u64 = 0x72;
    pub const FAMILY_NAMES: u64 = 0x73;
    pub const FAMILY_SORTED: u64 = 0x74;
    pub const REF_ID_OFFSETS: u64 = 0x75;
    pub const REF_IDS: u64 = 0x76;
    pub const REF_HASH: u64 = 0x77;
    pub const REF_HASH_SLOT: u64 = 0x78;
    pub const DIGEST_OFFSETS: u64 = 0x79;
    pub const DIGESTS: u64 = 0x7a;

    pub fn tier(t: usize, part: u64) -> u64 {
        0x10 * (t as u64 + 1) + part
    }

    /// Number of known section ids.
    pub const COUNT: usize = 32;

    /// Dense index of a known section id (unknown ids are ignored, so a
    /// newer writer may add sections).
    pub fn dense(id: u64) -> Option<usize> {
        match id {
            0x10..=0x43 if id & 0xf < 4 => Some(((id >> 4) as usize - 1) * 4 + (id & 0xf) as usize),
            SATURATED_GROUPS | SATURATED_KEYS => Some(16 + (id - SATURATED_GROUPS) as usize),
            ANCHOR_GROUPS..=ANCHOR_COUNTS => Some(18 + (id - ANCHOR_GROUPS) as usize),
            SLOT_FLAGS..=DIGESTS => Some(21 + (id - SLOT_FLAGS) as usize),
            _ => None,
        }
    }
}

const FLAG_LIVE: u8 = 1;
const LABEL_SHIFT: u8 = 1;
const NO_FAMILY: u32 = u32::MAX;

/// Index base error.
#[derive(Debug, thiserror::Error)]
pub enum IndexFileError {
    /// Reading or writing the file failed.
    #[error("index file {path}: {source}")]
    Io {
        /// File path.
        path: PathBuf,
        /// Underlying error.
        source: std::io::Error,
    },
    /// The file is not a valid SYLX v1 base.
    #[error("index file {path}: {reason}")]
    Format {
        /// File path.
        path: PathBuf,
        /// What is wrong.
        reason: String,
    },
    /// The checksum does not match the content.
    #[error("index file {0}: checksum mismatch")]
    Checksum(PathBuf),
}

/// Header fields of a base.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BaseHeader {
    /// Store epoch the base reflects.
    pub epoch: u64,
    /// References ever seen up to the epoch (slots).
    pub slot_count: u64,
    /// Slots not revoked at the epoch.
    pub live_count: u64,
    /// Live malicious references.
    pub n_malicious: u64,
    /// Document-frequency cap of the spaced-seed tier.
    pub gapped_max_df: u64,
    /// Distinct 7-gram keys.
    pub distinct_seven: u64,
    /// Store history rows up to the epoch.
    pub history_rows: u64,
    /// Largest store history sequence number up to the epoch.
    pub history_max_seq: i64,
    /// Store history fingerprint up to the epoch
    /// (`komainu_av_store::HistoryMarker::fingerprint`).
    pub history_fingerprint: [u8; 32],
    /// File checksum.
    pub checksum: [u8; 32],
}

impl BaseHeader {
    /// Checksum as `sha256:<hex>`.
    pub fn checksum_hex(&self) -> String {
        format!("sha256:{}", hex(&self.checksum))
    }
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

/// 64-bit hash of a reference id (first 8 bytes of its SHA-256).
fn id_hash(id: &str) -> u64 {
    let d = Sha256::digest(id.as_bytes());
    u64::from_le_bytes(d[..8].try_into().expect("8 bytes"))
}

fn label_code(label: ReferenceLabel) -> u8 {
    match label {
        ReferenceLabel::Malicious => 0,
        ReferenceLabel::Benign => 1,
        ReferenceLabel::Ambiguous => 2,
    }
}

fn label_of(code: u8) -> Option<ReferenceLabel> {
    match code {
        0 => Some(ReferenceLabel::Malicious),
        1 => Some(ReferenceLabel::Benign),
        2 => Some(ReferenceLabel::Ambiguous),
        _ => None,
    }
}

/// What a base is built from.
#[derive(Debug, Clone, Copy)]
pub struct BaseSource<'a> {
    /// Store epoch.
    pub epoch: u64,
    /// Slots in first-seen order: `(reference_id, live record or None)`.
    pub slots: &'a [(String, Option<ReferenceRecord>)],
    /// Spaced-seed document-frequency cap (the index default is 256).
    pub gapped_max_df: usize,
    /// Store history rows up to the epoch.
    pub history_rows: u64,
    /// Largest store history sequence number up to the epoch.
    pub history_max_seq: i64,
    /// Store history fingerprint up to the epoch.
    pub history_fingerprint: [u8; 32],
    /// Copy mode, owner and group from this file (the store database), so
    /// the unprivileged worker can read the base exactly when it can read
    /// the store. The owner change is skipped when not permitted.
    pub permissions_from: Option<&'a Path>,
}

/// Streams sections into the file body: each section starts 64-byte
/// aligned, the body hash runs along, the section table is collected for
/// the header (written last, over the reserved first page).
struct SectionWriter {
    w: BufWriter<std::fs::File>,
    pos: usize,
    body: Sha256,
    table: Vec<(u64, u64, u64)>,
    open: Option<(u64, usize)>,
}

impl SectionWriter {
    fn new(file: std::fs::File) -> std::io::Result<Self> {
        let mut w = BufWriter::with_capacity(1 << 20, file);
        w.write_all(&[0u8; BODY_OFFSET])?;
        Ok(Self {
            w,
            pos: BODY_OFFSET,
            body: Sha256::new(),
            table: Vec::new(),
            open: None,
        })
    }

    fn begin(&mut self, id: u64) -> std::io::Result<()> {
        debug_assert!(self.open.is_none());
        let aligned = self.pos.div_ceil(ALIGN) * ALIGN;
        let pad = [0u8; ALIGN];
        self.write(&pad[..aligned - self.pos])?;
        self.open = Some((id, self.pos));
        Ok(())
    }

    fn write(&mut self, bytes: &[u8]) -> std::io::Result<()> {
        self.w.write_all(bytes)?;
        self.body.update(bytes);
        self.pos += bytes.len();
        Ok(())
    }

    fn end(&mut self) {
        let (id, start) = self.open.take().expect("open section");
        self.table
            .push((id, start as u64, (self.pos - start) as u64));
    }

    fn section<T: bytemuck::Pod>(&mut self, id: u64, values: &[T]) -> std::io::Result<()> {
        self.begin(id)?;
        self.write(bytemuck::cast_slice(values))?;
        self.end();
        Ok(())
    }

    /// Offsets (`u64`, `n + 1`) and blob sections of a string list.
    fn strings<'s>(
        &mut self,
        offsets_id: u64,
        blob_id: u64,
        items: impl Iterator<Item = &'s str> + Clone,
    ) -> std::io::Result<()> {
        self.begin(offsets_id)?;
        let mut at = 0u64;
        for s in items.clone() {
            self.write(&at.to_le_bytes())?;
            at += s.len() as u64;
        }
        self.write(&at.to_le_bytes())?;
        self.end();
        self.begin(blob_id)?;
        for s in items {
            self.write(s.as_bytes())?;
        }
        self.end();
        Ok(())
    }

    /// The four sections of a posting table, streamed group by group.
    fn postings(&mut self, tier: usize, table: &PostingTable) -> Result<(), String> {
        let io = |e: std::io::Error| e.to_string();
        let mut groups = Vec::new();
        let mut keys = 0u64;
        for (effective, k, _, _) in table.group_slices() {
            groups.extend([effective, keys, keys + k.len() as u64]);
            keys += k.len() as u64;
        }
        self.section(sec::tier(tier, 0), &groups).map_err(io)?;
        self.begin(sec::tier(tier, 1)).map_err(io)?;
        for (_, k, _, _) in table.group_slices() {
            self.write(bytemuck::cast_slice(k)).map_err(io)?;
        }
        self.end();
        self.begin(sec::tier(tier, 2)).map_err(io)?;
        let mut base = 0u64;
        let mut chunk: Vec<u32> = Vec::with_capacity(1 << 16);
        for (_, k, offsets, postings) in table.group_slices() {
            for &o in &offsets[..k.len()] {
                let global = u32::try_from(base + u64::from(o))
                    .map_err(|_| "posting table exceeds u32 offsets".to_owned())?;
                chunk.push(global);
                if chunk.len() == chunk.capacity() {
                    self.write(bytemuck::cast_slice(&chunk)).map_err(io)?;
                    chunk.clear();
                }
            }
            base += postings.len() as u64;
        }
        chunk
            .push(u32::try_from(base).map_err(|_| "posting table exceeds u32 offsets".to_owned())?);
        self.write(bytemuck::cast_slice(&chunk)).map_err(io)?;
        self.end();
        self.begin(sec::tier(tier, 3)).map_err(io)?;
        for (_, _, _, postings) in table.group_slices() {
            self.write(bytemuck::cast_slice(postings)).map_err(io)?;
        }
        self.end();
        Ok(())
    }
}

/// Builds the base of `source` and writes it atomically to `path`
/// (temporary file in the same directory, `fsync`, `rename`, directory
/// `fsync`). Returns the header of the written file.
///
/// The tiers are built and written one at a time, so the peak memory is
/// one posting table plus its build pairs, not the whole index.
///
/// # Errors
///
/// I/O errors, or a table that exceeds the format limits.
pub fn write_base_index(
    path: &Path,
    source: &BaseSource<'_>,
) -> Result<BaseHeader, IndexFileError> {
    let format = |reason: String| IndexFileError::Format {
        path: path.to_path_buf(),
        reason,
    };
    let slots = source.slots;
    let slot_count = u32::try_from(slots.len()).map_err(|_| format("too many slots".into()))?;
    let dir = path.parent().unwrap_or_else(|| Path::new("."));
    let tmp = dir.join(format!(
        ".{}.tmp-{}",
        path.file_name().and_then(|n| n.to_str()).unwrap_or("index"),
        std::process::id()
    ));
    let result = write_body_and_header(&tmp, path, dir, source, slot_count);
    if result.is_err() {
        let _ = std::fs::remove_file(&tmp);
    }
    result.map_err(|e| match e {
        WriteError::Io(source) => IndexFileError::Io {
            path: path.to_path_buf(),
            source,
        },
        WriteError::Format(reason) => format(reason),
    })
}

enum WriteError {
    Io(std::io::Error),
    Format(String),
}

impl From<std::io::Error> for WriteError {
    fn from(e: std::io::Error) -> Self {
        Self::Io(e)
    }
}

fn write_body_and_header(
    tmp: &Path,
    path: &Path,
    dir: &Path,
    source: &BaseSource<'_>,
    slot_count: u32,
) -> Result<BaseHeader, WriteError> {
    use std::io::{Seek, SeekFrom};
    let slots = source.slots;
    let file = std::fs::File::create(tmp)?;
    if let Some(template) = source.permissions_from {
        use std::os::unix::fs::{MetadataExt, PermissionsExt};
        let meta = std::fs::metadata(template)?;
        file.set_permissions(std::fs::Permissions::from_mode(meta.mode() & 0o777))?;
        // Only root may give the file away; an owner who builds their own
        // base keeps it.
        let _ = std::os::unix::fs::fchown(&file, Some(meta.uid()), Some(meta.gid()));
    }
    let mut out = SectionWriter::new(file)?;

    // Posting tiers, one at a time.
    let live_items: Vec<(u32, &Digest)> = slots
        .iter()
        .enumerate()
        .filter_map(|(i, (_, r))| r.as_ref().map(|r| (i as u32, &r.ssdeep_digest)))
        .collect();
    let mut distinct_seven = 0u64;
    for (t, tier) in [Tier::Seven, Tier::Five, Tier::Four, Tier::Gapped]
        .into_iter()
        .enumerate()
    {
        let (table, dropped) = match tier {
            Tier::Gapped if source.gapped_max_df == 0 => (PostingTable::default(), Vec::new()),
            Tier::Gapped => build_tier(&live_items, tier, Some(source.gapped_max_df)),
            _ => build_tier(&live_items, tier, None),
        };
        if tier == Tier::Seven {
            distinct_seven = table.len() as u64;
        }
        out.postings(t, &table).map_err(WriteError::Format)?;
        drop(table);
        if tier == Tier::Gapped {
            let (groups, keys) = flatten_key_sets(&dropped);
            out.section(sec::SATURATED_GROUPS, &groups)?;
            out.section(sec::SATURATED_KEYS, &keys)?;
        }
    }
    drop(live_items);

    // Store-evidence anchors.
    let anchors = anchor_counts(slots.iter().filter_map(|(_, r)| {
        r.as_ref()
            .map(|r| (&r.ssdeep_digest, r.label == ReferenceLabel::Malicious))
    }));
    let (ag, ak, ac) = anchors.flatten();
    drop(anchors);
    out.section(sec::ANCHOR_GROUPS, &ag)?;
    out.section(sec::ANCHOR_KEYS, &ak)?;
    out.section(sec::ANCHOR_COUNTS, &ac)?;

    // Slots: flags, families (first-seen order over live slots).
    let mut family_names: Vec<&str> = Vec::new();
    let mut family_of: std::collections::HashMap<&str, u32> = std::collections::HashMap::new();
    let mut slot_family = Vec::with_capacity(slots.len());
    let mut flags = Vec::with_capacity(slots.len());
    let (mut live, mut n_mal) = (0u64, 0u64);
    for (_, record) in slots {
        match record {
            Some(r) => {
                let next = family_names.len() as u32;
                let id = *family_of
                    .entry(r.family_or_project.as_str())
                    .or_insert_with(|| {
                        family_names.push(r.family_or_project.as_str());
                        next
                    });
                slot_family.push(id);
                flags.push(FLAG_LIVE | (label_code(r.label) << LABEL_SHIFT));
                live += 1;
                n_mal += u64::from(r.label == ReferenceLabel::Malicious);
            }
            None => {
                slot_family.push(NO_FAMILY);
                flags.push(label_code(ReferenceLabel::Ambiguous) << LABEL_SHIFT);
            }
        }
    }
    let mut family_sorted: Vec<u32> = (0..family_names.len() as u32).collect();
    family_sorted.sort_unstable_by_key(|&i| family_names[i as usize]);
    out.section(sec::SLOT_FLAGS, &flags)?;
    out.section(sec::SLOT_FAMILY, &slot_family)?;
    out.strings(
        sec::FAMILY_OFFSETS,
        sec::FAMILY_NAMES,
        family_names.iter().copied(),
    )?;
    out.section(sec::FAMILY_SORTED, &family_sorted)?;
    out.strings(
        sec::REF_ID_OFFSETS,
        sec::REF_IDS,
        slots.iter().map(|(id, _)| id.as_str()),
    )?;
    let mut ref_hash: Vec<(u64, u32)> = slots
        .iter()
        .enumerate()
        .map(|(i, (id, _))| (id_hash(id), i as u32))
        .collect();
    ref_hash.sort_unstable();
    out.section(
        sec::REF_HASH,
        &ref_hash.iter().map(|&(h, _)| h).collect::<Vec<u64>>(),
    )?;
    out.section(
        sec::REF_HASH_SLOT,
        &ref_hash.iter().map(|&(_, s)| s).collect::<Vec<u32>>(),
    )?;
    drop(ref_hash);
    let digest_strings: Vec<String> = slots
        .iter()
        .map(|(_, r)| {
            r.as_ref()
                .map(|r| r.ssdeep_digest.to_string())
                .unwrap_or_default()
        })
        .collect();
    out.strings(
        sec::DIGEST_OFFSETS,
        sec::DIGESTS,
        digest_strings.iter().map(String::as_str),
    )?;
    if out.table.len() > MAX_SECTIONS {
        return Err(WriteError::Format("too many sections".into()));
    }

    let mut header = BaseHeader {
        epoch: source.epoch,
        slot_count: u64::from(slot_count),
        live_count: live,
        n_malicious: n_mal,
        gapped_max_df: source.gapped_max_df as u64,
        distinct_seven,
        history_rows: source.history_rows,
        history_max_seq: source.history_max_seq,
        history_fingerprint: source.history_fingerprint,
        checksum: [0; 32],
    };
    let SectionWriter { w, body, table, .. } = out;
    let body_hash = body.finalize();
    let mut outer = Sha256::new();
    outer.update(body_hash);
    outer.update(header_bytes(&header, &table));
    header.checksum = outer.finalize().into();
    let mut file = w.into_inner().map_err(|e| e.into_error())?;
    file.seek(SeekFrom::Start(0))?;
    file.write_all(&header_bytes(&header, &table))?;
    file.sync_all()?;
    drop(file);
    std::fs::rename(tmp, path)?;
    if let Ok(d) = std::fs::File::open(dir) {
        let _ = d.sync_all();
    }
    Ok(header)
}

fn header_bytes(h: &BaseHeader, table: &[(u64, u64, u64)]) -> Vec<u8> {
    let mut b = Vec::with_capacity(BODY_OFFSET);
    b.extend_from_slice(MAGIC);
    b.extend_from_slice(&VERSION.to_le_bytes());
    b.extend_from_slice(&ENDIAN_PROBE.to_le_bytes());
    for v in [
        h.epoch,
        h.slot_count,
        h.live_count,
        h.n_malicious,
        h.gapped_max_df,
        h.distinct_seven,
        h.history_rows,
    ] {
        b.extend_from_slice(&v.to_le_bytes());
    }
    b.extend_from_slice(&h.history_max_seq.to_le_bytes());
    b.extend_from_slice(&(table.len() as u64).to_le_bytes());
    b.extend_from_slice(&h.checksum);
    b.extend_from_slice(&h.history_fingerprint);
    b.extend_from_slice(&[0u8; 8]);
    debug_assert_eq!(b.len(), HEADER_FIXED);
    for &(id, off, len) in table {
        b.extend_from_slice(&id.to_le_bytes());
        b.extend_from_slice(&off.to_le_bytes());
        b.extend_from_slice(&len.to_le_bytes());
    }
    b.resize(BODY_OFFSET, 0);
    b
}

fn read_u64(b: &[u8], at: usize) -> u64 {
    u64::from_le_bytes(b[at..at + 8].try_into().expect("8 bytes"))
}

/// A memory-mapped index base.
pub struct BaseIndex {
    path: PathBuf,
    map: memmap2::Mmap,
    header: BaseHeader,
    /// `(offset, length)` by dense section index ([`sec::dense`]); a
    /// fixed array, because every lookup goes through it.
    sections: [(usize, usize); sec::COUNT],
}

impl std::fmt::Debug for BaseIndex {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("BaseIndex")
            .field("path", &self.path)
            .field("header", &self.header)
            .finish_non_exhaustive()
    }
}

impl BaseIndex {
    /// Maps `path` read-only and validates the header and section table
    /// (not the checksum: see [`BaseIndex::verify`]).
    ///
    /// # Errors
    ///
    /// I/O errors and format violations.
    pub fn open(path: &Path) -> Result<Self, IndexFileError> {
        let io = |source: std::io::Error| IndexFileError::Io {
            path: path.to_path_buf(),
            source,
        };
        let bad = |reason: &str| IndexFileError::Format {
            path: path.to_path_buf(),
            reason: reason.to_owned(),
        };
        let file = std::fs::File::open(path).map_err(io)?;
        // SAFETY: the mapping is read-only and the file is only ever
        // replaced by `rename` (never truncated or written in place, see
        // the module documentation), so the mapped bytes stay valid for the
        // lifetime of `map`. All reads below are bounds-checked slices.
        #[allow(unsafe_code)]
        let map = unsafe { memmap2::Mmap::map(&file) }.map_err(io)?;
        // Lookups jump around the file: read-around would pull in (and
        // charge to the worker) far more pages than a query touches.
        let _ = map.advise(memmap2::Advice::Random);
        let b: &[u8] = &map;
        if b.len() < BODY_OFFSET || &b[..8] != MAGIC {
            return Err(bad("not a SYLX index base"));
        }
        let version = u32::from_le_bytes(b[8..12].try_into().expect("4"));
        if version != VERSION {
            return Err(bad(&format!("unsupported version {version}")));
        }
        if u32::from_le_bytes(b[12..16].try_into().expect("4")) != ENDIAN_PROBE {
            return Err(bad("endianness mismatch"));
        }
        let header = BaseHeader {
            epoch: read_u64(b, 16),
            slot_count: read_u64(b, 24),
            live_count: read_u64(b, 32),
            n_malicious: read_u64(b, 40),
            gapped_max_df: read_u64(b, 48),
            distinct_seven: read_u64(b, 56),
            history_rows: read_u64(b, 64),
            history_max_seq: read_u64(b, 72) as i64,
            checksum: b[88..120].try_into().expect("32"),
            history_fingerprint: b[120..152].try_into().expect("32"),
        };
        let n = read_u64(b, 80) as usize;
        if n > MAX_SECTIONS {
            return Err(bad("section table too large"));
        }
        if header.slot_count > u64::from(u32::MAX) || header.live_count > header.slot_count {
            return Err(bad("inconsistent slot counts"));
        }
        let mut sections = [(0usize, 0usize); sec::COUNT];
        for i in 0..n {
            let at = HEADER_FIXED + 24 * i;
            let (id, off, len) = (read_u64(b, at), read_u64(b, at + 8), read_u64(b, at + 16));
            let (off, len) = (off as usize, len as usize);
            if off < BODY_OFFSET || off % 8 != 0 || off.checked_add(len).is_none_or(|e| e > b.len())
            {
                return Err(bad(&format!("section {id:#x} out of bounds")));
            }
            if let Some(d) = sec::dense(id) {
                sections[d] = (off, len);
            }
        }
        let index = Self {
            path: path.to_path_buf(),
            map,
            header,
            sections,
        };
        let s = index.header.slot_count as usize;
        let need = [
            (sec::SLOT_FLAGS, s),
            (sec::SLOT_FAMILY, 4 * s),
            (sec::REF_ID_OFFSETS, 8 * (s + 1)),
            (sec::DIGEST_OFFSETS, 8 * (s + 1)),
            (sec::REF_HASH, 8 * s),
            (sec::REF_HASH_SLOT, 4 * s),
        ];
        for (id, len) in need {
            if index.bytes(id).len() != len {
                return Err(bad(&format!("section {id:#x} has the wrong size")));
            }
        }
        for t in 0..4 {
            let keys = index.u64s(sec::tier(t, 1)).len();
            if index.u32s(sec::tier(t, 2)).len() != keys + 1 {
                return Err(bad("posting offsets do not match keys"));
            }
        }
        Ok(index)
    }

    /// Recomputes the checksum over the whole file.
    ///
    /// # Errors
    ///
    /// [`IndexFileError::Checksum`] on mismatch.
    pub fn verify(&self) -> Result<(), IndexFileError> {
        let b: &[u8] = &self.map;
        // One sequential pass: let the kernel read ahead, then return to
        // the random-access advice of lookups.
        let _ = self.map.advise(memmap2::Advice::Sequential);
        let body_hash = Sha256::digest(&b[BODY_OFFSET..]);
        let _ = self.map.advise(memmap2::Advice::Random);
        let mut head = b[..BODY_OFFSET].to_vec();
        head[88..120].fill(0);
        let mut outer = Sha256::new();
        outer.update(body_hash);
        outer.update(&head);
        let sum: [u8; 32] = outer.finalize().into();
        if sum == self.header.checksum {
            Ok(())
        } else {
            Err(IndexFileError::Checksum(self.path.clone()))
        }
    }

    /// Header fields.
    pub fn header(&self) -> &BaseHeader {
        &self.header
    }

    /// File path.
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Size of the mapping in bytes.
    pub fn mapped_bytes(&self) -> usize {
        self.map.len()
    }

    fn bytes(&self, id: u64) -> &[u8] {
        sec::dense(id)
            .and_then(|d| {
                let (off, len) = self.sections[d];
                self.map.get(off..off + len)
            })
            .unwrap_or(&[])
    }

    fn u64s(&self, id: u64) -> &[u64] {
        bytemuck::try_cast_slice(self.bytes(id)).unwrap_or(&[])
    }

    fn u32s(&self, id: u64) -> &[u32] {
        bytemuck::try_cast_slice(self.bytes(id)).unwrap_or(&[])
    }

    fn string(&self, offsets: u64, blob: u64, i: usize) -> Option<&str> {
        let off = self.u64s(offsets);
        let (a, b) = (*off.get(i)? as usize, *off.get(i + 1)? as usize);
        std::str::from_utf8(self.bytes(blob).get(a..b)?).ok()
    }

    /// Posting table of one tier.
    pub(crate) fn tier(&self, tier: Tier) -> FlatPostingsView<'_> {
        let t = match tier {
            Tier::Seven => 0,
            Tier::Five => 1,
            Tier::Four => 2,
            Tier::Gapped => 3,
        };
        FlatPostingsView {
            groups: self.u64s(sec::tier(t, 0)),
            keys: self.u64s(sec::tier(t, 1)),
            offsets: self.u32s(sec::tier(t, 2)),
            postings: self.u32s(sec::tier(t, 3)),
        }
    }

    /// Spaced seeds dropped by the document-frequency cap.
    pub(crate) fn saturated(&self) -> FlatKeySetView<'_> {
        FlatKeySetView {
            groups: self.u64s(sec::SATURATED_GROUPS),
            keys: self.u64s(sec::SATURATED_KEYS),
        }
    }

    /// Anchor counts of the live slots.
    pub(crate) fn anchors(&self) -> FlatCountsView<'_> {
        FlatCountsView {
            groups: self.u64s(sec::ANCHOR_GROUPS),
            keys: self.u64s(sec::ANCHOR_KEYS),
            counts: self.u32s(sec::ANCHOR_COUNTS),
        }
    }

    /// Number of slots.
    pub fn slot_count(&self) -> u32 {
        self.header.slot_count as u32
    }

    /// True when the slot holds a live (not revoked) reference.
    pub fn slot_live(&self, slot: u32) -> bool {
        self.bytes(sec::SLOT_FLAGS)
            .get(slot as usize)
            .is_some_and(|f| f & FLAG_LIVE != 0)
    }

    /// Label of a live slot.
    pub fn slot_label(&self, slot: u32) -> Option<ReferenceLabel> {
        let f = *self.bytes(sec::SLOT_FLAGS).get(slot as usize)?;
        if f & FLAG_LIVE == 0 {
            return None;
        }
        label_of(f >> LABEL_SHIFT)
    }

    /// Family id of a slot (`u32::MAX` for a dead slot).
    pub fn slot_family_id(&self, slot: u32) -> u32 {
        self.u32s(sec::SLOT_FAMILY)
            .get(slot as usize)
            .copied()
            .unwrap_or(NO_FAMILY)
    }

    /// Number of distinct family names.
    pub fn family_count(&self) -> u32 {
        self.u32s(sec::FAMILY_SORTED).len() as u32
    }

    /// Family name of an id.
    pub fn family_name(&self, id: u32) -> Option<&str> {
        self.string(sec::FAMILY_OFFSETS, sec::FAMILY_NAMES, id as usize)
    }

    /// Id of a family name, if the base knows it.
    pub fn family_id_of(&self, name: &str) -> Option<u32> {
        let sorted = self.u32s(sec::FAMILY_SORTED);
        let i = sorted
            .binary_search_by(|&id| self.family_name(id).unwrap_or("").cmp(name))
            .ok()?;
        sorted.get(i).copied()
    }

    /// Reference id of a slot.
    pub fn reference_id(&self, slot: u32) -> Option<&str> {
        self.string(sec::REF_ID_OFFSETS, sec::REF_IDS, slot as usize)
    }

    /// Canonical digest string of a live slot.
    pub fn digest_str(&self, slot: u32) -> Option<&str> {
        self.string(sec::DIGEST_OFFSETS, sec::DIGESTS, slot as usize)
            .filter(|s| !s.is_empty())
    }

    /// Parsed digest of a live slot.
    pub fn digest(&self, slot: u32) -> Option<Digest> {
        self.digest_str(slot)?.parse().ok()
    }

    /// Slot of a reference id.
    pub fn slot_of(&self, reference_id: &str) -> Option<u32> {
        let hashes = self.u64s(sec::REF_HASH);
        let slots = self.u32s(sec::REF_HASH_SLOT);
        let h = id_hash(reference_id);
        let start = hashes.partition_point(|&x| x < h);
        (start..hashes.len())
            .take_while(|&i| hashes[i] == h)
            .filter_map(|i| slots.get(i).copied())
            .find(|&slot| self.reference_id(slot) == Some(reference_id))
    }
}

/// Checks that `base` can serve `store` at `epoch` with a delta: the base
/// epoch is not newer, the store keeps its history and the history up to
/// the base epoch is the one the base was built from (row count and last
/// sequence number), and the spaced-seed cap is the one the in-memory
/// index would use.
///
/// # Errors
///
/// A human-readable reason when the base must not be used (the caller
/// builds the index in memory instead, or rebuilds the base).
pub fn check_base_for_store(
    store: &komainu_av_store::ReferenceStore,
    base: &BaseIndex,
    epoch: u64,
    gapped_max_df: usize,
) -> Result<(), String> {
    let header = base.header();
    if header.epoch > epoch {
        return Err(format!(
            "base epoch {} is newer than the store epoch {epoch}",
            header.epoch
        ));
    }
    if header.gapped_max_df != gapped_max_df as u64 {
        return Err(format!(
            "base spaced-seed cap {} differs from {gapped_max_df}",
            header.gapped_max_df
        ));
    }
    if !store.has_history() {
        return Err("the store has no history table".to_owned());
    }
    let marker = store
        .history_marker(header.epoch)
        .map_err(|err| err.to_string())?;
    if marker.rows != header.history_rows
        || marker.max_seq != header.history_max_seq
        || marker.fingerprint != header.history_fingerprint
    {
        return Err(format!(
            "base was built from a different store history (rows {} vs {}, last seq {} vs {}, fingerprint {})",
            header.history_rows,
            marker.rows,
            header.history_max_seq,
            marker.max_seq,
            if marker.fingerprint == header.history_fingerprint { "equal" } else { "differs" }
        ));
    }
    Ok(())
}

/// Builds the base of the store's `epoch` (current when `None`) and writes
/// it atomically to `path`.
///
/// # Errors
///
/// Store errors (as text) and [`IndexFileError`]s.
///
/// `permissions_from`: see [`BaseSource::permissions_from`].
pub fn build_base_from_store(
    store: &komainu_av_store::ReferenceStore,
    epoch: Option<u64>,
    path: &Path,
    gapped_max_df: usize,
    permissions_from: Option<&Path>,
) -> Result<BaseHeader, String> {
    let slots = store.slots(epoch).map_err(|err| err.to_string())?;
    write_base_index(
        path,
        &BaseSource {
            epoch: slots.epoch,
            slots: &slots.slots,
            gapped_max_df,
            history_rows: slots.marker.rows,
            history_max_seq: slots.marker.max_seq,
            history_fingerprint: slots.marker.fingerprint,
            permissions_from,
        },
    )
    .map_err(|err| err.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use komainu_av_core::Score;

    fn rec(id: &str, digest: &str, label: ReferenceLabel, family: &str) -> ReferenceRecord {
        ReferenceRecord {
            reference_id: id.to_owned(),
            ssdeep_digest: digest.parse().expect("digest"),
            label,
            family_or_project: family.to_owned(),
            label_confidence: Score::new(1.0).expect("score"),
            source_manifest: "t".to_owned(),
            available_at: 0,
            revoked_at: None,
        }
    }

    #[test]
    fn dense_section_indices_are_unique() {
        let mut ids: Vec<u64> = (0..4)
            .flat_map(|t| (0..4).map(move |p| sec::tier(t, p)))
            .collect();
        ids.extend([sec::SATURATED_GROUPS, sec::SATURATED_KEYS]);
        ids.extend(sec::ANCHOR_GROUPS..=sec::ANCHOR_COUNTS);
        ids.extend(sec::SLOT_FLAGS..=sec::DIGESTS);
        let mut dense: Vec<usize> = ids
            .iter()
            .map(|&id| sec::dense(id).expect("known"))
            .collect();
        dense.sort_unstable();
        assert_eq!(dense, (0..sec::COUNT).collect::<Vec<_>>());
        assert_eq!(sec::dense(0x14), None);
        assert_eq!(sec::dense(0x99), None);
    }

    #[test]
    fn round_trip_header_records_and_checksum() {
        let dir = std::env::temp_dir().join(format!("sylx-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("dir");
        let path = dir.join("references.idx");
        let slots = vec![
            (
                "a".to_owned(),
                Some(rec(
                    "a",
                    "3:AXGBicFlgVNhBGcL6wCrFQEv:AXGHsNhxLsr2C",
                    ReferenceLabel::Malicious,
                    "mirai",
                )),
            ),
            ("b".to_owned(), None),
            (
                "c".to_owned(),
                Some(rec(
                    "c",
                    "3:AXGBicFlIHBGcL6wCrFQEv:AXGH6xLsr2C",
                    ReferenceLabel::Benign,
                    "coreutils",
                )),
            ),
        ];
        let h = write_base_index(
            &path,
            &BaseSource {
                epoch: 7,
                slots: &slots,
                gapped_max_df: 256,
                history_rows: 4,
                history_max_seq: 4,
                history_fingerprint: [7; 32],
                permissions_from: None,
            },
        )
        .expect("write");
        let base = BaseIndex::open(&path).expect("open");
        base.verify().expect("checksum");
        assert_eq!(*base.header(), h);
        assert_eq!(
            (h.epoch, h.slot_count, h.live_count, h.n_malicious),
            (7, 3, 2, 1)
        );
        assert!(base.slot_live(0) && !base.slot_live(1) && base.slot_live(2));
        assert_eq!(base.slot_label(0), Some(ReferenceLabel::Malicious));
        assert_eq!(base.slot_label(1), None);
        assert_eq!(base.reference_id(1), Some("b"));
        assert_eq!(base.slot_of("c"), Some(2));
        assert_eq!(base.slot_of("b"), Some(1));
        assert_eq!(base.slot_of("zzz"), None);
        assert_eq!(
            base.digest(2),
            slots[2].1.as_ref().map(|r| r.ssdeep_digest.clone())
        );
        assert_eq!(base.digest_str(1), None);
        let fid = base.slot_family_id(2);
        assert_eq!(base.family_name(fid), Some("coreutils"));
        assert_eq!(base.family_id_of("mirai"), Some(base.slot_family_id(0)));
        assert_eq!(base.family_id_of("nope"), None);

        // A flipped byte in the body fails verification, not opening.
        let mut bytes = std::fs::read(&path).expect("read");
        let last = bytes.len() - 1;
        bytes[last] ^= 0xff;
        let broken = dir.join("broken.idx");
        std::fs::write(&broken, &bytes).expect("write");
        let opened = BaseIndex::open(&broken).expect("structure is intact");
        assert!(matches!(opened.verify(), Err(IndexFileError::Checksum(_))));
        std::fs::remove_dir_all(&dir).ok();
    }
}
