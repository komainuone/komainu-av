//! Layer B IDF tables for the Phase 7 pair features (issue #18).
//!
//! The reference specification (§3.5) defines the weight of a gram key
//! `k = (effective_block_size, gram)` as
//!
//! ```text
//! idf(k) = ln((1 + N) / (1 + df(k)))
//! ```
//!
//! with `N` the number of documents of the index the table was built from
//! and `df(k)` the number of documents containing the key. An **unknown**
//! key weighs `10.0` — neither zero nor one — exactly as in the Python
//! reference implementation.
//!
//! The tables are stored in the binary `SYID` format of the reference
//! package: magic `SYID`, version 1, the gram length `q`, the document
//! count and the records sorted by `(eff_bs, gram)`. The source of the
//! tables is swappable (the specification requires the training and the
//! inference corpus to use the same IDF); the tables in the bundle are the
//! production ones, the shipped reference tables exist for the parity
//! tests.

use std::collections::HashMap;
use std::path::Path;

use komainu_av_digest::Digest;
use thiserror::Error;

/// Error type of the IDF table reader.
#[derive(Debug, Error, PartialEq)]
pub enum IdfError {
    /// The file is not a `SYID` table.
    #[error("not an SYID table: bad magic")]
    BadMagic,
    /// The table version is not supported.
    #[error("unsupported SYID version {0}")]
    UnsupportedVersion(u32),
    /// The file ended inside a structure.
    #[error("SYID table truncated inside {0}")]
    Truncated(&'static str),
    /// The table content violates its own invariants.
    #[error("SYID table integrity failure: {0}")]
    Integrity(String),
    /// An I/O error while reading the table.
    #[error("SYID table I/O error: {0}")]
    Io(String),
}

impl From<std::io::Error> for IdfError {
    fn from(err: std::io::Error) -> Self {
        IdfError::Io(err.to_string())
    }
}

/// Magic bytes of the binary table format.
const MAGIC: &[u8; 4] = b"SYID";
/// Supported table version.
const VERSION: u32 = 1;
/// Weight of a key that is not in the table.
pub const UNKNOWN_KEY_WEIGHT: f64 = 10.0;

/// One gram key: the effective block size and the gram bytes.
type Key = (u32, Vec<u8>);

/// The IDF tables of one corpus, one per gram length (3, 4 and 5).
#[derive(Debug, Clone, Default)]
pub struct IdfTables {
    /// Document count of the corpus the tables were built from.
    pub n_docs: u32,
    /// Gram length of each table.
    q: HashMap<u8, HashMap<Key, u16>>,
}

impl IdfTables {
    /// Loads the tables for `q ∈ {3, 4, 5}` from `dir`
    /// (`idf_{corpus}_{q}g.bin`).
    ///
    /// # Errors
    ///
    /// Returns [`IdfError`] when a table is missing, malformed or violates
    /// its invariants.
    pub fn load_dir(dir: &Path, corpus: &str) -> Result<Self, IdfError> {
        let mut tables = HashMap::new();
        let mut n_docs = 0u32;
        for q in [3u8, 4, 5] {
            let path = dir.join(format!("idf_{corpus}_{q}g.bin"));
            let (table, docs) = load_table(&path, q)?;
            n_docs = docs;
            tables.insert(q, table);
        }
        Ok(Self { n_docs, q: tables })
    }

    /// Builds the tables directly from reference digests (used by tests and
    /// by tooling that works on a corpus in memory).
    pub fn from_records(digests: &[Digest], qs: &[u8]) -> Self {
        let mut tables: HashMap<u8, HashMap<Key, u16>> = HashMap::new();
        for q in qs {
            tables.insert(*q, HashMap::new());
        }
        for digest in digests {
            for channel in digest.channels() {
                let effective = channel.effective_block_size as u32;
                let bytes = channel.sequence.as_bytes();
                for q in qs {
                    let q_len = *q as usize;
                    if bytes.len() < q_len {
                        continue;
                    }
                    let table = tables.get_mut(q).expect("table exists");
                    for i in 0..=bytes.len() - q_len {
                        let key = (effective, bytes[i..i + q_len].to_vec());
                        let entry = table.entry(key).or_insert(0);
                        *entry = entry.saturating_add(1);
                    }
                }
            }
        }
        Self {
            n_docs: digests.len() as u32,
            q: tables,
        }
    }

    /// Assembles the tables from already parsed parts (the SYLM v2 payload
    /// reader).
    pub(crate) fn from_parts(
        docs: Vec<u32>,
        gram_lengths: Vec<u8>,
        tables: Vec<HashMap<Key, u16>>,
    ) -> Self {
        let mut q: HashMap<u8, HashMap<Key, u16>> = HashMap::new();
        for (q_len, table) in gram_lengths.into_iter().zip(tables) {
            q.insert(q_len, table);
        }
        Self {
            n_docs: docs.first().copied().unwrap_or(0),
            q,
        }
    }

    /// The set of gram keys of one digest for a given gram length:
    /// `{(B, g) : g ∈ q-grams(norm1)} ∪ {(2B, g) : g ∈ q-grams(norm2)}`.
    ///
    /// The set contains every gram of the digest, whether it is in the
    /// table or not — the weight of an unknown key is defined by the
    /// specification and not by its absence.
    pub fn gram_key_set(&self, digest: &Digest, q: usize) -> Vec<Key> {
        let mut keys: Vec<Key> = Vec::new();
        for channel in digest.channels() {
            let effective = channel.effective_block_size as u32;
            let bytes = channel.sequence.as_bytes();
            if bytes.len() < q {
                continue;
            }
            for i in 0..=bytes.len() - q {
                let key = (effective, bytes[i..i + q].to_vec());
                if !keys.contains(&key) {
                    keys.push(key);
                }
            }
        }
        keys
    }

    /// The set of gram keys of one digest that are present in the table.
    pub fn key_set(&self, digest: &Digest, q: usize) -> Vec<Key> {
        let q = q as u8;
        let Some(table) = self.q.get(&q) else {
            return Vec::new();
        };
        let mut keys: Vec<Key> = Vec::new();
        for channel in digest.channels() {
            let effective = channel.effective_block_size as u32;
            let bytes = channel.sequence.as_bytes();
            if bytes.len() < q as usize {
                continue;
            }
            for i in 0..=bytes.len() - q as usize {
                let key = (effective, bytes[i..i + q as usize].to_vec());
                if table.contains_key(&key) && !keys.contains(&key) {
                    keys.push(key);
                }
            }
        }
        keys
    }

    /// The IDF weight of one key; unknown keys weigh
    /// [`UNKNOWN_KEY_WEIGHT`].
    pub fn weight(&self, key: &Key) -> f64 {
        let Some(table) = self.q.get(&(key.1.len() as u8)) else {
            return UNKNOWN_KEY_WEIGHT;
        };
        match table.get(key) {
            Some(df) => ((1.0 + f64::from(self.n_docs)) / (1.0 + f64::from(*df))).ln(),
            None => UNKNOWN_KEY_WEIGHT,
        }
    }

    /// Number of keys per gram length, for diagnostics.
    pub fn key_counts(&self) -> Vec<(u8, usize)> {
        let mut counts: Vec<(u8, usize)> =
            self.q.iter().map(|(q, table)| (*q, table.len())).collect();
        counts.sort_unstable();
        counts
    }
}

/// Reads one binary `SYID` table.
fn load_table(path: &Path, expected_q: u8) -> Result<(HashMap<Key, u16>, u32), IdfError> {
    let raw =
        std::fs::read(path).map_err(|err| IdfError::Io(format!("{}: {err}", path.display())))?;
    let mut off = 0usize;

    let take = |off: &mut usize, n: usize, what: &'static str| -> Result<&[u8], IdfError> {
        let end = off.checked_add(n).ok_or(IdfError::Truncated(what))?;
        if end > raw.len() {
            return Err(IdfError::Truncated(what));
        }
        let slice = &raw[*off..end];
        *off = end;
        Ok(slice)
    };

    if take(&mut off, 4, "magic")? != MAGIC {
        return Err(IdfError::BadMagic);
    }
    let version = u32::from_le_bytes(take(&mut off, 4, "version")?.try_into().expect("4 bytes"));
    if version != VERSION {
        return Err(IdfError::UnsupportedVersion(version));
    }
    let q = take(&mut off, 1, "q")?[0];
    if q != expected_q {
        return Err(IdfError::Integrity(format!(
            "table declares q={q}, expected {expected_q}"
        )));
    }
    let _reserved = take(&mut off, 3, "reserved")?;
    let n_docs = u32::from_le_bytes(take(&mut off, 4, "n_docs")?.try_into().expect("4 bytes"));
    let n_recs = u32::from_le_bytes(take(&mut off, 4, "n_recs")?.try_into().expect("4 bytes"));

    let mut table: HashMap<Key, u16> = HashMap::with_capacity(n_recs as usize);
    for _ in 0..n_recs {
        let eff_bs = u32::from_le_bytes(
            take(&mut off, 4, "record eff_bs")?
                .try_into()
                .expect("4 bytes"),
        );
        let gram = take(&mut off, q as usize, "record gram")?.to_vec();
        let df = u16::from_le_bytes(take(&mut off, 2, "record df")?.try_into().expect("2 bytes"));
        if table.insert((eff_bs, gram), df).is_some() {
            return Err(IdfError::Integrity("duplicate record".to_owned()));
        }
    }
    if off != raw.len() {
        return Err(IdfError::Integrity(format!(
            "{} trailing bytes after {n_recs} records",
            raw.len() - off
        )));
    }
    Ok((table, n_docs))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unknown_key_weighs_ten() {
        let tables = IdfTables::default();
        let key = (3u32, b"zzzz".to_vec());
        assert_eq!(tables.weight(&key), UNKNOWN_KEY_WEIGHT);
    }

    #[test]
    fn known_key_uses_inverse_document_frequency() {
        let digest: Digest = "192:ABCD:EFGH".parse().expect("valid");
        let tables = IdfTables::from_records(std::slice::from_ref(&digest), &[4]);
        let key = (192u32, b"ABCD".to_vec());
        let expected = (2.0_f64 / 2.0_f64).ln();
        assert!((tables.weight(&key) - expected).abs() < 1e-12);
    }
}
