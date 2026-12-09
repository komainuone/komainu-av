//! Compact posting tables of the Layer A index (issue #18 backlog,
//! `docs/phase7_index_memory.md`): keys grouped by effective block size, each
//! group a sorted `Vec<u64>` of packed keys with CSR offsets into one
//! contiguous posting array.
//!
//! A `HashMap<(u64, [u8; N]), Vec<u32>>` costs ~93 B per key (key, bucket,
//! `Vec` header) before its postings; this layout costs 12 B per key
//! (8 B packed key + 4 B offset) plus 4 B per posting. Lookups are a binary
//! search. Posting lists keep the order the builder saw (ascending reference
//! positions, duplicates removed), so every lookup returns exactly what the
//! hash map returned and retrieval stays bit-identical.

/// Packs up to eight key bytes into a `u64` (big-endian, so the numeric
/// order is the lexicographic byte order). Keys of one table always have the
/// same length, so packing is injective within a table.
pub(crate) fn pack(bytes: &[u8]) -> u64 {
    debug_assert!(bytes.len() <= 8, "posting keys are at most 8 bytes");
    bytes
        .iter()
        .fold(0u64, |acc, &byte| (acc << 8) | u64::from(byte))
}

/// Packs a spaced-seed key `(template, seed)`.
pub(crate) fn pack_seed(template: u8, seed: [u8; 4]) -> u64 {
    (u64::from(template) << 32) | pack(&seed)
}

/// Keys of one effective block size.
#[derive(Debug, Clone, Default)]
struct Group {
    keys: Vec<u64>,
    /// `keys.len() + 1` offsets into `postings`.
    offsets: Vec<u32>,
    postings: Vec<u32>,
}

impl Group {
    fn get(&self, key: u64) -> Option<&[u32]> {
        let i = self.keys.binary_search(&key).ok()?;
        let (start, end) = (self.offsets[i] as usize, self.offsets[i + 1] as usize);
        Some(&self.postings[start..end])
    }
}

/// Immutable posting table: `(effective_block_size, packed key) -> positions`.
#[derive(Debug, Clone, Default)]
pub(crate) struct PostingTable {
    /// Groups sorted by effective block size (a few dozen at most).
    groups: Vec<(u64, Group)>,
    distinct: usize,
}

impl PostingTable {
    /// Posting list of `key` under `effective`, if the key is indexed.
    pub(crate) fn get(&self, effective: u64, key: u64) -> Option<&[u32]> {
        let g = self
            .groups
            .binary_search_by_key(&effective, |(e, _)| *e)
            .ok()?;
        self.groups[g].1.get(key)
    }

    /// Groups in ascending effective block size as `(effective, keys,
    /// group-local offsets (keys + 1), postings)`; the on-disk writer
    /// streams them without a flat copy (`crate::index_file`).
    pub(crate) fn group_slices(&self) -> impl Iterator<Item = (u64, &[u64], &[u32], &[u32])> {
        self.groups
            .iter()
            .map(|(e, g)| (*e, &g.keys[..], &g.offsets[..], &g.postings[..]))
    }

    /// Every posting of every key (with repeats across keys).
    pub(crate) fn all_postings(&self) -> impl Iterator<Item = &u32> {
        self.groups.iter().flat_map(|(_, g)| g.postings.iter())
    }

    /// Number of distinct keys.
    pub(crate) fn len(&self) -> usize {
        self.distinct
    }

    /// Heap bytes of keys, offsets and postings.
    pub(crate) fn heap_bytes(&self) -> usize {
        self.groups
            .iter()
            .map(|(_, g)| {
                g.keys.capacity() * 8 + g.offsets.capacity() * 4 + g.postings.capacity() * 4
            })
            .sum::<usize>()
            + self.groups.capacity() * std::mem::size_of::<(u64, Group)>()
    }
}

#[cfg(test)]
impl PostingTable {
    /// Flat layout for the on-disk index (`crate::index_file`): group
    /// triples `(effective, key_begin, key_end)`, all keys, global CSR
    /// offsets (`keys + 1`) and all postings.
    ///
    /// # Errors
    ///
    /// When the table holds `u32::MAX` postings or more.
    pub(crate) fn flatten(&self) -> Result<FlatPostings, String> {
        let mut flat = FlatPostings::default();
        for (effective, group) in &self.groups {
            let begin = flat.keys.len() as u64;
            let base = flat.postings.len();
            flat.keys.extend_from_slice(&group.keys);
            for &o in &group.offsets[..group.keys.len()] {
                let global = base + o as usize;
                flat.offsets
                    .push(u32::try_from(global).map_err(|_| "posting table exceeds u32 offsets")?);
            }
            flat.postings.extend_from_slice(&group.postings);
            flat.groups
                .extend([*effective, begin, flat.keys.len() as u64]);
        }
        flat.offsets.push(
            u32::try_from(flat.postings.len()).map_err(|_| "posting table exceeds u32 offsets")?,
        );
        Ok(flat)
    }
}

/// Flat arrays of one posting table (see [`PostingTable::flatten`]).
#[cfg(test)]
#[derive(Debug, Default)]
pub(crate) struct FlatPostings {
    pub(crate) groups: Vec<u64>,
    pub(crate) keys: Vec<u64>,
    pub(crate) offsets: Vec<u32>,
    pub(crate) postings: Vec<u32>,
}

/// Index of the group of `effective` in flat group triples.
fn find_group(groups: &[u64], effective: u64) -> Option<(usize, usize)> {
    let n = groups.len() / 3;
    let (mut lo, mut hi) = (0usize, n);
    while lo < hi {
        let mid = (lo + hi) / 2;
        let e = groups[3 * mid];
        match e.cmp(&effective) {
            std::cmp::Ordering::Less => lo = mid + 1,
            std::cmp::Ordering::Greater => hi = mid,
            std::cmp::Ordering::Equal => {
                let (b, e) = (groups[3 * mid + 1] as usize, groups[3 * mid + 2] as usize);
                return (b <= e).then_some((b, e));
            }
        }
    }
    None
}

/// Read-only view of a flat posting table, e.g. over a memory-mapped file.
///
/// Every access is bounds-checked: a corrupt file yields `None` (or a
/// wrong but in-range answer), never a panic. Integrity is the business of
/// the file checksum (`crate::index_file::BaseIndex::verify`).
#[derive(Debug, Clone, Copy)]
pub(crate) struct FlatPostingsView<'a> {
    pub(crate) groups: &'a [u64],
    pub(crate) keys: &'a [u64],
    pub(crate) offsets: &'a [u32],
    pub(crate) postings: &'a [u32],
}

impl<'a> FlatPostingsView<'a> {
    /// Posting list of `key` under `effective`.
    pub(crate) fn get(&self, effective: u64, key: u64) -> Option<&'a [u32]> {
        let (b, e) = find_group(self.groups, effective)?;
        let keys = self.keys.get(b..e)?;
        let i = b + keys.binary_search(&key).ok()?;
        let start = *self.offsets.get(i)? as usize;
        let end = *self.offsets.get(i + 1)? as usize;
        if start > end {
            return None;
        }
        self.postings.get(start..end)
    }

    /// Number of distinct keys.
    pub(crate) fn len(&self) -> usize {
        self.keys.len()
    }
}

/// Read-only view of sorted key sets per effective block size.
#[derive(Debug, Clone, Copy)]
pub(crate) struct FlatKeySetView<'a> {
    pub(crate) groups: &'a [u64],
    pub(crate) keys: &'a [u64],
}

impl FlatKeySetView<'_> {
    /// True when `key` is in the set of `effective`.
    pub(crate) fn contains(&self, effective: u64, key: u64) -> bool {
        find_group(self.groups, effective)
            .and_then(|(b, e)| self.keys.get(b..e))
            .is_some_and(|keys| keys.binary_search(&key).is_ok())
    }
}

/// Flat layout of key sets: group triples and keys.
pub(crate) fn flatten_key_sets(sets: &[(u64, Vec<u64>)]) -> (Vec<u64>, Vec<u64>) {
    let (mut groups, mut keys) = (Vec::new(), Vec::new());
    for (effective, set) in sets {
        let begin = keys.len() as u64;
        keys.extend_from_slice(set);
        groups.extend([*effective, begin, keys.len() as u64]);
    }
    (groups, keys)
}

/// Collects `(effective, key, position)` triples and freezes them into a
/// [`PostingTable`].
#[derive(Debug, Default)]
pub(crate) struct PostingBuilder {
    pairs: std::collections::HashMap<u64, Vec<(u64, u32)>>,
}

impl PostingBuilder {
    /// Records that reference `position` carries `key` under `effective`.
    pub(crate) fn push(&mut self, effective: u64, key: u64, position: u32) {
        self.pairs
            .entry(effective)
            .or_default()
            .push((key, position));
    }

    /// Sorts, removes duplicate `(key, position)` pairs and drops keys whose
    /// document frequency exceeds `max_df` (`None` keeps every key).
    pub(crate) fn finish(self, max_df: Option<usize>) -> PostingTable {
        self.finish_with_dropped(max_df).0
    }

    /// Like [`Self::finish`], plus the keys dropped by `max_df` per
    /// effective block size (sorted). A layered index base stores them as
    /// *saturated* keys: the key is absent from the monolithic table, and a
    /// delta must not resurrect it (`crate::index_file`).
    pub(crate) fn finish_with_dropped(
        self,
        max_df: Option<usize>,
    ) -> (PostingTable, Vec<(u64, Vec<u64>)>) {
        let mut groups: Vec<(u64, Group)> = Vec::with_capacity(self.pairs.len());
        let mut dropped: Vec<(u64, Vec<u64>)> = Vec::new();
        let mut distinct = 0usize;
        for (effective, mut pairs) in self.pairs {
            // Stable order: key asc, then position asc — the order in which
            // the hash-map builder appended positions.
            pairs.sort_unstable();
            pairs.dedup();
            let mut group = Group::default();
            let mut gone = Vec::new();
            let mut i = 0usize;
            while i < pairs.len() {
                let key = pairs[i].0;
                let mut j = i;
                while j < pairs.len() && pairs[j].0 == key {
                    j += 1;
                }
                if max_df.is_none_or(|cap| j - i <= cap) {
                    group.keys.push(key);
                    group.offsets.push(group.postings.len() as u32);
                    group.postings.extend(pairs[i..j].iter().map(|&(_, p)| p));
                } else {
                    gone.push(key);
                }
                i = j;
            }
            if !gone.is_empty() {
                dropped.push((effective, gone));
            }
            group.offsets.push(group.postings.len() as u32);
            group.keys.shrink_to_fit();
            group.offsets.shrink_to_fit();
            group.postings.shrink_to_fit();
            distinct += group.keys.len();
            if !group.keys.is_empty() {
                groups.push((effective, group));
            }
        }
        groups.sort_unstable_by_key(|(e, _)| *e);
        groups.shrink_to_fit();
        dropped.sort_unstable_by_key(|(e, _)| *e);
        (PostingTable { groups, distinct }, dropped)
    }
}

/// One effective block size of a [`CountTable`]: sorted keys and their
/// `(malicious, benign)` counts.
type CountGroup = (u64, Vec<u64>, Vec<(u32, u32)>);

/// Compact count table: `(effective_block_size, packed key) -> (malicious,
/// benign)` reference counts, same grouped sorted layout as
/// [`PostingTable`] (16 B per key).
#[derive(Debug, Clone, Default)]
pub(crate) struct CountTable {
    groups: Vec<CountGroup>,
}

impl CountTable {
    /// Counts of `key` under `effective`; `(0, 0)` when absent.
    pub(crate) fn get(&self, effective: u64, key: u64) -> (u32, u32) {
        let Ok(g) = self.groups.binary_search_by_key(&effective, |(e, _, _)| *e) else {
            return (0, 0);
        };
        let (_, keys, counts) = &self.groups[g];
        keys.binary_search(&key).map_or((0, 0), |i| counts[i])
    }

    /// Heap bytes of keys and counts.
    pub(crate) fn heap_bytes(&self) -> usize {
        self.groups
            .iter()
            .map(|(_, k, c)| k.capacity() * 8 + c.capacity() * 8)
            .sum()
    }
}

impl CountTable {
    /// Flat layout: group triples, keys and `(malicious, benign)` pairs as
    /// `2 · keys` integers.
    pub(crate) fn flatten(&self) -> (Vec<u64>, Vec<u64>, Vec<u32>) {
        let (mut groups, mut keys, mut counts) = (Vec::new(), Vec::new(), Vec::new());
        for (effective, k, c) in &self.groups {
            let begin = keys.len() as u64;
            keys.extend_from_slice(k);
            for &(m, b) in c {
                counts.extend([m, b]);
            }
            groups.extend([*effective, begin, keys.len() as u64]);
        }
        (groups, keys, counts)
    }
}

/// Read-only view of a flat count table.
#[derive(Debug, Clone, Copy)]
pub(crate) struct FlatCountsView<'a> {
    pub(crate) groups: &'a [u64],
    pub(crate) keys: &'a [u64],
    pub(crate) counts: &'a [u32],
}

impl FlatCountsView<'_> {
    /// Counts of `key` under `effective`; `(0, 0)` when absent.
    pub(crate) fn get(&self, effective: u64, key: u64) -> (u32, u32) {
        let Some((b, e)) = find_group(self.groups, effective) else {
            return (0, 0);
        };
        let Some(keys) = self.keys.get(b..e) else {
            return (0, 0);
        };
        match keys.binary_search(&key) {
            Ok(i) => {
                let i = b + i;
                match (self.counts.get(2 * i), self.counts.get(2 * i + 1)) {
                    (Some(&m), Some(&n)) => (m, n),
                    _ => (0, 0),
                }
            }
            Err(_) => (0, 0),
        }
    }
}

/// Collects `(effective, key, is_malicious)` per reference (each reference
/// contributes a key at most once) and freezes them into a [`CountTable`].
#[derive(Debug, Default)]
pub(crate) struct CountBuilder {
    pairs: std::collections::HashMap<u64, Vec<(u64, bool)>>,
}

impl CountBuilder {
    /// Records one reference carrying `key` under `effective`.
    pub(crate) fn push(&mut self, effective: u64, key: u64, malicious: bool) {
        self.pairs
            .entry(effective)
            .or_default()
            .push((key, malicious));
    }

    /// Sorts and aggregates the counts.
    pub(crate) fn finish(self) -> CountTable {
        let mut groups = Vec::with_capacity(self.pairs.len());
        for (effective, mut pairs) in self.pairs {
            pairs.sort_unstable_by_key(|&(k, _)| k);
            let mut keys = Vec::new();
            let mut counts: Vec<(u32, u32)> = Vec::new();
            for (key, malicious) in pairs {
                if keys.last() != Some(&key) {
                    keys.push(key);
                    counts.push((0, 0));
                }
                let c = counts.last_mut().expect("pushed above");
                if malicious {
                    c.0 += 1;
                } else {
                    c.1 += 1;
                }
            }
            keys.shrink_to_fit();
            counts.shrink_to_fit();
            groups.push((effective, keys, counts));
        }
        groups.sort_unstable_by_key(|(e, _, _)| *e);
        CountTable { groups }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn count_table_aggregates_labels() {
        let mut b = CountBuilder::default();
        b.push(3, 5, true);
        b.push(3, 5, false);
        b.push(3, 5, true);
        b.push(0, 5, false);
        let t = b.finish();
        assert_eq!(t.get(3, 5), (2, 1));
        assert_eq!(t.get(0, 5), (0, 1));
        assert_eq!(t.get(3, 6), (0, 0));
        assert_eq!(t.get(6, 5), (0, 0));
    }

    #[test]
    fn lookup_matches_inserted_postings() {
        let mut b = PostingBuilder::default();
        for (e, k, p) in [(3, 7, 2), (3, 7, 0), (3, 7, 2), (6, 7, 1), (3, 9, 5)] {
            b.push(e, k, p);
        }
        let t = b.finish(None);
        assert_eq!(t.len(), 3);
        assert_eq!(t.get(3, 7), Some(&[0u32, 2][..]));
        assert_eq!(t.get(6, 7), Some(&[1u32][..]));
        assert_eq!(t.get(3, 9), Some(&[5u32][..]));
        assert_eq!(t.get(3, 8), None);
        assert_eq!(t.get(12, 7), None);
    }

    #[test]
    fn max_df_drops_frequent_keys() {
        let mut b = PostingBuilder::default();
        for p in 0..5 {
            b.push(3, 1, p);
        }
        b.push(3, 2, 0);
        let t = b.finish(Some(4));
        assert_eq!(t.get(3, 1), None);
        assert_eq!(t.get(3, 2), Some(&[0u32][..]));
        assert_eq!(t.len(), 1);
    }

    #[test]
    fn flat_views_match_tables() {
        let mut b = PostingBuilder::default();
        for (e, k, p) in [
            (3, 7, 2),
            (3, 7, 0),
            (6, 7, 1),
            (3, 9, 5),
            (12, 1, 4),
            (12, 1, 9),
        ] {
            b.push(e, k, p);
        }
        for p in 0..5 {
            b.push(6, 99, p);
        }
        let (t, dropped) = b.finish_with_dropped(Some(4));
        assert_eq!(dropped, vec![(6, vec![99])]);
        let f = t.flatten().expect("flat");
        let v = FlatPostingsView {
            groups: &f.groups,
            keys: &f.keys,
            offsets: &f.offsets,
            postings: &f.postings,
        };
        for (e, k) in [(3, 7), (6, 7), (3, 9), (12, 1), (6, 99), (3, 8), (24, 7)] {
            assert_eq!(v.get(e, k), t.get(e, k), "({e}, {k})");
        }
        assert_eq!(v.len(), t.len());
        let (sg, sk) = flatten_key_sets(&dropped);
        let set = FlatKeySetView {
            groups: &sg,
            keys: &sk,
        };
        assert!(set.contains(6, 99));
        assert!(!set.contains(6, 7) && !set.contains(3, 99));

        let mut c = CountBuilder::default();
        c.push(3, 5, true);
        c.push(3, 5, false);
        c.push(6, 1, true);
        let ct = c.finish();
        let (g, k, n) = ct.flatten();
        let cv = FlatCountsView {
            groups: &g,
            keys: &k,
            counts: &n,
        };
        for (e, key) in [(3, 5), (6, 1), (6, 5), (12, 1)] {
            assert_eq!(cv.get(e, key), ct.get(e, key));
        }
    }

    #[test]
    fn packing_is_injective_for_equal_lengths() {
        assert_ne!(pack(b"abcdefg"), pack(b"abcdefh"));
        assert_ne!(pack_seed(0, *b"abcd"), pack_seed(1, *b"abcd"));
        assert_eq!(pack(b"\x01\x02"), 0x0102);
    }
}
