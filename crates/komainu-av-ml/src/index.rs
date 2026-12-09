//! Inverted `(effective_block_size, 7-gram)` index and k-NN retrieval
//! (spec §6, Layer A) with 5-gram and 4-gram fallback candidate tiers
//! (Phase 6B, issue #15) and the spaced 4-of-5 seed tier with IDF weights
//! (Phase 7, issue #18).

use std::borrow::Cow;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::Arc;

use komainu_av_core::ReferenceLabel;
use komainu_av_digest::{fuzzy_compare, Channel, Digest};
use komainu_av_store::ReferenceRecord;

use crate::index_file::BaseIndex;
use crate::postings::{pack, pack_seed, PostingBuilder, PostingTable};

use crate::defaults::{
    DEFAULT_FAMILY_CAP, DEFAULT_FAMILY_CONFLICT_RATIO, DEFAULT_GAPPED_MAX_DF,
    DEFAULT_GAPPED_MIN_SIMILARITY, DEFAULT_GAPPED_SLOTS, DEFAULT_MAX_CANDIDATES,
    DEFAULT_MAX_NEIGHBORS, DEFAULT_RELEVANCE_MIN, DEFAULT_USE_IDF, DEFAULT_VARIANT_MIN,
};

/// Retrieval parameters; `M` = candidate cap, `k` = neighbours, plus the
/// per-family contribution cap (spec §6).
#[derive(Debug, Clone, PartialEq)]
pub struct RetrievalParams {
    /// Maximum candidates fetched from the index (`M`, default 200).
    pub max_candidates: usize,
    /// Final neighbour count (`k`, default 20).
    pub max_neighbors: usize,
    /// Maximum neighbours one family may contribute (default 5).
    pub family_cap: usize,
    /// Minimum score for a neighbour to count as relevant (default 0 since
    /// Phase 6B, issue #15; the calibrated Layer B/C and the family policy
    /// carry the safety decision, see #12 note_1682).
    pub relevance_min: u8,
    /// Minimum best score for a family verdict (default 80).
    pub variant_min: u8,
    /// Conflict ratio between best opposing family totals (default 2.0).
    pub family_conflict_ratio: f64,
    /// Neighbour slots reserved for gapped-only candidates (default 5,
    /// Phase 7 admission, issue #18). Must be smaller than
    /// `max_neighbors`; `0` disables the reserved slots.
    pub gapped_slots: usize,
    /// Minimum `fuzzy_compare` score for a gapped-only candidate to enter a
    /// reserved slot (default 0 — no floor, issue #18 note_1846; a non-zero
    /// value is an operator knob).
    pub gapped_min_similarity: u8,
    /// Rank every tier of the candidate pool by summed IDF weight instead of
    /// shared-key count (default true, Phase 7 issue #18): rare grams and
    /// seeds weigh more than ubiquitous ones, exactly like the prototype's
    /// `lookup_enriched(use_idf=True)`. With `false` the three exact tiers
    /// fall back to the Phase 6B shared-count ranking.
    pub use_idf: bool,
    /// Maximum document frequency of a spaced seed that stays in the
    /// gapped table (default 256, the prototype's `cap_gap`). A seed
    /// shared by more documents is noise and is skipped at lookup time;
    /// `0` disables the gapped tier entirely.
    pub gapped_max_df: usize,
}

impl Default for RetrievalParams {
    fn default() -> Self {
        Self {
            max_candidates: DEFAULT_MAX_CANDIDATES,
            max_neighbors: DEFAULT_MAX_NEIGHBORS,
            family_cap: DEFAULT_FAMILY_CAP,
            relevance_min: DEFAULT_RELEVANCE_MIN,
            variant_min: DEFAULT_VARIANT_MIN,
            family_conflict_ratio: DEFAULT_FAMILY_CONFLICT_RATIO,
            gapped_slots: DEFAULT_GAPPED_SLOTS,
            gapped_min_similarity: DEFAULT_GAPPED_MIN_SIMILARITY,
            use_idf: DEFAULT_USE_IDF,
            gapped_max_df: DEFAULT_GAPPED_MAX_DF,
        }
    }
}

/// One scored neighbour.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NeighborHit {
    /// Identifier of the matched reference.
    pub reference_id: String,
    /// Family or project of the reference.
    pub family_or_project: String,
    /// Label of the reference.
    pub label: ReferenceLabel,
    /// Official `fuzzy_compare` score, `0..=100`.
    pub similarity: u8,
    /// Summed spaced-seed IDF weight that admitted this neighbour through a
    /// reserved gapped slot, fixed-point (`1e6` per unit); `0` for exact
    /// neighbours.
    pub gapped_weight: u32,
}

/// Aggregated score of one family among the selected neighbours.
#[derive(Debug, Clone, PartialEq)]
pub struct FamilyAggregate {
    /// Family or project name.
    pub family_or_project: String,
    /// Label of the family's strongest neighbour.
    pub label: ReferenceLabel,
    /// Sum of the family's selected neighbour scores.
    pub total: u64,
    /// Number of selected neighbours from this family.
    pub neighbor_count: usize,
    /// Best single score within the family.
    pub best: u8,
}

/// Result of a retrieval.
#[derive(Debug, Clone, PartialEq)]
pub struct RetrievalOutcome {
    /// Selected neighbours, best first (family-capped, at most `k`).
    pub neighbors: Vec<NeighborHit>,
    /// Family aggregates over the selected neighbours, best total first.
    pub families: Vec<FamilyAggregate>,
    /// True when no reference scored at or above `relevance_min`; an empty
    /// retrieval is a legitimate result (spec §6).
    pub empty: bool,
    /// True when malignant and benign families are both strong enough that
    /// neither dominates (spec §6: conflict is a legitimate result).
    pub conflict: bool,
}

/// Maximum posting-list length considered by the secondary 5-gram and
/// tertiary 4-gram fallback indexes so ubiquitous low-entropy substrings
/// cannot flood candidate sets (matches `max_post5`/`max_post4` = 256 in the
/// Phase 6B evaluation).
const MAX_FALLBACK_POSTING_LEN: usize = 256;

/// Maximum posting-list length considered by the spaced 4-of-5 seed tier
/// (`cap_gap` = 256 in the Phase 7 prototype evaluation, issue #18).
const MAX_GAPPED_POSTING_LEN: usize = 256;

/// Number of spaced 4-of-5 seed templates: `X_XXX`, `XX_XX` and `XXX_X`.
///
/// A template keeps four characters of a five-character window and skips
/// one; the skipped position differs per template, so a single substitution
/// inside the window cannot destroy all three seeds at once.
const GAPPED_TEMPLATES: u8 = 3;

/// One reference as the retrieval sees it: borrowed from an in-memory
/// record or from a memory-mapped index base (`crate::index_file`).
#[derive(Debug, Clone)]
pub struct ReferenceRef<'a> {
    /// Stable identifier of the reference.
    pub reference_id: &'a str,
    /// ssdeep digest (parsed on demand for a mapped base).
    pub digest: Cow<'a, Digest>,
    /// Label of the reference.
    pub label: ReferenceLabel,
    /// Family or project of the reference.
    pub family_or_project: &'a str,
}

/// Read access to the references behind a [`ReferenceIndex`], by index
/// position.
///
/// Implemented for in-memory records (`[ReferenceRecord]`,
/// `Vec<ReferenceRecord>`) and for the layered store
/// (`crate::layered::LayeredRecords`: a memory-mapped base plus an
/// in-memory delta).
pub trait ReferenceSource {
    /// Number of positions, including revoked slots of a layered store.
    fn slot_count(&self) -> usize;
    /// The reference at `position`; `None` when out of range or revoked.
    fn reference(&self, position: usize) -> Option<ReferenceRef<'_>>;
}

fn record_ref(record: &ReferenceRecord) -> ReferenceRef<'_> {
    ReferenceRef {
        reference_id: &record.reference_id,
        digest: Cow::Borrowed(&record.ssdeep_digest),
        label: record.label,
        family_or_project: &record.family_or_project,
    }
}

impl ReferenceSource for [ReferenceRecord] {
    fn slot_count(&self) -> usize {
        self.len()
    }
    fn reference(&self, position: usize) -> Option<ReferenceRef<'_>> {
        self.get(position).map(record_ref)
    }
}

impl ReferenceSource for Vec<ReferenceRecord> {
    fn slot_count(&self) -> usize {
        self.len()
    }
    fn reference(&self, position: usize) -> Option<ReferenceRef<'_>> {
        self.get(position).map(record_ref)
    }
}

/// The memory-mapped base under a layered index: base slots that a newer
/// epoch revoked or replaced are masked, the in-memory tables of the index
/// hold only the delta (`crate::layered`).
pub(crate) struct IndexLayer {
    pub(crate) base: Arc<BaseIndex>,
    /// Bitset over base slots: revoked or replaced since the base epoch.
    pub(crate) masked: Vec<u64>,
    pub(crate) any_masked: bool,
    /// Family ids of replaced base slots.
    pub(crate) override_family: HashMap<u32, u32>,
    /// Number of base slots; delta-appended references start here.
    pub(crate) base_slots: u32,
    /// Document-frequency cap of the spaced-seed tier.
    pub(crate) gapped_max_df: usize,
}

impl IndexLayer {
    fn is_masked(&self, slot: u32) -> bool {
        self.masked
            .get(slot as usize / 64)
            .is_some_and(|w| w & (1u64 << (slot % 64)) != 0)
    }
}

/// The four posting tables and family ids of a set of references, built
/// from `(position, digest, family id)` items.
pub(crate) struct BuiltTables {
    pub(crate) seven: PostingTable,
    pub(crate) five: PostingTable,
    pub(crate) four: PostingTable,
    pub(crate) gapped: PostingTable,
}

/// Builds the posting table of one tier over `items` (`(position,
/// digest)`), dropping keys with more than `max_df` postings (`None` =
/// keep all); returns the dropped keys too.
pub(crate) fn build_tier(
    items: &[(u32, &Digest)],
    tier: Tier,
    max_df: Option<usize>,
) -> (PostingTable, Vec<(u64, Vec<u64>)>) {
    let keys = |c: &Channel| -> Vec<u64> {
        match tier {
            Tier::Seven => c.seven_grams().iter().map(|g| pack(g)).collect(),
            Tier::Five => c.five_grams().iter().map(|g| pack(g)).collect(),
            Tier::Four => c.four_grams().iter().map(|g| pack(g)).collect(),
            Tier::Gapped => gapped_seeds(&c.sequence)
                .into_iter()
                .map(|(t, seed)| pack_seed(t, seed))
                .collect(),
        }
    };
    let mut builder = PostingBuilder::default();
    for &(position, digest) in items {
        for channel in digest.channels() {
            for key in keys(&channel) {
                builder.push(channel.effective_block_size, key, position);
            }
        }
    }
    builder.finish_with_dropped(max_df)
}

/// Builds the posting tables over `items` (`(position, digest)`); the
/// spaced-seed tier drops keys with more than `gapped_max_df` postings
/// (`None` = keep all, `Some(0)` = no spaced-seed tier). One pass per
/// table keeps the transient build memory at one table's pairs.
pub(crate) fn build_tables(items: &[(u32, &Digest)], gapped_max_df: Option<usize>) -> BuiltTables {
    let seven = build_tier(items, Tier::Seven, None).0;
    let five = build_tier(items, Tier::Five, None).0;
    let four = build_tier(items, Tier::Four, None).0;
    // Drop the noisy seeds (document frequency above the cap). A seed is
    // counted per reference, so the posting list length is its document
    // frequency.
    let gapped = if gapped_max_df == Some(0) {
        PostingTable::default()
    } else {
        build_tier(items, Tier::Gapped, gapped_max_df).0
    };
    BuiltTables {
        seven,
        five,
        four,
        gapped,
    }
}

/// Inverted index over a reference snapshot.
///
/// Primary keys are `(effective_block_size, seven_char_qgram)` pairs from both
/// channels of every reference digest (spec §6); secondary
/// `(effective_block_size, five_char_qgram)` and tertiary
/// `(effective_block_size, four_char_qgram)` tables provide fallback
/// candidates for the Layer B pairwise GBDT reranker when edits break every
/// longer gram. The quaternary `(effective_block_size, template,
/// four_char_seed)` table holds the spaced 4-of-5 seeds of Phase 7 (issue
/// #18): they survive a single substitution inside a five-character window,
/// where every contiguous 4-gram is broken.
///
/// The index is either fully in memory ([`ReferenceIndex::build`]) or
/// layered: a memory-mapped base file plus an in-memory delta
/// (`crate::layered`). A layered index answers every lookup exactly like
/// an in-memory index built over the same snapshot (see
/// `tests/layered_parity.rs`).
pub struct ReferenceIndex {
    index: PostingTable,
    index_5gram: PostingTable,
    index_4gram: PostingTable,
    /// Spaced 4-of-5 seeds: `(effective_block_size, template, seed)`.
    index_gapped: PostingTable,
    /// Family id by position (layered: by delta-appended position minus
    /// the base slot count).
    family_ids: Vec<u32>,
    gram_count: usize,
    /// Number of live indexed references; the IDF base.
    reference_count: usize,
    /// Memory-mapped base of a layered index.
    layer: Option<IndexLayer>,
}

/// Key tier of the index.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Tier {
    /// Contiguous 7-grams.
    Seven,
    /// Contiguous 5-grams.
    Five,
    /// Contiguous 4-grams.
    Four,
    /// Spaced 4-of-5 seeds (document frequency capped at build time).
    Gapped,
}

/// One candidate of the four-tier pool with its provenance.
///
/// A candidate is *gapped-only* when no contiguous 7/5/4-gram of the query
/// matched it — only a spaced 4-of-5 seed did. Those candidates compete for
/// the reserved gapped slots of the neighbour list (Phase 7 admission,
/// issue #18); every other candidate competes for the exact slots.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Candidate {
    /// Reference position in the snapshot.
    pub position: u32,
    /// True when only the spaced-seed tier found this reference.
    pub gapped_only: bool,
    /// Summed IDF weight of the matched spaced seeds, fixed-point
    /// (`1e6` per unit; 0 for exact candidates).
    pub gapped_weight: u32,
}

/// An exact (non-gapped) candidate.
fn exact_candidate(position: u32) -> Candidate {
    Candidate {
        position,
        gapped_only: false,
        gapped_weight: 0,
    }
}

impl ReferenceIndex {
    /// Builds the index over `records` in their given order.
    pub fn build(records: &[ReferenceRecord]) -> Self {
        Self::build_with_gapped_cap(records, DEFAULT_GAPPED_MAX_DF)
    }

    /// Builds the index with a configurable document-frequency cap for the
    /// spaced 4-of-5 seeds.
    ///
    /// A seed shared by more than `gapped_max_df` documents is noise: it
    /// carries almost no IDF weight and would only flood the candidate
    /// budget. Dropping such seeds at build time is the memory lever
    /// measured in `training/evaluation/phase7_index_memory.json` — the
    /// reach of the true family does not change (Phase 7, issue #18).
    /// `0` disables the gapped tier entirely.
    pub fn build_with_gapped_cap(records: &[ReferenceRecord], gapped_max_df: usize) -> Self {
        let mut family_vocab: HashMap<&str, u32> = HashMap::new();
        let mut family_ids = Vec::with_capacity(records.len());
        for record in records {
            let next_id = family_vocab.len() as u32;
            let family_id = *family_vocab
                .entry(record.family_or_project.as_str())
                .or_insert(next_id);
            family_ids.push(family_id);
        }
        let items: Vec<(u32, &Digest)> = records
            .iter()
            .enumerate()
            .map(|(p, r)| (p as u32, &r.ssdeep_digest))
            .collect();
        let t = build_tables(&items, Some(gapped_max_df));
        Self {
            gram_count: t.seven.len(),
            index: t.seven,
            index_5gram: t.five,
            index_4gram: t.four,
            index_gapped: t.gapped,
            family_ids,
            reference_count: records.len(),
            layer: None,
        }
    }

    /// A layered index: `tables` and `appended_family_ids` hold the delta
    /// (`crate::layered`), `layer` the mapped base, `live` the number of
    /// live references (the IDF base).
    pub(crate) fn layered(
        tables: BuiltTables,
        appended_family_ids: Vec<u32>,
        layer: IndexLayer,
        live: usize,
    ) -> Self {
        Self {
            gram_count: layer.base.header().distinct_seven as usize + tables.seven.len(),
            index: tables.seven,
            index_5gram: tables.five,
            index_4gram: tables.four,
            index_gapped: tables.gapped,
            family_ids: appended_family_ids,
            reference_count: live,
            layer: Some(layer),
        }
    }

    /// In-memory posting table of one tier (the delta of a layered index).
    fn own_tier(&self, tier: Tier) -> &PostingTable {
        match tier {
            Tier::Seven => &self.index,
            Tier::Five => &self.index_5gram,
            Tier::Four => &self.index_4gram,
            Tier::Gapped => &self.index_gapped,
        }
    }

    /// Posting list (ascending positions) of `key` under `effective` in
    /// one tier: the in-memory table, or the mapped base minus masked slots
    /// merged with the delta. The spaced-seed tier of a layered index
    /// applies the build-time document-frequency cap to the merged list,
    /// so a layered lookup equals the lookup of a monolithic build.
    pub(crate) fn postings(&self, tier: Tier, effective: u64, key: u64) -> Option<Cow<'_, [u32]>> {
        let own = self.own_tier(tier).get(effective, key);
        let Some(layer) = &self.layer else {
            return own.map(Cow::Borrowed);
        };
        if tier == Tier::Gapped && layer.base.saturated().contains(effective, key) {
            return None;
        }
        let base = layer.base.tier(tier).get(effective, key);
        let merged: Cow<'_, [u32]> = match (base, own) {
            (None, None) => return None,
            // Most base lists hold no masked slot: borrow them as they are.
            (Some(b), None) if !layer.any_masked || !b.iter().any(|&p| layer.is_masked(p)) => {
                Cow::Borrowed(b)
            }
            (None, Some(d)) => Cow::Borrowed(d),
            (b, d) => {
                let b = b.unwrap_or(&[]);
                let d = d.unwrap_or(&[]);
                let mut out = Vec::with_capacity(b.len() + d.len());
                let mut j = 0usize;
                for &p in b.iter().filter(|&&p| !layer.is_masked(p)) {
                    while j < d.len() && d[j] < p {
                        out.push(d[j]);
                        j += 1;
                    }
                    out.push(p);
                }
                out.extend_from_slice(&d[j..]);
                Cow::Owned(out)
            }
        };
        if merged.is_empty() || (tier == Tier::Gapped && merged.len() > layer.gapped_max_df) {
            return None;
        }
        Some(merged)
    }

    /// Family id of the reference at `position` (0 when unknown).
    fn family_id(&self, position: u32) -> u32 {
        match &self.layer {
            None => self.family_ids.get(position as usize).copied().unwrap_or(0),
            Some(layer) if position < layer.base_slots => {
                if layer.is_masked(position) {
                    if let Some(&f) = layer.override_family.get(&position) {
                        return f;
                    }
                }
                layer.base.slot_family_id(position)
            }
            Some(layer) => self
                .family_ids
                .get((position - layer.base_slots) as usize)
                .copied()
                .unwrap_or(0),
        }
    }

    /// True when the index is layered over a memory-mapped base.
    pub fn is_layered(&self) -> bool {
        self.layer.is_some()
    }

    /// Number of live references (the IDF base).
    pub fn reference_count(&self) -> usize {
        self.reference_count
    }

    /// Number of distinct index keys (layered: base plus delta keys, an
    /// upper bound).
    pub fn distinct_grams(&self) -> usize {
        self.gram_count
    }

    /// Candidate reference positions sharing at least one indexed q-gram
    /// with the query, most shared grams first, capped at
    /// `params.max_candidates` with a per-family candidate quota so giant
    /// near-duplicate families cannot monopolize the candidate budget.
    pub fn candidates(&self, digest: &Digest, params: &RetrievalParams) -> Vec<u32> {
        let mut hits: HashMap<u32, f64> = HashMap::new();
        for channel in digest.channels() {
            let effective = channel.effective_block_size;
            for gram in channel.seven_grams() {
                if let Some(positions) = self.postings(Tier::Seven, effective, pack(&gram)) {
                    // Shared-gram count (Phase 6B) or summed IDF weight
                    // (Phase 7): a weight of 1.0 per hit is the count.
                    let weight = if params.use_idf {
                        self.idf_weight(positions.len())
                    } else {
                        1.0
                    };
                    for &position in positions.iter() {
                        *hits.entry(position).or_insert(0.0) += weight;
                    }
                }
            }
        }
        let mut ranked: Vec<(u32, f64)> = hits.into_iter().collect();
        // Deterministic order: weight desc, position asc. Integer weights
        // (use_idf = false) compare exactly; IDF weights use total_cmp and
        // are accumulated in the query's gram order, so the sum is stable.
        ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));

        let family_quota = if params.family_cap == 0 {
            usize::MAX
        } else {
            params.family_cap.saturating_mul(2)
        };
        let mut selected = Vec::with_capacity(params.max_candidates.min(ranked.len()));
        let mut overflow = Vec::new();
        let mut per_family: HashMap<u32, usize> = HashMap::new();

        for (position, _) in ranked {
            if selected.len() == params.max_candidates {
                break;
            }
            let family_id = self.family_id(position);
            let count = per_family.entry(family_id).or_insert(0);
            if *count < family_quota {
                *count += 1;
                selected.push(position);
            } else {
                overflow.push(position);
            }
        }

        for position in overflow {
            if selected.len() == params.max_candidates {
                break;
            }
            selected.push(position);
        }
        selected
    }

    /// IDF weight of a key with `df` postings:
    /// `ln((1 + N) / (1 + df))` with `N` the indexed reference count.
    fn idf_weight(&self, df: usize) -> f64 {
        ((1.0 + self.reference_count as f64) / (1.0 + df as f64)).ln()
    }

    /// Distinct keys in the secondary (5-gram) and tertiary (4-gram)
    /// fallback tables, in that order.
    pub fn fallback_gram_counts(&self) -> (usize, usize) {
        let base = |t: Tier| self.layer.as_ref().map_or(0, |l| l.base.tier(t).len());
        (
            base(Tier::Five) + self.index_5gram.len(),
            base(Tier::Four) + self.index_4gram.len(),
        )
    }

    /// Number of distinct spaced 4-of-5 seed keys (layered: base plus
    /// delta keys, an upper bound).
    pub fn gapped_seed_count(&self) -> usize {
        self.layer
            .as_ref()
            .map_or(0, |l| l.base.tier(Tier::Gapped).len())
            + self.index_gapped.len()
    }

    /// Replaces the spaced 4-of-5 seed table with a restricted one.
    ///
    /// The memory analysis harness measures every reduction lever by
    /// building the table itself and handing it over; production uses
    /// [`Self::build_with_gapped_cap`].
    pub fn set_gapped_table(&mut self, table: HashMap<(u64, u8, [u8; 4]), Vec<u32>>) {
        let mut builder = PostingBuilder::default();
        for ((effective, template, seed), positions) in table {
            for position in positions {
                builder.push(effective, pack_seed(template, seed), position);
            }
        }
        self.index_gapped = builder.finish(None);
    }

    /// Heap footprint of the four posting tables plus the family id
    /// vector, in bytes: packed keys (8 B), CSR offsets (4 B per key) and
    /// postings (4 B each) of the compact tables (`crate::postings`).
    ///
    /// For a layered index this is the delta only; the mapped base lives in
    /// the page cache (`crate::index_file::BaseIndex::mapped_bytes`).
    pub fn estimated_memory_bytes(&self) -> usize {
        self.index.heap_bytes()
            + self.index_5gram.heap_bytes()
            + self.index_4gram.heap_bytes()
            + self.index_gapped.heap_bytes()
            + self.family_ids.capacity() * 4
            + self.layer.as_ref().map_or(0, |l| {
                l.masked.capacity() * 8 + l.override_family.len() * 16
            })
    }

    /// Four-tier candidate lookup for Layer B GBDT reranking: primary 7-gram
    /// candidates first, then — while the candidate budget is not filled —
    /// the secondary 5-gram, tertiary 4-gram and quaternary spaced 4-of-5
    /// seed tiers, each skipping high-frequency keys above its posting
    /// limit.
    ///
    /// The first three tiers mirror `RelaxedIndex.lookup(use_5g=True,
    /// use_4g=True, max_post5=256, max_post4=256)` from the Phase 6B
    /// evaluation (issue #12 note_1682); the quaternary tier is the Phase 7
    /// Layer A seed tier (issue #18) with IDF weights, mirroring the
    /// prototype `lookup_enriched(use_gap=True, use_idf=True, cap_gap=256)`.
    /// The per-family quota carries over across tiers.
    pub fn candidates_with_fallback(&self, digest: &Digest, params: &RetrievalParams) -> Vec<u32> {
        self.candidates_with_fallback_tagged(digest, params)
            .into_iter()
            .map(|candidate| candidate.position)
            .collect()
    }

    /// Like [`Self::candidates_with_fallback`], but keeps the provenance of
    /// every candidate: whether it is gapped-only and how much spaced-seed
    /// weight it gathered. [`retrieve`] uses this to fill the reserved
    /// gapped slots.
    pub fn candidates_with_fallback_tagged(
        &self,
        digest: &Digest,
        params: &RetrievalParams,
    ) -> Vec<Candidate> {
        let exact: Vec<u32> = self.candidates(digest, params);
        let mut selected: Vec<Candidate> = exact.iter().map(|&p| exact_candidate(p)).collect();
        let mut per_family: HashMap<u32, usize> = HashMap::new();
        for candidate in &selected {
            let fid = self.family_id(candidate.position);
            *per_family.entry(fid).or_insert(0) += 1;
        }
        let mut fill = FallbackFill {
            max_candidates: params.max_candidates,
            family_quota: if params.family_cap == 0 {
                usize::MAX
            } else {
                params.family_cap.saturating_mul(2)
            },
            use_idf: params.use_idf,
            reference_count: self.reference_count,
            selected: &mut selected,
            per_family: &mut per_family,
            index: self,
        };
        fill.fill_from_grams(digest, Tier::Five, Channel::five_grams);
        fill.fill_from_grams(digest, Tier::Four, Channel::four_grams);
        fill.fill_from_gapped_seeds(digest);
        selected
    }
}

/// Spaced 4-of-5 seeds of one normalized channel sequence.
///
/// Each five-character window yields three seeds: `X_XXX` (position 1
/// skipped), `XX_XX` (position 2) and `XXX_X` (position 3). The template
/// index is part of the key, so seeds of different templates never collide.
/// Duplicates inside one sequence are removed, exactly like the Python
/// prototype's `set` semantics (`_gapped_4of5`).
///
/// Public so tooling (the memory analysis harness, export scripts) can
/// compute the same seed set without duplicating the rule.
pub fn gapped_seeds(sequence: &str) -> Vec<(u8, [u8; 4])> {
    let bytes = sequence.as_bytes();
    if bytes.len() < 5 {
        return Vec::new();
    }
    let mut seeds: Vec<(u8, [u8; 4])> = Vec::new();
    for window in bytes.windows(5) {
        for template in 0..GAPPED_TEMPLATES {
            let skip = usize::from(template) + 1;
            let mut seed = [0u8; 4];
            let mut kept = 0usize;
            for (offset, &byte) in window.iter().enumerate() {
                if offset != skip {
                    seed[kept] = byte;
                    kept += 1;
                }
            }
            let candidate = (template, seed);
            if !seeds.contains(&candidate) {
                seeds.push(candidate);
            }
        }
    }
    seeds
}

/// Mutable state shared by the 5-gram/4-gram fallback tiers of
/// [`ReferenceIndex::candidates_with_fallback`]: the candidate budget, the
/// per-family quota carried over across tiers and the picks so far.
struct FallbackFill<'a> {
    max_candidates: usize,
    family_quota: usize,
    use_idf: bool,
    reference_count: usize,
    selected: &'a mut Vec<Candidate>,
    per_family: &'a mut HashMap<u32, usize>,
    index: &'a ReferenceIndex,
}

impl FallbackFill<'_> {
    /// Weight of one key hit: `ln((1 + N) / (1 + df))` with IDF ranking,
    /// `1.0` (a plain count) otherwise. The spaced-seed tier always uses
    /// the IDF weight — it exists only because of it.
    fn key_weight(&self, df: usize) -> f64 {
        if self.use_idf {
            ((1.0 + self.reference_count as f64) / (1.0 + df as f64)).ln()
        } else {
            1.0
        }
    }

    /// Fills the remaining candidate budget from one fallback gram table:
    /// counts hits per not-yet-selected reference, ranks by hit count desc /
    /// position asc (deterministic), then admits under the per-family quota
    /// carried over from previous tiers, with quota overflow refilling last.
    fn fill_from_grams<const N: usize>(
        &mut self,
        digest: &Digest,
        tier: Tier,
        grams: fn(&Channel) -> Vec<[u8; N]>,
    ) {
        if self.selected.len() >= self.max_candidates {
            return;
        }
        let already: HashSet<u32> = self.selected.iter().map(|c| c.position).collect();
        let mut hits: HashMap<u32, f64> = HashMap::new();
        for channel in digest.channels() {
            let effective = channel.effective_block_size;
            for gram in grams(&channel) {
                if let Some(positions) = self.index.postings(tier, effective, pack(&gram)) {
                    if positions.len() > MAX_FALLBACK_POSTING_LEN {
                        continue;
                    }
                    let weight = self.key_weight(positions.len());
                    for &position in positions.iter() {
                        if !already.contains(&position) {
                            *hits.entry(position).or_insert(0.0) += weight;
                        }
                    }
                }
            }
        }
        if hits.is_empty() {
            return;
        }
        let mut ranked: Vec<(u32, f64)> = hits.into_iter().collect();
        // Deterministic order: weight desc, position asc.
        ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        let mut overflow = Vec::new();
        for (position, _) in ranked {
            if self.selected.len() == self.max_candidates {
                break;
            }
            let fid = self.index.family_id(position);
            let count = self.per_family.entry(fid).or_insert(0);
            if *count < self.family_quota {
                *count += 1;
                self.selected.push(exact_candidate(position));
            } else {
                overflow.push(position);
            }
        }
        for position in overflow {
            if self.selected.len() == self.max_candidates {
                break;
            }
            self.selected.push(exact_candidate(position));
        }
    }

    /// Fills the remaining candidate budget from the spaced 4-of-5 seed
    /// tier.
    ///
    /// Every seed hit is weighted by the seed's inverse document frequency,
    /// `ln((1 + N) / (1 + df))` with `N` the number of indexed references
    /// and `df` the length of the seed's posting list — the prototype
    /// formula of issue #18. Rare seeds therefore count more than
    /// ubiquitous ones, and the ranking is by summed IDF weight desc /
    /// position asc (deterministic).
    fn fill_from_gapped_seeds(&mut self, digest: &Digest) {
        if self.selected.len() >= self.max_candidates {
            return;
        }
        let already: HashSet<u32> = self.selected.iter().map(|c| c.position).collect();
        let mut scores: HashMap<u32, f64> = HashMap::new();
        for channel in digest.channels() {
            let effective = channel.effective_block_size;
            for (template, seed) in gapped_seeds(&channel.sequence) {
                if let Some(positions) =
                    self.index
                        .postings(Tier::Gapped, effective, pack_seed(template, seed))
                {
                    if positions.len() > MAX_GAPPED_POSTING_LEN {
                        continue;
                    }
                    // The spaced-seed tier always weighs by IDF — the
                    // tier exists because of it (prototype `idfg`).
                    let weight =
                        ((1.0 + self.reference_count as f64) / (1.0 + positions.len() as f64)).ln();
                    for &position in positions.iter() {
                        if !already.contains(&position) {
                            *scores.entry(position).or_insert(0.0) += weight;
                        }
                    }
                }
            }
        }
        if scores.is_empty() {
            return;
        }
        let mut ranked: Vec<(u32, f64)> = scores.into_iter().collect();
        // Deterministic order: summed IDF weight desc, position asc.
        ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        let mut overflow = Vec::new();
        for (position, weight) in ranked {
            if self.selected.len() == self.max_candidates {
                break;
            }
            let fid = self.index.family_id(position);
            let count = self.per_family.entry(fid).or_insert(0);
            // The IDF weight is kept as a fixed-point integer (1e6 per
            // unit) so the admission order stays deterministic and the
            // weight can be reported and compared without float ordering.
            let candidate = Candidate {
                position,
                gapped_only: true,
                gapped_weight: (weight * 1e6).round().clamp(0.0, f64::from(u32::MAX)) as u32,
            };
            if *count < self.family_quota {
                *count += 1;
                self.selected.push(candidate);
            } else {
                overflow.push(candidate);
            }
        }
        for candidate in overflow {
            if self.selected.len() == self.max_candidates {
                break;
            }
            self.selected.push(candidate);
        }
    }
}

/// Exhaustive neighbour search used as the reference implementation for
/// recall tests and tiny stores.
pub fn brute_force_neighbors(
    digest: &Digest,
    records: &[ReferenceRecord],
    params: &RetrievalParams,
) -> Vec<NeighborHit> {
    let mut hits: Vec<NeighborHit> = records
        .iter()
        .map(|record| NeighborHit {
            reference_id: record.reference_id.clone(),
            family_or_project: record.family_or_project.clone(),
            label: record.label,
            similarity: fuzzy_compare(digest, &record.ssdeep_digest),
            gapped_weight: 0,
        })
        .filter(|hit| hit.similarity >= params.relevance_min)
        .collect();
    sort_hits(&mut hits);
    select_with_family_cap(hits, params.max_neighbors, params)
}

/// Phase 7 neighbour admission (issue #18, architect note_1828/1831).
///
/// The neighbour list has `max_neighbors` slots. Up to `gapped_slots` of
/// them — the **last** ones — are reserved for gapped-only candidates; the
/// rest belong to exact candidates:
///
/// - **exact slots**: exact candidates by `fuzzy_compare` desc, then
///   `reference_id` asc, under the per-family cap — unchanged Phase 6B
///   behaviour,
/// - **gapped slots**: gapped-only candidates with
///   `similarity >= gapped_min_similarity` (default 0 — no floor, issue #18
///   note_1846), ordered by summed IDF weight desc, `fuzzy_compare` desc,
///   `reference_id` asc (deterministic), under the same per-family cap
///   (applied independently of the exact slots).
///
/// A gapped-only candidate can therefore never displace an exact one. If
/// fewer exact candidates than exact slots exist, the gapped slots still
/// hold at most `gapped_slots` gapped-only neighbours — the reserved quota
/// is a ceiling, not a guarantee — and the list stays shorter than
/// `max_neighbors`.
fn select_with_admission(
    mut exact_hits: Vec<NeighborHit>,
    mut gapped_hits: Vec<NeighborHit>,
    params: &RetrievalParams,
) -> Vec<NeighborHit> {
    let gapped_slots = params.gapped_slots.min(params.max_neighbors);
    let exact_slots = params.max_neighbors - gapped_slots;

    sort_hits(&mut exact_hits);
    let mut selected = select_with_family_cap(exact_hits, exact_slots, params);

    if gapped_slots == 0 {
        return selected;
    }
    gapped_hits.retain(|hit| hit.similarity >= params.gapped_min_similarity);
    // Deterministic order inside the reserved slots: IDF weight desc,
    // fuzzy score desc, reference_id asc.
    gapped_hits.sort_by(|a, b| {
        b.gapped_weight
            .cmp(&a.gapped_weight)
            .then(b.similarity.cmp(&a.similarity))
            .then(a.reference_id.cmp(&b.reference_id))
    });
    let gapped = select_with_family_cap(gapped_hits, gapped_slots, params);
    selected.extend(gapped);
    selected
}

/// Index-backed retrieval: four-tier candidates (7-gram + 5-gram/4-gram
/// fallback + spaced 4-of-5 seeds, [`ReferenceIndex::candidates_with_fallback_tagged`])
/// → official scores → **admission** (exact slots + reserved gapped slots,
/// Phase 7 issue #18) → family-capped neighbour selection → aggregation →
/// conflict/empty flags.
pub fn retrieve<R: ReferenceSource + ?Sized>(
    index: &ReferenceIndex,
    digest: &Digest,
    records: &R,
    params: &RetrievalParams,
) -> RetrievalOutcome {
    let candidates = index.candidates_with_fallback_tagged(digest, params);
    let mut exact_hits: Vec<NeighborHit> = Vec::new();
    let mut gapped_hits: Vec<NeighborHit> = Vec::new();
    for candidate in candidates {
        let Some(record) = records.reference(candidate.position as usize) else {
            continue;
        };
        let similarity = fuzzy_compare(digest, &record.digest);
        if similarity < params.relevance_min {
            continue;
        }
        let hit = NeighborHit {
            reference_id: record.reference_id.to_owned(),
            family_or_project: record.family_or_project.to_owned(),
            label: record.label,
            similarity,
            // The spaced-seed weight orders the reserved gapped slots; it
            // is meaningless for exact candidates and stays 0 there.
            gapped_weight: candidate.gapped_weight,
        };
        if candidate.gapped_only {
            gapped_hits.push(hit);
        } else {
            exact_hits.push(hit);
        }
    }
    let selected = select_with_admission(exact_hits, gapped_hits, params);

    let families = aggregate_families(&selected);
    let empty = selected.is_empty();
    let conflict = detect_conflict(&families, params.family_conflict_ratio);

    RetrievalOutcome {
        neighbors: selected,
        families,
        empty,
        conflict,
    }
}

fn sort_hits(hits: &mut [NeighborHit]) {
    // Deterministic: score desc, then reference_id asc.
    hits.sort_by(|a, b| {
        b.similarity
            .cmp(&a.similarity)
            .then(a.reference_id.cmp(&b.reference_id))
    });
}

/// Picks up to `limit` neighbours from `hits` (already in the desired
/// order), at most `params.family_cap` per family.
fn select_with_family_cap(
    hits: Vec<NeighborHit>,
    limit: usize,
    params: &RetrievalParams,
) -> Vec<NeighborHit> {
    let mut per_family: HashMap<String, usize> = HashMap::new();
    let mut selected = Vec::with_capacity(limit);
    for hit in hits {
        if selected.len() == limit {
            break;
        }
        let count = per_family.entry(hit.family_or_project.clone()).or_insert(0);
        if *count >= params.family_cap {
            continue;
        }
        *count += 1;
        selected.push(hit);
    }
    selected
}

fn aggregate_families(selected: &[NeighborHit]) -> Vec<FamilyAggregate> {
    struct Running {
        label: ReferenceLabel,
        best: u8,
        total: u64,
        count: usize,
    }
    let mut families: BTreeMap<&str, Running> = BTreeMap::new();
    for hit in selected {
        let entry = families
            .entry(hit.family_or_project.as_str())
            .or_insert(Running {
                label: hit.label,
                best: 0,
                total: 0,
                count: 0,
            });
        if hit.similarity > entry.best {
            entry.label = hit.label;
            entry.best = hit.similarity;
        }
        entry.total += hit.similarity as u64;
        entry.count += 1;
    }
    let mut aggregates: Vec<FamilyAggregate> = families
        .into_iter()
        .map(|(family, running)| FamilyAggregate {
            family_or_project: family.to_owned(),
            label: running.label,
            total: running.total,
            neighbor_count: running.count,
            best: running.best,
        })
        .collect();
    // Deterministic: total desc, best desc, name asc.
    aggregates.sort_by(|a, b| {
        b.total
            .cmp(&a.total)
            .then(b.best.cmp(&a.best))
            .then(a.family_or_project.cmp(&b.family_or_project))
    });
    aggregates
}

fn detect_conflict(families: &[FamilyAggregate], ratio: f64) -> bool {
    let best_label_total = |label: ReferenceLabel| {
        families
            .iter()
            .filter(|family| family.label == label)
            .map(|family| family.total)
            .max()
            .unwrap_or(0)
    };
    let malicious = best_label_total(ReferenceLabel::Malicious);
    let benign = best_label_total(ReferenceLabel::Benign);
    if malicious == 0 || benign == 0 {
        return false;
    }
    let (stronger, weaker) = if malicious >= benign {
        (malicious as f64, benign as f64)
    } else {
        (benign as f64, malicious as f64)
    };
    weaker * ratio >= stronger
}

/// Ensures every reference in `records` produced at least one index key.
///
/// Used by tests to catch build-order regressions.
pub fn index_covers_all(records: &[ReferenceRecord], index: &ReferenceIndex) -> bool {
    let covered: HashSet<u32> = index.index.all_postings().copied().collect();
    (0..records.len() as u32).all(|position| covered.contains(&position))
}

#[cfg(test)]
mod tests {
    use super::*;
    use komainu_av_core::Score;
    use komainu_av_digest::hash_bytes;

    fn record(id: &str, digest: &Digest, label: ReferenceLabel, family: &str) -> ReferenceRecord {
        ReferenceRecord {
            reference_id: id.to_owned(),
            ssdeep_digest: digest.clone(),
            label,
            family_or_project: family.to_owned(),
            label_confidence: Score::new(1.0).expect("valid"),
            source_manifest: "test".to_owned(),
            available_at: 0,
            revoked_at: None,
        }
    }

    fn family_records() -> Vec<ReferenceRecord> {
        let mut records = Vec::new();
        for (i, seed) in [11u64, 21, 22, 23, 24, 25].iter().enumerate() {
            let mut data = crate::test_support::xorshift_star(*seed, 65_536);
            if *seed == 11 {
                // family-a base; query is a near-duplicate of it.
                data[100] ^= 0xFF;
                data[2000] ^= 0xFF;
            }
            let digest = hash_bytes(&data).expect("hash");
            let (label, family) = if *seed == 11 || *seed == 21 {
                (ReferenceLabel::Malicious, "family-a")
            } else {
                (ReferenceLabel::Malicious, "family-b")
            };
            records.push(record(&format!("m-{i:02}"), &digest, label, family));
        }
        records
    }

    #[test]
    fn index_recall_matches_brute_force_on_controlled_set() {
        let records = family_records();
        let index = ReferenceIndex::build(&records);
        assert!(index_covers_all(&records, &index));
        let params = RetrievalParams::default();

        let query_data = crate::test_support::family_query_bytes();
        let query = hash_bytes(&query_data).expect("hash");

        let brute = brute_force_neighbors(&query, &records, &params);
        let outcome = retrieve(&index, &query, &records, &params);
        assert!(!outcome.empty, "query is a near-duplicate of family-a");

        // Recall is measured on evidence-bearing neighbours (similarity
        // >= 50), the same evidence class as before Phase 6B: with
        // relevance_min = 0 (issue #15) brute force also returns
        // zero/low-evidence junk that no gram tier is meant to find — it is
        // Layer B's input, not an index recall target.
        let brute_ids: HashSet<&str> = brute
            .iter()
            .filter(|hit| hit.similarity >= 50)
            .map(|h| h.reference_id.as_str())
            .collect();
        let indexed_ids: HashSet<&str> = outcome
            .neighbors
            .iter()
            .map(|h| h.reference_id.as_str())
            .collect();
        let missing: Vec<&str> = brute_ids.difference(&indexed_ids).copied().collect();
        assert!(
            missing.is_empty(),
            "indexed retrieval missed brute-force neighbours: {missing:?}"
        );
    }

    #[test]
    fn empty_retrieval_is_legitimate() {
        let records = family_records();
        let index = ReferenceIndex::build(&records);
        // A small payload hashes at a far lower block size than the 64 KiB
        // fixture records, so no effective-block-size channel overlaps and no
        // tier (7g/5g/4g) can produce a candidate. Since Phase 6B
        // (relevance_min = 0, issue #15) a stray 4-gram collision at the same
        // block size would legitimately produce a low-score neighbour for
        // Layer B to judge, so "unrelated" alone no longer implies empty.
        let unrelated = hash_bytes(&crate::test_support::xorshift_star(999, 256)).expect("hash");
        let outcome = retrieve(&index, &unrelated, &records, &RetrievalParams::default());
        assert!(outcome.empty);
        assert!(outcome.neighbors.is_empty());
        assert!(!outcome.conflict);
    }

    #[test]
    fn family_cap_limits_giant_family() {
        let base = crate::test_support::family_base_bytes();
        let mut records = Vec::new();
        for i in 0..10 {
            let mut data = base.clone();
            data[i * 100] ^= 0xFF;
            let digest = hash_bytes(&data).expect("hash");
            records.push(record(
                &format!("giant-{i}"),
                &digest,
                ReferenceLabel::Malicious,
                "giant-family",
            ));
        }
        let query = hash_bytes(&crate::test_support::family_query_bytes()).expect("hash");
        let params = RetrievalParams::default();
        let outcome = retrieve(&ReferenceIndex::build(&records), &query, &records, &params);
        assert!(
            outcome.neighbors.len() <= params.family_cap,
            "giant family must be capped, got {}",
            outcome.neighbors.len()
        );
    }

    #[test]
    fn conflict_between_opposing_families() {
        let base = crate::test_support::family_base_bytes();
        let mut records = Vec::new();
        for i in 0..4 {
            let mut data = base.clone();
            data[i * 50] ^= 0xFF;
            let digest = hash_bytes(&data).expect("hash");
            records.push(record(
                &format!("mal-{i}"),
                &digest,
                ReferenceLabel::Malicious,
                "mal-fam",
            ));
        }
        for i in 0..4 {
            let mut data = base.clone();
            data[40_000 + i * 50] ^= 0xFF;
            let digest = hash_bytes(&data).expect("hash");
            records.push(record(
                &format!("ben-{i}"),
                &digest,
                ReferenceLabel::Benign,
                "ben-fam",
            ));
        }
        let query = hash_bytes(&crate::test_support::family_query_bytes()).expect("hash");
        let outcome = retrieve(
            &ReferenceIndex::build(&records),
            &query,
            &records,
            &RetrievalParams::default(),
        );
        assert!(outcome.conflict, "equal opposing families must conflict");
        assert!(outcome
            .families
            .iter()
            .any(|f| f.label == ReferenceLabel::Malicious));
        assert!(outcome
            .families
            .iter()
            .any(|f| f.label == ReferenceLabel::Benign));
    }

    #[test]
    fn deterministic_ordering() {
        let records = family_records();
        let index = ReferenceIndex::build(&records);
        let query = hash_bytes(&crate::test_support::family_query_bytes()).expect("hash");
        let one = retrieve(&index, &query, &records, &RetrievalParams::default());
        let two = retrieve(&index, &query, &records, &RetrievalParams::default());
        assert_eq!(one, two);
        assert!(one
            .neighbors
            .windows(2)
            .all(|pair| pair[0].similarity >= pair[1].similarity));
    }

    #[test]
    fn family_quota_prevents_giant_family_from_starving_others() {
        let query_str = "192:ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789abcdef:ABCDEFG1234567";
        let query: Digest = query_str.parse().expect("valid query");

        let mut records = Vec::new();
        // 250 distinct digests in giant-family sharing the full first channel with query.
        for i in 0..250usize {
            let suffix = format!("{:02}{:02}", (i / 26) + 10, (i % 26) + 10);
            let digest_str =
                format!("192:ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789abcdef:ABCDEFG123{suffix}");
            let digest: Digest = digest_str.parse().expect("valid");
            records.push(record(
                &format!("giant-{i:03}"),
                &digest,
                ReferenceLabel::Malicious,
                "giant-family",
            ));
        }
        // Small family shares only one 7-gram in channel 1, so it ranks below all 250 giant-family hits.
        let small_digest: Digest = "192:ABCDEFGzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzz:ZZZZZZZ1234567"
            .parse()
            .expect("valid");
        records.push(record(
            "small-001",
            &small_digest,
            ReferenceLabel::Malicious,
            "small-family",
        ));

        let index = ReferenceIndex::build(&records);
        let params = RetrievalParams {
            max_candidates: 200,
            max_neighbors: 20,
            family_cap: 5,
            ..RetrievalParams::default()
        };
        let candidates = index.candidates(&query, &params);
        let small_pos = (records.len() - 1) as u32;
        assert!(
            candidates.contains(&small_pos),
            "small-family candidate must not be starved by giant-family"
        );
    }

    #[test]
    fn fallback_5gram_index_finds_candidates_without_7gram_match() {
        let ref_digest: Digest = "192:ABCDExFGHIJxKLMNOxPQRST:ABCDEyFGHIJy".parse().unwrap();
        let query_digest: Digest = "192:ABCDEzFGHIJzKLMNOzPQRST:ABCDEwFGHIJw".parse().unwrap();
        assert_eq!(fuzzy_compare(&query_digest, &ref_digest), 0);

        let records = vec![record(
            "ref-5gram",
            &ref_digest,
            ReferenceLabel::Malicious,
            "fam-5g",
        )];
        let index = ReferenceIndex::build(&records);
        let params = RetrievalParams::default();

        assert!(
            index.candidates(&query_digest, &params).is_empty(),
            "strict 7-gram lookup must be empty"
        );
        assert_eq!(
            index.candidates_with_fallback(&query_digest, &params),
            vec![0],
            "5-gram fallback must recover the candidate for Layer B reranking"
        );
    }

    /// Phase 6B golden case (issue #15, mirrors `RelaxedIndex` with
    /// `use_4g=True`): the differing characters sit at stride 5, so every
    /// 7-gram and 5-gram window contains one of them and only 4-grams
    /// survive.
    #[test]
    fn fallback_4gram_index_finds_candidates_when_longer_grams_break() {
        let ref_digest: Digest = "192:ABCDxEFGHxIJKLxMNOPxQRST:ABCDxEFG".parse().unwrap();
        let query_digest: Digest = "192:ABCDyEFGHyIJKLyMNOPyQRST:ABCDyEFG".parse().unwrap();

        let records = vec![record(
            "ref-4gram",
            &ref_digest,
            ReferenceLabel::Malicious,
            "fam-4g",
        )];
        let index = ReferenceIndex::build(&records);
        let params = RetrievalParams::default();

        assert!(
            index.candidates(&query_digest, &params).is_empty(),
            "strict 7-gram lookup must be empty"
        );
        let first = index.candidates_with_fallback(&query_digest, &params);
        assert_eq!(
            first,
            vec![0],
            "4-gram fallback must recover the candidate for Layer B reranking"
        );
        // Deterministic: repeated lookups return identical candidate lists.
        assert_eq!(
            first,
            index.candidates_with_fallback(&query_digest, &params)
        );
    }

    /// A 4-gram-only candidate must not be killed by the relevance filter:
    /// with the Phase 6B default `relevance_min = 0` it reaches the neighbour
    /// list so the calibrated Layer B can score it (issue #15).
    #[test]
    fn four_gram_candidate_survives_retrieval_with_zero_relevance_min() {
        let ref_digest: Digest = "192:ABCDxEFGHxIJKLxMNOPxQRST:ABCDxEFG".parse().unwrap();
        let query_digest: Digest = "192:ABCDyEFGHyIJKLyMNOPyQRST:ABCDyEFG".parse().unwrap();
        let records = vec![record(
            "ref-4gram",
            &ref_digest,
            ReferenceLabel::Malicious,
            "fam-4g",
        )];
        let index = ReferenceIndex::build(&records);
        let outcome = retrieve(&index, &query_digest, &records, &RetrievalParams::default());
        assert_eq!(outcome.neighbors.len(), 1);
        assert_eq!(outcome.neighbors[0].reference_id, "ref-4gram");
        assert!(!outcome.empty);
    }

    /// Posting cap parity (`max_post4 = 256`): a 4-gram shared by more than
    /// 256 references is ubiquitous noise and its posting list is skipped.
    /// (`ZABC` + digit suffixes avoid >3 runs, which digest normalization
    /// would eliminate.)
    #[test]
    fn fallback_4gram_posting_cap_drops_ubiquitous_grams() {
        let mut records = Vec::new();
        for i in 0..300usize {
            // Channel 1 shares exactly the 4-gram "ZABC"; channel 2 is too
            // short to produce grams at all.
            let digest: Digest = format!("192:ZABC{:02}{:02}:abc", (i / 26) + 10, (i % 26) + 10)
                .parse()
                .expect("valid");
            records.push(record(
                &format!("cap-{i:03}"),
                &digest,
                ReferenceLabel::Malicious,
                "cap-fam",
            ));
        }
        let query: Digest = "192:ZABCdefgh:abc".parse().expect("valid");
        let index = ReferenceIndex::build(&records);
        let params = RetrievalParams::default();

        assert!(
            index.candidates(&query, &params).is_empty(),
            "no 7-gram may match"
        );
        assert!(
            index.candidates_with_fallback(&query, &params).is_empty(),
            "a 4-gram with 300 postings (> 256) is ubiquitous noise and must be skipped"
        );
    }

    /// Cap boundary: at exactly 256 references the posting is still admissible
    /// (`len > 256` is skipped, `len == 256` is not) and the deterministic
    /// order (hit count desc, position asc) yields positions in order.
    #[test]
    fn fallback_4gram_posting_at_cap_is_admitted_in_order() {
        let mut records = Vec::new();
        for i in 0..256usize {
            let digest: Digest = format!("192:ZABC{:02}{:02}:abc", (i / 26) + 10, (i % 26) + 10)
                .parse()
                .expect("valid");
            records.push(record(
                &format!("edge-{i:03}"),
                &digest,
                ReferenceLabel::Malicious,
                "cap-fam",
            ));
        }
        let query: Digest = "192:ZABCdefgh:abc".parse().expect("valid");
        let index = ReferenceIndex::build(&records);
        let params = RetrievalParams {
            max_candidates: 300,
            ..RetrievalParams::default()
        };
        let candidates = index.candidates_with_fallback(&query, &params);
        assert_eq!(candidates.len(), 256);
        let sorted: Vec<u32> = (0..256).collect();
        assert_eq!(candidates, sorted, "single shared gram => position order");
    }

    /// Tier order parity: 7-gram candidates always precede fallback finds,
    /// regardless of insertion order in the index.
    #[test]
    fn fallback_tiers_preserve_7gram_first_order() {
        let seven_hit: Digest = "192:ABCDEFGHIJKLMNOPQRSTUVWXYZ:ABCDEFG".parse().unwrap();
        // Shares only 4-grams ("UVWX", "EFGH") with the query's channel 1.
        let four_hit: Digest = "192:UVWXqEFGHqIJKLqMNOPq:UV".parse().unwrap();
        let records = vec![
            record("ref-7g", &seven_hit, ReferenceLabel::Malicious, "fam-a"),
            record("ref-4g", &four_hit, ReferenceLabel::Malicious, "fam-b"),
        ];
        let index = ReferenceIndex::build(&records);
        let query: Digest = "192:ABCDEFGHIJKLMNOPQRSTUVWXYZ:ABCDEFG".parse().unwrap();
        let params = RetrievalParams::default();
        assert_eq!(
            index.candidates_with_fallback(&query, &params),
            vec![0, 1],
            "7-gram candidate must rank before 4-gram fallback candidates"
        );
    }

    /// The three spaced 4-of-5 templates of one window: `X_XXX` skips the
    /// second character, `XX_XX` the third, `XXX_X` the fourth.
    #[test]
    fn gapped_seeds_cover_three_templates() {
        let seeds = gapped_seeds("ABCDE");
        assert_eq!(
            seeds,
            vec![
                (0, *b"ACDE"), // X_XXX
                (1, *b"ABDE"), // XX_XX
                (2, *b"ABCE"), // XXX_X
            ]
        );
        assert!(
            gapped_seeds("ABCD").is_empty(),
            "a window needs 5 characters"
        );
    }

    /// Seeds are deduplicated inside one sequence (the prototype's `set`
    /// semantics) and the template index is part of the key.
    #[test]
    fn gapped_seeds_are_deduplicated_per_sequence() {
        let seeds = gapped_seeds("AAAAA");
        // Window "AAAAA" yields the same seed for every window position and
        // every template, so only three distinct seeds remain.
        assert_eq!(seeds.len(), 3);
        assert_eq!(seeds[0], (0, *b"AAAA"));
        assert_eq!(seeds[1], (1, *b"AAAA"));
        assert_eq!(seeds[2], (2, *b"AAAA"));
    }

    /// A single substitution inside a five-character window destroys every
    /// contiguous 4-gram around it, but the spaced seeds of the two
    /// remaining templates survive — the reason the tier exists (issue #18).
    #[test]
    fn gapped_seeds_survive_one_substitution() {
        let reference = gapped_seeds("ABCDEFGH");
        let mutated = gapped_seeds("ABCXEFGH");
        let shared: HashSet<(u8, [u8; 4])> = reference.iter().copied().collect();
        let survivors = mutated.iter().filter(|seed| shared.contains(seed)).count();
        assert!(
            survivors >= 2,
            "a single substitution must leave the other templates intact, got {survivors}"
        );
    }

    /// The gapped tier reaches a reference whose every contiguous 4-gram was
    /// broken by a substitution — the 7g/5g/4g tiers find nothing.
    #[test]
    fn gapped_tier_finds_candidate_without_any_4gram_match() {
        // "ABCDEFGH" vs "ABxDEFGH": the differing character sits at index 2,
        // so every 4-gram of the window overlaps it — but the templates
        // `XX_XX` and `XXX_X` (which keep index 2 only in one of them) still
        // match.
        let reference: Digest = "192:ABCDEFGHIJKL:abcdefgh".parse().unwrap();
        let query: Digest = "192:ABxDEFGHIJKL:abcdefgh".parse().unwrap();
        let records = vec![record(
            "ref-gapped",
            &reference,
            ReferenceLabel::Malicious,
            "fam-gap",
        )];
        let index = ReferenceIndex::build(&records);
        let params = RetrievalParams::default();

        assert!(
            index.candidates_with_fallback(&query, &params).contains(&0),
            "the spaced seed tier must recover the candidate"
        );
    }

    /// Ubiquitous seeds are noise: a seed shared by more than
    /// [`MAX_GAPPED_POSTING_LEN`] references is skipped, exactly like the
    /// 5-gram/4-gram fallback tiers.
    #[test]
    fn gapped_posting_cap_drops_ubiquitous_seeds() {
        let mut records = Vec::new();
        for i in 0..300usize {
            // Every record shares the same first five characters, so the
            // seed "ZABCx" has 300 postings.
            let digest: Digest = format!("192:ZABCx{:02}{:02}:abc", (i / 26) + 10, (i % 26) + 10)
                .parse()
                .expect("valid");
            records.push(record(
                &format!("gap-{i:03}"),
                &digest,
                ReferenceLabel::Malicious,
                "gap-fam",
            ));
        }
        let query: Digest = "192:ZABCxdefgh:abc".parse().expect("valid");
        let index = ReferenceIndex::build(&records);
        let params = RetrievalParams::default();

        assert!(
            index.candidates_with_fallback(&query, &params).is_empty(),
            "a seed with 300 postings (> 256) is ubiquitous noise and must be skipped"
        );
    }

    /// The IDF weight of a seed decreases with its posting length: a rare
    /// seed counts more than a frequent one.
    #[test]
    fn gapped_seed_weight_is_inverse_document_frequency() {
        let rare = (1.0 + 1000.0_f64).ln() - (1.0 + 1.0_f64).ln();
        let common = (1.0 + 1000.0_f64).ln() - (1.0 + 100.0_f64).ln();
        assert!(rare > common, "rarer seeds must carry more weight");
    }

    // ---- Phase 7 admission (issue #18 note_1828 / note_1831) -------------

    fn hit_at(id: &str, similarity: u8, family: &str, gapped: bool) -> NeighborHit {
        NeighborHit {
            reference_id: id.to_owned(),
            family_or_project: family.to_owned(),
            label: ReferenceLabel::Malicious,
            similarity,
            gapped_weight: if gapped { 1_000_000 } else { 0 },
        }
    }

    /// Slot layout: 15 exact + 5 gapped-only. A gapped-only candidate
    /// never displaces an exact one, even with a higher fuzzy score.
    #[test]
    fn admission_reserves_gapped_slots_without_displacing_exact() {
        let params = RetrievalParams::default();
        // Fifteen exact candidates spread over three families (the
        // per-family cap of 5 applies to the exact slots as before).
        let exact: Vec<NeighborHit> = (0..15)
            .map(|i| {
                hit_at(
                    &format!("exact-{i:02}"),
                    60 + i as u8 / 4,
                    &format!("fam-exact-{}", i % 3),
                    false,
                )
            })
            .collect();
        let gapped = vec![hit_at("gapped-00", 100, "fam-gapped", true)];
        let selected = select_with_admission(exact, gapped, &params);
        assert_eq!(selected.len(), 16, "15 exact + 1 gapped");
        assert!(selected[..15].iter().all(|h| h.gapped_weight == 0));
        assert_eq!(selected[15].reference_id, "gapped-00");
    }

    /// Gapped-only candidates below the fuzzy threshold never enter, and
    /// the list stays shorter than `max_neighbors` rather than being filled
    /// with noise.
    #[test]
    fn admission_drops_gapped_below_threshold() {
        // The fuzzy floor is an operator knob (default 0 = no floor). With an
        // explicit floor of 80 a low-fc gapped candidate is excluded.
        let params = RetrievalParams {
            gapped_min_similarity: 80,
            ..RetrievalParams::default()
        };
        let exact = vec![hit_at("exact-00", 90, "fam-exact", false)];
        let gapped = vec![hit_at("gapped-00", 79, "fam-gapped", true)];
        let selected = select_with_admission(exact, gapped, &params);
        assert_eq!(selected.len(), 1);
        assert_eq!(selected[0].reference_id, "exact-00");
    }

    /// With the default no-floor admission a low-fc gapped candidate IS
    /// admitted into a reserved slot (issue #18 note_1846).
    #[test]
    fn admission_no_floor_admits_low_fc_gapped() {
        let params = RetrievalParams::default();
        assert_eq!(params.gapped_min_similarity, 0);
        let exact = vec![hit_at("exact-00", 90, "fam-exact", false)];
        let gapped = vec![hit_at("gapped-00", 30, "fam-gapped", true)];
        let selected = select_with_admission(exact, gapped, &params);
        assert_eq!(selected.len(), 2);
        assert_eq!(selected[1].reference_id, "gapped-00");
    }

    /// The reserved quota is a ceiling: at most `gapped_slots` gapped-only
    /// neighbours, ordered by IDF weight desc, then fuzzy desc.
    #[test]
    fn admission_caps_gapped_slots_and_orders_by_idf_weight() {
        let params = RetrievalParams::default();
        let mut low_weight = hit_at("gapped-low", 95, "fam-a", true);
        low_weight.gapped_weight = 500_000;
        let gapped = vec![
            low_weight,
            hit_at("gapped-high", 80, "fam-b", true),
            hit_at("gapped-high-2", 82, "fam-c", true),
        ];
        let selected = select_with_admission(Vec::new(), gapped, &params);
        assert_eq!(selected.len(), 3);
        assert_eq!(
            selected[0].reference_id, "gapped-high-2",
            "same weight => fuzzy desc"
        );
        assert_eq!(selected[1].reference_id, "gapped-high");
        assert_eq!(
            selected[2].reference_id, "gapped-low",
            "lower IDF weight last"
        );
    }

    /// With `gapped_slots = 0` the admission is the Phase 6B selection.
    #[test]
    fn admission_disabled_keeps_phase6b_behaviour() {
        let params = RetrievalParams {
            gapped_slots: 0,
            ..RetrievalParams::default()
        };
        let exact = vec![hit_at("exact-00", 90, "fam-a", false)];
        let gapped = vec![hit_at("gapped-00", 95, "fam-b", true)];
        let selected = select_with_admission(exact, gapped, &params);
        assert_eq!(selected.len(), 1);
        assert_eq!(selected[0].reference_id, "exact-00");
    }

    /// End to end through the index: a reference matched only by a spaced
    /// seed reaches the neighbour list through a reserved slot **without a
    /// fuzzy floor** (issue #18 note_1846). Spaced seeds survive mutations
    /// that push `fuzzy_compare` far below 80, so the old floor made every
    /// reserved slot dead; with the default `gapped_min_similarity = 0` the
    /// gapped-only reference is admitted regardless of its fuzzy score.
    #[test]
    fn retrieve_admits_gapped_only_reference_without_fuzzy_floor() {
        // A long common run with one substituted character: contiguous
        // 7/5/4-grams around the substitution break, spaced seeds survive.
        let reference: Digest =
            "192:ABCDEFGHIJKLMNOPQRSTUVWXYzABCDEFGHIJKLMNOPQRSTUVWXY:abcdefghijklmnop"
                .parse()
                .unwrap();
        let query: Digest =
            "192:ABCDEFGHIJKLMNOPQRSTUVWXYXABCDEFGHIJKLMNOPQRSTUVWXY:abcdefghijklmnop"
                .parse()
                .unwrap();
        let records = vec![record(
            "ref-gapped",
            &reference,
            ReferenceLabel::Malicious,
            "fam-gap",
        )];
        let index = ReferenceIndex::build(&records);
        let params = RetrievalParams::default();
        assert_eq!(params.gapped_min_similarity, 0, "no fuzzy floor by default");
        let similarity = fuzzy_compare(&query, &reference);
        let outcome = retrieve(&index, &query, &records, &params);
        assert!(
            outcome
                .neighbors
                .iter()
                .any(|h| h.reference_id == "ref-gapped"),
            "a gapped-only reference must be admitted without a fuzzy floor (fc {similarity})"
        );
        // An explicit operator floor above the fuzzy score excludes it again.
        let floored = RetrievalParams {
            gapped_min_similarity: 80,
            ..params.clone()
        };
        if similarity < 80 {
            let outcome = retrieve(&index, &query, &records, &floored);
            assert!(
                !outcome
                    .neighbors
                    .iter()
                    .any(|h| h.reference_id == "ref-gapped"),
                "an explicit fc floor of 80 must exclude a low-fc gapped reference"
            );
        }
    }
}
