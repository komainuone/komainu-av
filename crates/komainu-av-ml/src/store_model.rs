//! Store-evidence meta model (research S4, `training/evaluation/research_2026_12`
//! reports 06–16): a GBDT over the Layer C score and evidence from the
//! reference store — Layer A neighbours with `fuzzy_compare`, the `retrieve()`
//! family aggregates, document frequencies of the query's 7/5/4-grams and
//! spaced 4-of-5 seeds among malicious and benign references, and anchored
//! channel prefixes/suffixes.
//!
//! Everything is computed from the ssdeep digest and the labelled reference
//! store only (spec §6). The n-gram and seed frequencies are read from the
//! posting lists the Layer A index already holds, so the only extra memory
//! is a label byte per reference and the anchor count table.
//!
//! The meta model ships next to the SYLM payload either as
//! `sylence_store_model.json` or in the compact binary `KAVS` form
//! ([`STORE_BIN_MAGIC`]); the manifest pins its sha256 (`layers.store_meta`),
//! so the signature covers it. Training: `training/export/build_store_model.py`.

use std::collections::{HashMap, HashSet};
use std::io::Write;
use std::sync::Arc;

use flate2::write::ZlibEncoder;
use flate2::Compression;
use komainu_av_core::ReferenceLabel;
use komainu_av_digest::{fuzzy_compare, Channel, Digest};
use komainu_av_store::ReferenceRecord;
use serde::Deserialize;

use crate::bundle::{inflate_zlib, BundleError, Reader, TreeNode};
use crate::chain::{
    chain_key_4gram, chain_key_gapped, ChainAccumulator, QueryChainState, CHAIN_FEATURE_COUNT,
    CHAIN_FEATURE_NAMES, MAX_CHAIN_POSTING_DF,
};
use crate::index::{
    gapped_seeds, ReferenceIndex, ReferenceSource, RetrievalOutcome, RetrievalParams, Tier,
};
use crate::index_file::BaseIndex;
use crate::postings::{pack, pack_seed, CountBuilder, CountTable};

/// Feature schema of the v1 store-evidence vector (158 features).
pub const STORE_FEATURE_SCHEMA: &str = "store-evidence-v1";

/// Feature schema of the v2 store-evidence vector (158 v1 + 53 FNV-6 reverse-unpacked
/// and length-invariant intrinsic features = 211 features).
pub const STORE_FEATURE_SCHEMA_V2: &str = "store-evidence-v2";

/// Feature schema of the v3 store-evidence vector (211 v2 + 104 decoded
/// merge-order features = 315 features; research reports 26 and 33).
pub const STORE_FEATURE_SCHEMA_V3: &str = "store-evidence-v3";

/// Feature schema of the v4 store-evidence vector (315 v3 + 6 floored 2D
/// seed-and-chain features = 321 features; research reports 57 and 61).
pub const STORE_FEATURE_SCHEMA_V4: &str = "store-evidence-v4";

/// Supported store-evidence feature schemas.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StoreFeatureSchema {
    /// Original 158-feature store-evidence vector (`store-evidence-v1`).
    V1,
    /// 211-feature vector (`store-evidence-v2`): `V1` followed by the 53
    /// FNV-6 reverse-unpacked and length-invariant intrinsic features in
    /// [`crate::unpack`].
    V2,
    /// 315-feature vector (`store-evidence-v3`): `V2` followed by the 104
    /// decoded merge-order features ([`crate::unpack::sequence_features`]).
    V3,
    /// 321-feature vector (`store-evidence-v4`): `V3` followed by the 6 floored
    /// 2D seed-and-chain alignment features ([`crate::chain`]).
    V4,
}

impl StoreFeatureSchema {
    /// Canonical schema string written in `sylence_store_model.json` and the manifest.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::V1 => STORE_FEATURE_SCHEMA,
            Self::V2 => STORE_FEATURE_SCHEMA_V2,
            Self::V3 => STORE_FEATURE_SCHEMA_V3,
            Self::V4 => STORE_FEATURE_SCHEMA_V4,
        }
    }

    /// Parses a schema tag string (`store-evidence-v1`, `-v2`, `-v3` or `-v4`).
    #[must_use]
    pub fn from_tag(tag: &str) -> Option<Self> {
        match tag {
            STORE_FEATURE_SCHEMA => Some(Self::V1),
            STORE_FEATURE_SCHEMA_V2 => Some(Self::V2),
            STORE_FEATURE_SCHEMA_V3 => Some(Self::V3),
            STORE_FEATURE_SCHEMA_V4 => Some(Self::V4),
            _ => None,
        }
    }

    /// Ordered feature names for this schema.
    #[must_use]
    pub fn feature_names(self) -> Vec<String> {
        store_feature_names_for(self)
    }

    /// Compact numeric schema code stored in binary model headers (`KAVS` / `KAVV`).
    #[must_use]
    pub const fn to_code(self) -> u8 {
        match self {
            Self::V1 => 1,
            Self::V2 => 2,
            Self::V3 => 3,
            Self::V4 => 4,
        }
    }

    /// Parses a numeric schema code from a binary model header.
    #[must_use]
    pub const fn from_code(code: u8) -> Option<Self> {
        match code {
            1 => Some(Self::V1),
            2 => Some(Self::V2),
            3 => Some(Self::V3),
            4 => Some(Self::V4),
            _ => None,
        }
    }
}

/// Largest accepted `sylence_store_model.json`.
pub const MAX_STORE_MODEL_BYTES: u64 = 16 * 1024 * 1024;

const KNN_NAMES: [&str; 26] = [
    "knn_n_cand",
    "knn_n_mal",
    "knn_n_ben",
    "knn_frac_mal",
    "knn_gap_only_mal",
    "knn_gap_only_ben",
    "knn_gap_w_mal",
    "knn_gap_w_ben",
    "knn_fc_max_mal",
    "knn_fc_max_ben",
    "knn_fc_top3_mal",
    "knn_fc_top3_ben",
    "knn_fc_top10_mal",
    "knn_fc_top10_ben",
    "knn_fc_margin",
    "knn_fc_pos_mal",
    "knn_fc_pos_ben",
    "knn_fc30_mal",
    "knn_fc30_ben",
    "knn_fc50_mal",
    "knn_fc50_ben",
    "knn_fc_wfrac_mal",
    "knn_n_fam_mal",
    "knn_n_proj_ben",
    "knn_top1_fc",
    "knn_top1_is_mal",
];

const RET_NAMES: [&str; 9] = [
    "ret_empty",
    "ret_conflict",
    "ret_n_families",
    "ret_n_neighbors",
    "ret_top_is_mal",
    "ret_top_best",
    "ret_top_neighbors",
    "ret_best_mal",
    "ret_best_ben",
];

const DF_STATS: [&str; 10] = [
    "n", "hit", "mal_only", "ben_only", "llr_sum", "llr_mean", "llr_max", "llr_min", "dfm_max",
    "dfb_max",
];

const SEED_STATS: [&str; 8] = [
    "n", "hit", "mal_only", "ben_only", "llr_sum", "llr_mean", "llr_max", "llr_min",
];

/// Anchored token kinds: channel prefixes of length 1/2/3/5 and suffixes of
/// length 1/2/3, aligned to the effective block size or not (`u`).
const ANCHORS: [(bool, usize); 7] = [
    (true, 1),
    (true, 2),
    (true, 3),
    (true, 5),
    (false, 1),
    (false, 2),
    (false, 3),
];

/// Anchor kind index: channel (0/1) × anchor × aligned/unaligned → 0..28.
fn anchor_kind(channel: usize, anchor: usize, unaligned: bool) -> usize {
    (channel * ANCHORS.len() + anchor) * 2 + usize::from(unaligned)
}

const N_ANCHOR_KINDS: usize = 2 * ANCHORS.len() * 2;

fn anchor_name(kind: usize) -> String {
    let unaligned = kind % 2 == 1;
    let anchor = (kind / 2) % ANCHORS.len();
    let channel = kind / 2 / ANCHORS.len();
    let (prefix, len) = ANCHORS[anchor];
    format!(
        "dg_c{}_{}{}{}",
        channel + 1,
        if prefix { 'P' } else { 'S' },
        len,
        if unaligned { "u" } else { "" }
    )
}

/// Ordered feature names of [`STORE_FEATURE_SCHEMA`] (`store-evidence-v1`, 158).
pub fn store_feature_names() -> Vec<String> {
    let mut names = vec!["c_logit".to_owned()];
    names.extend(KNN_NAMES.iter().map(|s| (*s).to_owned()));
    names.extend(RET_NAMES.iter().map(|s| (*s).to_owned()));
    for n in [7, 5, 4] {
        names.extend(DF_STATS.iter().map(|s| format!("nb{n}_{s}")));
    }
    for kind in 0..N_ANCHOR_KINDS {
        let base = anchor_name(kind);
        names.extend(["llr", "m", "b"].iter().map(|s| format!("{base}_{s}")));
    }
    names.extend(SEED_STATS.iter().map(|s| format!("dg_seed_{s}")));
    names
}

/// Ordered feature names for the requested [`StoreFeatureSchema`].
pub fn store_feature_names_for(schema: StoreFeatureSchema) -> Vec<String> {
    let mut names = store_feature_names();
    if schema != StoreFeatureSchema::V1 {
        names.extend(
            crate::unpack::UNPACK_FEATURE_NAMES
                .iter()
                .map(|s| (*s).to_owned()),
        );
    }
    if matches!(schema, StoreFeatureSchema::V3 | StoreFeatureSchema::V4) {
        names.extend(crate::unpack::sequence_feature_names());
    }
    if schema == StoreFeatureSchema::V4 {
        names.extend(CHAIN_FEATURE_NAMES.iter().map(|s| (*s).to_owned()));
    }
    names
}

/// Anchored tokens of a digest: `(kind, effective block size or 0, packed
/// token)`. The packed key carries the kind so tokens of different kinds
/// never collide.
pub(crate) fn anchor_tokens(digest: &Digest) -> Vec<(usize, u64, u64)> {
    let mut out = Vec::with_capacity(N_ANCHOR_KINDS);
    for (ci, channel) in digest.channels().iter().enumerate().take(2) {
        let seq = channel.sequence.as_bytes();
        for (ai, &(prefix, len)) in ANCHORS.iter().enumerate() {
            if seq.len() < len {
                continue;
            }
            let token = if prefix {
                &seq[..len]
            } else {
                &seq[seq.len() - len..]
            };
            for unaligned in [false, true] {
                let kind = anchor_kind(ci, ai, unaligned);
                let ebs = if unaligned {
                    0
                } else {
                    channel.effective_block_size
                };
                out.push((kind, ebs, ((kind as u64) << 40) | pack(token)));
            }
        }
    }
    out
}

/// Label-level statistics of a reference snapshot, built once per epoch
/// next to the [`ReferenceIndex`] over the same records.
#[derive(Debug, Clone)]
pub struct StoreEvidence {
    /// 1 = malicious, 0 = benign/ambiguous, by snapshot position (layered:
    /// by delta-appended position minus the base slot count).
    malicious: Vec<bool>,
    anchors: CountTable,
    prior: f64,
    /// Memory-mapped base of a layered store (`crate::layered`).
    layer: Option<EvidenceLayer>,
}

/// Base statistics of a layered store and the delta corrections on top.
#[derive(Debug, Clone)]
pub(crate) struct EvidenceLayer {
    pub(crate) base: Arc<BaseIndex>,
    pub(crate) base_slots: u32,
    /// Malicious bit per base slot, replaced slots already applied (one
    /// bit test per posting instead of map lookups).
    pub(crate) malicious_bits: Vec<u64>,
    /// Number of replaced base slots (memory accounting).
    pub(crate) overrides: usize,
    /// Signed `(malicious, benign)` anchor count corrections.
    pub(crate) anchor_adjust: HashMap<(u64, u64), (i64, i64)>,
}

/// Anchor count table over `(digest, malicious)` items; each item adds a
/// token at most once.
pub(crate) fn anchor_counts<'a>(items: impl Iterator<Item = (&'a Digest, bool)>) -> CountTable {
    let mut builder = CountBuilder::default();
    for (digest, mal) in items {
        let mut seen = HashSet::new();
        for (_, ebs, key) in anchor_tokens(digest) {
            if seen.insert((ebs, key)) {
                builder.push(ebs, key, mal);
            }
        }
    }
    builder.finish()
}

/// Log prior odds of malicious references, `ln((m + ½) / (b + ½))`.
pub(crate) fn prior_odds(n_malicious: f64, n_benign: f64) -> f64 {
    ((n_malicious + 0.5) / (n_benign + 0.5)).ln()
}

impl StoreEvidence {
    /// Builds the evidence over `records` (the same slice, in the same order,
    /// as the index).
    pub fn build(records: &[ReferenceRecord]) -> Self {
        let malicious: Vec<bool> = records
            .iter()
            .map(|r| r.label == ReferenceLabel::Malicious)
            .collect();
        let n_mal = malicious.iter().filter(|&&m| m).count() as f64;
        let n_ben = records.len() as f64 - n_mal;
        let anchors = anchor_counts(
            records
                .iter()
                .zip(&malicious)
                .map(|(r, &m)| (&r.ssdeep_digest, m)),
        );
        Self {
            malicious,
            anchors,
            prior: prior_odds(n_mal, n_ben),
            layer: None,
        }
    }

    /// Evidence of a layered store: `appended_malicious` by delta-appended
    /// position, `layer` the base with its corrections, `prior` over the
    /// live references.
    pub(crate) fn layered(appended_malicious: Vec<bool>, layer: EvidenceLayer, prior: f64) -> Self {
        Self {
            malicious: appended_malicious,
            anchors: CountTable::default(),
            prior,
            layer: Some(layer),
        }
    }

    /// Heap bytes of the evidence beyond the index.
    pub fn heap_bytes(&self) -> usize {
        self.malicious.capacity()
            + self.anchors.heap_bytes()
            + self.layer.as_ref().map_or(0, |l| {
                l.malicious_bits.capacity() * 8 + l.overrides * 8 + l.anchor_adjust.len() * 40
            })
    }

    fn llr(&self, m: f64, b: f64) -> f64 {
        ((m + 0.5) / (b + 0.5)).ln() - self.prior
    }

    /// True when the reference at `position` is malicious.
    fn is_malicious(&self, position: u32) -> bool {
        match &self.layer {
            None => self
                .malicious
                .get(position as usize)
                .copied()
                .unwrap_or(false),
            Some(l) if position < l.base_slots => l
                .malicious_bits
                .get(position as usize / 64)
                .is_some_and(|w| w & (1u64 << (position % 64)) != 0),
            Some(l) => self
                .malicious
                .get((position - l.base_slots) as usize)
                .copied()
                .unwrap_or(false),
        }
    }

    /// `(malicious, benign)` reference counts of one anchored token.
    fn anchor_count(&self, ebs: u64, key: u64) -> (u32, u32) {
        match &self.layer {
            None => self.anchors.get(ebs, key),
            Some(l) => {
                let (m, b) = l.base.anchors().get(ebs, key);
                let (dm, db) = l.anchor_adjust.get(&(ebs, key)).copied().unwrap_or((0, 0));
                let clamp = |x: i64| u32::try_from(x.max(0)).unwrap_or(u32::MAX);
                (clamp(i64::from(m) + dm), clamp(i64::from(b) + db))
            }
        }
    }

    /// Malicious / benign document frequency of one posting list.
    fn label_df(&self, postings: Option<&[u32]>) -> (u32, u32) {
        let Some(p) = postings else {
            return (0, 0);
        };
        let m = p.iter().filter(|&&pos| self.is_malicious(pos)).count() as u32;
        (m, p.len() as u32 - m)
    }

    /// Document-frequency statistics of the query keys of one tier.
    ///
    /// When `priv_out` is `Some((set, map_key))`, every key with `m > 0`,
    /// `b == 0` and `m + b <= MAX_CHAIN_POSTING_DF` is also recorded in `set`
    /// so `store-evidence-v4` builds its private-malicious 2D chain without
    /// repeating posting-list lookups.
    fn df_stats_with_priv(
        &self,
        index: &ReferenceIndex,
        tier: Tier,
        keys: &[(u64, u64)],
        with_df: bool,
        mut priv_out: Option<PrivKeySink<'_>>,
    ) -> Vec<f64> {
        let total = keys.len() as f64;
        let (mut hit, mut mal_only, mut ben_only) = (0.0, 0.0, 0.0);
        let (mut sum, mut max, mut min, mut n_llr) = (0.0f64, 0.0f64, 0.0f64, 0usize);
        let (mut dfm_max, mut dfb_max) = (0u32, 0u32);
        for &(ebs, key) in keys {
            let (m, b) = self.label_df(index.postings(tier, ebs, key).as_deref());
            if m + b == 0 {
                continue;
            }
            hit += 1.0;
            if b == 0 {
                mal_only += 1.0;
                if m <= MAX_CHAIN_POSTING_DF {
                    if let Some((ref mut set, map_key)) = priv_out {
                        set.insert((ebs, map_key(key)));
                    }
                }
            }
            if m == 0 {
                ben_only += 1.0;
            }
            let l = self.llr(f64::from(m), f64::from(b));
            sum += l;
            max = max.max(l);
            min = min.min(l);
            n_llr += 1;
            dfm_max = dfm_max.max(m);
            dfb_max = dfb_max.max(b);
        }
        let frac = |x: f64| if total > 0.0 { x / total } else { 0.0 };
        let mean = if n_llr == 0 { 0.0 } else { sum / n_llr as f64 };
        let mut out = vec![
            total,
            frac(hit),
            frac(mal_only),
            frac(ben_only),
            sum,
            mean,
            max,
            min,
        ];
        if with_df {
            out.push(f64::from(dfm_max).ln_1p());
            out.push(f64::from(dfb_max).ln_1p());
        }
        out
    }

    fn df_stats(
        &self,
        index: &ReferenceIndex,
        tier: Tier,
        keys: &[(u64, u64)],
        with_df: bool,
    ) -> Vec<f64> {
        self.df_stats_with_priv(index, tier, keys, with_df, None)
    }
}

/// Sink receiving `(effective_block_size, mapped_chain_key)` pairs for private
/// malicious seeds (`m > 0`, `b == 0`, `df <= 256`) during `df_stats` lookups.
type PrivKeySink<'a> = (&'a mut HashSet<(u64, u64)>, fn(u64) -> u64);

/// Distinct `(effective block size, packed key)` pairs of a query, sorted.
fn query_keys(digest: &Digest, keys: impl Fn(&Channel) -> Vec<u64>) -> Vec<(u64, u64)> {
    let mut out: Vec<(u64, u64)> = digest
        .channels()
        .iter()
        .flat_map(|c| keys(c).into_iter().map(|k| (c.effective_block_size, k)))
        .collect();
    out.sort_unstable();
    out.dedup();
    out
}

/// Computes the [`STORE_FEATURE_SCHEMA`] vector for `query`.
///
/// `index`, `records` and `evidence` describe the same snapshot; `outcome`
/// is the `retrieve()` result for `query` under `params`; `c_logit` is the
/// raw Layer C logit of the bundle.
pub fn store_features<R: ReferenceSource + ?Sized>(
    evidence: &StoreEvidence,
    index: &ReferenceIndex,
    records: &R,
    query: &Digest,
    outcome: &RetrievalOutcome,
    params: &RetrievalParams,
    c_logit: f64,
) -> Vec<f64> {
    store_features_inner(
        evidence, index, records, query, outcome, params, c_logit, false,
    )
    .0
}

#[allow(clippy::too_many_arguments)]
fn store_features_inner<R: ReferenceSource + ?Sized>(
    evidence: &StoreEvidence,
    index: &ReferenceIndex,
    records: &R,
    query: &Digest,
    outcome: &RetrievalOutcome,
    params: &RetrievalParams,
    c_logit: f64,
    compute_chain: bool,
) -> (Vec<f64>, Option<[f64; CHAIN_FEATURE_COUNT]>) {
    let mut f = Vec::with_capacity(160);
    f.push(c_logit);

    // Document frequencies of the aligned 4-grams and spaced 4-of-5 seeds.
    // Computed before the candidate loop when `compute_chain` is true so
    // `priv_keys` is populated with zero extra index lookups and each
    // candidate digest is fetched from `records` only once.
    let k7 = query_keys(query, |c| c.seven_grams().iter().map(|g| pack(g)).collect());
    let k5 = query_keys(query, |c| c.five_grams().iter().map(|g| pack(g)).collect());
    let k4 = query_keys(query, |c| c.four_grams().iter().map(|g| pack(g)).collect());
    let seeds = query_keys(query, |c| {
        gapped_seeds(&c.sequence)
            .into_iter()
            .map(|(t, s)| pack_seed(t, s))
            .collect()
    });

    let mut priv_keys = if compute_chain {
        Some(HashSet::new())
    } else {
        None
    };
    let df4 = evidence.df_stats_with_priv(
        index,
        Tier::Four,
        &k4,
        true,
        priv_keys
            .as_mut()
            .map(|s| (s, chain_key_4gram as fn(u64) -> u64)),
    );
    let df_seeds = evidence.df_stats_with_priv(
        index,
        Tier::Gapped,
        &seeds,
        false,
        priv_keys
            .as_mut()
            .map(|s| (s, chain_key_gapped as fn(u64) -> u64)),
    );
    let chain_state = priv_keys.map(|pk| QueryChainState::new(query, pk));
    let mut chain_acc = ChainAccumulator::default();

    // Layer A candidates + fuzzy_compare (plus optional v4 2D chaining).
    let cands = index.candidates_with_fallback_tagged(query, params);
    let mut fc: [Vec<f64>; 2] = [Vec::new(), Vec::new()];
    let mut gap_only = [0.0f64; 2];
    let mut gap_w = [0.0f64; 2];
    let mut fams: [HashSet<String>; 2] = [HashSet::new(), HashSet::new()];
    let mut top: Option<(u8, u32, bool)> = None;
    for c in &cands {
        let Some(r) = records.reference(c.position as usize) else {
            continue;
        };
        let is_mal = r.label == ReferenceLabel::Malicious;
        let li = usize::from(!is_mal);
        let s = fuzzy_compare(query, &r.digest);
        fc[li].push(f64::from(s));
        if let Some(ref state) = chain_state {
            chain_acc.observe(state, &r.digest, is_mal);
        }
        if !fams[li].contains(r.family_or_project) {
            fams[li].insert(r.family_or_project.to_owned());
        }
        if c.gapped_only {
            gap_only[li] += 1.0;
        }
        gap_w[li] = gap_w[li].max(f64::from(c.gapped_weight) / 1e6);
        let better = top.is_none_or(|(ts, tw, _)| (s, c.gapped_weight) > (ts, tw));
        if better {
            top = Some((s, c.gapped_weight, li == 0));
        }
    }
    for v in &mut fc {
        v.sort_by(|a, b| b.total_cmp(a));
    }
    let n_cand = cands.len() as f64;
    let mean_top = |v: &[f64], k: usize| -> f64 {
        if v.is_empty() {
            0.0
        } else {
            v.iter().take(k).sum::<f64>() / v.len().min(k) as f64
        }
    };
    let count_ge = |v: &[f64], t: f64| v.iter().filter(|&&s| s >= t).count() as f64;
    let (sum_m, sum_b): (f64, f64) = (fc[0].iter().sum(), fc[1].iter().sum());
    f.extend([
        n_cand,
        fc[0].len() as f64,
        fc[1].len() as f64,
        if n_cand > 0.0 {
            fc[0].len() as f64 / n_cand
        } else {
            -1.0
        },
        gap_only[0],
        gap_only[1],
        gap_w[0],
        gap_w[1],
        mean_top(&fc[0], 1),
        mean_top(&fc[1], 1),
        mean_top(&fc[0], 3),
        mean_top(&fc[1], 3),
        mean_top(&fc[0], 10),
        mean_top(&fc[1], 10),
        mean_top(&fc[0], 1) - mean_top(&fc[1], 1),
        count_ge(&fc[0], 1.0),
        count_ge(&fc[1], 1.0),
        count_ge(&fc[0], 30.0),
        count_ge(&fc[1], 30.0),
        count_ge(&fc[0], 50.0),
        count_ge(&fc[1], 50.0),
        if sum_m + sum_b > 0.0 {
            sum_m / (sum_m + sum_b)
        } else {
            -1.0
        },
        fams[0].len() as f64,
        fams[1].len() as f64,
        top.map_or(-1.0, |t| f64::from(t.0)),
        top.map_or(-1.0, |t| if t.2 { 1.0 } else { 0.0 }),
    ]);

    // retrieve() family aggregates.
    let top_fam = outcome.families.first();
    let best_by = |want_mal: bool| {
        outcome
            .families
            .iter()
            .filter(|a| (a.label == ReferenceLabel::Malicious) == want_mal)
            .map(|a| f64::from(a.best))
            .fold(0.0, f64::max)
    };
    f.extend([
        f64::from(u8::from(outcome.empty)),
        f64::from(u8::from(outcome.conflict)),
        outcome.families.len() as f64,
        outcome.neighbors.len() as f64,
        top_fam.map_or(-1.0, |t| {
            f64::from(u8::from(t.label == ReferenceLabel::Malicious))
        }),
        top_fam.map_or(-1.0, |t| f64::from(t.best)),
        top_fam.map_or(0.0, |t| t.neighbor_count as f64),
        best_by(true),
        best_by(false),
    ]);

    // Document frequencies of the aligned 7/5/4-grams (4-gram stats reused).
    f.extend(evidence.df_stats(index, Tier::Seven, &k7, true));
    f.extend(evidence.df_stats(index, Tier::Five, &k5, true));
    f.extend(df4);

    // Anchored prefixes/suffixes.
    let mut present = [(0u32, 0u32); N_ANCHOR_KINDS];
    for (kind, ebs, key) in anchor_tokens(query) {
        present[kind] = evidence.anchor_count(ebs, key);
    }
    for (m, b) in present {
        let (m, b) = (f64::from(m), f64::from(b));
        f.extend([evidence.llr(m, b), m.ln_1p(), b.ln_1p()]);
    }

    // Spaced 4-of-5 seeds (reused).
    f.extend(df_seeds);
    let chain = chain_state.map(|_| chain_acc.features());
    (f, chain)
}

/// Computes the store-evidence feature vector for the given [`StoreFeatureSchema`].
#[allow(clippy::too_many_arguments)] // `store_features` arguments plus the schema
pub fn store_features_for<R: ReferenceSource + ?Sized>(
    schema: StoreFeatureSchema,
    evidence: &StoreEvidence,
    index: &ReferenceIndex,
    records: &R,
    query: &Digest,
    outcome: &RetrievalOutcome,
    params: &RetrievalParams,
    c_logit: f64,
) -> Vec<f64> {
    let (mut f, chain) = store_features_inner(
        evidence,
        index,
        records,
        query,
        outcome,
        params,
        c_logit,
        schema == StoreFeatureSchema::V4,
    );
    match schema {
        StoreFeatureSchema::V1 => {}
        StoreFeatureSchema::V2 => f.extend(crate::unpack::unpack_features(query)),
        StoreFeatureSchema::V3 => {
            let (unpack, sequence) = crate::unpack::unpack_and_sequence_features(query);
            f.extend(unpack);
            f.extend(sequence);
        }
        StoreFeatureSchema::V4 => {
            let (unpack, sequence) = crate::unpack::unpack_and_sequence_features(query);
            f.extend(unpack);
            f.extend(sequence);
            f.extend(chain.expect("chain computed for V4"));
        }
    }
    f
}

/// One serialized tree node of `sylence_store_model.json`.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct NodeJson {
    kind: u8,
    feature: u16,
    #[serde(default)]
    threshold: Option<f64>,
    left: u16,
    right: u16,
    #[serde(default)]
    leaf_value: Option<f64>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct StoreModelJson {
    format: String,
    feature_schema: String,
    feature_names: Vec<String>,
    platt_a: f64,
    platt_b: f64,
    trees: Vec<Vec<NodeJson>>,
    #[serde(default)]
    provenance: serde_json::Value,
}

/// The store-evidence meta model: GBDT trees over [`store_feature_names_for`]
/// and a Platt pair.
#[derive(Debug, Clone)]
pub struct StoreModel {
    schema: StoreFeatureSchema,
    trees: Vec<Vec<TreeNode>>,
    /// Platt slope over the raw GBDT margin.
    pub platt_a: f64,
    /// Platt intercept.
    pub platt_b: f64,
}

/// Format tag of `sylence_store_model.json`.
pub const STORE_MODEL_FORMAT: &str = "sylence-store-model-v1";

/// Default file name of the binary store meta model inside a bundle (the
/// manifest names the file the bundle actually uses).
pub const STORE_BIN_FILE: &str = "komainu_av_store.bin";

/// Binary magic header of the `KAVS` v1 store model ([`STORE_BIN_FILE`]).
///
/// `KAVS` v1 is the compact form of the store meta model: no feature names,
/// no provenance, every float stored as its IEEE-754 bit pattern, so a model
/// read from JSON and the same model read from `KAVS` score identically.
///
/// ```text
/// u8[4]  "KAVS"
/// u16    version (1), little-endian
/// u8     feature schema code (1..=4, see `StoreFeatureSchema::from_code`)
/// u8     flags (bit 0: the body is zlib-compressed)
/// body:
///   f64     platt_a
///   f64     platt_b
///   u32     n_trees
///   per tree:
///     u32     n_nodes
///     per node:
///       u8      kind (0 = leaf, 1 = split)
///       leaf:   f64 leaf_value
///       split:  u16 feature, u16 left, u16 right, f64 threshold
/// ```
///
/// Nodes carry only the fields scoring reads; the remaining [`TreeNode`]
/// fields are the canonical sentinels (NaN threshold, `0xFFFF` children for
/// leaves; NaN leaf value for splits).
pub const STORE_BIN_MAGIC: &[u8; 4] = b"KAVS";
/// Binary format version of [`StoreModel`].
pub const STORE_BIN_VERSION: u16 = 1;
const STORE_BIN_FLAG_ZLIB: u8 = 1;
const MAX_STORE_BIN_DECOMPRESSED: u64 = 32 * 1024 * 1024;

impl StoreModel {
    /// Feature schema expected by this model.
    #[must_use]
    pub const fn schema(&self) -> StoreFeatureSchema {
        self.schema
    }

    /// Number of GBDT trees in the model.
    #[must_use]
    pub fn tree_count(&self) -> usize {
        self.trees.len()
    }

    /// Parses a store meta model in either compact binary (`KAVS`) or JSON format.
    ///
    /// # Errors
    ///
    /// [`BundleError`] when the payload is corrupt, unsupported or fails validation.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, BundleError> {
        if bytes.starts_with(STORE_BIN_MAGIC) {
            Self::from_binary_bytes(bytes)
        } else {
            Self::from_json_bytes(bytes)
        }
    }

    /// Parses and validates a compact binary `KAVS` v1 store model (no feature
    /// names or provenance strings, zlib-compressed little-endian trees).
    ///
    /// # Errors
    ///
    /// [`BundleError`] when the header, compression, schema or any tree is invalid.
    pub fn from_binary_bytes(bytes: &[u8]) -> Result<Self, BundleError> {
        if !bytes.starts_with(STORE_BIN_MAGIC) {
            return Err(BundleError::BadMagic);
        }
        if bytes.len() < 8 {
            return Err(BundleError::Truncated("store model header"));
        }
        let version = u16::from_le_bytes([bytes[4], bytes[5]]);
        if version != STORE_BIN_VERSION {
            return Err(BundleError::UnsupportedVersion(u32::from(version)));
        }
        let Some(schema) = StoreFeatureSchema::from_code(bytes[6]) else {
            return Err(BundleError::Integrity(format!(
                "store model binary has unsupported schema code {}",
                bytes[6]
            )));
        };
        let flags = bytes[7];
        if flags & !STORE_BIN_FLAG_ZLIB != 0 {
            return Err(BundleError::Integrity(format!(
                "store model binary has unknown flags {flags:#x}"
            )));
        }
        let decompressed: Vec<u8>;
        let body: &[u8] = if flags & STORE_BIN_FLAG_ZLIB != 0 {
            decompressed = inflate_zlib(&bytes[8..], MAX_STORE_BIN_DECOMPRESSED)?;
            &decompressed
        } else {
            &bytes[8..]
        };

        let mut r = Reader::new(body);
        let platt_a = r.f64("store platt_a")?;
        let platt_b = r.f64("store platt_b")?;
        if !(platt_a.is_finite() && platt_b.is_finite()) {
            return Err(BundleError::Integrity(
                "store model Platt pair is not finite".to_owned(),
            ));
        }
        let n_trees = r.u32("store n_trees")? as usize;
        if n_trees == 0 || n_trees > 10_000 {
            return Err(BundleError::Integrity(format!(
                "store model has {n_trees} trees"
            )));
        }
        let n_features = schema.feature_names().len();
        let mut trees = Vec::with_capacity(n_trees);
        for ti in 0..n_trees {
            let n_nodes = r.u32("store n_nodes")? as usize;
            if n_nodes == 0 || n_nodes > 0xFFFF {
                return Err(BundleError::Integrity(format!(
                    "store model tree {ti} has {n_nodes} nodes"
                )));
            }
            let mut nodes = Vec::with_capacity(n_nodes);
            for _ in 0..n_nodes {
                let kind = r.u8("store node kind")?;
                match kind {
                    0 => {
                        let leaf_value = r.f64("store leaf_value")?;
                        nodes.push(TreeNode {
                            kind: 0,
                            feature: 0,
                            threshold: f64::NAN,
                            left: 0xFFFF,
                            right: 0xFFFF,
                            leaf_value,
                        });
                    }
                    1 => {
                        let feature = r.u16("store feature")?;
                        let left = r.u16("store left")?;
                        let right = r.u16("store right")?;
                        let threshold = r.f64("store threshold")?;
                        nodes.push(TreeNode {
                            kind: 1,
                            feature,
                            threshold,
                            left,
                            right,
                            leaf_value: f64::NAN,
                        });
                    }
                    other => {
                        return Err(BundleError::Integrity(format!(
                            "store model tree {ti} has invalid node kind {other}"
                        )));
                    }
                }
            }
            crate::bundle::validate_tree(ti, &nodes, n_features)?;
            trees.push(nodes);
        }
        r.done()?;
        Ok(Self {
            schema,
            trees,
            platt_a,
            platt_b,
        })
    }

    /// Serializes this model into the compact zlib-compressed `KAVS` v1 binary
    /// format without feature names or provenance metadata.
    ///
    /// # Errors
    ///
    /// Returns [`BundleError::Io`] if zlib compression fails.
    pub fn to_binary_bytes(&self) -> Result<Vec<u8>, BundleError> {
        let mut raw = Vec::new();
        raw.extend_from_slice(&self.platt_a.to_le_bytes());
        raw.extend_from_slice(&self.platt_b.to_le_bytes());
        raw.extend_from_slice(&(self.trees.len() as u32).to_le_bytes());
        for nodes in &self.trees {
            raw.extend_from_slice(&(nodes.len() as u32).to_le_bytes());
            for node in nodes {
                raw.push(node.kind);
                if node.is_leaf() {
                    raw.extend_from_slice(&node.leaf_value.to_le_bytes());
                } else {
                    raw.extend_from_slice(&node.feature.to_le_bytes());
                    raw.extend_from_slice(&node.left.to_le_bytes());
                    raw.extend_from_slice(&node.right.to_le_bytes());
                    raw.extend_from_slice(&node.threshold.to_le_bytes());
                }
            }
        }
        let mut out = Vec::with_capacity(8 + raw.len() / 2);
        out.extend_from_slice(STORE_BIN_MAGIC);
        out.extend_from_slice(&STORE_BIN_VERSION.to_le_bytes());
        out.push(self.schema.to_code());
        out.push(STORE_BIN_FLAG_ZLIB);
        let mut enc = ZlibEncoder::new(out, Compression::best());
        enc.write_all(&raw)?;
        Ok(enc.finish()?)
    }

    /// Parses and validates `sylence_store_model.json`.
    ///
    /// # Errors
    ///
    /// [`BundleError::Integrity`] when the format, the feature schema or
    /// names, or any tree is invalid.
    pub fn from_json_bytes(bytes: &[u8]) -> Result<Self, BundleError> {
        let raw: StoreModelJson = serde_json::from_slice(bytes)
            .map_err(|e| BundleError::Integrity(format!("store model: {e}")))?;
        if raw.format != STORE_MODEL_FORMAT {
            return Err(BundleError::Integrity(format!(
                "store model format {:?}, expected {STORE_MODEL_FORMAT}",
                raw.format
            )));
        }
        let Some(schema) = StoreFeatureSchema::from_tag(&raw.feature_schema) else {
            return Err(BundleError::Integrity(format!(
                "store model feature schema {:?} is unsupported (expected {STORE_FEATURE_SCHEMA}, {STORE_FEATURE_SCHEMA_V2} or {STORE_FEATURE_SCHEMA_V3})",
                raw.feature_schema
            )));
        };
        if raw.feature_names != schema.feature_names() {
            return Err(BundleError::Integrity(format!(
                "store model feature names do not match {}",
                schema.as_str()
            )));
        }
        if !(raw.platt_a.is_finite() && raw.platt_b.is_finite()) {
            return Err(BundleError::Integrity(
                "store model Platt pair is not finite".to_owned(),
            ));
        }
        if raw.trees.is_empty() || raw.trees.len() > 10_000 {
            return Err(BundleError::Integrity(format!(
                "store model has {} trees",
                raw.trees.len()
            )));
        }
        let n_features = raw.feature_names.len();
        let mut trees = Vec::with_capacity(raw.trees.len());
        for (ti, tree) in raw.trees.into_iter().enumerate() {
            if tree.is_empty() || tree.len() > 0xFFFF {
                return Err(BundleError::Integrity(format!(
                    "store model tree {ti} has {} nodes",
                    tree.len()
                )));
            }
            let nodes: Vec<TreeNode> = tree
                .into_iter()
                .map(|n| TreeNode {
                    kind: n.kind,
                    feature: n.feature,
                    threshold: n.threshold.unwrap_or(f64::NAN),
                    left: n.left,
                    right: n.right,
                    leaf_value: n.leaf_value.unwrap_or(f64::NAN),
                })
                .collect();
            crate::bundle::validate_tree(ti, &nodes, n_features)?;
            trees.push(nodes);
        }
        let _ = raw.provenance;
        Ok(Self {
            schema,
            trees,
            platt_a: raw.platt_a,
            platt_b: raw.platt_b,
        })
    }

    /// Raw GBDT margin (sum of leaf values, `feature <= threshold → left`).
    pub fn margin(&self, features: &[f64]) -> f64 {
        self.trees
            .iter()
            .map(|nodes| {
                let mut idx = 0usize;
                loop {
                    let node = &nodes[idx];
                    if node.is_leaf() {
                        break node.leaf_value;
                    }
                    let x = features
                        .get(usize::from(node.feature))
                        .copied()
                        .unwrap_or(f64::NAN);
                    // NaN never occurs in the schema; route it right like a
                    // failed comparison, deterministically.
                    idx = if x <= node.threshold {
                        usize::from(node.left)
                    } else {
                        usize::from(node.right)
                    };
                }
            })
            .sum()
    }

    /// Platt-calibrated probability of the feature vector.
    pub fn probability(&self, features: &[f64]) -> f64 {
        let z = self.platt_a * self.margin(features) + self.platt_b;
        1.0 / (1.0 + (-z).exp())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use komainu_av_core::Score;

    fn rec(id: &str, digest: &str, label: ReferenceLabel, fam: &str) -> ReferenceRecord {
        ReferenceRecord {
            reference_id: id.to_owned(),
            ssdeep_digest: digest.parse().expect("digest"),
            label,
            family_or_project: fam.to_owned(),
            label_confidence: Score::new(1.0).expect("valid"),
            source_manifest: "t".to_owned(),
            available_at: 0,
            revoked_at: None,
        }
    }

    const D1: &str = "1536:zzyPTO6LG1YVOklShzbJBl6SHo6AxjLuLr:zaTRTOkgzbBpHBAVu/";
    const D2: &str = "1536:ouyPTO6LG1YVOklShzbJBl6SHo6AxjLuLr:ohTRTOkgzbBpHBAVu/";

    #[test]
    fn names_and_vector_have_the_same_length() {
        let records = vec![
            rec("a", D1, ReferenceLabel::Malicious, "fa"),
            rec("b", D2, ReferenceLabel::Benign, "pb"),
        ];
        let index = ReferenceIndex::build(&records);
        let evidence = StoreEvidence::build(&records);
        let q: Digest = D1.parse().expect("d");
        let params = RetrievalParams::default();
        let outcome = crate::index::retrieve(&index, &q, &records, &params);
        let f = store_features(&evidence, &index, &records, &q, &outcome, &params, 0.25);
        let names = store_feature_names();
        assert_eq!(f.len(), names.len());
        assert_eq!(names.len(), 158);
        assert!(f.iter().all(|x| x.is_finite()));
        assert_eq!(f[0], 0.25);
        let unique: HashSet<&String> = names.iter().collect();
        assert_eq!(unique.len(), names.len(), "feature names are unique");
        // The query shares its 7-grams with one malicious and one benign
        // reference: hit fraction 1, neither malicious- nor benign-only.
        let at = |n: &str| f[names.iter().position(|x| x == n).expect(n)];
        assert!(at("nb7_hit") > 0.0);
        assert_eq!(at("knn_fc_max_mal"), 100.0);
        assert_eq!(at("dg_c1_P1_m"), 1f64.ln_1p());
    }

    #[test]
    fn model_json_round_trip_and_rejections() {
        let names = store_feature_names();
        let model = serde_json::json!({
            "format": STORE_MODEL_FORMAT,
            "feature_schema": STORE_FEATURE_SCHEMA,
            "feature_names": names,
            "platt_a": 1.0, "platt_b": 0.0,
            "trees": [[
                {"kind": 1, "feature": 0, "threshold": 0.5, "left": 1, "right": 2},
                {"kind": 0, "feature": 0, "left": 65535, "right": 65535, "leaf_value": -2.0},
                {"kind": 0, "feature": 0, "left": 65535, "right": 65535, "leaf_value": 3.0}
            ]],
        });
        let m = StoreModel::from_json_bytes(model.to_string().as_bytes()).expect("valid");
        let mut f = vec![0.0; names.len()];
        assert_eq!(m.margin(&f), -2.0);
        f[0] = 1.0;
        assert_eq!(m.margin(&f), 3.0);
        assert!((m.probability(&f) - 1.0 / (1.0 + (-3f64).exp())).abs() < 1e-12);

        let mut bad = model.clone();
        bad["feature_names"][3] = serde_json::json!("other");
        assert!(StoreModel::from_json_bytes(bad.to_string().as_bytes()).is_err());
        let mut bad = model.clone();
        bad["trees"][0][0]["feature"] = serde_json::json!(9999);
        assert!(StoreModel::from_json_bytes(bad.to_string().as_bytes()).is_err());
        let mut bad = model;
        bad["format"] = serde_json::json!("x");
        assert!(StoreModel::from_json_bytes(bad.to_string().as_bytes()).is_err());
    }

    #[test]
    fn v2_schema_vector_and_model_round_trip() {
        let records = vec![
            rec("a", D1, ReferenceLabel::Malicious, "fa"),
            rec("b", D2, ReferenceLabel::Benign, "pb"),
        ];
        let index = ReferenceIndex::build(&records);
        let evidence = StoreEvidence::build(&records);
        let q: Digest = D1.parse().expect("d");
        let params = RetrievalParams::default();
        let outcome = crate::index::retrieve(&index, &q, &records, &params);
        let f = store_features_for(
            StoreFeatureSchema::V2,
            &evidence,
            &index,
            &records,
            &q,
            &outcome,
            &params,
            0.25,
        );
        let names = store_feature_names_for(StoreFeatureSchema::V2);
        assert_eq!(names.len(), 211);
        assert_eq!(f.len(), 211);
        assert!(f.iter().all(|x| x.is_finite()));
        let unique: HashSet<&String> = names.iter().collect();
        assert_eq!(unique.len(), names.len(), "v2 feature names are unique");

        let model = serde_json::json!({
            "format": STORE_MODEL_FORMAT,
            "feature_schema": STORE_FEATURE_SCHEMA_V2,
            "feature_names": names,
            "platt_a": 1.0, "platt_b": 0.0,
            "trees": [[
                {"kind": 1, "feature": 158, "threshold": 0.5, "left": 1, "right": 2},
                {"kind": 0, "feature": 0, "left": 65535, "right": 65535, "leaf_value": -1.0},
                {"kind": 0, "feature": 0, "left": 65535, "right": 65535, "leaf_value": 2.0}
            ]],
        });
        let m = StoreModel::from_json_bytes(model.to_string().as_bytes()).expect("v2 valid");
        assert_eq!(m.schema(), StoreFeatureSchema::V2);
        assert!(m.margin(&f).is_finite());
    }

    #[test]
    fn v3_schema_extends_v2_with_sequence_features() {
        let records = vec![
            rec("a", D1, ReferenceLabel::Malicious, "fa"),
            rec("b", D2, ReferenceLabel::Benign, "pb"),
        ];
        let index = ReferenceIndex::build(&records);
        let evidence = StoreEvidence::build(&records);
        let q: Digest = D1.parse().expect("d");
        let params = RetrievalParams::default();
        let outcome = crate::index::retrieve(&index, &q, &records, &params);
        let features = |schema| {
            store_features_for(
                schema, &evidence, &index, &records, &q, &outcome, &params, 0.25,
            )
        };
        let f2 = features(StoreFeatureSchema::V2);
        let f3 = features(StoreFeatureSchema::V3);
        let names = store_feature_names_for(StoreFeatureSchema::V3);
        assert_eq!(names.len(), 315);
        assert_eq!(f3.len(), 315);
        assert_eq!(f3[..211], f2[..]);
        assert_eq!(f3[211..], crate::unpack::sequence_features(&q)[..]);
        assert_eq!(
            names[..211],
            store_feature_names_for(StoreFeatureSchema::V2)[..]
        );
        let unique: HashSet<&String> = names.iter().collect();
        assert_eq!(unique.len(), names.len(), "v3 feature names are unique");
        assert_eq!(
            StoreFeatureSchema::from_tag(STORE_FEATURE_SCHEMA_V3),
            Some(StoreFeatureSchema::V3)
        );

        let model = |schema: &str, names: &[String]| {
            serde_json::json!({
                "format": STORE_MODEL_FORMAT,
                "feature_schema": schema,
                "feature_names": names,
                "platt_a": 1.0, "platt_b": 0.0,
                "trees": [[
                    {"kind": 1, "feature": 300, "threshold": 0.5, "left": 1, "right": 2},
                    {"kind": 0, "feature": 0, "left": 65535, "right": 65535, "leaf_value": -1.0},
                    {"kind": 0, "feature": 0, "left": 65535, "right": 65535, "leaf_value": 2.0}
                ]],
            })
            .to_string()
        };
        let m = StoreModel::from_json_bytes(model(STORE_FEATURE_SCHEMA_V3, &names).as_bytes())
            .expect("v3 valid");
        assert_eq!(m.schema(), StoreFeatureSchema::V3);
        assert!(m.margin(&f3).is_finite());
        // A v3 tag with v2 names (or the reverse) is rejected.
        let v2_names = store_feature_names_for(StoreFeatureSchema::V2);
        assert!(
            StoreModel::from_json_bytes(model(STORE_FEATURE_SCHEMA_V3, &v2_names).as_bytes())
                .is_err()
        );
        assert!(
            StoreModel::from_json_bytes(model(STORE_FEATURE_SCHEMA_V2, &names).as_bytes()).is_err()
        );
    }

    #[test]
    fn v4_schema_extends_v3_with_floored_chain_features() {
        let q_str = "96:AbCdEfGhIjKlMnOpQrStUvWxYz012345:AbCdEfGhIjKlMnOp";
        let m_str = "96:AbCdExGhIjKlYnOpQrZStUvW1Yz019345:AbCdExGhIjKlYn9p";
        let b_str = "96:9876543210zyxwvutsrqponmlkjihgfe:9876543210zyxwvu";
        let records = vec![
            rec("m", m_str, ReferenceLabel::Malicious, "fm"),
            rec("b", b_str, ReferenceLabel::Benign, "pb"),
        ];
        let index = ReferenceIndex::build(&records);
        let evidence = StoreEvidence::build(&records);
        let q: Digest = q_str.parse().expect("q");
        let params = RetrievalParams::default();
        let outcome = crate::index::retrieve(&index, &q, &records, &params);
        let features = |schema| {
            store_features_for(
                schema, &evidence, &index, &records, &q, &outcome, &params, 0.25,
            )
        };
        let f3 = features(StoreFeatureSchema::V3);
        let f4 = features(StoreFeatureSchema::V4);
        let names = store_feature_names_for(StoreFeatureSchema::V4);
        assert_eq!(names.len(), 321);
        assert_eq!(f4.len(), 321);
        assert_eq!(f4[..315], f3[..]);
        assert_eq!(
            names[..315],
            store_feature_names_for(StoreFeatureSchema::V3)[..]
        );
        // Zero 7-gram overlap (fuzzy_compare == 0), yet strong 2D chain signal.
        assert_eq!(f4[9], 0.0, "knn_fc_max_mal must be 0");
        assert!(
            f4[315] > 60.0,
            "chain_priv_ex54 expected > 60, got {}",
            f4[315]
        );
        assert!(
            f4[316] > 60.0,
            "chain_priv_a2_ex48 expected > 60, got {}",
            f4[316]
        );
        assert!(
            f4[317] > 60.0,
            "chain_priv_a3_ex42 expected > 60, got {}",
            f4[317]
        );
        assert!(
            f4[318] > 60.0,
            "chain_marg_ex36 expected > 60, got {}",
            f4[318]
        );
        assert_eq!(f4[319], 0.0, "chain_ben_max expected 0");
        assert!(f4[320] >= 2.0, "chain_priv_anc_ge2 expected >= 2");

        let unique: HashSet<&String> = names.iter().collect();
        assert_eq!(unique.len(), names.len(), "v4 feature names are unique");
        assert_eq!(
            StoreFeatureSchema::from_tag(STORE_FEATURE_SCHEMA_V4),
            Some(StoreFeatureSchema::V4)
        );

        let model = |schema: &str, names: &[String]| {
            serde_json::json!({
                "format": STORE_MODEL_FORMAT,
                "feature_schema": schema,
                "feature_names": names,
                "platt_a": 1.0, "platt_b": 0.0,
                "trees": [[
                    {"kind": 1, "feature": 315, "threshold": 6.0, "left": 1, "right": 2},
                    {"kind": 0, "feature": 0, "left": 65535, "right": 65535, "leaf_value": -1.0},
                    {"kind": 0, "feature": 0, "left": 65535, "right": 65535, "leaf_value": 2.0}
                ]],
            })
            .to_string()
        };
        let m = StoreModel::from_json_bytes(model(STORE_FEATURE_SCHEMA_V4, &names).as_bytes())
            .expect("v4 valid");
        assert_eq!(m.schema(), StoreFeatureSchema::V4);
        assert!(m.margin(&f4).is_finite());
        let v3_names = store_feature_names_for(StoreFeatureSchema::V3);
        assert!(
            StoreModel::from_json_bytes(model(STORE_FEATURE_SCHEMA_V4, &v3_names).as_bytes())
                .is_err()
        );
        assert!(
            StoreModel::from_json_bytes(model(STORE_FEATURE_SCHEMA_V3, &names).as_bytes()).is_err()
        );
    }

    fn zlib(raw: &[u8]) -> Vec<u8> {
        let mut enc = ZlibEncoder::new(Vec::new(), Compression::default());
        enc.write_all(raw).expect("write");
        enc.finish().expect("finish")
    }

    /// A model whose numbers are hard to round-trip: the smallest subnormal,
    /// the largest finite value, negative zero, a value with a long decimal
    /// expansion and a LightGBM-style float32 threshold. `extra` is spliced
    /// into the first node of the first tree.
    fn awkward_model_json(extra: &str) -> String {
        let names = store_feature_names_for(StoreFeatureSchema::V4);
        format!(
            concat!(
                r#"{{"format":"{0}","feature_schema":"{1}","feature_names":{2},"#,
                r#""platt_a":0.30000000000000004,"platt_b":-1e-300,"#,
                r#""provenance":{{"note":"dropped by the binary form"}},"trees":[["#,
                r#"{{"kind":1,"feature":320,"threshold":1.0000000180025095e-35,"left":1,"right":2{3}}},"#,
                r#"{{"kind":0,"feature":0,"left":65535,"right":65535,"leaf_value":5e-324}},"#,
                r#"{{"kind":1,"feature":7,"threshold":-0.0,"left":3,"right":4}},"#,
                r#"{{"kind":0,"feature":0,"left":65535,"right":65535,"leaf_value":-0.0}},"#,
                r#"{{"kind":0,"feature":0,"left":65535,"right":65535,"leaf_value":1.7976931348623157e308}}],["#,
                r#"{{"kind":0,"feature":0,"left":65535,"right":65535,"leaf_value":0.1234567890123456789}}]]}}"#
            ),
            STORE_MODEL_FORMAT,
            STORE_FEATURE_SCHEMA_V4,
            serde_json::to_string(&names).expect("names encode"),
            extra
        )
    }

    fn pseudo_random_features(rounds: usize) -> Vec<Vec<f64>> {
        let mut state = 0x9E37_79B9_7F4A_7C15u64;
        (0..rounds)
            .map(|round| {
                (0..321)
                    .map(|i| {
                        state ^= state << 13;
                        state ^= state >> 7;
                        state ^= state << 17;
                        (state >> 11) as f64 / (1u64 << 53) as f64 * 20.0 - 10.0
                            + (round * 7 + i) as f64 * 1e-3
                    })
                    .collect()
            })
            .collect()
    }

    #[test]
    fn binary_store_model_is_bit_exact_with_json() {
        let json = awkward_model_json("");
        let from_json = StoreModel::from_bytes(json.as_bytes()).expect("JSON parses");
        let bin = from_json.to_binary_bytes().expect("serializes");
        assert_eq!(&bin[..4], STORE_BIN_MAGIC);
        assert_eq!(u16::from_le_bytes([bin[4], bin[5]]), STORE_BIN_VERSION);
        assert_eq!(bin[6], StoreFeatureSchema::V4.to_code());
        assert_eq!(bin[7], 1, "the zlib flag");
        assert!(bin.len() < json.len() / 10, "compact form");
        // 16 bytes Platt pair + 4 bytes tree count, then per tree 4 bytes and
        // 9 bytes per leaf / 15 bytes per split: nothing else fits in the
        // body, so no feature name or provenance string can be in it.
        let body = inflate_zlib(&bin[8..], 1 << 20).expect("body inflates");
        assert_eq!(body.len(), 16 + 4 + (4 + 2 * 15 + 3 * 9) + (4 + 9));

        let from_bin = StoreModel::from_bytes(&bin).expect("binary parses");
        assert_eq!(from_bin.schema(), from_json.schema());
        assert_eq!(from_bin.tree_count(), from_json.tree_count());
        assert_eq!(from_bin.platt_a.to_bits(), from_json.platt_a.to_bits());
        assert_eq!(from_bin.platt_b.to_bits(), from_json.platt_b.to_bits());
        for (json_tree, bin_tree) in from_json.trees.iter().zip(&from_bin.trees) {
            assert_eq!(json_tree.len(), bin_tree.len());
            for (j, b) in json_tree.iter().zip(bin_tree) {
                assert_eq!(
                    (j.kind, j.feature, j.left, j.right),
                    (b.kind, b.feature, b.left, b.right)
                );
                assert_eq!(j.threshold.to_bits(), b.threshold.to_bits(), "threshold");
                assert_eq!(j.leaf_value.to_bits(), b.leaf_value.to_bits(), "leaf value");
            }
        }
        // Reloading and serializing again reproduces the file byte for byte.
        assert_eq!(from_bin.to_binary_bytes().expect("serializes"), bin);

        for (round, f) in pseudo_random_features(512).into_iter().enumerate() {
            assert_eq!(
                from_bin.margin(&f).to_bits(),
                from_json.margin(&f).to_bits(),
                "margin in round {round}"
            );
            assert_eq!(
                from_bin.probability(&f).to_bits(),
                from_json.probability(&f).to_bits(),
                "probability in round {round}"
            );
        }
    }

    #[test]
    fn binary_store_model_canonicalizes_unused_node_fields() {
        // `validate_tree` does not pin the fields a node never reads, so JSON
        // may carry stray values on them. KAVS stores the canonical form
        // instead; scoring is unchanged.
        let from_json =
            StoreModel::from_bytes(awkward_model_json(r#","leaf_value":9.5"#).as_bytes())
                .expect("JSON parses");
        assert_eq!(from_json.trees[0][0].leaf_value, 9.5, "stray value loaded");
        let bin = from_json.to_binary_bytes().expect("serializes");
        let from_bin = StoreModel::from_bytes(&bin).expect("binary parses");
        assert!(from_bin.trees[0][0].leaf_value.is_nan(), "canonical split");
        for f in pseudo_random_features(64) {
            assert_eq!(
                from_bin.probability(&f).to_bits(),
                from_json.probability(&f).to_bits()
            );
        }
    }

    #[test]
    fn binary_store_model_rejects_corrupt_input() {
        let from_json = StoreModel::from_bytes(awkward_model_json("").as_bytes()).expect("JSON");
        let bin = from_json.to_binary_bytes().expect("serializes");

        let mut bad = bin.clone();
        bad[0] = b'X';
        assert!(matches!(
            StoreModel::from_binary_bytes(&bad),
            Err(BundleError::BadMagic)
        ));
        assert!(matches!(
            StoreModel::from_binary_bytes(&bin[..7]),
            Err(BundleError::Truncated("store model header"))
        ));
        let mut bad = bin.clone();
        bad[4] = 2;
        assert!(matches!(
            StoreModel::from_binary_bytes(&bad),
            Err(BundleError::UnsupportedVersion(2))
        ));
        for code in [0u8, 5, 255] {
            let mut bad = bin.clone();
            bad[6] = code;
            assert!(matches!(
                StoreModel::from_binary_bytes(&bad),
                Err(BundleError::Integrity(ref m)) if m.contains("schema code")
            ));
        }
        let mut bad = bin.clone();
        bad[7] = 0x02;
        assert!(matches!(
            StoreModel::from_binary_bytes(&bad),
            Err(BundleError::Integrity(ref m)) if m.contains("unknown flags")
        ));
        let mut bad = bin.clone();
        bad[7] = 0;
        assert!(
            StoreModel::from_binary_bytes(&bad).is_err(),
            "a zlib body claimed as raw must not parse"
        );

        let mut trailing = bin.clone();
        trailing.push(0);
        assert!(matches!(
            StoreModel::from_binary_bytes(&trailing),
            Err(BundleError::TrailingBytes(1))
        ));
        assert!(matches!(
            StoreModel::from_binary_bytes(&bin[..bin.len() - 1]),
            Err(BundleError::NotZlib)
        ));
        let mut corrupt = bin.clone();
        let mid = corrupt.len() / 2;
        corrupt[mid] ^= 0xFF;
        assert!(
            StoreModel::from_binary_bytes(&corrupt).is_err(),
            "a damaged stream must not parse"
        );

        // Body-level damage, packed behind a valid header.
        let leaf = |value: f64| {
            let mut node = vec![0u8];
            node.extend_from_slice(&value.to_le_bytes());
            node
        };
        let split = |feature: u16, left: u16, right: u16, threshold: f64| {
            let mut node = vec![1u8];
            node.extend_from_slice(&feature.to_le_bytes());
            node.extend_from_slice(&left.to_le_bytes());
            node.extend_from_slice(&right.to_le_bytes());
            node.extend_from_slice(&threshold.to_le_bytes());
            node
        };
        let tree = |nodes: &[Vec<u8>]| {
            let mut out = (nodes.len() as u32).to_le_bytes().to_vec();
            for node in nodes {
                out.extend_from_slice(node);
            }
            out
        };
        let body = |platt: [f64; 2], trees: &[Vec<u8>]| {
            let mut out = platt[0].to_le_bytes().to_vec();
            out.extend_from_slice(&platt[1].to_le_bytes());
            out.extend_from_slice(&(trees.len() as u32).to_le_bytes());
            for t in trees {
                out.extend_from_slice(t);
            }
            out
        };
        let packed = |body: &[u8]| {
            let mut out = Vec::new();
            out.extend_from_slice(STORE_BIN_MAGIC);
            out.extend_from_slice(&STORE_BIN_VERSION.to_le_bytes());
            out.push(StoreFeatureSchema::V1.to_code());
            out.push(1);
            out.extend(zlib(body));
            out
        };
        let valid = || {
            body(
                [1.0, 0.0],
                &[tree(&[split(3, 1, 2, 0.5), leaf(-1.0), leaf(2.0)])],
            )
        };
        assert!(StoreModel::from_binary_bytes(&packed(&valid())).is_ok());

        let rejects =
            |body: Vec<u8>, needle: &str| match StoreModel::from_binary_bytes(&packed(&body)) {
                Err(BundleError::Integrity(m)) => {
                    assert!(m.contains(needle), "{m:?} lacks {needle:?}")
                }
                Err(BundleError::Truncated(what)) => assert_eq!(needle, "truncated", "{what}"),
                other => panic!("expected a rejection containing {needle:?}, got {other:?}"),
            };
        rejects(body([f64::NAN, 0.0], &[valid()]), "finite");
        rejects(body([1.0, 0.0], &[]), "trees");
        rejects(body([1.0, 0.0], &[tree(&[])]), "nodes");
        rejects(body([1.0, 0.0], &[tree(&[vec![1, 3, 0]])]), "truncated");
        rejects(body([1.0, 0.0], &[tree(&[vec![2, 0, 0, 0]])]), "kind");
        rejects(
            body([1.0, 0.0], &[tree(&[split(158, 1, 1, 0.5), leaf(1.0)])]),
            "out of bounds",
        );
        rejects(
            body([1.0, 0.0], &[tree(&[split(0, 5, 1, 0.5), leaf(1.0)])]),
            "out of bounds",
        );
        rejects(
            body(
                [1.0, 0.0],
                &[tree(&[split(0, 1, 1, 0.5), split(0, 0, 0, 0.5)])],
            ),
            "cycle",
        );
        rejects(
            body([1.0, 0.0], &[tree(&[split(0, 1, 1, f64::NAN), leaf(1.0)])]),
            "non-finite threshold",
        );
        rejects(
            body(
                [1.0, 0.0],
                &[tree(&[split(0, 1, 1, 0.5), leaf(f64::INFINITY)])],
            ),
            "non-finite leaf",
        );
        let mut trailing = valid();
        trailing.push(0);
        assert!(matches!(
            StoreModel::from_binary_bytes(&packed(&trailing)),
            Err(BundleError::TrailingBytes(1))
        ));
    }
}
