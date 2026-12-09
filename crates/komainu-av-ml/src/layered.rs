//! Layered reference store: a memory-mapped index base of an older store
//! epoch ([`crate::index_file`]) plus an in-memory delta built from the
//! store history since that epoch.
//!
//! The delta is what changes between base rebuilds (hourly imports,
//! revocations): appended references, replaced base slots (re-import with
//! new content) and revoked base slots. Building it costs time and memory
//! proportional to the changes, not to the store.
//!
//! **Exactness.** The layered index, records and store evidence answer
//! every query exactly like [`ReferenceIndex::build`] and
//! [`StoreEvidence::build`] over `ReferenceStore::snapshot` of the same
//! epoch (`tests/layered_parity.rs`): positions keep the first-seen order,
//! masked base slots disappear from every posting list, IDF uses the live
//! count and the spaced-seed cap is applied to merged lists. One documented
//! difference: a spaced seed that the base dropped for exceeding the cap
//! stays dropped until the next base rebuild, even if revocations bring
//! its document frequency back under the cap.

use std::borrow::Cow;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use komainu_av_core::ReferenceLabel;
use komainu_av_digest::Digest;
use komainu_av_store::{ChangeSet, ReferenceRecord};
use sha2::{Digest as _, Sha256};

use crate::index::{
    build_tables, IndexLayer, ReferenceIndex, ReferenceRef, ReferenceSource, RetrievalParams,
};
use crate::index_file::BaseIndex;
use crate::store_model::{anchor_tokens, prior_odds, EvidenceLayer, StoreEvidence};

/// References of a layered store, by index position.
#[derive(Debug)]
pub struct LayeredRecords {
    base: Arc<BaseIndex>,
    base_slots: u32,
    overrides: HashMap<u32, ReferenceRecord>,
    revoked: HashSet<u32>,
    appended: Vec<Option<ReferenceRecord>>,
    live: usize,
}

impl LayeredRecords {
    /// Live references.
    pub fn live_count(&self) -> usize {
        self.live
    }

    /// References held in memory (replaced base slots and appended ones).
    pub fn delta_len(&self) -> usize {
        self.overrides.len() + self.appended.len()
    }
}

fn owned_ref(r: &ReferenceRecord) -> ReferenceRef<'_> {
    ReferenceRef {
        reference_id: &r.reference_id,
        digest: Cow::Borrowed(&r.ssdeep_digest),
        label: r.label,
        family_or_project: &r.family_or_project,
    }
}

impl ReferenceSource for LayeredRecords {
    fn slot_count(&self) -> usize {
        self.base_slots as usize + self.appended.len()
    }

    fn reference(&self, position: usize) -> Option<ReferenceRef<'_>> {
        let pos = u32::try_from(position).ok()?;
        if pos < self.base_slots {
            if let Some(r) = self.overrides.get(&pos) {
                return Some(owned_ref(r));
            }
            if self.revoked.contains(&pos) || !self.base.slot_live(pos) {
                return None;
            }
            let family = self.base.family_name(self.base.slot_family_id(pos))?;
            return Some(ReferenceRef {
                reference_id: self.base.reference_id(pos)?,
                digest: Cow::Owned(self.base.digest(pos)?),
                label: self.base.slot_label(pos)?,
                family_or_project: family,
            });
        }
        self.appended
            .get((pos - self.base_slots) as usize)?
            .as_ref()
            .map(owned_ref)
    }
}

/// Index, records and (optionally) store evidence of one store epoch over
/// a mapped base.
#[derive(Debug)]
pub struct LayeredSnapshot {
    /// Store epoch of the snapshot.
    pub epoch: u64,
    /// The mapped base.
    pub base: Arc<BaseIndex>,
    /// References by position.
    pub records: LayeredRecords,
    /// Layer A index.
    pub index: ReferenceIndex,
    /// Store evidence, when requested.
    pub evidence: Option<StoreEvidence>,
    /// Content digest of the snapshot (see [`layered_model_digest`]).
    pub model_digest: String,
}

impl std::fmt::Debug for ReferenceIndex {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ReferenceIndex")
            .field("layered", &self.is_layered())
            .field("references", &self.reference_count())
            .finish_non_exhaustive()
    }
}

/// Error building a layered snapshot.
#[derive(Debug, thiserror::Error)]
pub enum LayeredError {
    /// The change set does not start at the base epoch.
    #[error("change set starts at epoch {changes}, the base is epoch {base}")]
    EpochMismatch {
        /// Base epoch.
        base: u64,
        /// First epoch of the change set (exclusive).
        changes: u64,
    },
}

impl LayeredSnapshot {
    /// Applies `changes` (history after the base epoch) to `base`.
    ///
    /// # Errors
    ///
    /// [`LayeredError::EpochMismatch`] when `changes` does not start at the
    /// base epoch.
    pub fn build(
        base: Arc<BaseIndex>,
        changes: &ChangeSet,
        params: &RetrievalParams,
        with_evidence: bool,
    ) -> Result<Self, LayeredError> {
        let header = *base.header();
        if changes.from_epoch != header.epoch {
            return Err(LayeredError::EpochMismatch {
                base: header.epoch,
                changes: changes.from_epoch,
            });
        }
        let base_slots = base.slot_count();

        // Replay the history in sequence order (same rules as the store's
        // first-seen snapshot order).
        let mut overrides: HashMap<u32, ReferenceRecord> = HashMap::new();
        let mut revoked: HashSet<u32> = HashSet::new();
        let mut appended: Vec<Option<ReferenceRecord>> = Vec::new();
        let mut appended_pos: HashMap<String, usize> = HashMap::new();
        for (id, change) in &changes.changes {
            if let Some(slot) = base.slot_of(id) {
                match change {
                    // A re-import with the content the base already holds
                    // (a full manifest imported again) changes nothing the
                    // retrieval or the evidence reads: no override.
                    Some(r) if same_as_base(&base, slot, r) => {
                        revoked.remove(&slot);
                        overrides.remove(&slot);
                    }
                    Some(r) => {
                        revoked.remove(&slot);
                        overrides.insert(slot, r.clone());
                    }
                    None => {
                        overrides.remove(&slot);
                        revoked.insert(slot);
                    }
                }
            } else if let Some(&i) = appended_pos.get(id) {
                appended[i] = change.clone();
            } else if let Some(r) = change {
                appended_pos.insert(id.clone(), appended.len());
                appended.push(Some(r.clone()));
            }
        }

        // Live and malicious counts.
        let is_mal = |r: &ReferenceRecord| r.label == ReferenceLabel::Malicious;
        let base_mal = |s: u32| base.slot_label(s) == Some(ReferenceLabel::Malicious);
        let mut live = header.live_count as i64;
        let mut n_mal = header.n_malicious as i64;
        for &s in &revoked {
            if base.slot_live(s) {
                live -= 1;
                n_mal -= i64::from(base_mal(s));
            }
        }
        for (&s, r) in &overrides {
            if base.slot_live(s) {
                n_mal -= i64::from(base_mal(s));
            } else {
                live += 1;
            }
            n_mal += i64::from(is_mal(r));
        }
        for r in appended.iter().flatten() {
            live += 1;
            n_mal += i64::from(is_mal(r));
        }
        let live = live.max(0) as usize;

        // Masked base slots: revoked or replaced.
        let mut masked = vec![0u64; (base_slots as usize).div_ceil(64)];
        for &s in revoked.iter().chain(overrides.keys()) {
            masked[s as usize / 64] |= 1u64 << (s % 64);
        }
        let any_masked = !revoked.is_empty() || !overrides.is_empty();

        // Family ids consistent with the base vocabulary.
        let mut new_families: HashMap<String, u32> = HashMap::new();
        let mut family_id = |name: &str| -> u32 {
            if let Some(id) = base.family_id_of(name) {
                return id;
            }
            let next = base.family_count() + new_families.len() as u32;
            *new_families.entry(name.to_owned()).or_insert(next)
        };
        let override_family: HashMap<u32, u32> = overrides
            .iter()
            .map(|(&s, r)| (s, family_id(&r.family_or_project)))
            .collect();
        let appended_family: Vec<u32> = appended
            .iter()
            .map(|r| r.as_ref().map_or(0, |r| family_id(&r.family_or_project)))
            .collect();

        // Delta posting tables (no spaced-seed cap here: the merged list is
        // capped at lookup time).
        let mut items: Vec<(u32, &Digest)> = overrides
            .iter()
            .map(|(&s, r)| (s, &r.ssdeep_digest))
            .collect();
        items.extend(appended.iter().enumerate().filter_map(|(i, r)| {
            r.as_ref()
                .map(|r| (base_slots + i as u32, &r.ssdeep_digest))
        }));
        let tables = build_tables(&items, None);
        let gapped_max_df = header.gapped_max_df as usize;
        let index = ReferenceIndex::layered(
            tables,
            appended_family,
            IndexLayer {
                base: Arc::clone(&base),
                masked,
                any_masked,
                override_family,
                base_slots,
                gapped_max_df,
            },
            live,
        );

        let evidence = with_evidence.then(|| {
            let mut adjust: HashMap<(u64, u64), (i64, i64)> = HashMap::new();
            let mut add = |digest: &Digest, mal: bool, sign: i64| {
                let mut seen = HashSet::new();
                for (_, ebs, key) in anchor_tokens(digest) {
                    if seen.insert((ebs, key)) {
                        let e = adjust.entry((ebs, key)).or_insert((0, 0));
                        if mal {
                            e.0 += sign;
                        } else {
                            e.1 += sign;
                        }
                    }
                }
            };
            for &s in revoked.iter().chain(overrides.keys()) {
                if base.slot_live(s) {
                    if let Some(d) = base.digest(s) {
                        add(&d, base_mal(s), -1);
                    }
                }
            }
            for r in overrides.values().chain(appended.iter().flatten()) {
                add(&r.ssdeep_digest, is_mal(r), 1);
            }
            adjust.retain(|_, v| *v != (0, 0));
            let mut malicious_bits = vec![0u64; (base_slots as usize).div_ceil(64)];
            for s in 0..base_slots {
                let mal = match overrides.get(&s) {
                    Some(r) => is_mal(r),
                    None => base_mal(s),
                };
                if mal {
                    malicious_bits[s as usize / 64] |= 1u64 << (s % 64);
                }
            }
            StoreEvidence::layered(
                appended
                    .iter()
                    .map(|r| r.as_ref().is_some_and(is_mal))
                    .collect(),
                EvidenceLayer {
                    base: Arc::clone(&base),
                    base_slots,
                    malicious_bits,
                    overrides: overrides.len(),
                    anchor_adjust: adjust,
                },
                prior_odds(n_mal.max(0) as f64, (live as i64 - n_mal).max(0) as f64),
            )
        });

        let model_digest = layered_model_digest(&header.checksum, changes, params);
        Ok(Self {
            epoch: changes.epoch,
            records: LayeredRecords {
                base: Arc::clone(&base),
                base_slots,
                overrides,
                revoked,
                appended,
                live,
            },
            base,
            index,
            evidence,
            model_digest,
        })
    }
}

/// True when the live base slot holds exactly what `record` would put
/// there for retrieval and evidence (digest, label, family).
fn same_as_base(base: &BaseIndex, slot: u32, record: &ReferenceRecord) -> bool {
    base.slot_label(slot) == Some(record.label)
        && base.family_name(base.slot_family_id(slot)) == Some(record.family_or_project.as_str())
        && base.digest_str(slot) == Some(record.ssdeep_digest.to_string().as_str())
}

/// Content digest of a layered snapshot: the base checksum, the retrieval
/// parameters and every change after the base epoch. Like
/// [`crate::model_digest`] it identifies exactly the references a verdict
/// was computed against, without hashing the whole store on every epoch.
pub fn layered_model_digest(
    base_checksum: &[u8; 32],
    changes: &ChangeSet,
    params: &RetrievalParams,
) -> String {
    let mut h = Sha256::new();
    h.update(crate::FEATURE_SCHEMA.as_bytes());
    h.update(b"\0layered\0");
    h.update(base_checksum);
    h.update(format!("{params:?}").as_bytes());
    h.update(changes.from_epoch.to_le_bytes());
    h.update(changes.epoch.to_le_bytes());
    for (id, change) in &changes.changes {
        h.update(id.as_bytes());
        h.update(b"\0");
        match change {
            Some(r) => {
                h.update(r.ssdeep_digest.to_string().as_bytes());
                h.update(b"\0");
                h.update(r.label.as_str().as_bytes());
                h.update(b"\0");
                h.update(r.family_or_project.as_bytes());
                h.update(b"\0");
                h.update(r.label_confidence.get().to_le_bytes());
                h.update(r.source_manifest.as_bytes());
                h.update(b"\0");
                h.update(r.available_at.to_le_bytes());
            }
            None => h.update(b"revoke"),
        }
        h.update(b"\n");
    }
    let d = h.finalize();
    format!(
        "sha256:{}",
        d.iter().map(|b| format!("{b:02x}")).collect::<String>()
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::index::{gapped_seeds, Tier};
    use crate::index_file::{write_base_index, BaseSource};
    use crate::postings::pack_seed;
    use komainu_av_core::Score;
    use komainu_av_store::{ManifestReference, ReferenceManifest, ReferenceStore};

    fn reference(id: &str, digest: &str, family: &str) -> ManifestReference {
        ManifestReference {
            reference_id: id.to_owned(),
            ssdeep_digest: digest.parse().expect("digest"),
            label: ReferenceLabel::Malicious,
            family_or_project: family.to_owned(),
            label_confidence: Score::new(1.0).expect("score"),
            available_at: None,
        }
    }

    fn import(store: &mut ReferenceStore, references: Vec<ManifestReference>) {
        store
            .import_manifest(&ReferenceManifest {
                manifest_version: 1,
                source: "cap".to_owned(),
                created_at: 1,
                references,
            })
            .expect("import");
    }

    /// Spaced-seed posting lists of `h1` (block 96) as reference ids.
    fn seed_lists(
        index: &ReferenceIndex,
        records: &dyn ReferenceSource,
        h1: &str,
    ) -> Vec<Option<Vec<String>>> {
        gapped_seeds(h1)
            .into_iter()
            .map(|(t, s)| {
                index.postings(Tier::Gapped, 96, pack_seed(t, s)).map(|p| {
                    p.iter()
                        .map(|&pos| {
                            records
                                .reference(pos as usize)
                                .expect("live posting")
                                .reference_id
                                .to_owned()
                        })
                        .collect()
                })
            })
            .collect()
    }

    #[test]
    fn spaced_seed_cap_applies_to_merged_lists() {
        let dir = std::env::temp_dir().join(format!("sylence-layered-cap-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("dir");
        let mut store = ReferenceStore::open(&dir.join("references.db")).expect("store");
        let cap = 4usize;
        // Family A: 4 references sharing h1 (seed df 4, kept by the base);
        // family B: 6 (df 6, dropped by the base).
        let a = "AbCdEfGhIjKlMnOpQrStUvWxYz0123456789";
        let b = "ZyXwVuTsRqPoNmLkJiHgFeDcBa9876543210";
        let mut refs = Vec::new();
        for i in 0..4 {
            refs.push(reference(&format!("a{i}"), &format!("96:{a}:a{i}q"), "A"));
        }
        for i in 0..6 {
            refs.push(reference(&format!("b{i}"), &format!("96:{b}:b{i}q"), "B"));
        }
        import(&mut store, refs);
        let base_epoch = store.current_epoch().expect("epoch");
        let slots = store.slots(Some(base_epoch)).expect("slots");
        let path = dir.join("references.idx");
        write_base_index(
            &path,
            &BaseSource {
                epoch: base_epoch,
                slots: &slots.slots,
                gapped_max_df: cap,
                history_rows: slots.marker.rows,
                history_max_seq: slots.marker.max_seq,
                history_fingerprint: slots.marker.fingerprint,
                permissions_from: None,
            },
        )
        .expect("write");
        let base = Arc::new(BaseIndex::open(&path).expect("open"));
        let params = RetrievalParams::default();
        let check = |store: &ReferenceStore| {
            let changes = store.changes_since(base_epoch, None).expect("changes");
            let layered =
                LayeredSnapshot::build(Arc::clone(&base), &changes, &params, false).expect("layer");
            let records = store.snapshot(None).expect("snapshot").records;
            let mono = ReferenceIndex::build_with_gapped_cap(&records, cap);
            (
                seed_lists(&layered.index, &layered.records, a),
                seed_lists(&mono, &records, a),
                seed_lists(&layered.index, &layered.records, b),
                seed_lists(&mono, &records, b),
            )
        };

        // Base only: A kept, B dropped, in both.
        let (la, ma, lb, mb) = check(&store);
        assert_eq!(la, ma);
        assert_eq!(lb, mb);
        assert!(la.iter().all(Option::is_some) && lb.iter().all(Option::is_none));

        // The delta pushes A over the cap, B stays over it after a revoke.
        import(
            &mut store,
            vec![reference("a4", &format!("96:{a}:a4q"), "A")],
        );
        store.revoke("b0", 2).expect("revoke");
        let (la, ma, lb, mb) = check(&store);
        assert_eq!(la, ma);
        assert_eq!(lb, mb);
        assert!(la.iter().all(Option::is_none) && lb.iter().all(Option::is_none));

        // A revoke brings A back under the cap: the merged list returns.
        store.revoke("a1", 3).expect("revoke");
        let (la, ma, ..) = check(&store);
        assert_eq!(la, ma);
        assert!(la.iter().all(|l| l.as_ref().is_some_and(|l| l.len() == 4)));

        // Documented difference: B falls under the cap after revocations;
        // the monolithic index has it, the layered one until the next base
        // rebuild does not.
        store.revoke("b1", 4).expect("revoke");
        store.revoke("b2", 4).expect("revoke");
        let (.., lb, mb) = check(&store);
        assert!(mb.iter().all(|l| l.as_ref().is_some_and(|l| l.len() == 3)));
        assert!(lb.iter().all(Option::is_none));
        std::fs::remove_dir_all(&dir).ok();
    }
}
