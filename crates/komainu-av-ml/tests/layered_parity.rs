//! Parity of the layered store (memory-mapped base + in-memory delta)
//! with the in-memory index built over a full snapshot of the same epoch.
//!
//! The store history replays every kind of change after the base epoch:
//! appended references, base references replaced with new content, label
//! or family, revoked base references, a reference revoked before the base
//! and re-imported after it, appended references revoked again and
//! re-imported. For every query the retrieval outcome and the store
//! features must be identical (bitwise), and the layered records must list
//! the live references in the snapshot order.

use std::path::PathBuf;

use komainu_av_core::{ReferenceLabel, Score};
use komainu_av_digest::Digest;
use komainu_av_ml::store_model::{store_features_for, StoreEvidence, StoreFeatureSchema};
use komainu_av_ml::{
    retrieve, write_base_index, BaseIndex, BaseSource, LayeredSnapshot, ReferenceIndex,
    ReferenceSource, RetrievalParams,
};
use komainu_av_store::{ManifestReference, ReferenceManifest, ReferenceRecord, ReferenceStore};

const B64: &[u8] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

/// Deterministic xorshift generator.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
    fn sequence(&mut self, len: usize) -> Vec<u8> {
        (0..len).map(|_| B64[self.below(64)]).collect()
    }
}

fn mutate(rng: &mut Rng, seq: &[u8], edits: usize) -> Vec<u8> {
    let mut s = seq.to_vec();
    for _ in 0..edits {
        let i = rng.below(s.len());
        s[i] = B64[rng.below(64)];
    }
    s
}

/// Family roots and members: `(family, block size, h1, h2)`.
fn corpus(rng: &mut Rng, families: usize, members: usize) -> Vec<(String, u64, Vec<u8>, Vec<u8>)> {
    let mut out = Vec::new();
    for f in 0..families {
        let block = [48u64, 96, 192][rng.below(3)];
        let (l1, l2) = (40 + rng.below(25), 20 + rng.below(13));
        let h1 = rng.sequence(l1);
        let h2 = rng.sequence(l2);
        let n = 1 + rng.below(members);
        for _ in 0..n {
            let e = rng.below(5);
            out.push((
                format!("fam{f}"),
                block,
                mutate(rng, &h1, e),
                mutate(rng, &h2, e / 2),
            ));
        }
    }
    out
}

fn digest(block: u64, h1: &[u8], h2: &[u8]) -> Digest {
    Digest::new(
        block,
        std::str::from_utf8(h1).expect("ascii"),
        std::str::from_utf8(h2).expect("ascii"),
    )
    .expect("digest")
}

fn reference(id: &str, d: &Digest, label: ReferenceLabel, family: &str) -> ManifestReference {
    ManifestReference {
        reference_id: id.to_owned(),
        ssdeep_digest: d.clone(),
        label,
        family_or_project: family.to_owned(),
        label_confidence: Score::new(1.0).expect("score"),
        available_at: None,
    }
}

fn import(store: &mut ReferenceStore, refs: Vec<ManifestReference>) -> u64 {
    store
        .import_manifest(&ReferenceManifest {
            manifest_version: 1,
            source: "parity".to_owned(),
            created_at: 1,
            references: refs,
        })
        .expect("import")
}

fn temp_dir(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("sylence-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("dir");
    dir
}

/// Writes the base of `epoch`, layers the history since then on top and
/// returns it with the monolithic records of the current epoch.
fn layered_and_monolithic(
    store: &ReferenceStore,
    base_epoch: u64,
    gapped_max_df: usize,
    dir: &std::path::Path,
) -> (LayeredSnapshot, Vec<ReferenceRecord>) {
    let slots = store.slots(Some(base_epoch)).expect("slots");
    let path = dir.join("references.idx");
    write_base_index(
        &path,
        &BaseSource {
            epoch: slots.epoch,
            slots: &slots.slots,
            gapped_max_df,
            history_rows: slots.marker.rows,
            history_max_seq: slots.marker.max_seq,
            history_fingerprint: slots.marker.fingerprint,
            permissions_from: None,
        },
    )
    .expect("write base");
    let base = BaseIndex::open(&path).expect("open base");
    base.verify().expect("checksum");
    let changes = store.changes_since(base_epoch, None).expect("changes");
    let layered = LayeredSnapshot::build(
        std::sync::Arc::new(base),
        &changes,
        &RetrievalParams::default(),
        true,
    )
    .expect("layered");
    let records = store.snapshot(None).expect("snapshot").records;
    (layered, records)
}

fn live_records(source: &dyn ReferenceSource) -> Vec<(String, String, ReferenceLabel, String)> {
    (0..source.slot_count())
        .filter_map(|p| source.reference(p))
        .map(|r| {
            (
                r.reference_id.to_owned(),
                r.digest.to_string(),
                r.label,
                r.family_or_project.to_owned(),
            )
        })
        .collect()
}

#[test]
fn layered_store_matches_monolithic_snapshot() {
    let dir = temp_dir("layered-parity");
    let mut store = ReferenceStore::open(&dir.join("references.db")).expect("store");
    let mut rng = Rng(0x5eed_1234_abcd_0001);
    let items = corpus(&mut rng, 70, 9);
    let label_of = |i: usize| {
        if i.is_multiple_of(3) {
            ReferenceLabel::Benign
        } else {
            ReferenceLabel::Malicious
        }
    };
    let digests: Vec<Digest> = items
        .iter()
        .map(|(_, b, h1, h2)| digest(*b, h1, h2))
        .collect();

    // Before the base: two imports and a revocation.
    let split = items.len() * 2 / 3;
    let before: Vec<ManifestReference> = (0..split / 2)
        .map(|i| reference(&format!("r{i}"), &digests[i], label_of(i), &items[i].0))
        .collect();
    import(&mut store, before);
    let more: Vec<ManifestReference> = (split / 2..split)
        .map(|i| reference(&format!("r{i}"), &digests[i], label_of(i), &items[i].0))
        .collect();
    import(&mut store, more);
    store.revoke("r5", 2).expect("revoke r5");
    store.revoke("r17", 2).expect("revoke r17");
    let base_epoch = store.current_epoch().expect("epoch");

    // After the base: appends, replacements, revocations, re-imports.
    let appended: Vec<ManifestReference> = (split..items.len())
        .map(|i| reference(&format!("r{i}"), &digests[i], label_of(i), &items[i].0))
        .collect();
    import(&mut store, appended);
    store.revoke("r3", 3).expect("revoke base r3");
    store.revoke("r40", 3).expect("revoke base r40");
    let first_appended = format!("r{split}");
    store.revoke(&first_appended, 3).expect("revoke appended");
    let replaced = vec![
        // New content and label for a base reference.
        reference(
            "r8",
            &digests[split + 1],
            ReferenceLabel::Benign,
            "replaced-family",
        ),
        // Same content, new label.
        reference("r9", &digests[9], ReferenceLabel::Benign, &items[9].0),
        // Re-import of a reference revoked before the base.
        reference("r5", &digests[5], label_of(5), &items[5].0),
        // Re-import of a revoked appended reference with new content.
        reference(
            &first_appended,
            &digests[2],
            ReferenceLabel::Malicious,
            "fam-new",
        ),
        // A brand new family.
        reference(
            "extra-1",
            &digests[11],
            ReferenceLabel::Malicious,
            "brand-new",
        ),
    ];
    import(&mut store, replaced);
    store.revoke("r9", 4).expect("revoke replaced r9");
    // Re-imports with unchanged content (a full manifest imported again),
    // one of them after a revocation: no delta entry, still live.
    store.revoke("r12", 5).expect("revoke r12");
    let unchanged: Vec<ManifestReference> = (10..16)
        .map(|i| reference(&format!("r{i}"), &digests[i], label_of(i), &items[i].0))
        .collect();
    let delta_before = {
        let (l, _) = layered_and_monolithic(&store, base_epoch, 256, &dir);
        l.records.delta_len()
    };
    import(&mut store, unchanged);

    let (layered, records) = layered_and_monolithic(&store, base_epoch, 256, &dir);
    assert!(layered.records.delta_len() > 0);
    assert_eq!(
        layered.records.delta_len(),
        delta_before,
        "unchanged re-imports must not grow the delta"
    );
    assert_eq!(layered.epoch, store.current_epoch().expect("epoch"));
    assert_eq!(live_records(&layered.records), live_records(&records));
    assert_eq!(layered.records.live_count(), records.len());

    let mono_index = ReferenceIndex::build(&records);
    let mono_evidence = StoreEvidence::build(&records);
    let params = RetrievalParams::default();
    let evidence = layered.evidence.as_ref().expect("evidence");
    assert_eq!(
        layered.index.reference_count(),
        mono_index.reference_count()
    );

    // Queries: every corpus digest, mutated variants and unrelated digests.
    let mut queries = digests.clone();
    for (_, b, h1, h2) in items.iter().step_by(3) {
        queries.push(digest(
            *b,
            &mutate(&mut rng, h1, 8),
            &mutate(&mut rng, h2, 4),
        ));
    }
    for _ in 0..30 {
        queries.push(digest(96, &rng.sequence(50), &rng.sequence(25)));
    }
    let mut non_empty = 0usize;
    for (qi, q) in queries.iter().enumerate() {
        let mono = retrieve(&mono_index, q, &records, &params);
        let lay = retrieve(&layered.index, q, &layered.records, &params);
        assert_eq!(format!("{lay:?}"), format!("{mono:?}"), "query {qi}: {q}");
        non_empty += usize::from(!mono.neighbors.is_empty());
        for schema in [
            StoreFeatureSchema::V1,
            StoreFeatureSchema::V2,
            StoreFeatureSchema::V3,
            StoreFeatureSchema::V4,
        ] {
            let a = store_features_for(
                schema,
                &mono_evidence,
                &mono_index,
                &records,
                q,
                &mono,
                &params,
                0.25,
            );
            let b = store_features_for(
                schema,
                evidence,
                &layered.index,
                &layered.records,
                q,
                &lay,
                &params,
                0.25,
            );
            assert_eq!(a.len(), b.len());
            for (i, (x, y)) in a.iter().zip(&b).enumerate() {
                assert!(
                    x.to_bits() == y.to_bits() || (x.is_nan() && y.is_nan()),
                    "query {qi} feature {i}: {x} != {y}"
                );
            }
        }
    }
    assert!(
        non_empty > digests.len() / 2,
        "the corpus must exercise retrieval"
    );
    std::fs::remove_dir_all(&dir).ok();
}
