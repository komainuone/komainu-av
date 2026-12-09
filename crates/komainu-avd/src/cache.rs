//! Bounded content-addressed verdict cache (spec §4 pre-execution flow).
//!
//! The cache key binds the verdict to everything that produced it: content
//! identity (SHA-256 of the snapshot), the model digest, the feature
//! schema, the policy epoch and the reference index epoch. A change in any
//! component (reference import/revocation bumps the index epoch; policy
//! reload bumps the policy epoch) turns old entries into natural misses —
//! no stale verdict can survive its inputs. Entries are never rewritten;
//! the newest epoch set wins by replacement.

use std::borrow::Borrow;
use std::collections::HashMap;
use std::hash::{Hash, Hasher};

use komainu_av_core::{PolicyAction, ScanEvidence};
use komainu_av_proto::FileMeta;

/// Everything a cached verdict is bound to.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CacheKey {
    /// SHA-256 identity of the scanned content.
    pub sha256: String,
    /// Content-addressed digest of the model/reference/parameter set.
    pub model_digest: String,
    /// Feature schema tag of the retrieval.
    pub feature_schema: String,
    /// Policy epoch at verdict time.
    pub policy_epoch: u64,
    /// Reference index epoch at verdict time.
    pub index_epoch: u64,
}

trait KeyRef {
    fn parts(&self) -> (&str, &str, &str, u64, u64);
}

impl KeyRef for CacheKey {
    fn parts(&self) -> (&str, &str, &str, u64, u64) {
        (
            self.sha256.as_str(),
            self.model_digest.as_str(),
            self.feature_schema.as_str(),
            self.policy_epoch,
            self.index_epoch,
        )
    }
}

struct BorrowedKey<'a>(&'a str, &'a str, &'a str, u64, u64);

impl KeyRef for BorrowedKey<'_> {
    fn parts(&self) -> (&str, &str, &str, u64, u64) {
        (self.0, self.1, self.2, self.3, self.4)
    }
}

impl Hash for CacheKey {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.parts().hash(state);
    }
}

impl PartialEq for dyn KeyRef + '_ {
    fn eq(&self, other: &Self) -> bool {
        self.parts() == other.parts()
    }
}

impl Eq for dyn KeyRef + '_ {}

impl Hash for dyn KeyRef + '_ {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.parts().hash(state);
    }
}

impl<'a> Borrow<dyn KeyRef + 'a> for CacheKey {
    fn borrow(&self) -> &(dyn KeyRef + 'a) {
        self
    }
}

/// A cached verdict: the evidence and the action derived from it.
#[derive(Debug, Clone, PartialEq)]
pub struct CachedVerdict {
    /// Evidence as produced by the worker.
    pub evidence: ScanEvidence,
    /// Action the policy chose for it.
    pub action: PolicyAction,
}

#[derive(Debug)]
struct Node {
    key: CacheKey,
    verdict: CachedVerdict,
    prev: Option<usize>,
    next: Option<usize>,
}

/// Strict O(1) bounded LRU cache backed by a hash index and an indexed
/// doubly-linked list (`head` = least recently used, `tail` = most recently
/// used).
///
/// Degraded evidence is never cached (fail-safe: an error state must be
/// re-evaluated, not replayed).
#[derive(Debug)]
pub struct ContentCache {
    index: HashMap<CacheKey, usize>,
    nodes: Vec<Option<Node>>,
    free: Vec<usize>,
    head: Option<usize>,
    tail: Option<usize>,
    capacity: usize,
    hits: u64,
    misses: u64,
}

impl ContentCache {
    /// Creates a cache holding at most `capacity` entries.
    ///
    /// # Panics
    ///
    /// Panics when `capacity` is zero (configuration validation prevents
    /// this in production).
    pub fn new(capacity: usize) -> Self {
        assert!(capacity > 0, "cache capacity must be positive");
        Self {
            index: HashMap::new(),
            nodes: Vec::new(),
            free: Vec::new(),
            head: None,
            tail: None,
            capacity,
            hits: 0,
            misses: 0,
        }
    }

    /// Looks a verdict up; records hit/miss statistics and refreshes LRU order
    /// in O(1).
    pub fn get(&mut self, key: &CacheKey) -> Option<&CachedVerdict> {
        let slot = self.index.get(key).copied();
        self.record_lookup(slot)
    }

    /// Allocation-free O(1) lookup by borrowed key components.
    pub fn get_by(
        &mut self,
        sha256: &str,
        model_digest: &str,
        feature_schema: &str,
        policy_epoch: u64,
        index_epoch: u64,
    ) -> Option<&CachedVerdict> {
        let lookup = BorrowedKey(
            sha256,
            model_digest,
            feature_schema,
            policy_epoch,
            index_epoch,
        );
        let slot = self.index.get(&lookup as &dyn KeyRef).copied();
        self.record_lookup(slot)
    }

    fn record_lookup(&mut self, slot: Option<usize>) -> Option<&CachedVerdict> {
        let Some(slot) = slot else {
            self.misses += 1;
            return None;
        };
        self.hits += 1;
        self.move_to_tail(slot);
        self.nodes[slot].as_ref().map(|node| &node.verdict)
    }

    /// Stores a verdict in O(1), evicting the least-recently-used entry when
    /// the cache is full. Degraded evidence is refused (never cached).
    pub fn put(&mut self, key: CacheKey, verdict: CachedVerdict) {
        if verdict.evidence.degraded {
            return;
        }
        if let Some(&slot) = self.index.get(&key) {
            if let Some(node) = self.nodes[slot].as_mut() {
                node.verdict = verdict;
            }
            self.move_to_tail(slot);
            return;
        }
        if self.index.len() >= self.capacity {
            if let Some(oldest) = self.head {
                self.remove_slot(oldest);
            }
        }
        let slot = if let Some(reused) = self.free.pop() {
            reused
        } else {
            self.nodes.push(None);
            self.nodes.len() - 1
        };
        let prev_tail = self.tail;
        self.nodes[slot] = Some(Node {
            key: key.clone(),
            verdict,
            prev: prev_tail,
            next: None,
        });
        if let Some(tail) = prev_tail {
            if let Some(tail_node) = self.nodes[tail].as_mut() {
                tail_node.next = Some(slot);
            }
        } else {
            self.head = Some(slot);
        }
        self.tail = Some(slot);
        self.index.insert(key, slot);
    }

    fn move_to_tail(&mut self, slot: usize) {
        if self.tail == Some(slot) {
            return;
        }
        let (prev, next) = match self.nodes[slot].as_ref() {
            Some(node) => (node.prev, node.next),
            None => return,
        };
        match prev {
            Some(p) => {
                if let Some(p_node) = self.nodes[p].as_mut() {
                    p_node.next = next;
                }
            }
            None => self.head = next,
        }
        if let Some(n) = next {
            if let Some(n_node) = self.nodes[n].as_mut() {
                n_node.prev = prev;
            }
        }
        let old_tail = self.tail;
        if let Some(tail) = old_tail {
            if let Some(tail_node) = self.nodes[tail].as_mut() {
                tail_node.next = Some(slot);
            }
        } else {
            self.head = Some(slot);
        }
        if let Some(node) = self.nodes[slot].as_mut() {
            node.prev = old_tail;
            node.next = None;
        }
        self.tail = Some(slot);
    }

    fn remove_slot(&mut self, slot: usize) {
        let Some(node) = self.nodes[slot].take() else {
            return;
        };
        self.index.remove(&node.key);
        match node.prev {
            Some(p) => {
                if let Some(p_node) = self.nodes[p].as_mut() {
                    p_node.next = node.next;
                }
            }
            None => self.head = node.next,
        }
        match node.next {
            Some(n) => {
                if let Some(n_node) = self.nodes[n].as_mut() {
                    n_node.prev = node.prev;
                }
            }
            None => self.tail = node.prev,
        }
        self.free.push(slot);
    }

    /// Drops every entry (used when inputs change in a way the key cannot
    /// express, e.g. an explicit invalidation request).
    pub fn invalidate_all(&mut self) {
        self.index.clear();
        self.nodes.clear();
        self.free.clear();
        self.head = None;
        self.tail = None;
    }

    /// Number of stored entries.
    pub fn len(&self) -> usize {
        self.index.len()
    }

    /// True when no entry is stored.
    pub fn is_empty(&self) -> bool {
        self.index.is_empty()
    }

    /// (hits, misses) since start.
    pub fn statistics(&self) -> (u64, u64) {
        (self.hits, self.misses)
    }
}

/// Bounded LRU map from inode identity to its verified SHA-256 — the first
/// half of the zero-I/O fast path.
///
/// Same O(1) technique as [`ContentCache`]: a hash index over a slot vector
/// holding an intrusive doubly-linked list. Eviction removes one entry per
/// insert, so a hot working set stays warm under churn; clearing the whole map
/// at the cap would drop every warm inode at once and force a burst of full
/// re-scans.
#[derive(Debug)]
pub struct MetaHashCache {
    index: HashMap<FileMeta, usize>,
    nodes: Vec<Option<MetaNode>>,
    free: Vec<usize>,
    head: Option<usize>,
    tail: Option<usize>,
    capacity: usize,
}

#[derive(Debug)]
struct MetaNode {
    meta: FileMeta,
    sha256: String,
    prev: Option<usize>,
    next: Option<usize>,
}

impl MetaHashCache {
    /// Creates a cache holding at most `capacity` inode identities.
    ///
    /// # Panics
    ///
    /// Panics when `capacity` is zero.
    pub fn new(capacity: usize) -> Self {
        assert!(capacity > 0, "meta cache capacity must be positive");
        Self {
            index: HashMap::new(),
            nodes: Vec::new(),
            free: Vec::new(),
            head: None,
            tail: None,
            capacity,
        }
    }

    /// Looks up the verified SHA-256 of an inode, refreshing its LRU position.
    pub fn get(&mut self, meta: &FileMeta) -> Option<&String> {
        let slot = self.index.get(meta).copied()?;
        self.move_to_tail(slot);
        self.nodes[slot].as_ref().map(|node| &node.sha256)
    }

    /// Stores an inode's SHA-256, evicting the least-recently-used identity
    /// when the cache is full.
    pub fn insert(&mut self, meta: FileMeta, sha256: String) {
        if let Some(&slot) = self.index.get(&meta) {
            if let Some(node) = self.nodes[slot].as_mut() {
                node.sha256 = sha256;
            }
            self.move_to_tail(slot);
            return;
        }
        if self.index.len() >= self.capacity {
            if let Some(oldest) = self.head {
                self.remove_slot(oldest);
            }
        }
        let slot = if let Some(reused) = self.free.pop() {
            reused
        } else {
            self.nodes.push(None);
            self.nodes.len() - 1
        };
        let prev_tail = self.tail;
        self.nodes[slot] = Some(MetaNode {
            meta,
            sha256,
            prev: prev_tail,
            next: None,
        });
        if let Some(tail) = prev_tail {
            if let Some(tail_node) = self.nodes[tail].as_mut() {
                tail_node.next = Some(slot);
            }
        } else {
            self.head = Some(slot);
        }
        self.tail = Some(slot);
        self.index.insert(meta, slot);
    }

    /// Number of stored identities.
    pub fn len(&self) -> usize {
        self.index.len()
    }

    /// True when no identity is stored.
    pub fn is_empty(&self) -> bool {
        self.index.is_empty()
    }

    fn move_to_tail(&mut self, slot: usize) {
        if self.tail == Some(slot) {
            return;
        }
        let (prev, next) = match self.nodes[slot].as_ref() {
            Some(node) => (node.prev, node.next),
            None => return,
        };
        match prev {
            Some(p) => {
                if let Some(p_node) = self.nodes[p].as_mut() {
                    p_node.next = next;
                }
            }
            None => self.head = next,
        }
        if let Some(n) = next {
            if let Some(n_node) = self.nodes[n].as_mut() {
                n_node.prev = prev;
            }
        }
        let old_tail = self.tail;
        if let Some(tail) = old_tail {
            if let Some(tail_node) = self.nodes[tail].as_mut() {
                tail_node.next = Some(slot);
            }
        } else {
            self.head = Some(slot);
        }
        if let Some(node) = self.nodes[slot].as_mut() {
            node.prev = old_tail;
            node.next = None;
        }
        self.tail = Some(slot);
    }

    fn remove_slot(&mut self, slot: usize) {
        let Some(node) = self.nodes[slot].take() else {
            return;
        };
        self.index.remove(&node.meta);
        match node.prev {
            Some(p) => {
                if let Some(p_node) = self.nodes[p].as_mut() {
                    p_node.next = node.next;
                }
            }
            None => self.head = node.next,
        }
        match node.next {
            Some(n) => {
                if let Some(n_node) = self.nodes[n].as_mut() {
                    n_node.prev = node.prev;
                }
            }
            None => self.tail = node.prev,
        }
        self.free.push(slot);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use komainu_av_core::{Decision, ReasonCode};

    fn key(epoch: u64) -> CacheKey {
        CacheKey {
            sha256: format!("sha256:{}", "ab".repeat(32)),
            model_digest: format!("sha256:{}", "cd".repeat(32)),
            feature_schema: "ssdeep7gram-v1".to_owned(),
            policy_epoch: 1,
            index_epoch: epoch,
        }
    }

    fn verdict() -> CachedVerdict {
        CachedVerdict {
            evidence: ScanEvidence {
                shadow: None,
                decision: Decision::Unknown,
                direct_malicious_probability: None,
                unknown_score: None,
                neighbors: Vec::new(),
                degraded: false,
                reason_codes: vec![ReasonCode::NoSimilarReference],
            },
            action: PolicyAction::AllowAudit,
        }
    }

    #[test]
    fn epoch_change_invalidates_old_entries() {
        let mut cache = ContentCache::new(8);
        cache.put(key(7), verdict());
        assert!(cache.get(&key(7)).is_some());
        assert!(cache.get(&key(8)).is_none(), "new epoch must miss");
    }

    #[test]
    fn degraded_evidence_is_never_cached() {
        let mut cache = ContentCache::new(8);
        let mut degraded = verdict();
        degraded.evidence.degraded = true;
        degraded
            .evidence
            .reason_codes
            .push(ReasonCode::WorkerUnavailable);
        cache.put(key(1), degraded);
        assert!(cache.is_empty());
        assert!(cache.get(&key(1)).is_none());
    }

    #[test]
    fn capacity_is_bounded_and_evicts_oldest() {
        let mut cache = ContentCache::new(2);
        let mut first = key(1);
        first.sha256 = format!("sha256:{}", "01".repeat(32));
        let mut second = key(1);
        second.sha256 = format!("sha256:{}", "02".repeat(32));
        let mut third = key(1);
        third.sha256 = format!("sha256:{}", "03".repeat(32));

        cache.put(first.clone(), verdict());
        cache.put(second.clone(), verdict());
        cache.put(third.clone(), verdict());

        assert_eq!(cache.len(), 2);
        assert!(cache.get(&first).is_none(), "oldest evicted");
        assert!(cache.get(&second).is_some());
        assert!(cache.get(&third).is_some());
    }

    #[test]
    fn get_refreshes_lru_order() {
        let mut cache = ContentCache::new(2);
        let mut first = key(1);
        first.sha256 = format!("sha256:{}", "01".repeat(32));
        let mut second = key(1);
        second.sha256 = format!("sha256:{}", "02".repeat(32));
        let mut third = key(1);
        third.sha256 = format!("sha256:{}", "03".repeat(32));

        cache.put(first.clone(), verdict());
        cache.put(second.clone(), verdict());
        // Touch `first` so `second` becomes the least recently used.
        assert!(cache.get(&first).is_some());
        cache.put(third.clone(), verdict());

        assert!(cache.get(&first).is_some(), "recently used entry must stay");
        assert!(cache.get(&second).is_none(), "LRU entry must be evicted");
        assert!(cache.get(&third).is_some());
    }

    #[test]
    fn invalidate_all_drops_everything() {
        let mut cache = ContentCache::new(8);
        cache.put(key(3), verdict());
        cache.invalidate_all();
        assert!(cache.is_empty());
        let (hits, misses) = cache.statistics();
        assert_eq!((hits, misses), (0, 0));
    }

    fn meta(ino: u64) -> FileMeta {
        FileMeta {
            dev: 1,
            ino,
            size: 64,
            mtime_ns: 1_000,
            ctime_ns: 1_000,
        }
    }

    /// A hot identity must survive arbitrary churn: evicting one entry per
    /// insert keeps it, while a wholesale clear at the cap would drop it and
    /// force a full re-scan (measured: 78 ms instead of 1 ms for an 8 MiB
    /// binary on the pilot host).
    #[test]
    fn meta_cache_keeps_hot_identity_under_churn() {
        let mut cache = MetaHashCache::new(4);
        let hot = meta(1);
        cache.insert(hot, "sha256:hot".to_owned());
        for ino in 2..2000u64 {
            cache.insert(meta(ino), format!("sha256:{ino}"));
            assert_eq!(
                cache.get(&hot).map(String::as_str),
                Some("sha256:hot"),
                "hot identity must stay warm after {ino} churn inserts"
            );
            assert!(cache.len() <= 4, "capacity must stay bounded");
        }
    }

    #[test]
    fn meta_cache_evicts_least_recently_used() {
        let mut cache = MetaHashCache::new(2);
        let a = meta(1);
        let b = meta(2);
        let c = meta(3);
        cache.insert(a, "sha256:a".to_owned());
        cache.insert(b, "sha256:b".to_owned());
        assert_eq!(cache.get(&a).map(String::as_str), Some("sha256:a"));
        cache.insert(c, "sha256:c".to_owned());
        assert!(cache.get(&b).is_none(), "LRU identity must be evicted");
        assert_eq!(cache.get(&a).map(String::as_str), Some("sha256:a"));
        assert_eq!(cache.get(&c).map(String::as_str), Some("sha256:c"));
        assert_eq!(cache.len(), 2);
    }

    #[test]
    fn meta_cache_reinsert_replaces_sha_without_growing() {
        let mut cache = MetaHashCache::new(2);
        let m = meta(7);
        cache.insert(m, "sha256:old".to_owned());
        cache.insert(m, "sha256:new".to_owned());
        assert_eq!(cache.len(), 1);
        assert_eq!(cache.get(&m).map(String::as_str), Some("sha256:new"));
    }

    #[test]
    fn get_by_matches_owned_key_and_reuses_evicted_slots() {
        let mut cache = ContentCache::new(2);
        let k1 = key(1);
        let k2 = key(2);
        let k3 = key(3);

        cache.put(k1.clone(), verdict());
        cache.put(k2.clone(), verdict());
        assert!(cache
            .get_by(
                &k1.sha256,
                &k1.model_digest,
                &k1.feature_schema,
                k1.policy_epoch,
                k1.index_epoch
            )
            .is_some());

        // k2 is now LRU and evicted when k3 arrives; k1 and k3 remain.
        cache.put(k3.clone(), verdict());
        assert!(cache.get(&k2).is_none());
        assert!(cache.get(&k1).is_some());
        assert!(cache.get(&k3).is_some());
        assert_eq!(cache.len(), 2);
    }
}
