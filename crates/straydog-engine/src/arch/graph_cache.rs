//! Symmetric host-side LRU GPU graph cache for multi-shard E2 continuous batching.
//!
//! Designed for engines that open capture across every shard (`Backend::graph_begin` / `graph_end`)
//! and launch them together via `Backend::graph_run_all`. All shards share the same logical key `K`
//! and recycle a bounded pool of physical graph IDs (`0..max_graphs`) tagged with a caller-chosen
//! `key_bit` (which MUST be disjoint across all caches sharing the same `Backend` instance).
//!
//! Key guarantees:
//! - **Warmup gating**: a logical key must complete `warmup_runs` eager executions before capture
//!   (`should_capture` returns `true`), preventing one-off shapes from polluting the LRU pool.
//! - **Symmetric LRU eviction**: `reserve_id()` evicts the least-recently-used logical key when the
//!   physical pool is full and clears its `seen` entry so evicted shapes must re-earn warmup.
//! - **Persistent per-key disable**: `disable(key)` records uncapturable shapes in a dedicated
//!   `disabled` set independent of `seen`, so `seen.clear()` at `max_seen_keys` never re-enables
//!   capture attempts on a shape that failed capture. Callers choose whether capture errors
//!   propagate (`Err`) or disable the key and continue eagerly.

use std::collections::{HashMap, HashSet};
use std::hash::Hash;

#[derive(Debug, Clone)]
pub(crate) struct E2GraphCache<K: Eq + Hash + Clone> {
    max_graphs: usize,
    warmup_runs: u32,
    max_seen_keys: usize,
    key_bit: u64,
    entries: HashMap<K, (u64, u64)>,
    seen: HashMap<K, u32>,
    disabled: HashSet<K>,
    free_ids: Vec<u64>,
    next_id: u64,
    clock: u64,
}

impl<K: Eq + Hash + Clone> E2GraphCache<K> {
    /// Create a bounded LRU graph cache backed by `max_graphs` recyclable physical IDs tagged with `key_bit`.
    ///
    /// # Panics
    /// Panics if `max_graphs == 0`, `key_bit == 0`, or `key_bit` overlaps any physical ID in `0..max_graphs`.
    pub(crate) fn new(max_graphs: usize, warmup_runs: u32, max_seen_keys: usize, key_bit: u64) -> Self {
        assert!(max_graphs > 0, "E2GraphCache requires max_graphs >= 1");
        assert!(key_bit != 0, "E2GraphCache requires non-zero key_bit");
        let id_mask = (max_graphs as u64).next_power_of_two() - 1;
        assert_eq!(
            key_bit & id_mask,
            0,
            "E2GraphCache key_bit {key_bit:#x} overlaps physical ID range 0..{max_graphs}"
        );
        Self {
            max_graphs,
            warmup_runs,
            max_seen_keys: max_seen_keys.max(1),
            key_bit,
            entries: HashMap::new(),
            seen: HashMap::new(),
            disabled: HashSet::new(),
            free_ids: Vec::new(),
            next_id: 0,
            clock: 0,
        }
    }

    #[inline]
    pub(crate) fn phys_key(&self, phys_id: u64) -> u64 {
        self.key_bit | phys_id
    }

    #[cfg(test)]
    #[inline]
    pub(crate) fn key_bit(&self) -> u64 {
        self.key_bit
    }

    #[cfg(test)]
    #[inline]
    pub(crate) fn len(&self) -> usize {
        self.entries.len()
    }

    #[cfg(test)]
    #[inline]
    pub(crate) fn seen_len(&self) -> usize {
        self.seen.len()
    }

    /// Returns `true` if `key` has been permanently disabled via [`Self::disable`].
    #[allow(dead_code)]
    #[inline]
    pub(crate) fn is_disabled(&self, key: &K) -> bool {
        self.disabled.contains(key)
    }

    /// Look up `key`; on hit, bumps LRU timestamp and returns its tagged backend graph key.
    pub(crate) fn lookup(&mut self, key: &K) -> Option<u64> {
        if self.disabled.contains(key) {
            return None;
        }
        let entry = self.entries.get_mut(key)?;
        self.clock = self.clock.wrapping_add(1);
        entry.1 = self.clock;
        Some(self.key_bit | entry.0)
    }

    /// Returns `true` when `key` is not disabled and has already completed `warmup_runs` eager executions.
    pub(crate) fn should_capture(&mut self, key: &K) -> bool {
        if self.disabled.contains(key) {
            return false;
        }
        if self.warmup_runs == 0 {
            return true;
        }
        if let Some(count) = self.seen.get_mut(key) {
            if *count >= self.warmup_runs {
                return true;
            }
            *count += 1;
            return false;
        }
        if self.seen.len() >= self.max_seen_keys {
            self.seen.clear();
        }
        self.seen.insert(key.clone(), 1);
        false
    }

    /// Reserve a physical graph slot (`0..max_graphs`), evicting the LRU victim when full.
    pub(crate) fn reserve_id(&mut self) -> u64 {
        if let Some(id) = self.free_ids.pop() {
            return id;
        }
        if (self.next_id as usize) < self.max_graphs {
            let id = self.next_id;
            self.next_id += 1;
            return id;
        }
        // Immediately evict the LRU victim (and clear its `seen` count so evicted keys must earn
        // `warmup_runs` eager runs again before re-capturing, preventing multi-slot thrashing).
        let victim = self
            .entries
            .iter()
            .min_by_key(|(_, &(_, last_used))| last_used)
            .map(|(k, _)| k.clone())
            .expect("E2GraphCache full with no entries");
        let (phys_id, _) = self.entries.remove(&victim).unwrap();
        self.seen.remove(&victim);
        phys_id
    }

    /// Return a reserved physical ID without installing a graph (e.g. after capture failure).
    pub(crate) fn recycle_id(&mut self, phys_id: u64) {
        debug_assert!((phys_id as usize) < self.max_graphs);
        if !self.free_ids.contains(&phys_id) {
            self.free_ids.push(phys_id);
        }
    }

    /// Bind `key` to `phys_id` as the most recently used entry.
    pub(crate) fn insert(&mut self, key: K, phys_id: u64) {
        if self.disabled.contains(&key) {
            self.recycle_id(phys_id);
            return;
        }
        self.clock = self.clock.wrapping_add(1);
        if let Some((old_id, _)) = self.entries.insert(key, (phys_id, self.clock)) {
            if old_id != phys_id {
                self.recycle_id(old_id);
            }
        }
    }

    /// Drop a captured entry (e.g. after a backend graph miss) and recycle its physical ID.
    /// Leaves `seen` untouched: if the key's warmup count is still present it can re-capture
    /// immediately; if `seen` has since been cleared by `max_seen_keys`, it re-warms naturally.
    pub(crate) fn invalidate(&mut self, key: &K) {
        if let Some((phys_id, _)) = self.entries.remove(key) {
            self.recycle_id(phys_id);
        }
    }

    /// Permanently disable graph capture for `key` (persists across `seen` clears) and recycle
    /// any physical ID currently held by `key`.
    pub(crate) fn disable(&mut self, key: K) {
        if let Some((phys_id, _)) = self.entries.remove(&key) {
            self.recycle_id(phys_id);
        }
        self.seen.remove(&key);
        self.disabled.insert(key);
    }

    /// Reset all captured entries, warmup counters, disabled keys, and physical ID allocations.
    pub(crate) fn clear(&mut self) {
        self.entries.clear();
        self.seen.clear();
        self.disabled.clear();
        self.free_ids.clear();
        self.next_id = 0;
        self.clock = 0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn promotes_at_warmup_evicts_lru_and_isolates_key_bit() {
        const MAX_G: usize = 16;
        const MAX_SEEN: usize = 32;
        const BIT: u64 = 1u64 << 63;
        let mut cache = E2GraphCache::<u64>::new(MAX_G, 2, MAX_SEEN, BIT);

        assert!(cache.lookup(&0).is_none());
        assert!(!cache.should_capture(&0)); // eager #1
        assert!(!cache.should_capture(&0)); // eager #2
        assert!(cache.should_capture(&0));  // ready on 3rd pass
        let id0 = cache.reserve_id();
        assert_eq!(id0, 0);
        assert_eq!(cache.phys_key(id0), BIT);
        cache.insert(0, id0);
        assert_eq!(cache.lookup(&0), Some(BIT));

        for i in 1..MAX_G {
            let id = cache.reserve_id();
            assert_eq!(id, i as u64);
            cache.insert(i as u64, id);
        }
        assert_eq!(cache.len(), MAX_G);
        assert!(cache.lookup(&0).is_some()); // touch 0; 1 is now LRU victim

        let evicted_id = cache.reserve_id();
        assert_eq!(evicted_id, 1);
        assert!(cache.lookup(&1).is_none());
        assert!(!cache.should_capture(&1)); // must re-earn warmup
        assert!(!cache.should_capture(&1));
        assert!(cache.should_capture(&1));

        cache.recycle_id(evicted_id);
        assert_eq!(cache.reserve_id(), 1);
        cache.insert(99, 1);
        assert_eq!(cache.lookup(&99), Some(BIT | 1));

        cache.invalidate(&99);
        assert!(cache.lookup(&99).is_none());
        assert_eq!(cache.reserve_id(), 1);
    }

    #[test]
    fn disable_persists_across_seen_clear_and_recycles_id() {
        let mut cache = E2GraphCache::<u64>::new(4, 2, 8, 1u64 << 62);
        let id = cache.reserve_id();
        cache.insert(42, id);
        assert_eq!(cache.lookup(&42), Some((1u64 << 62) | id));

        cache.disable(42);
        assert!(cache.is_disabled(&42));
        assert!(cache.lookup(&42).is_none());
        assert!(!cache.should_capture(&42));
        // Recycled ID is handed right back.
        assert_eq!(cache.reserve_id(), id);

        // Overflow `seen` multiple times to trigger `seen.clear()`; key 42 MUST remain disabled.
        for k in 100..130u64 {
            let _ = cache.should_capture(&k);
            assert!(cache.seen_len() <= 8);
        }
        assert!(cache.is_disabled(&42));
        assert!(!cache.should_capture(&42));
        // Attempting to insert a disabled key recycles its ID without installing it.
        cache.insert(42, id);
        assert!(cache.lookup(&42).is_none());
        assert_eq!(cache.reserve_id(), id);
    }

    #[test]
    fn disjoint_key_bits_never_collide_across_shared_backend_caches() {
        let main = E2GraphCache::<u64>::new(16, 2, 128, 1u64 << 63);
        let draft = E2GraphCache::<u64>::new(16, 2, 128, 1u64 << 62);
        let ingest = E2GraphCache::<u64>::new(32, 2, 128, 1u64 << 61);
        assert_eq!(main.key_bit() & draft.key_bit(), 0);
        assert_eq!(main.key_bit() & ingest.key_bit(), 0);
        assert_eq!(draft.key_bit() & ingest.key_bit(), 0);
        for id in 0..16u64 {
            assert_ne!(main.phys_key(id), draft.phys_key(id));
            assert_ne!(main.phys_key(id), ingest.phys_key(id));
            assert_ne!(draft.phys_key(id), ingest.phys_key(id));
        }
    }

    #[test]
    fn insert_replacing_existing_key_recycles_old_phys_id() {
        let mut cache = E2GraphCache::<u64>::new(2, 0, 8, 1u64 << 63);
        let id0 = cache.reserve_id();
        let id1 = cache.reserve_id();
        assert_eq!((id0, id1), (0, 1));
        cache.insert(7, id0);
        // Replacing key 7 with `id1` must recycle `id0` rather than leaking it.
        cache.insert(7, id1);
        assert_eq!(cache.lookup(&7), Some((1u64 << 63) | id1));
        assert_eq!(cache.reserve_id(), id0);
        assert_eq!(cache.len(), 1);
    }

    #[test]
    fn double_recycle_id_does_not_duplicate_free_slot() {
        let mut cache = E2GraphCache::<u64>::new(2, 0, 8, 1u64 << 63);
        let id0 = cache.reserve_id();
        assert_eq!(id0, 0);
        cache.recycle_id(id0);
        cache.recycle_id(id0);
        // First reserve pops `id0`; second reserve must allocate fresh `1`, not `0` again.
        assert_eq!(cache.reserve_id(), 0);
        assert_eq!(cache.reserve_id(), 1);
    }
}
