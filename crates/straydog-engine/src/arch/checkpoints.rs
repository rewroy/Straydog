//! Shared in-memory checkpoint slot management for `Session<E: Engines>` architectures
//! (DeepSeek-V4.1, Inkling-2-Mini, Muse-Glimmer, and NemoChonk).

/// Default number of checkpoint slots kept in host memory (`STRAYDOG_CHECKPOINTS`, 2..=32).
pub const CHECKPOINTS: usize = 4;

/// Default host-memory budget shared across kept checkpoints (2 GiB; `STRAYDOG_CHECKPOINT_GIB`, 1..=64).
pub const CHECKPOINT_BYTES: u64 = 2 << 30;

/// Number of checkpoint slots kept in host memory ([`CHECKPOINTS`], or `STRAYDOG_CHECKPOINTS` in 2..=32).
pub fn checkpoint_slots() -> usize {
    std::env::var("STRAYDOG_CHECKPOINTS")
        .ok()
        .and_then(|value| value.trim().parse::<usize>().ok())
        .filter(|slots| (2..=32).contains(slots))
        .unwrap_or(CHECKPOINTS)
}

/// Parse `STRAYDOG_CHECKPOINT_GIB` (1..=64) into bytes when explicitly configured.
/// Each architecture applies its own default and bounds around this override.
pub fn checkpoint_gib_env() -> Option<u64> {
    std::env::var("STRAYDOG_CHECKPOINT_GIB")
        .ok()
        .and_then(|value| value.trim().parse::<u64>().ok())
        .filter(|gib| (1..=64).contains(gib))
        .map(|gib| gib << 30)
}

/// Checkpoints (slots with their bytes, oldest first and kept root slot last) that must be evicted
/// so a snapshot of `required` bytes fits within `cap`. Returns `None` when `required` alone
/// exceeds `cap`.
pub fn evictions(held: &[(usize, u64)], required: u64, cap: u64) -> Option<Vec<usize>> {
    if required > cap {
        return None;
    }
    let mut total = required + held.iter().map(|(_, bytes)| *bytes).sum::<u64>();
    let mut given_up = Vec::new();
    for &(slot, bytes) in held {
        if total <= cap {
            break;
        }
        total -= bytes;
        given_up.push(slot);
    }
    Some(given_up)
}

/// Generic host-memory checkpoint slot store parameterized by snapshot payload `T`.
///
/// Operations are split into planning (`plan_evictions`), eviction (`evict`), removal (`take`), and
/// registration (`insert`) so callers can preserve their architecture-specific save order:
/// - Evict before saving (DeepSeek-V4.1, Inkling-2-Mini), optionally reusing freed buffers and
///   synchronizing companion drafter state.
/// - Save incrementally against existing snapshots before evicting (Muse-Glimmer, NemoChonk).
pub struct CheckpointSlots<T> {
    saved: Vec<Option<T>>,
    order: Vec<usize>,
    kept: Option<usize>,
    budget: u64,
}

impl<T> CheckpointSlots<T> {
    /// Create `slots` empty checkpoint slots sharing a host-memory `budget` in bytes.
    pub fn new(slots: usize, budget: u64) -> Self {
        Self {
            saved: (0..slots).map(|_| None).collect(),
            order: Vec::new(),
            kept: None,
            budget,
        }
    }

    pub fn len(&self) -> usize {
        self.saved.len()
    }

    pub fn budget(&self) -> u64 {
        self.budget
    }

    pub fn set_budget(&mut self, bytes: u64) {
        self.budget = bytes;
    }

    pub fn set_kept(&mut self, slot: Option<usize>) {
        self.kept = slot;
    }

    pub fn holds(&self, slot: usize) -> bool {
        self.saved.get(slot).is_some_and(Option::is_some)
    }

    pub fn get(&self, slot: usize) -> Option<&T> {
        self.saved.get(slot).and_then(Option::as_ref)
    }

    pub fn get_mut(&mut self, slot: usize) -> Option<&mut T> {
        self.saved.get_mut(slot).and_then(Option::as_mut)
    }

    pub fn bytes_at(&self, slot: usize, size_of: impl Fn(&T) -> u64) -> u64 {
        self.get(slot).map_or(0, size_of)
    }

    pub fn iter(&self) -> impl Iterator<Item = &T> {
        self.saved.iter().flatten()
    }

    /// Remove and return the snapshot in `slot`, removing `slot` from the eviction order.
    pub fn take(&mut self, slot: usize) -> Option<T> {
        self.order.retain(|&held| held != slot);
        self.saved.get_mut(slot).and_then(Option::take)
    }

    /// Plan which held slots (excluding `exclude_slot`, oldest first with `kept` last) must be
    /// evicted to fit a snapshot of `required` bytes within `budget`. Does not mutate state.
    pub fn plan_evictions(
        &self,
        exclude_slot: usize,
        required: u64,
        size_of: impl Fn(&T) -> u64,
    ) -> Option<Vec<usize>> {
        let kept = self.kept.filter(|&k| k != exclude_slot);
        let held: Vec<(usize, u64)> = self
            .order
            .iter()
            .filter(|&&h| h != exclude_slot && Some(h) != kept)
            .chain(kept.iter().filter(|k| self.order.contains(k)))
            .map(|&h| (h, self.saved[h].as_ref().map_or(0, &size_of)))
            .collect();
        evictions(&held, required, self.budget)
    }

    /// Evict the planned `slots` in order, returning each `(slot, snapshot)` that was held.
    pub fn evict(&mut self, slots: &[usize]) -> Vec<(usize, T)> {
        let mut evicted = Vec::with_capacity(slots.len());
        for &slot in slots {
            self.order.retain(|&held| held != slot);
            if let Some(item) = self.saved.get_mut(slot).and_then(Option::take) {
                evicted.push((slot, item));
            }
        }
        evicted
    }

    /// Store `item` in `slot` and record `slot` as the most recently saved checkpoint.
    pub fn insert(&mut self, slot: usize, item: T) {
        self.order.retain(|&held| held != slot);
        self.saved[slot] = Some(item);
        self.order.push(slot);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Debug, Clone, PartialEq, Eq)]
    struct Stub {
        id: &'static str,
        bytes: u64,
    }

    impl Stub {
        fn new(id: &'static str, bytes: u64) -> Self {
            Self { id, bytes }
        }
        fn bytes(&self) -> u64 {
            self.bytes
        }
    }

    /// Eviction math moved from DeepSeek-V4.1 (`deepseek41/serve.rs`) and Inkling-2-Mini
    /// (`inkling2/mod.rs`): oldest slots are evicted until a new snapshot fits, and a single
    /// snapshot larger than the budget is rejected without evicting anything.
    #[test]
    fn evictions_drops_oldest_until_fit_and_rejects_oversized() {
        // DeepSeek full-context scenario (2 GiB budget, ~850 MiB full snapshot).
        let full = 850 << 20;
        let held = [(0, 700 << 20), (1, 300 << 20), (2, 300 << 20)];
        assert_eq!(evictions(&held, full, CHECKPOINT_BYTES), Some(vec![0]));
        assert_eq!(evictions(&held, 32 << 20, CHECKPOINT_BYTES), Some(vec![]));
        assert_eq!(evictions(&held, 1400 << 20, CHECKPOINT_BYTES), Some(vec![0]));
        assert_eq!(evictions(&held, CHECKPOINT_BYTES, CHECKPOINT_BYTES), Some(vec![0, 1, 2]));
        assert_eq!(evictions(&held, CHECKPOINT_BYTES + 1, CHECKPOINT_BYTES), None);

        // Inkling scenario: older turns evicted before root placed at the end of `held`.
        let ink_held = [(1, 400 << 20), (2, 500 << 20), (0, 400 << 20)];
        assert_eq!(
            evictions(&ink_held, 900 << 20, 1500 << 20),
            Some(vec![1, 2]),
            "evict older turns first, preserve kept root slot 0"
        );
        assert!(
            evictions(&ink_held, 2000 << 20, 1500 << 20).is_none(),
            "single snapshot over cap rejected"
        );
    }

    /// `kept` (conversation root) must always be ordered last for eviction even when it was saved
    /// first.
    #[test]
    fn kept_slot_is_evicted_last() {
        let mut slots = CheckpointSlots::new(4, 1000);
        slots.insert(0, Stub::new("root", 400));
        slots.set_kept(Some(0));
        slots.insert(1, Stub::new("turn1", 300));
        slots.insert(2, Stub::new("turn2", 300));

        // Need 500 bytes in slot 3 (total would be 1500 > 1000): evict turn1 (300) and turn2 (300)
        // to bring total to 900 <= 1000, preserving root slot 0 even though slot 0 is oldest.
        let plan = slots.plan_evictions(3, 500, Stub::bytes).expect("fits after evicting turns");
        assert_eq!(plan, vec![1, 2]);

        // If 700 bytes are needed, turns 1 & 2 aren't enough (700 + 400 = 1100 > 1000), so root
        // slot 0 is finally evicted last.
        let plan_all = slots.plan_evictions(3, 700, Stub::bytes).expect("fits after evicting all");
        assert_eq!(plan_all, vec![1, 2, 0]);
    }

    /// `evict` frees the planned slots and returns each `(slot, item)` in eviction order so
    /// callers can reuse snapshot allocations and clear companion drafter rings.
    #[test]
    fn evict_returns_evicted_slots_and_items_in_order() {
        let mut slots = CheckpointSlots::new(4, 1000);
        slots.insert(0, Stub::new("root", 300));
        slots.set_kept(Some(0));
        slots.insert(1, Stub::new("turn1", 350));
        slots.insert(2, Stub::new("turn2", 350));

        let plan = slots.plan_evictions(3, 600, Stub::bytes).unwrap();
        assert_eq!(plan, vec![1, 2]);
        let freed = slots.evict(&plan);
        assert_eq!(
            freed,
            vec![(1, Stub::new("turn1", 350)), (2, Stub::new("turn2", 350))]
        );
        assert!(slots.holds(0));
        assert!(!slots.holds(1));
        assert!(!slots.holds(2));

        slots.insert(3, Stub::new("turn3", 600));
        assert!(slots.holds(3));
        assert_eq!(slots.bytes_at(0, Stub::bytes), 300);
        assert_eq!(slots.bytes_at(3, Stub::bytes), 600);
    }

    /// Over-budget save vs over-budget import semantics:
    /// - Save clears the target slot (`take`) before planning, leaving all other slots intact when
    ///   `plan_evictions` returns `None`.
    /// - Import plans BEFORE mutating (`plan_evictions`), leaving EVERY slot (including the target
    ///   slot) untouched when `plan_evictions` returns `None`.
    #[test]
    fn over_budget_save_clears_target_only_while_import_leaves_all_intact() {
        // Import path: plan before mutating -> target slot 1 and sibling slot 0 stay untouched.
        let mut import_slots = CheckpointSlots::new(3, 1000);
        import_slots.insert(0, Stub::new("root", 400));
        import_slots.insert(1, Stub::new("turn1", 400));
        assert_eq!(import_slots.plan_evictions(1, 1001, Stub::bytes), None);
        assert_eq!(import_slots.get(0), Some(&Stub::new("root", 400)));
        assert_eq!(import_slots.get(1), Some(&Stub::new("turn1", 400)));

        // Save path: take target slot 1 first -> target slot 1 becomes empty, sibling slot 0 stays intact.
        let mut save_slots = CheckpointSlots::new(3, 1000);
        save_slots.insert(0, Stub::new("root", 400));
        save_slots.insert(1, Stub::new("turn1", 400));
        let taken = save_slots.take(1);
        assert_eq!(taken, Some(Stub::new("turn1", 400)));
        assert_eq!(save_slots.plan_evictions(1, 1001, Stub::bytes), None);
        assert_eq!(save_slots.get(0), Some(&Stub::new("root", 400)));
        assert!(!save_slots.holds(1));
    }
}
