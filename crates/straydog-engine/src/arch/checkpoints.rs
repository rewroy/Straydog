//! Shared in-memory checkpoint / `SessionStore` slot management for `Session<E: Engines>`
//! architectures (DeepSeek-V4.1, Inkling-2-Mini, Muse-Glimmer, and NemoChonk).

use std::collections::HashSet;

use crate::host::{S2_PRESSURE_BYTES, S2_RECOVER_BYTES};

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
    /// Most recent conversation's turn checkpoint: protected behind older entries (evicted just
    /// before `kept` root) so single-user (`N=1`) resumption survives transient RAM pressure.
    recent_turn: Option<usize>,
    /// Slots actively pinned by an in-flight session or a deferred `digest`-pinned save:
    /// never evicted under budget or RAM pressure until unpinned.
    pinned: HashSet<usize>,
    /// Hysteresis flag: enters RAM pressure below 4 GiB, recovers at >= 6 GiB.
    ram_pressure: bool,
    budget: u64,
}

impl<T> CheckpointSlots<T> {
    /// Create `slots` empty checkpoint slots sharing a host-memory `budget` in bytes.
    pub fn new(slots: usize, budget: u64) -> Self {
        Self {
            saved: (0..slots).map(|_| None).collect(),
            order: Vec::new(),
            kept: None,
            recent_turn: None,
            pinned: HashSet::new(),
            ram_pressure: false,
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

    pub fn set_recent_turn(&mut self, slot: Option<usize>) {
        self.recent_turn = slot;
    }

    pub fn pin(&mut self, slot: usize) {
        if slot < self.saved.len() {
            self.pinned.insert(slot);
        }
    }

    pub fn unpin(&mut self, slot: usize) {
        self.pinned.remove(&slot);
    }

    pub fn is_pinned(&self, slot: usize) -> bool {
        self.pinned.contains(&slot)
    }

    pub fn in_ram_pressure(&self) -> bool {
        self.ram_pressure
    }

    /// Update RAM-pressure hysteresis from [`crate::host::effective_available_bytes`]:
    /// - `None` (unknown) never triggers or clears pressure.
    /// - `Some(avail)` enters pressure below `S2_PRESSURE_BYTES` (4 GiB; `Some(0)` = max pressure)
    ///   and recovers at or above `S2_RECOVER_BYTES` (6 GiB).
    pub fn update_ram_pressure(&mut self, available: Option<u64>) -> bool {
        if let Some(avail) = available {
            if avail < S2_PRESSURE_BYTES {
                self.ram_pressure = true;
            } else if avail >= S2_RECOVER_BYTES {
                self.ram_pressure = false;
            }
        }
        self.ram_pressure
    }

    /// Pre-allocation guard for S2 offloads and temporary export buffers: refuses new S2 writes
    /// when under RAM pressure or when `required` would push available RAM below 4 GiB.
    pub fn can_accept_s2(&mut self, required: u64, available: Option<u64>) -> bool {
        if self.update_ram_pressure(available) {
            return false;
        }
        if let Some(avail) = available {
            if avail.saturating_sub(required) < S2_PRESSURE_BYTES {
                return false;
            }
        }
        true
    }

    /// Ordered eviction candidates (excluding `exclude_slot` and any `pinned` slots):
    /// oldest non-protected slots first -> `recent_turn` -> `kept` root last.
    fn eviction_order(&self, exclude_slot: Option<usize>) -> Vec<usize> {
        let kept = self.kept.filter(|&k| Some(k) != exclude_slot && !self.pinned.contains(&k));
        let recent = self
            .recent_turn
            .filter(|&r| Some(r) != exclude_slot && Some(r) != kept && !self.pinned.contains(&r));
        self.order
            .iter()
            .copied()
            .filter(|&h| Some(h) != exclude_slot && Some(h) != kept && Some(h) != recent && !self.pinned.contains(&h))
            .chain(recent.into_iter().filter(|r| self.order.contains(r)))
            .chain(kept.into_iter().filter(|k| self.order.contains(k)))
            .collect()
    }

    /// Evict non-pinned inactive slots under RAM pressure (`available < 4 GiB`) in priority order
    /// (oldest inactive first, `recent_turn` second-to-last, `kept` root last) until projected
    /// available RAM reaches `S2_PRESSURE_BYTES` or no evictable slots remain.
    pub fn evict_under_ram_pressure(
        &mut self,
        available: Option<u64>,
        size_of: impl Fn(&T) -> u64,
    ) -> Vec<(usize, T)> {
        self.update_ram_pressure(available);
        let Some(avail) = available else {
            return Vec::new();
        };
        if avail >= S2_PRESSURE_BYTES {
            return Vec::new();
        }
        let need = S2_PRESSURE_BYTES.saturating_sub(avail);
        let candidates = self.eviction_order(None);
        let mut to_evict = Vec::new();
        let mut freed = 0u64;
        for slot in candidates {
            if freed >= need {
                break;
            }
            let bytes = self.saved[slot].as_ref().map_or(0, &size_of);
            to_evict.push(slot);
            freed = freed.saturating_add(bytes);
        }
        self.evict(&to_evict)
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
        if self.recent_turn == Some(slot) {
            self.recent_turn = None;
        }
        self.saved.get_mut(slot).and_then(Option::take)
    }

    /// Plan which held slots (excluding `exclude_slot` and any `pinned` slots, oldest first with
    /// `recent_turn` second-to-last and `kept` last) must be evicted to fit a snapshot of
    /// `required` bytes within `budget`. Does not mutate state.
    pub fn plan_evictions(
        &self,
        exclude_slot: usize,
        required: u64,
        size_of: impl Fn(&T) -> u64,
    ) -> Option<Vec<usize>> {
        // Account for pinned slots that cannot be evicted.
        let pinned_bytes: u64 = self
            .order
            .iter()
            .filter(|&&h| h != exclude_slot && self.pinned.contains(&h))
            .map(|&h| self.saved[h].as_ref().map_or(0, &size_of))
            .sum();
        let evictable_cap = self.budget.checked_sub(pinned_bytes)?;
        let held: Vec<(usize, u64)> = self
            .eviction_order(Some(exclude_slot))
            .into_iter()
            .map(|h| (h, self.saved[h].as_ref().map_or(0, &size_of)))
            .collect();
        evictions(&held, required, evictable_cap)
    }

    /// Evict the planned `slots` in order, returning each `(slot, snapshot)` that was held.
    pub fn evict(&mut self, slots: &[usize]) -> Vec<(usize, T)> {
        let mut evicted = Vec::with_capacity(slots.len());
        for &slot in slots {
            self.order.retain(|&held| held != slot);
            if self.recent_turn == Some(slot) {
                self.recent_turn = None;
            }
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

    /// Pinned slots are never evicted; RAM pressure uses 4 GiB / 6 GiB hysteresis, treats
    /// `Some(0)` as max pressure and `None` as unknown, and evicts oldest -> `recent_turn` -> `kept`.
    #[test]
    fn ram_pressure_hysteresis_pinning_and_recent_turn_protection() {
        const GIB: u64 = 1 << 30;
        let mut slots = CheckpointSlots::new(4, 10 * GIB);
        slots.insert(0, Stub::new("root", 1 * GIB));
        slots.set_kept(Some(0));
        slots.insert(1, Stub::new("old_turn", 1 * GIB));
        slots.insert(2, Stub::new("pinned_slot", 1 * GIB));
        slots.pin(2);
        slots.insert(3, Stub::new("recent_turn", 1 * GIB));
        slots.set_recent_turn(Some(3));

        // Unknown RAM (`None`) must not fire pressure or evict anything.
        assert!(slots.evict_under_ram_pressure(None, Stub::bytes).is_empty());
        assert!(!slots.in_ram_pressure());
        assert!(slots.can_accept_s2(1 * GIB, None));

        // 5 GiB available (not pressured yet): accepts 512 MiB (leaves 4.5 GiB >= 4 GiB),
        // refuses 2 GiB (would drop to 3 GiB < 4 GiB).
        assert!(slots.can_accept_s2(512 << 20, Some(5 * GIB)));
        assert!(!slots.can_accept_s2(2 * GIB, Some(5 * GIB)));

        // Drop to 3.5 GiB (< 4 GiB): enters pressure, evicts old_turn (1 GiB) first, leaving
        // pinned_slot, recent_turn, and root intact.
        let evicted = slots.evict_under_ram_pressure(Some(3 * GIB + (512 << 20)), Stub::bytes);
        assert_eq!(evicted, vec![(1, Stub::new("old_turn", 1 * GIB))]);
        assert!(slots.in_ram_pressure());
        assert!(slots.holds(0) && slots.holds(2) && slots.holds(3));

        // At 5 GiB (between 4 and 6 GiB): stays in RAM pressure due to hysteresis -> refuses S2.
        assert!(!slots.can_accept_s2(100, Some(5 * GIB)));
        // At 6 GiB: recovers from RAM pressure.
        assert!(slots.can_accept_s2(1 * GIB, Some(6 * GIB)));
        assert!(!slots.in_ram_pressure());

        // `Some(0)` (cgroup exhausted) is max pressure: evicts recent_turn then root, NEVER pinned_slot!
        let evicted_all = slots.evict_under_ram_pressure(Some(0), Stub::bytes);
        assert_eq!(
            evicted_all,
            vec![(3, Stub::new("recent_turn", 1 * GIB)), (0, Stub::new("root", 1 * GIB))]
        );
        assert!(slots.holds(2), "pinned slot must survive even maximum RAM pressure");
    }
}
