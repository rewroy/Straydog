//! Full-attention 13-layer `SharedPaged` KV page pool manager for Muse-Glimmer-1.5-30B (Stage S4 + M3).
//!
//! Manages physical 256-token KV pages shared across all concurrent slots while preserving:
//! - **Invariant A**: Dynamic pool sizing from configured `context` (supports up to 1M = 4,096 pages).
//! - **Invariant B**: Admission-time unique physical-page reservation + oldest-slot deadlock immunity
//!   + preemption victim selection.
//! - **Deferred free**: Freed physical pages (and aborted 2-phase CoW `dst` pages) remain quarantined
//!   until GPU stream sync completes.
//! - **2-phase Copy-on-Write (M3a)**: `prepare_cow_plan` allocates only `dst` pages from `free_list`
//!   without mutating `refcounts` / `slot_pages` / reservations, builds a provisional host page table,
//!   and commits (`commit_cow_plan`) only after GPU `muse_kv_copy_page` and page-table upload succeed.
//!   On failure, `abort_cow_plan` quarantines every allocated `dst` page in `deferred_free` and sets
//!   sticky `table_dirty = true` on the slot.
//! - **Sticky per-slot `table_dirty` (M3a)**: Never cleared until GPU page-table upload succeeds on
//!   every shard; retried before any subsequent GPU access.
//! - **Unique physical-page accounting for CoW Prefix Sharing (M3b)**:
//!   `committed_physical_pages() == unique_materialized + sum(future_pages) <= total_pages`.
//!   Zero-copy prefix sharing increments `refcount` without increasing `unique_materialized`; releasing
//!   a sharing source automatically keeps the physical-page charge on remaining holders; CoW writes
//!   into shared pages atomically verify and charge the `+need_cow` unique physical pages.
//! - **PartLink retry idempotency**: Re-calling `prepare_cow_plan` for already-mapped private pages
//!   reuses them with zero allocation.
//! - **DMA coalescing**: Groups contiguous physical page runs for snapshot D2H / restore H2D.

pub const MUSE_KV_PAGE_SIZE: usize = 256;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SlotReservation {
    /// Total logical page ceiling (`slot_pages[slot].len() + future_pages`).
    pub reserved_pages: usize,
    /// Unmaterialized future logical pages reserved beyond currently materialized pages.
    pub future_pages: usize,
    pub bounded: bool,
    pub admitted_seq: u64,
}

/// 2-phase CoW / allocation plan produced by [`PagedKvPool::prepare_cow_plan`].
///
/// While in flight, `new_pages` and `cow_copies`'s `dst` pages have been popped from `free_list`
/// (counted in `in_flight_dst_pages`), while `refcounts`, `slot_pages`, and reservations remain
/// untouched until [`PagedKvPool::commit_cow_plan`] or [`PagedKvPool::abort_cow_plan`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CowWritePlan {
    pub slot: usize,
    /// Newly allocated physical pages for logical pages `[prev_len .. prev_len + new_pages.len())`.
    pub new_pages: Vec<u32>,
    /// `(logical_page, src_phys, dst_phys)` copies that must run on GPU before updating the page table.
    pub cow_copies: Vec<(usize, u32, u32)>,
    /// True if `slot`'s GPU page table must be uploaded (plan modifies mappings or slot was sticky-dirty).
    pub table_dirty: bool,
    /// Provisional host page table (`max_logical_pages` entries) to upload when `table_dirty` is true.
    pub provisional_table: Vec<i32>,
    /// Number of `slot`'s `future_pages` consumed by this plan's allocations (`new_pages` + `cow_copies`).
    consumed_future_pages: usize,
}

impl CowWritePlan {
    pub fn has_allocations(&self) -> bool {
        !self.new_pages.is_empty() || !self.cow_copies.is_empty()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PhysicalRun {
    pub phys_row_start: usize,
    pub logical_row_start: usize,
    pub rows: usize,
}

#[derive(Clone, Debug)]
pub struct PagedKvPool {
    total_pages: usize,
    max_logical_pages: usize,
    page_size: usize,
    free_list: Vec<u32>,
    refcounts: Vec<u32>,
    deferred_free: Vec<(u64, u32)>,
    current_epoch: u64,
    completed_epoch: u64,
    next_admit_seq: u64,
    slot_pages: Vec<Vec<u32>>,
    slot_reservations: Vec<SlotReservation>,
    slot_table_dirty: Vec<bool>,
    /// Exact count of physical pages with `refcounts[p] > 0`.
    unique_materialized: usize,
    /// Exact sum of `slot_reservations[s].future_pages` across all slots.
    total_future_pages: usize,
    /// Physical pages currently popped by an uncommitted [`CowWritePlan`].
    in_flight_dst_pages: usize,
}

impl PagedKvPool {
    /// Create a new `SharedPaged` pool covering `total_pages` physical pages for `total_slots` slots
    /// and a per-slot logical context ceiling of `context` tokens (up to 1M = 4,096 pages).
    pub fn new(total_slots: usize, context: usize, total_pages: usize) -> Result<Self, String> {
        let page_size = MUSE_KV_PAGE_SIZE;
        let max_logical_pages = context.div_ceil(page_size).max(1);
        if total_slots == 0 {
            return Err("PagedKvPool requires at least 1 slot".into());
        }
        if total_pages < max_logical_pages {
            return Err(format!(
                "PagedKvPool total_pages={total_pages} < max_logical_pages={max_logical_pages} for context={context}"
            ));
        }
        if total_pages > i32::MAX as usize {
            return Err(format!("PagedKvPool total_pages={total_pages} overflows i32"));
        }
        // Push in reverse so `pop()` hands out pages 0, 1, 2, ... sequentially (maximizes DMA coalescing!).
        let free_list: Vec<u32> = (0..total_pages as u32).rev().collect();
        Ok(Self {
            total_pages,
            max_logical_pages,
            page_size,
            free_list,
            refcounts: vec![0; total_pages],
            deferred_free: Vec::new(),
            current_epoch: 1,
            completed_epoch: 0,
            next_admit_seq: 1,
            slot_pages: vec![Vec::new(); total_slots],
            slot_reservations: vec![SlotReservation::default(); total_slots],
            slot_table_dirty: vec![false; total_slots],
            unique_materialized: 0,
            total_future_pages: 0,
            in_flight_dst_pages: 0,
        })
    }

    pub fn total_pages(&self) -> usize {
        self.total_pages
    }

    pub fn total_rows(&self) -> usize {
        self.total_pages * self.page_size
    }

    pub fn max_logical_pages(&self) -> usize {
        self.max_logical_pages
    }

    pub fn page_size(&self) -> usize {
        self.page_size
    }

    pub fn free_pages_now(&self) -> usize {
        self.free_list.len()
    }

    pub fn deferred_pages_count(&self) -> usize {
        self.deferred_free.len()
    }

    pub fn unique_materialized_pages(&self) -> usize {
        self.unique_materialized
    }

    /// Total physical pages currently committed across all slots:
    /// `unique_materialized_pages + sum(slot.future_pages)`.
    /// Equals `sum(slot.reserved_pages)` whenever no physical pages are shared.
    pub fn committed_physical_pages(&self) -> usize {
        self.unique_materialized + self.total_future_pages
    }

    /// Alias preserved for stats callers: returns committed unique physical pages.
    pub fn total_reserved_pages(&self) -> usize {
        self.committed_physical_pages()
    }

    pub fn in_flight_dst_pages(&self) -> usize {
        self.in_flight_dst_pages
    }

    pub fn slot_materialized_pages(&self, slot: usize) -> usize {
        self.slot_pages.get(slot).map_or(0, Vec::len)
    }

    pub fn slot_private_pages(&self, slot: usize) -> usize {
        self.slot_pages
            .get(slot)
            .map_or(0, |pages| pages.iter().filter(|&&p| self.refcounts[p as usize] == 1).count())
    }

    pub fn slot_has_shared_pages(&self, slot: usize) -> bool {
        self.slot_pages
            .get(slot)
            .is_some_and(|pages| pages.iter().any(|&p| self.refcounts[p as usize] > 1))
    }

    pub fn slot_reservation(&self, slot: usize) -> SlotReservation {
        self.slot_reservations.get(slot).copied().unwrap_or_default()
    }

    pub fn page_refcount(&self, phys: u32) -> u32 {
        self.refcounts.get(phys as usize).copied().unwrap_or(0)
    }

    pub fn is_table_dirty(&self, slot: usize) -> bool {
        self.slot_table_dirty.get(slot).copied().unwrap_or(false)
    }

    pub fn mark_table_dirty(&mut self, slot: usize) {
        if let Some(flag) = self.slot_table_dirty.get_mut(slot) {
            *flag = true;
        }
    }

    pub fn clear_table_dirty(&mut self, slot: usize) {
        if let Some(flag) = self.slot_table_dirty.get_mut(slot) {
            *flag = false;
        }
    }

    fn sync_slot_reserved_pages(&mut self, slot: usize) {
        let mat = self.slot_pages[slot].len();
        let fut = self.slot_reservations[slot].future_pages;
        self.slot_reservations[slot].reserved_pages = mat + fut;
    }

    fn set_slot_future_pages(&mut self, slot: usize, new_future: usize) {
        let old = self.slot_reservations[slot].future_pages;
        self.total_future_pages = self.total_future_pages - old + new_future;
        self.slot_reservations[slot].future_pages = new_future;
        self.sync_slot_reserved_pages(slot);
    }

    pub fn bump_epoch(&mut self) -> u64 {
        self.current_epoch = self.current_epoch.wrapping_add(1).max(1);
        self.current_epoch
    }

    /// Reclaim deferred-free pages whose GPU fence epoch `<= completed_epoch`.
    pub fn reclaim_up_to(&mut self, completed_epoch: u64) -> usize {
        self.completed_epoch = self.completed_epoch.max(completed_epoch);
        let mut reclaimed = 0usize;
        let mut i = 0usize;
        while i < self.deferred_free.len() {
            if self.deferred_free[i].0 <= self.completed_epoch {
                let (_, phys) = self.deferred_free.swap_remove(i);
                debug_assert_eq!(self.refcounts[phys as usize], 0);
                self.free_list.push(phys);
                reclaimed += 1;
            } else {
                i += 1;
            }
        }
        reclaimed
    }

    /// Reclaim all deferred-free pages after an explicit GPU stream synchronization (`devices_settle`).
    pub fn reclaim_all_synced(&mut self) -> usize {
        let ep = self.current_epoch;
        self.reclaim_up_to(ep)
    }

    /// Count distinct physical pages referenced by at least one slot in `slots`.
    fn unique_pages_of_slots(&self, slots: &[usize], extra_slot: Option<usize>) -> usize {
        let mut seen = vec![false; self.total_pages];
        let mut count = 0usize;
        for &s in slots.iter().chain(extra_slot.iter()) {
            if let Some(pages) = self.slot_pages.get(s) {
                for &p in pages {
                    let idx = p as usize;
                    if !seen[idx] {
                        seen[idx] = true;
                        count += 1;
                    }
                }
            }
        }
        count
    }

    /// Check whether `required_tokens` could be reserved once all non-active slots' reservations
    /// are reclaimed (without mutating any slot), using exact unique physical-page accounting.
    pub fn can_reserve_with_active(&self, required_tokens: usize, active_slots: &[usize]) -> bool {
        let req_pages = required_tokens.div_ceil(self.page_size).min(self.max_logical_pages);
        let active_unique = self.unique_pages_of_slots(active_slots, None);
        let active_future: usize = active_slots
            .iter()
            .copied()
            .filter_map(|s| self.slot_reservations.get(s))
            .map(|r| r.future_pages)
            .sum();
        active_unique
            .saturating_add(active_future)
            .saturating_add(req_pages)
            <= self.total_pages
    }

    /// Check whether `required_tokens` could be reserved while pinning `src_slot` and zero-copy
    /// sharing `shared_full_pages` from `src_slot` (paying only `req_pages - shared_full_pages` delta).
    pub fn can_reserve_with_active_sharing(
        &self,
        required_tokens: usize,
        active_slots: &[usize],
        src_slot: usize,
        shared_full_pages: usize,
    ) -> bool {
        let Some(src_pages) = self.slot_pages.get(src_slot) else {
            return false;
        };
        if shared_full_pages == 0 || shared_full_pages > src_pages.len() {
            return false;
        }
        let req_pages = required_tokens.div_ceil(self.page_size).min(self.max_logical_pages);
        let delta_pages = req_pages.saturating_sub(shared_full_pages);
        let kept_unique = self.unique_pages_of_slots(active_slots, Some(src_slot));
        // If `src_slot` is already in `active_slots`, its `future_pages` is included once;
        // if `src_slot` is a `Kept` slot, its `future_pages` is 0 (shrunk on finish).
        let src_in_active = active_slots.contains(&src_slot);
        let kept_future: usize = active_slots
            .iter()
            .copied()
            .filter_map(|s| self.slot_reservations.get(s))
            .map(|r| r.future_pages)
            .sum::<usize>()
            + if src_in_active {
                0
            } else {
                self.slot_reservations.get(src_slot).map_or(0, |r| r.future_pages)
            };
        kept_unique
            .saturating_add(kept_future)
            .saturating_add(delta_pages)
            <= self.total_pages
    }

    /// Check whether `required_tokens` could be reserved on `slot` while keeping `keep_intact_pages`
    /// of `slot`'s already-materialized prefix pages intact in-place (handling live extensions and
    /// active-slot loop/void retries whose intact prefix shares physical pages with `active_slots`).
    pub fn can_reserve_keeping_slot_prefix(
        &self,
        slot: usize,
        required_tokens: usize,
        active_slots: &[usize],
        keep_intact_pages: usize,
    ) -> bool {
        let Some(slot_pages) = self.slot_pages.get(slot) else {
            return false;
        };
        let keep = keep_intact_pages.min(slot_pages.len());
        if keep == 0 {
            return self.can_reserve_with_active(required_tokens, active_slots);
        }
        let req_pages = required_tokens.div_ceil(self.page_size).min(self.max_logical_pages);
        let mut active_seen = vec![false; self.total_pages];
        let mut active_unique = 0usize;
        for &s in active_slots {
            if s == slot {
                continue;
            }
            if let Some(pages) = self.slot_pages.get(s) {
                for &p in pages {
                    let idx = p as usize;
                    if !active_seen[idx] {
                        active_seen[idx] = true;
                        active_unique += 1;
                    }
                }
            }
        }
        // Any distinct physical page in `slot`'s intact prefix `[0..keep)` that is already referenced
        // by `active_slots` requires 0 additional physical pages beyond `active_unique`.
        let mut shared_with_active = 0usize;
        let mut counted_slot = vec![false; self.total_pages];
        for &p in &slot_pages[..keep] {
            let idx = p as usize;
            if active_seen[idx] && !counted_slot[idx] {
                counted_slot[idx] = true;
                shared_with_active += 1;
            }
        }
        let active_future: usize = active_slots
            .iter()
            .copied()
            .filter(|&s| s != slot)
            .filter_map(|s| self.slot_reservations.get(s))
            .map(|r| r.future_pages)
            .sum();
        let needed_new_unique = req_pages.saturating_sub(shared_with_active);
        active_unique
            .saturating_add(active_future)
            .saturating_add(needed_new_unique)
            <= self.total_pages
    }

    /// Reserve logical page budget for `slot` when `slot` is keeping `keep_intact_pages` of its own
    /// materialized prefix intact in-place (live extension, step mark, or active-slot loop/void
    /// retry onto an intact checkpoint). Discounts both all kept pages (`..keep_intact_pages`,
    /// shared or private) AND any private pages beyond `keep_intact_pages`.
    pub fn reserve_slot_keeping_prefix(
        &mut self,
        slot: usize,
        required_tokens: usize,
        keep_intact_pages: usize,
        bounded: bool,
        fresh_admit: bool,
    ) -> Result<bool, String> {
        if slot >= self.slot_pages.len() {
            return Err(format!("PagedKvPool::reserve_slot_keeping_prefix out of range: {slot}"));
        }
        let req_pages = required_tokens.div_ceil(self.page_size).min(self.max_logical_pages);
        let pages = &self.slot_pages[slot];
        let keep = keep_intact_pages.min(pages.len());
        let trailing_private = pages[keep..]
            .iter()
            .filter(|&&p| self.refcounts[p as usize] == 1)
            .count();
        let discount = keep + trailing_private;
        let target_future = req_pages.saturating_sub(discount);
        let old_future = self.slot_reservations[slot].future_pages;
        let next_committed = self
            .committed_physical_pages()
            .saturating_sub(old_future)
            .saturating_add(target_future);
        if next_committed > self.total_pages {
            return Ok(false);
        }
        self.set_slot_future_pages(slot, target_future);
        let res = &mut self.slot_reservations[slot];
        res.bounded = bounded;
        if fresh_admit || res.admitted_seq == 0 {
            res.admitted_seq = self.next_admit_seq;
            self.next_admit_seq += 1;
        }
        Ok(true)
    }

    /// Reserve logical page budget for `slot` at admission (or when growing an active request).
    ///
    /// When `fresh_admit` is true (a new request entering `slot`), discounts only `slot`'s currently
    /// **private** (`refcount == 1`) pages so that if `resume()` clears old shared pages, `slot`
    /// never becomes under-reserved; also stamps a fresh monotonic `admitted_seq`.
    /// When `fresh_admit` is false (growing or tightening an active slot after `resume()`), discounts
    /// all of `slot`'s currently materialized pages (including shared prefix pages).
    pub fn reserve_slot(
        &mut self,
        slot: usize,
        required_tokens: usize,
        bounded: bool,
        fresh_admit: bool,
    ) -> Result<bool, String> {
        if slot >= self.slot_pages.len() {
            return Err(format!("PagedKvPool::reserve_slot out of range: {slot}"));
        }
        let req_pages = required_tokens.div_ceil(self.page_size).min(self.max_logical_pages);
        let discount = if fresh_admit {
            self.slot_private_pages(slot)
        } else {
            self.slot_pages[slot].len()
        };
        let target_future = req_pages.saturating_sub(discount);
        let old_future = self.slot_reservations[slot].future_pages;
        let next_committed = self
            .committed_physical_pages()
            .saturating_sub(old_future)
            .saturating_add(target_future);
        if next_committed > self.total_pages {
            return Ok(false);
        }
        self.set_slot_future_pages(slot, target_future);
        let res = &mut self.slot_reservations[slot];
        res.bounded = bounded;
        if fresh_admit || res.admitted_seq == 0 {
            res.admitted_seq = self.next_admit_seq;
            self.next_admit_seq += 1;
        }
        Ok(true)
    }

    /// Reserve only the delta (`req_pages - shared_full_pages`) for `slot` prior to zero-copy prefix
    /// sharing from `src_slot`. Discounts `slot`'s own currently private pages (`refcount == 1`),
    /// which will be freed when `clear_slot_pages` runs during restore.
    pub fn reserve_slot_for_share(
        &mut self,
        slot: usize,
        required_tokens: usize,
        src_slot: usize,
        shared_full_pages: usize,
        bounded: bool,
        fresh_admit: bool,
    ) -> Result<bool, String> {
        if slot >= self.slot_pages.len() || src_slot >= self.slot_pages.len() || slot == src_slot {
            return Err(format!(
                "PagedKvPool::reserve_slot_for_share invalid slots: dst={slot}, src={src_slot}"
            ));
        }
        if shared_full_pages == 0 || shared_full_pages > self.slot_pages[src_slot].len() {
            return Ok(false);
        }
        let req_pages = required_tokens.div_ceil(self.page_size).min(self.max_logical_pages);
        let delta_pages = req_pages.saturating_sub(shared_full_pages);
        // Any private pages currently sitting in `slot` (e.g. a Kept slot being replaced) are
        // already counted in `unique_materialized` and will be freed before sharing attaches.
        let old_priv = self.slot_private_pages(slot);
        let target_future = delta_pages.saturating_sub(old_priv);
        let old_future = self.slot_reservations[slot].future_pages;
        let next_committed = self
            .committed_physical_pages()
            .saturating_sub(old_future)
            .saturating_add(target_future);
        if next_committed > self.total_pages {
            return Ok(false);
        }
        self.set_slot_future_pages(slot, target_future);
        let res = &mut self.slot_reservations[slot];
        res.bounded = bounded;
        if fresh_admit || res.admitted_seq == 0 {
            res.admitted_seq = self.next_admit_seq;
            self.next_admit_seq += 1;
        }
        Ok(true)
    }

    /// Release `slot`'s admission reservation & `admitted_seq` (called when a slot transitions to `Free`).
    pub fn release_slot_reservation(&mut self, slot: usize) {
        if slot >= self.slot_reservations.len() {
            return;
        }
        self.set_slot_future_pages(slot, 0);
        self.slot_reservations[slot].bounded = false;
        self.slot_reservations[slot].admitted_seq = 0;
    }

    /// Release `slot`'s future reservation headroom down to its currently materialized pages (e.g. when
    /// a request finishes and enters `Kept` state).
    pub fn shrink_reservation_to_materialized(&mut self, slot: usize) {
        if slot >= self.slot_pages.len() {
            return;
        }
        self.set_slot_future_pages(slot, 0);
        self.slot_reservations[slot].bounded = true;
    }

    /// Choose the newest preemptible active slot other than `requester_slot`, NEVER selecting the
    /// oldest active slot (`min admitted_seq`) so forward progress is strictly guaranteed (zero deadlock).
    pub fn select_preemption_victim(
        &self,
        requester_slot: usize,
        active_slots: &[usize],
    ) -> Option<usize> {
        if active_slots.len() <= 1 {
            return None;
        }
        let oldest = active_slots
            .iter()
            .copied()
            .filter(|&s| s < self.slot_reservations.len() && self.slot_reservations[s].admitted_seq > 0)
            .min_by_key(|&s| self.slot_reservations[s].admitted_seq);
        active_slots
            .iter()
            .copied()
            .filter(|&s| {
                s != requester_slot
                    && Some(s) != oldest
                    && s < self.slot_reservations.len()
                    && (self.slot_reservations[s].reserved_pages > 0 || !self.slot_pages[s].is_empty())
            })
            .max_by_key(|&s| self.slot_reservations[s].admitted_seq)
    }

    /// Free all materialized pages owned by `slot` (quarantined in `deferred_free` at `current_epoch`)
    /// while **preserving** `slot`'s physical reservation budget & `admitted_seq`:
    /// - Private pages (`refcount` 1 -> 0) reduce `unique_materialized` by 1 and convert 1-for-1 into
    ///   `future_pages` if `slot` has an active admission (`admitted_seq > 0`), preserving P1-1.
    /// - Shared pages (`refcount` >= 2 -> >= 1) stay charged to remaining holders in `unique_materialized`,
    ///   keeping `committed_physical_pages` unchanged and automatically transferring ownership.
    pub fn clear_slot_pages(&mut self, slot: usize) -> bool {
        if slot >= self.slot_pages.len() {
            return false;
        }
        let had_pages = !self.slot_pages[slot].is_empty();
        if had_pages {
            let epoch = self.bump_epoch();
            let mut freed_private = 0usize;
            for phys in self.slot_pages[slot].drain(..) {
                let rc = &mut self.refcounts[phys as usize];
                debug_assert!(*rc > 0);
                *rc -= 1;
                if *rc == 0 {
                    self.unique_materialized -= 1;
                    self.deferred_free.push((epoch, phys));
                    freed_private += 1;
                }
            }
            if self.slot_reservations[slot].admitted_seq > 0 && freed_private > 0 {
                let new_future = self.slot_reservations[slot].future_pages + freed_private;
                self.set_slot_future_pages(slot, new_future);
            } else {
                self.sync_slot_reserved_pages(slot);
            }
            self.slot_table_dirty[slot] = true;
        }
        had_pages
    }

    /// Free all pages owned by `slot` (quarantined in `deferred_free`) AND clear its reservation.
    /// Does NOT touch any other slot's pages or zero the shared pool!
    pub fn reset_slot(&mut self, slot: usize) -> bool {
        let had_pages = self.clear_slot_pages(slot);
        self.release_slot_reservation(slot);
        had_pages
    }

    /// Truncate `slot` back to `keep_tokens` (e.g., on rewind or failed pass rollback), releasing any
    /// trailing logical pages above `keep_tokens.div_ceil(page_size)` into `deferred_free`.
    /// Private freed pages convert back into `future_pages` when `slot` has an active admission;
    /// still-shared pages remain charged to remaining holders.
    pub fn truncate_slot(&mut self, slot: usize, keep_tokens: usize) -> bool {
        if slot >= self.slot_pages.len() {
            return false;
        }
        let keep_pages = keep_tokens.div_ceil(self.page_size);
        if self.slot_pages[slot].len() <= keep_pages {
            return false;
        }
        let epoch = self.bump_epoch();
        let mut freed_private = 0usize;
        for phys in self.slot_pages[slot].drain(keep_pages..) {
            let rc = &mut self.refcounts[phys as usize];
            debug_assert!(*rc > 0);
            *rc -= 1;
            if *rc == 0 {
                self.unique_materialized -= 1;
                self.deferred_free.push((epoch, phys));
                freed_private += 1;
            }
        }
        if self.slot_reservations[slot].admitted_seq > 0 && freed_private > 0 {
            let new_future = self.slot_reservations[slot].future_pages + freed_private;
            self.set_slot_future_pages(slot, new_future);
        } else {
            self.sync_slot_reserved_pages(slot);
        }
        self.slot_table_dirty[slot] = true;
        true
    }

    /// Share (zero-copy via `refcount++`) the first `shared_pages` logical pages from `src_slot`
    /// into `dst_slot` (must be empty). Does NOT increase `unique_materialized`.
    /// Marks `dst_slot` `table_dirty = true`.
    pub fn share_prefix_pages(&mut self, src_slot: usize, dst_slot: usize, shared_pages: usize) -> Result<(), String> {
        if src_slot >= self.slot_pages.len() || dst_slot >= self.slot_pages.len() || src_slot == dst_slot {
            return Err("PagedKvPool::share_prefix_pages invalid slots".into());
        }
        if !self.slot_pages[dst_slot].is_empty() {
            return Err("PagedKvPool::share_prefix_pages requires empty destination slot".into());
        }
        if shared_pages > self.slot_pages[src_slot].len() {
            return Err(format!(
                "PagedKvPool::share_prefix_pages requested {shared_pages} > src_slot({src_slot}) len {}",
                self.slot_pages[src_slot].len()
            ));
        }
        let pages: Vec<u32> = self.slot_pages[src_slot][..shared_pages].to_vec();
        for &p in &pages {
            debug_assert!(self.refcounts[p as usize] > 0);
            self.refcounts[p as usize] += 1;
        }
        self.slot_pages[dst_slot] = pages;
        self.sync_slot_reserved_pages(dst_slot);
        self.slot_table_dirty[dst_slot] = true;
        Ok(())
    }

    /// Phase 1 of 2-phase CoW / allocation (`M3a`):
    /// - Validates `[pos0, pos1)` and checks both unique physical-page budget and `free_list`.
    /// - Pops ONLY the fresh `dst` pages (`new_pages` + `cow_copies`'s `dst_phys`) from `free_list`.
    /// - Leaves `refcounts`, `slot_pages`, `unique_materialized`, and `slot_reservations` UNCHANGED.
    /// - Builds `provisional_table` reflecting the post-commit mapping whenever `table_dirty` is true.
    ///
    /// Caller MUST finish with either [`Self::commit_cow_plan`] (after GPU copies + table upload
    /// succeed) or [`Self::abort_cow_plan`] (on any GPU error).
    pub fn prepare_cow_plan(
        &mut self,
        slot: usize,
        pos0: usize,
        pos1: usize,
    ) -> Result<CowWritePlan, String> {
        if slot >= self.slot_pages.len() {
            return Err(format!("PagedKvPool::prepare_cow_plan invalid slot {slot}"));
        }
        if pos1 <= pos0 {
            let dirty = self.slot_table_dirty[slot];
            return Ok(CowWritePlan {
                slot,
                new_pages: Vec::new(),
                cow_copies: Vec::new(),
                table_dirty: dirty,
                provisional_table: if dirty { self.build_host_page_table(slot) } else { Vec::new() },
                consumed_future_pages: 0,
            });
        }
        let first_lp = pos0 / self.page_size;
        let last_lp = (pos1 - 1) / self.page_size;
        if last_lp >= self.max_logical_pages {
            return Err(format!(
                "PagedKvPool write [{pos0}..{pos1}) exceeds max_logical_pages={}",
                self.max_logical_pages
            ));
        }

        let cur_len = self.slot_pages[slot].len();
        let need_new = (last_lp + 1).saturating_sub(cur_len);
        let mut cow_lps: Vec<(usize, u32)> = Vec::new();
        if cur_len > 0 {
            for lp in first_lp..=last_lp.min(cur_len - 1) {
                let p = self.slot_pages[slot][lp];
                if self.refcounts[p as usize] > 1 {
                    cow_lps.push((lp, p));
                }
            }
        }
        let need_cow = cow_lps.len();
        let total_needed = need_new + need_cow;
        if total_needed == 0 {
            let dirty = self.slot_table_dirty[slot];
            return Ok(CowWritePlan {
                slot,
                new_pages: Vec::new(),
                cow_copies: Vec::new(),
                table_dirty: dirty,
                provisional_table: if dirty { self.build_host_page_table(slot) } else { Vec::new() },
                consumed_future_pages: 0,
            });
        }

        // Unique physical-page budget check BEFORE popping any pages:
        // Both fresh logical pages (`need_new`) and CoW splits (`need_cow`, where `src` remains
        // held by another slot) add `+1` to `unique_materialized`. Up to `avail_future` of those
        // physical pages are already accounted for in `slot`'s `future_pages` reservation; only
        // the excess (`committed_delta`) adds to `committed_physical_pages`.
        let avail_future = self.slot_reservations[slot].future_pages;
        let consumed_future_pages = total_needed.min(avail_future);
        let committed_delta = total_needed - consumed_future_pages;
        if committed_delta > 0 && self.committed_physical_pages().saturating_add(committed_delta) > self.total_pages {
            return Err(format!(
                "PagedKvPool reservation limit exceeded: slot {slot} needs +{committed_delta} physical pages \
                 (new={need_new}, cow={need_cow}, avail_future={avail_future}, committed={}/{})",
                self.committed_physical_pages(),
                self.total_pages
            ));
        }
        if self.free_list.len() < total_needed {
            return Err(format!(
                "PagedKvPool exhausted: need {total_needed} physical pages (free={}, deferred={})",
                self.free_list.len(),
                self.deferred_free.len()
            ));
        }

        // Pop ONLY destination physical pages; keep `refcounts`, `slot_pages`, `slot_reservations` untouched!
        let mut new_pages = Vec::with_capacity(need_new);
        for _ in 0..need_new {
            let phys = self.free_list.pop().unwrap();
            debug_assert_eq!(self.refcounts[phys as usize], 0);
            new_pages.push(phys);
        }
        let mut cow_copies = Vec::with_capacity(need_cow);
        for (lp, src_p) in cow_lps {
            let dst_p = self.free_list.pop().unwrap();
            debug_assert_eq!(self.refcounts[dst_p as usize], 0);
            cow_copies.push((lp, src_p, dst_p));
        }
        self.in_flight_dst_pages += total_needed;

        // Build provisional GPU page table directly from current `slot_pages[slot]` + this plan.
        let mut provisional_table = self.build_host_page_table(slot);
        for (idx, &phys) in new_pages.iter().enumerate() {
            provisional_table[cur_len + idx] = phys as i32;
        }
        for &(lp, _src, dst) in &cow_copies {
            provisional_table[lp] = dst as i32;
        }

        Ok(CowWritePlan {
            slot,
            new_pages,
            cow_copies,
            table_dirty: true,
            provisional_table,
            consumed_future_pages,
        })
    }

    /// Phase 2a: commit a prepared [`CowWritePlan`] AFTER GPU CoW copies and GPU page-table upload
    /// have succeeded on every shard.
    pub fn commit_cow_plan(&mut self, plan: CowWritePlan) {
        let slot = plan.slot;
        let alloc_count = plan.new_pages.len() + plan.cow_copies.len();
        debug_assert!(self.in_flight_dst_pages >= alloc_count);
        self.in_flight_dst_pages -= alloc_count;

        for phys in plan.new_pages {
            debug_assert_eq!(self.refcounts[phys as usize], 0);
            self.refcounts[phys as usize] = 1;
            self.unique_materialized += 1;
            self.slot_pages[slot].push(phys);
        }

        if !plan.cow_copies.is_empty() {
            let epoch = self.bump_epoch();
            for (lp, src_p, dst_p) in plan.cow_copies {
                debug_assert_eq!(self.slot_pages[slot][lp], src_p);
                debug_assert!(self.refcounts[src_p as usize] > 1);
                debug_assert_eq!(self.refcounts[dst_p as usize], 0);
                self.refcounts[src_p as usize] -= 1;
                if self.refcounts[src_p as usize] == 0 {
                    self.unique_materialized -= 1;
                    self.deferred_free.push((epoch, src_p));
                }
                self.refcounts[dst_p as usize] = 1;
                self.unique_materialized += 1;
                self.slot_pages[slot][lp] = dst_p;
            }
        }

        if plan.consumed_future_pages > 0 {
            let new_future = self.slot_reservations[slot]
                .future_pages
                .saturating_sub(plan.consumed_future_pages);
            self.set_slot_future_pages(slot, new_future);
        } else {
            self.sync_slot_reserved_pages(slot);
        }

        if plan.table_dirty {
            self.slot_table_dirty[slot] = false;
        }
    }

    /// Phase 2b: abort a prepared [`CowWritePlan`] on any GPU copy or GPU page-table upload failure.
    ///
    /// - Moves EVERY allocated `dst` page (`new_pages` + `cow_copies`'s `dst_phys`) into
    ///   `deferred_free` (NEVER straight back to `free_list`, preventing premature reuse while a
    ///   shard's async copy may still be writing it).
    /// - Sets sticky `slot_table_dirty[slot] = true` (a subset of shards may have received the
    ///   provisional table before another shard failed).
    /// - Leaves `refcounts`, `slot_pages`, `unique_materialized`, and `slot_reservations` untouched.
    pub fn abort_cow_plan(&mut self, plan: CowWritePlan) {
        let slot = plan.slot;
        let alloc_count = plan.new_pages.len() + plan.cow_copies.len();
        debug_assert!(self.in_flight_dst_pages >= alloc_count);
        self.in_flight_dst_pages -= alloc_count;

        if alloc_count > 0 {
            let epoch = self.bump_epoch();
            for phys in plan.new_pages {
                debug_assert_eq!(self.refcounts[phys as usize], 0);
                self.deferred_free.push((epoch, phys));
            }
            for (_lp, _src, dst_p) in plan.cow_copies {
                debug_assert_eq!(self.refcounts[dst_p as usize], 0);
                self.deferred_free.push((epoch, dst_p));
            }
        }
        if slot < self.slot_table_dirty.len() {
            self.slot_table_dirty[slot] = true;
        }
    }

    /// Encode `slot`'s logical->physical page table into an `i32` slice of length `max_logical_pages`
    /// (`-1` for unmapped pages) ready for H2D upload to GPU `slot_page_tables[slot]`.
    pub fn build_host_page_table(&self, slot: usize) -> Vec<i32> {
        let mut tbl = vec![-1i32; self.max_logical_pages];
        if let Some(pages) = self.slot_pages.get(slot) {
            for (lp, &pp) in pages.iter().enumerate() {
                tbl[lp] = pp as i32;
            }
        }
        tbl
    }

    /// Group `[start_row, end_row)` on `slot` into minimal contiguous physical-row runs for coalesced
    /// snapshot D2H / restore H2D DMA transfers.
    pub fn coalesced_runs(&self, slot: usize, start_row: usize, end_row: usize) -> Result<Vec<PhysicalRun>, String> {
        if slot >= self.slot_pages.len() {
            return Err(format!("PagedKvPool::coalesced_runs invalid slot {slot}"));
        }
        if end_row <= start_row {
            return Ok(Vec::new());
        }
        let mut runs: Vec<PhysicalRun> = Vec::new();
        let mut cur = start_row;
        while cur < end_row {
            let lp = cur / self.page_size;
            let off = cur % self.page_size;
            let chunk = (self.page_size - off).min(end_row - cur);
            let pp = *self.slot_pages[slot].get(lp).ok_or_else(|| {
                format!("PagedKvPool::coalesced_runs unmapped logical page {lp} on slot {slot}")
            })? as usize;
            let phys_start = pp * self.page_size + off;
            if let Some(last) = runs.last_mut() {
                if last.phys_row_start + last.rows == phys_start {
                    last.rows += chunk;
                    cur += chunk;
                    continue;
                }
            }
            runs.push(PhysicalRun {
                phys_row_start: phys_start,
                logical_row_start: cur,
                rows: chunk,
            });
            cur += chunk;
        }
        Ok(runs)
    }

    /// Full structural invariant check (used by unit and randomized property tests).
    #[cfg(test)]
    pub fn verify_invariants(&self) -> Result<(), String> {
        let mut expected_rc = vec![0u32; self.total_pages];
        for (s, pages) in self.slot_pages.iter().enumerate() {
            if pages.len() > self.max_logical_pages {
                return Err(format!("slot {s} pages {} > max {}", pages.len(), self.max_logical_pages));
            }
            for &p in pages {
                if (p as usize) >= self.total_pages {
                    return Err(format!("slot {s} invalid phys page {p}"));
                }
                expected_rc[p as usize] += 1;
            }
            let res = self.slot_reservations[s];
            if res.reserved_pages != pages.len() + res.future_pages {
                return Err(format!(
                    "slot {s} reserved_pages {} != mat {} + future {}",
                    res.reserved_pages,
                    pages.len(),
                    res.future_pages
                ));
            }
        }
        if expected_rc != self.refcounts {
            return Err("refcounts mismatch slot_pages".into());
        }
        let actual_unique = self.refcounts.iter().filter(|&&c| c > 0).count();
        if actual_unique != self.unique_materialized {
            return Err(format!(
                "unique_materialized {} != actual {actual_unique}",
                self.unique_materialized
            ));
        }
        let actual_future: usize = self.slot_reservations.iter().map(|r| r.future_pages).sum();
        if actual_future != self.total_future_pages {
            return Err(format!(
                "total_future_pages {} != actual {actual_future}",
                self.total_future_pages
            ));
        }
        if self.committed_physical_pages() > self.total_pages {
            return Err(format!(
                "committed {} > total_pages {}",
                self.committed_physical_pages(),
                self.total_pages
            ));
        }
        let accounted =
            self.unique_materialized + self.free_list.len() + self.deferred_free.len() + self.in_flight_dst_pages;
        if accounted != self.total_pages {
            return Err(format!(
                "page conservation broken: unique({}) + free({}) + deferred({}) + in_flight({}) = {} != total({})",
                self.unique_materialized,
                self.free_list.len(),
                self.deferred_free.len(),
                self.in_flight_dst_pages,
                accounted,
                self.total_pages
            ));
        }
        // Check no duplicate physical pages across free_list and deferred_free, and all have rc == 0.
        let mut seen = vec![false; self.total_pages];
        for (p, &rc) in self.refcounts.iter().enumerate() {
            if rc > 0 {
                seen[p] = true;
            }
        }
        for &p in &self.free_list {
            if self.refcounts[p as usize] != 0 || seen[p as usize] {
                return Err(format!("duplicate/live page {p} in free_list"));
            }
            seen[p as usize] = true;
        }
        for &(_, p) in &self.deferred_free {
            if self.refcounts[p as usize] != 0 || seen[p as usize] {
                return Err(format!("duplicate/live page {p} in deferred_free"));
            }
            seen[p as usize] = true;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn commit_write(pool: &mut PagedKvPool, slot: usize, pos0: usize, pos1: usize) -> Result<CowWritePlan, String> {
        let plan = pool.prepare_cow_plan(slot, pos0, pos1)?;
        let ret = plan.clone();
        pool.commit_cow_plan(plan);
        Ok(ret)
    }

    #[test]
    fn paged_pool_1m_geometry_and_basic_isolation() {
        let mut pool = PagedKvPool::new(4, 1_048_576, 4096).unwrap();
        assert_eq!(pool.max_logical_pages(), 4096);
        assert_eq!(pool.total_pages(), 4096);
        assert_eq!(pool.free_pages_now(), 4096);

        assert!(PagedKvPool::new(4, 1_048_576, 1024).is_err());

        assert!(commit_write(&mut pool, 0, 0, 600).unwrap().table_dirty);
        assert!(commit_write(&mut pool, 1, 0, 300).unwrap().table_dirty);
        assert_eq!(pool.slot_materialized_pages(0), 3);
        assert_eq!(pool.slot_materialized_pages(1), 2);
        assert_eq!(pool.free_pages_now(), 4096 - 5);
        pool.verify_invariants().unwrap();

        assert!(pool.reset_slot(0));
        assert_eq!(pool.slot_materialized_pages(0), 0);
        assert_eq!(pool.slot_materialized_pages(1), 2);
        assert!(pool.is_table_dirty(0));
        assert_eq!(pool.free_pages_now(), 4096 - 5);
        assert_eq!(pool.deferred_pages_count(), 3);
        pool.verify_invariants().unwrap();

        assert_eq!(pool.reclaim_all_synced(), 3);
        assert_eq!(pool.free_pages_now(), 4096 - 2);
        assert_eq!(pool.deferred_pages_count(), 0);
        pool.verify_invariants().unwrap();
    }

    #[test]
    fn paged_pool_partlink_retry_is_idempotent_and_cow_isolates_shared_pages() {
        let mut pool = PagedKvPool::new(2, 2048, 8).unwrap();
        let p1 = commit_write(&mut pool, 0, 0, 512).unwrap();
        assert!(p1.table_dirty && p1.cow_copies.is_empty());
        let tbl_before = pool.build_host_page_table(0);

        let retry = commit_write(&mut pool, 0, 256, 512).unwrap();
        assert!(!retry.table_dirty);
        assert!(retry.cow_copies.is_empty());
        assert_eq!(pool.build_host_page_table(0), tbl_before);
        assert_eq!(pool.free_pages_now(), 6);

        pool.share_prefix_pages(0, 1, 2).unwrap();
        assert_eq!(pool.page_refcount(tbl_before[0] as u32), 2);
        assert_eq!(pool.page_refcount(tbl_before[1] as u32), 2);
        assert_eq!(pool.unique_materialized_pages(), 2);
        assert!(pool.is_table_dirty(1));

        let cow = commit_write(&mut pool, 1, 300, 310).unwrap();
        assert!(cow.table_dirty);
        assert_eq!(cow.cow_copies.len(), 1);
        assert_eq!(cow.cow_copies[0].0, 1);
        assert_eq!(cow.cow_copies[0].1, tbl_before[1] as u32);
        assert_ne!(cow.cow_copies[0].2, tbl_before[1] as u32);
        assert_eq!(pool.page_refcount(tbl_before[0] as u32), 2);
        assert_eq!(pool.page_refcount(tbl_before[1] as u32), 1);
        assert_eq!(pool.page_refcount(cow.cow_copies[0].2), 1);
        assert_eq!(pool.unique_materialized_pages(), 3);
        assert!(!pool.is_table_dirty(1));
        pool.verify_invariants().unwrap();
    }

    #[test]
    fn two_phase_cow_abort_quarantines_dst_and_keeps_table_dirty_sticky() {
        let mut pool = PagedKvPool::new(2, 2048, 8).unwrap();
        commit_write(&mut pool, 0, 0, 512).unwrap();
        let src_pages = pool.build_host_page_table(0);
        pool.share_prefix_pages(0, 1, 2).unwrap();
        pool.clear_table_dirty(1); // simulate synced page table after share

        // Phase 1: prepare CoW on page 1 + new page 2.
        let plan = pool.prepare_cow_plan(1, 300, 600).unwrap();
        assert_eq!(plan.new_pages.len(), 1);
        assert_eq!(plan.cow_copies.len(), 1);
        let dst_new = plan.new_pages[0];
        let dst_cow = plan.cow_copies[0].2;
        assert_eq!(plan.provisional_table[0], src_pages[0]);
        assert_eq!(plan.provisional_table[1], dst_cow as i32);
        assert_eq!(plan.provisional_table[2], dst_new as i32);

        // Before commit/abort, refcounts and slot_pages MUST remain completely unchanged!
        assert_eq!(pool.slot_materialized_pages(1), 2);
        assert_eq!(pool.page_refcount(src_pages[1] as u32), 2);
        assert_eq!(pool.page_refcount(dst_cow), 0);
        assert_eq!(pool.page_refcount(dst_new), 0);
        assert_eq!(pool.in_flight_dst_pages(), 2);
        pool.verify_invariants().unwrap();

        // Simulate GPU copy or page-table upload failure -> abort_cow_plan!
        pool.abort_cow_plan(plan);
        assert_eq!(pool.in_flight_dst_pages(), 0);
        // Slot 1 still points at original shared pages; refcounts unchanged!
        assert_eq!(pool.slot_materialized_pages(1), 2);
        assert_eq!(pool.build_host_page_table(1)[..2], src_pages[..2]);
        assert_eq!(pool.page_refcount(src_pages[1] as u32), 2);
        // Allocated dst pages MUST be quarantined in deferred_free (NOT returned immediately to free_list)!
        assert_eq!(pool.deferred_pages_count(), 2);
        assert_eq!(pool.free_pages_now(), 8 - 2 - 2);
        // Sticky table_dirty MUST be raised!
        assert!(pool.is_table_dirty(1));
        pool.verify_invariants().unwrap();

        // Even a no-op write on slot 1 sees sticky table_dirty=true and produces the true host table!
        let noop = pool.prepare_cow_plan(1, 0, 0).unwrap();
        assert!(noop.table_dirty);
        assert_eq!(noop.provisional_table, pool.build_host_page_table(1));
        pool.commit_cow_plan(noop);
        assert!(!pool.is_table_dirty(1));

        // After GPU sync, deferred dst pages reclaim cleanly and retry succeeds!
        assert_eq!(pool.reclaim_all_synced(), 2);
        assert_eq!(pool.free_pages_now(), 6);
        let retry = commit_write(&mut pool, 1, 300, 600).unwrap();
        assert_eq!(retry.new_pages.len(), 1);
        assert_eq!(retry.cow_copies.len(), 1);
        assert_eq!(pool.slot_materialized_pages(1), 3);
        assert_eq!(pool.unique_materialized_pages(), 4);
        pool.verify_invariants().unwrap();
    }

    #[test]
    fn paged_pool_admission_reservation_deadlock_immunity_and_coalescing() {
        let mut pool = PagedKvPool::new(4, 2048, 8).unwrap();
        assert!(pool.reserve_slot(0, 1200, true, true).unwrap());
        assert!(pool.reserve_slot(1, 700, true, true).unwrap());
        assert!(!pool.reserve_slot(2, 400, true, true).unwrap());
        assert!(!pool.can_reserve_with_active(400, &[0, 1]));
        assert!(pool.can_reserve_with_active(400, &[0]));
        let seq0 = pool.slot_reservation(0).admitted_seq;
        commit_write(&mut pool, 0, 0, 768).unwrap();
        let runs = pool.coalesced_runs(0, 100, 700).unwrap();
        assert_eq!(
            runs,
            vec![PhysicalRun { phys_row_start: 100, logical_row_start: 100, rows: 600 }]
        );
        assert!(pool.clear_slot_pages(0));
        assert_eq!(pool.slot_materialized_pages(0), 0);
        assert_eq!(pool.slot_reservation(0).reserved_pages, 5);
        assert_eq!(pool.slot_reservation(0).admitted_seq, seq0);
        pool.verify_invariants().unwrap();

        assert_eq!(pool.select_preemption_victim(2, &[0, 1, 2]), Some(1));
        assert_eq!(pool.select_preemption_victim(0, &[0, 1]), Some(1));
        assert_eq!(pool.select_preemption_victim(1, &[0, 1]), None);
    }

    #[test]
    fn paged_pool_exhaustion_is_atomic_with_zero_leaks() {
        let mut pool = PagedKvPool::new(2, 1024, 4).unwrap();
        commit_write(&mut pool, 0, 0, 768).unwrap();
        assert!(pool.prepare_cow_plan(1, 0, 512).is_err());
        assert_eq!(pool.free_pages_now(), 1);
        assert_eq!(pool.slot_materialized_pages(1), 0);
        assert_eq!(pool.in_flight_dst_pages(), 0);
        pool.verify_invariants().unwrap();
    }

    #[test]
    fn unique_page_accounting_source_release_transfer_and_rewind_cow_limits() {
        // Pool has 6 pages. Slot 0 holds 4 pages (1024 tok), active.
        let mut pool = PagedKvPool::new(3, 1536, 6).unwrap();
        assert!(pool.reserve_slot(0, 1024, true, true).unwrap());
        commit_write(&mut pool, 0, 0, 1024).unwrap();
        assert_eq!(pool.committed_physical_pages(), 4);

        // Slot 1 needs 5 pages (1280 tok), sharing 4 pages from Slot 0 -> delta is only 1 page!
        // Non-sharing would need 4 + 5 = 9 > 6 (denied), sharing needs 4 + 1 = 5 <= 6 (admitted!).
        assert!(!pool.can_reserve_with_active(1280, &[0]));
        assert!(pool.can_reserve_with_active_sharing(1280, &[0], 0, 4));
        assert!(pool.reserve_slot_for_share(1, 1280, 0, 4, true, true).unwrap());
        pool.share_prefix_pages(0, 1, 4).unwrap();
        assert_eq!(pool.unique_materialized_pages(), 4);
        assert_eq!(pool.committed_physical_pages(), 5);
        assert_eq!(pool.slot_reservation(1).reserved_pages, 5);
        pool.verify_invariants().unwrap();

        // Slot 1 appends page 4 (consumes its 1 future page -> committed stays 5).
        commit_write(&mut pool, 1, 1024, 1280).unwrap();
        assert_eq!(pool.unique_materialized_pages(), 5);
        assert_eq!(pool.committed_physical_pages(), 5);
        pool.verify_invariants().unwrap();

        // Now Slot 1 tries to rewind-write into 2 shared pages [0..512) -> needs +2 CoW pages,
        // but 5 + 2 = 7 > 6 -> MUST fail atomically without mutating anything!
        assert!(pool.prepare_cow_plan(1, 0, 512).is_err());
        pool.verify_invariants().unwrap();

        // Rewind-write into 1 shared page [0..256) needs +1 CoW page -> 5 + 1 = 6 <= 6 -> succeeds!
        commit_write(&mut pool, 1, 0, 256).unwrap();
        assert_eq!(pool.unique_materialized_pages(), 6);
        assert_eq!(pool.committed_physical_pages(), 6);
        pool.verify_invariants().unwrap();

        // Now release sharing source Slot 0!
        // Page 0 was already CoW-split (private to Slot 0 -> freed!), pages 1..4 stay refcount 2->1
        // and their charge automatically stays on Slot 1!
        pool.reset_slot(0);
        assert_eq!(pool.unique_materialized_pages(), 5);
        assert_eq!(pool.committed_physical_pages(), 5);
        assert_eq!(pool.deferred_pages_count(), 1);
        pool.verify_invariants().unwrap();
    }

    #[test]
    fn randomized_property_test_unique_accounting_cow_and_admission_monotonicity() {
        struct Rng(u64);
        impl Rng {
            fn next(&mut self) -> u64 {
                self.0 ^= self.0 << 13;
                self.0 ^= self.0 >> 7;
                self.0 ^= self.0 << 17;
                self.0
            }
            fn range(&mut self, n: usize) -> usize {
                (self.next() as usize) % n
            }
        }

        let mut rng = Rng(0x5eed_cafe_1234_9876);
        for trial in 0..40 {
            let total_slots = 4 + rng.range(4); // 4..7 slots
            let max_pages = 4 + rng.range(5);   // 4..8 logical pages/slot
            let total_pages = max_pages + rng.range(max_pages + 4);
            let mut pool = PagedKvPool::new(total_slots, max_pages * MUSE_KV_PAGE_SIZE, total_pages).unwrap();
            // Track active vs kept vs free slots to verify admission monotonicity!
            let mut active = vec![false; total_slots];

            for _step in 0..250 {
                let op = rng.range(10);
                let s = rng.range(total_slots);
                match op {
                    0 => {
                        // Reserve (standard)
                        let req_toks = (1 + rng.range(max_pages)) * MUSE_KV_PAGE_SIZE;
                        let fresh = !active[s];
                        let other_active: Vec<usize> = (0..total_slots).filter(|&i| i != s && active[i]).collect();
                        let can_plain = pool.can_reserve_with_active(req_toks, &other_active);
                        // Non-tautological monotonicity property:
                        // 1) Whenever `src` is already in `other_active`, sharing from `src` costs strictly
                        //    fewer or equal pages than plain admission, so `can_share` MUST be true whenever `can_plain` is true!
                        for &src in &other_active {
                            let src_mat = pool.slot_materialized_pages(src);
                            if src_mat > 0 {
                                let k = 1 + rng.range(src_mat);
                                let can_share = pool.can_reserve_with_active_sharing(req_toks, &other_active, src, k);
                                assert!(
                                    !can_plain || can_share,
                                    "trial {trial}: active-src sharing must NEVER be worse than plain admission!"
                                );
                            }
                        }
                        // 2) Keeping `s`'s own intact prefix (even when sharing pages with `other_active`)
                        //    must NEVER be worse than plain admission!
                        let s_mat = pool.slot_materialized_pages(s);
                        if s_mat > 0 {
                            let keep = 1 + rng.range(s_mat);
                            let can_keep = pool.can_reserve_keeping_slot_prefix(s, req_toks, &other_active, keep);
                            assert!(
                                !can_plain || can_keep,
                                "trial {trial}: keeping intact slot prefix must NEVER be worse than plain admission!"
                            );
                            // 3) Whenever `can_keep` is true, evicting all non-`s` Kept slots on a cloned
                            //    pool MUST allow `reserve_slot_keeping_prefix` to succeed, AND truncating
                            //    mid-page (`keep * page_size + 1`) + tightening with `keep` MUST still
                            //    permit CoW on the shared tail page!
                            if can_keep {
                                let mut probe = pool.clone();
                                for k in 0..total_slots {
                                    if k != s && !active[k] {
                                        probe.reset_slot(k);
                                    }
                                }
                                assert!(
                                    probe.reserve_slot_keeping_prefix(s, req_toks, keep, true, fresh).unwrap(),
                                    "trial {trial}: can_reserve_keeping_slot_prefix=true must succeed after evicting Kept slots"
                                );
                                let mid_pos = (keep * MUSE_KV_PAGE_SIZE + 1).min(req_toks);
                                if mid_pos < req_toks {
                                    probe.truncate_slot(s, mid_pos);
                                    assert!(
                                        probe.reserve_slot_keeping_prefix(s, req_toks, mid_pos / MUSE_KV_PAGE_SIZE, true, false).unwrap(),
                                        "trial {trial}: post-resume tighten at mid-page boundary must succeed"
                                    );
                                    probe.reclaim_all_synced();
                                    let plan = probe.prepare_cow_plan(s, mid_pos, mid_pos + 1).unwrap();
                                    probe.commit_cow_plan(plan);
                                    probe.verify_invariants().unwrap();
                                }
                            }
                        }
                        if can_plain {
                            let mut probe = pool.clone();
                            for k in 0..total_slots {
                                if k != s && !active[k] {
                                    probe.reset_slot(k);
                                }
                            }
                            assert!(
                                probe.reserve_slot_keeping_prefix(s, req_toks, 0, true, fresh).unwrap(),
                                "trial {trial}: can_reserve_with_active=true must succeed after evicting Kept slots"
                            );
                        }
                        if pool.reserve_slot(s, req_toks, true, fresh).unwrap() {
                            active[s] = true;
                        }
                    }
                    1 => {
                        // Reserve with prefix share from another slot (with fallback!)
                        let src = rng.range(total_slots);
                        let src_mat = pool.slot_materialized_pages(src);
                        if src != s && src_mat > 0 && !active[s] {
                            let share_k = 1 + rng.range(src_mat);
                            let req_pages = share_k + rng.range(max_pages - share_k + 1);
                            let req_toks = req_pages * MUSE_KV_PAGE_SIZE;
                            if pool.reserve_slot_for_share(s, req_toks, src, share_k, true, true).unwrap() {
                                pool.clear_slot_pages(s);
                                pool.share_prefix_pages(src, s, share_k).unwrap();
                                // Tighten future_pages to exact delta after sharing!
                                let _ = pool.reserve_slot(s, req_toks, true, false);
                                active[s] = true;
                            }
                        }
                    }
                    2 | 3 => {
                        // 2-phase write (including rewind writes into shared pages!) with random abort
                        let mat = pool.slot_materialized_pages(s);
                        let max_pos = max_pages * MUSE_KV_PAGE_SIZE;
                        let pos0 = if mat > 0 && rng.range(2) == 0 {
                            rng.range(mat * MUSE_KV_PAGE_SIZE)
                        } else {
                            (mat * MUSE_KV_PAGE_SIZE).min(max_pos.saturating_sub(1))
                        };
                        let len = 1 + rng.range(MUSE_KV_PAGE_SIZE * 2);
                        let pos1 = (pos0 + len).min(max_pos);
                        if let Ok(plan) = pool.prepare_cow_plan(s, pos0, pos1) {
                            pool.verify_invariants().unwrap();
                            if rng.range(4) == 0 {
                                // Inject GPU failure -> abort!
                                pool.abort_cow_plan(plan);
                                assert!(pool.is_table_dirty(s));
                            } else {
                                pool.commit_cow_plan(plan);
                                assert!(!pool.is_table_dirty(s));
                            }
                        }
                    }
                    4 => {
                        // Reclaim deferred pages (simulates GPU stream sync)
                        pool.reclaim_all_synced();
                    }
                    5 => {
                        // Truncate slot (rewind)
                        let mat = pool.slot_materialized_pages(s);
                        if mat > 0 {
                            let keep = rng.range(mat * MUSE_KV_PAGE_SIZE);
                            pool.truncate_slot(s, keep);
                        }
                    }
                    6 => {
                        // Finish request -> Kept (shrink reservation to materialized)
                        pool.shrink_reservation_to_materialized(s);
                        active[s] = false;
                    }
                    7 => {
                        // Cold reset keeping reservation (P1-1)
                        pool.clear_slot_pages(s);
                    }
                    8 => {
                        // Full release (including releasing a sharing source while others still share!)
                        pool.reset_slot(s);
                        active[s] = false;
                    }
                    _ => {
                        // Check preemption victim never picks oldest active slot
                        let act: Vec<usize> = (0..total_slots).filter(|&i| active[i]).collect();
                        if let Some(victim) = pool.select_preemption_victim(s, &act) {
                            let min_seq = act
                                .iter()
                                .filter_map(|&i| {
                                    let seq = pool.slot_reservation(i).admitted_seq;
                                    (seq > 0).then_some(seq)
                                })
                                .min();
                            assert_ne!(Some(pool.slot_reservation(victim).admitted_seq), min_seq);
                        }
                    }
                }
                pool.verify_invariants().unwrap();
            }
        }
    }
}
