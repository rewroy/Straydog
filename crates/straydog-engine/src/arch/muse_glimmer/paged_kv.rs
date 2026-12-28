//! Full-attention 13-layer `SharedPaged` KV page pool manager for Muse-Glimmer-1.5-30B (Stage S4).
//!
//! Manages physical 256-token KV pages shared across all concurrent slots while preserving:
//! - **Invariant A**: Dynamic pool sizing from configured `context` (supports up to 1M = 4,096 pages).
//! - **Invariant B**: Admission-time page reservation + oldest-slot deadlock immunity + preemption victim selection.
//! - **Deferred free**: Freed physical pages remain quarantined until GPU stream sync completes.
//! - **Copy-on-Write (CoW)**: Any write (`forward`, `verify_tree`, `rewind`, `kv_compact`) to a shared
//!   physical page (`refcount > 1`) allocates a private copy and returns the exact `(src, dst)` page
//!   copy plan for `sd_op_muse_kv_copy_page`.
//! - **PartLink retry idempotency**: Re-calling `prepare_write_range` for the same logical positions
//!   reuses the already-mapped pages with zero double-allocation.
//! - **DMA coalescing**: Groups contiguous physical page runs for snapshot D2H / restore H2D.

pub const MUSE_KV_PAGE_SIZE: usize = 256;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SlotReservation {
    pub reserved_pages: usize,
    pub bounded: bool,
    pub admitted_seq: u64,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct WritePlan {
    /// Physical page copies `(src_page, dst_page)` that must execute on GPU before writing.
    pub cow_copies: Vec<(u32, u32)>,
    /// True if `slot`'s GPU page table buffer must be updated before launching attention/KV ops.
    pub table_dirty: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PhysicalRun {
    pub phys_row_start: usize,
    pub logical_row_start: usize,
    pub rows: usize,
}

#[derive(Debug)]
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
    total_reserved_pages: usize,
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
            total_reserved_pages: 0,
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

    pub fn total_reserved_pages(&self) -> usize {
        self.total_reserved_pages
    }

    pub fn slot_materialized_pages(&self, slot: usize) -> usize {
        self.slot_pages.get(slot).map_or(0, Vec::len)
    }

    pub fn slot_reservation(&self, slot: usize) -> SlotReservation {
        self.slot_reservations.get(slot).copied().unwrap_or_default()
    }

    pub fn page_refcount(&self, phys: u32) -> u32 {
        self.refcounts.get(phys as usize).copied().unwrap_or(0)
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

    /// Check whether `required_tokens` could be reserved once all non-active slots' reservations
    /// are reclaimed (without mutating any slot). Used by admission to decide `Requeue` vs freeing
    /// `Kept` slots non-destructively (P1-3).
    pub fn can_reserve_with_active(&self, required_tokens: usize, active_slots: &[usize]) -> bool {
        let req_pages = required_tokens.div_ceil(self.page_size).min(self.max_logical_pages);
        let active_reserved: usize = active_slots
            .iter()
            .copied()
            .filter_map(|s| self.slot_reservations.get(s))
            .map(|r| r.reserved_pages)
            .sum();
        active_reserved.saturating_add(req_pages) <= self.total_pages
    }

    /// Reserve logical page budget for `slot` at admission (or when growing an unbounded request).
    /// When `fresh_admit` is true (a new request entering `slot`), stamps a fresh monotonic
    /// `admitted_seq` so reusing a `Kept` slot never inherits an older request's priority.
    /// Returns `Ok(true)` if reserved, `Ok(false)` if insufficient free reservation headroom remains.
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
        let mat_pages = self.slot_pages[slot].len();
        let target_pages = req_pages.max(mat_pages);
        let prev = self.slot_reservations[slot].reserved_pages;
        let next_total = self.total_reserved_pages.saturating_sub(prev).saturating_add(target_pages);
        if next_total > self.total_pages {
            return Ok(false);
        }
        self.total_reserved_pages = next_total;
        let res = &mut self.slot_reservations[slot];
        res.reserved_pages = target_pages;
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
        let prev = self.slot_reservations[slot].reserved_pages;
        self.total_reserved_pages = self.total_reserved_pages.saturating_sub(prev);
        self.slot_reservations[slot] = SlotReservation::default();
    }

    /// Release `slot`'s reservation headroom down to its currently materialized page count (e.g., when
    /// a request finishes and enters `Kept` state, unused future output reservation is returned!).
    pub fn shrink_reservation_to_materialized(&mut self, slot: usize) {
        if slot >= self.slot_pages.len() {
            return;
        }
        let mat = self.slot_pages[slot].len();
        let prev = self.slot_reservations[slot].reserved_pages;
        if prev > mat {
            self.total_reserved_pages = self.total_reserved_pages.saturating_sub(prev - mat);
            self.slot_reservations[slot].reserved_pages = mat;
        }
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
        // Find the oldest admitted active slot (strictly immune to preemption).
        let oldest = active_slots
            .iter()
            .copied()
            .filter(|&s| s < self.slot_reservations.len() && self.slot_reservations[s].admitted_seq > 0)
            .min_by_key(|&s| self.slot_reservations[s].admitted_seq);
        // Pick the newest non-oldest, non-requester slot that actually holds pages or reservation.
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
    /// while **preserving** `slot`'s admission reservation & `admitted_seq` (P1-1: cold-prompt
    /// `resume()` calls `reset_active_slot()` right after admission reservation).
    pub fn clear_slot_pages(&mut self, slot: usize) -> bool {
        if slot >= self.slot_pages.len() {
            return false;
        }
        let had_pages = !self.slot_pages[slot].is_empty();
        if had_pages {
            let epoch = self.bump_epoch();
            for phys in self.slot_pages[slot].drain(..) {
                let rc = &mut self.refcounts[phys as usize];
                debug_assert!(*rc > 0);
                *rc -= 1;
                if *rc == 0 {
                    self.deferred_free.push((epoch, phys));
                }
            }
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
    pub fn truncate_slot(&mut self, slot: usize, keep_tokens: usize) -> bool {
        if slot >= self.slot_pages.len() {
            return false;
        }
        let keep_pages = keep_tokens.div_ceil(self.page_size);
        if self.slot_pages[slot].len() <= keep_pages {
            return false;
        }
        let epoch = self.bump_epoch();
        for phys in self.slot_pages[slot].drain(keep_pages..) {
            let rc = &mut self.refcounts[phys as usize];
            debug_assert!(*rc > 0);
            *rc -= 1;
            if *rc == 0 {
                self.deferred_free.push((epoch, phys));
            }
        }
        true
    }

    /// Share (shallow-clone via refcount++) the first `shared_pages` logical pages from `src_slot`
    /// into `dst_slot` (must be empty). Subsequent writes to those pages trigger CoW automatically.
    pub fn share_prefix_pages(&mut self, src_slot: usize, dst_slot: usize, shared_pages: usize) -> Result<(), String> {
        if src_slot >= self.slot_pages.len() || dst_slot >= self.slot_pages.len() || src_slot == dst_slot {
            return Err("PagedKvPool::share_prefix_pages invalid slots".into());
        }
        if !self.slot_pages[dst_slot].is_empty() {
            return Err("PagedKvPool::share_prefix_pages requires empty destination slot".into());
        }
        let count = shared_pages.min(self.slot_pages[src_slot].len());
        let pages: Vec<u32> = self.slot_pages[src_slot][..count].to_vec();
        for &p in &pages {
            self.refcounts[p as usize] += 1;
        }
        self.slot_pages[dst_slot] = pages;
        Ok(())
    }

    /// Ensure logical range `[pos0, pos1)` is mapped and privately writable (`refcount == 1`) on `slot`.
    /// - Idempotent for already-mapped private pages (safe on `PartLink` retries!).
    /// - Triggers CoW (`cow_copies`) if any page in `[pos0, pos1)` has `refcount > 1`.
    /// - Returns `Err` if physical pages are exhausted (caller should reclaim deferred pages via GPU sync
    ///   and retry once, or preempt a victim slot).
    pub fn prepare_write_range(
        &mut self,
        slot: usize,
        pos0: usize,
        pos1: usize,
    ) -> Result<WritePlan, String> {
        if slot >= self.slot_pages.len() {
            return Err(format!("PagedKvPool::prepare_write_range invalid slot {slot}"));
        }
        if pos1 <= pos0 {
            return Ok(WritePlan::default());
        }
        let first_lp = pos0 / self.page_size;
        let last_lp = (pos1 - 1) / self.page_size;
        if last_lp >= self.max_logical_pages {
            return Err(format!(
                "PagedKvPool write [{pos0}..{pos1}) exceeds max_logical_pages={}",
                self.max_logical_pages
            ));
        }

        // Count exact number of fresh physical pages needed (new pages + CoW copies) BEFORE mutating
        // so failure is 100% atomic with zero leaked pages!
        let cur_len = self.slot_pages[slot].len();
        let need_new = (last_lp + 1).saturating_sub(cur_len);
        let mut need_cow = 0usize;
        if cur_len > 0 {
            for lp in first_lp..=last_lp.min(cur_len - 1) {
                let p = self.slot_pages[slot][lp];
                if self.refcounts[p as usize] > 1 {
                    need_cow += 1;
                }
            }
        }
        let total_needed = need_new + need_cow;
        if total_needed == 0 {
            return Ok(WritePlan::default());
        }
        // Enforce reservation accounting BEFORE mutating so materialized pages NEVER silently
        // outgrow `total_reserved_pages` (P2 fix: atomic check).
        let final_mat = cur_len.max(last_lp + 1);
        let res_delta = final_mat.saturating_sub(self.slot_reservations[slot].reserved_pages);
        if res_delta > 0 && self.total_reserved_pages.saturating_add(res_delta) > self.total_pages {
            return Err(format!(
                "PagedKvPool reservation limit exceeded: slot {slot} needs +{res_delta} pages (reserved={}/{})",
                self.total_reserved_pages, self.total_pages
            ));
        }
        if self.free_list.len() < total_needed {
            return Err(format!(
                "PagedKvPool exhausted: need {total_needed} physical pages (free={}, deferred={})",
                self.free_list.len(),
                self.deferred_free.len()
            ));
        }
        if res_delta > 0 {
            self.slot_reservations[slot].reserved_pages = final_mat;
            self.total_reserved_pages += res_delta;
        }

        let mut plan = WritePlan { cow_copies: Vec::with_capacity(need_cow), table_dirty: true };

        // 1. Allocate any new logical pages [cur_len ..= last_lp].
        for _ in cur_len..=last_lp {
            let phys = self.free_list.pop().unwrap();
            debug_assert_eq!(self.refcounts[phys as usize], 0);
            self.refcounts[phys as usize] = 1;
            self.slot_pages[slot].push(phys);
        }

        // 2. Copy-on-Write any shared pages touched by [first_lp ..= last_lp].
        let epoch = if need_cow > 0 { self.bump_epoch() } else { self.current_epoch };
        for lp in first_lp..=last_lp {
            let old_p = self.slot_pages[slot][lp];
            if self.refcounts[old_p as usize] > 1 {
                let new_p = self.free_list.pop().unwrap();
                debug_assert_eq!(self.refcounts[new_p as usize], 0);
                self.refcounts[old_p as usize] -= 1;
                if self.refcounts[old_p as usize] == 0 {
                    self.deferred_free.push((epoch, old_p));
                }
                self.refcounts[new_p as usize] = 1;
                self.slot_pages[slot][lp] = new_p;
                plan.cow_copies.push((old_p, new_p));
            }
        }

        Ok(plan)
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
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn paged_pool_1m_geometry_and_basic_isolation() {
        // Invariant A: 1M context = 4,096 logical pages.
        let mut pool = PagedKvPool::new(4, 1_048_576, 4096).unwrap();
        assert_eq!(pool.max_logical_pages(), 4096);
        assert_eq!(pool.total_pages(), 4096);
        assert_eq!(pool.free_pages_now(), 4096);

        // Rejects pool smaller than 1 full context.
        assert!(PagedKvPool::new(4, 1_048_576, 1024).is_err());

        // Slot 0 allocates 3 pages; slot 1 allocates 2 pages; resetting slot 0 leaves slot 1 intact
        // and quarantines slot 0's pages in deferred_free until GPU sync!
        assert!(pool.prepare_write_range(0, 0, 600).unwrap().table_dirty);
        assert!(pool.prepare_write_range(1, 0, 300).unwrap().table_dirty);
        assert_eq!(pool.slot_materialized_pages(0), 3);
        assert_eq!(pool.slot_materialized_pages(1), 2);
        assert_eq!(pool.free_pages_now(), 4096 - 5);

        assert!(pool.reset_slot(0));
        assert_eq!(pool.slot_materialized_pages(0), 0);
        assert_eq!(pool.slot_materialized_pages(1), 2);
        // Deferred free: pages not reusable until sync!
        assert_eq!(pool.free_pages_now(), 4096 - 5);
        assert_eq!(pool.deferred_pages_count(), 3);

        assert_eq!(pool.reclaim_all_synced(), 3);
        assert_eq!(pool.free_pages_now(), 4096 - 2);
        assert_eq!(pool.deferred_pages_count(), 0);
    }

    #[test]
    fn paged_pool_partlink_retry_is_idempotent_and_cow_isolates_shared_pages() {
        let mut pool = PagedKvPool::new(2, 2048, 8).unwrap();
        let p1 = pool.prepare_write_range(0, 0, 512).unwrap();
        assert!(p1.table_dirty && p1.cow_copies.is_empty());
        let tbl_before = pool.build_host_page_table(0);

        // PartLink retry for the exact same range [256..512) must reuse existing pages (0 new allocs).
        let retry = pool.prepare_write_range(0, 256, 512).unwrap();
        assert!(!retry.table_dirty);
        assert!(retry.cow_copies.is_empty());
        assert_eq!(pool.build_host_page_table(0), tbl_before);
        assert_eq!(pool.free_pages_now(), 6);

        // Share prefix pages [0..2) from slot 0 into slot 1, then simulate rewind/kv_compact write on slot 1 page 1.
        pool.share_prefix_pages(0, 1, 2).unwrap();
        assert_eq!(pool.page_refcount(tbl_before[0] as u32), 2);
        assert_eq!(pool.page_refcount(tbl_before[1] as u32), 2);

        let cow = pool.prepare_write_range(1, 300, 310).unwrap();
        assert!(cow.table_dirty);
        assert_eq!(cow.cow_copies.len(), 1);
        assert_eq!(cow.cow_copies[0].0, tbl_before[1] as u32);
        assert_ne!(cow.cow_copies[0].1, tbl_before[1] as u32);
        // Page 0 still shared, page 1 now privately owned by both slots!
        assert_eq!(pool.page_refcount(tbl_before[0] as u32), 2);
        assert_eq!(pool.page_refcount(tbl_before[1] as u32), 1);
        assert_eq!(pool.page_refcount(cow.cow_copies[0].1), 1);
    }

    #[test]
    fn paged_pool_admission_reservation_deadlock_immunity_and_coalescing() {
        let mut pool = PagedKvPool::new(4, 2048, 8).unwrap();
        // Reserve 5 pages for oldest slot 0, 3 pages for slot 1 -> pool full (8/8).
        assert!(pool.reserve_slot(0, 1200, true, true).unwrap());
        assert!(pool.reserve_slot(1, 700, true, true).unwrap());
        // Slot 2 cannot reserve 2 pages while 8/8 are reserved.
        assert!(!pool.reserve_slot(2, 400, true, true).unwrap());
        assert!(!pool.can_reserve_with_active(400, &[0, 1]));
        assert!(pool.can_reserve_with_active(400, &[0]));
        // `clear_slot_pages` MUST preserve reservation and admitted_seq (P1-1).
        let seq0 = pool.slot_reservation(0).admitted_seq;
        pool.prepare_write_range(0, 0, 768).unwrap(); // pages 0, 1, 2 (contiguous!)
        let runs = pool.coalesced_runs(0, 100, 700).unwrap();
        assert_eq!(
            runs,
            vec![PhysicalRun { phys_row_start: 100, logical_row_start: 100, rows: 600 }]
        );
        assert!(pool.clear_slot_pages(0));
        assert_eq!(pool.slot_materialized_pages(0), 0);
        assert_eq!(pool.slot_reservation(0).reserved_pages, 5);
        assert_eq!(pool.slot_reservation(0).admitted_seq, seq0);

        // Preemption victim selection MUST protect oldest slot 0 and pick newest slot 1.
        assert_eq!(pool.select_preemption_victim(2, &[0, 1, 2]), Some(1));
        assert_eq!(pool.select_preemption_victim(0, &[0, 1]), Some(1));
        // If only oldest slot 0 and requester 1 are active, slot 0 is NEVER preempted!
        assert_eq!(pool.select_preemption_victim(1, &[0, 1]), None);
    }

    #[test]
    fn paged_pool_exhaustion_is_atomic_with_zero_leaks() {
        let mut pool = PagedKvPool::new(2, 1024, 4).unwrap();
        pool.prepare_write_range(0, 0, 768).unwrap(); // 3 pages used, 1 free
        // Slot 1 asks for 2 pages -> must fail atomically without leaking the 1 free page!
        assert!(pool.prepare_write_range(1, 0, 512).is_err());
        assert_eq!(pool.free_pages_now(), 1);
        assert_eq!(pool.slot_materialized_pages(1), 0);
    }
}
