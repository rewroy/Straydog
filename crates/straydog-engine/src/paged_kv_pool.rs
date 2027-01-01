//! Thin shared physical page ledger (`PhysicalPagePool`) and DMA run coalescer (`PhysicalRun`)
//! for 256-token `SharedPaged` KV pools across architectures.
//!
//! Deliberately owns **only** physical page identity, reference counting, `free_list`, epoch-based
//! deferred-free quarantine, 2-phase CoW in-flight tracking, and contiguous physical-run coalescing.
//! Higher-level admission/overcommit policies remain completely separate in each model's allocator:
//! - Qwen (`crate::paged_kv::PagedKvAllocator`): 3-state (`Free`/`Active`/`Cached`), `Kept`,
//!   checkpoints, Host Park overcommit, immediate free (`pop_free_immediate` / `dec_ref_immediate`).
//! - Muse-Glimmer (`crate::arch::muse_glimmer::paged_kv::PagedKvPool`): strict unique-page budget
//!   (`unique_materialized + total_future <= total_pages`), epoch-deferred free, 2-phase CoW
//!   (`reserve_in_flight` / `commit_in_flight_*` / `abort_in_flight`).
//!
//! Conservation invariant (enforced across every operation):
//! `unique_materialized + free_list.len() + deferred_free.len() + in_flight == total_pages`,
//! with every physical page ID in `0..total_pages` appearing in at most one of:
//! live (`refcounts[p] > 0`), `free_list`, `deferred_free`, or an active in-flight reservation.

/// A contiguous run of physical KV rows mapped to a contiguous logical row span, used to coalesce
/// snapshot D2H / restore H2D DMA transfers across adjacent physical pages.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PhysicalRun {
    pub phys_row_start: usize,
    pub logical_row_start: usize,
    pub rows: usize,
}

/// Group `[start_row, end_row)` mapped through `slot_pages` (`page_size` tokens per page) into
/// minimal contiguous physical-row runs for coalesced DMA transfers.
pub fn coalesce_physical_runs(
    slot_pages: &[u32],
    page_size: usize,
    start_row: usize,
    end_row: usize,
) -> Result<Vec<PhysicalRun>, String> {
    if page_size == 0 {
        return Err("coalesce_physical_runs requires page_size > 0".into());
    }
    if end_row <= start_row {
        return Ok(Vec::new());
    }
    let mut runs: Vec<PhysicalRun> = Vec::new();
    let mut cur = start_row;
    while cur < end_row {
        let lp = cur / page_size;
        let off = cur % page_size;
        let chunk = (page_size - off).min(end_row - cur);
        let pp = *slot_pages
            .get(lp)
            .ok_or_else(|| format!("coalesce_physical_runs: unmapped logical page {lp}"))?
            as usize;
        let phys_start = pp * page_size + off;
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

/// Snapshot of the immediate-mode portion of [`PhysicalPagePool`] (`free_list`, `refcounts`,
/// `unique_materialized`). Never captures or reverts `deferred_free`, `current_epoch`,
/// `completed_epoch`, or `in_flight`.
#[derive(Clone, Debug)]
pub struct ImmediatePoolSnapshot {
    free_list: Vec<u32>,
    refcounts: Vec<u32>,
    unique_materialized: usize,
    quarantine_gen: u64,
}

/// Thin physical page ledger shared by Qwen and Muse-Glimmer `SharedPaged` KV allocators.
#[derive(Clone, Debug)]
pub struct PhysicalPagePool {
    total_pages: usize,
    free_list: Vec<u32>,
    refcounts: Vec<u32>,
    deferred_free: Vec<(u64, u32)>,
    current_epoch: u64,
    completed_epoch: u64,
    unique_materialized: usize,
    in_flight: usize,
    /// Monotonic generation bumped on every quarantine / reclaim mutation (`defer_free`,
    /// `abort_in_flight`, `reclaim_up_to`). Prevents rolling back across deferred-free transitions.
    quarantine_gen: u64,
}

impl PhysicalPagePool {
    /// Create a new ledger covering `total_pages` physical pages (`0..total_pages`).
    /// Pushes `free_list` in reverse order so pops yield `0, 1, 2, ...` sequentially (maximizing
    /// contiguous physical runs for DMA coalescing).
    pub fn new(total_pages: usize) -> Result<Self, String> {
        if total_pages > i32::MAX as usize {
            return Err(format!("PhysicalPagePool total_pages={total_pages} overflows i32"));
        }
        let free_list: Vec<u32> = (0..total_pages as u32).rev().collect();
        Ok(Self {
            total_pages,
            free_list,
            refcounts: vec![0; total_pages],
            deferred_free: Vec::new(),
            current_epoch: 1,
            completed_epoch: 0,
            unique_materialized: 0,
            in_flight: 0,
            quarantine_gen: 0,
        })
    }

    #[inline]
    pub fn total_pages(&self) -> usize {
        self.total_pages
    }

    #[inline]
    pub fn free_len(&self) -> usize {
        self.free_list.len()
    }

    #[inline]
    pub fn deferred_len(&self) -> usize {
        self.deferred_free.len()
    }

    #[inline]
    pub fn unique_materialized(&self) -> usize {
        self.unique_materialized
    }

    #[inline]
    pub fn in_flight(&self) -> usize {
        self.in_flight
    }

    #[inline]
    pub fn refcount(&self, phys: u32) -> u32 {
        self.refcounts.get(phys as usize).copied().unwrap_or(0)
    }

    #[inline]
    pub fn refcounts(&self) -> &[u32] {
        &self.refcounts
    }

    #[inline]
    pub fn current_epoch(&self) -> u64 {
        self.current_epoch
    }

    #[cfg(test)]
    #[inline]
    pub(crate) fn free_contains(&self, phys: u32) -> bool {
        self.free_list.contains(&phys)
    }

    // -------------------------------------------------------------------------
    // Immediate-free operations (Qwen `PagedKvAllocator`)
    // -------------------------------------------------------------------------

    /// Pop one free physical page, initializing `refcounts[phys] = 1` and incrementing
    /// `unique_materialized`.
    pub fn pop_free_immediate(&mut self) -> Option<u32> {
        let phys = self.free_list.pop()?;
        let rc = &mut self.refcounts[phys as usize];
        debug_assert_eq!(*rc, 0, "PhysicalPagePool::pop_free_immediate popped live page {phys}");
        *rc = 1;
        self.unique_materialized += 1;
        Some(phys)
    }

    /// Increment `refcounts[phys]`. If `phys` was free (`0 -> 1`), removes it from `free_list`
    /// and increments `unique_materialized`. Panics in debug builds if `phys` is quarantined.
    pub fn inc_ref(&mut self, phys: u32) {
        let idx = phys as usize;
        debug_assert!(idx < self.total_pages, "PhysicalPagePool::inc_ref OOB {phys}");
        if self.refcounts[idx] == 0 {
            debug_assert!(
                !self.deferred_free.iter().any(|&(_, p)| p == phys),
                "PhysicalPagePool::inc_ref on quarantined page {phys}"
            );
            let before = self.free_list.len();
            self.free_list.retain(|&p| p != phys);
            debug_assert_eq!(
                self.free_list.len() + 1,
                before,
                "PhysicalPagePool::inc_ref missing free page {phys} (in_flight?)"
            );
            self.unique_materialized += 1;
        }
        self.refcounts[idx] += 1;
    }

    /// Decrement `refcounts[phys]` and immediately return `phys` to `free_list` when it reaches `0`.
    /// Returns `true` iff `phys` transitioned `1 -> 0` (freed).
    pub fn dec_ref_immediate(&mut self, phys: u32) -> bool {
        let idx = phys as usize;
        debug_assert!(idx < self.total_pages && self.refcounts[idx] > 0);
        self.refcounts[idx] -= 1;
        if self.refcounts[idx] == 0 {
            self.unique_materialized -= 1;
            self.free_list.push(phys);
            true
        } else {
            false
        }
    }

    /// Capture immediate-mode ledger state for two-phase rollback.
    /// Must NOT be called with uncommitted `in_flight` pages and must NOT be rolled back across
    /// any `defer_free`, `abort_in_flight`, or `reclaim_up_to` call.
    pub fn snapshot_immediate(&self) -> ImmediatePoolSnapshot {
        assert_eq!(
            self.in_flight, 0,
            "PhysicalPagePool::snapshot_immediate forbidden with {} in-flight pages",
            self.in_flight
        );
        ImmediatePoolSnapshot {
            free_list: self.free_list.clone(),
            refcounts: self.refcounts.clone(),
            unique_materialized: self.unique_materialized,
            quarantine_gen: self.quarantine_gen,
        }
    }

    /// Restore immediate-mode ledger state (`free_list`, `refcounts`, `unique_materialized`) while
    /// leaving `deferred_free`, `current_epoch`, `completed_epoch`, and `quarantine_gen` untouched.
    ///
    /// # Panics
    /// Panics if a deferred-free or reclaim mutation occurred since `snap` was captured
    /// (`quarantine_gen` changed), or if uncommitted `in_flight` pages exist.
    pub fn rollback_immediate(&mut self, snap: ImmediatePoolSnapshot) {
        assert_eq!(
            self.quarantine_gen, snap.quarantine_gen,
            "PhysicalPagePool::rollback_immediate forbidden across defer_free/reclaim (gen {} != {})",
            self.quarantine_gen, snap.quarantine_gen
        );
        assert_eq!(
            self.in_flight, 0,
            "PhysicalPagePool::rollback_immediate forbidden with {} in-flight pages",
            self.in_flight
        );
        self.free_list = snap.free_list;
        self.refcounts = snap.refcounts;
        self.unique_materialized = snap.unique_materialized;
    }

    // -------------------------------------------------------------------------
    // Epoch-deferred & 2-phase CoW operations (Muse-Glimmer `PagedKvPool`)
    // -------------------------------------------------------------------------

    /// Advance and return the monotonic GPU fence epoch (never 0).
    pub fn bump_epoch(&mut self) -> u64 {
        self.current_epoch = self.current_epoch.wrapping_add(1).max(1);
        self.current_epoch
    }

    /// Reclaim deferred-free pages whose GPU fence epoch `<= completed_epoch` back into `free_list`.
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
        if reclaimed > 0 {
            self.quarantine_gen = self.quarantine_gen.wrapping_add(1);
        }
        reclaimed
    }

    /// Reclaim all deferred-free pages after an explicit GPU stream synchronization.
    pub fn reclaim_all_synced(&mut self) -> usize {
        let ep = self.current_epoch;
        self.reclaim_up_to(ep)
    }

    /// Increment `refcounts[phys]` for an already-live (`refcount > 0`) physical page (prefix sharing).
    pub fn inc_ref_live(&mut self, phys: u32) {
        let idx = phys as usize;
        debug_assert!(
            idx < self.total_pages && self.refcounts[idx] > 0,
            "PhysicalPagePool::inc_ref_live requires live page {phys}"
        );
        self.refcounts[idx] += 1;
    }

    /// Decrement `refcounts[phys]`; when it reaches `0`, decrement `unique_materialized` and
    /// quarantine `(epoch, phys)` in `deferred_free` (never straight back to `free_list`).
    /// Returns `true` iff `phys` transitioned `1 -> 0` (deferred-freed).
    pub fn dec_ref_deferred(&mut self, phys: u32, epoch: u64) -> bool {
        let idx = phys as usize;
        debug_assert!(idx < self.total_pages && self.refcounts[idx] > 0);
        self.refcounts[idx] -= 1;
        if self.refcounts[idx] == 0 {
            self.unique_materialized -= 1;
            self.deferred_free.push((epoch, phys));
            self.quarantine_gen = self.quarantine_gen.wrapping_add(1);
            true
        } else {
            false
        }
    }

    /// Phase 1 of 2-phase CoW / allocation: pop `count` destination physical pages from `free_list`
    /// into `in_flight` without modifying `refcounts` or `unique_materialized`.
    /// Returns `None` without side effects if `free_list.len() < count`.
    pub fn reserve_in_flight(&mut self, count: usize) -> Option<Vec<u32>> {
        if self.free_list.len() < count {
            return None;
        }
        let mut out = Vec::with_capacity(count);
        for _ in 0..count {
            let phys = self.free_list.pop().unwrap();
            debug_assert_eq!(self.refcounts[phys as usize], 0);
            out.push(phys);
        }
        self.in_flight += count;
        Some(out)
    }

    /// Phase 2a (fresh pages): commit `pages` previously reserved via [`Self::reserve_in_flight`],
    /// setting `refcounts[p] = 1` and incrementing `unique_materialized`.
    pub fn commit_in_flight_new(&mut self, pages: &[u32]) {
        debug_assert!(self.in_flight >= pages.len());
        self.in_flight -= pages.len();
        for &phys in pages {
            let idx = phys as usize;
            debug_assert_eq!(self.refcounts[idx], 0);
            self.refcounts[idx] = 1;
            self.unique_materialized += 1;
        }
    }

    /// Phase 2a (CoW splits): commit `(src_phys, dst_phys)` pairs where `dst_phys` was reserved
    /// via [`Self::reserve_in_flight`]. Decrements `refcounts[src_phys]` (deferring at `epoch` if
    /// it reaches 0) and activates `dst_phys` (`refcount = 1`).
    pub fn commit_in_flight_cow(&mut self, pairs: &[(u32, u32)], epoch: u64) {
        debug_assert!(self.in_flight >= pairs.len());
        self.in_flight -= pairs.len();
        for &(src_p, dst_p) in pairs {
            debug_assert!(self.refcounts[src_p as usize] > 0);
            debug_assert_eq!(self.refcounts[dst_p as usize], 0);
            self.dec_ref_deferred(src_p, epoch);
            self.refcounts[dst_p as usize] = 1;
            self.unique_materialized += 1;
        }
    }

    /// Phase 2b (abort): quarantine every `dst` page previously reserved via
    /// [`Self::reserve_in_flight`] into `deferred_free` at `epoch` (NEVER back to `free_list`),
    /// preventing reuse while an async GPU copy may still be writing it.
    pub fn abort_in_flight(&mut self, pages: &[u32], epoch: u64) {
        debug_assert!(self.in_flight >= pages.len());
        self.in_flight -= pages.len();
        if !pages.is_empty() {
            for &phys in pages {
                debug_assert_eq!(self.refcounts[phys as usize], 0);
                self.deferred_free.push((epoch, phys));
            }
            self.quarantine_gen = self.quarantine_gen.wrapping_add(1);
        }
    }

    /// Structural conservation check:
    /// `unique_materialized + free_list.len() + deferred_free.len() + in_flight == total_pages`,
    /// with zero duplicates across live (`rc > 0`), `free_list`, and `deferred_free`.
    pub fn verify_conservation(&self) -> Result<(), String> {
        let actual_unique = self.refcounts.iter().filter(|&&c| c > 0).count();
        if actual_unique != self.unique_materialized {
            return Err(format!(
                "PhysicalPagePool unique_materialized={} != actual={actual_unique}",
                self.unique_materialized
            ));
        }
        let accounted =
            self.unique_materialized + self.free_list.len() + self.deferred_free.len() + self.in_flight;
        if accounted != self.total_pages {
            return Err(format!(
                "PhysicalPagePool conservation broken: unique({}) + free({}) + deferred({}) + in_flight({}) = {} != total({})",
                self.unique_materialized,
                self.free_list.len(),
                self.deferred_free.len(),
                self.in_flight,
                accounted,
                self.total_pages
            ));
        }
        let mut seen = vec![false; self.total_pages];
        for (p, &rc) in self.refcounts.iter().enumerate() {
            if rc > 0 {
                seen[p] = true;
            }
        }
        for &p in &self.free_list {
            let idx = p as usize;
            if idx >= self.total_pages || self.refcounts[idx] != 0 || seen[idx] {
                return Err(format!("PhysicalPagePool duplicate/live page {p} in free_list"));
            }
            seen[idx] = true;
        }
        for &(_, p) in &self.deferred_free {
            let idx = p as usize;
            if idx >= self.total_pages || self.refcounts[idx] != 0 || seen[idx] {
                return Err(format!("PhysicalPagePool duplicate/live page {p} in deferred_free"));
            }
            seen[idx] = true;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn coalesce_physical_runs_merges_contiguous_and_splits_fragmented() {
        assert!(coalesce_physical_runs(&[], 256, 0, 0).unwrap().is_empty());
        assert!(coalesce_physical_runs(&[0, 1], 0, 0, 10).is_err());
        assert!(coalesce_physical_runs(&[0], 256, 0, 300).is_err());

        // Pages [2, 3, 4] are physically contiguous -> single run across [100..700).
        let runs = coalesce_physical_runs(&[2, 3, 4], 256, 100, 700).unwrap();
        assert_eq!(
            runs,
            vec![PhysicalRun {
                phys_row_start: 2 * 256 + 100,
                logical_row_start: 100,
                rows: 600,
            }]
        );

        // Pages [5, 1, 2] -> two runs: page 5 [200..256) and pages 1..=2 [256..600).
        let runs = coalesce_physical_runs(&[5, 1, 2], 256, 200, 600).unwrap();
        assert_eq!(
            runs,
            vec![
                PhysicalRun {
                    phys_row_start: 5 * 256 + 200,
                    logical_row_start: 200,
                    rows: 56,
                },
                PhysicalRun {
                    phys_row_start: 256,
                    logical_row_start: 256,
                    rows: 344,
                },
            ]
        );
    }

    #[test]
    fn immediate_rollback_conserves_pages_and_preserves_epoch_and_deferred() {
        let mut pool = PhysicalPagePool::new(8).unwrap();
        // Quarantine page 0 via deferred free before taking immediate snapshot.
        let q = pool.pop_free_immediate().unwrap();
        assert_eq!(q, 0);
        let ep1 = pool.bump_epoch();
        assert!(pool.dec_ref_deferred(q, ep1));
        assert_eq!(pool.deferred_len(), 1);
        pool.verify_conservation().unwrap();

        // Snapshot immediate state; allocate 2 pages, share one, bump epoch (without touching deferred_free).
        let snap = pool.snapshot_immediate();
        let p1 = pool.pop_free_immediate().unwrap();
        let p2 = pool.pop_free_immediate().unwrap();
        pool.inc_ref(p1);
        assert_eq!(pool.refcount(p1), 2);
        let ep2 = pool.bump_epoch();
        assert!(ep2 > ep1);
        pool.verify_conservation().unwrap();

        // Rollback restores p1, p2 to free_list while preserving deferred_free (page 0) and ep2!
        pool.rollback_immediate(snap);
        assert_eq!(pool.refcount(p1), 0);
        assert_eq!(pool.refcount(p2), 0);
        assert_eq!(pool.deferred_len(), 1, "rollback must NEVER clear deferred_free");
        assert_eq!(pool.current_epoch(), ep2, "rollback must NEVER revert current_epoch");
        assert_eq!(pool.free_len(), 7);
        assert_eq!(pool.unique_materialized(), 0);
        pool.verify_conservation().unwrap();

        // Reclaiming quarantined page 0 after sync returns all 8 pages cleanly.
        assert_eq!(pool.reclaim_all_synced(), 1);
        assert_eq!(pool.free_len(), 8);
        pool.verify_conservation().unwrap();
    }

    #[test]
    #[should_panic(expected = "rollback_immediate forbidden across defer_free/reclaim")]
    fn rollback_across_defer_free_is_forbidden() {
        let mut pool = PhysicalPagePool::new(4).unwrap();
        let p = pool.pop_free_immediate().unwrap();
        let snap = pool.snapshot_immediate();
        let ep = pool.bump_epoch();
        pool.dec_ref_deferred(p, ep);
        pool.rollback_immediate(snap);
    }

    #[test]
    #[should_panic(expected = "rollback_immediate forbidden across defer_free/reclaim")]
    fn rollback_across_reclaim_is_forbidden() {
        let mut pool = PhysicalPagePool::new(4).unwrap();
        let p = pool.pop_free_immediate().unwrap();
        let ep = pool.bump_epoch();
        pool.dec_ref_deferred(p, ep);
        let snap = pool.snapshot_immediate();
        assert_eq!(pool.reclaim_up_to(ep), 1);
        pool.rollback_immediate(snap);
    }

    #[test]
    #[should_panic(expected = "rollback_immediate forbidden with")]
    fn rollback_with_in_flight_pages_is_forbidden() {
        let mut pool = PhysicalPagePool::new(4).unwrap();
        let snap = pool.snapshot_immediate();
        let _dst = pool.reserve_in_flight(1).unwrap();
        pool.rollback_immediate(snap);
    }

    #[test]
    #[should_panic(expected = "snapshot_immediate forbidden with")]
    fn snapshot_with_in_flight_pages_is_forbidden() {
        let mut pool = PhysicalPagePool::new(4).unwrap();
        let _dst = pool.reserve_in_flight(1).unwrap();
        let _snap = pool.snapshot_immediate();
    }

    #[test]
    fn randomized_property_conservation_across_immediate_deferred_and_cow() {
        let mut rng = 0x5EED_CAFE_1234_5678u64;
        let next_u64 = |state: &mut u64| -> u64 {
            *state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            *state
        };

        for total in [4usize, 8, 16, 32] {
            let mut pool = PhysicalPagePool::new(total).unwrap();
            let mut live_refs: Vec<u32> = Vec::new();
            let mut in_flight_batches: Vec<Vec<u32>> = Vec::new();

            for _step in 0..400 {
                let op = next_u64(&mut rng) % 9;
                match op {
                    0 => {
                        // Immediate alloc
                        if let Some(p) = pool.pop_free_immediate() {
                            live_refs.push(p);
                        }
                    }
                    1 => {
                        // Share an existing live page
                        if !live_refs.is_empty() {
                            let idx = (next_u64(&mut rng) as usize) % live_refs.len();
                            let p = live_refs[idx];
                            pool.inc_ref_live(p);
                            live_refs.push(p);
                        }
                    }
                    2 => {
                        // Immediate free of one ref
                        if !live_refs.is_empty() {
                            let idx = (next_u64(&mut rng) as usize) % live_refs.len();
                            let p = live_refs.swap_remove(idx);
                            pool.dec_ref_immediate(p);
                        }
                    }
                    3 => {
                        // Deferred free of one ref
                        if !live_refs.is_empty() {
                            let idx = (next_u64(&mut rng) as usize) % live_refs.len();
                            let p = live_refs.swap_remove(idx);
                            let ep = pool.bump_epoch();
                            pool.dec_ref_deferred(p, ep);
                        }
                    }
                    4 => {
                        // Reserve 2-phase CoW dst pages
                        let want = 1 + (next_u64(&mut rng) as usize % 3);
                        if let Some(dsts) = pool.reserve_in_flight(want) {
                            in_flight_batches.push(dsts);
                        }
                    }
                    5 => {
                        // Commit in-flight batch (mix of new and CoW)
                        if let Some(mut dsts) = in_flight_batches.pop() {
                            if !live_refs.is_empty() && !dsts.is_empty() {
                                let src_idx = (next_u64(&mut rng) as usize) % live_refs.len();
                                let src = live_refs.swap_remove(src_idx);
                                let dst = dsts.pop().unwrap();
                                let ep = pool.bump_epoch();
                                pool.commit_in_flight_cow(&[(src, dst)], ep);
                                live_refs.push(dst);
                            }
                            if !dsts.is_empty() {
                                pool.commit_in_flight_new(&dsts);
                                live_refs.extend(dsts);
                            }
                        }
                    }
                    6 => {
                        // Abort in-flight batch -> quarantined in deferred_free
                        if let Some(dsts) = in_flight_batches.pop() {
                            let ep = pool.bump_epoch();
                            pool.abort_in_flight(&dsts, ep);
                        }
                    }
                    7 => {
                        // Reclaim up to an intermediate or current epoch
                        let ep = pool.current_epoch();
                        let target = if next_u64(&mut rng) % 2 == 0 {
                            ep
                        } else {
                            ep.saturating_sub(2)
                        };
                        let _ = pool.reclaim_up_to(target);
                    }
                    _ => {
                        // Immediate snapshot + mutation + rollback (only when no in-flight pages)
                        if pool.in_flight() == 0 {
                            let snap = pool.snapshot_immediate();
                            let p_opt = pool.pop_free_immediate();
                            if let Some(p) = p_opt {
                                pool.inc_ref(p);
                            }
                            pool.rollback_immediate(snap);
                        }
                    }
                }
                pool.verify_conservation().unwrap();
            }

            // Drain everything cleanly and verify all `total` pages return to `free_list`.
            let ep = pool.bump_epoch();
            for dsts in in_flight_batches.drain(..) {
                pool.abort_in_flight(&dsts, ep);
            }
            for p in live_refs.drain(..) {
                pool.dec_ref_deferred(p, ep);
            }
            pool.reclaim_all_synced();
            assert_eq!(pool.free_len(), total);
            assert_eq!(pool.unique_materialized(), 0);
            assert_eq!(pool.deferred_len(), 0);
            assert_eq!(pool.in_flight(), 0);
            pool.verify_conservation().unwrap();
        }
    }
}
