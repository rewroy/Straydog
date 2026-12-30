//! Host-side Paged KV pool allocator for `SlotLayout::SharedPaged` (256-token pages).
//!
//! Manages physical page lifecycles across three states (`Free`, `Active`, `Cached`) with
//! distinct reference counts for active slots, idle `Kept` slots (preserving multi-turn live
//! hits across all seats), and saved conversation checkpoints (`CHECKPOINTS`).
//!
//! Guarantees:
//! - **Atomic LRU eviction**: evicting a `Cached` page returns every `Kept` slot and checkpoint
//!   that references it so callers invalidate them atomically before reusing the page.
//! - **Copy-on-Write (CoW)**: writing to any logical page whose physical page has `total_refs > 1`
//!   or overlaps another owner's valid range allocates a fresh page and emits a stream-ordered
//!   prefix D2D copy descriptor (falling back to atomic inactive-owner invalidation under critical
//!   pressure when `active_refs == 1`).
//! - **Deadlock-free admission**: tracks `reserved_pages` atomically (never double-counted across
//!   concurrent admissions, excluding self-reused pages from evictable counts), enforces a `+1`
//!   CoW reserve per active slot, designates the oldest active slot as the Pinned Survivor, and
//!   requires pre-reserved worst-case Host Park slabs before admitting any overcommitted slot.
//! - **Two-phase TP=2 atomicity**: page-table mutations can be staged and rolled back cleanly if
//!   either GPU fails its H2D table update.

use std::collections::{BTreeSet, HashMap, HashSet, VecDeque};

use crate::arch::served::ParallelMode;

/// Tokens stored in one physical Paged KV page (`256 = 64 * 4-token Indexer blocks`, exact fit).
pub const PAGE_TOKENS: usize = 256;
pub const PAGE_SHIFT: u32 = 8;
pub const PAGE_MASK: usize = PAGE_TOKENS - 1;
/// Indexer 4-token pooled blocks per physical page (`256 / 4`).
pub const INDEX_PER_PAGE: usize = PAGE_TOKENS / 4;
/// Unallocated logical page sentinel stored in `page_table_dev`.
pub const UNALLOCATED_PAGE: i32 = -1;
/// Qwen4 `SharedPaged` automatic parallel seat ceiling (kept separate from shared `MAX_AUTO_PARALLEL`).
pub const QWEN_PAGED_AUTO_MAX_PARALLEL: usize = 8;
/// Maximum seats supported by `SharedPaged` (both `Auto` and `Fixed`).
pub const QWEN_PAGED_MAX_SEATS: usize = 8;

/// Exact per-GPU bytes of one physical 256-token Paged KV page (QSA KV planes + 64 Indexer blocks),
/// computed dynamically from `kv_row_bytes` (`KvFormat::selected().row_bytes()`).
pub fn paged_kv_page_bytes_per_gpu(qsa_layers: usize, kv_planes_per_gpu: usize, kv_row_bytes: u64) -> u64 {
    let kv_per_layer = (kv_planes_per_gpu as u64)
        .saturating_mul(PAGE_TOKENS as u64)
        .saturating_mul(kv_row_bytes);
    // Match `paged_kv_index_page_floats = 128 * 64 + 64` (+256 B/page GDDR6 channel de-aliasing pad).
    let idx_per_layer = ((INDEX_PER_PAGE as u64).saturating_mul(128).saturating_add(64)).saturating_mul(4);
    (qsa_layers as u64).saturating_mul(kv_per_layer.saturating_add(idx_per_layer))
}

/// Exact per-GPU bytes of one slot's non-KV fixed state (DeltaNet live+snap + PLE live+snap +
/// optional DFlash2 sliding KV rings + QSA rolling history), excluding continuous QSA KV & Indexer.
pub fn paged_fixed_slot_bytes_per_gpu(
    shape: crate::shape::Shape,
    parts: bool,
    has_dflash2: bool,
) -> u64 {
    let denom: u64 = if parts { 2 } else { 1 };
    let delta_layers = shape.delta_layers() as u64;
    let delta_channels_per_gpu = (shape.delta_channels() as u64) / denom;
    let delta_v_heads_per_gpu = (shape.delta_value_heads as u64) / denom;
    let delta_one = (4 * delta_channels_per_gpu + delta_v_heads_per_gpu * 128 * 128) * 4;
    let delta_bytes = delta_layers * delta_one * 2;
    let ple_bytes = 2 * 10 * (shape.hc_width() as u64) * 4;
    let dflash2_bytes = if has_dflash2 {
        let dflash_kv_heads_total: u64 = if shape.model == crate::bundle::QWEN4 { 2 } else { 8 };
        let dflash_kv_heads_per_gpu = (dflash_kv_heads_total / denom).max(1);
        (crate::dflash2::LAYERS as u64)
            * 2
            * dflash_kv_heads_per_gpu
            * 128
            * (crate::dflash2::SLIDING_WINDOW as u64)
            * 2
    } else {
        0
    };
    let qsa_history_bytes = (shape.attention_layers() as u64) * 16 * 128 * 4;
    delta_bytes + ple_bytes + dflash2_bytes + qsa_history_bytes + (4 << 20)
}

/// Placement result for `SlotLayout::SharedPaged`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PagedKvPlan {
    pub seats: usize,
    pub total_pages: usize,
    pub page_bytes_per_gpu: u64,
    pub fixed_slot_bytes_per_gpu: u64,
    pub warning: Option<String>,
}

/// Pure planner for `SlotLayout::SharedPaged` measured AFTER slot 0's non-KV fixed states and
/// per-GPU Vision reserve are accounted for (`min_free_after_slot0_fixed`), using `headroom`
/// from `model::paged_vram_slot_headroom`.
///
/// Priority rule (zero single-stream context regression):
/// 1. Guarantee `context_pages = ceil(context / 256)` pages first (`1 × context` single-stream).
/// 2. Size `extra_seats` from remaining usable VRAM (`Auto` cap = `QWEN_PAGED_AUTO_MAX_PARALLEL`,
///    `Fixed(n)` cap = `n.min(8)` with explicit warning when `n > 8`).
/// 3. Assign all remaining usable VRAM to the shared Paged KV pool (`total_pages >= context_pages`).
/// Returns `None` if fewer than 2 seats or fewer than `context_pages` fit (caller falls back).
pub fn plan_qwen_paged_kv(
    mode: ParallelMode,
    context: usize,
    min_free_after_slot0_fixed: u64,
    headroom: u64,
    page_bytes_per_gpu: u64,
    fixed_slot_bytes_per_gpu: u64,
) -> Option<PagedKvPlan> {
    if page_bytes_per_gpu == 0 || fixed_slot_bytes_per_gpu == 0 {
        return None;
    }
    let (max_seats, warning) = match mode {
        ParallelMode::Single => return None,
        ParallelMode::Auto => (QWEN_PAGED_AUTO_MAX_PARALLEL, None),
        ParallelMode::Fixed(n) => {
            if n < 2 {
                return None;
            }
            if n > QWEN_PAGED_MAX_SEATS {
                (
                    QWEN_PAGED_MAX_SEATS,
                    Some(format!(
                        "SharedPaged supports at most {QWEN_PAGED_MAX_SEATS} seats; clamping requested --parallel {n} to {QWEN_PAGED_MAX_SEATS}"
                    )),
                )
            } else {
                (n, None)
            }
        }
    };
    let usable = min_free_after_slot0_fixed.saturating_sub(headroom);
    let context_pages = context.div_ceil(PAGE_TOKENS) as u64;
    let min_ctx_bytes = context_pages.saturating_mul(page_bytes_per_gpu);
    if usable < min_ctx_bytes {
        return None;
    }
    let remain_after_ctx = usable - min_ctx_bytes;
    let extra_seats = (remain_after_ctx / fixed_slot_bytes_per_gpu).min((max_seats - 1) as u64) as usize;
    let seats = 1 + extra_seats;
    if seats < 2 {
        return None;
    }
    let pool_bytes = usable.saturating_sub((extra_seats as u64).saturating_mul(fixed_slot_bytes_per_gpu));
    let total_pages = (pool_bytes / page_bytes_per_gpu) as usize;
    if (total_pages as u64) < context_pages {
        return None;
    }
    Some(PagedKvPlan {
        seats,
        total_pages,
        page_bytes_per_gpu,
        fixed_slot_bytes_per_gpu,
        warning,
    })
}

/// Lifecycle state of a physical page in [`PagedKvAllocator`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PageState {
    Free,
    Active,
    Cached,
}

#[derive(Clone, Debug, Default)]
struct PageMeta {
    active_refs: u32,
    kept_refs: u32,
    checkpoint_refs: u32,
    kept_owners: BTreeSet<usize>,
    checkpoint_owners: BTreeSet<String>,
}

impl PageMeta {
    #[inline]
    fn total_refs(&self) -> u32 {
        self.active_refs + self.kept_refs + self.checkpoint_refs
    }

    #[inline]
    fn state(&self) -> PageState {
        if self.active_refs > 0 {
            PageState::Active
        } else if self.kept_refs + self.checkpoint_refs > 0 {
            PageState::Cached
        } else {
            PageState::Free
        }
    }
}

/// Stream-ordered GPU D2D copy required for Copy-on-Write of a shared tail page.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CowCopy {
    pub slot: usize,
    pub logical_page: usize,
    pub src_phys: u32,
    pub dst_phys: u32,
    pub prefix_tokens: usize,
}

/// Contiguous logical page-table patch to upload to each GPU's `page_table_dev[slot]`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PageTablePatch {
    pub slot: usize,
    pub first_page: usize,
    pub phys_pages: Vec<i32>,
}

/// Atomic invalidations triggered when `Cached` pages are evicted under pressure (or in-place CoW).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct EvictionPlan {
    pub evicted_kept_slots: Vec<usize>,
    pub evicted_checkpoints: Vec<String>,
}

/// Complete GPU + Host action plan produced by [`PagedKvAllocator::ensure_slot_writable`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct WritePlan {
    pub cow_copies: Vec<CowCopy>,
    pub table_patches: Vec<PageTablePatch>,
    pub evictions: EvictionPlan,
}

/// Result of attempting to admit a new active request into a slot.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum AdmitOutcome {
    /// Admitted; `host_park_slab_bytes` (`0` if covered purely by VRAM) was reserved from host budget.
    Admitted {
        pinned_survivor: bool,
        host_park_slab_bytes: u64,
    },
    /// Deferred (queue waiter): insufficient physical pages or host park backing for safe overcommit.
    Deferred {
        reason: &'static str,
    },
}

/// Saved snapshot of [`PagedKvAllocator`] state for two-phase TP=2 rollback on H2D failure.
#[derive(Clone, Debug)]
pub struct AllocatorSnapshot {
    pages: Vec<PageMeta>,
    free_list: Vec<u32>,
    lru_cached: VecDeque<u32>,
    slot_tables: Vec<Vec<i32>>,
    slot_active: Vec<bool>,
    slot_kept: Vec<bool>,
    slot_reserved_pages: Vec<usize>,
    slot_initial_committed: Vec<usize>,
    slot_park_slab_bytes: Vec<u64>,
    active_order: VecDeque<usize>,
    checkpoints: HashMap<String, Vec<u32>>,
    reserved_pages_total: usize,
    initial_committed_total: usize,
    host_park_used_bytes: u64,
}

/// Host-side allocator coordinating physical 256-token pages across all GPU copies (TP=1 or TP=2).
#[derive(Clone, Debug)]
pub struct PagedKvAllocator {
    total_pages: usize,
    max_slots: usize,
    max_pages_per_slot: usize,
    page_bytes_all_gpus: u64,
    fixed_slot_bytes_all_gpus: u64,
    host_park_budget_bytes: u64,
    host_park_used_bytes: u64,
    pages: Vec<PageMeta>,
    free_list: Vec<u32>,
    lru_cached: VecDeque<u32>,
    slot_tables: Vec<Vec<i32>>,
    slot_active: Vec<bool>,
    slot_kept: Vec<bool>,
    slot_reserved_pages: Vec<usize>,
    slot_initial_committed: Vec<usize>,
    slot_park_slab_bytes: Vec<u64>,
    /// FIFO order of currently active slots; front is always the Pinned Survivor.
    active_order: VecDeque<usize>,
    /// Named checkpoints -> logical page sequence of physical page IDs.
    checkpoints: HashMap<String, Vec<u32>>,
    reserved_pages_total: usize,
    initial_committed_total: usize,
}

impl PagedKvAllocator {
    pub fn new(
        total_pages: usize,
        max_slots: usize,
        context: usize,
        page_bytes_all_gpus: u64,
        fixed_slot_bytes_all_gpus: u64,
        host_park_budget_bytes: u64,
    ) -> Self {
        let max_pages_per_slot = context.div_ceil(PAGE_TOKENS);
        // Push in reverse so pop() yields 0, 1, 2, ... deterministically.
        let free_list: Vec<u32> = (0..total_pages as u32).rev().collect();
        Self {
            total_pages,
            max_slots,
            max_pages_per_slot,
            page_bytes_all_gpus,
            fixed_slot_bytes_all_gpus,
            host_park_budget_bytes,
            host_park_used_bytes: 0,
            pages: vec![PageMeta::default(); total_pages],
            free_list,
            lru_cached: VecDeque::new(),
            slot_tables: vec![vec![UNALLOCATED_PAGE; max_pages_per_slot]; max_slots],
            slot_active: vec![false; max_slots],
            slot_kept: vec![false; max_slots],
            slot_reserved_pages: vec![0; max_slots],
            slot_initial_committed: vec![0; max_slots],
            slot_park_slab_bytes: vec![0; max_slots],
            active_order: VecDeque::new(),
            checkpoints: HashMap::new(),
            reserved_pages_total: 0,
            initial_committed_total: 0,
        }
    }

    pub fn total_pages(&self) -> usize {
        self.total_pages
    }

    pub fn max_slots(&self) -> usize {
        self.max_slots
    }

    pub fn max_pages_per_slot(&self) -> usize {
        self.max_pages_per_slot
    }

    pub fn free_pages(&self) -> usize {
        self.free_list.len()
    }

    pub fn cached_pages(&self) -> usize {
        self.lru_cached.len()
    }

    pub fn active_pages(&self) -> usize {
        self.total_pages - self.free_list.len() - self.lru_cached.len()
    }

    pub fn reserved_pages(&self) -> usize {
        self.reserved_pages_total
    }

    pub fn pinned_survivor(&self) -> Option<usize> {
        self.active_order.front().copied()
    }

    pub fn slot_table(&self, slot: usize) -> &[i32] {
        &self.slot_tables[slot]
    }

    pub fn slot_allocated_pages(&self, slot: usize) -> usize {
        self.slot_tables[slot].iter().filter(|&&p| p >= 0).count()
    }

    pub fn page_state(&self, phys: u32) -> PageState {
        self.pages[phys as usize].state()
    }

    pub fn host_park_used_bytes(&self) -> u64 {
        self.host_park_used_bytes
    }

    pub fn is_slot_active(&self, slot: usize) -> bool {
        slot < self.max_slots && self.slot_active[slot]
    }

    pub fn is_slot_kept(&self, slot: usize) -> bool {
        slot < self.max_slots && self.slot_kept[slot]
    }

    pub fn active_slot_count(&self) -> usize {
        self.active_order.len()
    }

    /// Physical pages allocated for `slot` covering `[0..ceil(up_to_tokens / 256))`,
    /// returning only the contiguous allocated prefix.
    pub fn allocated_phys_pages(&self, slot: usize, up_to_tokens: usize) -> Vec<u32> {
        if slot >= self.max_slots || up_to_tokens == 0 {
            return Vec::new();
        }
        let want = up_to_tokens.div_ceil(PAGE_TOKENS).min(self.max_pages_per_slot);
        let mut out = Vec::with_capacity(want);
        for &p in &self.slot_tables[slot][..want] {
            if p < 0 {
                break;
            }
            out.push(p as u32);
        }
        out
    }

    /// Exact unallocated prompt-page commitments summed per active slot so one slot's decode
    /// growth never masks another slot's still-unallocated prompt commitment (M1).
    fn pending_initial_pages(&self) -> usize {
        let mut pending = 0usize;
        for s in 0..self.max_slots {
            if self.slot_active[s] {
                let alloc_s = self.slot_allocated_pages(s);
                pending = pending.saturating_add(self.slot_initial_committed[s].saturating_sub(alloc_s));
            }
        }
        pending
    }

    /// Non-destructive check whether one more request of `expected_tokens` (`prompt + max_new`)
    /// can be safely admitted without violating VRAM or Host Park backing guarantees.
    pub fn can_admit_additional(&self, expected_tokens: usize, max_drafts: usize) -> bool {
        if self.active_order.len() >= self.max_slots {
            return false;
        }
        let worst_pages = expected_tokens
            .saturating_add(max_drafts)
            .div_ceil(PAGE_TOKENS)
            .min(self.max_pages_per_slot)
            + 1;
        let pending_initial = self.pending_initial_pages();
        let available_now = (self.free_list.len() + self.lru_cached.len()).saturating_sub(pending_initial);
        let min_need = if self.active_order.is_empty() {
            expected_tokens
                .div_ceil(PAGE_TOKENS)
                .min(self.max_pages_per_slot)
        } else {
            expected_tokens
                .div_ceil(PAGE_TOKENS)
                .min(self.max_pages_per_slot)
                .max(2)
        };
        if available_now < min_need {
            return false;
        }
        if self.active_order.is_empty() {
            return true;
        }
        let projected_reserved = self.reserved_pages_total.saturating_add(worst_pages);
        if projected_reserved <= self.total_pages {
            return true;
        }
        let slab = self.worst_case_park_slab_bytes(expected_tokens, 0, max_drafts);
        self.host_park_budget_bytes > 0
            && self.host_park_used_bytes.saturating_add(slab) <= self.host_park_budget_bytes
    }

    /// Update an already-active slot's worst-case page reservation and Host Park slab once
    /// `max_new` is known (e.g., inside `start_task_on_slot`).
    pub fn update_slot_reservation(
        &mut self,
        slot: usize,
        prompt_len: usize,
        max_new: usize,
        max_drafts: usize,
    ) -> Result<u64, String> {
        if slot >= self.max_slots || !self.slot_active[slot] {
            return Err(format!("Paged KV slot {slot} is not active"));
        }
        let new_worst = prompt_len
            .saturating_add(max_new)
            .saturating_add(max_drafts)
            .div_ceil(PAGE_TOKENS)
            .min(self.max_pages_per_slot)
            + 1;
        let old_worst = self.slot_reserved_pages[slot];
        let new_total = self
            .reserved_pages_total
            .saturating_sub(old_worst)
            .saturating_add(new_worst);
        let is_pinned = self.pinned_survivor() == Some(slot);
        let new_slab = if new_total > self.total_pages && !is_pinned {
            self.worst_case_park_slab_bytes(prompt_len, max_new, max_drafts)
        } else {
            0
        };
        let old_slab = self.slot_park_slab_bytes[slot];
        let new_park_used = self
            .host_park_used_bytes
            .saturating_sub(old_slab)
            .saturating_add(new_slab);
        if new_park_used > self.host_park_budget_bytes {
            return Err("insufficient host park RAM budget for updated slot reservation".into());
        }
        self.reserved_pages_total = new_total;
        self.slot_reserved_pages[slot] = new_worst;
        let new_init = prompt_len.div_ceil(PAGE_TOKENS).min(self.max_pages_per_slot) + 1;
        self.initial_committed_total = self
            .initial_committed_total
            .saturating_sub(self.slot_initial_committed[slot])
            .saturating_add(new_init);
        self.slot_initial_committed[slot] = new_init;
        self.host_park_used_bytes = new_park_used;
        self.slot_park_slab_bytes[slot] = new_slab;
        Ok(new_slab)
    }

    /// Clear all mapped pages of `slot` (keeping `slot_active` / reservation intact if active)
    /// and return a `PageTablePatch` resetting those logical entries to `UNALLOCATED_PAGE`.
    pub fn clear_slot_pages(&mut self, slot: usize) -> Option<PageTablePatch> {
        if slot >= self.max_slots {
            return None;
        }
        let mut last_allocated: Option<usize> = None;
        let mut released = Vec::new();
        for (lp, entry) in self.slot_tables[slot].iter_mut().enumerate() {
            if *entry >= 0 {
                released.push(*entry as u32);
                *entry = UNALLOCATED_PAGE;
                last_allocated = Some(lp);
            }
        }
        let active = self.slot_active[slot];
        let kept = self.slot_kept[slot];
        if active {
            for phys in released {
                self.decrement_active_ref(phys);
            }
        } else if kept {
            self.slot_kept[slot] = false;
            for phys in released {
                let meta = &mut self.pages[phys as usize];
                if meta.kept_owners.remove(&slot) {
                    meta.kept_refs = meta.kept_refs.saturating_sub(1);
                }
                if meta.state() == PageState::Free {
                    self.lru_cached.retain(|&p| p != phys);
                    self.free_list.push(phys);
                }
            }
        }
        last_allocated.map(|last| PageTablePatch {
            slot,
            first_page: 0,
            phys_pages: vec![UNALLOCATED_PAGE; last + 1],
        })
    }

    /// Replace `slot`'s mapped pages with `phys_pages` (e.g. adopting a resident checkpoint's
    /// physical pages for zero-copy prefix sharing) and return the GPU page-table patch.
    pub fn rebind_slot_pages(&mut self, slot: usize, phys_pages: &[u32]) -> Option<PageTablePatch> {
        if slot >= self.max_slots || !self.slot_active[slot] {
            return None;
        }
        let bind_len = phys_pages.len().min(self.max_pages_per_slot);
        // Pin target pages BEFORE clearing the slot so any page already owned exclusively by
        // `slot` never transiently drops to `Free` (and onto `free_list`).
        for &phys in &phys_pages[..bind_len] {
            self.promote_page_to_active(phys);
        }
        let old_patch = self.clear_slot_pages(slot);
        let old_len = old_patch.as_ref().map_or(0, |p| p.phys_pages.len());
        for (lp, &phys) in phys_pages[..bind_len].iter().enumerate() {
            self.slot_tables[slot][lp] = phys as i32;
        }
        let patch_len = old_len.max(bind_len);
        (patch_len > 0).then(|| PageTablePatch {
            slot,
            first_page: 0,
            phys_pages: self.slot_tables[slot][..patch_len].to_vec(),
        })
    }

    /// Capture full state before a multi-GPU (TP=2) mutation so any GPU upload failure can roll back.
    pub fn snapshot(&self) -> AllocatorSnapshot {
        AllocatorSnapshot {
            pages: self.pages.clone(),
            free_list: self.free_list.clone(),
            lru_cached: self.lru_cached.clone(),
            slot_tables: self.slot_tables.clone(),
            slot_active: self.slot_active.clone(),
            slot_kept: self.slot_kept.clone(),
            slot_reserved_pages: self.slot_reserved_pages.clone(),
            slot_initial_committed: self.slot_initial_committed.clone(),
            slot_park_slab_bytes: self.slot_park_slab_bytes.clone(),
            active_order: self.active_order.clone(),
            checkpoints: self.checkpoints.clone(),
            reserved_pages_total: self.reserved_pages_total,
            initial_committed_total: self.initial_committed_total,
            host_park_used_bytes: self.host_park_used_bytes,
        }
    }

    /// Roll back to a previously captured [`AllocatorSnapshot`].
    pub fn rollback(&mut self, snap: AllocatorSnapshot) {
        self.pages = snap.pages;
        self.free_list = snap.free_list;
        self.lru_cached = snap.lru_cached;
        self.slot_tables = snap.slot_tables;
        self.slot_active = snap.slot_active;
        self.slot_kept = snap.slot_kept;
        self.slot_reserved_pages = snap.slot_reserved_pages;
        self.slot_initial_committed = snap.slot_initial_committed;
        self.slot_park_slab_bytes = snap.slot_park_slab_bytes;
        self.active_order = snap.active_order;
        self.checkpoints = snap.checkpoints;
        self.reserved_pages_total = snap.reserved_pages_total;
        self.initial_committed_total = snap.initial_committed_total;
        self.host_park_used_bytes = snap.host_park_used_bytes;
    }

    /// Exact number of logical pages needed for a sequence at `len` tokens plus `1 + max_drafts`
    /// speculative tokens plus `1` CoW headroom page.
    #[inline]
    pub fn needed_pages_with_cow(len: usize, max_drafts: usize) -> usize {
        (len.saturating_add(1).saturating_add(max_drafts)).div_ceil(PAGE_TOKENS) + 1
    }

    /// Worst-case Host Park slab bytes needed to safely preempt an overcommitted slot.
    pub fn worst_case_park_slab_bytes(&self, prompt_len: usize, max_new: usize, max_drafts: usize) -> u64 {
        let max_tokens = prompt_len
            .saturating_add(max_new)
            .saturating_add(max_drafts)
            .min(self.max_pages_per_slot * PAGE_TOKENS);
        let max_pages = max_tokens.div_ceil(PAGE_TOKENS) as u64;
        self.fixed_slot_bytes_all_gpus
            .saturating_add(max_pages.saturating_mul(self.page_bytes_all_gpus))
    }

    /// Attempt to admit a request onto `slot` with optional reused prefix pages (`reused_phys`),
    /// reserving pages atomically (excluding `reused_phys` from evictable counts) and pre-reserving
    /// a worst-case Host Park slab whenever total worst-case reservations overcommit the VRAM pool.
    pub fn try_admit(
        &mut self,
        slot: usize,
        prompt_len: usize,
        max_new: usize,
        max_drafts: usize,
        reused_phys: &[u32],
    ) -> Result<AdmitOutcome, String> {
        if slot >= self.max_slots {
            return Err(format!("invalid Paged KV slot {slot} (max {})", self.max_slots));
        }
        if self.slot_active[slot] {
            return Err(format!("Paged KV slot {slot} is already active"));
        }

        let protected: HashSet<u32> = reused_phys.iter().copied().collect();
        let prompt_pages = prompt_len.div_ceil(PAGE_TOKENS).min(self.max_pages_per_slot);
        let is_first_active = self.active_order.is_empty();
        // L1: Solo admission on a minimum-size pool only needs the un-reused prompt delta pages
        // (0 when the solo prompt reuses all pages on a minimum-size pool); concurrent admissions
        // keep a +2-page CoW/decode margin.
        let initial_need = if is_first_active {
            prompt_pages.saturating_sub(reused_phys.len())
        } else {
            prompt_pages.saturating_sub(reused_phys.len()) + 2
        };
        let worst_pages = (prompt_len
            .saturating_add(max_new)
            .saturating_add(max_drafts))
        .div_ceil(PAGE_TOKENS)
        .min(self.max_pages_per_slot)
            + 1;

        // Evictable cached pages EXCLUDING any cached pages this request itself is about to reuse!
        // Subtract exact per-slot unallocated initial prompt commitments so concurrent admissions
        // never double-count physical pages and decode growth on one slot never masks another (M1).
        let evictable_cached = self
            .lru_cached
            .iter()
            .filter(|&&p| !protected.contains(&p))
            .count();
        let pending_initial = self.pending_initial_pages();
        let available_now = (self.free_list.len() + evictable_cached).saturating_sub(pending_initial);
        if available_now < initial_need {
            return Ok(AdmitOutcome::Deferred {
                reason: "insufficient physical pages for prompt admission",
            });
        }

        let projected_reserved = self.reserved_pages_total.saturating_add(worst_pages);
        let overcommits = projected_reserved > self.total_pages;

        let mut park_slab = 0u64;
        if overcommits {
            if is_first_active {
                // Single sequence exceeding pool should never happen when pool >= context_pages.
                if prompt_pages > self.total_pages {
                    return Ok(AdmitOutcome::Deferred {
                        reason: "prompt exceeds total Paged KV pool pages",
                    });
                }
            } else {
                // Overcommitted non-Pinned slot MUST pre-reserve worst-case Host Park backing.
                let needed_slab = self.worst_case_park_slab_bytes(prompt_len, max_new, max_drafts);
                if self.host_park_used_bytes.saturating_add(needed_slab) > self.host_park_budget_bytes {
                    return Ok(AdmitOutcome::Deferred {
                        reason: "insufficient host park RAM budget to back overcommitted slot",
                    });
                }
                park_slab = needed_slab;
            }
        }

        // Commit admission atomically: promote reused pages BEFORE releasing any prior Kept
        // ownership on `slot` so pages reused from this slot never transiently fall to `Free`
        // (and onto `free_list`), then populate the slot table and record reservation + slab.
        let reuse_len = reused_phys.len().min(self.max_pages_per_slot);
        for &phys in &reused_phys[..reuse_len] {
            self.promote_page_to_active(phys);
        }
        if self.slot_kept[slot] {
            self.release_kept_slot(slot);
        }
        for (lp, &phys) in reused_phys[..reuse_len].iter().enumerate() {
            self.slot_tables[slot][lp] = phys as i32;
        }
        self.slot_active[slot] = true;
        self.slot_reserved_pages[slot] = worst_pages;
        self.reserved_pages_total = self.reserved_pages_total.saturating_add(worst_pages);
        let init_commit = prompt_pages + 1;
        self.slot_initial_committed[slot] = init_commit;
        self.initial_committed_total = self.initial_committed_total.saturating_add(init_commit);
        self.slot_park_slab_bytes[slot] = park_slab;
        self.host_park_used_bytes = self.host_park_used_bytes.saturating_add(park_slab);
        self.active_order.push_back(slot);

        Ok(AdmitOutcome::Admitted {
            pinned_survivor: is_first_active,
            host_park_slab_bytes: park_slab,
        })
    }

    /// Ensure logical pages covering `[write_from_pos .. needed_end_pos)` are allocated and
    /// exclusively writable (performing CoW on shared pages) for active `slot`.
    /// Returns `Err` if physical pages are exhausted even after evicting all non-protected `Cached`
    /// pages (caller should preempt the youngest non-Pinned slot using [`Self::preempt_victim`]).
    pub fn ensure_slot_writable(
        &mut self,
        slot: usize,
        write_from_pos: usize,
        needed_end_pos: usize,
    ) -> Result<WritePlan, String> {
        if slot >= self.max_slots || !self.slot_active[slot] {
            return Err(format!("Paged KV slot {slot} is not active"));
        }
        let end_pages = needed_end_pos.div_ceil(PAGE_TOKENS);
        if end_pages > self.max_pages_per_slot {
            return Err(format!(
                "Paged KV request length {needed_end_pos} exceeds allocated context ({})",
                self.max_pages_per_slot * PAGE_TOKENS
            ));
        }
        let mut plan = WritePlan::default();
        if needed_end_pos == 0 {
            return Ok(plan);
        }

        let write_first_page = write_from_pos / PAGE_TOKENS;
        let mut dirty_first: Option<usize> = None;
        let mut dirty_last: usize = 0;

        for lp in 0..end_pages {
            let cur = self.slot_tables[slot][lp];
            if cur == UNALLOCATED_PAGE {
                if lp < write_first_page {
                    return Err(format!(
                        "Paged KV invariant violation: logical page {lp} before write_from_pos {write_from_pos} is unallocated on slot {slot}"
                    ));
                }
                let phys = self.alloc_one_page(&mut plan.evictions)?;
                self.slot_tables[slot][lp] = phys as i32;
                dirty_first.get_or_insert(lp);
                dirty_last = lp;
            } else if lp >= write_first_page {
                let phys = cur as u32;
                let meta = &self.pages[phys as usize];
                if meta.total_refs() > 1 {
                    let prefix_tokens = if lp == write_first_page {
                        write_from_pos & PAGE_MASK
                    } else {
                        0
                    };
                    // Try allocating a fresh CoW target page first; if under critical pressure and
                    // ONLY inactive Kept/checkpoint owners share this page, invalidate them in-place!
                    match self.alloc_one_page(&mut plan.evictions) {
                        Ok(new_phys) => {
                            if prefix_tokens > 0 {
                                plan.cow_copies.push(CowCopy {
                                    slot,
                                    logical_page: lp,
                                    src_phys: phys,
                                    dst_phys: new_phys,
                                    prefix_tokens,
                                });
                            }
                            self.decrement_active_ref(phys);
                            self.slot_tables[slot][lp] = new_phys as i32;
                            dirty_first.get_or_insert(lp);
                            dirty_last = lp;
                        }
                        Err(err) => {
                            if self.pages[phys as usize].active_refs == 1 {
                                self.invalidate_inactive_owners_of(phys, &mut plan.evictions);
                            } else {
                                return Err(err);
                            }
                        }
                    }
                }
            }
        }

        if let Some(first) = dirty_first {
            plan.table_patches.push(PageTablePatch {
                slot,
                first_page: first,
                phys_pages: self.slot_tables[slot][first..=dirty_last].to_vec(),
            });
        }
        Ok(plan)
    }

    /// Select the youngest non-Pinned active slot to preempt to its pre-reserved Host Park slab.
    pub fn choose_preempt_victim(&self) -> Option<usize> {
        if self.active_order.len() <= 1 {
            return None;
        }
        self.active_order.back().copied()
    }

    /// Preempt active `slot` after caller has copied its KV pages + fixed states into its
    /// pre-reserved Host Park slab. Frees its physical pages back to `Free`/`Cached` and removes
    /// its VRAM reservation while keeping its Host Park slab intact until re-admission.
    pub fn finish_preempt_slot(&mut self, slot: usize) -> Vec<u32> {
        let mut released = Vec::new();
        if !self.slot_active[slot] {
            return released;
        }
        for entry in &mut self.slot_tables[slot] {
            if *entry >= 0 {
                released.push(*entry as u32);
                *entry = UNALLOCATED_PAGE;
            }
        }
        for &phys in &released {
            self.decrement_active_ref(phys);
        }
        self.slot_active[slot] = false;
        self.reserved_pages_total = self.reserved_pages_total.saturating_sub(self.slot_reserved_pages[slot]);
        self.slot_reserved_pages[slot] = 0;
        self.initial_committed_total = self.initial_committed_total.saturating_sub(self.slot_initial_committed[slot]);
        self.slot_initial_committed[slot] = 0;
        self.active_order.retain(|&s| s != slot);
        released
    }

    /// Release a preempted slot's Host Park slab once it has been re-admitted or cancelled.
    pub fn release_host_park_slab(&mut self, slot: usize) {
        self.host_park_used_bytes = self
            .host_park_used_bytes
            .saturating_sub(self.slot_park_slab_bytes[slot]);
        self.slot_park_slab_bytes[slot] = 0;
    }

    /// Transition a normally completed active `slot` into `Kept` (moving its pages from `Active`
    /// to `Cached` / LRU so subsequent multi-turn prompts reuse its KV with zero recompute).
    pub fn complete_slot_to_kept(&mut self, slot: usize) {
        if slot >= self.max_slots || !self.slot_active[slot] {
            return;
        }
        self.slot_active[slot] = false;
        self.slot_kept[slot] = true;
        self.reserved_pages_total = self.reserved_pages_total.saturating_sub(self.slot_reserved_pages[slot]);
        self.slot_reserved_pages[slot] = 0;
        self.initial_committed_total = self.initial_committed_total.saturating_sub(self.slot_initial_committed[slot]);
        self.slot_initial_committed[slot] = 0;
        self.release_host_park_slab(slot);
        self.active_order.retain(|&s| s != slot);

        let pages: Vec<u32> = self.slot_tables[slot]
            .iter()
            .filter_map(|&p| (p >= 0).then_some(p as u32))
            .collect();
        for phys in pages {
            let meta = &mut self.pages[phys as usize];
            meta.active_refs = meta.active_refs.saturating_sub(1);
            if meta.kept_owners.insert(slot) {
                meta.kept_refs += 1;
            }
            if meta.state() == PageState::Cached && !self.lru_cached.contains(&phys) {
                self.lru_cached.push_back(phys);
            }
        }
    }

    /// Immediately release a cancelled or failed active `slot` (pages with no other owners return
    /// directly to `Free`; shared pages transition to `Cached` if held by checkpoints/other slots).
    pub fn cancel_active_slot(&mut self, slot: usize) {
        if slot >= self.max_slots || !self.slot_active[slot] {
            return;
        }
        self.slot_active[slot] = false;
        self.reserved_pages_total = self.reserved_pages_total.saturating_sub(self.slot_reserved_pages[slot]);
        self.slot_reserved_pages[slot] = 0;
        self.initial_committed_total = self.initial_committed_total.saturating_sub(self.slot_initial_committed[slot]);
        self.slot_initial_committed[slot] = 0;
        self.release_host_park_slab(slot);
        self.active_order.retain(|&s| s != slot);

        let mut released = Vec::new();
        for entry in &mut self.slot_tables[slot] {
            if *entry >= 0 {
                released.push(*entry as u32);
                *entry = UNALLOCATED_PAGE;
            }
        }
        for phys in released {
            self.decrement_active_ref(phys);
        }
    }

    /// Register a named checkpoint referencing the first `num_pages` logical pages currently held
    /// by `slot`. Replaces any previous checkpoint with the same `name`.
    pub fn register_checkpoint(&mut self, name: &str, slot: usize, num_pages: usize) -> Result<(), String> {
        if slot >= self.max_slots {
            return Err(format!("invalid Paged KV slot {slot}"));
        }
        self.unregister_checkpoint(name);
        let limit = num_pages.min(self.max_pages_per_slot);
        let mut phys_list = Vec::with_capacity(limit);
        for &p in &self.slot_tables[slot][..limit] {
            if p < 0 {
                return Err(format!("checkpoint {name} references unallocated logical page in slot {slot}"));
            }
            phys_list.push(p as u32);
        }
        for &phys in &phys_list {
            let meta = &mut self.pages[phys as usize];
            if meta.checkpoint_owners.insert(name.to_string()) {
                meta.checkpoint_refs += 1;
            }
            if meta.state() == PageState::Cached && !self.lru_cached.contains(&phys) {
                self.lru_cached.push_back(phys);
            }
        }
        self.checkpoints.insert(name.to_string(), phys_list);
        Ok(())
    }

    /// Remove a named checkpoint and release its `checkpoint_refs`.
    pub fn unregister_checkpoint(&mut self, name: &str) {
        let Some(phys_list) = self.checkpoints.remove(name) else {
            return;
        };
        for phys in phys_list {
            let meta = &mut self.pages[phys as usize];
            if meta.checkpoint_owners.remove(name) {
                meta.checkpoint_refs = meta.checkpoint_refs.saturating_sub(1);
            }
            if meta.state() == PageState::Free {
                self.lru_cached.retain(|&p| p != phys);
                self.free_list.push(phys);
            }
        }
    }

    /// Rename a tracked checkpoint (`from` -> `to`), replacing any existing `to` entry and
    /// updating per-page `checkpoint_owners` cleanly without losing refcounts (B1).
    pub fn rename_checkpoint(&mut self, from: &str, to: &str) {
        if from == to {
            return;
        }
        self.unregister_checkpoint(to);
        let Some(phys_list) = self.checkpoints.remove(from) else {
            return;
        };
        for &phys in &phys_list {
            let meta = &mut self.pages[phys as usize];
            if meta.checkpoint_owners.remove(from) {
                meta.checkpoint_owners.insert(to.to_string());
            }
        }
        self.checkpoints.insert(to.to_string(), phys_list);
    }

    /// Atomically swap two tracked checkpoints (`a` <-> `b`) and their per-page `checkpoint_owners`
    /// so `root_resumed` (`root` <-> `root_before`) never mixes K/V pages across clients (B1).
    pub fn swap_checkpoints(&mut self, a: &str, b: &str) {
        if a == b {
            return;
        }
        let list_a = self.checkpoints.remove(a);
        let list_b = self.checkpoints.remove(b);
        if let Some(ref pages_a) = list_a {
            for &phys in pages_a {
                let meta = &mut self.pages[phys as usize];
                if meta.checkpoint_owners.remove(a) {
                    meta.checkpoint_refs = meta.checkpoint_refs.saturating_sub(1);
                }
            }
        }
        if let Some(ref pages_b) = list_b {
            for &phys in pages_b {
                let meta = &mut self.pages[phys as usize];
                if meta.checkpoint_owners.remove(b) {
                    meta.checkpoint_refs = meta.checkpoint_refs.saturating_sub(1);
                }
            }
        }
        if let Some(pages_a) = list_a {
            for &phys in &pages_a {
                let meta = &mut self.pages[phys as usize];
                if meta.checkpoint_owners.insert(b.to_string()) {
                    meta.checkpoint_refs += 1;
                }
            }
            self.checkpoints.insert(b.to_string(), pages_a);
        }
        if let Some(pages_b) = list_b {
            for &phys in &pages_b {
                let meta = &mut self.pages[phys as usize];
                if meta.checkpoint_owners.insert(a.to_string()) {
                    meta.checkpoint_refs += 1;
                }
            }
            self.checkpoints.insert(a.to_string(), pages_b);
        }
    }

    /// Physical pages referenced by a named checkpoint (if still resident and not evicted).
    pub fn checkpoint_pages(&self, name: &str) -> Option<&[u32]> {
        self.checkpoints.get(name).map(Vec::as_slice)
    }

    /// Release a `Kept` slot's references and clear its page table.
    pub fn release_kept_slot(&mut self, slot: usize) {
        if slot >= self.max_slots || !self.slot_kept[slot] {
            return;
        }
        self.slot_kept[slot] = false;
        for entry in &mut self.slot_tables[slot] {
            if *entry >= 0 {
                let phys = *entry as u32;
                *entry = UNALLOCATED_PAGE;
                let meta = &mut self.pages[phys as usize];
                if meta.kept_owners.remove(&slot) {
                    meta.kept_refs = meta.kept_refs.saturating_sub(1);
                }
                if meta.state() == PageState::Free {
                    self.lru_cached.retain(|&p| p != phys);
                    self.free_list.push(phys);
                }
            }
        }
    }

    fn promote_page_to_active(&mut self, phys: u32) {
        let prev_state = self.pages[phys as usize].state();
        self.pages[phys as usize].active_refs += 1;
        match prev_state {
            PageState::Cached => {
                self.lru_cached.retain(|&p| p != phys);
            }
            PageState::Free => {
                self.free_list.retain(|&p| p != phys);
            }
            PageState::Active => {}
        }
    }

    fn decrement_active_ref(&mut self, phys: u32) {
        let meta = &mut self.pages[phys as usize];
        meta.active_refs = meta.active_refs.saturating_sub(1);
        match meta.state() {
            PageState::Free => {
                self.lru_cached.retain(|&p| p != phys);
                self.free_list.push(phys);
            }
            PageState::Cached => {
                if !self.lru_cached.contains(&phys) {
                    self.lru_cached.push_back(phys);
                }
            }
            PageState::Active => {}
        }
    }

    fn invalidate_inactive_owners_of(&mut self, phys: u32, evictions: &mut EvictionPlan) {
        let kept_list: Vec<usize> = self.pages[phys as usize].kept_owners.iter().copied().collect();
        let ckpt_list: Vec<String> = self.pages[phys as usize].checkpoint_owners.iter().cloned().collect();
        for s in kept_list {
            self.release_kept_slot(s);
            if !evictions.evicted_kept_slots.contains(&s) {
                evictions.evicted_kept_slots.push(s);
            }
        }
        for name in ckpt_list {
            self.unregister_checkpoint(&name);
            if !evictions.evicted_checkpoints.contains(&name) {
                evictions.evicted_checkpoints.push(name);
            }
        }
    }

    fn alloc_one_page(&mut self, evictions: &mut EvictionPlan) -> Result<u32, String> {
        while let Some(phys) = self.free_list.pop() {
            if self.pages[phys as usize].state() != PageState::Free {
                continue;
            }
            self.pages[phys as usize].active_refs = 1;
            return Ok(phys);
        }
        while let Some(victim) = self.lru_cached.pop_front() {
            if self.pages[victim as usize].state() != PageState::Cached {
                continue;
            }
            self.invalidate_inactive_owners_of(victim, evictions);
            // Invalidating all inactive owners pushed `victim` (and possibly sibling pages) onto `free_list`.
            while let Some(phys) = self.free_list.pop() {
                if self.pages[phys as usize].state() != PageState::Free {
                    continue;
                }
                self.pages[phys as usize].active_refs = 1;
                return Ok(phys);
            }
        }
        Err("Paged KV physical page pool exhausted".into())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn page_bytes_and_vram_sizing_match_r9700_budgets() {
        const MIB: u64 = 1 << 20;
        const GIB: u64 = 1 << 30;
        // Q8_0 (272 B/row), 10 QSA layers (+256 B/layer channel de-aliasing pad): TP=2 = 1,722,880 B, TP=1 = 3,115,520 B.
        let p_tp2 = paged_kv_page_bytes_per_gpu(10, 2, 272);
        let p_tp1 = paged_kv_page_bytes_per_gpu(10, 4, 272);
        assert_eq!(p_tp2, 1_722_880);
        assert_eq!(p_tp1, 3_115_520);

        let fixed_tp2 = paged_fixed_slot_bytes_per_gpu(crate::shape::QWEN4, true, true);
        let fixed_tp1 = paged_fixed_slot_bytes_per_gpu(crate::shape::QWEN4, false, true);
        assert!(fixed_tp2 < 80 * MIB, "fixed_tp2={fixed_tp2}");
        assert!(fixed_tp1 < 150 * MIB, "fixed_tp1={fixed_tp1}");

        // 2xR9700 Auto: ~6.51 GiB post-slot0-fixed, ~2.6 GiB headroom -> 8 seats + >2000 pages!
        let plan_2gpu = plan_qwen_paged_kv(
            ParallelMode::Auto,
            262_144,
            (6.51 * GIB as f64) as u64,
            (2.60 * GIB as f64) as u64,
            p_tp2,
            fixed_tp2,
        )
        .unwrap();
        assert_eq!(plan_2gpu.seats, 8);
        assert!(plan_2gpu.total_pages >= 2000, "pages={}", plan_2gpu.total_pages);
        assert!(plan_2gpu.warning.is_none());

        // 1xR9700 Auto: ~6.42 GiB post-slot0-fixed, ~2.6 GiB headroom -> 256K guaranteed + 6..7 seats
        let plan_1gpu_auto = plan_qwen_paged_kv(
            ParallelMode::Auto,
            262_144,
            (6.42 * GIB as f64) as u64,
            (2.60 * GIB as f64) as u64,
            p_tp1,
            fixed_tp1,
        )
        .unwrap();
        assert!((3..=7).contains(&plan_1gpu_auto.seats), "seats={}", plan_1gpu_auto.seats);
        assert!(plan_1gpu_auto.total_pages >= 1024);

        // 1xR9700 Fixed(8): ~0.93 GiB headroom -> full 8 seats + >= 1,400 pages!
        let plan_1gpu_fixed = plan_qwen_paged_kv(
            ParallelMode::Fixed(8),
            262_144,
            (6.42 * GIB as f64) as u64,
            (0.93 * GIB as f64) as u64,
            p_tp1,
            fixed_tp1,
        )
        .unwrap();
        assert_eq!(plan_1gpu_fixed.seats, 8);
        assert!(plan_1gpu_fixed.total_pages >= 1400, "pages={}", plan_1gpu_fixed.total_pages);

        // Fixed(12) clamps to 8 WITH an explicit warning (never silent).
        let plan_clamp = plan_qwen_paged_kv(
            ParallelMode::Fixed(12),
            262_144,
            (6.51 * GIB as f64) as u64,
            (0.93 * GIB as f64) as u64,
            p_tp2,
            fixed_tp2,
        )
        .unwrap();
        assert_eq!(plan_clamp.seats, 8);
        assert!(plan_clamp.warning.is_some());

        // Low VRAM (< 1x context): falls back to None (Single).
        assert!(plan_qwen_paged_kv(
            ParallelMode::Auto,
            262_144,
            (2.0 * GIB as f64) as u64,
            (0.93 * GIB as f64) as u64,
            p_tp1,
            fixed_tp1,
        )
        .is_none());
    }

    #[test]
    fn three_state_lifecycle_cow_and_atomic_invalidation() {
        let mut alloc = PagedKvAllocator::new(6, 4, 2048, 1_720_320, 70 << 20, 1 << 30);
        // Admit slot 0 and write 300 tokens (pages 0 and 1).
        assert!(matches!(
            alloc.try_admit(0, 300, 100, 7, &[]).unwrap(),
            AdmitOutcome::Admitted { pinned_survivor: true, .. }
        ));
        let wp0 = alloc.ensure_slot_writable(0, 0, 300).unwrap();
        assert_eq!(wp0.table_patches.len(), 1);
        assert_eq!(wp0.table_patches[0].phys_pages.len(), 2);
        let p0 = alloc.slot_table(0)[0] as u32;
        let p1 = alloc.slot_table(0)[1] as u32;
        assert_eq!(alloc.page_state(p0), PageState::Active);
        assert_eq!(alloc.page_state(p1), PageState::Active);

        // Save checkpoint "root" on page 0 + complete slot 0 to Kept (both p0, p1 -> Cached).
        alloc.register_checkpoint("root", 0, 1).unwrap();
        alloc.complete_slot_to_kept(0);
        assert_eq!(alloc.page_state(p0), PageState::Cached);
        assert_eq!(alloc.page_state(p1), PageState::Cached);
        assert_eq!(alloc.cached_pages(), 2);

        // Admit slot 1 reusing [p0, p1] and writing from pos 280 (tail inside shared p1 -> CoW!).
        assert!(matches!(
            alloc.try_admit(1, 300, 100, 7, &[p0, p1]).unwrap(),
            AdmitOutcome::Admitted { .. }
        ));
        let wp1 = alloc.ensure_slot_writable(1, 280, 320).unwrap();
        assert_eq!(wp1.cow_copies.len(), 1, "shared tail page p1 must trigger CoW");
        assert_eq!(wp1.cow_copies[0].src_phys, p1);
        assert_eq!(wp1.cow_copies[0].prefix_tokens, 280 & PAGE_MASK);
        let p1_cow = wp1.cow_copies[0].dst_phys;
        assert_ne!(p1_cow, p1);
        assert_eq!(alloc.slot_table(1)[0], p0 as i32);
        assert_eq!(alloc.slot_table(1)[1], p1_cow as i32);
        // Original p1 is still intact in Cached (held by Kept slot 0)!
        assert_eq!(alloc.page_state(p1), PageState::Cached);

        // Fill all 6 pages on slot 1 (pages 0..=5) -> exceeds 3 remaining free pages and triggers LRU eviction of Kept slot 0 and p1!
        let wp_fill = alloc.ensure_slot_writable(1, 512, 1536).unwrap();
        assert!(wp_fill.evictions.evicted_kept_slots.contains(&0));
        assert!(alloc.checkpoint_pages("root").is_some(), "p0 is still Active in slot 1");

        // Cancel slot 1 -> p0 transitions back to Cached (owned by root), others return to Free.
        alloc.cancel_active_slot(1);
        assert_eq!(alloc.page_state(p0), PageState::Cached);
        alloc.unregister_checkpoint("root");
        assert_eq!(alloc.free_pages(), 6);
        assert_eq!(alloc.active_pages(), 0);
        assert_eq!(alloc.cached_pages(), 0);
    }

    #[test]
    fn tp2_two_phase_rollback_restores_exact_state() {
        let mut alloc = PagedKvAllocator::new(8, 4, 2048, 1_720_320, 70 << 20, 1 << 30);
        alloc.try_admit(0, 256, 256, 7, &[]).unwrap();
        let snap = alloc.snapshot();
        let free_before = alloc.free_pages();
        let wp = alloc.ensure_slot_writable(0, 0, 512).unwrap();
        assert_eq!(wp.table_patches[0].phys_pages.len(), 2);
        assert_eq!(alloc.free_pages(), free_before - 2);
        // Simulate GPU 1 H2D failure -> rollback.
        alloc.rollback(snap);
        assert_eq!(alloc.free_pages(), free_before);
        assert_eq!(alloc.slot_allocated_pages(0), 0);
    }

    #[test]
    fn overcommit_with_host_park_preemption_never_deadlocks() {
        // Tiny 10-page VRAM pool, 8 seats, ample Host Park budget -> 4 slots overcommit safely.
        let page_b = 1_720_320u64;
        let fixed_b = 70 << 20;
        let mut alloc = PagedKvAllocator::new(10, 8, 2048, page_b, fixed_b, 2 << 30);

        // Admit 3 active slots (slot 0 is Pinned Survivor; slots 1 & 2 overcommit with Host Park).
        assert!(matches!(
            alloc.try_admit(0, 512, 1024, 7, &[]).unwrap(),
            AdmitOutcome::Admitted { pinned_survivor: true, host_park_slab_bytes: 0 }
        ));
        assert!(matches!(
            alloc.try_admit(1, 512, 1024, 7, &[]).unwrap(),
            AdmitOutcome::Admitted { pinned_survivor: false, host_park_slab_bytes: b } if b > 0
        ));
        assert!(matches!(
            alloc.try_admit(2, 512, 1024, 7, &[]).unwrap(),
            AdmitOutcome::Admitted { pinned_survivor: false, host_park_slab_bytes: b } if b > 0
        ));

        // Grow all 3 slots until pool hits pressure (each takes 3 pages = 9/10 used).
        alloc.ensure_slot_writable(0, 0, 768).unwrap();
        alloc.ensure_slot_writable(1, 0, 768).unwrap();
        alloc.ensure_slot_writable(2, 0, 768).unwrap();
        assert_eq!(alloc.free_pages(), 1);

        // Now Pinned Survivor (slot 0) needs 2 more pages -> OOM -> preempt youngest victim (slot 2)!
        assert!(alloc.ensure_slot_writable(0, 768, 1280).is_err());
        let victim = alloc.choose_preempt_victim().unwrap();
        assert_eq!(victim, 2);
        let released = alloc.finish_preempt_slot(victim);
        assert_eq!(released.len(), 3);
        // Pinned Survivor now succeeds and completes!
        alloc.ensure_slot_writable(0, 768, 1280).unwrap();
        alloc.complete_slot_to_kept(0);
        // Next survivor (slot 1) finishes, then victim (slot 2) releases its park slab and re-admits cleanly.
        alloc.complete_slot_to_kept(1);
        alloc.release_host_park_slab(2);
        assert!(matches!(
            alloc.try_admit(2, 768, 512, 7, &[]).unwrap(),
            AdmitOutcome::Admitted { pinned_survivor: true, .. }
        ));
        alloc.cancel_active_slot(2);
        alloc.release_kept_slot(0);
        alloc.release_kept_slot(1);
        assert_eq!(alloc.free_pages(), 10);
        assert_eq!(alloc.host_park_used_bytes(), 0);
    }

    #[test]
    fn insufficient_host_park_ram_refuses_unsafe_overcommit() {
        // Tiny Host Park budget (1 MiB) -> slot 0 admitted, overcommitted slot 1 MUST be deferred.
        let mut alloc = PagedKvAllocator::new(8, 4, 4096, 1_720_320, 70 << 20, 1 << 20);
        assert!(matches!(
            alloc.try_admit(0, 512, 1024, 7, &[]).unwrap(),
            AdmitOutcome::Admitted { pinned_survivor: true, .. }
        ));
        assert!(matches!(
            alloc.try_admit(1, 512, 1024, 7, &[]).unwrap(),
            AdmitOutcome::Deferred { .. }
        ));
    }

    #[test]
    fn reusing_kept_slot_and_rebind_never_duplicates_free_list_or_cow_self() {
        let mut alloc = PagedKvAllocator::new(8, 4, 4096, 1_720_320, 70 << 20, 1 << 30);
        // Slot 0 allocates 1 page [p0], registers a checkpoint, then transitions to Kept.
        assert!(matches!(
            alloc.try_admit(0, 100, 100, 7, &[]).unwrap(),
            AdmitOutcome::Admitted { .. }
        ));
        alloc.ensure_slot_writable(0, 0, 100).unwrap();
        let p0 = alloc.slot_table(0)[0] as u32;
        alloc.complete_slot_to_kept(0);
        assert_eq!(alloc.page_state(p0), PageState::Cached);

        // Re-admit slot 0 reusing its own exclusive Kept page p0 (previously pushed p0 onto free_list!).
        assert!(matches!(
            alloc.try_admit(0, 150, 100, 7, &[p0]).unwrap(),
            AdmitOutcome::Admitted { .. }
        ));
        assert_eq!(alloc.page_state(p0), PageState::Active);
        assert!(!alloc.free_list.contains(&p0), "reused active page p0 must never remain in free_list");

        // Register checkpoint on p0, rebind slot 0 to &[p0], then trigger CoW on slot 0 at token 100.
        alloc.register_checkpoint("cp0", 0, 1).unwrap();
        alloc.rebind_slot_pages(0, &[p0]);
        assert!(!alloc.free_list.contains(&p0), "rebound active page p0 must never enter free_list");
        let wp = alloc.ensure_slot_writable(0, 100, 120).unwrap();
        assert_eq!(wp.cow_copies.len(), 1);
        assert_ne!(wp.cow_copies[0].src_phys, wp.cow_copies[0].dst_phys, "CoW must never copy a page onto itself");
        assert_eq!(wp.cow_copies[0].prefix_tokens, 100);
    }

    #[test]
    fn root_and_root_before_rename_and_swap_preserves_exact_pages_and_refcounts() {
        let mut alloc = PagedKvAllocator::new(16, 4, 4096, 1_720_320, 70 << 20, 0);
        // Client 1 saves R1 as "root" on slot 0.
        assert!(matches!(alloc.try_admit(0, 512, 64, 7, &[]).unwrap(), AdmitOutcome::Admitted { .. }));
        alloc.ensure_slot_writable(0, 0, 512).unwrap();
        let r1 = alloc.allocated_phys_pages(0, 512);
        alloc.register_checkpoint("root", 0, 2).unwrap();
        alloc.complete_slot_to_kept(0);

        // Client 2 saves R2 as "root" on slot 1: "root" -> "root_before" first, then "root" = R2.
        assert!(matches!(alloc.try_admit(1, 512, 64, 7, &[]).unwrap(), AdmitOutcome::Admitted { .. }));
        alloc.ensure_slot_writable(1, 0, 512).unwrap();
        let r2 = alloc.allocated_phys_pages(1, 512);
        assert_ne!(r1, r2);
        alloc.rename_checkpoint("root", "root_before");
        alloc.register_checkpoint("root", 1, 2).unwrap();
        assert_eq!(alloc.checkpoint_pages("root_before"), Some(r1.as_slice()));
        assert_eq!(alloc.checkpoint_pages("root"), Some(r2.as_slice()));
        alloc.complete_slot_to_kept(1);

        // Client 1 resumes from "root_before" (R1) -> swaps "root" <-> "root_before".
        alloc.swap_checkpoints("root", "root_before");
        assert_eq!(alloc.checkpoint_pages("root"), Some(r1.as_slice()));
        assert_eq!(alloc.checkpoint_pages("root_before"), Some(r2.as_slice()));

        // Unregistering both must cleanly drop all checkpoint refs and return pages to Free once kept released.
        alloc.release_kept_slot(0);
        alloc.release_kept_slot(1);
        alloc.unregister_checkpoint("root");
        alloc.unregister_checkpoint("root_before");
        assert_eq!(alloc.free_pages(), 16);
    }

    #[test]
    fn per_slot_pending_initial_never_masks_sibling_prompt_commitment() {
        let mut alloc = PagedKvAllocator::new(12, 4, 3072, 1_720_320, 70 << 20, 1 << 30);
        // Slot 0 admits 1-page prompt (initial=1) + 4-page decode, grows to 4 allocated pages.
        assert!(matches!(alloc.try_admit(0, 256, 1024, 7, &[]).unwrap(), AdmitOutcome::Admitted { .. }));
        alloc.ensure_slot_writable(0, 0, 1024).unwrap();
        assert_eq!(alloc.slot_allocated_pages(0), 4);
        // Slot 1 admits 2-page prompt (`slot_initial_committed = 2 + 1 = 3`) without allocating pages yet.
        assert!(matches!(alloc.try_admit(1, 512, 256, 7, &[]).unwrap(), AdmitOutcome::Admitted { .. }));
        // Exact pending_initial must still reflect slot 1's 3 unallocated initial pages (not masked by slot 0's +3 decode growth).
        assert_eq!(alloc.pending_initial_pages(), 3);
        assert_eq!(alloc.free_pages(), 8);
        // Only 8 - 3 = 5 pages truly unencumbered, so a 4-page (+2 margin = 6) third request must be deferred.
        assert!(matches!(
            alloc.try_admit(2, 1024, 0, 7, &[]).unwrap(),
            AdmitOutcome::Deferred { .. }
        ));
    }

    #[test]
    fn branch_at_prefix_on_kept_slot_preserves_checkpoint_and_reuses_common_pages() {
        let mut alloc = PagedKvAllocator::new(256, 4, 32768, 1_720_320, 70 << 20, 0);
        // Conversation reaches 30K tokens (118 pages), saving a checkpoint at 20K tokens (79 pages).
        assert!(matches!(alloc.try_admit(0, 30_000, 256, 7, &[]).unwrap(), AdmitOutcome::Admitted { .. }));
        alloc.ensure_slot_writable(0, 0, 30_000).unwrap();
        let prefix_20k = alloc.allocated_phys_pages(0, 20_000);
        assert_eq!(prefix_20k.len(), 79);
        alloc.register_checkpoint("turn", 0, prefix_20k.len()).unwrap();
        alloc.complete_slot_to_kept(0);

        // Branch at 20K on the same slot: reuses the 79 prefix pages; tail pages 79..118 are released.
        assert!(matches!(
            alloc.try_admit(0, 24_000, 256, 7, &prefix_20k).unwrap(),
            AdmitOutcome::Admitted { .. }
        ));
        // Writing past 20K triggers CoW on boundary page 78 (20000 % 256 != 0) without mutating checkpoint page 78.
        let wp = alloc.ensure_slot_writable(0, 20_000, 24_000).unwrap();
        assert_eq!(wp.cow_copies.len(), 1);
        assert_eq!(wp.cow_copies[0].src_phys, prefix_20k[78]);
        assert_ne!(wp.cow_copies[0].dst_phys, prefix_20k[78]);
        // Checkpoint "turn" must still hold the exact original 20K prefix pages intact.
        assert_eq!(alloc.checkpoint_pages("turn"), Some(prefix_20k.as_slice()));
    }

    #[test]
    fn ensure_slot_writable_rejects_unallocated_prefix_page_before_write_from() {
        let mut alloc = PagedKvAllocator::new(16, 4, 4096, 1_720_320, 70 << 20, 0);
        // Slot 0 only reuses page 0 (256 tokens), leaving pages 1..3 unallocated.
        assert!(matches!(alloc.try_admit(0, 1024, 64, 7, &[]).unwrap(), AdmitOutcome::Admitted { .. }));
        alloc.ensure_slot_writable(0, 0, 256).unwrap();
        // Attempting to write starting at token 1024 (page 4) while pages 1..3 are missing must fail.
        let err = alloc.ensure_slot_writable(0, 1024, 1280).unwrap_err();
        assert!(err.contains("unallocated"), "unexpected error: {err}");
    }

    #[test]
    fn solo_full_context_reusing_all_pages_is_admitted_on_minimum_pool() {
        // Pool has exactly 4 pages (= 1024 tokens); slot 0 fills all 4 pages then becomes Kept.
        let mut alloc = PagedKvAllocator::new(4, 2, 1024, 1_720_320, 70 << 20, 0);
        assert!(matches!(alloc.try_admit(0, 1024, 0, 7, &[]).unwrap(), AdmitOutcome::Admitted { .. }));
        alloc.ensure_slot_writable(0, 0, 1024).unwrap();
        let all_pages = alloc.allocated_phys_pages(0, 1024);
        assert_eq!(all_pages.len(), 4);
        alloc.complete_slot_to_kept(0);
        // Re-admitting solo reusing all 4 pages must succeed (initial_need == 0 <= available_now == 0).
        assert!(matches!(
            alloc.try_admit(0, 1024, 0, 7, &all_pages).unwrap(),
            AdmitOutcome::Admitted { .. }
        ));
    }
}
