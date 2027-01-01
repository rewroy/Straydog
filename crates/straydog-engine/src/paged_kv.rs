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
use crate::paged_kv_pool::{ImmediatePoolSnapshot, PhysicalPagePool};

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

/// Pure shape-based computation of the per-GPU VRAM bytes `sd_verify_reserve` will allocate for
/// slot 0's DeltaNet layers (snapshots + 64-row verify projection buffers for Qwen4 / Qwen3.8),
/// matching `Backend::slot0_verify_reserve_bytes` before state tensors have been allocated.
pub fn shape_slot0_verify_reserve_bytes(shape: crate::shape::Shape, parts: bool) -> u64 {
    let denom: u64 = if parts { 2 } else { 1 };
    let head = crate::shape::DELTA_HEAD as u64;
    let conv_b = 4u64
        .saturating_mul(shape.delta_channels() as u64 / denom)
        .saturating_mul(4);
    let delta_b = (shape.delta_value_heads as u64)
        .saturating_mul(head)
        .saturating_div(denom)
        .saturating_mul(head)
        .saturating_mul(4);
    let proj_floats =
        (shape.delta_channels() as u64 + shape.delta_value_heads as u64 * (head + 2)) / denom;
    let vmax = shape.verify_max_rows() as u64;
    let proj_bytes = vmax.saturating_mul(proj_floats).saturating_mul(4);
    let per_layer = conv_b
        .saturating_add(delta_b)
        .saturating_add(crate::gpu::ALLOCATION_TAIL)
        .saturating_add(proj_bytes)
        .saturating_add(crate::gpu::ALLOCATION_TAIL);
    (shape.delta_layers() as u64).saturating_mul(per_layer)
}

/// Minimum free host RAM headroom required AFTER allocating a Host Park slab (`TEND_FLOOR_BYTES + 2 GiB`).
pub const HOST_PARK_FREE_FLOOR_BYTES: u64 = crate::host::TEND_FLOOR_BYTES + (2 << 30);

/// Default Host Park RAM budget for `SharedPaged` overcommit preemption:
/// `(state_ram_bytes / 2).min(4 GiB)` (3.0 GiB default on >= 48 GiB hosts), further bounded by
/// `available_bytes - HOST_PARK_FREE_FLOOR_BYTES` so host RAM never dips into swap/reclaim.
pub fn default_host_park_budget_bytes(host_memory_bytes: u64, available_bytes: u64) -> u64 {
    const GIB: u64 = 1 << 30;
    let state_ram_bytes = if host_memory_bytes > 0 {
        (host_memory_bytes / 8).min(6 * GIB)
    } else {
        6 * GIB
    };
    let base = (state_ram_bytes / 2).min(4 * GIB);
    if available_bytes > 0 {
        base.min(available_bytes.saturating_sub(HOST_PARK_FREE_FLOOR_BYTES))
    } else {
        base
    }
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

/// Typed error returned by [`PagedKvAllocator::ensure_slot_writable`] and
/// `Model::ensure_paged_slot_writable` so callers trigger Host Park preemption ONLY on physical
/// page pool exhaustion (`Exhausted`) and never mask invariant/context/device errors (`Invalid`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PagedWriteError {
    /// Physical page pool is exhausted even after evicting all non-protected `Cached` pages.
    Exhausted,
    /// Invalid slot, out-of-context length, unallocated prefix invariant violation, or GPU failure.
    Invalid(String),
}

impl std::fmt::Display for PagedWriteError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Exhausted => write!(f, "Paged KV physical page pool exhausted"),
            Self::Invalid(msg) => write!(f, "{msg}"),
        }
    }
}

impl std::error::Error for PagedWriteError {}

/// Task-owned persistent Host Park reservation ticket.
///
/// Minted when an overcommitted request is admitted, kept monotonically across preempt/restore
/// cycles (never shrunk or dropped on restore), and released ONLY when the task completes or is
/// cancelled. Preserves `admit_seq` so restored tasks regain priority and Pinned Survivor status.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ParkTicket {
    pub id: u64,
    pub admit_seq: u64,
    pub slab_bytes: u64,
    pub worst_pages: usize,
    pub initial_committed_pages: usize,
}

/// Result of attempting to admit a new active request (or restore a parked request) into a slot.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum AdmitOutcome {
    /// Admitted; `host_park_slab_bytes` (`0` if covered purely by VRAM) is backed by `ticket`.
    Admitted {
        pinned_survivor: bool,
        admit_seq: u64,
        host_park_slab_bytes: u64,
        ticket: Option<ParkTicket>,
    },
    /// Deferred (queue waiter): insufficient physical pages or host park backing for safe overcommit.
    Deferred {
        reason: &'static str,
    },
}

/// Saved snapshot of [`PagedKvAllocator`] state for two-phase TP=2 rollback on H2D failure.
/// Intentionally lightweight: never contains Host Park `Box<[u32]>` slab buffers and never
/// captures or reverts sticky `slot_table_dirty` flags.
#[derive(Clone, Debug)]
pub struct AllocatorSnapshot {
    pages: Vec<PageMeta>,
    phys: ImmediatePoolSnapshot,
    lru_cached: VecDeque<u32>,
    slot_tables: Vec<Vec<i32>>,
    slot_active: Vec<bool>,
    slot_kept: Vec<bool>,
    slot_reserved_pages: Vec<usize>,
    slot_initial_committed: Vec<usize>,
    slot_admit_seq: Vec<u64>,
    slot_ticket: Vec<Option<ParkTicket>>,
    active_order: VecDeque<usize>,
    checkpoints: HashMap<String, Vec<u32>>,
    preempted_tickets: HashMap<u64, ParkTicket>,
    preempted_reserved_pages: usize,
    reserved_pages_total: usize,
    initial_committed_total: usize,
    host_park_used_bytes: u64,
    next_ticket_id: u64,
    next_admit_seq: u64,
}

/// Host-side allocator coordinating physical 256-token pages across all GPU copies (TP=1 or TP=2).
#[derive(Clone, Debug)]
pub struct PagedKvAllocator {
    max_slots: usize,
    max_pages_per_slot: usize,
    page_bytes_all_gpus: u64,
    fixed_slot_bytes_all_gpus: u64,
    host_park_budget_bytes: u64,
    host_park_used_bytes: u64,
    pages: Vec<PageMeta>,
    phys: PhysicalPagePool,
    lru_cached: VecDeque<u32>,
    slot_tables: Vec<Vec<i32>>,
    /// Sticky per-slot GPU page-table sync flag: raised on any GPU H2D table patch/restore error,
    /// NEVER cleared by [`Self::rollback`], and cleared only after a full-slot table sync succeeds
    /// across every GPU shard.
    slot_table_dirty: Vec<bool>,
    slot_active: Vec<bool>,
    slot_kept: Vec<bool>,
    slot_reserved_pages: Vec<usize>,
    slot_initial_committed: Vec<usize>,
    slot_admit_seq: Vec<u64>,
    slot_ticket: Vec<Option<ParkTicket>>,
    /// Active slots ordered by `admit_seq` ascending; front is always the Pinned Survivor.
    active_order: VecDeque<usize>,
    /// Named checkpoints -> logical page sequence of physical page IDs.
    checkpoints: HashMap<String, Vec<u32>>,
    /// Tickets of tasks currently parked in Host RAM (waiting for restore or cancel).
    preempted_tickets: HashMap<u64, ParkTicket>,
    /// Sum of `worst_pages` across all `preempted_tickets`.
    preempted_reserved_pages: usize,
    reserved_pages_total: usize,
    initial_committed_total: usize,
    next_ticket_id: u64,
    next_admit_seq: u64,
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
        let phys = PhysicalPagePool::new(total_pages)
            .expect("PagedKvAllocator total_pages must fit in i32");
        Self {
            max_slots,
            max_pages_per_slot,
            page_bytes_all_gpus,
            fixed_slot_bytes_all_gpus,
            host_park_budget_bytes,
            host_park_used_bytes: 0,
            pages: vec![PageMeta::default(); total_pages],
            phys,
            lru_cached: VecDeque::new(),
            slot_tables: vec![vec![UNALLOCATED_PAGE; max_pages_per_slot]; max_slots],
            slot_table_dirty: vec![false; max_slots],
            slot_active: vec![false; max_slots],
            slot_kept: vec![false; max_slots],
            slot_reserved_pages: vec![0; max_slots],
            slot_initial_committed: vec![0; max_slots],
            slot_admit_seq: vec![0; max_slots],
            slot_ticket: vec![None; max_slots],
            active_order: VecDeque::new(),
            checkpoints: HashMap::new(),
            preempted_tickets: HashMap::new(),
            preempted_reserved_pages: 0,
            reserved_pages_total: 0,
            initial_committed_total: 0,
            next_ticket_id: 1,
            next_admit_seq: 1,
        }
    }

    pub fn total_pages(&self) -> usize {
        self.phys.total_pages()
    }

    pub fn max_slots(&self) -> usize {
        self.max_slots
    }

    pub fn max_pages_per_slot(&self) -> usize {
        self.max_pages_per_slot
    }

    pub fn free_pages(&self) -> usize {
        self.phys.free_len()
    }

    pub fn cached_pages(&self) -> usize {
        self.lru_cached.len()
    }

    pub fn active_pages(&self) -> usize {
        self.phys.unique_materialized().saturating_sub(self.lru_cached.len())
    }

    pub fn is_slot_table_dirty(&self, slot: usize) -> bool {
        self.slot_table_dirty.get(slot).copied().unwrap_or(false)
    }

    pub fn mark_slot_table_dirty(&mut self, slot: usize) {
        if let Some(flag) = self.slot_table_dirty.get_mut(slot) {
            *flag = true;
        }
    }

    pub fn clear_slot_table_dirty(&mut self, slot: usize) {
        if let Some(flag) = self.slot_table_dirty.get_mut(slot) {
            *flag = false;
        }
    }

    /// Build a full-slot `PageTablePatch` covering `[0..max_pages_per_slot)` to resynchronize a
    /// sticky-dirty slot's GPU page tables across all shards.
    pub fn full_slot_table_patch(&self, slot: usize) -> PageTablePatch {
        PageTablePatch {
            slot,
            first_page: 0,
            phys_pages: self.slot_tables[slot].clone(),
        }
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

    pub fn host_park_budget_bytes(&self) -> u64 {
        self.host_park_budget_bytes
    }

    pub fn page_bytes_all_gpus(&self) -> u64 {
        self.page_bytes_all_gpus
    }

    pub fn fixed_slot_bytes_all_gpus(&self) -> u64 {
        self.fixed_slot_bytes_all_gpus
    }

    pub fn preempted_reserved_pages(&self) -> usize {
        self.preempted_reserved_pages
    }

    pub fn preempted_count(&self) -> usize {
        self.preempted_tickets.len()
    }

    pub fn slot_has_ticket(&self, slot: usize) -> bool {
        self.slot_ticket.get(slot).is_some_and(Option::is_some)
    }

    pub fn slot_ticket(&self, slot: usize) -> Option<ParkTicket> {
        self.slot_ticket.get(slot).copied().flatten()
    }

    pub fn slot_admit_seq(&self, slot: usize) -> u64 {
        self.slot_admit_seq.get(slot).copied().unwrap_or(0)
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
        let is_sole = self.active_order.is_empty() && self.preempted_tickets.is_empty();
        let worst_pages = expected_tokens
            .saturating_add(max_drafts)
            .div_ceil(PAGE_TOKENS)
            .min(self.max_pages_per_slot)
            + 1;
        let pending_initial = self.pending_initial_pages();
        let available_now = (self.phys.free_len() + self.lru_cached.len()).saturating_sub(pending_initial);
        let min_need = if is_sole {
            expected_tokens
                .div_ceil(PAGE_TOKENS)
                .min(self.max_pages_per_slot)
        } else {
            expected_tokens
                .div_ceil(PAGE_TOKENS)
                .min(self.max_pages_per_slot)
                .saturating_add(2)
        };
        if available_now < min_need {
            return false;
        }
        if is_sole {
            return true;
        }
        let projected_reserved = self
            .reserved_pages_total
            .saturating_add(self.preempted_reserved_pages)
            .saturating_add(worst_pages);
        if projected_reserved <= self.total_pages() {
            return true;
        }
        let slab = self.worst_case_park_slab_bytes(expected_tokens, 0, max_drafts);
        self.host_park_budget_bytes > 0
            && self.host_park_used_bytes.saturating_add(slab) <= self.host_park_budget_bytes
    }

    /// Read-only query returning the Host Park slab size (in bytes) required to admit a new
    /// request of `(prompt_len, max_new, max_drafts)` (`0` when no overcommit occurs).
    /// Allows the worker scheduler to allocate and page-touch `Box<[u32]>` outside `engine.lock()`.
    pub fn required_park_slab_for_new_admission(
        &self,
        prompt_len: usize,
        max_new: usize,
        max_drafts: usize,
    ) -> u64 {
        let is_sole = self.active_order.is_empty() && self.preempted_tickets.is_empty();
        if is_sole {
            return 0;
        }
        let worst_pages = prompt_len
            .saturating_add(max_new)
            .saturating_add(max_drafts)
            .div_ceil(PAGE_TOKENS)
            .min(self.max_pages_per_slot)
            + 1;
        let projected_reserved = self
            .reserved_pages_total
            .saturating_add(self.preempted_reserved_pages)
            .saturating_add(worst_pages);
        if projected_reserved <= self.total_pages() {
            0
        } else {
            self.worst_case_park_slab_bytes(prompt_len, max_new, max_drafts)
        }
    }

    /// Update an already-active slot's worst-case page reservation and Host Park ticket once
    /// exact `(prompt_len, max_new)` are known (e.g., `start_task_on_slot` or loop-guard restart).
    ///
    /// Incremental-only invariant (`HIGH-1`):
    /// - Ticket-holding slots keep `new_ticket_bytes = old_ticket_bytes.max(required_slab)` and
    ///   NEVER shrink or drop their `ParkTicket`.
    /// - Non-ticket slots may freely maintain or shrink their reservation (`new_worst <= old_worst`)
    ///   even when younger ticket-holding slots later overcommitted the pool, returning `Ok(0)`.
    /// - Only a non-Pinned, non-ticket slot attempting to EXPAND (`new_worst > old_worst`) into
    ///   new overcommit (`new_active_total + preempted_reserved_pages > total_pages`) returns `Err`.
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
        let new_active_total = self
            .reserved_pages_total
            .saturating_sub(old_worst)
            .saturating_add(new_worst);
        let is_pinned = self.pinned_survivor() == Some(slot);

        let result_slab = if let Some(mut ticket) = self.slot_ticket[slot] {
            let required_slab = self.worst_case_park_slab_bytes(prompt_len, max_new, max_drafts);
            let new_ticket_bytes = ticket.slab_bytes.max(required_slab);
            let delta = new_ticket_bytes.saturating_sub(ticket.slab_bytes);
            if delta > 0 && self.host_park_used_bytes.saturating_add(delta) > self.host_park_budget_bytes {
                return Err("insufficient host park RAM budget for updated slot reservation".into());
            }
            ticket.slab_bytes = new_ticket_bytes;
            ticket.worst_pages = new_worst;
            ticket.initial_committed_pages = prompt_len.div_ceil(PAGE_TOKENS).min(self.max_pages_per_slot) + 1;
            self.slot_ticket[slot] = Some(ticket);
            self.host_park_used_bytes = self.host_park_used_bytes.saturating_add(delta);
            new_ticket_bytes
        } else {
            if !is_pinned
                && new_worst > old_worst
                && new_active_total.saturating_add(self.preempted_reserved_pages) > self.total_pages()
            {
                return Err("non-ticket slot cannot expand reservation into new overcommit".into());
            }
            0
        };

        self.reserved_pages_total = new_active_total;
        self.slot_reserved_pages[slot] = new_worst;
        let new_init = prompt_len.div_ceil(PAGE_TOKENS).min(self.max_pages_per_slot) + 1;
        self.initial_committed_total = self
            .initial_committed_total
            .saturating_sub(self.slot_initial_committed[slot])
            .saturating_add(new_init);
        self.slot_initial_committed[slot] = new_init;
        Ok(result_slab)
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
                let removed = {
                    let meta = &mut self.pages[phys as usize];
                    if meta.kept_owners.remove(&slot) {
                        meta.kept_refs = meta.kept_refs.saturating_sub(1);
                        true
                    } else {
                        false
                    }
                };
                if removed && self.phys.dec_ref_immediate(phys) {
                    self.lru_cached.retain(|&p| p != phys);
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

    /// Fail-closed invalidation of every evicted `Kept` slot and named checkpoint listed in
    /// `evictions` AFTER rolling back a partially-launched GPU CoW or H2D restore operation.
    /// Prevents reviving a `Kept` slot or checkpoint whose physical KV page contents may already
    /// have been overwritten on GPU 0 before a peer GPU or page-table upload failed.
    pub fn apply_fail_closed_evictions(&mut self, evictions: &EvictionPlan) {
        for &s in &evictions.evicted_kept_slots {
            if self.is_slot_kept(s) {
                self.release_kept_slot(s);
            }
            self.mark_slot_table_dirty(s);
        }
        for name in &evictions.evicted_checkpoints {
            self.unregister_checkpoint(name);
        }
    }

    /// Capture full state before a multi-GPU (TP=2) mutation so any GPU upload failure can roll back.
    /// Deliberately excludes sticky `slot_table_dirty` flags so rollback never masks GPU table divergence.
    pub fn snapshot(&self) -> AllocatorSnapshot {
        AllocatorSnapshot {
            pages: self.pages.clone(),
            phys: self.phys.snapshot_immediate(),
            lru_cached: self.lru_cached.clone(),
            slot_tables: self.slot_tables.clone(),
            slot_active: self.slot_active.clone(),
            slot_kept: self.slot_kept.clone(),
            slot_reserved_pages: self.slot_reserved_pages.clone(),
            slot_initial_committed: self.slot_initial_committed.clone(),
            slot_admit_seq: self.slot_admit_seq.clone(),
            slot_ticket: self.slot_ticket.clone(),
            active_order: self.active_order.clone(),
            checkpoints: self.checkpoints.clone(),
            preempted_tickets: self.preempted_tickets.clone(),
            preempted_reserved_pages: self.preempted_reserved_pages,
            reserved_pages_total: self.reserved_pages_total,
            initial_committed_total: self.initial_committed_total,
            host_park_used_bytes: self.host_park_used_bytes,
            next_ticket_id: self.next_ticket_id,
            next_admit_seq: self.next_admit_seq,
        }
    }

    /// Roll back to a previously captured [`AllocatorSnapshot`].
    /// Preserves sticky `slot_table_dirty` flags (never reverted by rollback).
    pub fn rollback(&mut self, snap: AllocatorSnapshot) {
        self.pages = snap.pages;
        self.phys.rollback_immediate(snap.phys);
        self.lru_cached = snap.lru_cached;
        self.slot_tables = snap.slot_tables;
        self.slot_active = snap.slot_active;
        self.slot_kept = snap.slot_kept;
        self.slot_reserved_pages = snap.slot_reserved_pages;
        self.slot_initial_committed = snap.slot_initial_committed;
        self.slot_admit_seq = snap.slot_admit_seq;
        self.slot_ticket = snap.slot_ticket;
        self.active_order = snap.active_order;
        self.checkpoints = snap.checkpoints;
        self.preempted_tickets = snap.preempted_tickets;
        self.preempted_reserved_pages = snap.preempted_reserved_pages;
        self.reserved_pages_total = snap.reserved_pages_total;
        self.initial_committed_total = snap.initial_committed_total;
        self.host_park_used_bytes = snap.host_park_used_bytes;
        self.next_ticket_id = snap.next_ticket_id;
        self.next_admit_seq = snap.next_admit_seq;
    }

    fn insert_active_by_admit_seq(&mut self, slot: usize, seq: u64) {
        let pos = self
            .active_order
            .iter()
            .position(|&s| self.slot_admit_seq[s] > seq)
            .unwrap_or(self.active_order.len());
        self.active_order.insert(pos, slot);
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
        let is_sole = self.active_order.is_empty() && self.preempted_tickets.is_empty();
        // L1: Solo admission on a minimum-size pool only needs the un-reused prompt delta pages
        // (0 when the solo prompt reuses all pages on a minimum-size pool); concurrent admissions
        // keep a +2-page CoW/decode margin.
        let initial_need = if is_sole {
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
        let available_now = (self.phys.free_len() + evictable_cached).saturating_sub(pending_initial);
        if available_now < initial_need {
            return Ok(AdmitOutcome::Deferred {
                reason: "insufficient physical pages for prompt admission",
            });
        }

        let projected_reserved = self
            .reserved_pages_total
            .saturating_add(self.preempted_reserved_pages)
            .saturating_add(worst_pages);
        let overcommits = projected_reserved > self.total_pages();

        let mut park_slab = 0u64;
        if overcommits {
            if is_sole {
                // Single sequence exceeding pool should never happen when pool >= context_pages.
                if prompt_pages > self.total_pages() {
                    return Ok(AdmitOutcome::Deferred {
                        reason: "prompt exceeds total Paged KV pool pages",
                    });
                }
            } else {
                // Overcommitted non-sole slot MUST acquire a persistent Host Park ticket.
                let needed_slab = self.worst_case_park_slab_bytes(prompt_len, max_new, max_drafts);
                if self.host_park_budget_bytes == 0
                    || self.host_park_used_bytes.saturating_add(needed_slab) > self.host_park_budget_bytes
                {
                    return Ok(AdmitOutcome::Deferred {
                        reason: "insufficient host park RAM budget to back overcommitted slot",
                    });
                }
                park_slab = needed_slab;
            }
        }

        // Commit admission atomically: promote reused pages BEFORE releasing any prior Kept
        // ownership on `slot` so pages reused from this slot never transiently fall to `Free`
        // (and onto `free_list`), then populate the slot table and record reservation + ticket.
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
        let admit_seq = self.next_admit_seq;
        self.next_admit_seq = self.next_admit_seq.saturating_add(1);
        let init_commit = prompt_pages + 1;
        let ticket = if park_slab > 0 {
            let id = self.next_ticket_id;
            self.next_ticket_id = self.next_ticket_id.saturating_add(1);
            self.host_park_used_bytes = self.host_park_used_bytes.saturating_add(park_slab);
            Some(ParkTicket {
                id,
                admit_seq,
                slab_bytes: park_slab,
                worst_pages,
                initial_committed_pages: init_commit,
            })
        } else {
            None
        };
        self.slot_active[slot] = true;
        self.slot_admit_seq[slot] = admit_seq;
        self.slot_reserved_pages[slot] = worst_pages;
        self.reserved_pages_total = self.reserved_pages_total.saturating_add(worst_pages);
        self.slot_initial_committed[slot] = init_commit;
        self.initial_committed_total = self.initial_committed_total.saturating_add(init_commit);
        self.slot_ticket[slot] = ticket;
        self.insert_active_by_admit_seq(slot, admit_seq);

        Ok(AdmitOutcome::Admitted {
            pinned_survivor: self.pinned_survivor() == Some(slot),
            admit_seq,
            host_park_slab_bytes: park_slab,
            ticket,
        })
    }

    /// Re-admit a previously Host-Parked task (`ticket_id`) onto `slot` (which may differ from its
    /// original slot), temporarily excluding its own `worst_pages` and ticket from
    /// `preempted_reserved_pages` / `preempted_tickets` during admission checks (restoring them on
    /// `Deferred`). Keeps its persistent `ParkTicket` and original `admit_seq` intact, promoting it
    /// to Pinned Survivor if it is now the oldest active task.
    pub fn try_admit_restoring(
        &mut self,
        slot: usize,
        ticket_id: u64,
        pages_needed_now: usize,
    ) -> Result<AdmitOutcome, String> {
        if slot >= self.max_slots {
            return Err(format!("invalid Paged KV slot {slot} (max {})", self.max_slots));
        }
        if self.slot_active[slot] {
            return Err(format!("Paged KV slot {slot} is already active"));
        }
        let Some(ticket) = self.preempted_tickets.remove(&ticket_id) else {
            return Err(format!("unknown preempted ParkTicket {ticket_id}"));
        };
        self.preempted_reserved_pages = self.preempted_reserved_pages.saturating_sub(ticket.worst_pages);

        let pages_now = pages_needed_now.min(self.max_pages_per_slot);
        let restore_commit = ticket.initial_committed_pages.max(pages_now + 1);
        // HIGH-1 & LOW-4:
        // - When `active_order` is empty, allow the oldest parked task to restore even on an
        //   exact-context minimum pool (`initial_need = pages_now`, zero `+2` deadlock!).
        // - When other slots are active, require full remaining prompt commitment PLUS `+2`
        //   headroom (`restore_commit + 2`) so a partially prefilled or active task never
        //   bounces in a park -> immediate-restore thrash loop.
        let initial_need = if self.active_order.is_empty() {
            pages_now
        } else {
            restore_commit.saturating_add(2)
        };
        let pending_initial = self.pending_initial_pages();
        let available_now = (self.phys.free_len() + self.lru_cached.len()).saturating_sub(pending_initial);
        if available_now < initial_need {
            // Restore ticket & reservation cleanly on defer (no double counting, no leak).
            self.preempted_reserved_pages = self.preempted_reserved_pages.saturating_add(ticket.worst_pages);
            self.preempted_tickets.insert(ticket.id, ticket);
            return Ok(AdmitOutcome::Deferred {
                reason: "insufficient physical pages for parked task restore",
            });
        }

        if self.slot_kept[slot] {
            self.release_kept_slot(slot);
        }
        self.slot_active[slot] = true;
        self.slot_admit_seq[slot] = ticket.admit_seq;
        self.slot_reserved_pages[slot] = ticket.worst_pages;
        self.reserved_pages_total = self.reserved_pages_total.saturating_add(ticket.worst_pages);
        self.slot_initial_committed[slot] = restore_commit;
        self.initial_committed_total = self.initial_committed_total.saturating_add(restore_commit);
        // Keep the persistent `ParkTicket` monotonically intact across restore!
        self.slot_ticket[slot] = Some(ticket);
        self.insert_active_by_admit_seq(slot, ticket.admit_seq);

        Ok(AdmitOutcome::Admitted {
            pinned_survivor: self.pinned_survivor() == Some(slot),
            admit_seq: ticket.admit_seq,
            host_park_slab_bytes: ticket.slab_bytes,
            ticket: Some(ticket),
        })
    }

    /// Ensure logical pages covering `[write_from_pos .. needed_end_pos)` are allocated and
    /// exclusively writable (performing CoW on shared pages) for active `slot`.
    /// Returns `Err(PagedWriteError::Exhausted)` ONLY when physical pages are exhausted even after
    /// evicting all non-protected `Cached` pages (caller preempts [`Self::choose_preempt_victim`]).
    pub fn ensure_slot_writable(
        &mut self,
        slot: usize,
        write_from_pos: usize,
        needed_end_pos: usize,
    ) -> Result<WritePlan, PagedWriteError> {
        if slot >= self.max_slots || !self.slot_active[slot] {
            return Err(PagedWriteError::Invalid(format!("Paged KV slot {slot} is not active")));
        }
        let end_pages = needed_end_pos.div_ceil(PAGE_TOKENS);
        if end_pages > self.max_pages_per_slot {
            return Err(PagedWriteError::Invalid(format!(
                "Paged KV request length {needed_end_pos} exceeds allocated context ({})",
                self.max_pages_per_slot * PAGE_TOKENS
            )));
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
                    return Err(PagedWriteError::Invalid(format!(
                        "Paged KV invariant violation: logical page {lp} before write_from_pos {write_from_pos} is unallocated on slot {slot}"
                    )));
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

    /// Select the youngest non-Pinned active slot that holds a `ParkTicket` (`slot_has_ticket`).
    pub fn choose_preempt_victim(&self) -> Option<usize> {
        if self.active_order.len() <= 1 {
            return None;
        }
        let pinned = self.active_order.front().copied();
        self.active_order
            .iter()
            .rev()
            .copied()
            .find(|&s| Some(s) != pinned && self.slot_ticket[s].is_some())
    }

    /// Preempt active `slot` after caller has copied its KV pages + fixed states into its
    /// pre-reserved Host Park slab. Frees its physical pages back to `Free`/`Cached`, moves its
    /// persistent `ParkTicket` into `preempted_tickets` (keeping `host_park_used_bytes` intact and
    /// adding `ticket.worst_pages` to `preempted_reserved_pages`), and clears the active slot.
    pub fn finish_preempt_slot(&mut self, slot: usize) -> Result<(Vec<u32>, ParkTicket), String> {
        if slot >= self.max_slots || !self.slot_active[slot] {
            return Err(format!("Paged KV slot {slot} is not active"));
        }
        let Some(ticket) = self.slot_ticket[slot].take() else {
            return Err(format!("Paged KV slot {slot} holds no ParkTicket and cannot be preempted"));
        };
        let mut released = Vec::new();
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
        self.slot_admit_seq[slot] = 0;
        self.reserved_pages_total = self.reserved_pages_total.saturating_sub(self.slot_reserved_pages[slot]);
        self.slot_reserved_pages[slot] = 0;
        self.initial_committed_total = self.initial_committed_total.saturating_sub(self.slot_initial_committed[slot]);
        self.slot_initial_committed[slot] = 0;
        self.active_order.retain(|&s| s != slot);
        self.preempted_reserved_pages = self.preempted_reserved_pages.saturating_add(ticket.worst_pages);
        self.preempted_tickets.insert(ticket.id, ticket);
        Ok((released, ticket))
    }

    /// Release a parked task's persistent `ParkTicket` when cancelled while parked or on shutdown.
    pub fn release_preempted_ticket(&mut self, ticket_id: u64) {
        if let Some(ticket) = self.preempted_tickets.remove(&ticket_id) {
            self.preempted_reserved_pages = self.preempted_reserved_pages.saturating_sub(ticket.worst_pages);
            self.host_park_used_bytes = self.host_park_used_bytes.saturating_sub(ticket.slab_bytes);
        }
    }

    /// Release an active slot's Host Park ticket on task completion or cancellation.
    fn release_active_slot_ticket(&mut self, slot: usize) {
        if let Some(ticket) = self.slot_ticket[slot].take() {
            self.host_park_used_bytes = self.host_park_used_bytes.saturating_sub(ticket.slab_bytes);
        }
    }

    /// Transition a normally completed active `slot` into `Kept` (moving its pages from `Active`
    /// to `Cached` / LRU so subsequent multi-turn prompts reuse its KV with zero recompute).
    pub fn complete_slot_to_kept(&mut self, slot: usize) {
        if slot >= self.max_slots || !self.slot_active[slot] {
            return;
        }
        self.slot_active[slot] = false;
        self.slot_kept[slot] = true;
        self.slot_admit_seq[slot] = 0;
        self.reserved_pages_total = self.reserved_pages_total.saturating_sub(self.slot_reserved_pages[slot]);
        self.slot_reserved_pages[slot] = 0;
        self.initial_committed_total = self.initial_committed_total.saturating_sub(self.slot_initial_committed[slot]);
        self.slot_initial_committed[slot] = 0;
        self.release_active_slot_ticket(slot);
        self.active_order.retain(|&s| s != slot);

        let pages: Vec<u32> = self.slot_tables[slot]
            .iter()
            .filter_map(|&p| (p >= 0).then_some(p as u32))
            .collect();
        for phys in pages {
            let inserted = {
                let meta = &mut self.pages[phys as usize];
                if meta.kept_owners.insert(slot) {
                    meta.kept_refs += 1;
                    true
                } else {
                    false
                }
            };
            // Pin `kept_refs` BEFORE dropping `active_refs` so refcount never transiently hits 0.
            if inserted {
                self.phys.inc_ref(phys);
            }
            self.decrement_active_ref(phys);
        }
    }

    /// Immediately release a cancelled or failed active `slot` (pages with no other owners return
    /// directly to `Free`; shared pages transition to `Cached` if held by checkpoints/other slots).
    pub fn cancel_active_slot(&mut self, slot: usize) {
        if slot >= self.max_slots || !self.slot_active[slot] {
            return;
        }
        self.slot_active[slot] = false;
        self.slot_admit_seq[slot] = 0;
        self.reserved_pages_total = self.reserved_pages_total.saturating_sub(self.slot_reserved_pages[slot]);
        self.slot_reserved_pages[slot] = 0;
        self.initial_committed_total = self.initial_committed_total.saturating_sub(self.slot_initial_committed[slot]);
        self.slot_initial_committed[slot] = 0;
        self.release_active_slot_ticket(slot);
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
            let inserted = {
                let meta = &mut self.pages[phys as usize];
                if meta.checkpoint_owners.insert(name.to_string()) {
                    meta.checkpoint_refs += 1;
                    true
                } else {
                    false
                }
            };
            if inserted {
                self.phys.inc_ref(phys);
            }
            if self.pages[phys as usize].state() == PageState::Cached && !self.lru_cached.contains(&phys) {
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
            let removed = {
                let meta = &mut self.pages[phys as usize];
                if meta.checkpoint_owners.remove(name) {
                    meta.checkpoint_refs = meta.checkpoint_refs.saturating_sub(1);
                    true
                } else {
                    false
                }
            };
            if removed && self.phys.dec_ref_immediate(phys) {
                self.lru_cached.retain(|&p| p != phys);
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
        let mut released = Vec::new();
        for entry in &mut self.slot_tables[slot] {
            if *entry >= 0 {
                released.push(*entry as u32);
                *entry = UNALLOCATED_PAGE;
            }
        }
        for phys in released {
            let removed = {
                let meta = &mut self.pages[phys as usize];
                if meta.kept_owners.remove(&slot) {
                    meta.kept_refs = meta.kept_refs.saturating_sub(1);
                    true
                } else {
                    false
                }
            };
            if removed && self.phys.dec_ref_immediate(phys) {
                self.lru_cached.retain(|&p| p != phys);
            }
        }
    }

    fn promote_page_to_active(&mut self, phys: u32) {
        let prev_state = self.pages[phys as usize].state();
        self.pages[phys as usize].active_refs += 1;
        self.phys.inc_ref(phys);
        if prev_state == PageState::Cached {
            self.lru_cached.retain(|&p| p != phys);
        }
    }

    fn decrement_active_ref(&mut self, phys: u32) {
        if self.pages[phys as usize].active_refs == 0 {
            return;
        }
        self.pages[phys as usize].active_refs -= 1;
        if self.phys.dec_ref_immediate(phys) {
            debug_assert_eq!(self.pages[phys as usize].state(), PageState::Free);
            self.lru_cached.retain(|&p| p != phys);
        } else if self.pages[phys as usize].state() == PageState::Cached
            && !self.lru_cached.contains(&phys)
        {
            self.lru_cached.push_back(phys);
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

    fn alloc_one_page(&mut self, evictions: &mut EvictionPlan) -> Result<u32, PagedWriteError> {
        if let Some(phys) = self.phys.pop_free_immediate() {
            debug_assert_eq!(self.pages[phys as usize].state(), PageState::Free);
            self.pages[phys as usize].active_refs = 1;
            return Ok(phys);
        }
        while let Some(victim) = self.lru_cached.pop_front() {
            if self.pages[victim as usize].state() != PageState::Cached {
                continue;
            }
            self.invalidate_inactive_owners_of(victim, evictions);
            if let Some(phys) = self.phys.pop_free_immediate() {
                debug_assert_eq!(self.pages[phys as usize].state(), PageState::Free);
                self.pages[phys as usize].active_refs = 1;
                return Ok(phys);
            }
        }
        Err(PagedWriteError::Exhausted)
    }

    #[cfg(test)]
    pub(crate) fn verify_pool_parity(&self) -> Result<(), String> {
        self.phys.verify_conservation()?;
        for (p, meta) in self.pages.iter().enumerate() {
            let expected = meta.total_refs();
            let actual = self.phys.refcount(p as u32);
            if expected != actual {
                return Err(format!(
                    "page {p} refcount mismatch: PageMeta.total_refs()={expected} != PhysicalPagePool={actual}"
                ));
            }
        }
        Ok(())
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
        alloc.verify_pool_parity().unwrap();

        // Cancel slot 1 -> p0 transitions back to Cached (owned by root), others return to Free.
        alloc.cancel_active_slot(1);
        assert_eq!(alloc.page_state(p0), PageState::Cached);
        alloc.verify_pool_parity().unwrap();
        alloc.unregister_checkpoint("root");
        assert_eq!(alloc.free_pages(), 6);
        assert_eq!(alloc.active_pages(), 0);
        assert_eq!(alloc.cached_pages(), 0);
        alloc.verify_pool_parity().unwrap();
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
            AdmitOutcome::Admitted { pinned_survivor: true, host_park_slab_bytes: 0, ticket: None, .. }
        ));
        assert!(matches!(
            alloc.try_admit(1, 512, 1024, 7, &[]).unwrap(),
            AdmitOutcome::Admitted { pinned_survivor: false, host_park_slab_bytes: b, ticket: Some(_), .. } if b > 0
        ));
        assert!(matches!(
            alloc.try_admit(2, 512, 1024, 7, &[]).unwrap(),
            AdmitOutcome::Admitted { pinned_survivor: false, host_park_slab_bytes: b, ticket: Some(_), .. } if b > 0
        ));

        // Grow all 3 slots until pool hits pressure (each takes 3 pages = 9/10 used).
        alloc.ensure_slot_writable(0, 0, 768).unwrap();
        alloc.ensure_slot_writable(1, 0, 768).unwrap();
        alloc.ensure_slot_writable(2, 0, 768).unwrap();
        assert_eq!(alloc.free_pages(), 1);

        // Now Pinned Survivor (slot 0) needs 2 more pages -> Exhausted -> preempt youngest victim (slot 2)!
        assert_eq!(alloc.ensure_slot_writable(0, 768, 1280).unwrap_err(), PagedWriteError::Exhausted);
        let victim = alloc.choose_preempt_victim().unwrap();
        assert_eq!(victim, 2);
        let (released, ticket2) = alloc.finish_preempt_slot(victim).unwrap();
        assert_eq!(released.len(), 3);
        assert_eq!(alloc.preempted_count(), 1);
        assert_eq!(alloc.preempted_reserved_pages(), ticket2.worst_pages);
        alloc.verify_pool_parity().unwrap();
        // Pinned Survivor now succeeds and completes!
        alloc.ensure_slot_writable(0, 768, 1280).unwrap();
        alloc.complete_slot_to_kept(0);
        // Next survivor (slot 1) finishes, then victim (slot 2) restores onto slot 0 with its
        // persistent ParkTicket intact and becomes Pinned Survivor!
        alloc.complete_slot_to_kept(1);
        assert!(matches!(
            alloc.try_admit_restoring(0, ticket2.id, 3).unwrap(),
            AdmitOutcome::Admitted { pinned_survivor: true, ticket: Some(t), .. } if t.id == ticket2.id
        ));
        alloc.verify_pool_parity().unwrap();
        assert_eq!(alloc.preempted_count(), 0);
        assert_eq!(alloc.preempted_reserved_pages(), 0);
        alloc.cancel_active_slot(0);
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
        assert!(!alloc.phys.free_contains(p0), "reused active page p0 must never remain in free_list");
        alloc.verify_pool_parity().unwrap();

        // Register checkpoint on p0, rebind slot 0 to &[p0], then trigger CoW on slot 0 at token 100.
        alloc.register_checkpoint("cp0", 0, 1).unwrap();
        alloc.rebind_slot_pages(0, &[p0]);
        assert!(!alloc.phys.free_contains(p0), "rebound active page p0 must never enter free_list");
        alloc.verify_pool_parity().unwrap();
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
        alloc.verify_pool_parity().unwrap();
        alloc.register_checkpoint("root", 1, 2).unwrap();
        assert_eq!(alloc.checkpoint_pages("root_before"), Some(r1.as_slice()));
        assert_eq!(alloc.checkpoint_pages("root"), Some(r2.as_slice()));
        alloc.complete_slot_to_kept(1);
        alloc.verify_pool_parity().unwrap();

        // Client 1 resumes from "root_before" (R1) -> swaps "root" <-> "root_before".
        alloc.swap_checkpoints("root", "root_before");
        alloc.verify_pool_parity().unwrap();
        assert_eq!(alloc.checkpoint_pages("root"), Some(r1.as_slice()));
        assert_eq!(alloc.checkpoint_pages("root_before"), Some(r2.as_slice()));

        // Unregistering both must cleanly drop all checkpoint refs and return pages to Free once kept released.
        alloc.release_kept_slot(0);
        alloc.release_kept_slot(1);
        alloc.unregister_checkpoint("root");
        alloc.unregister_checkpoint("root_before");
        assert_eq!(alloc.free_pages(), 16);
        alloc.verify_pool_parity().unwrap();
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
        assert!(matches!(err, PagedWriteError::Invalid(ref s) if s.contains("unallocated")), "unexpected error: {err:?}");
    }

    #[test]
    fn high1_non_ticket_earlier_slot_update_reservation_allows_same_or_smaller_worst() {
        // Round-5 HIGH-1 regression:
        // Pool = 1,250 pages; 8 seats each reserving 158 pages (total 1,264 > 1,250).
        // Seats 0..6 fit without overcommit (no ticket); seat 7 triggers overcommit and holds a ParkTicket.
        let page_b = 1_722_880u64;
        let fixed_b = 70 << 20;
        let mut alloc = PagedKvAllocator::new(1250, 8, 262_144, page_b, fixed_b, 3 << 30);
        // 157 * 256 - 7 = 40_185 tokens -> worst_pages = ceil((40185 + 7)/256) + 1 = 158.
        let prompt = 20_000usize;
        let max_new = 20_185usize;
        for s in 0..7 {
            assert!(matches!(
                alloc.try_admit(s, prompt, max_new, 7, &[]).unwrap(),
                AdmitOutcome::Admitted { ticket: None, .. }
            ));
        }
        assert!(matches!(
            alloc.try_admit(7, prompt, max_new, 7, &[]).unwrap(),
            AdmitOutcome::Admitted { ticket: Some(_), .. }
        ));
        assert_eq!(alloc.reserved_pages(), 8 * 158);
        assert!(!alloc.slot_has_ticket(1));
        assert!(alloc.slot_has_ticket(7));

        // Seat 1 (non-Pinned, non-ticket) calls update_slot_reservation with new_worst == old_worst (loop guard restart).
        assert_eq!(alloc.update_slot_reservation(1, prompt, max_new, 7).unwrap(), 0);
        // Shrinking is also cleanly allowed.
        assert_eq!(alloc.update_slot_reservation(1, prompt, max_new - 512, 7).unwrap(), 0);
        // Expanding a non-ticket, non-Pinned slot into new overcommit MUST fail.
        assert!(alloc.update_slot_reservation(1, prompt, max_new + 1024, 7).is_err());
        // Ticket-holding seat 7 keeps its ticket monotonically (never drops or shrinks it).
        let ticket7_before = alloc.slot_ticket(7).unwrap().slab_bytes;
        let after = alloc.update_slot_reservation(7, prompt, max_new - 2048, 7).unwrap();
        assert_eq!(after, ticket7_before);
        assert_eq!(alloc.slot_ticket(7).unwrap().slab_bytes, ticket7_before);
    }

    #[test]
    fn park_new_admission_restore_reexhaustion_and_cancel_while_parked() {
        // 32-page pool, 4 seats, ample Host Park budget: exercise full preempt -> slot reuse ->
        // new admission while parked -> restore with self-exclusion & admit_seq Pinned promotion ->
        // re-exhaustion -> cancel while parked!
        let mut alloc = PagedKvAllocator::new(32, 4, 8192, 1_722_880, 70 << 20, 3 << 30);
        // Admit 4 tasks (each worst_pages = 12 -> total 48 > 32): slots 0, 1 no ticket; slots 2, 3 get tickets.
        let AdmitOutcome::Admitted { admit_seq: seq0, ticket: None, .. } =
            alloc.try_admit(0, 1024, 1792, 7, &[]).unwrap() else { panic!("slot 0") };
        let AdmitOutcome::Admitted { admit_seq: seq1, ticket: None, .. } =
            alloc.try_admit(1, 1024, 1792, 7, &[]).unwrap() else { panic!("slot 1") };
        let AdmitOutcome::Admitted { admit_seq: seq2, ticket: Some(t2), .. } =
            alloc.try_admit(2, 1024, 1792, 7, &[]).unwrap() else { panic!("slot 2") };
        let AdmitOutcome::Admitted { admit_seq: seq3, ticket: Some(t3), .. } =
            alloc.try_admit(3, 1024, 1792, 7, &[]).unwrap() else { panic!("slot 3") };
        assert!(seq0 < seq1 && seq1 < seq2 && seq2 < seq3);

        // Allocate 8 pages each (32/32 full).
        for s in 0..4 {
            alloc.ensure_slot_writable(s, 0, 2048).unwrap();
        }
        assert_eq!(alloc.free_pages(), 0);

        // Slot 0 needs 1 more page -> Exhausted -> victim MUST be youngest ticket-holder (slot 3).
        assert_eq!(alloc.ensure_slot_writable(0, 2048, 2304).unwrap_err(), PagedWriteError::Exhausted);
        assert_eq!(alloc.choose_preempt_victim(), Some(3));
        let (rel3, parked3) = alloc.finish_preempt_slot(3).unwrap();
        assert_eq!(rel3.len(), 8);
        assert_eq!(parked3.id, t3.id);

        // While task 3 is parked, admit a brand new task 4 onto freed slot 3!
        // Because `preempted_reserved_pages` is accounted for, task 4 MUST ALSO acquire a ParkTicket!
        let AdmitOutcome::Admitted { admit_seq: seq4, ticket: Some(t4), .. } =
            alloc.try_admit(3, 512, 1536, 7, &[]).unwrap() else { panic!("slot 3 reuse must get ticket") };
        assert!(seq4 > seq3);
        alloc.ensure_slot_writable(3, 0, 512).unwrap();

        // Slot 0 & 1 complete -> 16+ pages freed.
        alloc.complete_slot_to_kept(0);
        alloc.complete_slot_to_kept(1);
        // Active now: [slot 2 (seq2), slot 3 (seq4)]. Parked: [task 3 (seq3)].
        // Restore task 3 onto slot 0: its admit_seq (seq3) sits between seq2 and seq4!
        let AdmitOutcome::Admitted { pinned_survivor: false, admit_seq: rseq3, ticket: Some(rt3), .. } =
            alloc.try_admit_restoring(0, t3.id, 8).unwrap() else { panic!("restore task 3") };
        assert_eq!(rseq3, seq3);
        assert_eq!(rt3.id, t3.id);
        assert_eq!(alloc.pinned_survivor(), Some(2));
        // Now slot 2 completes -> restored task 3 (on slot 0) is promoted to Pinned Survivor ahead of task 4 (slot 3)!
        alloc.complete_slot_to_kept(2);
        assert_eq!(alloc.pinned_survivor(), Some(0));
        // And if re-exhaustion happens, victim is task 4 (slot 3, seq4 > seq3, holds t4)!
        assert_eq!(alloc.choose_preempt_victim(), Some(3));
        let (_, parked4) = alloc.finish_preempt_slot(3).unwrap();
        assert_eq!(parked4.id, t4.id);

        // Cancel task 4 while parked -> releases ticket & preempted_reserved_pages cleanly!
        let used_before = alloc.host_park_used_bytes();
        alloc.release_preempted_ticket(t4.id);
        assert_eq!(alloc.preempted_count(), 0);
        assert_eq!(alloc.preempted_reserved_pages(), 0);
        assert_eq!(alloc.host_park_used_bytes(), used_before - t4.slab_bytes);

        // Finish task 3 on slot 0 -> all host park bytes return to 0!
        alloc.complete_slot_to_kept(0);
        assert_eq!(alloc.host_park_used_bytes(), 0);
        assert_eq!(alloc.slot_ticket(0), None);
        let _ = t2;
    }

    #[test]
    fn restore_preserves_prompt_commitment_and_unblocks_empty_active_minimum_pool() {
        // HIGH-1 & LOW-4 regression:
        // 1. Partially prefilled parked task preserves `initial_committed_pages` on restore (never
        //    shrinking its prompt commitment to `pages_now + 1` and causing park->restore livelock).
        // 2. When `active_order` is empty even with 2+ parked tasks on an exact-context minimum pool,
        //    the oldest parked task can still restore (`initial_need == pages_now`, zero `+2` deadlock).
        let mut alloc = PagedKvAllocator::new(11, 4, 2816, 1_722_880, 70 << 20, 3 << 30);
        // Admit slot 0 (prompt 1024 = 4 pages, max_new 1024 -> worst = 9) and slot 1 (prompt 1024 = 4 pages -> overcommit ticket!).
        assert!(matches!(
            alloc.try_admit(0, 1024, 1024, 7, &[]).unwrap(),
            AdmitOutcome::Admitted { ticket: None, .. }
        ));
        let AdmitOutcome::Admitted { ticket: Some(t1), .. } =
            alloc.try_admit(1, 1024, 1024, 7, &[]).unwrap() else { panic!("slot 1 ticket") };
        assert_eq!(t1.initial_committed_pages, 5); // 4 prompt pages + 1
        // Slot 1 only prefilled 2 pages (512 tokens) before being preempted.
        alloc.ensure_slot_writable(1, 0, 512).unwrap();
        let (_, parked1) = alloc.finish_preempt_slot(1).unwrap();
        assert_eq!(parked1.initial_committed_pages, 5);
        // Slot 0 allocates 7 pages -> only 4 free pages left.
        alloc.ensure_slot_writable(0, 0, 1792).unwrap();
        assert_eq!(alloc.free_pages(), 4);
        // While slot 0 is active, restoring parked1 needs `restore_commit + 2 = 7 > 4` -> MUST defer (no thrash!).
        assert!(matches!(
            alloc.try_admit_restoring(1, parked1.id, 2).unwrap(),
            AdmitOutcome::Deferred { .. }
        ));
        // Once slot 0 completes, `active_order` is empty -> even if a 2nd ticket were parked, restoring
        // onto empty `active_order` succeeds and restores `slot_initial_committed == 5`!
        alloc.complete_slot_to_kept(0);
        assert!(matches!(
            alloc.try_admit_restoring(1, parked1.id, 2).unwrap(),
            AdmitOutcome::Admitted { pinned_survivor: true, .. }
        ));
        assert_eq!(alloc.slot_initial_committed[1], 5);
        alloc.cancel_active_slot(1);
        alloc.release_kept_slot(0);
        assert_eq!(alloc.host_park_used_bytes(), 0);
        assert_eq!(alloc.free_pages(), 11);
        // LOW-D: Once active + parked drain (`is_sole == true`), `required_park_slab_for_new_admission`
        // returns 0 so any previously slab-deferred candidate can immediately admit solo.
        assert_eq!(alloc.required_park_slab_for_new_admission(1024, 1024, 7), 0);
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
        alloc.verify_pool_parity().unwrap();
    }

    #[test]
    fn sticky_slot_table_dirty_survives_rollback_and_maintains_pool_parity() {
        let mut alloc = PagedKvAllocator::new(8, 4, 2048, 1_720_320, 70 << 20, 1 << 30);
        alloc.try_admit(0, 256, 256, 7, &[]).unwrap();
        let snap = alloc.snapshot();
        alloc.ensure_slot_writable(0, 0, 512).unwrap();
        alloc.verify_pool_parity().unwrap();

        // Simulate TP=2 GPU page-table upload/restore failure: mark sticky dirty BEFORE rollback.
        alloc.mark_slot_table_dirty(0);
        alloc.rollback(snap);
        assert!(
            alloc.is_slot_table_dirty(0),
            "sticky slot_table_dirty must NEVER be cleared by rollback()"
        );
        assert_eq!(alloc.free_pages(), 8);
        alloc.verify_pool_parity().unwrap();

        let full = alloc.full_slot_table_patch(0);
        assert_eq!(full.slot, 0);
        assert_eq!(full.first_page, 0);
        assert_eq!(full.phys_pages.len(), alloc.max_pages_per_slot());
        assert!(full.phys_pages.iter().all(|&p| p == UNALLOCATED_PAGE));
        alloc.clear_slot_table_dirty(0);
        assert!(!alloc.is_slot_table_dirty(0));
    }

    #[test]
    fn cow_failure_rollback_invalidates_overwritten_evictions_and_preserves_parity() {
        // Pool has 3 pages: slot 2 fills [p0] + checkpoint "ck" -> Kept (LRU front!),
        // slot 0 fills [p1, p2] -> Kept. Slot 1 reuses [p1] (shared with Kept slot 0!) while
        // free_pages() == 0, then writes into p1 (CoW) -> evicts LRU-front p0 (BOTH Kept slot 2
        // AND checkpoint "ck") to obtain dst_phys = p0!
        let mut alloc = PagedKvAllocator::new(3, 3, 768, 1_720_320, 70 << 20, 1 << 30);
        alloc.try_admit(2, 256, 0, 0, &[]).unwrap();
        alloc.ensure_slot_writable(2, 0, 256).unwrap();
        alloc.register_checkpoint("ck", 2, 1).unwrap();
        alloc.complete_slot_to_kept(2);

        alloc.try_admit(0, 512, 0, 0, &[]).unwrap();
        alloc.ensure_slot_writable(0, 0, 512).unwrap();
        let p1 = alloc.slot_table(0)[0] as u32;
        alloc.complete_slot_to_kept(0);
        assert_eq!(alloc.free_pages(), 0);

        // Slot 1 reuses p1 (shared with Kept slot 0); snapshot before CoW write.
        alloc.try_admit(1, 256, 0, 0, &[p1]).unwrap();
        let snap = alloc.snapshot();
        let plan = alloc.ensure_slot_writable(1, 128, 256).unwrap();
        assert_eq!(plan.cow_copies.len(), 1, "shared p1 must trigger CoW");
        assert!(
            plan.evictions.evicted_kept_slots.contains(&2),
            "LRU-front Kept slot 2 must be evicted to obtain dst_phys"
        );
        assert!(
            plan.evictions.evicted_checkpoints.iter().any(|c| c == "ck"),
            "LRU-front checkpoint 'ck' must be evicted to obtain dst_phys"
        );

        // Simulate GPU 1 CoW/table failure after GPU 0 may have overwritten dst_phys:
        // rollback slot 1, mark dirty, and fail-close evicted owners so overwritten KV is NEVER revived.
        alloc.rollback(snap);
        alloc.mark_slot_table_dirty(1);
        alloc.apply_fail_closed_evictions(&plan.evictions);

        assert!(alloc.is_slot_table_dirty(1));
        assert_eq!(alloc.slot_table(1)[0], p1 as i32, "slot 1 rolled back to p1");
        assert!(!alloc.is_slot_kept(2), "overwritten Kept slot 2 must NOT be revived");
        assert!(alloc.is_slot_table_dirty(2), "evicted Kept slot 2 must be marked dirty");
        assert!(alloc.checkpoint_pages("ck").is_none(), "overwritten checkpoint 'ck' must NOT be revived");
        // Unrelated Kept slot 0 (which still shares intact p1) remains intact!
        assert!(alloc.is_slot_kept(0), "non-evicted Kept slot 0 must stay intact");
        alloc.verify_pool_parity().unwrap();
    }
}
