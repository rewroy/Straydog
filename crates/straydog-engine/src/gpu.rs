//! One GPU: its pinned weights, sequence state and native execution plans.
//!
//! Every weight the engine uses is pinned for the life of the placement (full or partial
//! residency), so nothing is ever evicted; an upload that does not fit the budget is an
//! error. Operands carry their bytes, which are copied only on first use of their key.

use std::collections::{HashMap, HashSet};
use std::ffi::{c_int, c_void};

use indexmap::IndexMap;
use straydog_gpu::ffi;

use crate::formats;

/// A diagnostic snapshot of requested bytes and the independently charged allocation reserve.
/// Pool, K/V and CPU-partial amounts are disjoint; the runtime's free memory is queried separately.
#[doc(hidden)]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MemoryAccounting {
    pub requested_used: u64,
    pub budget: u64,
    pub reserve: u64,
    pub live_allocations: u64,
    pub peak_reserve: u64,
    pub chunk_bytes: u64,
    pub pool_requested: u64,
    pub pool_reserve: u64,
    pub pool_allocations: u64,
    pub kv_requested: u64,
    pub kv_reserve: u64,
    pub kv_allocations: u64,
    pub partial_requested: u64,
    pub partial_reserve: u64,
    pub partial_allocations: u64,
    pub flags: u64,
}

impl MemoryAccounting {
    fn from_words(values: [u64; 16]) -> Self {
        let [requested_used, budget, reserve, live_allocations, peak_reserve, chunk_bytes,
             pool_requested, pool_reserve, pool_allocations, kv_requested, kv_reserve,
             kv_allocations, partial_requested, partial_reserve, partial_allocations, flags] = values;
        Self { requested_used, budget, reserve, live_allocations, peak_reserve, chunk_bytes,
               pool_requested, pool_reserve, pool_allocations, kv_requested, kv_reserve,
               kv_allocations, partial_requested, partial_reserve, partial_allocations, flags }
    }

    pub fn effective_used(&self) -> Result<u64> {
        self.requested_used.checked_add(self.reserve).ok_or_else(|| "Straydog effective memory accounting overflow".into())
    }

    pub fn record(&self) -> serde_json::Value {
        serde_json::json!({ "requested_used_bytes": self.requested_used, "budget_bytes": self.budget,
            "reserve_bytes": self.reserve, "charged_live_allocations": self.live_allocations, "peak_reserve_bytes": self.peak_reserve,
            "chunk_payload_bytes": self.chunk_bytes, "pool_requested_bytes": self.pool_requested,
            "pool_reserve_bytes": self.pool_reserve, "pool_live_allocations": self.pool_allocations,
            "kv_requested_bytes": self.kv_requested, "kv_reserve_bytes": self.kv_reserve,
            "kv_live_allocations": self.kv_allocations, "cpu_partial_requested_bytes": self.partial_requested,
            "cpu_partial_reserve_bytes": self.partial_reserve, "cpu_partial_live_allocations": self.partial_allocations,
            "requested": self.flags & 1 != 0, "segmented": self.flags & 2 != 0, "disabled": self.flags & 4 != 0 })
    }
}

/// The effective bytes after lending the pool, retaining a stage-only allocation when requested.
/// K/V and CPU-partial reserves remain charged because releasing the pool does not release their owners.
fn after_lending_pool(used: u64, pool_requested: u64, pool_reserve: u64, stage_requested: u64, stage_reserve: u64) -> Result<u64> {
    used.checked_sub(pool_requested).and_then(|bytes| bytes.checked_sub(pool_reserve))
        .and_then(|bytes| bytes.checked_add(stage_requested)).and_then(|bytes| bytes.checked_add(stage_reserve))
        .ok_or_else(|| "Straydog lent pool accounting overflow".into())
}

/// What a drafter's head says of its row: its most likely token and that token's probability, or, asked for its `top`, those
/// logits and tokens, most likely first (the probability then 1: the host draws the draft from them).
pub struct Draft {
    pub token: i32,
    pub confidence: f32,
    pub top: Vec<(f32, u32)>,
}

/// A row's `top` pairs as a head returns them: its `top` values, then their tokens as the bits of the same words.
fn top_pairs(row: &[f32], top: usize) -> Vec<(f32, u32)> {
    row[..top].iter().zip(&row[top..]).map(|(&logit, &token)| (logit, token.to_bits())).collect()
}

pub type Result<T> = std::result::Result<T, String>;

/// Whether the expert slots keep what they hold across a growth of the K/V (the pool in chunks, gpu/core.hpp's `retained_requested` reads the
/// same), selected before placement: unless STRAYDOG_KV_CACHE_RETAIN=0. Two RTX 3090 (IQ3_S,
/// context 262144, served) grew the K/V for a 95,204-token prompt in 1.60 s with it where they took 3.36 s without, the 19 scenarios of the
/// fixed benchmark as fast (98.9 and 98.7 s) with no error; one RTX 5070 Ti had grown it in 0.12-0.27 s where it took 1.04-1.55 s, and one
/// R9700 in 0.11 s where it took 1.5-1.8 s, its GPU tests passing with it (kv_cache_retain_gpu, kv_growth_vram_gpu, behind_gpu, giveback_gpu).
pub fn kv_cache_retention_requested() -> bool {
    kv_cache_retention_named(std::env::var("STRAYDOG_KV_CACHE_RETAIN").ok().as_deref())
}

fn kv_cache_retention_named(value: Option<&str>) -> bool {
    value != Some("0")
}

#[cfg(test)]
mod kv_cache_retention_tests {
    /// Decides: the K/V growth keeps the expert slots by default, and the switch's 0 turns it off, as the native side reads it (gpu/core.hpp).
    #[test]
    fn retention_is_on_unless_named_off() {
        assert!(super::kv_cache_retention_named(None));
        assert!(super::kv_cache_retention_named(Some("1")));
        assert!(super::kv_cache_retention_named(Some("2")));
        assert!(!super::kv_cache_retention_named(Some("0")));
    }

    /// Decides: the gather ahead is counted where gpu/core.hpp's Device::Pregather turns it on: a CUDA build on Windows unless 0, elsewhere
    /// with 1 alone, never HIP.
    #[test]
    fn the_gather_ahead_is_on_as_the_native_side_reads_it() {
        use super::gather_ahead_named as on;
        assert!(on(None, true, true) && on(Some("1"), true, true) && !on(Some("0"), true, true));
        assert!(!on(None, false, true) && on(Some("1"), false, true) && !on(Some("0"), false, true));
        assert!(!on(None, true, false) && !on(Some("1"), false, false));
    }
}

/// Cumulative native retained-growth counters, in the order of `sd_expert_slots_retain_stats`.
pub const KV_CACHE_RETAIN_COUNTERS: [&str; 16] = [
    "kv_cache_retain_attempts", "kv_cache_retain_successes", "kv_cache_retain_fallbacks",
    "kv_cache_retain_in_place_experts", "kv_cache_retain_d2d_experts", "kv_cache_retain_d2d_bytes",
    "kv_cache_retain_new_h2d_experts", "kv_cache_retain_new_h2d_bytes", "kv_cache_retain_temporary_evicted_experts",
    "kv_cache_retain_temporary_h2d_experts", "kv_cache_retain_temporary_h2d_bytes", "kv_cache_retain_freed_bytes",
    "kv_cache_retain_pack_launches", "kv_cache_retain_allocated_chunks", "kv_cache_retain_freed_chunks",
    "kv_cache_retain_temporary_evicted_bytes",
];

/// A software wait timeout whose native queues were drained and export counters aligned.
pub const HYBRID_WAIT_RECOVERED: &str = "the GPU wait timed out; the interrupted pass was discarded";

/// A head's rows: each row's first maximum, its logits and its probability when asked.
/// A verification head's rows for drawing the next tokens: every logit, or (`Top`) each row's greatest logits with their
/// tokens, most likely first and the lower token first on a tie. Penalized draws must prove these raw candidates are
/// complete after the penalty, or re-read full logits from retained hidden rows (Sampling::target_read_top).
pub enum Scores {
    Logits(Vec<f32>),
    Top(Vec<Vec<(f32, u32)>>),
}
pub type Head = (Vec<i32>, Option<Scores>, Option<Vec<f32>>);
/// The floats a row of the host exchange holds before its CPU result (gpu/hybrid_slots.hpp hybrid_row_floats).
pub const ROUTE_ROW_FLOATS: usize = 2608 + 2560;
/// A layer's router run two ways ([`Backend::route_check`]): each result holds the separate kernels' copy and then the one kernel's.
pub struct RouteCheck {
    /// Whether the one kernel took these shapes (else the second copies are zeros).
    pub fused: bool,
    pub scores: Vec<f32>,
    pub selected: Vec<i32>,
    pub probabilities: Vec<f32>,
    pub exported: Vec<f32>,
}

/// Where a head's rows are: on the host, or in a decoder layer's workspace on the head's device.
#[derive(Clone, Copy)]
pub enum Rows<'a> {
    Host(&'a [f32]),
    Layer(usize),
}

/// The native library pads every VRAM allocation (allocation_tail in kernels.cpp).
pub const ALLOCATION_TAIL: u64 = 64;
/// The largest batch the ordinary partially resident prefill can borrow cache VRAM for.
pub(crate) const LONG_PREFILL_ROWS: u64 = 4096;
const MOE_ROW: u64 = 11 * 4480 + 22;
/// The rows of a prompt batch a fully resident decoder's workspaces hold at most (the native `prefill_rows_max`).
pub const PREFILL_ROWS_MAX: u64 = 16384;
/// The rows whose experts a layer part of a batch runs at once (the native `moe_chunk_rows`): a wider batch runs them in chunks of this many.
pub const MOE_CHUNK_ROWS: u64 = 4096;
/// The floats of the row scratch a batch's stages other than the experts take a row, of whole layers and of a layer in parts (the native
/// `batch_scratch_row` and `part_scratch_row`).
const BATCH_SCRATCH_ROW: u64 = 25924;
const PART_SCRATCH_ROW: u64 = 13000;
/// The floats of a resident MoE workspace a row of the experts' chunk takes in a layer in parts (the native `moe_compact_row`): MOE_ROW less the F32
/// product rows (7040 floats a row) and the gate and up scratch the grouped FP16 path does not use (9280): its products and inputs are halves, 4800.
const MOE_PART_ROW: u64 = 4800 + 11 * 2560 + 22;
/// The floats of a resident MoE workspace a row of a prompt batch takes on CUDA's grouped FP16 and INT8 experts (the native `moe_grouped_row`):
/// MOE_ROW less the F32 gate and up rows and product rows that only the F32 and HIP paths write (21,120 floats a row), with the front their FP16
/// products (3,520), FP16 inputs (1,280), INT8 inputs (640) and scales (80) take in their place. A layer-order batch row 258 -> 196 KB.
const MOE_GROUPED_ROW: u64 = 5520 + 11 * 2560 + 22;

/// The floats of a resident MoE workspace for batches of up to `rows` rows (the native `moe_workspace_floats`): the experts' of a chunk and their
/// tables, the row scratch of the batch's other stages, and what a decode pass reads (49302 floats a row of up to sixteen, which keeps what every batch
/// had). `rows` * MOE_ROW + 65536 up to a chunk, where the layers are whole.
fn moe_workspace_floats(rows: u64, parts: bool) -> u64 {
    let (row, scratch) = if parts { (MOE_PART_ROW, PART_SCRATCH_ROW) } else { (MOE_ROW, BATCH_SCRATCH_ROW) };
    (rows.min(MOE_CHUNK_ROWS) * row + 65536).max(rows * scratch).max(rows.min(16) * MOE_ROW + 65536)
}
/// Rows of the peer's batch one pass of expert-parallel help takes (see `@moe:helper`).
const HELP_ROWS: u64 = 2048;
pub const VERIFY_MAX: usize = 8;
pub const VOCABULARY: u64 = 248320;
pub const WIDTH: usize = 10240;
pub const HIDDEN: usize = 2560;
/// The floats after a decode head's logits that the device fills with its non-finite checks' verdicts.
const DECODE_HEAD_FLAGS: u64 = 64;

/// The workspace of the fully resident decoder's spans for a prefill capacity.
pub fn decoder_workspace_bytes(capacity: u64) -> u64 {
    (capacity * 15364 + 1024 * 2564 + 8) * 4
}

/// The floats of a partially resident prompt batch's MoE workspace at `capacity` rows: MOE_ROW a row, or (`grouped`: CUDA's grouped FP16 and
/// INT8 experts, [`Backend::configure_gemm`]) MOE_GROUPED_ROW, with a decode pass's sixteen rows of MOE_ROW and the other stages' row scratch
/// kept beneath it.
fn prefill_moe_floats(capacity: u64, grouped: bool) -> u64 {
    if grouped {
        (capacity * MOE_GROUPED_ROW + 65536).max(capacity.min(16) * MOE_ROW + 65536).max(capacity * BATCH_SCRATCH_ROW)
    } else {
        capacity * MOE_ROW + 65536
    }
}

fn prefill_workspace_bytes(capacity: u64, grouped: bool) -> u64 {
    prefill_moe_floats(capacity, grouped) * 4 + decoder_workspace_bytes(capacity)
}

fn widened_prefill_rows(current: u64, free: u64, grouped: bool) -> u64 {
    [LONG_PREFILL_ROWS, 2048, 1024].into_iter()
        .find(|&capacity| capacity > current && prefill_workspace_bytes(capacity, grouped) + 2 * ALLOCATION_TAIL <= free)
        .unwrap_or(current)
}

/// The batches a layer-order pass may take, widest first.
const LAYER_CAPACITIES: [u64; 9] = [2048, 1024, 512, 256, 128, 64, 32, 16, 8];

/// The narrowest batch a pass takes to leave its rows' ring room ([`Backend::layer_ring_capacity`]): the narrowest it was measured at.
const RING_LEAST_ROWS: u64 = 256;

/// The step a batch is narrowed by to leave its rows' ring room: the experts' tile of 64 rows.
const RING_STEP_ROWS: u64 = 64;

/// [`Backend::layer_ring_capacity`] with the slots' `margin`.
fn ring_capacity(bank_bytes: u64, free: u64, margin: u64, capacity: u64, rows: u64, ring: bool, held: bool, grouped: bool) -> u64 {
    let row = WIDTH as u64 * 4;
    let beside = |batch: u64, extra: u64| bank_bytes + prefill_workspace_bytes(batch, grouped) + extra + margin + 3 * ALLOCATION_TAIL <= free;
    if !ring || rows == 0 || held && beside(capacity, rows * row + 2 * ALLOCATION_TAIL) {
        return capacity;
    }
    let ring_bytes = |batch: u64| { let (slot, slots) = rows_ring_shape(rows, batch); slot * slots * row + 2 * ALLOCATION_TAIL };
    // (in steps of 64 rows, a tile's: the widest batch that leaves the ring room, its experts' products the least narrowed)
    (RING_LEAST_ROWS..=capacity).rev().step_by(RING_STEP_ROWS as usize).find(|batch| beside(*batch, ring_bytes(*batch))).unwrap_or(capacity)
}

#[cfg(test)]
mod ring_capacity_tests {
    use super::{prefill_workspace_bytes, ring_capacity, ALLOCATION_TAIL, WIDTH};

    /// Decides: a pass whose rows fit whole beside its batch keeps the batch; one whose rows go to the host and move beside the compute steps
    /// its batch down 64 rows at a time until the rows' ring fits beside it, to 256 rows at the least; one whose rows do not move beside the compute, or a batch
    /// with room for the ring already, is left as it is.
    #[test]
    fn a_batch_steps_down_only_to_leave_the_rows_ring_its_room() {
        const MIB: u64 = 1 << 20;
        let (bank, margin, row) = (1060 * MIB, 64 * MIB, WIDTH as u64 * 4);
        // (the 35,910-token pass on the PC: 512-row batches leave the margin and 11 MB beside them)
        let free = bank + prefill_workspace_bytes(512, false) + margin + 3 * ALLOCATION_TAIL + 11 * MIB;
        assert_eq!(ring_capacity(bank, free, margin, 512, 35_910, true, true, false), 384, "the ring of 2 x 512 rows (40 MiB) does not fit, of 2 x 384 does");
        assert_eq!(ring_capacity(bank, free, margin, 512, 35_910, false, true, false), 512, "rows that do not move beside the compute: as before");
        assert_eq!(ring_capacity(bank, free, margin, 512, 200, true, true, false), 512, "200 rows held whole beside the batch: as before");
        // (600 rows, 24.6 MB, fit whole in 30 MiB beside 512-row batches; their ring of two 512-row slots does not)
        let some = bank + prefill_workspace_bytes(512, false) + margin + 3 * ALLOCATION_TAIL + 30 * MIB;
        assert_eq!(ring_capacity(bank, some, margin, 512, 600, true, true, false), 512, "rows held whole: as before");
        assert_eq!(ring_capacity(bank, some, margin, 512, 600, true, false, false), 448, "rows not to be held (STRAYDOG_LAYER_ROWS_VRAM=0) take the ring");
        let roomy = free + 2 * 512 * row + 2 * ALLOCATION_TAIL;
        assert_eq!(ring_capacity(bank, roomy, margin, 512, 35_910, true, true, false), 512, "a ring that fits beside 512 rows: 512");
        let tight = bank + prefill_workspace_bytes(256, false) + margin + 3 * ALLOCATION_TAIL;
        assert_eq!(ring_capacity(bank, tight, margin, 256, 35_910, true, true, false), 256, "no batch of 256 or more leaves the ring room: as it was");
    }
}

/// The rows of a layer-order pass's hidden state (40 KB each) that `free` bytes of VRAM hold beside the slots' `margin`.
pub(crate) fn layer_rows_room(free: u64, margin: u64) -> u64 {
    free.saturating_sub(margin + 2 * ALLOCATION_TAIL) / (WIDTH as u64 * 4)
}

/// Why `rows` rows do not fit in `free` bytes beside `margin` ([`layer_rows_room`]); None where they do.
pub(crate) fn layer_rows_refusal(rows: u64, free: u64, margin: u64) -> Option<String> {
    let gib = |bytes: u64| bytes as f64 / (1u64 << 30) as f64;
    (rows > layer_rows_room(free, margin))
        .then(|| format!("{:.2} GiB of rows, {:.2} GiB of VRAM free", gib(rows * WIDTH as u64 * 4), gib(free)))
}

/// The ring that stands for a pass's `rows` hidden rows while they move between the host and VRAM beside the compute (chunks of at most `batch`
/// rows): the rows of a slot, and the slots (two, so that a chunk's rows come up while the one before is computed and goes down; one where the
/// pass is a single chunk).
pub(crate) fn rows_ring_shape(rows: u64, batch: u64) -> (u64, u64) {
    let slot_rows = batch.min(rows);
    (slot_rows, if rows > slot_rows { 2 } else { 1 })
}

/// Why the pass's `bytes` of hidden rows are not page-locked for moving beside the compute when `lockable` bytes may be (see
/// [`crate::host::lockable`]); None where they may be.
pub(crate) fn rows_lock_refusal(bytes: u64, lockable: u64) -> Option<String> {
    let gib = |bytes: u64| bytes as f64 / (1u64 << 30) as f64;
    (bytes > lockable).then(|| format!("{:.2} GiB of rows to page-lock, {:.2} GiB lockable", gib(bytes), gib(lockable)))
}

/// What `sd_create` counts of a device's budget from 2 GiB up: its input and output (64 MiB each), the expanded GEMMs (128), half input (32),
/// BLAS (16) and attention scores (48).
const DEVICE_WORKSPACES: u64 = (64 + 64 + 128 + 32 + 16 << 20) + 256 * 24 * 2052 * 4;

/// The VRAM [`Backend::state_plan`] and `sd_create` count of a budget of one GPU for a partially resident Qwen3.8 without a drafter, K/V
/// in host memory: its workspaces, the indexers and scratch of a K/V of `kv` positions, the recurrent state and the K/V stage.
pub fn partial_state_bytes(kv: u64, context: u64, prefill: u64, budget: u64) -> u64 {
    let (delta, conv) = (36 * 48 * 128 * 128 * 4, 36 * 4 * WIDTH as u64 * 4);
    let (indexers, scratch) = (12 * ((kv / 4 + 1) * 128 + INDEX_HISTORY) * 4, 256 * (kv / 4 + 1) * 4);
    let stage = context.min(budget / 64 / 4096);
    DEVICE_WORKSPACES + (context.min(prefill) * MOE_ROW + 65536) * 4 + delta + conv + 10 * WIDTH as u64 * 4 + indexers + scratch
        + if stage >= 256 { stage * 4096 } else { 0 }
}

fn last_error() -> String {
    straydog_gpu::last_error().to_string()
}

fn check(status: c_int) -> Result<c_int> {
    straydog_gpu::check(status).map_err(|error| error.to_string())
}

fn pointer(result: *mut c_void) -> Result<*mut c_void> {
    if result.is_null() { Err(last_error()) } else { Ok(result) }
}

/// An operand's bytes: weights, weights of a GGML kind uploaded decoded to F32 (vectors), or
/// (helper parts of expert parallelism) only its description.
#[derive(Clone)]
pub enum Data<'a> {
    Bytes(&'a [u8]),
    Decode(&'a [u8], u32),
    /// Weights of a GGML kind uploaded quantized to Q8_0 (the operand's kind 8).
    Quantize(&'a [u8], u32),
    /// F32 values that are all BF16 values, uploaded as BF16 (the operand's kind 30): the same values in half the bytes
    /// ([`bf16_exact`]).
    Narrow(&'a [u8]),
    /// A part of a matrix (a layer split across GPUs): pieces of the matrix's mapped bytes, each placed in the part's bytes.
    Gather(Vec<Piece<'a>>),
    /// Gather's part of a matrix of a GGML kind, uploaded quantized to Q8_0 (the operand's kind 8; the drafter's projections).
    QuantizeGather(Vec<Piece<'a>>, u32),
    Described,
}

/// Bytes of a weight placed in an upload at `at`: whole, or with `columns` row by row.
#[derive(Debug, Clone, Copy)]
pub struct Piece<'a> {
    pub source: &'a [u8],
    pub at: u64,
    pub columns: Option<Columns>,
}

/// A run of every row's bytes: [first, first + width) of each source row of `pitch` bytes, rows
/// `to_pitch` apart where they go.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Columns {
    pub pitch: u64,
    pub first: u64,
    pub width: u64,
    pub to_pitch: u64,
}

impl Columns {
    /// The bytes the run takes out of `source` (whole rows of it), packed.
    pub(crate) fn gather(&self, source: &[u8], into: &mut [u8]) {
        for (row, chunk) in source.chunks_exact(self.pitch as usize).enumerate() {
            let to = row * self.to_pitch as usize;
            into[to..to + self.width as usize].copy_from_slice(&chunk[self.first as usize..(self.first + self.width) as usize]);
        }
    }
}

/// An upload placed before its weights were read: the allocation and the mapped bytes that
/// fill it once their chunk is authenticated (see `crate::load`), decoded to F32 for a kind.
#[derive(Debug, Clone, Copy)]
pub struct Pending {
    pub pointer: *mut c_void,
    pub source: *const u8,
    pub bytes: usize,
    pub decode: Option<u32>,
    /// With `decode`: the decoded values quantized to Q8_0 rather than uploaded as F32.
    pub quantize: bool,
    /// With `decode` (F32): the values uploaded as BF16, each exactly (Data::Narrow).
    pub narrow: bool,
    /// Where the source's bytes go in the allocation (a piece of a part, Data::Gather): from `offset`, or with `columns`
    /// a run of each row.
    pub offset: u64,
    pub columns: Option<Columns>,
}

// The source is only an address into the weights' mappings, never read through.
unsafe impl Send for Pending {}

/// A host range page-locked for DMA while this lives; the range must outlive it.
pub struct PageLock(*mut c_void);

// Page locks are process-wide: any thread may release one.
unsafe impl Send for PageLock {}

impl PageLock {
    /// Page-lock `range`, memory the process owns (a loader's slot), as writable memory: for copies only, so neither read-only
    /// registration nor a device mapping is asked for. A device that cannot register memory read-only (CUDA's
    /// cudaDevAttrHostRegisterReadOnlySupported 0: an RTX 3090) refused the slot when they were, and the start failed; and which device's
    /// support decided depended on which was current.
    pub fn new(range: &[u8]) -> Result<PageLock> {
        let start = range.as_ptr().cast_mut().cast();
        // SAFETY: a live range, unregistered (when this drops) before its owner frees it.
        check(unsafe { ffi::sd_host_pin(start, range.len() as u64) })?;
        Ok(PageLock(start))
    }
}

impl Drop for PageLock {
    fn drop(&mut self) {
        // SAFETY: registered in `new`.
        unsafe { ffi::sd_host_unregister(self.0) };
    }
}

/// A layer-order pass's hidden rows page-locked on the host and moving to and from VRAM beside the compute ([`Backend::overlap_layer_rows`])
/// while this lives. It ends however the pass does: [`RowsOverlap::finish`] on the way out, else its drop, which waits for the copies in
/// flight and lets the host rows' pages go. The rows must outlive it.
pub struct RowsOverlap {
    handle: *mut c_void,
    done: bool,
    /// The host rows came locked (a pass before kept them so): an end in an error leaves them locked, for whoever holds their lock.
    kept: bool,
}

impl RowsOverlap {
    /// Wait for every copy and leave the host rows page-locked: the lock to let go of beside what follows ([`HostRows`]), None where no rows were
    /// moving; and whether the copies went well.
    pub fn finish_locked(mut self) -> Result<Option<RowsLock>> {
        self.done = true;
        let mut host = std::ptr::null_mut();
        // SAFETY: the live device this was made for, between its calls; ends what `overlap_layer_rows` began, the rows' pages left locked.
        let status = unsafe { ffi::sd_rows_overlap_end_kept(self.handle, &mut host) };
        // (the lock is held before the status is: where a copy failed the rows are still given, and the lock's end lets go of them)
        let lock = (!host.is_null()).then_some(RowsLock { host });
        check(status)?;
        Ok(lock)
    }

    /// Wait for every copy and unlock the host rows, and say whether that went well.
    pub fn finish(mut self) -> Result<()> {
        self.done = true;
        // SAFETY: the live device this was made for, between its calls; ends what `overlap_layer_rows` began.
        check(unsafe { ffi::sd_rows_overlap_end(self.handle) }).map(drop)
    }
}

impl Drop for RowsOverlap {
    fn drop(&mut self) {
        if !self.done {
            // SAFETY: as `finish`; a failure has nowhere to go from here, and the pass is ending in an error already. Rows that came locked
            // stay locked: their lock is held apart from this (RowsLock).
            if self.kept {
                let mut host = std::ptr::null_mut();
                unsafe { ffi::sd_rows_overlap_end_kept(self.handle, &mut host) };
            } else {
                unsafe { ffi::sd_rows_overlap_end(self.handle) };
            }
        }
    }
}

/// Host rows a pass left page-locked ([`RowsOverlap::finish_locked`]), let go of when this goes.
pub struct RowsLock {
    host: *mut c_void,
}

// SAFETY: an address; letting go of its lock asks no device's state and may be done from any thread (sd_host_unlock).
unsafe impl Send for RowsLock {}

impl Drop for RowsLock {
    fn drop(&mut self) {
        // SAFETY: rows the pass page-locked and left so, which are still allocated: [`HostRows`] lets go of them before it frees them.
        if let Err(error) = check(unsafe { ffi::sd_host_unlock(self.host) }) {
            eprintln!("WARN Straydog could not let go of a pass's page-locked rows: {error}");
        }
    }
}

/// A pass's host rows and the lock left on them ([`RowsLock`]), let go of and then freed when this goes: dropped on a thread of its own, both
/// leave the first token's way (on an RTX 5070 Ti PC under Windows, 99K rows (4.06 GB) took 211 ms to let go of and 192 ms to free, 32K 57
/// and 46).
pub struct HostRows {
    lock: Option<RowsLock>,
    rows: Option<PageAlignedFloats>,
}

impl HostRows {
    pub fn new(rows: PageAlignedFloats, lock: Option<RowsLock>) -> HostRows {
        HostRows { lock, rows: Some(rows) }
    }

    /// The bytes of the rows' allocation.
    pub fn bytes(&self) -> u64 {
        self.rows.as_ref().map_or(0, |rows| (rows.room() * 4) as u64)
    }

    /// The rows and their lock for a pass of `floats` that takes them again where they hold that many (the lock kept: the pass need not
    /// page-lock them); else these rows back, to let go of as they would be.
    pub fn take(mut self, floats: usize) -> std::result::Result<(PageAlignedFloats, Option<RowsLock>), HostRows> {
        match self.rows.take() {
            Some(mut rows) if rows.room() >= floats => {
                rows.set_len(floats);
                Ok((rows, self.lock.take()))
            }
            rows => {
                self.rows = rows;
                Err(self)
            }
        }
    }
}

impl RowsLock {
    /// Whether `other` is this lock (the same rows): a pass over rows it took locked gets their lock back at its end.
    pub fn same(&self, other: &RowsLock) -> bool {
        self.host == other.host
    }
}

impl Drop for HostRows {
    fn drop(&mut self) {
        // (the lock first: freed while page-locked, the rows' pages would stay locked under memory given back)
        drop(self.lock.take());
        drop(self.rows.take());
    }
}

/// What [`Backend::overlap_layer_rows`] made of its asking.
pub enum RowsOverlapBegin {
    Begun(RowsOverlap),
    /// Not taken, and why (the pass then moves its rows to and from the host one chunk at a time, waiting for each copy).
    Refused(String),
}

/// One thread's copies into one device's allocations (see `sd_fill`).
pub struct Filler<'a> {
    handle: *mut c_void,
    device: std::marker::PhantomData<&'a Backend>,
}

// Each filler is used by one thread at a time; fills of distinct fillers may run at once.
unsafe impl Send for Filler<'_> {}

impl Filler<'_> {
    /// Copy page-locked host bytes, those at `offset` of a pending upload's source, where they go; returns once they landed.
    pub fn fill(&self, upload: &Pending, offset: u64, host: &[u8]) -> Result<()> {
        let one = |to: u64, bytes: &[u8]| {
            // SAFETY: a live filler; the library checks the range against the allocation.
            check(unsafe { ffi::sd_fill(self.handle, upload.pointer, to, bytes.as_ptr().cast(), bytes.len() as u64) }).map(drop)
        };
        let Some(columns) = upload.columns else { return one(upload.offset + offset, host) };
        // The run of each source row in [offset, end): rows cut by the range's ends one by one, the rows between at once.
        let (end, Columns { pitch, first, width, to_pitch }) = (offset + host.len() as u64, columns);
        let run = |row: u64| (row * pitch + first, row * pitch + first + width);
        let target = |row: u64, from: u64| upload.offset + row * to_pitch + (from - run(row).0);
        let (mut row, last) = (offset / pitch, (end - 1) / pitch);
        let part = |row: u64| -> Result<()> {
            let (low, high) = run(row);
            let (low, high) = (low.max(offset), high.min(end));
            if low < high { one(target(row, low), &host[(low - offset) as usize..(high - offset) as usize]) } else { Ok(()) }
        };
        if run(row).0 < offset {
            part(row)?;
            row += 1;
        }
        let full = (row..=last).take_while(|&row| run(row).1 <= end).count() as u64;
        if full > 0 {
            let from = run(row).0;
            // SAFETY: as sd_fill; `full` rows of the run lie within `host`.
            check(unsafe {
                ffi::sd_fill_rows(self.handle, upload.pointer, target(row, from), to_pitch, host[(from - offset) as usize..].as_ptr().cast(),
                                  pitch, width, full)
            })?;
            row += full;
        }
        if row <= last {
            part(row)?;
        }
        Ok(())
    }
}

impl Drop for Filler<'_> {
    fn drop(&mut self) {
        // SAFETY: created by sd_filler_create, destroyed once.
        unsafe { ffi::sd_filler_destroy(self.handle) }
    }
}

#[derive(Clone)]
pub struct Operand<'a> {
    pub key: String,
    pub data: Data<'a>,
    pub kind: u32,
    pub rows: u64,
    pub cols: u64,
}

impl<'a> Operand<'a> {
    pub fn bytes(key: impl Into<String>, data: &'a [u8], kind: u32, rows: u64, cols: u64) -> Operand<'a> {
        Operand { key: key.into(), data: Data::Bytes(data), kind, rows, cols }
    }
}

/// A vector's bytes decoded to `count` finite F32 values.
/// Whether F32 bytes hold only BF16 values (each value's low 16 bits zero): an F32 tensor of a bundle converted from BF16 weights, as
/// Unsloth's Qwen3.8 routers and shared-expert mixes are.
pub fn bf16_exact(bytes: &[u8]) -> bool {
    bytes.len().is_multiple_of(4) && bytes.chunks_exact(4).all(|value| value[0] == 0 && value[1] == 0)
}

/// F32 bytes as BF16, each value kept exactly; an error if one is not a BF16 value.
pub fn narrow_bf16(bytes: &[u8], key: &str) -> Result<Vec<u8>> {
    if !bf16_exact(bytes) {
        return Err(format!("{key}: not BF16 values"));
    }
    Ok(bytes.chunks_exact(4).flat_map(|value| [value[2], value[3]]).collect())
}

pub fn decode_vector(bytes: &[u8], kind: u32, count: usize, key: &str) -> Result<Vec<f32>> {
    let mut values = Vec::with_capacity(count);
    formats::decode_into(kind, bytes, &mut values).map_err(|exc| format!("{key}: {exc}"))?;
    if values.len() != count || !values.iter().all(|value| value.is_finite()) {
        return Err("non-finite Straydog model parameters".into());
    }
    Ok(values)
}

fn float_bytes(values: &[f32]) -> &[u8] {
    // SAFETY: f32 has no padding or invalid bit patterns as bytes.
    unsafe { std::slice::from_raw_parts(values.as_ptr().cast(), std::mem::size_of_val(values)) }
}

#[derive(Debug, Clone, Copy)]
pub struct Entry {
    pub pointer: *mut c_void,
    pub kind: c_int,
    pub rows: u64,
    pub cols: u64,
}

/// The format of Qwen3.8's attention K/V: a plane's row of a position (one head's 256 values) as FP16, 512 bytes, or as Q8_0, the 256
/// values as int8 and then the FP16 scales of their eight 32-value blocks, 272 bytes: half the memory and half what decode reads of
/// a K/V in host memory over the bus. Each layer state `@qsa:` has its planes' rows of [`KvFormat::row_floats`] floats (`kv_row`
/// natively, `sd_kv_format`). Q8_0 unless STRAYDOG_KV=f16 when the process starts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KvFormat {
    F16,
    Q8,
}

impl KvFormat {
    /// The process's format: STRAYDOG_KV=f16 keeps FP16.
    pub fn selected() -> KvFormat {
        static SELECTED: std::sync::OnceLock<KvFormat> = std::sync::OnceLock::new();
        *SELECTED.get_or_init(|| KvFormat::named(std::env::var("STRAYDOG_KV").ok().as_deref()))
    }

    fn named(name: Option<&str>) -> KvFormat {
        match name {
            Some("f16" | "fp16") => KvFormat::F16,
            _ => KvFormat::Q8,
        }
    }

    /// Bytes of a row: a position's 256 values of one head.
    pub const fn row_bytes(self) -> u64 {
        match self {
            KvFormat::F16 => 512,
            KvFormat::Q8 => 272,
        }
    }

    /// A row in a state's floats.
    pub const fn row_floats(self) -> u64 {
        self.row_bytes() / 4
    }
}

/// A K/V row's floats in FP16: what the placement and the plans count until the Q8_0 rows are measured (the rows held are
/// [`kv_row_floats`]).
pub const KV_ROW_FLOATS_F16: u64 = 128;

/// A K/V row's floats in the format the K/V is held in.
pub fn kv_row_floats() -> u64 {
    KvFormat::selected().row_floats()
}

/// A row of 256 K/V values as Q8_0, by the device's arithmetic (`kv_encode`): each 32-value block's scale is the F16 of its largest
/// magnitude over 127, and each value the int8 nearest (ties to even) its quotient by that scale.
pub fn kv_q8_row(values: &[f32; 256]) -> [u8; 272] {
    let mut row = [0u8; 272];
    for block in 0..8 {
        let part = &values[block * 32..block * 32 + 32];
        let top = part.iter().fold(0f32, |top, value| top.max(value.abs()));
        let half = formats::f32_to_f16(top / 127.0);
        let scale = formats::f16_to_f32(half);
        for (at, value) in part.iter().enumerate() {
            let q = if scale > 0.0 { (value / scale).round_ties_even().clamp(-127.0, 127.0) as i8 } else { 0 };
            row[block * 32 + at] = q as u8;
        }
        row[256 + 2 * block..258 + 2 * block].copy_from_slice(&half.to_le_bytes());
    }
    row
}

/// The values a Q8_0 row holds, as the device reads them (`kv_load`).
pub fn kv_q8_values(row: &[u8; 272]) -> [f32; 256] {
    let mut values = [0f32; 256];
    for (column, value) in values.iter_mut().enumerate() {
        let block = column / 32;
        let scale = formats::f16_to_f32(u16::from_le_bytes([row[256 + 2 * block], row[257 + 2 * block]]));
        *value = f32::from(row[column] as i8) * scale;
    }
    values
}

/// Floats of a sequence state copied out: `height` runs of `width` floats, `pitch` floats apart
/// in the state, from float `offset`; `first` the first position they hold. They lie in `device`
/// when it is given (a VRAM copy, freed by [`Backend::release_positions`]), else in `data`.
pub struct StatePart {
    key: String,
    offset: u64,
    pitch: u64,
    width: u64,
    height: u64,
    first: u64,
    data: Vec<f32>,
    device: Option<crate::ops::Buffer>,
}

/// An indexer's rolling history: its last inputs, a ring by position (gpu/sparse_attention.hpp, qsa_history), so that a rewind's
/// rows never overwrite the inputs a block completed after it still pools. A pass of eight rows that keeps one needs ten.
const INDEX_HISTORY_ROWS: u64 = 16;
/// Its floats, after the pooled blocks.
const INDEX_HISTORY: u64 = INDEX_HISTORY_ROWS * 128;

/// Copies of states this small always go to host memory (see `copy_out`).
const HOST_COPY_BYTES: u64 = 256 << 10;

/// VRAM a device keeps free when parked positions go to VRAM instead of host memory.
const PARK_MARGIN: u64 = 512 << 20;

/// The floats of a row the MTP layer's, the first layer's and the PLE layer's embeddings are staged in (`stage_rows`): the embedding width.
const STAGED_ROW_FLOATS: u64 = 2560;

/// One device, its stream and an explicit VRAM budget.
pub struct Backend {
    handle: *mut c_void,
    pub ordinal: usize,
    cache: HashMap<String, Entry>,
    resident: HashSet<String>,
    plans: HashMap<String, *mut c_void>,
    helper_plans: HashMap<String, *mut c_void>,
    decoder_layers: HashSet<usize>,
    states: IndexMap<String, Entry>,
    checkpoints: Vec<*mut c_void>,
    /// A spare checkpoint buffer a prompt batch's capture fills ([`Backend::capture_at`]); the checkpoint it becomes trades buffers with it.
    capture: Option<*mut c_void>,
    checkpoint_states: Vec<*mut c_void>,
    /// Bytes of one checkpoint buffer (the recurrent states packed).
    checkpoint_bytes: u64,
    prefill_capacity: u64,
    slot_bytes: u64,
    /// `create_expert_slots`' arguments, for a K/V growth to make the pool again (0: no pool).
    slot_stage: u64,
    /// The staging slots have a page-locked host mirror. Layer order gathers through it.
    slot_mirror: bool,
    /// The pool could not come back after giving up its VRAM.
    slots_absent: bool,
    slot_margin: u64,
    /// A prompt batch's experts are CUDA's grouped FP16 and INT8 ones (configure_gemm): its workspace rows are MOE_GROUPED_ROW.
    grouped_prompt: std::sync::atomic::AtomicBool,
    slot_size: u64,
    /// The prefill rows before a long prompt's batches took the slots' VRAM (see [`Backend::begin_long_prefill`]).
    long_prefill: Option<u64>,
    /// Temporary routed-bank allocation for a layer-ordered prompt.
    layer_prefill_pool: Option<(*mut c_void, u64)>,
    /// A layer-order pass's hidden rows held in VRAM ([`Backend::hold_layer_rows`]), or the ring of chunk slots that stands for them while they move
    /// between the host and VRAM beside the compute ([`Backend::overlap_layer_rows`]), and their count: until finish_layer_prefill.
    layer_rows: Option<(*mut c_void, u64)>,
    registered: Vec<*mut c_void>,
    pub batch_capacity: usize,
    pub logical_capacity: usize,
    pub output_capacity: u64,
    /// The last of two devices that split the layers: it keeps a deferred prompt's MTP pairs
    /// (see [`Backend::mtp_keep`]) when it holds the MTP layer.
    pub keeps_mtp_rows: bool,
    /// One of two devices that split every layer's experts: its help for the peer's batches
    /// runs in a workspace of its own (`@moe:helper`), beside its own batch.
    pub expert_parallel: bool,
    /// Qwen3.8's layers split across this many devices (1, or 2: gpu/qwen_parts.hpp), this one running part `part` of each.
    pub parts: u64,
    pub part: u64,
    /// With parts: the MTP layer (48) in parts too.
    pub mtp_parts: bool,
    /// Host states page-locking beside the weight upload, created by `finish_model_state`.
    pending_host: Vec<(String, u64, u64)>,
    /// While placing before the weights are read: uploads allocated but not yet filled.
    deferred: Option<Vec<Pending>>,
}

/// Move prompt rows a span left on `from` (layer `from_layer`'s workspace) to `to`'s
/// (`to_layer`'s), device to device.
pub fn prefill_handoff(from: &Backend, to: &Backend, from_layer: usize, to_layer: usize, steps: u64) -> Result<()> {
    // SAFETY: two live devices; the native side checks both workspaces against `steps`.
    check(unsafe { ffi::sd_prefill_handoff(from.handle, to.handle, from_layer as u64, to_layer as u64, steps) })?;
    Ok(())
}

/// A prompt batch through layers [begin, end) of two devices' parts (see [`Backend::set_parts`]); the last `output_rows` rows
/// from the second.
#[allow(clippy::too_many_arguments)]
pub fn prefill_parts(first: &Backend, second: &Backend, begin: usize, end: usize, position: u64, steps: u64,
                     input: Option<&[f32]>, output_rows: u64) -> Result<Vec<f32>> {
    if input.is_some_and(|rows| rows.len() as u64 != steps * WIDTH as u64) {
        return Err("invalid Straydog prefill span of parts".into());
    }
    let mut output = vec![0f32; output_rows as usize * WIDTH];
    let target = if output_rows > 0 { output.as_mut_ptr() } else { std::ptr::null_mut() };
    // SAFETY: two live devices; `steps` rows in or none, the output holds `output_rows` rows.
    check(unsafe {
        ffi::sd_prefill_parts(first.handle, second.handle, begin as u64, end as u64, position, steps,
                              input.map_or(std::ptr::null(), <[f32]>::as_ptr), target, output_rows)
    })?;
    Ok(output)
}

/// Wait for a pass queued on both devices' parts; an error if a part's wait for the other gave up.
pub fn parts_settle(first: &Backend, second: &Backend) -> Result<()> {
    // SAFETY: two live devices.
    check(unsafe { ffi::sd_parts_settle(first.handle, second.handle) }).map(drop)
}

/// The sequence state carried from token to token (DeltaNet, its convolution, PLE history),
/// as opposed to K/V and the indexer, which are indexed by position.
const RECURRENT: [&str; 3] = ["@delta:", "@conv:", "@ple:"];

// The native library orders each device's work on its own stream; the backend moves
// between threads but is never used by two at once.
unsafe impl Send for Backend {}

impl Backend {
    pub fn new(ordinal: usize, budget: u64) -> Result<Backend> {
        if budget < 2 << 20 {
            return Err("Straydog VRAM budget must be at least 2 MiB".into());
        }
        load_iq_tables()?;
        // SAFETY: plain values; null on failure.
        let handle = pointer(unsafe { ffi::sd_create(ordinal as c_int, budget) })?;
        let batch_capacity = if budget >= 256 << 20 { 256 } else { 32 };
        let mut output_capacity = 262144 * if batch_capacity == 256 { 32 } else { 1 };
        if budget >= 2 << 30 {
            output_capacity *= 2;
        }
        let backend = Backend {
            handle,
            ordinal,
            cache: HashMap::new(),
            resident: HashSet::new(),
            plans: HashMap::new(),
            helper_plans: HashMap::new(),
            decoder_layers: HashSet::new(),
            states: IndexMap::new(),
            checkpoints: Vec::new(),
            capture: None,
            checkpoint_states: Vec::new(),
            checkpoint_bytes: 0,
            prefill_capacity: 1024,
            slot_bytes: 0,
            slot_stage: 0,
            slot_mirror: true,
            slots_absent: false,
            slot_margin: 0,
            grouped_prompt: std::sync::atomic::AtomicBool::new(false),
            long_prefill: None,
            layer_prefill_pool: None,
            layer_rows: None,
            slot_size: 0,
            registered: Vec::new(),
            batch_capacity,
            logical_capacity: if budget >= 2 << 30 { 4096 } else { 1024 },
            output_capacity,
            keeps_mtp_rows: false,
            expert_parallel: false,
            parts: 1,
            part: 0,
            mtp_parts: false,
            pending_host: Vec::new(),
            deferred: None,
        };
        // SAFETY: a live handle, before any state or layer.
        check(unsafe { ffi::sd_kv_format(backend.handle, KvFormat::selected().row_bytes() as u32) })?;
        Ok(backend)
    }

    /// A backend with no device behind it (a null handle), to stand where the device has been lent to another thread by value: every call on it
    /// that reaches the native side is refused there ("null Straydog device"), so that none can touch the real device from this one.
    pub fn vacant(ordinal: usize) -> Backend {
        Backend {
            handle: std::ptr::null_mut(),
            ordinal,
            cache: HashMap::new(),
            resident: HashSet::new(),
            plans: HashMap::new(),
            helper_plans: HashMap::new(),
            decoder_layers: HashSet::new(),
            states: IndexMap::new(),
            checkpoints: Vec::new(),
            capture: None,
            checkpoint_states: Vec::new(),
            checkpoint_bytes: 0,
            prefill_capacity: 1024,
            slot_bytes: 0,
            slot_stage: 0,
            slot_mirror: true,
            slots_absent: false,
            slot_margin: 0,
            grouped_prompt: std::sync::atomic::AtomicBool::new(false),
            long_prefill: None,
            layer_prefill_pool: None,
            layer_rows: None,
            slot_size: 0,
            registered: Vec::new(),
            batch_capacity: 32,
            logical_capacity: 1024,
            output_capacity: 262144,
            keeps_mtp_rows: false,
            expert_parallel: false,
            parts: 1,
            part: 0,
            mtp_parts: false,
            pending_host: Vec::new(),
            deferred: None,
        }
    }

    pub fn handle(&self) -> *mut c_void {
        self.handle
    }

    /// Allocated bytes and the enforced budget, workspace included.
    pub fn memory(&self) -> Result<(u64, u64)> {
        let (mut used, mut budget) = (0, 0);
        // SAFETY: a live handle and two out-parameters.
        check(unsafe { ffi::sd_memory(self.handle, &mut used, &mut budget) })?;
        Ok((used, budget))
    }

    /// Requested bytes plus live allocator reserve for admission; raw memory telemetry is unchanged.
    fn budget_memory(&self) -> Result<(u64, u64)> {
        if !kv_cache_retention_requested() { return self.memory(); }
        let (mut used, mut budget) = (0, 0);
        // SAFETY: a live handle and two out-parameters; this reads native accounting only.
        check(unsafe { ffi::sd_memory_effective(self.handle, &mut used, &mut budget) })?;
        Ok((used, budget))
    }

    /// Requested and charged bytes in their native ownership domains; this does not synchronize the GPU.
    #[doc(hidden)]
    pub fn memory_accounting(&self) -> Result<MemoryAccounting> {
        let mut words = [0; 16];
        // SAFETY: a live handle and storage for the sixteen documented accounting words.
        check(unsafe { ffi::sd_expert_slots_accounting(self.handle, words.as_mut_ptr(), words.len() as u64) })?;
        let value = MemoryAccounting::from_words(words);
        value.effective_used()?;
        Ok(value)
    }

    /// Raise the budget to `budget` and place the expert slots again at what fits then, with the experts that use them most (as after a K/V
    /// growth, [`Backend::grow_kv`]): GPU memory that other programs freed since the start, under `auto`. The slots before and after; a device
    /// with no slots placed, or in a long prompt's prefill, only takes the budget.
    pub fn raise_budget(&mut self, budget: u64) -> Result<(u64, u64)> {
        let (before, (_, was)) = (self.hybrid_counts()?[3], self.memory()?);
        // SAFETY: a live handle and plain values (both here and below).
        check(unsafe { ffi::sd_set_budget(self.handle, budget) })?;
        if self.slot_stage > 0 && self.long_prefill.is_none() {
            // SAFETY: a live handle, between requests.
            check(unsafe { ffi::sd_expert_slots_release(self.handle) })?;
            if let Err(error) = self.slots_back() {
                // (the memory was taken again before the slots were: the pool goes back to the budget it had)
                check(unsafe { ffi::sd_set_budget(self.handle, was) })?;
                check(unsafe { ffi::sd_expert_slots_release(self.handle) })?;
                self.slots_back()?;
                return Err(error);
            }
        }
        Ok((before, self.hybrid_counts()?[3]))
    }

    /// Resize the expert pool between requests. A reduction releases its old arena before
    /// changing the budget, retaining the fixed state and the staging space a pass needs.
    /// A refused allocation leaves the smaller budget in force and the pool retryable.
    pub fn resize_budget(&mut self, budget: u64) -> Result<(u64, u64)> {
        let (used, previous) = self.budget_memory()?;
        if budget >= previous {
            return self.raise_budget(budget);
        }
        if self.long_prefill.is_some() {
            return Err("cannot lower the GPU budget during a prompt pass".into());
        }
        let before = self.hybrid_counts()?[3];
        if self.slot_stage == 0 {
            // SAFETY: a live handle; fixed allocations remain within the enforced budget.
            check(unsafe { ffi::sd_set_budget(self.handle, budget.max(used)) })?;
            return Ok((before, before));
        }
        // SAFETY: the caller holds the model between requests. Native release settles the
        // copies and clears every slot's table entry before freeing its arena.
        check(unsafe { ffi::sd_expert_slots_release(self.handle) })?;
        self.slots_absent = true;
        let fixed = self.budget_memory()?.0;
        let minimum = stage_only_minimum(fixed, self.slot_stage, self.slot_size, self.slot_margin,
                                         kv_cache_retention_requested());
        let smaller = budget.max(minimum).min(previous);
        // SAFETY: fixed allocations fit; the old arena has already been released.
        check(unsafe { ffi::sd_set_budget(self.handle, smaller) })?;
        self.slots_back()?;
        Ok((before, self.hybrid_counts()?[3]))
    }

    /// The device's free memory as the runtime reports it (the card's, other programs' included).
    pub fn free_bytes(&self) -> Result<u64> {
        straydog_gpu::device_info(self.ordinal).map(|(_, free, _)| free).map_err(|error| error.to_string())
    }

    /// Free memory, including a negative process-budget overrun where Windows reports one.
    pub fn headroom(&self) -> Result<(i64, bool)> {
        straydog_gpu::device_headroom(self.ordinal).map_err(|error| error.to_string())
    }

    /// Enable quality-only observers of FP16 casts once, before graphs are recorded.
    pub fn enable_gemm_checks(&self) -> Result<()> {
        // SAFETY: a live device; native allocation is tracked until this backend drops.
        check(unsafe { ffi::sd_gemm_check_start(self.handle) }).map(drop)
    }

    /// Read cast diagnostics: nonfinite F32/half inputs, overflow, underflow, nonfinite half
    /// weights, input/weight element counts, and maximum finite input magnitude as F32 bits.
    pub fn gemm_checks(&self) -> Result<[u64; 8]> {
        let mut counts = [0u64; 8];
        // SAFETY: a live enabled device and exactly eight output counters.
        check(unsafe { ffi::sd_gemm_check_read(self.handle, counts.as_mut_ptr(), counts.len() as u64) })?;
        Ok(counts)
    }

    pub fn configure_gemm(&self, minimum_batch: u64, half: bool) -> Result<()> {
        if !(2..=257).contains(&minimum_batch) {
            return Err("invalid Straydog GEMM configuration".into());
        }
        // SAFETY: a live handle.
        check(unsafe { ffi::sd_gemm_options(self.handle, minimum_batch, c_int::from(half)) })?;
        // (CUDA's FP16 GEMMs: a prompt batch's experts are the grouped FP16 and INT8 ones, whose workspace rows are MOE_GROUPED_ROW)
        self.grouped_prompt.store(cfg!(feature = "cuda") && half, std::sync::atomic::Ordering::Relaxed);
        Ok(())
    }

    /// Whether a prompt batch's experts are CUDA's grouped FP16 and INT8 ones ([`Backend::configure_gemm`]), which size its workspaces.
    fn grouped(&self) -> bool {
        self.grouped_prompt.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Whether a decode row's Q5_K and Q8_0 GEMVs and IQ2 experts' gate/up take the Q8 kernels: their
    /// input quantized per 32 values to INT8 with an F32 scale, the sums exact in INT32 (RDNA4 only;
    /// elsewhere a no-op).
    /// Keep the FP16 expansions of uploaded weights a prompt pass's GEMMs take, in `bytes` of VRAM
    /// (within the budget), for its next batches (see the C header). Once only.
    pub fn keep_expansions(&self, bytes: u64) -> Result<()> {
        // SAFETY: a live handle.
        check(unsafe { ffi::sd_expansions(self.handle, bytes) }).map(drop)
    }

    /// Keep the FP16 expansions of a prompt pass's weights in `ring` (a buffer of this device's), which its owner may lend out
    /// between the passes that expand once it has [`forget_expansions`](Self::forget_expansions)ed them.
    pub fn keep_expansions_in(&self, ring: &crate::ops::Buffer) -> Result<()> {
        // SAFETY: a live handle; the native side checks the range against this device's allocations.
        check(unsafe { ffi::sd_expansions_at(self.handle, ring.base(), ring.bytes) }).map(drop)
    }

    /// Forget every kept expansion (the ring's bytes are another's until a prompt pass expands into it again).
    pub fn forget_expansions(&self) -> Result<()> {
        // SAFETY: a live handle.
        check(unsafe { ffi::sd_expansions_forget(self.handle) }).map(drop)
    }

    pub fn configure_decode(&self, q8: bool) -> Result<()> {
        self.decode_options(q8, false)
    }

    /// [`configure_decode`](Self::configure_decode)'s Q8 kernels, and with `half` a decode or verify
    /// pass's index and attention scores through WMMA (FP16 operands, F32 sums; RDNA4 only).
    pub fn decode_options(&self, q8: bool, half: bool) -> Result<()> {
        // SAFETY: a live handle.
        check(unsafe { ffi::sd_decode_options(self.handle, c_int::from(q8) | c_int::from(half) << 1) }).map(drop)
    }

    /// With `chunked`, a prompt pass's DeltaNet layers scan in chunks of 16 tokens (the same recurrence, summed in another order, its
    /// products against the state in bf16 pieces; RDNA4 only, elsewhere a no-op), and with `hc_fused` its HyperConnections' up projection and
    /// finish run as one kernel (the projection's sums on the matrix cores in their own order, the rest the finish's arithmetic; RDNA4
    /// only). A read sets them before its batches and clears them after.
    pub fn prompt_scan(&self, chunked: bool, hc_fused: bool) -> Result<()> {
        // SAFETY: a live handle.
        check(unsafe { ffi::sd_prompt_options(self.handle, c_int::from(chunked) | c_int::from(hc_fused) << 1) }).map(drop)
    }

    /// A decode row's Q4_K, Q5_K, Q6_K, IQ4_XS and Q8_0 GEMVs on the Q8 kernels (INT8 activations, a scale per 32 values),
    /// a list mixing them with BF16 rows in one launch (RDNA4; Qwen3.8's projections). Replaces the other decode options.
    pub fn wide_q8_decode(&self) -> Result<()> {
        // SAFETY: a live handle.
        check(unsafe { ffi::sd_decode_options(self.handle, 4) }).map(drop)
    }

    /// Upload an operand once; later uses of its key reuse the device copy. While uploads are
    /// deferred, mapped bytes are only allocated for (see [`Backend::defer_uploads`]).
    pub fn prepare(&mut self, operand: &Operand) -> Result<Entry> {
        if let Some(entry) = self.cache.get(&operand.key) {
            if (entry.rows, entry.cols) != (operand.rows, operand.cols) {
                return Err("cached Straydog matrix shape mismatch".into());
            }
            return Ok(*entry);
        }
        let size = formats::matrix_bytes(operand.kind, operand.rows as usize, operand.cols as usize)
            .ok_or("unsupported Straydog GPU weight format")?;
        if let Data::Gather(pieces) = &operand.data {
            return self.prepare_gather(operand, pieces, size);
        }
        if let Data::QuantizeGather(pieces, kind) = &operand.data {
            if self.deferred.is_some() {
                // (one piece, quantized from its verified bytes as Data::Quantize's are: crate::load)
                let [piece] = &pieces[..] else { return Err(format!("Straydog part pieces do not fill {}", operand.key)) };
                if piece.at != 0 {
                    return Err(format!("Straydog part pieces do not fill {}", operand.key));
                }
                let (used, budget) = self.budget_memory()?;
                if used + size as u64 > budget {
                    return Err(format!("{} cannot fit in the Straydog VRAM budget", operand.key));
                }
                // SAFETY: a plain size; the bytes arrive through `write`.
                let device = pointer(unsafe { ffi::sd_allocate(self.handle, size as u64) })?;
                let pending = Pending { pointer: device, source: piece.source.as_ptr(), bytes: piece.source.len(), decode: Some(*kind),
                                        quantize: true, narrow: false, offset: 0, columns: piece.columns };
                self.deferred.as_mut().ok_or("Straydog uploads are not deferred")?.push(pending);
                let entry = Entry { pointer: device, kind: operand.kind as c_int, rows: operand.rows, cols: operand.cols };
                self.cache.insert(operand.key.clone(), entry);
                return Ok(entry);
            }
            // (gathered in the source kind and quantized on the host as Data::Quantize is, then uploaded at once)
            let source = formats::matrix_bytes(*kind, operand.rows as usize, operand.cols as usize)
                .ok_or("unsupported Straydog GPU weight format")?;
            let mut bytes = vec![0u8; source];
            for piece in pieces {
                match piece.columns {
                    None => bytes[piece.at as usize..piece.at as usize + piece.source.len()].copy_from_slice(piece.source),
                    Some(columns) => columns.gather(piece.source, &mut bytes[piece.at as usize..]),
                }
            }
            let quantized = formats::quantize_q8_0(&decode_vector(&bytes, *kind, (operand.rows * operand.cols) as usize, &operand.key)?);
            if quantized.len() != size {
                return Err(format!("Straydog GPU weight size mismatch: {}", operand.key));
            }
            let (used, budget) = self.budget_memory()?;
            if used + size as u64 > budget {
                return Err(format!("{} cannot fit in the Straydog VRAM budget", operand.key));
            }
            // SAFETY: the bytes are valid for their length; the library copies them.
            let device = pointer(unsafe { ffi::sd_upload(self.handle, quantized.as_ptr().cast(), quantized.len() as u64) })?;
            let entry = Entry { pointer: device, kind: operand.kind as c_int, rows: operand.rows, cols: operand.cols };
            self.cache.insert(operand.key.clone(), entry);
            return Ok(entry);
        }
        let (decoded, quantized, narrowed);
        let (data, decode): (&[u8], Option<u32>) = match &operand.data {
            Data::Bytes(bytes) => (bytes, None),
            Data::Gather(_) | Data::QuantizeGather(..) => unreachable!(),
            Data::Decode(bytes, kind) | Data::Quantize(bytes, kind) if self.deferred.is_some() => (bytes, Some(*kind)),
            Data::Narrow(bytes) if self.deferred.is_some() => (bytes, Some(0)),
            Data::Narrow(bytes) => {
                narrowed = narrow_bf16(bytes, &operand.key)?;
                (&narrowed[..], None)
            }
            Data::Decode(bytes, kind) => {
                decoded = decode_vector(bytes, *kind, size / 4, &operand.key)?;
                (float_bytes(&decoded), None)
            }
            Data::Quantize(bytes, kind) => {
                quantized = formats::quantize_q8_0(&decode_vector(bytes, *kind, (operand.rows * operand.cols) as usize, &operand.key)?);
                (&quantized[..], None)
            }
            Data::Described => return Err("Straydog operand has no data".into()),
        };
        if decode.is_none() && data.len() != size {
            return Err(format!("Straydog GPU weight size mismatch: {}", operand.key));
        }
        let (used, budget) = self.budget_memory()?;
        if used + size as u64 > budget {
            return Err(format!("{} cannot fit in the Straydog VRAM budget", operand.key));
        }
        let device = match (&mut self.deferred, &operand.data) {
            (Some(pending), Data::Bytes(_) | Data::Decode(..) | Data::Quantize(..) | Data::Narrow(_)) => {
                // SAFETY: a plain size; the bytes arrive through `fill` or `write`.
                let device = pointer(unsafe { ffi::sd_allocate(self.handle, size as u64) })?;
                let (quantize, narrow) = (matches!(operand.data, Data::Quantize(..)), matches!(operand.data, Data::Narrow(_)));
                pending.push(Pending { pointer: device, source: data.as_ptr(), bytes: data.len(), decode, quantize, narrow, offset: 0,
                                       columns: None });
                device
            }
            // SAFETY: the bytes are valid for their length; the library copies them.
            _ => pointer(unsafe { ffi::sd_upload(self.handle, data.as_ptr().cast(), data.len() as u64) })?,
        };
        let entry = Entry { pointer: device, kind: operand.kind as c_int, rows: operand.rows, cols: operand.cols };
        self.cache.insert(operand.key.clone(), entry);
        Ok(entry)
    }

    /// A part's upload (Data::Gather): its pieces pending, or gathered and uploaded at once.
    fn prepare_gather(&mut self, operand: &Operand, pieces: &[Piece], size: usize) -> Result<Entry> {
        let placed: u64 = pieces.iter().map(|piece| match piece.columns {
            None => piece.source.len() as u64,
            Some(columns) => piece.source.len() as u64 / columns.pitch * columns.width,
        }).sum();
        let fits = pieces.iter().all(|piece| match piece.columns {
            None => piece.at + piece.source.len() as u64 <= size as u64,
            Some(c) => c.first + c.width <= c.pitch && (piece.source.len() as u64).is_multiple_of(c.pitch) && c.width <= c.to_pitch
                       && piece.at + (piece.source.len() as u64 / c.pitch - 1) * c.to_pitch + c.width <= size as u64,
        });
        if placed != size as u64 || !fits {
            return Err(format!("Straydog part pieces do not fill {}", operand.key));
        }
        let (used, budget) = self.budget_memory()?;
        if used + size as u64 > budget {
            return Err(format!("{} cannot fit in the Straydog VRAM budget", operand.key));
        }
        let device = if let Some(pending) = &mut self.deferred {
            // SAFETY: a plain size; the pieces arrive through `fill`.
            let device = pointer(unsafe { ffi::sd_allocate(self.handle, size as u64) })?;
            for piece in pieces {
                pending.push(Pending { pointer: device, source: piece.source.as_ptr(), bytes: piece.source.len(), decode: None,
                                       quantize: false, narrow: false, offset: piece.at, columns: piece.columns });
            }
            device
        } else {
            let mut bytes = vec![0u8; size];
            for piece in pieces {
                match piece.columns {
                    None => bytes[piece.at as usize..piece.at as usize + piece.source.len()].copy_from_slice(piece.source),
                    Some(columns) => columns.gather(piece.source, &mut bytes[piece.at as usize..]),
                }
            }
            // SAFETY: the bytes are valid for their length; the library copies them.
            pointer(unsafe { ffi::sd_upload(self.handle, bytes.as_ptr().cast(), bytes.len() as u64) })?
        };
        let entry = Entry { pointer: device, kind: operand.kind as c_int, rows: operand.rows, cols: operand.cols };
        self.cache.insert(operand.key.clone(), entry);
        Ok(entry)
    }

    /// Allocate mapped weights instead of uploading them, until [`Backend::take_pending`]:
    /// placement then runs before the weights are read, and reading fills the allocations.
    pub fn defer_uploads(&mut self) {
        self.deferred.get_or_insert_with(Vec::new);
    }

    /// The uploads allocated since [`Backend::defer_uploads`]; later uploads copy at once.
    pub fn take_pending(&mut self) -> Vec<Pending> {
        self.deferred.take().unwrap_or_default()
    }

    /// Finalize resident expert layouts after the verified load filled every weight allocation.
    pub fn experts_finalize(&mut self) -> Result<()> {
        // SAFETY: the caller owns this backend between placement and its first inference;
        // deferred fillers have returned, and the native boundary checks stream completion.
        check(unsafe { ffi::sd_experts_finalize(self.handle) }).map(drop)
    }

    /// A filler for one thread's copies into pending uploads.
    pub fn filler(&self) -> Result<Filler<'_>> {
        // SAFETY: a live handle.
        let handle = pointer(unsafe { ffi::sd_filler_create(self.handle) })?;
        Ok(Filler { handle, device: std::marker::PhantomData })
    }

    /// Fill a whole pending upload from caller memory, waiting for it.
    pub fn write(&mut self, upload: &Pending, data: &[u8]) -> Result<()> {
        // SAFETY: the library checks the allocation and its size; the bytes are valid.
        check(unsafe { ffi::sd_write(self.handle, upload.pointer, data.as_ptr().cast(), data.len() as u64) }).map(drop)
    }

    /// Prepare operands and pin them for the life of the placement.
    fn operands(&mut self, operands: &[Operand]) -> Result<(Vec<*mut c_void>, Vec<c_int>)> {
        let mut pointers = Vec::with_capacity(operands.len());
        let mut kinds = Vec::with_capacity(operands.len());
        for operand in operands {
            let entry = self.prepare(operand)?;
            self.resident.insert(operand.key.clone());
            pointers.push(entry.pointer);
            kinds.push(entry.kind);
        }
        Ok((pointers, kinds))
    }

    pub fn pin(&mut self, operands: &[Operand]) -> Result<()> {
        self.operands(operands).map(drop)
    }

    /// A sequence-state allocation, zeroed; in mapped page-locked host memory when `host`.
    fn state(&mut self, key: &str, rows: u64, cols: u64, host: bool) -> Result<Entry> {
        if let Some(entry) = self.states.get(key) {
            if (entry.rows, entry.cols) != (rows, cols) {
                return Err("Straydog state geometry changed".into());
            }
            return Ok(*entry);
        }
        let entry = if host {
            // SAFETY: a live handle; outside the VRAM budget.
            let device = pointer(unsafe { ffi::sd_host_state(self.handle, rows * cols * 4) })?;
            Entry { pointer: device, kind: 0, rows, cols }
        } else {
            let (used, budget) = self.budget_memory()?;
            if used + rows * cols * 4 > budget {
                return Err(format!("{key} cannot fit in the Straydog VRAM budget"));
            }
            // SAFETY: a plain size; the allocation is zeroed on the device, not uploaded.
            let device = pointer(unsafe { ffi::sd_allocate(self.handle, rows * cols * 4) })?;
            // SAFETY: an allocation of this device.
            check(unsafe { ffi::sd_zero(self.handle, device) })?;
            let entry = Entry { pointer: device, kind: 0, rows, cols };
            self.cache.insert(key.to_string(), entry);
            entry
        };
        self.states.insert(key.to_string(), entry);
        Ok(entry)
    }

    fn state_entry(&self, key: &str) -> Result<Entry> {
        self.states.get(key).copied().ok_or_else(|| format!("Straydog state missing: {key}"))
    }

    pub fn host_state_supported(&self) -> Result<bool> {
        // SAFETY: a live handle.
        check(unsafe { ffi::sd_host_state_supported(self.handle) }).map(|value| value != 0)
    }

    pub fn hybrid_supported(&self) -> Result<bool> {
        // SAFETY: a live handle.
        check(unsafe { ffi::sd_hybrid_supported(self.handle) }).map(|value| value != 0)
    }

    /// (key, rows, cols, in host memory) for every sequence state of a placement.
    fn state_plan(&self, context: u64, layers: &[usize], prefill: u64, host_attention: bool)
                  -> Result<Vec<(String, u64, u64, bool)>> {
        let mut plan = Vec::new();
        if self.batch_capacity == 256 {
            plan.push(("@moe:workspace".into(), moe_workspace_floats(context.min(prefill), self.parts == 2), 1, false));
            if self.expert_parallel && self.parts == 1 {
                // Help for batches up to 2048 rows at once, longer ones in pieces (layers in parts have no helper).
                plan.push(("@moe:helper".into(), context.min(prefill).min(HELP_ROWS) * MOE_ROW + 65536, 1, false));
            }
            plan.push(("@scratch:qsa".into(), 256 * (context / 4 + 1), 1, false));
        }
        for &layer in layers {
            if layer == 1 && self.output_capacity >= 256 * 33280 {
                plan.push(("@ple:blk.1.".into(), 10, WIDTH as u64, false));
            }
            // (a part's: its heads' recurrence and convolution, its K/V head's planes)
            let parts = if layer < 48 || self.mtp_parts { self.parts } else { 1 };
            if layer % 4 != 3 && layer < 48 {
                plan.push((format!("@delta:blk.{layer}."), 48 * 128 / parts, 128, false));
                if self.batch_capacity == 256 {
                    plan.push((format!("@conv:blk.{layer}."), 4, WIDTH as u64 / parts, false));
                }
            } else {
                plan.push((format!("@qsa:blk.{layer}."), context * 4 / parts, kv_row_floats(), host_attention));
                plan.push((format!("@indexer:blk.{layer}."), (context / 4 + 1) * 128 + INDEX_HISTORY, 1, false));
            }
        }
        // (the MTP layer's device: with the layers in parts it runs the first layer too)
        if self.keeps_mtp_rows && self.batch_capacity == 256 && layers.contains(&48) && (self.parts == 2 || !layers.contains(&0)) {
            // A batch's rows after the row before it, and the embeddings of the tokens they pair with.
            plan.push(("@mtp:rows".into(), context.min(prefill) + 1, WIDTH as u64, false));
            plan.push(("@mtp:embeddings".into(), context.min(prefill), HIDDEN as u64, false));
        }
        if host_attention && self.batch_capacity == 256 {
            // A 64th of the budget: one layer's rows in prefill, per-layer prefix mirrors in decode (grown into the VRAM the placement
            // leaves: Backend::grow_kv_stage). The slots earn more: IQ2_XS on an R9700, a 16th against a 64th, palindromes: --vram 5 52.2 ->
            // 54.6 tok/s, 8 68.9 -> 69.8; a 20K prompt's first token unchanged, its decode unchanged at 5 and 2% slower at 8.
            let rows = context.min(self.memory()?.1 / 64 / 4096);
            if rows >= 256 {
                plan.push(("@kv:stage".into(), rows * 4, 256, false));
            }
        }
        Ok(plan)
    }

    /// Allocate and zero all sequence state of the given layers before advertising capacity.
    /// Host states (K/V in page-locked memory) are only planned: [`Backend::prefetch_host_states`]
    /// starts them on a thread of their own and [`Backend::finish_model_state`] takes them, so
    /// page-locking them overlaps reading the weights.
    pub fn reserve_model_state(&mut self, context: u64, layers: &[usize], prefill: u64, host_attention: bool)
                               -> Result<()> {
        self.prefill_capacity = context.min(prefill);
        for (key, rows, cols, host) in self.state_plan(context, layers, prefill, host_attention)? {
            if host && !self.states.contains_key(&key) {
                self.pending_host.push((key, rows, cols));
            } else {
                self.state(&key, rows, cols, host)?;
            }
        }
        if self.pending_host.is_empty() {
            self.register_kv_stage()?;
        }
        Ok(())
    }

    /// Start page-locking the planned host states. Their thread slows this device's other
    /// calls (some 5 s for 13 GB of K/V), so it starts once placement is done.
    pub fn prefetch_host_states(&self) -> Result<()> {
        let sizes: Vec<u64> = self.pending_host.iter().map(|(_, rows, cols)| rows * cols * 4).collect();
        if !sizes.is_empty() {
            // SAFETY: a live handle; `sizes` outlives the call (the thread copies it).
            check(unsafe { ffi::sd_host_states_prefetch(self.handle, sizes.as_ptr(), sizes.len() as u64) })?;
        }
        Ok(())
    }

    /// Start page-locking the row stagings of batches of `rows` rows (the MTP layer's, the first layer's and the PLE layer's, two buffers each of `rows`
    /// rows of [`STAGED_ROW_FLOATS`] floats) on a thread of their own, for the first batch that stages rows to take: the first read of batches that wide
    /// would otherwise pin them as its batches ask for them.
    pub fn prefetch_row_staging(&self, rows: u64) -> Result<()> {
        // SAFETY: a live handle; the thread keeps only the size.
        check(unsafe { ffi::sd_row_staging_prefetch(self.handle, rows * STAGED_ROW_FLOATS) }).map(drop)
    }

    /// The MTP layer's K/V and indexer, planned before the placement dropped the drafter: no plan
    /// reads them, and the sequence's copies and a growing K/V would go on carrying them.
    pub fn drop_mtp_layer_state(&mut self) -> Result<()> {
        self.pending_host.retain(|(key, ..)| key != "@qsa:blk.48.");
        for key in ["@qsa:blk.48.", "@indexer:blk.48."] {
            if let Some(entry) = self.states.shift_remove(key) {
                self.cache.remove(key);
                // SAFETY: an allocation of this device that nothing has been given yet.
                check(unsafe { ffi::sd_release(self.handle, entry.pointer) })?;
            }
        }
        Ok(())
    }

    /// Plan the K/V for `capacity` positions of the context reserved (its indexers keep their whole allocation): the host K/V of a layer that is
    /// not placed yet, and the VRAM K/V of a layer that was, which is allocated again at that size ([`Backend::grow_kv`] adds the rest as a
    /// sequence reaches it, and the expert slots, made after this, take the VRAM the context's rest would have held).
    pub fn start_kv(&mut self, capacity: u64) -> Result<()> {
        for (_, rows, _) in &mut self.pending_host {
            *rows = capacity * 4;
        }
        // The indexers start at that size too: on a small budget what they would hold for the whole context is a third of the slots.
        let resized: Vec<(String, *mut std::ffi::c_void)> = self.states.iter()
            // (a K/V state is in VRAM if the cache has it: a host state is planned in `pending_host` and never cached)
            .filter(|(key, _)| key.starts_with("@indexer:") || (key.starts_with("@qsa:") && self.cache.contains_key(key.as_str())) || *key == "@scratch:qsa")
            .map(|(key, entry)| (key.clone(), entry.pointer))
            .collect();
        for (key, pointer) in resized {
            // (in its place: a sequence's parts are read and restored in this order)
            let at = self.states.get_index_of(&key).ok_or("no such Straydog state")?;
            self.states.shift_remove(&key);
            self.cache.remove(&key);
            // SAFETY: an allocation of this device; no plan holds it yet.
            check(unsafe { ffi::sd_release(self.handle, pointer) })?;
            let (rows, cols) = if key == "@scratch:qsa" {
                (256 * (capacity / 4 + 1), 1)
            } else if key.starts_with("@qsa:") {
                // (a layer in VRAM: whole layers only, four planes; a part's two are for fully resident layers, which never start small)
                (capacity * 4, kv_row_floats())
            } else {
                ((capacity / 4 + 1) * 128 + INDEX_HISTORY, 1)
            };
            self.state(&key, rows, cols, false)?;
            self.states.move_index(self.states.len() - 1, at);
        }
        Ok(())
    }

    /// Every layer's K/V to `capacity` positions, a sequence's `valid` kept (see `sd_kv_grow`), where the K/V is: in host memory or in VRAM. The
    /// slots give up the VRAM and take what is left after, so a K/V in VRAM takes its bytes from them for good, a host K/V's longer indexers only.
    pub fn grow_kv(&mut self, capacity: u64, valid: u64) -> Result<()> {
        if kv_cache_retention_requested() && self.slot_stage > 0 && self.long_prefill.is_none() {
            let layers: Vec<u64> = self.states.keys()
                .filter_map(|key| key.strip_prefix("@qsa:blk.")?.strip_suffix('.')?.parse().ok())
                .collect();
            let mut retained = 0;
            // SAFETY: the live device is exclusive; layer IDs have the same order as grow_kv_layers, and all pointers outlive the call.
            check(unsafe {
                ffi::sd_expert_slots_retain_prepare(self.handle, layers.as_ptr(), layers.len() as u64,
                    capacity, self.slot_margin, &mut retained)
            })?;
            if retained != 0 {
                crate::host::commit_note("K/V retained growth");
                match self.grow_kv_layers(capacity, valid) {
                    Ok(()) => {
                        // SAFETY: prepare left an active transaction and every requested layer has now grown.
                        check(unsafe { ffi::sd_expert_slots_retain_finish(self.handle, &mut retained) })?;
                        if retained != 0 { return Ok(()); }
                        // An allocation-only refusal: K/V is already grown, so rebuild only the expert pool.
                        // SAFETY: the live device is exclusive; release owns the remaining transaction allocations.
                        check(unsafe { ffi::sd_expert_slots_release(self.handle) })?;
                        return self.restore_after_kv_growth();
                    }
                    Err(error) => {
                        // Save the original error before another FFI call changes the thread's error text. Only the native allocator's
                        // explicit budget/OOM classification permits another device allocation attempt.
                        // SAFETY: the transaction is still active on this live device.
                        let no_vram = check(unsafe { ffi::sd_expert_slots_retain_oom(self.handle) })? != 0;
                        // SAFETY: between passes, after prepare quiesced the device; releases the whole remaining pool and transaction.
                        check(unsafe { ffi::sd_expert_slots_release(self.handle) })?;
                        self.slots_absent = true;
                        if no_vram {
                            let grown = self.grow_kv_layers(capacity, valid);
                            if let Err(error) = &grown {
                                // SAFETY: the live device retains the last growth's explicit OOM classification after pool release too.
                                let refused = check(unsafe { ffi::sd_expert_slots_retain_oom(self.handle) })? != 0;
                                if !refused && !error.ends_with(crate::model::KV_NO_MEMORY) { return grown; }
                            }
                            self.restore_after_kv_growth()?;
                            return grown;
                        }
                        if error.ends_with(crate::model::KV_NO_MEMORY) {
                            // Host-memory refusal retains the existing give-back/retry contract.
                            self.restore_after_kv_growth()?;
                        }
                        return Err(error);
                    }
                }
            }
        }
        // The slots give up their VRAM for the longer indexers and take what is left, whether every layer grew or memory ran out.
        crate::host::commit_note("K/V growth");
        // SAFETY: a live handle, between requests.
        check(unsafe { ffi::sd_expert_slots_release(self.handle) })?;
        crate::host::commit_note("slots released");
        let grown = self.grow_kv_layers(capacity, valid);
        crate::host::commit_note("K/V grown");
        if kv_cache_retention_requested() {
            if let Err(error) = &grown {
                // A declined retain plan still uses strict allocation errors throughout the legacy fallback.
                // SAFETY: a live handle, whose most recent growth owns the classification flag.
                let refused = check(unsafe { ffi::sd_expert_slots_retain_oom(self.handle) })? != 0;
                if !refused && !error.ends_with(crate::model::KV_NO_MEMORY) {
                    self.slots_absent = self.slot_stage > 0;
                    return grown;
                }
            }
        }
        self.restore_after_kv_growth()?;
        grown
    }

    fn restore_after_kv_growth(&mut self) -> Result<()> {
        if self.slot_stage > 0 {
            let cache = if self.long_prefill.is_some() { 0 } else { self.slots_that_fit(self.slot_stage, self.slot_margin, self.slot_size)? };
            self.restore_slots(cache)?;
            self.rebalance(0)?;
        }
        Ok(())
    }

    fn grow_kv_layers(&mut self, capacity: u64, valid: u64) -> Result<()> {
        let layers: Vec<(String, u64)> = self.states.keys()
            .filter_map(|key| Some((key.clone(), key.strip_prefix("@qsa:blk.")?.strip_suffix('.')?.parse().ok()?)))
            .collect();
        for (key, layer) in layers {
            // (a layer an earlier attempt grew before another's memory ran out)
            if self.states.get(&key).is_some_and(|entry| entry.rows >= capacity * 4) {
                continue;
            }
            let (mut state, mut index_state) = (std::ptr::null_mut(), std::ptr::null_mut());
            // SAFETY: a live handle and out-parameters; the layer's states are the native side's.
            check(unsafe { ffi::sd_kv_grow(self.handle, layer, capacity, valid, &mut state, &mut index_state) })?;
            let entry = self.states.get_mut(&key).ok_or("no such Straydog state")?;
            (entry.pointer, entry.rows) = (state, capacity * 4);
            // (a K/V in VRAM is cached like the indexer: a host K/V is not)
            if let Some(cached) = self.cache.get_mut(&key) {
                (cached.pointer, cached.rows) = (state, capacity * 4);
            }
            let index = key.replace("@qsa:", "@indexer:");
            let rows = (capacity / 4 + 1) * 128 + INDEX_HISTORY;
            let entry = self.states.get_mut(&index).ok_or("no such Straydog state")?;
            (entry.pointer, entry.rows) = (index_state, rows);
            if let Some(cached) = self.cache.get_mut(&index) {
                (cached.pointer, cached.rows) = (index_state, rows);
            }
        }
        let mut scratch = std::ptr::null_mut();
        // SAFETY: a live handle and an out-parameter.
        check(unsafe { ffi::sd_kv_scratch(self.handle, &mut scratch) })?;
        if !scratch.is_null() {
            let rows = 256 * (capacity / 4 + 1);
            let entry = self.states.get_mut("@scratch:qsa").ok_or("no such Straydog state")?;
            (entry.pointer, entry.rows) = (scratch, rows);
            if let Some(cached) = self.cache.get_mut("@scratch:qsa") {
                (cached.pointer, cached.rows) = (scratch, rows);
            }
        }
        Ok(())
    }

    /// Predict the ordinary single-device batch after lending the cache, without reallocating or changing a decoder plan.
    pub(crate) fn ordinary_prefill_rows(&self, batch: u64) -> Result<u64> {
        if self.slot_stage == 0 || self.parts != 1 || self.long_prefill.is_some() || batch >= LONG_PREFILL_ROWS {
            return Ok(batch.max(self.prefill_capacity));
        }
        let mut arena = 0;
        // SAFETY: a live device and a valid out-parameter; this only reads its current allocation accounting.
        check(unsafe { ffi::sd_hybrid_cache_bytes(self.handle, &mut arena) })?;
        let (used, budget) = self.budget_memory()?;
        // Replacing the pool releases its reserve too, while K/V and CPU-partial owners remain.
        let lent = if kv_cache_retention_requested() {
            let accounting = self.memory_accounting()?;
            after_lending_pool(used, accounting.pool_requested, accounting.pool_reserve, self.slot_stage * self.slot_size, 2 << 20)?
        } else { used.saturating_sub(arena) };
        let free = budget.saturating_sub(lent.saturating_add(self.slot_margin))
            .saturating_add(prefill_workspace_bytes(self.prefill_capacity, self.grouped()));
        Ok(batch.max(widened_prefill_rows(self.prefill_capacity, free, self.grouped())))
    }

    /// A long prompt borrows the expert cache's VRAM to widen its batches. On multiple devices it
    /// fills the cache again with what fits beside the wider workspaces; one device uses only
    /// the staging pool until [`Backend::end_long_prefill`] restores its original cache.
    pub fn begin_long_prefill(&mut self, keep_cache: bool) -> Result<u64> {
        if self.slot_stage == 0 || self.parts != 1 || self.long_prefill.is_some() || (keep_cache && self.prefill_capacity >= LONG_PREFILL_ROWS) {
            return Ok(self.prefill_capacity);
        }
        // SAFETY: a live handle, between batches.
        check(unsafe { ffi::sd_expert_slots_release(self.handle) })?;
        self.long_prefill = Some(self.prefill_capacity);
        self.restore_slots(0)?;
        let (used, budget) = self.budget_memory()?;
        let free = budget.saturating_sub(used + self.slot_margin) + prefill_workspace_bytes(self.prefill_capacity, self.grouped());
        let capacity = widened_prefill_rows(self.prefill_capacity, free, self.grouped());
        if capacity > self.prefill_capacity { self.prefill_buffers(capacity)?; }
        if keep_cache {
            // The stage-only pool made room for the workspaces. Put the remaining expert cache
            // back for this device's layers, instead of streaming every route from host memory.
            check(unsafe { ffi::sd_expert_slots_release(self.handle) })?;
            self.slots_back()?;
            if self.long_prefill == Some(self.prefill_capacity) {
                self.long_prefill = None;
            }
        }
        Ok(self.prefill_capacity)
    }

    /// Room in the budget for `bytes` more, for a while (the vision encoder's, between requests): where what is free is short, the
    /// expert pool is let go as a long prompt lets it go, and [`Backend::room_back`] puts it back. Whether it was let go; Err where
    /// even so there would be no room (nothing is let go then).
    pub fn make_room(&mut self, bytes: u64) -> Result<bool> {
        let (used, budget) = self.budget_memory()?;
        if used.saturating_add(self.slot_margin).saturating_add(bytes) <= budget {
            return Ok(false);
        }
        if self.slot_stage == 0 || self.parts != 1 || self.long_prefill.is_some() {
            return Err(format!("no room for {} MB more in this device's budget", bytes >> 20));
        }
        // SAFETY: a live handle, between requests.
        check(unsafe { ffi::sd_expert_slots_release(self.handle) })?;
        self.restore_slots(0)?;
        let (used, budget) = self.budget_memory()?;
        if used.saturating_add(self.slot_margin).saturating_add(bytes) > budget {
            self.room_back(true)?;
            return Err(format!("no room for {} MB more in this device's budget, even with its expert pool let go", bytes >> 20));
        }
        Ok(true)
    }

    /// The expert pool [`Backend::make_room`] let go, back (when it did), with the experts that use it most.
    pub fn room_back(&mut self, let_go: bool) -> Result<()> {
        if !let_go {
            return Ok(());
        }
        // SAFETY: a live handle, between requests.
        check(unsafe { ffi::sd_expert_slots_release(self.handle) })?;
        self.slots_back()
    }

    /// Lend the vocabulary projection, whose authenticated host copy the model keeps. No decoder plan owns it.
    pub fn lend_prefill_head(&mut self) -> Result<()> {
        let key = "output.weight:None";
        if let Some(entry) = self.cache.get(key).copied() {
            // SAFETY: an owned allocation; native code refuses resident/decoder dependencies and drops dependent graphs.
            check(unsafe { ffi::sd_release(self.handle, entry.pointer) })?;
            self.cache.remove(key);
            self.resident.remove(key);
        }
        Ok(())
    }

    /// The widest layer-order batch whose workspaces fit beside a bank pool of `bank_bytes` in `free` bytes.
    fn layer_prefill_capacity(&self, bank_bytes: u64, free: u64) -> Option<u64> {
        LAYER_CAPACITIES.into_iter().find(|rows| bank_bytes + prefill_workspace_bytes(*rows, self.grouped()) + self.slot_margin + 3 * ALLOCATION_TAIL <= free)
    }

    /// The batch a layer-order pass of `rows` hidden rows takes beside `bank_bytes` of banks in `free` bytes, `capacity` where nothing asks
    /// otherwise: where its rows do not fit whole beside it (or are not to be held, `held` false) and are to move between the host and VRAM beside the compute (`ring`), the largest
    /// batch of at least [`RING_LEAST_ROWS`] that leaves the rows' ring its room ([`rows_ring_shape`]), else `capacity`. On an RTX 5070 Ti PC
    /// at --vram 5.5 a 35,910-token prompt's 512-row batches left 0.07 GiB beside them, the slots' margin and 11 MB: the ring of two 512-row
    /// slots (40 MiB) was refused and the rows went up and down apart from the compute, 3.9-4.0 s and 4.5-4.8 s of a 31.3-31.9 s prefill; at
    /// 256 rows the ring fit, the copies ran beside the compute (no wait) and the prefill took 28.6-28.7 s.
    fn layer_ring_capacity(&self, bank_bytes: u64, free: u64, capacity: u64, rows: u64, ring: bool, held: bool) -> u64 {
        ring_capacity(bank_bytes, free, self.slot_margin, capacity, rows, ring, held, self.grouped())
    }

    /// Predict [`Backend::begin_layer_prefill`]'s rows after [`Backend::lend_prefill_head`], without allocating or changing anything: what it
    /// frees first (the expert cache's arena, the staging slots unless `staging`, the lent head and the current workspaces) and sizes the
    /// bank and the rows into. 0 where it would refuse.
    pub(crate) fn layer_prefill_rows(&self, bank_bytes: u64, staging: bool) -> Result<u64> {
        if self.slot_stage == 0 || !self.slot_mirror || self.parts != 1 || self.long_prefill.is_some() || bank_bytes == 0 {
            return Ok(0);
        }
        let mut arena = 0;
        // SAFETY: a live device and a valid out-parameter; this only reads its current allocation accounting.
        check(unsafe { ffi::sd_hybrid_cache_bytes(self.handle, &mut arena) })?;
        let mut head = 0;
        if let Some(entry) = self.cache.get("output.weight:None") {
            // SAFETY: a live device, one of its allocations and a valid out-parameter; read only.
            check(unsafe { ffi::sd_allocation_bytes(self.handle, entry.pointer, &mut head) })?;
        }
        let stage = if staging || self.slots_absent { 0 } else { self.slot_stage * self.slot_size };
        let (used, budget) = self.budget_memory()?;
        let lent = if kv_cache_retention_requested() {
            let accounting = self.memory_accounting()?;
            let (stage_requested, stage_reserve) = if staging { (self.slot_stage * self.slot_size, 2 << 20) } else { (0, 0) };
            after_lending_pool(used, accounting.pool_requested, accounting.pool_reserve, stage_requested, stage_reserve)?.saturating_sub(head)
        } else { used.saturating_sub(arena).saturating_sub(stage).saturating_sub(head) };
        let free = budget.saturating_sub(lent) + prefill_workspace_bytes(self.prefill_capacity, self.grouped());
        Ok(self.layer_prefill_capacity(bank_bytes, free).unwrap_or(0))
    }

    /// Borrow cache VRAM and a layer bank pool. The caller restores the head before end_long_prefill restores the cache.
    /// A refused allocation returns None without advancing any model state; the same cleanup is still required.
    /// Without `staging` the staging slots' VRAM goes to the rows as well: layer order loads its banks through the host mirror and
    /// streams no expert, so only an ordinary pass in it (a segment under [`crate::model`]'s minimum) needs them.
    /// `most`: the widest batch to take (u64::MAX: as wide as fits).
    pub fn begin_layer_prefill(&mut self, bank_bytes: u64, staging: bool, rows: u64, ring: bool, held: bool, most: u64) -> Result<Option<u64>> {
        if self.slot_stage == 0 || !self.slot_mirror || self.parts != 1 || self.long_prefill.is_some() || bank_bytes == 0 {
            return Ok(None);
        }
        self.long_prefill = Some(self.prefill_capacity);
        // SAFETY: between passes, no decoder work in flight.
        check(unsafe { ffi::sd_expert_slots_release(self.handle) })?;
        // (the restore also drops the captured graphs that held the pool's addresses)
        self.restore_slots(0)?;
        if !staging {
            // SAFETY: as above; end_long_prefill puts the whole pool back.
            check(unsafe { ffi::sd_expert_slots_release(self.handle) })?;
        }
        self.prefill_buffers(2)?;
        let (used, budget) = self.budget_memory()?;
        let free = budget.saturating_sub(used) + prefill_workspace_bytes(self.prefill_capacity, self.grouped());
        let Some(capacity) = self.layer_prefill_capacity(bank_bytes, free) else { return Ok(None) };
        let capacity = capacity.min(most);
        // (the rows' ring kept its room where the rows go to the host: layer_ring_capacity)
        let widest = capacity;
        let capacity = self.layer_ring_capacity(bank_bytes, free, capacity, rows, ring, held);
        let ring_bytes = if capacity < widest { let (slot, slots) = rows_ring_shape(rows, capacity); slot * slots * WIDTH as u64 * 4 + 2 * ALLOCATION_TAIL } else { 0 };
        // (a pool of two banks where it leaves the rows as many: the next layer's bank loads while this one computes, where one bank had the
        // host wait for each layer's compute before the next layer's gather and copies, the GPU idle meanwhile: native load_prefill_bank)
        let pool_bytes = if self.layer_prefill_capacity(2 * bank_bytes + ring_bytes, free).is_some_and(|two| two >= capacity) { 2 * bank_bytes } else { bank_bytes };
        self.prefill_buffers(capacity)?;
        if self.prefill_capacity < 8 { return Ok(None); }
        let mut pool = std::ptr::null_mut();
        // SAFETY: a live device and out-parameter, with no references published until load_layer_bank.
        let status = unsafe { ffi::sd_prefill_bank_allocate(self.handle, pool_bytes, &mut pool) };
        if !pool.is_null() { self.layer_prefill_pool = Some((pool, pool_bytes)); }
        if check(status)? == 1 { return Ok(None); }
        pointer(pool)?;
        Ok(Some(self.prefill_capacity))
    }

    /// Hold `rows` rows of a layer-order pass's hidden state in VRAM, beside what layer order holds (after begin_layer_prefill): None where they
    /// are held, else why not (the pass then moves them to the host and back, as before).
    pub fn hold_layer_rows(&mut self, rows: u64) -> Result<Option<String>> {
        if self.layer_rows.is_some() {
            return Ok(Some("rows already held".into()));
        }
        let (used, budget) = self.budget_memory()?;
        if let Some(reason) = layer_rows_refusal(rows, budget.saturating_sub(used), self.slot_margin) {
            return Ok(Some(reason));
        }
        let mut storage = std::ptr::null_mut();
        // SAFETY: a live device and out-parameter; nothing reads the rows before they are put.
        let status = unsafe { ffi::sd_prefill_bank_allocate(self.handle, rows * WIDTH as u64 * 4, &mut storage) };
        if !storage.is_null() { self.layer_rows = Some((storage, rows)); }
        if check(status)? == 1 { return Ok(Some("the device refused the allocation".into())); }
        pointer(storage)?;
        Ok(None)
    }

    fn held_rows(&self) -> Result<*mut c_void> {
        self.layer_rows.map(|(storage, _)| storage).ok_or_else(|| "no layer rows held in VRAM".into())
    }

    /// Rows from `first` of the held rows, from the host.
    pub fn put_layer_rows(&mut self, first: u64, rows: &[f32]) -> Result<()> {
        let storage = self.held_rows()?;
        if rows.len() % WIDTH != 0 { return Err("invalid layer rows".into()); }
        // SAFETY: the held allocation (checked natively against the rows' range) and host rows alive through the call.
        check(unsafe { ffi::sd_layer_rows_put(self.handle, storage, first, rows.as_ptr(), (rows.len() / WIDTH) as u64) }).map(drop)
    }

    /// Rows from `first` of the held rows, to the host (after the work queued before).
    pub fn get_layer_rows(&mut self, first: u64, rows: &mut [f32]) -> Result<()> {
        let storage = self.held_rows()?;
        if rows.len() % WIDTH != 0 { return Err("invalid layer rows".into()); }
        // SAFETY: as put_layer_rows, with a host place of the rows' size.
        check(unsafe { ffi::sd_layer_rows_get(self.handle, storage, first, rows.as_mut_ptr(), (rows.len() / WIDTH) as u64) }).map(drop)
    }

    /// [`Backend::prefill_rows`] from the held rows `first..first + steps`: a device copy into `layer`'s workspace.
    pub fn prefill_rows_held(&mut self, layer: usize, first: u64, steps: u64) -> Result<()> {
        let storage = self.held_rows()?;
        if !(1..=self.prefill_capacity).contains(&steps) { return Err("invalid layer prefill hidden rows".into()); }
        // SAFETY: the held allocation, its range checked natively, and a registered decoder layer.
        check(unsafe { ffi::sd_prefill_rows_held(self.handle, layer as u64, storage, first, steps) }).map(drop)
    }

    /// [`Backend::prefill_layers_into`] of one layer, its output copied back into the held rows `first..first + steps`.
    pub fn prefill_span_held(&mut self, layer: usize, first: u64, position: u64, steps: u64) -> Result<()> {
        let storage = self.held_rows()?;
        if layer >= 49 || !(2..=self.prefill_capacity).contains(&steps) || position > 262144 - steps {
            return Err("invalid Straydog resident prefill span".into());
        }
        // SAFETY: the held allocation, its range checked natively; the span's own checks as sd_prefill_span's.
        check(unsafe { ffi::sd_prefill_span_held(self.handle, layer as u64, layer as u64 + 1, position, steps, storage, first) }).map(drop)
    }

    /// Move a layer-order pass's hidden rows (`host`, whole rows on the host) between the host and a ring of two chunk slots in VRAM beside the
    /// compute, where they were not held in VRAM whole (after begin_layer_prefill; see [`Backend::hold_layer_rows`]): the ring takes the budget
    /// the held rows would, `batch` rows a slot, and the host rows are page-locked until the guard ends. Refused (the reason) where the ring does
    /// not fit beside what layer order holds, or the rows cannot be page-locked; the pass then runs as it did.
    pub fn overlap_layer_rows(&mut self, host: &mut [f32], batch: u64, locked: bool) -> Result<RowsOverlapBegin> {
        if self.layer_rows.is_some() {
            return Ok(RowsOverlapBegin::Refused("rows already held".into()));
        }
        if host.is_empty() || host.len() % WIDTH != 0 {
            return Err("invalid layer rows".into());
        }
        let (slot_rows, slots) = rows_ring_shape((host.len() / WIDTH) as u64, batch);
        let ring_rows = slot_rows * slots;
        let (used, budget) = self.budget_memory()?;
        if let Some(reason) = layer_rows_refusal(ring_rows, budget.saturating_sub(used), self.slot_margin) {
            return Ok(RowsOverlapBegin::Refused(format!("the ring of {ring_rows} rows: {reason}")));
        }
        let mut storage = std::ptr::null_mut();
        // SAFETY: a live device and out-parameter; nothing reads the ring before the rows come up.
        let status = unsafe { ffi::sd_prefill_bank_allocate(self.handle, ring_rows * WIDTH as u64 * 4, &mut storage) };
        if !storage.is_null() { self.layer_rows = Some((storage, ring_rows)); }
        if check(status)? == 1 { return Ok(RowsOverlapBegin::Refused("the device refused the ring's allocation".into())); }
        pointer(storage)?;
        // SAFETY: the ring (checked natively) and host rows that the caller keeps alive, and leaves alone while rows are in flight (between the
        // calls that bring them up and the wait for them to go down): the copies are the device's own, ordered by events.
        // (`locked`: page-locked already, by a pass before that left them so: [`HostRows::take`])
        let status = unsafe {
            if locked { ffi::sd_rows_overlap_begin_locked(self.handle, storage, slot_rows, host.as_mut_ptr(), (host.len() / WIDTH) as u64) }
            else { ffi::sd_rows_overlap_begin(self.handle, storage, slot_rows, host.as_mut_ptr(), (host.len() / WIDTH) as u64) }
        };
        match check(status) {
            Ok(1) => {
                let reason = last_error();
                // SAFETY: the ring just allocated, which nothing has used.
                let released = check(unsafe { ffi::sd_release(self.handle, storage) });
                self.layer_rows = None;
                released?;
                Ok(RowsOverlapBegin::Refused(reason))
            }
            Ok(_) => Ok(RowsOverlapBegin::Begun(RowsOverlap { handle: self.handle, done: false, kept: locked })),
            Err(error) => Err(error),
        }
    }

    /// Chunk `chunk`'s `steps` rows from host row `row` of the overlapped rows, queued up into the ring.
    pub fn rows_overlap_up(&mut self, chunk: u64, row: u64, steps: u64) -> Result<()> {
        if !(1..=self.prefill_capacity).contains(&steps) { return Err("invalid layer prefill hidden rows".into()); }
        // SAFETY: a live device; the ring and the host range were checked natively when the rows began to move.
        check(unsafe { ffi::sd_rows_overlap_up(self.handle, chunk, row, steps) }).map(drop)
    }

    /// [`Backend::prefill_rows_held`] of a chunk brought up by [`Backend::rows_overlap_up`]: the device stream waits for its rows.
    pub fn rows_overlap_load(&mut self, layer: usize, chunk: u64, steps: u64) -> Result<()> {
        if !(1..=self.prefill_capacity).contains(&steps) { return Err("invalid layer prefill hidden rows".into()); }
        // SAFETY: as rows_overlap_up, and a registered decoder layer.
        check(unsafe { ffi::sd_rows_overlap_load(self.handle, layer as u64, chunk, steps) }).map(drop)
    }

    /// [`Backend::prefill_span_held`] of a loaded chunk, its rows then queued out to host row `row`.
    pub fn rows_overlap_span(&mut self, layer: usize, chunk: u64, row: u64, position: u64, steps: u64) -> Result<()> {
        if layer >= 49 || !(2..=self.prefill_capacity).contains(&steps) || position > 262144 - steps {
            return Err("invalid Straydog resident prefill span".into());
        }
        // SAFETY: as rows_overlap_up; the span's own checks as sd_prefill_span's.
        check(unsafe { ffi::sd_rows_overlap_span(self.handle, layer as u64, chunk, row, position, steps) }).map(drop)
    }

    /// Wait for every copy of the pass: the host rows are the last layer's, and may be read.
    pub fn rows_overlap_wait(&mut self) -> Result<()> {
        // SAFETY: a live device with rows moving.
        check(unsafe { ffi::sd_rows_overlap_wait(self.handle) }).map(drop)
    }

    /// Rows moved beside the compute so far: (nanoseconds the device stream waited for rows to come up, nanoseconds the host waited for the last
    /// rows to go down). The copies' own times and bytes are [`Backend::prefill_row_transfers`]'.
    pub fn rows_overlap_times(&self) -> Result<[u64; 2]> {
        let mut out = [0u64; 2];
        // SAFETY: a live handle and a place for two values.
        check(unsafe { ffi::sd_rows_overlap_times(self.handle, out.as_mut_ptr()) })?;
        Ok(out)
    }

    /// `ahead`: into the half of the pool the computing layer does not use, pointed at by [`Backend::commit_layer_bank`] at its layer's turn.
    pub fn load_layer_bank(&mut self, layer: usize, ahead: bool) -> Result<()> {
        let (pool, bytes) = self.layer_prefill_pool.ok_or("no layer prefill bank pool")?;
        // SAFETY: owned storage retained until clear_layer_bank/finish_layer_prefill, and a registered decoder layer.
        check(unsafe { ffi::sd_prefill_bank(self.handle, layer as u64, pool, bytes, c_int::from(ahead)) }).map(drop)
    }

    /// A scoped authenticated host copy, gathered into the staging before this returns (the bank's copies land behind it); `ahead` as
    /// [`Backend::load_layer_bank`]'s.
    pub(crate) fn load_layer_bank_from(&mut self, layer: usize, sources: [&[u8]; 3], ahead: bool) -> Result<()> {
        let (pool, bytes) = self.layer_prefill_pool.ok_or("no layer prefill bank pool")?;
        let pointers = sources.map(|source| source.as_ptr());
        let sizes = sources.map(|source| source.len() as u64);
        // SAFETY: all three slices stay alive for this synchronous call, as does the owned pool.
        check(unsafe {
            ffi::sd_prefill_bank_from(self.handle, layer as u64, pool, bytes, pointers.as_ptr(), sizes.as_ptr(), c_int::from(ahead))
        }).map(drop)
    }

    /// `layer`'s turn: a bank loaded ahead for it is pointed at, the layer before's given up behind its compute.
    pub fn commit_layer_bank(&mut self, layer: usize) -> Result<()> {
        // SAFETY: a live device.
        check(unsafe { ffi::sd_prefill_bank_commit(self.handle, layer as u64) }).map(drop)
    }

    /// The layer-order bank loads since the device began: loads, then in ns their time, their waits for the staging's copies, their gathers.
    pub fn bank_load_times(&self) -> Result<[u64; 4]> {
        let mut out = [0u64; 4];
        // SAFETY: a live device, four values written.
        check(unsafe { ffi::sd_prefill_bank_times(self.handle, out.as_mut_ptr()) })?;
        Ok(out)
    }

    /// Whether the half of the pool a bank loaded ahead would take is free now (the layer that used it last has computed).
    pub fn layer_bank_half_free(&self) -> Result<bool> {
        // SAFETY: a live device.
        check(unsafe { ffi::sd_prefill_bank_half_free(self.handle) }).map(|free| free == 1)
    }

    /// Whether no bank loaded ahead is still being gathered on its thread: its copy may then go back to the reader.
    pub fn layer_bank_ahead_ready(&self) -> Result<bool> {
        // SAFETY: a live device.
        check(unsafe { ffi::sd_prefill_bank_ahead_ready(self.handle) }).map(|ready| ready == 1)
    }

    /// Whether the pool holds two of `layer`'s banks, so that one may load ahead while the other's layer computes.
    pub fn layer_bank_halves(&self, layer: usize) -> Result<bool> {
        let Some((_, bytes)) = self.layer_prefill_pool else { return Ok(false) };
        // SAFETY: a live device.
        check(unsafe { ffi::sd_prefill_bank_halves(self.handle, layer as u64, bytes) }).map(|halves| halves == 1)
    }

    /// STRAYDOG_PREFILL_PHASES: print the prompt phases since the last report and begin again (nothing without the variable).
    pub fn phase_report(&self) -> Result<()> {
        // SAFETY: a live handle; the device's work for the prompt has all been queued.
        check(unsafe { ffi::sd_phase_report(self.handle) }).map(drop)
    }

    pub fn clear_layer_bank(&mut self) -> Result<()> {
        // SAFETY: settles pending transfers and removes table references before returning.
        check(unsafe { ffi::sd_prefill_bank_clear(self.handle) }).map(drop)
    }

    /// End the temporary bank's lifetime and restore workspace sizes; leave cache restoration until the head is back.
    pub fn finish_layer_prefill(&mut self) -> Result<()> {
        // (rows still moving, their guard not ended: the copies into and out of the ring are waited for before it goes; none moving, nothing)
        // SAFETY: a live device.
        let ended = check(unsafe { ffi::sd_rows_overlap_end(self.handle) });
        self.clear_layer_bank()?;
        // (the ring and the pool go back even where ending the rows' copies failed, which is said after: clear_layer_bank has waited for the device's
        // work, the last that read them, and kept they left the restore of the slots and the head without the VRAM they give back, "output.weight
        // cannot fit", as a pass that failed on an RTX 5070 Ti ended)
        if let Some((storage, _)) = self.layer_rows.take() {
            // SAFETY: the held rows' allocation; clear_layer_bank waited for the device's work, the last that read them.
            check(unsafe { ffi::sd_release(self.handle, storage) })?;
        }
        if let Some((pool, _)) = self.layer_prefill_pool {
            // SAFETY: clear_layer_bank has removed all references and waited for transfers/readers.
            check(unsafe { ffi::sd_release(self.handle, pool) })?;
            self.layer_prefill_pool = None;
        }
        if let Some(capacity) = self.long_prefill {
            if capacity != self.prefill_capacity {
                self.prefill_buffers(capacity)?;
                if capacity != self.prefill_capacity { return Err("could not restore layer prefill workspace".into()); }
            }
        }
        ended?;
        Ok(())
    }

    #[cfg(all(test, feature = "prefill-observer"))]
    pub(crate) fn test_prefill_capacity(&mut self, rows: u64) -> Result<()> {
        self.prefill_buffers(rows)?;
        if self.prefill_capacity != rows { return Err("validation prefill capacity was refused".into()); }
        Ok(())
    }

    /// The test owns context until it detaches the callback, whose borrowed rows are valid only during the native call.
    #[cfg(all(test, feature = "prefill-observer"))]
    pub(crate) unsafe fn test_prefill_observer(&mut self, observer: ffi::sd_prefill_observer, context: *mut std::ffi::c_void) -> Result<()> {
        // SAFETY: the caller upholds the callback/context lifetime and no-unwind contract.
        check(unsafe { ffi::sd_prefill_observe(self.handle, observer, context) }).map(drop)
    }

    /// Load complete four-stream rows before a layer's PLE and span.
    /// The hidden rows layer order moved to and from the host so far: (nanoseconds up, bytes up, nanoseconds down, bytes down).
    pub fn prefill_row_transfers(&self) -> Result<[u64; 4]> {
        let mut out = [0u64; 4];
        // SAFETY: a live handle and a place for four values.
        check(unsafe { ffi::sd_prefill_row_transfers(self.handle, out.as_mut_ptr()) })?;
        Ok(out)
    }

    pub fn prefill_rows(&mut self, layer: usize, rows: &[f32]) -> Result<()> {
        let steps = rows.len() / WIDTH;
        if rows.len() % WIDTH != 0 || !(1..=self.prefill_capacity as usize).contains(&steps) {
            return Err("invalid layer prefill hidden rows".into());
        }
        // (the rows are the device's own output of the layer before, or embeddings of checked weights: a scan of every value on one CPU
        // thread, for every chunk of every layer, took 29 GB of reads at 15K tokens; the ordinary path keeps the same rows in VRAM unchecked)
        debug_assert!(rows.iter().all(|v| v.is_finite()), "non-finite layer prefill hidden rows");
        // SAFETY: rows have the registered workspace width and capacity, and remain alive through the upload.
        check(unsafe { ffi::sd_prefill_rows(self.handle, layer as u64, rows.as_ptr(), steps as u64) }).map(drop)
    }

    pub fn end_long_prefill(&mut self) -> Result<()> { self.end_long_prefill_with(true) }

    /// [`Backend::end_long_prefill`] with the slot pool back but empty: the request's re-pick fills it while the reply begins
    /// ([`Group::refresh_ahead`]), where the refill here waited for every slot's copy before the first token (3.28 of the 16.0 s an RTX 5070
    /// Ti took to read an 8000-token prompt in layer order, UD-IQ3_XXS at 9 GiB).
    pub fn end_long_prefill_empty(&mut self) -> Result<()> { self.end_long_prefill_with(false) }

    fn end_long_prefill_with(&mut self, refill: bool) -> Result<()> {
        let Some(capacity) = self.long_prefill else { return Ok(()) };
        if capacity != self.prefill_capacity {
            self.prefill_buffers(capacity)?;
            if capacity != self.prefill_capacity {
                return Err("Straydog could not restore the prefill workspaces".into());
            }
        }
        // SAFETY: a live handle, between requests.
        check(unsafe { ffi::sd_expert_slots_release(self.handle) })?;
        if refill {
            self.slots_back()?;
        } else {
            let cache = self.slots_that_fit(self.slot_stage, self.slot_margin, self.slot_size)?;
            self.restore_slots(cache)?;
        }
        self.long_prefill = None;
        Ok(())
    }

    /// The pool at `cache` slots, or none: [`Backend::slots_back`] asks again at the next request's start.
    fn restore_slots(&mut self, cache: u64) -> Result<()> {
        // SAFETY: a live handle; the pool has been released.
        let restored = check(unsafe { ffi::sd_expert_slots_restore(self.handle, cache) }).map(drop);
        self.slots_absent = restored.is_err();
        restored
    }

    /// The pool, at what fits, with the experts that use it most.
    fn slots_back(&mut self) -> Result<()> {
        let cache = self.slots_that_fit(self.slot_stage, self.slot_margin, self.slot_size)?;
        self.restore_slots(cache)?;
        self.rebalance(0)
    }

    /// Before a request: the pool a failed one could not get back, if it is to be had now.
    pub fn ensure_slots(&mut self) -> Result<()> {
        if self.slots_absent { self.slots_back() } else { Ok(()) }
    }

    /// The batches' workspaces at `capacity` rows; if the device refuses them, as they were.
    fn prefill_buffers(&mut self, capacity: u64) -> Result<()> {
        let (moe_rows, decoder_bytes) = (prefill_moe_floats(capacity, self.grouped()), decoder_workspace_bytes(capacity));
        let (mut moe, mut decoder) = (std::ptr::null_mut(), std::ptr::null_mut());
        // SAFETY: a live handle and out-parameters; every plan follows on the native side.
        let refused = check(unsafe { ffi::sd_prefill_buffers(self.handle, capacity, moe_rows * 4, decoder_bytes, &mut moe, &mut decoder) })? == 1;
        let capacity = if refused { self.prefill_capacity } else { capacity };
        let (moe_rows, decoder_bytes) = (prefill_moe_floats(capacity, self.grouped()), decoder_workspace_bytes(capacity));
        for (key, pointer, rows) in [("@moe:workspace", moe, moe_rows), ("@scratch:decoder", decoder, decoder_bytes / 4)] {
            let entry = self.states.get_mut(key).ok_or("no such Straydog state")?;
            (entry.pointer, entry.rows) = (pointer, rows);
            if let Some(cached) = self.cache.get_mut(key) {
                (cached.pointer, cached.rows) = (pointer, rows);
            }
        }
        self.prefill_capacity = capacity;
        Ok(())
    }

    /// Take the host states [`Backend::reserve_model_state`] started, then register the K/V stage.
    pub fn finish_model_state(&mut self) -> Result<()> {
        if self.pending_host.is_empty() {
            return Ok(());
        }
        for (key, rows, cols) in std::mem::take(&mut self.pending_host) {
            self.state(&key, rows, cols, true)?;
        }
        self.register_kv_stage()
    }

    /// Grow the K/V stage into the VRAM the placement left beside its slack (see [`Backend::can_pin`]), up to every host
    /// state's `context` positions: decode attention reads the positions past a layer's mirror over the bus (at 60K some
    /// 4 to 8 ms a four-row pass where the sixteenth of the budget mirrors 37K to 43K of them).
    pub fn grow_kv_stage(&mut self, context: u64) -> Result<()> {
        let Some(stage) = self.states.get("@kv:stage").copied() else { return Ok(()) };
        // (in the stage's rows of 1024 floats: a position takes a row of kv_row_floats() a plane, four planes for a whole layer, a part's two)
        let needed: u64 = self.states.keys().filter(|key| key.starts_with("@qsa:"))
            .map(|key| (self.kv_planes(key) * context * kv_row_floats()).div_ceil(1024)).sum();
        let (used, budget) = self.budget_memory()?;
        let free = budget.saturating_sub(used + Self::slack(budget) + ALLOCATION_TAIL);
        let rows = (stage.rows / 4 + free / 4096).min(needed);
        if rows < stage.rows / 4 + 256 {
            return Ok(());
        }
        self.states.shift_remove("@kv:stage");
        self.cache.remove("@kv:stage");
        // SAFETY: the stage allocation of this device; it is registered anew below before any work reads it.
        check(unsafe { ffi::sd_release(self.handle, stage.pointer) })?;
        self.state("@kv:stage", rows * 4, 256, false)?;
        self.register_kv_stage()
    }

    /// VRAM a placement leaves free for what it allocates later.
    pub fn slack(budget: u64) -> u64 {
        (128u64 << 20).max(budget * 3 / 100)
    }

    /// The VRAM stage mirrors every registered host state's prefix (see sd_kv_stage).
    fn register_kv_stage(&mut self) -> Result<()> {
        if let Some(stage) = self.states.get("@kv:stage").copied() {
            // SAFETY: the staging allocation made on this device.
            check(unsafe { ffi::sd_kv_stage(self.handle, stage.pointer, stage.rows / 4) })?;
        }
        Ok(())
    }

    /// VRAM a placement would still allocate: its state, then the fully resident decoder workspace.
    pub fn planned_state_bytes(&self, context: u64, layers: &[usize], prefill: u64, host_attention: bool)
                               -> Result<u64> {
        let states: u64 = self
            .state_plan(context, layers, prefill, host_attention)?
            .iter()
            .filter(|(key, _, _, host)| !host && !self.states.contains_key(key))
            .map(|(_, rows, cols, _)| rows * cols * 4 + ALLOCATION_TAIL)
            .sum();
        Ok(states + decoder_workspace_bytes(context.min(prefill)) + ALLOCATION_TAIL)
    }

    /// Whether these weights fit with what is still to be allocated (`reserved`; by default
    /// the decoder workspace), leaving max(512 MiB, 3%) for what the runtime allocates
    /// outside the budget (driver, BLAS, graphs: ~0.9 GiB on an R9700).
    pub fn can_pin(&self, required: u64, reserved: Option<u64>) -> Result<bool> {
        Ok(self.pin_lack(required, reserved)? == 0)
    }

    /// The VRAM [`can_pin`](Self::can_pin) finds missing for `required` (zero: it fits; u64::MAX: this device takes no
    /// resident layers).
    pub fn pin_lack(&self, required: u64, reserved: Option<u64>) -> Result<u64> {
        if self.batch_capacity != 256 {
            return Ok(u64::MAX);
        }
        let (used, budget) = self.budget_memory()?;
        let reserved = reserved.unwrap_or(if self.states.contains_key("@scratch:decoder") {
            0
        } else {
            decoder_workspace_bytes(self.prefill_capacity)
        });
        let slack = Self::slack(budget);
        let lack = i128::from(required) + i128::from(reserved) - (i128::from(budget) - i128::from(used) - i128::from(slack));
        Ok(lack.max(0) as u64)
    }

    fn moe_workspace(&mut self, helper: bool) -> Result<(Entry, u64)> {
        if helper && self.expert_parallel {
            let workspace = self.state_entry("@moe:helper")?;
            return Ok((workspace, (workspace.rows - 65536) / MOE_ROW));
        }
        let workspace = match self.states.get("@moe:workspace") {
            Some(entry) => *entry,
            None => self.state("@moe:workspace", 1024 * MOE_ROW + 65536, 1, false)?,
        };
        // (the experts' chunk of a batch wider than that: its workspace holds the other stages' rows too)
        Ok((workspace, self.prefill_capacity.min(MOE_CHUNK_ROWS)))
    }

    /// Pin three packed expert banks (or, under expert parallelism, experts [first, first +
    /// count) of them) with the router and shared expert, and create the layer's native plan.
    /// `helper` registers the part this device evaluates for a layer its peer owns: without
    /// the shared expert, whose three matrices are only described.
    #[allow(clippy::too_many_arguments)]
    pub fn register_resident_moe(&mut self, prefix: &str, operands: &[Operand], experts: u64, first: u64, count: u64,
                                 shared: bool, helper: bool) -> Result<()> {
        let shapes = [(count * 640, 2560), (count * 640, 2560), (count * 2560, 640), (640, 2560), (640, 2560),
                      (2560, 640), (experts, 2560), (1, 2560)];
        let plans = if helper { &self.helper_plans } else { &self.plans };
        // (a layer part's experts have no helper: every other one holds the shared expert)
        if !(10..=512).contains(&experts) || operands.len() != 8 || plans.contains_key(prefix)
            || count == 0 || first + count > experts || (helper == shared && (helper || self.parts == 1))
            || operands.iter().zip(shapes).any(|(operand, shape)| (operand.rows, operand.cols) != shape)
        {
            return Err("invalid Straydog resident MoE geometry".into());
        }
        let (workspace, capacity) = self.moe_workspace(helper)?;
        let mut pointers = Vec::with_capacity(8);
        let mut kinds = Vec::with_capacity(8);
        for (index, operand) in operands.iter().enumerate() {
            if !shared && (3..6).contains(&index) {
                pointers.push(std::ptr::null_mut());
                kinds.push(operand.kind as c_int);
            } else {
                let entry = self.prepare(operand)?;
                self.resident.insert(operand.key.clone());
                pointers.push(entry.pointer);
                kinds.push(entry.kind);
            }
        }
        // SAFETY: eight operand pointers and kinds on this device; the workspace is this device's.
        let plan = pointer(unsafe {
            if first == 0 && count == experts && shared {
                ffi::sd_resident_moe_create(self.handle, pointers.as_ptr(), kinds.as_ptr(), experts,
                                            workspace.pointer, capacity)
            } else {
                ffi::sd_resident_moe_part(self.handle, pointers.as_ptr(), kinds.as_ptr(), experts, first, count,
                                          c_int::from(shared), workspace.pointer, capacity)
            }
        })?;
        if helper {
            let layer: u64 = prefix.split('.').nth(1).and_then(|layer| layer.parse().ok()).ok_or("invalid prefix")?;
            // SAFETY: the plan was created on this device.
            check(unsafe { ffi::sd_helper_moe(self.handle, layer, plan) })?;
            self.helper_plans.insert(prefix.to_string(), plan);
        } else {
            self.plans.insert(prefix.to_string(), plan);
        }
        Ok(())
    }

    /// A layer part's half of its shared expert's width (gate, up, down: Group::shared_half) beside its routed experts' plan.
    pub fn attach_shared_half(&mut self, prefix: &str, operands: &[Operand]) -> Result<()> {
        let plan = *self.plans.get(prefix).ok_or("Straydog shared expert half without its MoE plan")?;
        let (pointers, kinds) = self.operands(operands)?;
        // SAFETY: a plan and three operands of this device.
        check(unsafe { ffi::sd_moe_shared_half(self.handle, plan, pointers.as_ptr(), kinds.as_ptr()) }).map(drop)
    }

    /// Link this device and `peer` for expert parallelism; whether they write each other's VRAM.
    pub fn link_peer(&mut self, peer: &mut Backend, rows: u64) -> Result<bool> {
        // SAFETY: two live handles of distinct devices.
        check(unsafe { ffi::sd_peer_attach(self.handle, peer.handle, rows) })?;
        // SAFETY: a live handle.
        Ok(check(unsafe { ffi::sd_peer_direct(self.handle) })? == 1)
    }

    /// Pin the fixed operands of a decoder layer for GPU-only decode and prefill spans.
    pub fn register_decoder_layer(&mut self, layer: usize, operands: &[Operand], context: u64) -> Result<()> {
        let linear = layer % 4 != 3 && layer < 48;   // layer 48: the MTP draft layer (full attention)
        if layer > 48 || self.decoder_layers.contains(&layer) || operands.len() != if linear { 17 } else { 18 } {
            return Err("invalid Straydog decoder layer".into());
        }
        let prefix = format!("blk.{layer}.");
        let plan = *self.plans.get(&prefix).ok_or("Straydog decoder layer without its MoE plan")?;
        let workspace = self.state("@scratch:decoder", decoder_workspace_bytes(self.prefill_capacity) / 4, 1, false)?;
        let states = if linear {
            [self.state_entry(&format!("@conv:{prefix}"))?.pointer, self.state_entry(&format!("@delta:{prefix}"))?.pointer,
             std::ptr::null_mut()]
        } else {
            [self.state_entry(&format!("@qsa:{prefix}"))?.pointer, self.state_entry(&format!("@indexer:{prefix}"))?.pointer,
             self.state_entry("@scratch:qsa")?.pointer]
        };
        let (pointers, kinds) = self.operands(operands)?;
        // SAFETY: operands, states and workspace all belong to this device.
        check(unsafe {
            if self.parts == 2 && (layer < 48 || self.mtp_parts) {
                ffi::sd_decoder_part(self.handle, layer as u64, context, pointers.as_ptr(), kinds.as_ptr(), pointers.len() as u64,
                                     states.as_ptr(), workspace.pointer, plan, self.part)
            } else {
                ffi::sd_decoder_layer(self.handle, layer as u64, context, pointers.as_ptr(), kinds.as_ptr(),
                                      pointers.len() as u64, states.as_ptr(), workspace.pointer, plan)
            }
        })?;
        self.decoder_layers.insert(layer);
        Ok(())
    }

    fn finite(values: &[f32], what: &str) -> Result<()> {
        if values.iter().all(|value| value.is_finite()) {
            Ok(())
        } else {
            Err(format!("Straydog GPU produced non-finite {what}"))
        }
    }

    /// One token through resident layers [begin, end).
    pub fn decode_span(&mut self, begin: usize, end: usize, values: &[f32], position: u64) -> Result<Vec<f32>> {
        if values.len() != WIDTH || begin >= end || end > 49 || position >= 262144 {
            return Err("invalid Straydog decoder span".into());
        }
        let mut output = vec![0f32; WIDTH];
        // SAFETY: one row in and out.
        check(unsafe {
            ffi::sd_decode_span(self.handle, begin as u64, end as u64, position, values.as_ptr(), output.as_mut_ptr())
        })?;
        Self::finite(&output, "decoder state")?;
        Ok(output)
    }

    /// Advance resident prefill rows through [begin, end) (at most four layers). `values`
    /// uploads new rows; `None` continues from this GPU's previous span. The last
    /// `output_rows` rows come back.
    /// Start a prompt in `layer`'s workspace from its embeddings (2560 per row), tiled on the GPU.
    pub fn prefill_embed(&mut self, layer: usize, embeddings: &[f32]) -> Result<()> {
        let steps = embeddings.len() / HIDDEN;
        if embeddings.len() != steps * HIDDEN || !(2..=self.prefill_capacity as usize).contains(&steps)
            || !embeddings.iter().all(|value| value.is_finite())
        {
            return Err("invalid Straydog prefill embeddings".into());
        }
        // SAFETY: steps rows of 2560 floats; the native side checks the workspace.
        check(unsafe { ffi::sd_prefill_embed(self.handle, layer as u64, embeddings.as_ptr(), steps as u64) })?;
        Ok(())
    }

    /// Keep a deferred batch's last-layer rows for the MTP layer after the row before them:
    /// row `previous` of the last batch kept, or `host` (0 and None: no row before).
    pub fn mtp_keep(&mut self, steps: u64, previous: u64, host: Option<&[f32]>) -> Result<()> {
        let rows = self.state_entry("@mtp:rows")?;
        if host.is_some_and(|row| row.len() != WIDTH) || steps + 1 > rows.rows || previous > rows.rows {
            return Err("invalid Straydog MTP rows".into());
        }
        let host = host.map_or(std::ptr::null(), <[f32]>::as_ptr);
        // SAFETY: the kept-rows state of this device; one host row or none.
        check(unsafe { ffi::sd_mtp_keep(self.handle, 47, steps, rows.pointer, previous, host) }).map(drop)
    }

    /// Kept row `index` (the last batch's last is `steps`), read back to the host.
    pub fn mtp_kept_row(&mut self, index: u64) -> Result<Vec<f32>> {
        let rows = self.state_entry("@mtp:rows")?;
        if index >= rows.rows {
            return Err("invalid Straydog MTP row".into());
        }
        let width = WIDTH as u64;
        let mut part = StatePart { key: "@mtp:rows".into(), offset: index * width, pitch: width, width, height: 1, first: 0,
                                   data: vec![0f32; WIDTH], device: None };
        self.state_copy(&mut part, true)?;
        Ok(part.data)
    }

    /// The embeddings the kept rows pair with, staged without waiting for the device.
    pub fn mtp_embed(&mut self, embeddings: &[f32]) -> Result<()> {
        let target = self.state_entry("@mtp:embeddings")?;
        let count = embeddings.len() / HIDDEN;
        if count == 0 || embeddings.len() != count * HIDDEN || count as u64 > target.rows {
            return Err("invalid Straydog MTP embeddings".into());
        }
        // SAFETY: count rows of 2560 floats; the embeddings state holds them.
        check(unsafe { ffi::sd_mtp_embed(self.handle, embeddings.as_ptr(), count as u64, target.pointer) }).map(drop)
    }

    /// `count` MTP pairs from kept row `row` and embedding row `offset`, at `position`.
    pub fn mtp_prompt_kept(&mut self, operands: &[Operand], row: u64, offset: u64, count: u64, position: u64)
                           -> Result<()> {
        let (rows, embeddings) = (self.state_entry("@mtp:rows")?, self.state_entry("@mtp:embeddings")?);
        if count == 0 || row + count > rows.rows || offset + count > embeddings.rows {
            return Err("invalid Straydog MTP prompt rows".into());
        }
        let (pointers, kinds) = self.operands(operands)?;
        // SAFETY: four operands; the kept states hold the rows (checked above and natively).
        check(unsafe {
            ffi::sd_mtp_prompt_kept(self.handle, pointers.as_ptr(), kinds.as_ptr(), rows.pointer, row, embeddings.pointer,
                                    offset, count, position, 48)
        })
        .map(drop)
    }

    /// A sequence with images: what a decode or verification row's position less its rope position is (0 otherwise).
    pub fn rope_delta(&mut self, delta: u32) -> Result<()> {
        // SAFETY: a live handle.
        check(unsafe { ffi::sd_rope_delta(self.handle, delta) }).map(drop)
    }

    /// A sequence with images: the rope positions (t, h, w each) of the next prefill spans from position `first`;
    /// none: their rows' own positions.
    pub fn rope_rows(&mut self, first: u64, axes: &[u32]) -> Result<()> {
        // SAFETY: a live handle, and axes.len() / 3 rows of three, copied before the call returns.
        check(unsafe { ffi::sd_rope_rows(self.handle, first, axes.len() as u64 / 3, axes.as_ptr()) }).map(drop)
    }

    /// While on, prefill spans that return no rows end without waiting for the device.
    pub fn prefill_defer(&mut self, on: bool) -> Result<()> {
        // SAFETY: a live handle.
        check(unsafe { ffi::sd_prefill_defer(self.handle, c_int::from(on)) }).map(drop)
    }

    /// Wait for deferred spans, end deferral, and fail if one produced non-finite rows.
    pub fn prefill_settle(&mut self) -> Result<()> {
        // SAFETY: a live handle.
        check(unsafe { ffi::sd_prefill_settle(self.handle) }).map(drop)
    }

    pub fn prefill_layers(&mut self, begin: usize, end: usize, values: Option<&[f32]>, position: u64, steps: u64,
                          output_rows: u64) -> Result<Vec<f32>> {
        if begin >= end || end > 49 || end - begin > 4 || !(2..=self.prefill_capacity).contains(&steps)
            || position > 262144 - steps || output_rows > steps
        {
            return Err("invalid Straydog resident prefill span".into());
        }
        if let Some(values) = values {
            if values.len() as u64 != steps * WIDTH as u64 || !values.iter().all(|value| value.is_finite()) {
                return Err("invalid Straydog resident prefill input".into());
            }
        }
        let mut output = vec![0f32; output_rows as usize * WIDTH];
        self.prefill_span_into(begin, end, values, position, steps, output_rows, &mut output)?;
        Ok(output)
    }

    /// [`Backend::prefill_layers`] with all `steps` rows written into `output` (`steps` rows of [`WIDTH`]) instead of a new vector: the
    /// layer-ordered prefill writes each layer's rows back where they were read from, and a fresh vector a chunk is every row's pages
    /// zeroed and faulted in again for each layer (32K rows: 1.2 GiB a layer, 16 million faults a prefill on Windows).
    pub fn prefill_layers_into(&mut self, begin: usize, end: usize, values: Option<&[f32]>, position: u64, steps: u64,
                               output: &mut [f32]) -> Result<()> {
        if begin >= end || end > 49 || end - begin > 4 || !(2..=self.prefill_capacity).contains(&steps)
            || position > 262144 - steps || output.len() as u64 != steps * WIDTH as u64
        {
            return Err("invalid Straydog resident prefill span".into());
        }
        if let Some(values) = values {
            if values.len() as u64 != steps * WIDTH as u64 || !values.iter().all(|value| value.is_finite()) {
                return Err("invalid Straydog resident prefill input".into());
            }
        }
        self.prefill_span_into(begin, end, values, position, steps, steps, output)
    }

    /// The span's work, its `output_rows` rows written into `output` (sized by the callers).
    fn prefill_span_into(&mut self, begin: usize, end: usize, values: Option<&[f32]>, position: u64, steps: u64, output_rows: u64,
                         output: &mut [f32]) -> Result<()> {
        let target = if output_rows > 0 { output.as_mut_ptr() } else { std::ptr::null_mut() };
        let mut phase_seconds = [0.0f64; 4];
        let observed = cfg!(feature = "prefill-observer");
        // SAFETY: input rows (or none) checked by the callers; `output` holds `output_rows` rows (prefill_layers sizes it,
        // prefill_layers_into checks it).
        check(unsafe {
            ffi::sd_prefill_span(self.handle, begin as u64, end as u64, position, steps,
                                 values.map_or(std::ptr::null(), <[f32]>::as_ptr), target, output_rows,
                                 if observed { phase_seconds.as_mut_ptr() } else { std::ptr::null_mut() })
        })?;
        if observed {
            eprintln!("Straydog layer trace: {}", serde_json::json!({"source":"gpu", "phase":"compute",
                "layer":begin,"layer_end":end,"position":position,"steps":steps,
                "hc_seconds":phase_seconds[0],"gdn_seconds":phase_seconds[1],
                "qsa_seconds":phase_seconds[2],"moe_seconds":phase_seconds[3]}));
        }
        Ok(())
    }

    fn ple_operands(&mut self, prefix: &str, operands: &[Operand]) -> Result<(Vec<*mut c_void>, Vec<c_int>, Entry)> {
        if operands.len() != 6 || (operands[0].rows, operands[0].cols) != (10240, 2560)
            || (operands[1].rows, operands[1].cols) != (2560, 2560)
        {
            return Err("invalid Straydog PLE geometry".into());
        }
        let state = self.state(&format!("@ple:{prefix}"), 10, WIDTH as u64, false)?;
        let (pointers, kinds) = self.operands(operands)?;
        Ok((pointers, kinds, state))
    }

    /// PLE in place on the rows resident in `layer`'s decoder workspace.
    pub fn prefill_ple(&mut self, prefix: &str, embeddings: &[f32], operands: &[Operand], layer: u64) -> Result<()> {
        let steps = embeddings.len() / HIDDEN;
        if !embeddings.len().is_multiple_of(HIDDEN) || !(2..=PREFILL_ROWS_MAX as usize).contains(&steps) {
            return Err("invalid Straydog PLE geometry".into());
        }
        let (pointers, kinds, state) = self.ple_operands(prefix, operands)?;
        // SAFETY: operands and state on this device; embeddings sized above.
        check(unsafe {
            ffi::sd_prefill_ple(self.handle, pointers.as_ptr(), kinds.as_ptr(), state.pointer, steps as u64,
                                embeddings.as_ptr(), layer)
        })
        .map(drop)
    }

    /// PLE of `values` (rows of 10240) with their n-gram `embeddings`, on this layer's GPU.
    pub fn ple(&mut self, prefix: &str, values: &[f32], embeddings: &[f32], operands: &[Operand]) -> Result<Vec<f32>> {
        let steps = values.len() / WIDTH;
        if !values.len().is_multiple_of(WIDTH) || !(1..=4096).contains(&steps) || embeddings.len() != steps * HIDDEN {
            return Err("invalid Straydog PLE geometry".into());
        }
        let (pointers, kinds, state) = self.ple_operands(prefix, operands)?;
        let mut output = vec![0f32; values.len()];
        for first in (0..steps).step_by(256) {
            let count = (steps - first).min(256);
            // SAFETY: rows [first, first + count) of the three arrays.
            check(unsafe {
                ffi::sd_ple(self.handle, pointers.as_ptr(), kinds.as_ptr(), state.pointer, count as u64,
                            embeddings[first * HIDDEN..].as_ptr(), values[first * WIDTH..].as_ptr(),
                            output[first * WIDTH..].as_mut_ptr())
            })?;
        }
        Self::finite(&output, "PLE state")?;
        Ok(output)
    }

    /// Normalization, the mixing projections and residual weights of a HyperConnection
    /// (the head's: no injection) for rows of 10240; returns the mixed rows of 2560.
    pub fn hyperconnection(&mut self, prefix: &str, values: &[f32], norm: Operand, matrices: &[Operand])
                           -> Result<Vec<f32>> {
        let steps = values.len() / WIDTH;
        if !values.len().is_multiple_of(WIDTH) || !(1..=4096).contains(&steps) || matrices.len() != 2
            || (norm.rows, norm.cols) != (1, WIDTH as u64) || !values.iter().all(|value| value.is_finite())
        {
            return Err("invalid Straydog HyperConnection geometry".into());
        }
        let physical = if self.logical_capacity == 4096 { 1024 } else { 256 };
        let norm = Operand { key: format!("@norm:{prefix}"), ..norm };
        let (mut pointers, mut kinds) = self.operands(&[&[norm], matrices].concat())?;
        pointers.push(std::ptr::null_mut());
        kinds.push(0);
        let mut output = Vec::with_capacity(steps * HIDDEN);
        for first in (0..steps).step_by(physical) {
            let count = (steps - first).min(physical);
            let mut part = vec![0f32; count * HIDDEN];
            // SAFETY: four operand slots (the injection null), rows [first, first + count).
            check(unsafe {
                ffi::sd_hyperconnection(self.handle, pointers.as_ptr(), kinds.as_ptr(), count as u64, 0,
                                        values[first * WIDTH..].as_ptr(), part.as_mut_ptr())
            })?;
            output.extend(part);
        }
        Self::finite(&output, "HyperConnection values")?;
        Ok(output)
    }

    /// A decode step's head in one wait: the HyperConnection mix of the row `values` (the head's norm, down and up, then the
    /// vocabulary matrix) and the projection of the mixed row, as [`Backend::hyperconnection`] and [`Backend::project_many`]
    /// give them, with no host round trip for the mixed row, the logits checked on the device. The logits replace `logits`'
    /// contents (its allocation is kept).
    pub fn decode_head(&mut self, operands: &[Operand], values: &[f32], logits: &mut Vec<f32>) -> Result<()> {
        let vocabulary = operands.get(3).map_or(0, |operand| operand.rows);
        if operands.len() != 4 || values.len() != WIDTH || (operands[0].rows, operands[0].cols) != (1, WIDTH as u64)
            || operands[3].cols != HIDDEN as u64 || !(1..=VOCABULARY).contains(&vocabulary)
            || vocabulary + DECODE_HEAD_FLAGS > self.output_capacity || !values.iter().all(|value| value.is_finite())
        {
            return Err("invalid Straydog decode head".into());
        }
        let norm = Operand { key: "@norm:output_hc".into(), ..operands[0].clone() };
        let (pointers, kinds) = self.operands(&[norm, operands[1].clone(), operands[2].clone(), operands[3].clone()])?;
        logits.clear();
        logits.reserve((vocabulary + DECODE_HEAD_FLAGS) as usize);
        // SAFETY: four operands on this device, a row of WIDTH in, room for the logits and the device's flags out (the logits
        // are the vocabulary's first values, which are set once written).
        check(unsafe {
            ffi::sd_decode_head(self.handle, pointers.as_ptr(), kinds.as_ptr(), vocabulary, values.as_ptr(), logits.as_mut_ptr())
        })?;
        // SAFETY: the call wrote `vocabulary` values, and found them finite.
        unsafe { logits.set_len(vocabulary as usize) };
        Ok(())
    }

    /// Matrix-vector products in one launch: each operand times its input vector.
    pub fn project_many(&mut self, requests: &[(Operand, &[f32])]) -> Result<Vec<Vec<f32>>> {
        let rows_total: u64 = requests.iter().map(|(operand, _)| operand.rows).sum();
        if requests.is_empty() || requests.len() > self.batch_capacity || rows_total > self.output_capacity {
            return Err("Straydog matrix batch exceeds workspace limits".into());
        }
        let mut inputs = Vec::new();
        for (operand, vector) in requests {
            if operand.rows == 0 || operand.rows > 262144 || operand.cols == 0 || operand.cols > 16384
                || vector.len() as u64 != operand.cols || !vector.iter().all(|value| value.is_finite())
            {
                return Err("invalid Straydog input vector".into());
            }
            inputs.extend_from_slice(vector);
        }
        let mut entries = Vec::with_capacity(requests.len());
        for (operand, _) in requests {
            entries.push(self.prepare(operand)?);
        }
        let pointers: Vec<*mut c_void> = entries.iter().map(|entry| entry.pointer).collect();
        let kinds: Vec<c_int> = entries.iter().map(|entry| entry.kind).collect();
        let rows: Vec<u64> = entries.iter().map(|entry| entry.rows).collect();
        let cols: Vec<u64> = entries.iter().map(|entry| entry.cols).collect();
        let mut output = vec![0f32; rows_total as usize];
        // SAFETY: descriptors of `count` entries; inputs and outputs sized from them.
        check(unsafe {
            ffi::sd_matvec_batch(self.handle, pointers.as_ptr().cast(), kinds.as_ptr(), rows.as_ptr(), cols.as_ptr(),
                                 entries.len() as u64, inputs.as_ptr(), inputs.len() as u64, output.as_mut_ptr(),
                                 output.len() as u64)
        })?;
        Self::finite(&output, "values")?;
        let mut results = Vec::with_capacity(entries.len());
        let mut offset = 0;
        for rows in rows {
            results.push(output[offset..offset + rows as usize].to_vec());
            offset += rows as usize;
        }
        Ok(results)
    }

    fn rows(values: &[f32], width: usize) -> Result<usize> {
        let count = values.len() / width;
        if !values.len().is_multiple_of(width) || !(1..=VERIFY_MAX).contains(&count) || !values.iter().all(|value| value.is_finite()) {
            return Err("invalid Straydog speculative rows".into());
        }
        Ok(count)
    }

    /// Up to [`VERIFY_MAX`] consecutive tokens through resident layers [begin, end).
    pub fn verify_span(&mut self, begin: usize, end: usize, values: &[f32], position: u64) -> Result<Vec<f32>> {
        let steps = Self::rows(values, WIDTH)?;
        if begin >= end || end > 49 || position > 262144 - steps as u64 {
            return Err("invalid Straydog verification span".into());
        }
        let mut output = vec![0f32; values.len()];
        // SAFETY: `steps` rows in and out.
        check(unsafe {
            ffi::sd_verify_span(self.handle, begin as u64, end as u64, position, steps as u64, values.as_ptr(),
                                output.as_mut_ptr())
        })?;
        Self::finite(&output, "decoder state")?;
        Ok(output)
    }

    /// [`Backend::verify_span`] with its rows left in the workspace, nothing read back (the head reads them there, [`Rows::Layer`]).
    pub fn verify_span_kept(&mut self, begin: usize, end: usize, values: &[f32], position: u64) -> Result<()> {
        let steps = Self::rows(values, WIDTH)?;
        if begin >= end || end > 49 || position > 262144 - steps as u64 {
            return Err("invalid Straydog verification span".into());
        }
        // SAFETY: `steps` rows in; no rows out.
        check(unsafe { ffi::sd_verify_span(self.handle, begin as u64, end as u64, position, steps as u64, values.as_ptr(), std::ptr::null_mut()) }).map(drop)
    }

    /// [`Backend::verify_span`] over the rows the layers before it left in its workspace (a first layer and a PLE layer queued on this
    /// device: nothing uploaded), its rows read back.
    pub fn verify_span_in_place(&mut self, begin: usize, end: usize, steps: usize, position: u64) -> Result<Vec<f32>> {
        if begin >= end || end > 49 || !(1..=VERIFY_MAX).contains(&steps) || position > 262144 - steps as u64 {
            return Err("invalid Straydog verification span".into());
        }
        let mut output = vec![0f32; steps * WIDTH];
        // SAFETY: `steps` rows out; no rows in (the span's workspace holds them).
        check(unsafe {
            ffi::sd_verify_span(self.handle, begin as u64, end as u64, position, steps as u64, std::ptr::null(), output.as_mut_ptr())
        })?;
        Self::finite(&output, "decoder state")?;
        Ok(output)
    }

    /// The verification buffers, ahead of what the expert slots and the K/V stage take of the VRAM left.
    pub fn verify_reserve(&mut self) -> Result<()> {
        // SAFETY: a live handle.
        check(unsafe { ffi::sd_verify_reserve(self.handle) }).map(drop)
    }

    /// Up to [`VERIFY_MAX`] tokens through resident layers [begin, end) with nothing waited for or read back: their rows stay in the
    /// workspace for [`Backend::ple_front`] to continue from.
    pub fn verify_queue(&mut self, begin: usize, end: usize, values: &[f32], position: u64) -> Result<()> {
        let steps = Self::rows(values, WIDTH)?;
        self.verify_queue_rows(begin, end, Some(values), steps, position)
    }

    /// [`Backend::verify_queue`] of `steps` rows, from `values` or (None) from the span's workspace, where the layers
    /// before it or a handoff ([`prefill_handoff`]) left them.
    pub fn verify_queue_rows(&mut self, begin: usize, end: usize, values: Option<&[f32]>, steps: usize, position: u64) -> Result<()> {
        if begin >= end || end > 49 || !(1..=VERIFY_MAX).contains(&steps) || position > 262144 - steps as u64
            || values.is_some_and(|values| values.len() != steps * WIDTH)
        {
            return Err("invalid Straydog verification span".into());
        }
        let input = values.map_or(std::ptr::null(), <[f32]>::as_ptr);
        // SAFETY: `steps` rows in, or none.
        check(unsafe { ffi::sd_verify_queue(self.handle, begin as u64, end as u64, position, steps as u64, input) }).map(drop)
    }

    /// The PLE layer over the rows [`Backend::verify_queue`] left in `layer`'s workspace, in one wait: the PLE state is
    /// snapshotted first (for [`Backend::ple_replay`]); returns the first layer's rows (kept on the device too) and the
    /// PLE layer's.
    pub fn ple_front(&mut self, prefix: &str, layer: usize, embeddings: &[f32], operands: &[Operand])
                     -> Result<(Vec<f32>, Vec<f32>)> {
        let steps = Self::rows(embeddings, HIDDEN)?;
        let state = self.state(&format!("@ple:{prefix}"), 10, WIDTH as u64, false)?;
        let snapshot = self.state(&format!("@ple-snapshot:{prefix}"), 10, WIDTH as u64, false)?;
        let kept = self.state(&format!("@ple-rows:{prefix}"), VERIFY_MAX as u64, WIDTH as u64, false)?;
        let (pointers, kinds) = self.operands(operands)?;
        let (mut first, mut hidden) = (vec![0f32; steps * WIDTH], vec![0f32; steps * WIDTH]);
        // SAFETY: `steps` rows of each array; the states are this device's.
        check(unsafe {
            ffi::sd_ple_front(self.handle, pointers.as_ptr(), kinds.as_ptr(), state.pointer, snapshot.pointer, kept.pointer,
                              layer as u64, steps as u64, embeddings.as_ptr(), first.as_mut_ptr(), hidden.as_mut_ptr())
        })?;
        Self::finite(&hidden, "decoder state")?;
        Ok((first, hidden))
    }

    /// [`Backend::ple_front`] with nothing read back or waited for: the layers after it continue from the workspace.
    pub fn ple_front_queue(&mut self, prefix: &str, layer: usize, embeddings: &[f32], operands: &[Operand]) -> Result<()> {
        let steps = Self::rows(embeddings, HIDDEN)?;
        let state = self.state(&format!("@ple:{prefix}"), 10, WIDTH as u64, false)?;
        let snapshot = self.state(&format!("@ple-snapshot:{prefix}"), 10, WIDTH as u64, false)?;
        let kept = self.state(&format!("@ple-rows:{prefix}"), VERIFY_MAX as u64, WIDTH as u64, false)?;
        let (pointers, kinds) = self.operands(operands)?;
        // SAFETY: `steps` rows of embeddings; the states are this device's; no rows out.
        check(unsafe {
            ffi::sd_ple_front(self.handle, pointers.as_ptr(), kinds.as_ptr(), state.pointer, snapshot.pointer, kept.pointer,
                              layer as u64, steps as u64, embeddings.as_ptr(), std::ptr::null_mut(), std::ptr::null_mut())
        })
        .map(drop)
    }

    /// After a partial acceptance: the PLE state back as [`Backend::ple_front`] snapshotted it, then the layer over the
    /// first rows' first `kept` rows (queued, not waited for).
    pub fn ple_replay(&mut self, prefix: &str, embeddings: &[f32], operands: &[Operand]) -> Result<()> {
        let steps = Self::rows(embeddings, HIDDEN)?;
        let state = self.state_entry(&format!("@ple:{prefix}"))?;
        let snapshot = self.state_entry(&format!("@ple-snapshot:{prefix}"))?;
        let kept = self.state_entry(&format!("@ple-rows:{prefix}"))?;
        let (pointers, kinds) = self.operands(operands)?;
        // SAFETY: `steps` rows of the embeddings; the states are this device's.
        check(unsafe {
            ffi::sd_ple_replay(self.handle, pointers.as_ptr(), kinds.as_ptr(), state.pointer, snapshot.pointer, kept.pointer,
                               steps as u64, embeddings.as_ptr())
        })
        .map(drop)
    }

    /// Keep the first `kept` tokens of the last verification of this span.
    pub fn verify_commit(&mut self, begin: usize, end: usize, kept: u64) -> Result<()> {
        // SAFETY: a live handle.
        check(unsafe { ffi::sd_verify_commit(self.handle, begin as u64, end as u64, kept) }).map(drop)
    }

    /// [`Backend::verify_commit`] that puts the states back to the first `kept` tokens even where every one was kept: a pass
    /// behind this one ran on them and is given up (pipelined verification, [`Backend::set_window`] first).
    pub fn verify_commit_forced(&mut self, begin: usize, end: usize, kept: u64) -> Result<()> {
        // SAFETY: a live handle.
        check(unsafe { ffi::sd_verify_commit_forced(self.handle, begin as u64, end as u64, kept) }).map(drop)
    }

    /// Pipelined verification on this device (CUDA's partially resident layers; before [`Backend::verify_reserve`]): `windows` a
    /// second window of DeltaNet snapshots for the pass behind one in flight, `freeze` the expert slots kept as they are.
    pub fn pipeline_setup(&mut self, windows: bool, freeze: bool, chain_vocabulary: bool) -> Result<()> {
        // SAFETY: a live handle.
        check(unsafe { ffi::sd_pipeline_setup(self.handle, u64::from(windows) | u64::from(freeze) << 1 | u64::from(chain_vocabulary) << 2) }).map(drop)
    }

    /// The expert slots held as they are, or let swap again (see [`Group::hold_slots`]).
    pub fn hold_slots(&mut self, held: bool) -> Result<()> {
        // SAFETY: a live handle.
        check(unsafe { ffi::sd_freeze_slots(self.handle, u64::from(held)) }).map(drop)
    }

    /// The window (0 or 1) of the pass this device runs or commits next (see [`Backend::pipeline_setup`]).
    pub fn set_window(&mut self, window: usize) -> Result<()> {
        // SAFETY: a live handle.
        check(unsafe { ffi::sd_set_window(self.handle, window as u64) }).map(drop)
    }

    /// Begin a front with fresh snapshot provenance for this window and sequence position.
    pub(crate) fn begin_verify_window(&mut self, window: usize, position: usize, rows: usize) -> Result<u64> {
        let mut epoch = 0;
        // SAFETY: a live handle and an output integer, owned by the front worker.
        check(unsafe { ffi::sd_verify_window_begin(self.handle, window as u64, position as u64, rows as u64, &mut epoch) })?;
        Ok(epoch)
    }

    /// End front tracking after the worker has joined, before ordinary model work resumes.
    pub(crate) fn end_verify_window(&mut self) -> Result<()> {
        let mut epoch = 0;
        // SAFETY: a live handle, with no worker accessing it. Zero rows closes the tracking session.
        check(unsafe { ffi::sd_verify_window_begin(self.handle, 0, 0, 0, &mut epoch) }).map(drop)
    }

    /// Recover the layers reached by this front once it has drained. None selects the replay fallback.
    pub(crate) fn restore_verify_window(&mut self, end: usize, epoch: u64, position: usize, rows: usize) -> Result<Option<u64>> {
        let mut touched = 0;
        // SAFETY: a live handle and output integer. The native side validates provenance before changing state.
        let result = check(unsafe { ffi::sd_verify_window_restore(self.handle, 0, end as u64, epoch, position as u64, rows as u64, &mut touched) })?;
        Ok((result == 0).then_some(touched))
    }

    /// Note what this device's layers' routes have observed (their scores and counts, before a speculative pass); [`Backend::usage_restore`]
    /// puts it back when the pass is given up.
    pub fn usage_mark(&mut self) -> Result<()> {
        // SAFETY: a live handle.
        check(unsafe { ffi::sd_hybrid_usage(self.handle, 0) }).map(drop)
    }

    /// What [`Backend::usage_mark`] noted, put back.
    pub fn usage_restore(&mut self) -> Result<()> {
        // SAFETY: a live handle.
        check(unsafe { ffi::sd_hybrid_usage(self.handle, 1) }).map(drop)
    }

    /// What tells a span running on this device to stop, from another thread ([`SpanAbort::raise`]): honoured by [`Backend::verify_span`] alone (a
    /// span run by any other call ignores it).
    pub fn span_abort(&self) -> SpanAbort {
        // SAFETY: a live handle; the flag comes back with a reference of its own, which the handle gives back when it is dropped.
        SpanAbort(std::ptr::NonNull::new(unsafe { ffi::sd_abort_flag(self.handle) }).expect("a device has a stop flag"))
    }

    /// The head's mixing and vocabulary rows: each row's first maximum, and when asked its
    /// logits (`top` 0) or its `top` greatest (at most 64), and its probability.
    #[allow(clippy::too_many_arguments)]
    pub fn output_head(&mut self, operands: &[Operand], values: &[f32], logits: bool, top: usize, confidence: bool,
                       split: Option<(u64, *mut c_void)>) -> Result<Head> {
        let steps = Self::rows(values, WIDTH)?;
        self.output_head_rows(operands, Rows::Host(values), steps, logits, top, confidence, split).map(|(head, _)| head)
    }

    /// [`Backend::output_head`] of `steps` rows from the host or from a layer's workspace ([`Rows::Layer`]: the last span of a
    /// chained verification), those rows handed back with the head's, in its one wait.
    #[allow(clippy::too_many_arguments)]
    pub fn output_head_rows(&mut self, operands: &[Operand], rows: Rows, steps: usize, logits: bool, top: usize, confidence: bool,
                            split: Option<(u64, *mut c_void)>) -> Result<(Head, Vec<f32>)> {
        if !(1..=VERIFY_MAX).contains(&steps) || matches!(rows, Rows::Host(values) if values.len() != steps * WIDTH) {
            return Err("invalid Straydog output head rows".into());
        }
        let vocabulary = operands.get(3).map_or(0, |operand| operand.rows);
        if operands.len() != 4 || operands[3].cols != HIDDEN as u64 || !(1..=VOCABULARY).contains(&vocabulary)
            || split.is_some_and(|(split, _)| split == 0 || split >= vocabulary)
        {
            return Err("invalid Straydog output head operands".into());
        }
        let (pointers, kinds) = self.operands(operands)?;
        if top > 64 {
            return Err("invalid Straydog output head operands".into());
        }
        let mut tokens = vec![0i32; steps];
        let top = if logits { top } else { 0 };
        let mut scores = (logits && top == 0).then(|| vec![0f32; steps * vocabulary as usize]);
        let target = scores.as_mut().map_or(std::ptr::null_mut(), |scores| scores.as_mut_ptr());
        let mut best = vec![0f32; steps * 2 * top];
        let mut chosen = confidence.then(|| vec![0f32; steps]);
        let probabilities = chosen.as_mut().map_or(std::ptr::null_mut(), |chosen| chosen.as_mut_ptr());
        let (input, layer) = match rows {
            Rows::Host(values) => (values.as_ptr(), 0),
            Rows::Layer(layer) => (std::ptr::null(), layer as u64),
        };
        let mut hidden = if matches!(rows, Rows::Layer(_)) { vec![0f32; steps * WIDTH] } else { Vec::new() };
        // SAFETY: four operands; `steps` rows in; tokens and optional logits and probabilities sized above.
        check(unsafe {
            match split {
                None => ffi::sd_output_head(self.handle, pointers.as_ptr(), kinds.as_ptr(), steps as u64, vocabulary,
                                            input, tokens.as_mut_ptr(), target, probabilities, top as u64,
                                            best.as_mut_ptr(), layer, hidden.as_mut_ptr()),
                Some((split, peer)) => ffi::sd_output_head_split(self.handle, pointers.as_ptr(), kinds.as_ptr(),
                                                                 steps as u64, vocabulary, split, peer,
                                                                 input, tokens.as_mut_ptr(), target,
                                                                 probabilities, top as u64, best.as_mut_ptr(), layer,
                                                                 hidden.as_mut_ptr()),
            }
        })?;
        let scores = if top > 0 {
            Some(Scores::Top(best.chunks_exact(2 * top).map(|row| top_pairs(row, top)).collect()))
        } else {
            scores.map(Scores::Logits)
        };
        if !hidden.is_empty() {
            Self::finite(&hidden, "decoder state")?;
        }
        Ok(((tokens, scores, chosen), hidden))
    }

    /// MTP layer inputs from token embeddings (rows of 2560) and backbone hidden rows.
    pub fn mtp_prologue(&mut self, operands: &[Operand], embeddings: &[f32], hidden: &[f32]) -> Result<Vec<f32>> {
        let steps = hidden.len() / WIDTH;
        if !hidden.len().is_multiple_of(WIDTH) || !(1..=512).contains(&steps) || embeddings.len() != steps * HIDDEN
            || operands.len() != 4
        {
            return Err("invalid Straydog MTP prologue".into());
        }
        let (pointers, kinds) = self.operands(operands)?;
        let mut output = vec![0f32; hidden.len()];
        // SAFETY: `steps` rows of each array.
        check(unsafe {
            ffi::sd_mtp_prologue(self.handle, pointers.as_ptr(), kinds.as_ptr(), steps as u64, embeddings.as_ptr(),
                                 hidden.as_ptr(), output.as_mut_ptr())
        })?;
        Ok(output)
    }

    /// [`Backend::mtp_prologue`] and then the MTP layer `layer` on its rows, which stay on the device: no copy of them to the host and back.
    /// `steps` of 2 to 512.
    pub fn mtp_prologue_span(&mut self, operands: &[Operand], embeddings: &[f32], hidden: &[f32], layer: usize, position: u64) -> Result<()> {
        let steps = hidden.len() / WIDTH;
        if !hidden.len().is_multiple_of(WIDTH) || !(2..=512).contains(&steps) || steps as u64 > self.prefill_capacity
            || embeddings.len() != steps * HIDDEN || operands.len() != 4 || layer >= 49 || position > 262144 - steps as u64
            || !hidden.iter().all(|value| value.is_finite())
        {
            return Err("invalid Straydog MTP prologue span".into());
        }
        let (pointers, kinds) = self.operands(operands)?;
        // SAFETY: `steps` rows of each array; the layer and its capacity checked natively.
        check(unsafe {
            ffi::sd_mtp_prologue_span(self.handle, pointers.as_ptr(), kinds.as_ptr(), steps as u64, embeddings.as_ptr(), hidden.as_ptr(),
                                      layer as u64, position)
        }).map(drop)
    }

    /// One drafting step on this device: the MTP layer's prologue over `embeddings` and the hidden rows, the layer, and
    /// (with the head's four operands after the prologue's four) the vocabulary head on the layer's last row, in one
    /// call with no wait on the host between them. The hidden rows are `hidden`, or (`None`) the last of the
    /// `previous` rows the layer's last step left in its workspace. The head's token and its probability come back.
    #[allow(clippy::too_many_arguments)]
    pub fn draft_step(&mut self, operands: &[Operand], layer: usize, position: u64, embeddings: &[f32], hidden: Option<&[f32]>,
                      previous: u64, split: Option<(u64, *mut c_void)>, top: usize) -> Result<Option<Draft>> {
        let steps = hidden.map_or(1, |hidden| hidden.len() / WIDTH);
        let head = operands.len() == 8;
        let vocabulary = operands.get(7).map_or(0, |operand| operand.rows);
        if (operands.len() != 4 && !head) || hidden.is_some_and(|hidden| !hidden.len().is_multiple_of(WIDTH))
            || !(1..=VERIFY_MAX).contains(&steps) || embeddings.len() != steps * HIDDEN
            || position > 262144 - steps as u64 || hidden.is_none() && !(1..=VERIFY_MAX as u64).contains(&previous)
            || hidden.is_some_and(|hidden| !hidden.iter().all(|value| value.is_finite()))
            || head && (operands[7].cols != HIDDEN as u64 || !(1..=VOCABULARY).contains(&vocabulary)
                        || split.is_some_and(|(split, _)| split == 0 || split >= vocabulary))
        {
            return Err("invalid Straydog drafting step".into());
        }
        let (pointers, kinds) = self.operands(operands)?;
        let (mut token, mut confidence) = (0i32, 0f32);
        let (split, peer) = split.map_or((0, std::ptr::null_mut()), |(split, peer)| (split, peer));
        let top = if head { top } else { 0 };
        let mut best = vec![0f32; 2 * top];
        // SAFETY: four operands of the prologue and, with a head, four of the head; `steps` rows of each array; `top` pairs.
        check(unsafe {
            ffi::sd_draft_step(self.handle, pointers.as_ptr(), kinds.as_ptr(), layer as u64, position, steps as u64,
                               embeddings.as_ptr(), hidden.map_or(std::ptr::null(), <[f32]>::as_ptr), previous,
                               if head { pointers[4..].as_ptr() } else { std::ptr::null() },
                               if head { kinds[4..].as_ptr() } else { std::ptr::null() }, vocabulary, split, peer,
                               &mut token, &mut confidence, top as u64, best.as_mut_ptr())
        })?;
        if !head {
            return Ok(None);
        }
        Self::finite(&[confidence], "draft probability")?;
        Ok(Some(Draft { token, confidence, top: top_pairs(&best, top) }))
    }

    /// Rows `first..first + count` of the rows `layer`'s last drafting step left in its workspace: the drafter's own hidden states.
    pub fn draft_rows(&mut self, layer: usize, first: usize, count: usize) -> Result<Vec<f32>> {
        if count == 0 || first.checked_add(count).is_none_or(|end| end > VERIFY_MAX) {
            return Err("invalid Straydog drafting rows".into());
        }
        let mut rows = vec![0f32; count * WIDTH];
        // SAFETY: a live handle; `count` rows of WIDTH floats are written.
        check(unsafe { ffi::sd_draft_rows(self.handle, layer as u64, first as u64, count as u64, rows.as_mut_ptr()) })?;
        Self::finite(&rows, "draft rows")?;
        Ok(rows)
    }

    /// [`Backend::draft_step`]'s prologue and MTP layer (`operands`: the prologue's four) queued with nothing waited for, on a
    /// layer in parts: the group queues both devices' before [`Backend::draft_head`].
    pub fn draft_queue(&mut self, operands: &[Operand], layer: usize, position: u64, embeddings: &[f32], hidden: Option<&[f32]>,
                       previous: u64) -> Result<()> {
        let steps = hidden.map_or(1, |hidden| hidden.len() / WIDTH);
        if operands.len() != 4 || hidden.is_some_and(|hidden| !hidden.len().is_multiple_of(WIDTH))
            || !(1..=VERIFY_MAX).contains(&steps) || embeddings.len() != steps * HIDDEN
            || position > 262144 - steps as u64 || hidden.is_none() && !(1..=VERIFY_MAX as u64).contains(&previous)
            || hidden.is_some_and(|hidden| !hidden.iter().all(|value| value.is_finite()))
        {
            return Err("invalid Straydog drafting step".into());
        }
        let (pointers, kinds) = self.operands(operands)?;
        // SAFETY: the prologue's four operands; `steps` rows of each array.
        check(unsafe {
            ffi::sd_draft_queue(self.handle, pointers.as_ptr(), kinds.as_ptr(), layer as u64, position, steps as u64,
                                embeddings.as_ptr(), hidden.map_or(std::ptr::null(), <[f32]>::as_ptr), previous)
        })
        .map(drop)
    }

    /// The head (`operands`: its four) on row `row` of the rows [`Backend::draft_queue`] left in `layer`'s workspace: the
    /// draft's token and its probability. A split call requires exclusive ownership of the actual peer Backend too;
    /// the native operation mutates its scratch, staging and link state.
    pub fn draft_head(&mut self, operands: &[Operand], layer: usize, row: u64, split: Option<(u64, *mut c_void)>, top: usize)
                      -> Result<Draft> {
        let vocabulary = operands.get(3).map_or(0, |operand| operand.rows);
        if operands.len() != 4 || operands[3].cols != HIDDEN as u64 || !(1..=VOCABULARY).contains(&vocabulary)
            || row >= VERIFY_MAX as u64 || split.is_some_and(|(split, _)| split == 0 || split >= vocabulary)
        {
            return Err("invalid Straydog drafting head".into());
        }
        let (pointers, kinds) = self.operands(operands)?;
        let (mut token, mut confidence) = (0i32, 0f32);
        let (split, peer) = split.map_or((0, std::ptr::null_mut()), |(split, peer)| (split, peer));
        let mut best = vec![0f32; 2 * top];
        // SAFETY: the head's four operands; one token and probability out, `top` pairs.
        check(unsafe {
            ffi::sd_draft_head(self.handle, pointers.as_ptr(), kinds.as_ptr(), layer as u64, row, vocabulary, split, peer,
                               &mut token, &mut confidence, top as u64, best.as_mut_ptr())
        })?;
        Self::finite(&[confidence], "draft probability")?;
        Ok(Draft { token, confidence, top: top_pairs(&best, top) })
    }

    /// Drain queued drafting work when the request fails before its head runs.
    pub(crate) fn draft_drain(&mut self) -> Result<()> {
        // SAFETY: this Backend exclusively owns its live device and every stream being drained.
        check(unsafe { ffi::sd_draft_drain(self.handle) }).map(drop)
    }

    pub(crate) fn draft_vocabulary_info(&self, vocabulary: u64, top: u64) -> Result<(u64, u64, u64)> {
        let (mut rows, mut extras, mut read_rows) = (0, 0, 0);
        // SAFETY: a live device and three output counters; the query reads native metadata only.
        check(unsafe { ffi::sd_draft_vocabulary_info(self.handle, vocabulary, top, &mut rows, &mut extras, &mut read_rows) })?;
        Ok((rows, extras, read_rows))
    }

    pub(crate) fn head_timing_enable(&mut self, enabled: bool) -> Result<()> {
        // SAFETY: this Backend exclusively owns its device; native timing requires explicit profiling outside capture.
        check(unsafe { ffi::sd_head_timing_enable(self.handle, c_int::from(enabled)) }).map(drop)
    }

    pub(crate) fn head_timing(&self) -> Result<([u64; 2], [f64; 6])> {
        let (mut calls, mut milliseconds) = ([0; 2], [0.0; 6]);
        // SAFETY: two call counters and the six timing accumulators defined in the native header.
        check(unsafe { ffi::sd_head_timing_read(self.handle, calls.as_mut_ptr(), milliseconds.as_mut_ptr()) })?;
        Ok((calls, milliseconds))
    }

    /// A draft's vocabulary when the head is split (see `sd_draft_vocabulary`): `head`'s rows [0, rows) and the rows of `tokens`
    /// (each at least `rows`), after the ones given before unless `reset`.
    pub fn draft_vocabulary(&mut self, head: &Operand, rows: u64, tokens: &[u32], reset: bool) -> Result<()> {
        let entry = self.prepare(head)?;
        let tokens: Vec<i32> = tokens.iter().map(|token| *token as i32).collect();
        // SAFETY: `tokens` holds `count` ids; the native side checks the head allocation and every id.
        check(unsafe {
            ffi::sd_draft_vocabulary(self.handle, entry.pointer, entry.kind, head.rows, rows, tokens.as_ptr(), tokens.len() as u64,
                                     c_int::from(reset))
        })
        .map(drop)
    }

    /// Feed the MTP layer one batch of prompt pairs, the hidden rows coming from `stash`'s
    /// decoder workspace (see `sd_mtp_prompt_rows`).
    #[allow(clippy::too_many_arguments)]
    pub fn mtp_prompt_rows(&mut self, stash: &Backend, operands: &[Operand], stash_layer: usize, first: usize,
                           count: usize, previous: Option<&[f32]>, embeddings: &[f32], position: u64, layer: usize)
                           -> Result<()> {
        if count == 0 || count > 512 || embeddings.len() != count * HIDDEN || operands.len() != 4
            || previous.is_some_and(|row| row.len() != WIDTH)
        {
            return Err("invalid Straydog MTP prompt rows".into());
        }
        let (pointers, kinds) = self.operands(operands)?;
        // SAFETY: `count` embedding rows, one previous row or none; the native side checks both
        // workspaces and the operands.
        check(unsafe {
            ffi::sd_mtp_prompt_rows(self.handle, pointers.as_ptr(), kinds.as_ptr(), stash.handle, stash_layer as u64,
                                    first as u64, count as u64, previous.map_or(std::ptr::null(), <[f32]>::as_ptr),
                                    embeddings.as_ptr(), position, layer as u64)
        })?;
        Ok(())
    }

    /// PLE for up to four rows with the one-row arithmetic (speculative verification).
    pub fn ple_rows(&mut self, prefix: &str, values: &[f32], embeddings: &[f32], operands: &[Operand]) -> Result<Vec<f32>> {
        let steps = Self::rows(values, WIDTH)?;
        if Self::rows(embeddings, HIDDEN)? != steps {
            return Err("invalid Straydog speculative rows".into());
        }
        let state = self.state_entry(&format!("@ple:{prefix}"))?;
        let (pointers, kinds) = self.operands(operands)?;
        let mut output = vec![0f32; values.len()];
        // SAFETY: `steps` rows of each array; the state is this device's.
        check(unsafe {
            ffi::sd_ple_rows(self.handle, pointers.as_ptr(), kinds.as_ptr(), state.pointer, steps as u64,
                             embeddings.as_ptr(), values.as_ptr(), output.as_mut_ptr())
        })?;
        Ok(output)
    }

    /// Copy one state allocation onto another of the same geometry (made on first use).
    pub fn copy_state(&mut self, target: &str, source: &str) -> Result<()> {
        let source = self.state_entry(source)?;
        let target = self.state(target, source.rows, source.cols, false)?;
        // SAFETY: two allocations of this device with the same size.
        check(unsafe { ffi::sd_copy_allocation(self.handle, target.pointer, source.pointer) }).map(drop)
    }

    /// Start a new sequence: zero the recurrent state. K/V and the indexer are read only at
    /// positions already written in the sequence (as a checkpoint restore relies on), so their
    /// gigabytes stay as they are.
    pub fn reset_state(&mut self) -> Result<()> {
        for (key, entry) in &self.states {
            if RECURRENT.iter().any(|prefix| key.starts_with(prefix)) {
                // SAFETY: an allocation of this device.
                check(unsafe { ffi::sd_zero(self.handle, entry.pointer) })?;
            }
        }
        Ok(())
    }

    /// `count` page-locked host copies of the recurrent state (DeltaNet, its convolution, PLE
    /// history); their bytes. K/V and the indexer are indexed by position and need none.
    pub fn reserve_checkpoints(&mut self, count: usize) -> Result<u64> {
        let keys: Vec<&String> =
            self.states.keys().filter(|key| RECURRENT.iter().any(|prefix| key.starts_with(prefix))).collect();
        self.checkpoint_states = keys.iter().map(|key| self.states[*key].pointer).collect();
        let size: u64 = keys.iter().map(|key| self.states[*key].rows * self.states[*key].cols * 4).sum();
        self.checkpoints.clear();
        self.capture = None;
        self.checkpoint_bytes = size;
        if !self.checkpoint_states.is_empty() {
            // (and one more, the spare a prompt batch's capture fills)
            for _ in 0..=count {
                // SAFETY: a live handle.
                self.checkpoints.push(pointer(unsafe { ffi::sd_checkpoint_buffer(self.handle, size) })?);
            }
            self.capture = self.checkpoints.pop();
        }
        Ok(size * (self.checkpoints.len() + usize::from(self.capture.is_some())) as u64)
    }

    /// The next prompt batch also leaves its recurrent states after its row `row` (0 < row < the batch's rows) in the spare checkpoint buffer,
    /// as [`Backend::checkpoint`] would after a batch that ended there (sd_capture_at); 0 takes it back. Nothing on a device with no recurrent
    /// state.
    pub fn capture_at(&mut self, row: u64) -> Result<()> {
        let Some(buffer) = self.capture else { return Ok(()) };
        let (states, count, buffer) = if row == 0 { (std::ptr::null(), 0, std::ptr::null_mut()) }
                                      else { (self.checkpoint_states.as_ptr(), self.checkpoint_states.len() as u64, buffer) };
        // SAFETY: the states and the buffer were reserved together on this device (or none, to take it back).
        check(unsafe { ffi::sd_capture_at(self.handle, row, states, count, buffer) })?;
        Ok(())
    }

    /// A layer-order pass's capture (set by [`Backend::capture_at`] with a row no batch reaches): `layer`'s recurrent states now, its chunk
    /// having ended at the captured position.
    pub fn capture_layer_now(&mut self, layer: usize) -> Result<()> {
        if self.capture.is_none() { return Ok(()); }
        // (its DeltaNet and convolution states, and the PLE history where the layer has it: every recurrent state a checkpoint takes)
        let states: Vec<*mut c_void> = RECURRENT.iter().filter_map(|kind| self.states.get(&format!("{kind}blk.{layer}.")))
            .map(|entry| entry.pointer).collect();
        if states.is_empty() { return Ok(()); }
        // SAFETY: a live handle; the states are this device's, taken by the capture where it reserved them.
        check(unsafe { ffi::sd_capture_states_now(self.handle, states.as_ptr(), states.len() as u64) }).map(drop)
    }

    /// Whether the capture set by [`Backend::capture_at`] has copied every state it was to (a batch read another way copies none).
    pub fn capture_complete(&self) -> bool {
        // SAFETY: a live handle.
        self.capture.is_none() || unsafe { ffi::sd_capture_done(self.handle) } == self.checkpoint_states.len() as u64
    }

    /// Whether a prompt batch can take a checkpoint inside itself here: a spare buffer, or no recurrent state to take.
    pub fn can_capture(&self) -> bool {
        self.capture.is_some() || self.checkpoint_states.is_empty()
    }

    /// What the last capture filled becomes checkpoint `slot`: the spare buffer and the slot's trade places (the copies into it are on the
    /// stream before anything that reads the slot).
    pub fn adopt_capture(&mut self, slot: usize) -> Result<()> {
        if let (Some(capture), Some(held)) = (self.capture.as_mut(), self.checkpoints.get_mut(slot)) {
            std::mem::swap(capture, held);
        }
        Ok(())
    }

    /// Checkpoint `to` holds what checkpoint `from` holds (on the host, once the stream's copies into `from` are done).
    pub fn clone_checkpoint(&mut self, from: usize, to: usize) -> Result<()> {
        if let (Some(&from), Some(&to)) = (self.checkpoints.get(from), self.checkpoints.get(to)) {
            // SAFETY: two checkpoint buffers of this device.
            check(unsafe { ffi::sd_checkpoint_clone(self.handle, from, to) })?;
        }
        Ok(())
    }

    /// Bytes [`save_positions`](Self::save_positions) copies per position.
    pub fn position_bytes(&self) -> u64 {
        self.states.keys().map(|key| {
            if key.starts_with("@qsa:") { self.kv_planes(key) * kv_row_floats() * 4 } else if key.starts_with("@indexer:") { 128 } else { 0 }
        }).sum()
    }

    /// The planes of a layer's K/V (each K/V head's keys, then each one's values): a part's two, a whole layer's four.
    fn kv_planes(&self, key: &str) -> u64 {
        if (key.ends_with(":blk.48.") && !self.mtp_parts) || self.parts == 1 { 4 } else { 4 / self.parts }
    }

    /// This device's part of every Qwen3.8 layer (the MTP layer too with `mtp_parts`), of `parts` (sd_qwen_parts): before any
    /// of its layer states are planned.
    pub fn set_parts(&mut self, parts: u64, part: u64) -> Result<()> {
        if !self.states.is_empty() || !(1..=2).contains(&parts) || part >= parts {
            return Err("invalid Straydog layer parts".into());
        }
        // SAFETY: a live handle.
        check(unsafe { ffi::sd_qwen_parts(self.handle, parts) })?;
        (self.parts, self.part) = (parts, part);
        Ok(())
    }

    /// What a later sequence overwrites from position `from` up to `to`, copied out: each
    /// attention layer's K/V rows (of its four planes), and its indexer's pooled blocks (from the block holding `from`)
    /// with, if `history`, its rolling history. [`restore_positions`](Self::restore_positions)
    /// puts them back.
    pub fn save_positions(&mut self, from: u64, to: u64, history: bool) -> Result<Vec<StatePart>> {
        let parts = self.position_parts(from, to, history);
        self.copy_out(parts)
    }

    /// The parts [`save_positions`](Self::save_positions) copies, before any is: where each is and how big, in the states' order.
    fn position_parts(&self, from: u64, to: u64, history: bool) -> Vec<StatePart> {
        if from >= to {
            return Vec::new();
        }
        let mut parts = Vec::new();
        for (key, entry) in &self.states {
            let floats = entry.rows * entry.cols;
            if key.starts_with("@qsa:") {
                // Four planes (each head's keys, then each head's values; a part's two), a position's kv_row_floats() a row.
                let planes = self.kv_planes(key);
                let context = entry.rows / planes;
                parts.push(StatePart { key: key.clone(), offset: from * kv_row_floats(), pitch: context * kv_row_floats(),
                                       width: (to - from) * kv_row_floats(),
                                       height: planes, first: from, data: Vec::new(), device: None });
            } else if key.starts_with("@indexer:") {
                let pool = (floats - INDEX_HISTORY) / 128;
                let (first, last) = (from / 4, to.div_ceil(4));
                parts.push(StatePart { key: key.clone(), offset: first, pitch: pool, width: last - first, height: 128, first: from,
                                       data: Vec::new(), device: None });
                if history {
                    parts.push(StatePart { key: key.clone(), offset: 128 * pool, pitch: INDEX_HISTORY, width: INDEX_HISTORY, height: 1, first: from,
                                           data: Vec::new(), device: None });
                }
            }
        }
        parts
    }

    /// A saved history's place after the K/V grew to `capacity` positions: the indexer keeps it after its blocks.
    pub fn move_history(parts: &mut [StatePart], capacity: u64) {
        for part in parts {
            part.offset = 128 * (capacity / 4 + 1);
        }
    }

    /// The indexers' rolling pooling history alone, copied out as
    /// [`save_positions`](Self::save_positions) copies a range's with `history` and restored the
    /// same way: a parked sequence's, taken when it departs, before a later prompt's prefill
    /// changes it.
    /// `layer` ("blk.48.") keeps one layer's alone.
    pub fn save_history(&mut self, layer: Option<&str>) -> Result<Vec<StatePart>> {
        let parts = self.history_parts(layer);
        self.copy_out(parts)
    }

    /// The parts [`save_history`](Self::save_history) copies, before any is.
    fn history_parts(&self, layer: Option<&str>) -> Vec<StatePart> {
        let mut parts = Vec::new();
        for (key, entry) in &self.states {
            if key.starts_with("@indexer:") && layer.is_none_or(|layer| key.ends_with(layer)) {
                let pool = (entry.rows * entry.cols - INDEX_HISTORY) / 128;
                parts.push(StatePart { key: key.clone(), offset: 128 * pool, pitch: INDEX_HISTORY, width: INDEX_HISTORY, height: 1, first: 0,
                                       data: Vec::new(), device: None });
            }
        }
        parts
    }

    /// Copy `parts` out of their states: into VRAM when the budget has room, else host memory.
    fn copy_out(&mut self, mut parts: Vec<StatePart>) -> Result<Vec<StatePart>> {
        if parts.is_empty() {
            return Ok(parts);
        }
        // In VRAM when the budget has room: a copy on the device. The host copy of a 20K-token
        // Qwen3.8 conversation (~0.5 GB a device, into pageable memory, device after device) held
        // the next prompt's first token back by ~0.12 s.
        // A few kilobytes (rolling histories) go to host memory: a VRAM allocation and its
        // release cost more than their copy.
        let floats: u64 = parts.iter().map(|part| part.width * part.height).sum();
        let (used, budget) = self.budget_memory()?;
        let in_vram = floats * 4 > HOST_COPY_BYTES && used + floats * 4 + PARK_MARGIN <= budget;
        let copied = (|| {
            for part in &mut parts {
                let count = part.width * part.height;
                if in_vram {
                    part.device = Some(self.buffer_unset(count * 4)?);
                    self.state_copy(part, true)?;
                } else {
                    // (a run of a parked sequence's positions is hundreds of MB: a machine short of memory refuses it, which the request survives)
                    part.data = (!copy_refused(count * 4)).then(|| zeroed_floats(count as usize)).flatten().ok_or(HOST_NO_MEMORY)?;
                    // (the driver stages a copy into pageable memory through buffers of its own, which it may fail to get as well)
                    self.state_copy(part, true).map_err(|error| if error.contains("out of memory") { HOST_NO_MEMORY.to_string() } else { error })?;
                }
            }
            Ok(())
        })();
        match copied {
            Ok(()) => Ok(parts),
            Err(error) => {
                // (the error is the copy's: a failed release behind it is not reported)
                let _ = self.release_positions(parts);
                Err(error)
            }
        }
    }

    /// Diagnostics: digests of the sequence state that is valid below position `to`, one line a
    /// part ("<state> <part> <sha256>"): each attention layer's K/V rows below it (of its four
    /// planes) in runs of 256 positions and its last 8 rows one by one, each indexer's complete
    /// pooled blocks below it (runs, then its last 4 blocks) and the inputs of its rolling
    /// history from the last block boundary, and each recurrent state. Never the rows above, the
    /// scratch states or the parked copies, nor two kinds of bytes a sequence leaves that
    /// nothing reads before rewriting them:
    /// - the MTP layer's (layer 48's) row `to - 1`: its rows are pairs, a position's hidden
    ///   state with the token after it, and that token is not in the sequence yet. The next
    ///   prompt writes its pairs from the row before it (`first = start - 1` in model.rs
    ///   mtp_prompt :1196, mtp_prompt_resident :1145, mtp_prompt_kept :1171; a one-token
    ///   prompt through them too, :998-1002; inside a pipelined prompt from the row kept on
    ///   the MTP layer's device, kept_hidden), and a decode's first draft catches up from there
    ///   (mtp_position, model.rs:1389), before attending.
    /// - the rolling history's inputs below the last block boundary (another block's, perhaps
    ///   another sequence's): pooling reads it only for positions from the boundary of the
    ///   block being completed up to where the batch starts (qsa_pool, gpu/sparse_attention.hpp
    ///   :53-60; qsa_pool_one, gpu/qsa_decode.hpp:3-9, the block's earlier inputs).
    pub fn state_digest(&mut self, to: u64) -> Result<Vec<String>> {
        use sha2::Digest;
        // (K/V rows and pooled blocks in runs of this many positions, to tell where they differ)
        const RUN: u64 = 256;
        let mut parts = Vec::new();
        for (key, entry) in &self.states {
            let floats = entry.rows * entry.cols;
            let to = if key.ends_with(":blk.48.") { to.saturating_sub(1) } else { to };
            let part = |offset, pitch, width, height| StatePart { key: key.clone(), offset, pitch, width, height, first: 0,
                                                               data: Vec::new(), device: None };
            if key.starts_with("@qsa:") {
                let planes = self.kv_planes(key);
                for low in (0..to).step_by(RUN as usize) {
                    let high = (low + RUN).min(to);
                    parts.push((format!("{key} rows {low}..{high}"),
                                part(low * kv_row_floats(), entry.rows / planes * kv_row_floats(), (high - low) * kv_row_floats(), planes)));
                }
                // (and the last few one by one: where a sequence's writes end)
                for row in to.saturating_sub(8)..to {
                    parts.push((format!("{key} row {row}"), part(row * kv_row_floats(), entry.rows / planes * kv_row_floats(), kv_row_floats(), planes)));
                }
            } else if key.starts_with("@indexer:") {
                let pool = (floats - INDEX_HISTORY) / 128;
                for low in (0..to / 4).step_by((RUN / 4) as usize) {
                    let high = (low + RUN / 4).min(to / 4);
                    parts.push((format!("{key} blocks {low}..{high}"), part(low, pool, high - low, 128)));
                }
                for block in (to / 4).saturating_sub(4)..to / 4 {
                    parts.push((format!("{key} block {block}"), part(block, pool, 1, 128)));
                }
                for position in to / 4 * 4..to {
                    parts.push((format!("{key} history {position}"), part(128 * pool + position % INDEX_HISTORY_ROWS * 128, 128, 128, 1)));
                }
            } else if RECURRENT.iter().any(|prefix| key.starts_with(prefix)) {
                parts.push((key.clone(), part(0, floats, floats, 1)));
            }
        }
        let mut digests = Vec::with_capacity(parts.len());
        for (label, mut part) in parts {
            part.data = vec![0f32; (part.width * part.height) as usize];
            self.state_copy(&mut part, true)?;
            digests.push(format!("{label} {:x}", sha2::Sha256::digest(bytemuck_bytes(&part.data))));
        }
        Ok(digests)
    }

    /// Put parts [`save_positions`](Self::save_positions) copied out back where they were.
    pub fn restore_positions(&mut self, parts: &mut [StatePart]) -> Result<()> {
        parts.iter_mut().try_for_each(|part| self.state_copy(part, false))
    }

    /// Free the VRAM of parts [`save_positions`](Self::save_positions) copied out (host parts
    /// free themselves).
    pub fn release_positions(&mut self, parts: Vec<StatePart>) -> Result<()> {
        // Every part, a failed one too (the first error returned).
        let mut result = Ok(());
        for buffer in parts.into_iter().filter_map(|part| part.device) {
            let released = self.release_buffer(buffer);
            if result.is_ok() {
                result = released;
            }
        }
        result
    }

    fn state_copy(&mut self, part: &mut StatePart, save: bool) -> Result<()> {
        let entry = self.states.get(&part.key).ok_or("no such Straydog state")?;
        let count = part.width * part.height;
        let copy: *mut f32 = match &part.device {
            Some(buffer) if buffer.bytes == count * 4 => buffer.base().cast(),
            None if part.data.len() as u64 == count => part.data.as_mut_ptr(),
            _ => return Err("a Straydog state part of the wrong size".into()),
        };
        // SAFETY: an allocation of this device and a device or host buffer of width × height
        // floats (the native side checks the runs against the allocation).
        check(unsafe {
            ffi::sd_state_copy(self.handle, entry.pointer, part.offset, part.pitch, part.width, part.height, copy,
                               part.first, c_int::from(save))
        }).map(drop)
    }

    pub fn checkpoint(&mut self, slot: usize, save: bool) -> Result<()> {
        if let Some(buffer) = self.checkpoints.get(slot) {
            // SAFETY: the states and buffer were reserved together on this device.
            check(unsafe {
                ffi::sd_checkpoint_copy(self.handle, c_int::from(save), self.checkpoint_states.as_ptr(),
                                        self.checkpoint_states.len() as u64, *buffer)
            })?;
        }
        Ok(())
    }

    // ---- a prefix's state, to bytes and back (see `Model::export_prefix`) ----

    /// The bytes of a recurrent checkpoint: none on a device with no recurrent state.
    fn recurrent_bytes(&self) -> u64 {
        if self.checkpoints.is_empty() { 0 } else { self.checkpoint_bytes }
    }

    /// Which recurrent states, of which device, a checkpoint's bytes are of.
    fn recurrent_tag(&self, device: usize) -> u64 {
        let states: Vec<String> = self.states.iter().filter(|(key, _)| RECURRENT.iter().any(|prefix| key.starts_with(prefix)))
            .map(|(key, entry)| format!("{key}={}", entry.rows * entry.cols * 4)).collect();
        section_tag(&format!("{device}|recurrent|{}", states.join(",")))
    }

    /// What a part of a prefix is of: a layer's K/V, its indexer's pooled blocks or its indexer's history, on this device.
    fn part_tag(device: usize, part: &StatePart) -> u64 {
        let kind = if part.key.starts_with("@qsa:") { "kv" } else if part.height == 1 { "history" } else { "pool" };
        section_tag(&format!("{device}|{}|{kind}", part.key))
    }

    /// This device's sections of a prefix of `tokens` positions (`device` is its place in the group), each as (a tag for what it is, its bytes): the
    /// recurrent state of a checkpoint, then the K/V and the indexer's blocks of positions `0..tokens`, then, with `history`, the MTP layer's
    /// indexer's rolling history.
    pub fn prefix_sections(&self, device: usize, tokens: u64, history: bool) -> Vec<(u64, u64)> {
        let mut sections = vec![(self.recurrent_tag(device), self.recurrent_bytes())];
        let kept = if history { self.history_parts(Some("blk.48.")) } else { Vec::new() };
        sections.extend(self.position_parts(0, tokens, false).iter().chain(&kept)
            .map(|part| (Self::part_tag(device, part), part.width * part.height * 4)));
        sections
    }

    /// Append this device's sections of a prefix to `out`, in the order of [`prefix_sections`](Self::prefix_sections): the recurrent state
    /// that checkpoint `slot` holds, the positions `0..tokens` as the device holds them now (a part at a time: the copy is never held
    /// twice), and the indexer's history a checkpoint kept (`kept`, in host memory: the few kilobytes `copy_out` leaves there).
    pub fn export_prefix(&mut self, slot: usize, tokens: u64, kept: &[StatePart], out: &mut Vec<u8>) -> Result<()> {
        if !self.checkpoints.is_empty() {
            let buffer = *self.checkpoints.get(slot).ok_or("no such Straydog checkpoint slot")?;
            // SAFETY: a page-locked buffer of `checkpoint_bytes` bytes, reserved with the device; the copy that filled it was synchronized.
            out.extend_from_slice(unsafe { std::slice::from_raw_parts(buffer.cast::<u8>(), self.checkpoint_bytes as usize) });
        }
        for mut part in self.position_parts(0, tokens, false) {
            part.data = vec![0f32; (part.width * part.height) as usize];
            self.state_copy(&mut part, true)?;
            out.extend_from_slice(bytemuck_bytes(&part.data));
        }
        for part in kept {
            if part.device.is_some() {
                return Err("a Straydog checkpoint's history is not in host memory".into());
            }
            out.extend_from_slice(bytemuck_bytes(&part.data));
        }
        Ok(())
    }

    /// This device's parts of a prefix of `tokens` positions with no data yet, to be filled by [`fill_parts`](Self::fill_parts): the K/V's and
    /// the indexer's blocks of positions `0..tokens`, and, with `history`, the MTP layer's indexer history.
    pub fn prefix_templates(&self, tokens: u64, history: bool) -> (Vec<StatePart>, Vec<StatePart>) {
        (self.position_parts(0, tokens, false), if history { self.history_parts(Some("blk.48.")) } else { Vec::new() })
    }

    /// The bytes of this device's recurrent state in a prefix (none on a device that has none).
    pub fn recurrent_section(&self) -> u64 {
        self.recurrent_bytes()
    }

    /// Give each of `parts` the data of its place in `input`, which holds their sections one after the other, and leave `input` at what follows.
    pub fn fill_parts(parts: &mut [StatePart], input: &mut &[u8]) -> Result<()> {
        for part in parts {
            let bytes = usize::try_from(part.width * part.height * 4).map_err(|_| "a Straydog prefix section is too long")?;
            if input.len() < bytes {
                return Err("a Straydog prefix state is short".into());
            }
            let (head, rest) = input.split_at(bytes);
            part.data = floats_of(head);
            *input = rest;
        }
        Ok(())
    }

    /// Put `bytes` (this device's recurrent state of a prefix) into checkpoint `slot`'s buffer: the next restore of the slot brings it back.
    pub fn write_recurrent(&mut self, slot: usize, bytes: &[u8]) -> Result<()> {
        if bytes.len() as u64 != self.recurrent_bytes() {
            return Err("a Straydog prefix state's recurrent section is not this device's".into());
        }
        if bytes.is_empty() {
            return Ok(());
        }
        let buffer = *self.checkpoints.get(slot).ok_or("no such Straydog checkpoint slot")?;
        // SAFETY: a page-locked buffer of `checkpoint_bytes` bytes, which `bytes` fills exactly; no copy into or out of it is in flight (every
        // checkpoint copy is synchronized before it returns).
        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), buffer.cast::<u8>(), bytes.len()) };
        Ok(())
    }

    // ---- partial residency ----

    /// Pin a layer's shared expert and router and bind its authenticated host expert banks.
    pub fn register_hybrid_moe(&mut self, prefix: &str, operands: &[Operand], banks: [&[u8]; 3], experts: u64,
                               kinds: [u32; 3]) -> Result<()> {
        let shapes = [(640, 2560), (640, 2560), (2560, 640), (experts, 2560), (1, 2560)];
        let sizes = [formats::matrix_bytes(kinds[0], 640, 2560), formats::matrix_bytes(kinds[1], 640, 2560),
                     formats::matrix_bytes(kinds[2], 2560, 640)];
        if kinds.iter().any(|kind| !formats::CPU_EXPERT_KINDS.contains(kind)) {
            return Err("unsupported Straydog hybrid expert format".into());
        }
        if !(10..=512).contains(&experts) || operands.len() != 5 || self.plans.contains_key(prefix)
            || operands.iter().zip(shapes).any(|(operand, shape)| (operand.rows, operand.cols) != shape)
            || banks.iter().zip(sizes).any(|(bank, size)| size.is_none_or(|size| bank.len() as u64 != experts * size as u64))
        {
            return Err("invalid Straydog hybrid MoE geometry".into());
        }
        let workspace = self.state_entry("@moe:workspace")?;
        let capacity = (workspace.rows - 65536) / MOE_ROW;
        let (pointers, dense_kinds) = self.operands(operands)?;
        let host: Vec<*const u8> = banks.iter().map(|bank| bank.as_ptr()).collect();
        let routed: Vec<c_int> = kinds.iter().map(|kind| *kind as c_int).collect();
        // SAFETY: the banks stay mapped while this device lives (the model drops it first).
        let plan = pointer(unsafe {
            ffi::sd_hybrid_moe_create(self.handle, pointers.as_ptr(), dense_kinds.as_ptr(), routed.as_ptr(), experts,
                                      host.as_ptr(), workspace.pointer, capacity)
        })?;
        self.plans.insert(prefix.to_string(), plan);
        self.slot_bytes = self.slot_bytes.max(expert_bytes(kinds));
        Ok(())
    }

    /// The routed experts a layer of this device's `layers` has beyond the slots, on average, with `stage` staging slots: what a wide read's layer
    /// has to bring over the bus, to size the staging slots for it ([`Group::create_expert_slots`]).
    /// The bytes of one expert slot as [`Backend::create_expert_slots`] makes them: the largest expert of the device's partially resident
    /// layers, at 256 bytes; 0 for a device with none.
    pub fn slot_bytes(&self) -> u64 {
        self.slot_bytes.div_ceil(256) * 256
    }

    pub fn experts_beyond_slots(&self, layers: u64, stage: u64, margin: u64) -> Result<u64> {
        let slot = (if self.slot_bytes > 0 { self.slot_bytes } else { expert_bytes([42, 42, 42]) }).div_ceil(256) * 256;
        let cache = self.slots_that_fit(stage, margin, slot)?;
        Ok((layers * 512).saturating_sub(cache) / layers.max(1))
    }

    /// Give the remaining budget to expert cache slots; the cache slot count.
    ///
    /// A device allocation that answers code 2 is rolled back in the library, then tried again here: the staging count
    /// halves from `stage` down to 2, and only then the cache halves down to 0. The cache is never shrunk inside the
    /// library. When the only refusal left at stage 2 is the page-locked staging mirror, the pool starts without that
    /// mirror ([`Self::expert_slot_mirror`]).
    pub fn create_expert_slots(&mut self, stage: u64, margin: u64) -> Result<u64> {
        let slot = (if self.slot_bytes > 0 { self.slot_bytes } else { expert_bytes([42, 42, 42]) }).div_ceil(256) * 256;
        let mut stage = stage.max(2);
        let mut cache = self.slots_that_fit(stage, margin, slot)?;
        let mut mirror = true;
        loop {
            // SAFETY: a live handle. A code 2 refusal rolls the partial pool back before it returns.
            match check(unsafe { ffi::sd_expert_slots(self.handle, cache, stage, slot, c_int::from(mirror)) }) {
                Ok(_) => {
                    (self.slot_stage, self.slot_margin, self.slot_size, self.slot_mirror) = (stage, margin, slot, mirror);
                    let accepted = if kv_cache_retention_requested() {
                        let nominal = self.memory_accounting()?.pool_requested;
                        let stage_bytes = stage.checked_mul(slot).ok_or("Straydog stage size overflow")?;
                        let arena = nominal.checked_sub(stage_bytes).ok_or("Straydog expert pool smaller than stage")?;
                        if arena % slot != 0 { return Err("Straydog expert pool size is not an integer cache".into()); }
                        arena / slot
                    } else { cache };
                    return Ok(accepted);
                }
                Err(error) => {
                    let Some(next) = next_slot_attempt(stage, cache, mirror, &error) else { return Err(error) };
                    let cache_next = if next.refit { self.slots_that_fit(next.stage, margin, slot)? } else { next.cache };
                    eprintln!("Straydog expert slots: stage {stage} cache {cache} mirror {mirror} was refused; trying stage {} cache {cache_next} mirror {}", next.stage, next.mirror);
                    stage = next.stage;
                    cache = cache_next;
                    mirror = next.mirror;
                }
            }
        }
    }

    /// The staging slots were given a page-locked host mirror.
    pub fn expert_slot_mirror(&self) -> bool {
        self.slot_mirror
    }

    fn slots_that_fit(&self, stage: u64, margin: u64, slot: u64) -> Result<u64> {
        if kv_cache_retention_requested() {
            let cap = 65536u64.checked_sub(stage).ok_or("Straydog expert stage exceeds slot limit")?;
            let (mut cache, mut nominal, mut reserve) = (0, 0, 0);
            // SAFETY: a live handle and out-parameters. Native predicts a replacement pool without GPU operations.
            // It includes a not-yet-created CPU-partial buffer; extra=0 requests no other workspace.
            let planned = check(unsafe { ffi::sd_expert_slots_plan(self.handle, cap, stage, slot, margin, 0,
                                                                  &mut cache, &mut nominal, &mut reserve) });
            return slot_plan_estimate(planned.map(|_| cache));
        }
        let (used, budget) = self.memory()?;
        let free = i128::from(budget) - i128::from(used) - i128::from(margin) - i128::from(stage * slot) - 8192 * 4;
        Ok((free.max(0) as u64) / slot)
    }

    /// Delegate absent routed experts to `engine`, which must outlive this device.
    pub fn attach_cpu(&mut self, engine: &CpuExperts) -> Result<()> {
        // SAFETY: a live CPU expert engine; the model drops its devices first.
        check(unsafe { ffi::sd_hybrid_attach_cpu(self.handle, engine.handle()) }).map(drop)
    }

    /// Development (tests/router_gpu.rs): a partially resident layer's router, `experts` rows of 2560 values of GGML kind 30 (BF16) or 0 (F32), and
    /// its shared expert's one-row gate, run on `input` (rows of 2560) by the separate kernels and by the one kernel that replaces them; with `assist`
    /// more than 0 the GPU assists that many absent routes of a row, as the export marks them.
    pub fn route_check(&mut self, router: (&[u8], u32), gate: (&[u8], u32), experts: u64, input: &[f32], repeats: u32, assist: u32) -> Result<RouteCheck> {
        if input.is_empty() || input.len() % 2560 != 0 {
            return Err("a router check takes whole rows of 2560 values".into());
        }
        let rows = input.len() / 2560;
        let experts_usize = experts as usize;
        let mut fused: c_int = 0;
        let mut out = RouteCheck {
            fused: false,
            scores: vec![0.0; 2 * rows * (experts_usize + 1)],
            selected: vec![0; 2 * rows * 10],
            probabilities: vec![0.0; 2 * rows * 11],
            exported: vec![0.0; 2 * rows * ROUTE_ROW_FLOATS],
        };
        // SAFETY: a live handle; the buffers hold the sizes sd_hybrid_route_check documents for these rows and experts.
        check(unsafe {
            ffi::sd_hybrid_route_check(self.handle, router.0.as_ptr().cast(), router.1 as c_int, gate.0.as_ptr().cast(), gate.1 as c_int, experts,
                                       rows as u64, input.as_ptr(), repeats, assist, &mut fused, out.scores.as_mut_ptr(), out.selected.as_mut_ptr(),
                                       out.probabilities.as_mut_ptr(), out.exported.as_mut_ptr())
        })?;
        out.fused = fused != 0;
        Ok(out)
    }

    /// Speed first: a route the CPU would run, of a router weight below `floor`, is left out of its token (0: none).
    pub fn route_floor(&mut self, floor: f32) -> Result<()> {
        // SAFETY: a live handle and a plain value.
        check(unsafe { ffi::sd_hybrid_route_floor(self.handle, floor) }).map(drop)
    }

    /// Whether a prompt batch's experts beyond the slots with the fewest rows go to the CPU instead of over the bus (on unless turned off).
    pub fn prompt_share(&mut self, on: bool) -> Result<()> {
        // SAFETY: a live handle and a plain value.
        check(unsafe { ffi::sd_hybrid_prompt_share(self.handle, i32::from(on)) }).map(drop)
    }

    /// Finish the expert-slot copies already in flight before issuing another refresh.
    pub(crate) fn drain_slot_copies(&mut self) -> Result<()> {
        // SAFETY: a live handle whose copy stream and background copier belong to this backend.
        check(unsafe { ffi::sd_hybrid_drain(self.handle) }).map(drop)
    }

    /// Cache the highest-scoring experts by recent routing; 0 refreshes everything and waits.
    pub fn rebalance(&mut self, max_swaps: u64) -> Result<()> {
        // SAFETY: a live handle.
        check(unsafe { ffi::sd_hybrid_rebalance(self.handle, max_swaps) }).map(drop)
    }

    /// The layer a partially resident plan is of, from its prefix ("blk.12.").
    fn routed_layer(prefix: &str) -> Option<usize> {
        prefix.strip_prefix("blk.")?.strip_suffix('.')?.parse().ok()
    }

    /// The decode and verification rows each partially resident layer routed to each of its experts since the last clear (`clear` zeroes the counts
    /// as they are read): (layer, routes to each expert on the device, routes to each on the host).
    pub fn route_counts(&self, clear: bool) -> Result<Vec<(usize, Vec<u32>, Vec<u32>)>> {
        let mut counted = Vec::new();
        for (prefix, &plan) in &self.plans {
            let Some(layer) = Self::routed_layer(prefix) else { continue };
            let mut out = vec![0u32; 2 * 512];
            // SAFETY: a live handle and plan, and room for the counts of 512 experts on each side (a plan has no more).
            let experts = check(unsafe { ffi::sd_hybrid_routes(self.handle, plan, out.as_mut_ptr(), out.len() as u64, c_int::from(clear)) })? as usize;
            if experts > 0 {
                counted.push((layer, out[..experts].to_vec(), out[experts..2 * experts].to_vec()));
            }
        }
        Ok(counted)
    }

    /// Set the scores a partially resident layer's experts are ranked by from `rates`, the routes a token to each (the moving average they come to
    /// at that rate); whether this device has the layer.
    pub fn seed_scores(&mut self, layer: usize, rates: &[f64]) -> Result<bool> {
        let Some(&plan) = self.plans.get(&format!("blk.{layer}.")) else { return Ok(false) };
        // SAFETY: a live handle and plan, and a rate for each of its experts (checked there).
        check(unsafe { ffi::sd_hybrid_seed(self.handle, plan, rates.as_ptr(), rates.len() as u64) })?;
        Ok(true)
    }

    /// One bounded refresh of the expert slots by their experts' scores, never waiting for its copies: the swaps still on their way after it (0: none
    /// wanted), the pool's size and what it holds.
    pub fn refresh_slots(&mut self, max_swaps: u64) -> Result<(u64, u64, u64)> {
        let (mut pending, mut slots, mut held) = (0, 0, 0);
        // SAFETY: a live handle and out-parameters.
        check(unsafe { ffi::sd_hybrid_refresh(self.handle, max_swaps, &mut pending, &mut slots, &mut held) })?;
        Ok((pending, slots, held))
    }

    /// The expert pool's size and what it holds.
    pub fn slots(&self) -> Result<(u64, u64)> {
        let (mut slots, mut held) = (0, 0);
        // SAFETY: a live handle and out-parameters.
        check(unsafe { ffi::sd_hybrid_slots(self.handle, &mut slots, &mut held) })?;
        Ok((slots, held))
    }

    /// Native counters for the optional expert-cache retention path; reading them does not synchronize the GPU.
    pub fn kv_cache_retain_stats(&self) -> Result<[u64; 16]> {
        let mut values = [0; 16];
        // SAFETY: a live handle and storage for the documented sixteen counters.
        check(unsafe { ffi::sd_expert_slots_retain_stats(self.handle, values.as_mut_ptr(), values.len() as u64) })?;
        Ok(values)
    }

    /// A synchronized diagnostic snapshot of occupied cache slots: layer, expert, group, slot, address, payload bytes, layout mask, byte hash.
    /// Hashes cover the complete expert image as it is stored, including packed gate/up matrices, and exclude unused slot padding.
    pub fn expert_cache_residency(&mut self) -> Result<Vec<[u64; 8]>> {
        let mut rows = 0;
        // SAFETY: a live exclusive handle and a valid row-count output; a null buffer requests the required size.
        check(unsafe { ffi::sd_expert_slots_residency(self.handle, std::ptr::null_mut(), 0, &mut rows) })?;
        let count = usize::try_from(rows).map_err(|_| "expert cache residency size overflow")?;
        let mut values = vec![[0; 8]; count];
        // SAFETY: eight u64 words per row, exactly the capacity queried above; the handle remains exclusive between calls.
        check(unsafe { ffi::sd_expert_slots_residency(self.handle, values.as_mut_ptr().cast(), rows, &mut rows) })?;
        if usize::try_from(rows).ok() != Some(count) { return Err("expert cache residency changed during snapshot".into()); }
        Ok(values)
    }

    pub fn enable_assist(&mut self, routes: u32) -> Result<u64> {
        let mut mapped = 0;
        // SAFETY: a live handle and an out-parameter.
        check(unsafe { ffi::sd_hybrid_assist(self.handle, routes, &mut mapped) })?;
        Ok(mapped)
    }

    /// The most absent routes a layer's GPU takes that this build tries (CUDA 2, staged; HIP 4).
    pub fn assist_cap() -> u32 {
        // SAFETY: a constant of the library.
        unsafe { ffi::sd_hybrid_assist_cap() }
    }

    /// The pinned tier of the partially resident layer whose gate bank starts at `from_gate`: per expert, its gate, up and down bytes in
    /// page-locked memory of the engine's (null: read from its bank), or `None` to clear it. Ok(false) where no layer has that bank.
    /// Readers in flight are waited for; the memory must stay page-locked and unchanged until the tier is cleared or replaced.
    pub fn set_tier(&mut self, from_gate: *const u8, tier: Option<&[[*const u8; 3]]>) -> Result<bool> {
        let mut found = 0u64;
        let status = match tier {
            Some(experts) => {
                let roles: [Vec<*const u8>; 3] = std::array::from_fn(|role| experts.iter().map(|expert| expert[role]).collect());
                // SAFETY: a live handle; three arrays of experts.len() addresses that live through the call (the library copies them).
                unsafe {
                    ffi::sd_hybrid_tier(self.handle, from_gate.cast(), experts.len() as u64, roles[0].as_ptr(), roles[1].as_ptr(), roles[2].as_ptr(),
                                        &mut found)
                }
            }
            // SAFETY: a live handle; null arrays clear the tier.
            None => unsafe { ffi::sd_hybrid_tier(self.handle, from_gate.cast(), 0, std::ptr::null(), std::ptr::null(), std::ptr::null(), &mut found) },
        };
        check(status)?;
        Ok(found == 1)
    }

    /// Change the assist level alone, once [`Backend::enable_assist`] has mapped the banks. The layers' captured graphs, which
    /// carry the level, are dropped when it changes: the next pass captures them again.
    pub fn set_assist_level(&mut self, level: u32) -> Result<()> {
        // SAFETY: a live handle and a plain value.
        check(unsafe { ffi::sd_hybrid_assist_level(self.handle, level) }).map(drop)
    }

    /// Whether this device's verifications through partially resident layers run their rows as two interleaved groups
    /// (STRAYDOG_INTERLEAVE=1 or 0 holds it whatever this says).
    pub fn set_interleave(&mut self, on: bool) -> Result<()> {
        // SAFETY: a live handle and a plain value.
        check(unsafe { ffi::sd_hybrid_interleave(self.handle, i32::from(on)) }).map(drop)
    }

    /// Take the page lock of a mapped range, made by [`lock_host_range`] (on any thread), as this device's: it is released when this drops,
    /// before the range is unmapped.
    pub fn adopt_host(&mut self, range: &[u8]) {
        self.registered.push(range.as_ptr().cast_mut().cast());
    }

    /// Stop this device's assist reading the layer whose gate bank is `gate` in place (the copies of its experts that were in flight and the graphs
    /// that hold the view are waited for, the graphs dropped): whether this device holds the layer. Its banks are then read as any layer's that is
    /// not page-locked; [`Backend::release_host`] gives the locks up.
    pub fn unmap_banks(&mut self, gate: &[u8]) -> Result<bool> {
        let mut found = 0;
        // SAFETY: a live handle, an address that is only compared, and an out-parameter.
        check(unsafe { ffi::sd_hybrid_unmap(self.handle, gate.as_ptr().cast(), &mut found) })?;
        Ok(found != 0)
    }

    /// Point the plan on this device whose gate bank is at `from_gate` at the same banks in `to` (gate, up, down): the engine's page-locked copies
    /// (`copy`), or the model's mapping again before the copies are freed. Nothing on the device reads the old memory when it returns (the in-flight
    /// copies, the kernels and graphs that read the banks in place, and the CPU's workers are waited for); the assist's view of the layer is dropped, and
    /// [`Backend::enable_assist`] maps the new memory. Whether this device holds the layer.
    pub fn repoint_banks(&mut self, from_gate: *const u8, to: crate::banks::Banks, copy: bool) -> Result<bool> {
        let mut found = 0;
        // SAFETY: a live handle, an address that is only compared, six addresses the caller keeps alive (the allocations' starts are read only for copies)
        // and an out-parameter.
        check(unsafe {
            ffi::sd_hybrid_repoint(self.handle, from_gate.cast(), to.start.as_ptr(), to.base.as_ptr(), c_int::from(copy), &mut found)
        })?;
        Ok(found != 0)
    }

    /// Give up the page lock of a range this device adopted ([`Backend::adopt_host`]), after [`Backend::unmap_banks`]: the pages are the system's
    /// to page again and the commit they held is given back. A range that was not adopted is left alone.
    pub fn release_host(&mut self, range: &[u8]) -> Result<()> {
        let start: *mut c_void = range.as_ptr().cast_mut().cast();
        let Some(at) = self.registered.iter().position(|&held| held == start) else { return Ok(()) };
        // SAFETY: registered by `lock_host_range` and adopted; the mapping is alive (the caller holds the weights).
        check(unsafe { ffi::sd_host_unregister(start) })?;
        self.registered.swap_remove(at);
        Ok(())
    }

    pub fn hybrid_counts(&self) -> Result<[u64; 11]> {
        let mut values = [0u64; 11];
        let [a, b, c, d, e, f, g, h, i, j, k] = &mut values;
        // SAFETY: four out-parameters each, then one, then two.
        check(unsafe { ffi::sd_hybrid_counts(self.handle, a, b, c, d) })?;
        check(unsafe { ffi::sd_hybrid_timing(self.handle, e, f, g, h) })?;
        check(unsafe { ffi::sd_hybrid_prompt_cpu(self.handle, i) })?;
        check(unsafe { ffi::sd_hybrid_gpu_timing(self.handle, j, k) })?;
        Ok(values)
    }

    /// Telemetry: the device, its memory, GEMM and graph counters, partial-residency counters.
    pub fn info(&self) -> Result<serde_json::Value> {
        let (name, free, total) = straydog_gpu::device_info(self.ordinal).map_err(|error| error.to_string())?;
        let pci = straydog_gpu::pci_address(self.ordinal).map_err(|error| error.to_string())?;
        let (used, budget) = self.memory()?;
        let (mut gemms, mut vectors, mut graphs, mut replays, mut plans) = (0, 0, 0, 0, 0);
        // SAFETY: out-parameters.
        check(unsafe { ffi::sd_gemm_counts(self.handle, &mut gemms, &mut vectors) })?;
        check(unsafe { ffi::sd_execution_counts(self.handle, &mut graphs, &mut replays, &mut plans) })?;
        let hybrid = self.hybrid_counts()?;
        let mut info = serde_json::json!({
            "name": name, "pci": pci, "free_bytes": free, "total_bytes": total, "allocated_bytes": used, "budget_bytes": budget,
            "device": self.ordinal, "gemm_calls": gemms, "gemm_vectors": vectors, "cached_graphs": graphs,
            "graph_replays": replays, "resident_moe_plans": plans, "decoder_layers": self.decoder_layers.len(),
        });
        for (key, value) in HYBRID_COUNTERS.iter().zip(hybrid) {
            info[*key] = value.into();
        }
        Ok(info)
    }
}

/// Page-lock a mapped range for direct DMA, from any thread (the library's lock on its registrations is process-wide; `ordinal` is the device
/// whose context the calling thread uses, so that none is opened on another); the runtime's reason if it refused. Reading the range from the drive
/// is part of it. The range stays locked until [`unlock_host_range`], or until the device that [`Backend::adopt_host`]s it drops.
pub fn lock_host_range(ordinal: usize, range: &[u8]) -> Result<()> {
    // SAFETY: a mapped range that outlives the registration (unregistered before unmapping).
    check(unsafe { ffi::sd_host_register_on(ordinal as c_int, range.as_ptr().cast_mut().cast(), range.len() as u64) }).map(drop)
}

/// Whether a CUDA device gathers a wide batch's next layer ahead into a page-locked mirror, as gpu/core.hpp's Device::Pregather decides it:
/// on Windows unless STRAYDOG_PREGATHER=0, elsewhere only with STRAYDOG_PREGATHER=1; never on HIP.
pub fn gather_ahead_on() -> bool {
    gather_ahead_named(std::env::var("STRAYDOG_PREGATHER").ok().as_deref(), cfg!(windows), cfg!(feature = "cuda"))
}

fn gather_ahead_named(value: Option<&str>, windows: bool, cuda: bool) -> bool {
    cuda && if windows { !value.is_some_and(|value| value.starts_with('0')) } else { value.is_some_and(|value| value.starts_with('1')) }
}

/// The GPU `ordinal`'s system memory group as Windows gives it to this process (DXGI NON_LOCAL): the page-locked bytes the process holds of
/// it, its budget and what may be reserved ([`crate::banks::visible_lock_cap`]). None where there is no such figure (another system, HIP).
pub fn host_visible(ordinal: usize) -> Option<(u64, u64, u64)> {
    #[cfg(feature = "cuda")]
    {
        straydog_gpu::host_visible(ordinal).ok().flatten()
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = ordinal;
        None
    }
}

/// Whether the GPU `ordinal` registers host memory read-only, as the model's file mapping must be to page-lock it in place: None where the runtime cannot
/// say (HIP has no such attribute, and a query that failed), which is taken as it being able to.
pub fn host_registers_read_only(ordinal: usize) -> Option<bool> {
    #[cfg(feature = "cuda")]
    {
        straydog_gpu::host_register_read_only_supported(ordinal).ok()
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = ordinal;
        None
    }
}

/// `bytes` of page-locked host memory that every device sees (portable) and can read in place (mapped), allocated under the context of device `ordinal`
/// from any thread; the runtime's reason if it refused. For the copies of the expert banks ([`crate::banks::PinnedMemory`]).
pub fn host_alloc(ordinal: usize, bytes: u64) -> Result<*mut u8> {
    let mut pointer: *mut c_void = std::ptr::null_mut();
    // SAFETY: an out-parameter.
    check(unsafe { ffi::sd_host_alloc_on(ordinal as c_int, bytes, &mut pointer) })?;
    Ok(pointer.cast())
}

/// Give back memory [`host_alloc`] returned.
///
/// # Safety
/// `pointer` came from [`host_alloc`] of this `ordinal`, once, and nothing reads it any more.
pub unsafe fn host_free(ordinal: usize, pointer: *mut u8) {
    // SAFETY: the caller's.
    if let Err(error) = check(unsafe { ffi::sd_host_free(ordinal as c_int, pointer.cast()) }) {
        eprintln!("WARN Straydog host banks: a page-locked copy could not be freed ({error})");
    }
}

/// The end of the error of a copy of a conversation's state into host memory that the system had none for (see [`Backend::save_positions`]): the devices
/// are sound, the request goes on without the copy or fails, and the engine stays.
pub const HOST_NO_MEMORY: &str = "not enough host memory to keep a copy of the conversation";

/// Tests only: the next `count` copies of a conversation's state into host memory of a MiB or more find none ([`HOST_NO_MEMORY`]); 0 ends it.
static REFUSE_COPIES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

#[doc(hidden)]
pub fn refuse_host_copies(count: u64) {
    REFUSE_COPIES.store(count, std::sync::atomic::Ordering::SeqCst);
}

/// Whether a copy of `bytes` is one of those [`refuse_host_copies`] refuses (and if so, it is counted).
fn copy_refused(bytes: u64) -> bool {
    use std::sync::atomic::Ordering;
    let mut left = REFUSE_COPIES.load(Ordering::SeqCst);
    while bytes >= 1 << 20 && left > 0 {
        match REFUSE_COPIES.compare_exchange(left, left - 1, Ordering::SeqCst, Ordering::SeqCst) {
            Ok(_) => return true,
            Err(now) => left = now,
        }
    }
    false
}

/// `count` zeroed floats, or None where the system has no memory for them (`vec![0f32; count]` ends the process there).
pub fn zeroed_floats(count: usize) -> Option<Vec<f32>> {
    if count == 0 {
        return Some(Vec::new());
    }
    let layout = std::alloc::Layout::array::<f32>(count).ok()?;
    // SAFETY: a layout of a nonzero size; a null return is the system's refusal. All-zero bytes are 0.0, and the vector is made of this very allocation
    // with the layout it was allocated with (the global allocator's, which frees it).
    unsafe {
        let pointer = std::alloc::alloc_zeroed(layout).cast::<f32>();
        (!pointer.is_null()).then(|| Vec::from_raw_parts(pointer, count, count))
    }
}

/// Zeroed floats whose first is on a page boundary, with room for the whole pages of their bytes: what a range page-locked for a pass
/// (`RowsOverlap`) is, so that the pages locked are the floats' own and no neighbour's.
pub struct PageAlignedFloats {
    backing: Vec<f32>,
    offset: usize,
    len: usize,
}

/// The bytes of a page, which the page-locked rows begin on.
const PAGE_BYTES: usize = 4096;

impl PageAlignedFloats {
    /// `count` zeroed floats; None where the system refuses the memory.
    pub fn zeroed(count: usize) -> Option<PageAlignedFloats> {
        let slack = PAGE_BYTES / 4;
        let backing = zeroed_floats(count.checked_add(slack)?)?;
        let offset = (backing.as_ptr() as usize).wrapping_neg() % PAGE_BYTES / 4;
        Some(PageAlignedFloats { backing, offset, len: count })
    }
}

impl PageAlignedFloats {
    /// The floats the allocation holds from the page-aligned start.
    fn room(&self) -> usize {
        self.backing.len() - self.offset
    }

    /// Use the first `floats` of the allocation (at most [`Self::room`]); what was there stays.
    fn set_len(&mut self, floats: usize) {
        self.len = floats.min(self.room());
    }
}

impl std::ops::Deref for PageAlignedFloats {
    type Target = [f32];
    fn deref(&self) -> &[f32] {
        &self.backing[self.offset..self.offset + self.len]
    }
}

impl std::ops::DerefMut for PageAlignedFloats {
    fn deref_mut(&mut self) -> &mut [f32] {
        &mut self.backing[self.offset..self.offset + self.len]
    }
}

/// Tests only: the next `count` page-locked host allocations a request makes (a K/V growth's, the MTP rows' staging, a read's buffer) are refused as a
/// machine short of memory refuses them; 0 ends it.
#[doc(hidden)]
pub fn refuse_host_allocations(count: u64) {
    // SAFETY: a plain value.
    unsafe { ffi::sd_test_refuse_host(count) };
}

/// Tests only: the `count`-th streamed chunk of a prompt batch's layers from now fails (after its GEMMs are queued, its experts' table entries pointing at
/// its buffer), once, with an error the request returns; 0 ends it. The count that was left of the one before (0: it fired).
#[doc(hidden)]
pub fn fail_streamed_chunk(count: u64) -> u64 {
    // SAFETY: a plain value.
    unsafe { ffi::sd_test_fail_streamed(count) as u64 }
}

/// Give up a lock of [`lock_host_range`] that no device has adopted.
pub fn unlock_host_range(range: &[u8]) {
    // SAFETY: a range registered by `lock_host_range`.
    unsafe { ffi::sd_host_unregister(range.as_ptr().cast_mut().cast()) };
}

pub const HYBRID_COUNTERS: [&str; 11] = ["gpu_experts", "cpu_experts", "streamed_experts", "cached_experts", "wait_ns",
                                         "cpu_ns", "swapped_experts", "assisted_experts", "prompt_cpu_routes", "layer_ns", "gpu_experts_ns"];

impl Drop for Backend {
    fn drop(&mut self) {
        // (a vacant backend has no device to drain or destroy)
        if self.handle.is_null() {
            return;
        }
        // Finish background slot copies before the host banks they read go away.
        // SAFETY: a live handle, destroyed once; page locks are released after the drain.
        unsafe {
            ffi::sd_hybrid_drain(self.handle);
            for range in self.registered.drain(..) {
                ffi::sd_host_unregister(range);
            }
            ffi::sd_destroy(self.handle);
        }
    }
}

/// One routed expert: gate and up (640x2560) plus down (2560x640) of the given kinds.
pub fn expert_bytes(kinds: [u32; 3]) -> u64 {
    (formats::matrix_bytes(kinds[0], 640, 2560).unwrap_or(0) + formats::matrix_bytes(kinds[1], 640, 2560).unwrap_or(0)
        + formats::matrix_bytes(kinds[2], 2560, 640).unwrap_or(0)) as u64
}

/// Give the library the IQ grids once per process, before it opens any GPU or CPU engine.
pub fn load_iq_tables() -> Result<()> {
    static LOADED: std::sync::OnceLock<std::result::Result<(), String>> = std::sync::OnceLock::new();
    LOADED
        .get_or_init(|| {
            let grids: Vec<&[u8]> = (0..6).map(formats::iq_grid).collect();
            // SAFETY: six grids of the sizes the library expects; it copies them.
            let status = unsafe {
                ffi::sd_iq_tables(grids[0].as_ptr(), grids[1].as_ptr(), grids[2].as_ptr(), grids[3].as_ptr(),
                                  grids[4].as_ptr(), grids[5].as_ptr())
            };
            if status == 0 { Ok(()) } else { Err(format!("Straydog IQ tables: {}", cpu_error())) }
        })
        .clone()
}

pub fn cpu_error() -> String {
    // SAFETY: a thread-local NUL-terminated string.
    unsafe { std::ffi::CStr::from_ptr(ffi::sd_cpu_error()) }.to_string_lossy().into_owned()
}

/// The flag of a device's running span (see [`Backend::span_abort`]): raised from another thread, the span stops at its next layer
/// with the error [`SPAN_ABORTED`], its stream drained; lowered, the next span runs.
///
/// A counted reference to the flag's own allocation, not to the device: the handle can outlive the backend, and raising it then stores to a flag
/// nobody reads.
pub struct SpanAbort(std::ptr::NonNull<c_void>);

// SAFETY: the flag is an atomic with an atomic reference count; every call on it is thread-safe.
unsafe impl Send for SpanAbort {}
unsafe impl Sync for SpanAbort {}

impl Clone for SpanAbort {
    fn clone(&self) -> SpanAbort {
        // SAFETY: a live flag, for which this adds a reference.
        unsafe { ffi::sd_abort_flag_retain(self.0.as_ptr()) };
        SpanAbort(self.0)
    }
}

impl Drop for SpanAbort {
    fn drop(&mut self) {
        // SAFETY: the reference this handle holds, given back once.
        unsafe { ffi::sd_abort_flag_release(self.0.as_ptr()) };
    }
}

/// The message of the error a stopped span returns.
pub const SPAN_ABORTED: &str = "Straydog span aborted";

impl SpanAbort {
    pub fn raise(&self, abort: bool) {
        // SAFETY: the flag lives as long as this reference; the call only stores to it.
        unsafe { ffi::sd_abort_flag_set(self.0.as_ptr(), u64::from(abort)) };
    }
}

/// The native CPU expert engine (partially resident models), shared by every device.
pub struct CpuExperts {
    handle: *mut c_void,
}

unsafe impl Send for CpuExperts {}

impl CpuExperts {
    pub fn new(threads: u32) -> Result<CpuExperts> {
        CpuExperts::new_at(threads, 0)
    }

    /// An engine whose workers start on core `first_core` of the physical cores' list (a second engine beside one of `threads` takes the cores
    /// after them, where the workers are pinned: Windows).
    pub fn new_at(threads: u32, first_core: u32) -> Result<CpuExperts> {
        load_iq_tables()?;
        // SAFETY: plain value; null on failure.
        let handle = unsafe { ffi::sd_cpu_experts_create(threads, first_core) };
        if handle.is_null() {
            return Err(format!("Straydog CPU experts: {}", cpu_error()));
        }
        Ok(CpuExperts { handle })
    }

    pub fn handle(&self) -> *mut c_void {
        self.handle
    }

    /// The threads an engine made for 0 takes: one a physical core.
    pub fn default_threads() -> Result<u32> {
        let mut threads = 0u32;
        // SAFETY: one output integer.
        if unsafe { ffi::sd_cpu_default_threads(&mut threads) } != 0 {
            return Err(cpu_error());
        }
        Ok(threads)
    }

    /// Read-ahead hints are taken (Windows) while `flag` is nonzero, which the runtime keeps true while the machine pages.
    pub fn watch_paging(&self, flag: &'static std::sync::atomic::AtomicU8) -> Result<()> {
        // SAFETY: a live engine and a byte that lives for the process.
        if unsafe { ffi::sd_cpu_paging(self.handle, std::ptr::from_ref(flag).cast::<u8>()) } != 0 {
            return Err(format!("Straydog CPU experts: {}", cpu_error()));
        }
        Ok(())
    }

    /// The kernels the engine took: avx512-vnni-int8 or avx512-int8 (8-bit activations, integer products; with VNNI's dot
    /// instructions or without), avx2-vnni-int8 or avx2-int8, avx512-f32, avx2-fma or scalar.
    pub fn isa(&self) -> String {
        // SAFETY: a live engine; the name is a static string.
        unsafe { std::ffi::CStr::from_ptr(ffi::sd_cpu_experts_isa(self.handle)) }.to_string_lossy().into_owned()
    }

    /// Nanoseconds spent so far in each phase of a call: gate and up, the products, and down with the weighted sum.
    pub fn phase_ns(&self) -> [u64; 3] {
        let mut values = [0u64; 7];
        // SAFETY: a live engine and seven counters.
        unsafe { ffi::sd_cpu_experts_stats(self.handle, values.as_mut_ptr()) };
        [values[2], values[3], values[4]]
    }

    /// The read-ahead hints taken and the hints left because the machine was not paging, so far.
    pub fn read_aheads(&self) -> (u64, u64) {
        let mut values = [0u64; 7];
        // SAFETY: a live engine and seven counters.
        unsafe { ffi::sd_cpu_experts_stats(self.handle, values.as_mut_ptr()) };
        (values[5], values[6])
    }

    /// `map` is a mapping of `file`, which stay as long as this does: a gather may read the file instead (Windows).
    #[cfg(windows)]
    pub fn gather_file(&self, map: &[u8], file: &std::fs::File) -> Result<()> {
        use std::os::windows::io::AsRawHandle;
        // SAFETY: a live engine, and a live mapping and file; the engine makes a handle of its own.
        if unsafe { ffi::sd_cpu_gather_file(self.handle, map.as_ptr(), map.len() as u64, file.as_raw_handle() as *mut c_void) } != 0 {
            return Err(format!("Straydog CPU experts: {}", cpu_error()));
        }
        Ok(())
    }

    /// out = the sum over the experts of weight x down . (SiLU(gate . x) * (up . x)), each
    /// expert's three matrices (of `kinds`, `inter` x `hidden`, `hidden` x `inter`) in host memory.
    ///
    /// # Safety
    /// Every pointer must address its whole matrix, unchanged for the call.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn run(&self, kinds: [u32; 3], gate: &[*const u8], up: &[*const u8], down: &[*const u8], weights: &[f32], hidden: usize,
                      inter: usize, x: &[f32], out: &mut [f32]) -> Result<()> {
        let count = weights.len();
        if gate.len() != count || up.len() != count || down.len() != count || x.len() != hidden || out.len() != hidden {
            return Err("CPU expert operands do not match".into());
        }
        let kinds = kinds.map(|kind| kind as i32);
        // SAFETY: the caller's matrices; the counts and lengths checked above.
        let status = unsafe {
            ffi::sd_cpu_experts_run(self.handle, kinds.as_ptr(), gate.as_ptr(), up.as_ptr(), down.as_ptr(), weights.as_ptr(), count as u32,
                                    hidden as u64, inter as u64, x.as_ptr(), out.as_mut_ptr())
        };
        if status != 0 {
            return Err(format!("Straydog CPU experts: {}", cpu_error()));
        }
        Ok(())
    }
}

impl Drop for CpuExperts {
    fn drop(&mut self) {
        // SAFETY: created by sd_cpu_experts_create, destroyed once after the devices using it.
        unsafe { ffi::sd_cpu_experts_destroy(self.handle) }
    }
}

/// The bytes of F32 values as they lie in memory (little-endian on every supported host).
/// A tag for what a section of a prefix state is of (FNV-1a over its description): the state's layout, which a reader checks before it
/// takes any byte of it.
pub fn section_tag(text: &str) -> u64 {
    text.bytes().fold(0xcbf2_9ce4_8422_2325u64, |hash, byte| (hash ^ u64::from(byte)).wrapping_mul(0x0000_0100_0000_01b3))
}

/// `bytes` as floats (their own bytes, in the order of the machine: the state never leaves it).
fn floats_of(bytes: &[u8]) -> Vec<f32> {
    let mut floats = vec![0f32; bytes.len() / 4];
    // SAFETY: `floats` has room for `bytes.len() / 4 * 4` bytes, and `bytes` is a multiple of four (the caller takes sections of whole floats).
    unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), floats.as_mut_ptr().cast::<u8>(), floats.len() * 4) };
    floats
}

fn bytemuck_bytes(values: &[f32]) -> &[u8] {
    // SAFETY: an f32 slice reinterpreted as its bytes, same length in bytes and alignment 1.
    unsafe { std::slice::from_raw_parts(values.as_ptr().cast::<u8>(), std::mem::size_of_val(values)) }
}

const RETAINED_CACHE_OOM: &str = "not enough VRAM for retained expert cache (code 2)";

fn retained_cache_oom(error: &str) -> bool {
    error.strip_prefix("Straydog GPU: ").unwrap_or(error) == RETAINED_CACHE_OOM
}

/// A stage that does not fit predicts no cache; actual creation still enters the ordinary stage-reduction retry.
fn slot_plan_estimate(planned: Result<u64>) -> Result<u64> {
    match planned {
        Err(error) if retained_cache_oom(&error) => Ok(0),
        result => result,
    }
}

fn stage_only_minimum(fixed: u64, stage: u64, slot: u64, margin: u64, retained: bool) -> u64 {
    let minimum = fixed.saturating_add(stage.saturating_mul(slot)).saturating_add(margin);
    if retained { minimum.saturating_add(32768).saturating_add(2 << 20) } else { minimum }
}

/// One more try after an expert-slot allocation answered `code 2`. `refit` means the cache count has to be measured
/// again for the new staging count. Nothing here asks the device.
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct SlotAttempt {
    pub stage: u64,
    pub cache: u64,
    pub mirror: bool,
    pub refit: bool,
}

pub(crate) fn next_slot_attempt(stage: u64, cache: u64, mirror: bool, error: &str) -> Option<SlotAttempt> {
    if !error.contains(", code 2)") && !retained_cache_oom(error) {
        return None;
    }
    // Halve the staging count first, and never below 2: a stage of 1 cannot gather a prefill.
    if stage > 2 {
        return Some(SlotAttempt { stage: (stage / 2).max(2), cache, mirror: true, refit: true });
    }
    if stage != 2 {
        return None;
    }
    // The mirror's bytes do not depend on the cache, so a pin that fails at stage 2 is not helped by a smaller cache.
    if mirror && error.contains("expert slot staging mirror, code 2") {
        return Some(SlotAttempt { stage, cache, mirror: false, refit: false });
    }
    if cache == 0 {
        return None;
    }
    Some(SlotAttempt { stage, cache: cache / 2, mirror, refit: false })
}

#[cfg(test)]
mod kv_format_tests {
    use super::*;

    /// Decides: the rows' sizes. Q8_0's row is 272 bytes, a multiple of 16 (the 16-byte pieces the kernels read and copy), a
    /// position of a whole layer 1,088 bytes against FP16's 2,048, and Qwen3.8's 262,144-position K/V of thirteen layers 3.45 GiB
    /// against 6.5. FP16 keeps the rows the K/V had (128 floats); STRAYDOG_KV=f16 selects it and anything else Q8_0.
    #[test]
    fn rows_are_sized_for_their_format() {
        assert_eq!((KvFormat::F16.row_bytes(), KvFormat::F16.row_floats()), (512, KV_ROW_FLOATS_F16));
        assert_eq!((KvFormat::Q8.row_bytes(), KvFormat::Q8.row_floats()), (272, 68));
        assert_eq!(KvFormat::Q8.row_bytes() % 16, 0);
        assert_eq!(4 * KvFormat::Q8.row_bytes(), 1088);
        assert_eq!(13 * 262_144 * 4 * KvFormat::F16.row_bytes(), 13 << 29);
        let q8 = 13 * 262_144 * 4 * KvFormat::Q8.row_bytes();
        assert_eq!(q8, 3_707_764_736);
        assert_eq!(format!("{:.2}", q8 as f64 / (1u64 << 30) as f64), "3.45");
        assert_eq!(KvFormat::named(Some("f16")), KvFormat::F16);
        assert_eq!(KvFormat::named(Some("fp16")), KvFormat::F16);
        assert_eq!(KvFormat::named(None), KvFormat::Q8);
        assert_eq!(KvFormat::named(Some("q8")), KvFormat::Q8);
    }

    fn row(seed: u32, magnitude: f32) -> [f32; 256] {
        let mut state = seed.wrapping_mul(2_654_435_761).max(1);
        std::array::from_fn(|_| {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            (state as f32 / u32::MAX as f32 * 2.0 - 1.0) * magnitude
        })
    }

    /// Decides: the layout. The int8 of column c is byte c; the eight F16 scales follow at 256 + 2 * block, little-endian; a
    /// block's largest magnitude is held as ±127 times its scale.
    #[test]
    fn a_q8_row_holds_its_values_then_its_scales() {
        let mut values = [0f32; 256];
        for (column, value) in values.iter_mut().enumerate() {
            *value = (column as f32 - 128.0) / 16.0;
        }
        let packed = kv_q8_row(&values);
        for block in 0..8 {
            let part = &values[block * 32..block * 32 + 32];
            let top = part.iter().fold(0f32, |top, value| top.max(value.abs()));
            let scale = u16::from_le_bytes([packed[256 + 2 * block], packed[257 + 2 * block]]);
            assert_eq!(scale, formats::f32_to_f16(top / 127.0), "block {block}'s scale");
            let largest = (0..32).map(|at| block * 32 + at).max_by(|a, b| values[*a].abs().total_cmp(&values[*b].abs())).unwrap();
            assert_eq!((packed[largest] as i8).unsigned_abs(), 127, "block {block}'s largest value");
            assert_eq!((packed[largest] as i8) < 0, values[largest] < 0.0);
        }
        assert_eq!(packed[128] as i8, 0, "the zero at column 128");
    }

    /// Decides: the round trip. Every value comes back within half its block's scale (and the F16 scale's own rounding), a block
    /// that is all zero comes back zero with a zero scale, and a large value in one block leaves the others' precision alone.
    #[test]
    fn q8_rows_come_back_within_half_a_scale() {
        for seed in 1..200 {
            let magnitude = [1e-3f32, 0.1, 1.0, 30.0, 600.0][seed as usize % 5];
            let values = row(seed, magnitude);
            let packed = kv_q8_row(&values);
            let back = kv_q8_values(&packed);
            for block in 0..8 {
                let scale = formats::f16_to_f32(u16::from_le_bytes([packed[256 + 2 * block], packed[257 + 2 * block]]));
                for column in block * 32..block * 32 + 32 {
                    let error = (back[column] - values[column]).abs();
                    assert!(error <= scale * 0.5 * 1.001 + values[column].abs() * 1e-3, "seed {seed} column {column}: {} -> {}",
                            values[column], back[column]);
                }
            }
        }
        let zero = kv_q8_values(&kv_q8_row(&[0f32; 256]));
        assert!(zero.iter().all(|value| *value == 0.0));
        assert!(kv_q8_row(&[0f32; 256]).iter().all(|byte| *byte == 0));
        let mut values = row(7, 1.0);
        let before = kv_q8_row(&values);
        values[3] = 500.0;
        let after = kv_q8_row(&values);
        assert_eq!(before[32..256], after[32..256], "the other blocks' values");
        assert_eq!(before[258..272], after[258..272], "the other blocks' scales");
        assert_eq!(after[3] as i8, 127);
    }
}

#[cfg(test)]
mod layer_rows_tests {
    use super::{layer_rows_refusal, layer_rows_room, ALLOCATION_TAIL};

    /// Decides: how many of a pass's hidden rows (40 KB each) the VRAM layer order leaves holds beside the slots' margin, and that a pass of
    /// more is refused with why: 65,536 rows (2.5 GiB) in 3.5 GiB, not 131,072 (5 GiB); nothing in less than the margin.
    #[test]
    fn a_pass_holds_its_rows_in_vram_where_they_fit() {
        const GIB: u64 = 1 << 30;
        let margin = 64 << 20;
        assert_eq!(layer_rows_room(GIB + margin + 2 * ALLOCATION_TAIL, margin), GIB / 40_960);
        assert_eq!(layer_rows_room(margin, margin), 0);
        assert!(layer_rows_refusal(65_536, 7 * GIB / 2, margin).is_none());
        let refused = layer_rows_refusal(131_072, 7 * GIB / 2, margin).unwrap();
        assert_eq!(refused, "5.00 GiB of rows, 3.50 GiB of VRAM free");
        assert!(layer_rows_refusal(16_384, 640 << 20, margin).is_some());
        assert!(layer_rows_refusal(16_384, (640 << 20) + margin + 2 * ALLOCATION_TAIL, margin).is_none());
    }
}


#[cfg(test)]
mod rows_overlap_tests {
    use super::{layer_rows_refusal, rows_lock_refusal, rows_ring_shape, PageAlignedFloats, ALLOCATION_TAIL, WIDTH};

    /// Decides: the ring is two slots of the batch's rows where the pass has more rows than a batch, one slot where the pass is a single chunk
    /// (never more rows than the pass has), and it takes the VRAM budget by the rule the held rows follow: 2 x 2048 rows (160 MiB) fit in the
    /// 0.49 GiB that 16,384 rows (0.62 GiB) do not.
    #[test]
    fn the_ring_is_two_chunks_and_fits_where_the_whole_rows_do_not() {
        assert_eq!(rows_ring_shape(16_384, 2048), (2048, 2));
        assert_eq!(rows_ring_shape(2049, 2048), (2048, 2));
        assert_eq!(rows_ring_shape(2048, 2048), (2048, 1));
        assert_eq!(rows_ring_shape(700, 2048), (700, 1));
        let margin = 64 << 20;
        let free = (0.49 * (1u64 << 30) as f64) as u64;
        assert!(layer_rows_refusal(16_384, free, margin).is_some(), "the whole rows do not fit");
        let (slot, slots) = rows_ring_shape(16_384, 2048);
        assert!(layer_rows_refusal(slot * slots, free, margin).is_none(), "the ring does");
        // (and is refused, with why, where even it does not)
        let tight = (slot * slots * WIDTH as u64 * 4) + margin + 2 * ALLOCATION_TAIL - 1;
        assert!(layer_rows_refusal(slot * slots, tight, margin).is_some());
        assert!(layer_rows_refusal(slot * slots, tight + 1, margin).is_none());
    }

    /// Decides: the page-locked rows are refused, with how much was asked and how much may be locked, where they exceed what may be locked now;
    /// taken at exactly that.
    #[test]
    fn the_host_rows_are_page_locked_only_within_what_may_be_locked() {
        const GIB: u64 = 1 << 30;
        let rows = 16_384 * WIDTH as u64 * 4;
        assert!(rows_lock_refusal(rows, u64::MAX).is_none());
        assert!(rows_lock_refusal(rows, rows).is_none());
        assert!(rows_lock_refusal(rows, rows - 1).is_some());
        let refused = rows_lock_refusal(rows, GIB / 4).unwrap();
        assert!(refused.starts_with("0.6") && refused.ends_with(" GiB of rows to page-lock, 0.25 GiB lockable"), "{refused}");
        assert!(rows_lock_refusal(rows, 0).is_some());
    }

    /// Decides: the pass's rows begin on a page boundary and are all zero, in the number asked for, whatever the allocator's alignment, and
    /// whole rows end on one too (a row is ten pages), so the pages locked for them are theirs alone.
    #[test]
    fn the_rows_a_pass_locks_begin_on_a_page_and_are_zeroed() {
        let mut firsts = std::collections::HashSet::new();
        let mut held = Vec::new();
        for rows in [1usize, 3, 512, 2049] {
            let mut floats = PageAlignedFloats::zeroed(rows * WIDTH).unwrap();
            assert_eq!(floats.len(), rows * WIDTH);
            assert_eq!(floats.as_ptr() as usize % 4096, 0);
            assert_eq!((floats.as_ptr() as usize + floats.len() * 4) % 4096, 0);
            assert!(floats.iter().all(|value| *value == 0.0));
            floats[0] = 1.0;
            let last = floats.len() - 1;
            floats[last] = 2.0;
            assert_eq!((floats[0], floats[last]), (1.0, 2.0));
            firsts.insert(floats.as_ptr() as usize);
            held.push(floats);
        }
        assert_eq!(firsts.len(), 4, "four distinct allocations");
        assert!(PageAlignedFloats::zeroed(usize::MAX).is_none());
    }
}

#[cfg(test)]
mod tests {
    /// Decides: zeroed floats come zeroed and in the number asked for, and a size no machine has is refused where `vec![0f32; n]` would end the process.
    #[test]
    fn zeroed_floats_are_zero_and_a_size_no_machine_has_is_refused() {
        let floats = super::zeroed_floats(1 << 20).unwrap();
        assert_eq!(floats.len(), 1 << 20);
        assert!(floats.iter().all(|value| *value == 0.0));
        assert!(super::zeroed_floats(0).unwrap().is_empty());
        assert!(super::zeroed_floats(usize::MAX / 2).is_none(), "a layout that overflows");
        // (the result goes through black_box: an allocation that is only checked for null may be assumed to succeed, and never made)
        assert!(std::hint::black_box(super::zeroed_floats(std::hint::black_box(1 << 46))).is_none(), "a valid layout of 256 TiB, more than a process can address");
    }

    /// Code 2 halves the staging count down to 2, then the cache down to 0. Only the staging mirror's own refusal at
    /// stage 2 drops the mirror, and the cache stays. Any other refusal is not retried.
    #[test]
    fn an_expert_slot_pool_refused_with_code_2_shrinks_then_drops_its_mirror() {
        let refused = "out of memory (hybrid_slots.hpp:157, code 2)";
        let pin = "out of memory (expert slot staging mirror, code 2)";
        let next = super::next_slot_attempt;
        assert_eq!(next(32, 1000, true, refused), Some(super::SlotAttempt { stage: 16, cache: 1000, mirror: true, refit: true }));
        assert_eq!(next(4, 50, true, refused), Some(super::SlotAttempt { stage: 2, cache: 50, mirror: true, refit: true }));
        assert_eq!(next(2, 40, true, refused), Some(super::SlotAttempt { stage: 2, cache: 20, mirror: true, refit: false }));
        assert_eq!(next(2, 1, true, refused), Some(super::SlotAttempt { stage: 2, cache: 0, mirror: true, refit: false }));
        assert_eq!(next(2, 0, true, refused), None);
        assert_eq!(next(2, 40, true, pin), Some(super::SlotAttempt { stage: 2, cache: 40, mirror: false, refit: false }));
        assert_eq!(next(2, 40, false, refused), Some(super::SlotAttempt { stage: 2, cache: 20, mirror: false, refit: false }));
        assert_eq!(next(2, 0, false, pin), None);
        assert_eq!(next(32, 10, true, "invalid Straydog expert slot pool"), None);
        assert_eq!(next(1, 10, true, refused), None);
    }
}

#[cfg(test)]
mod ordinary_prefill_estimate_tests {
    use super::*;
    #[test]
    fn predicted_borrowed_batches_share_the_actual_workspace_boundaries() {
        let full=prefill_workspace_bytes(LONG_PREFILL_ROWS, false)+2*ALLOCATION_TAIL;
        assert_eq!(widened_prefill_rows(256,full,false),4096);
        assert_eq!(widened_prefill_rows(256,full-1,false),2048);
        let half=prefill_workspace_bytes(2048, false)+2*ALLOCATION_TAIL;
        assert_eq!(widened_prefill_rows(256,half-1,false),1024);
        assert_eq!(widened_prefill_rows(256,0,false),256);
        assert_eq!(widened_prefill_rows(8192,full,false),8192);
    }

    /// Decides: CUDA's grouped prompt experts take MOE_GROUPED_ROW floats a workspace row, so the VRAM of a 400-row batch of the F32 layout holds
    /// 512 of theirs; a decode pass's sixteen rows keep MOE_ROW, and without them (the F32 GEMMs, HIP) the rows are MOE_ROW as before.
    #[test]
    fn grouped_prompt_experts_take_a_narrower_workspace_row() {
        assert_eq!((MOE_ROW, MOE_GROUPED_ROW), (49_302, 33_702));
        assert_eq!(prefill_moe_floats(384, false), 384 * MOE_ROW + 65536);
        assert_eq!(prefill_moe_floats(384, true), 384 * MOE_GROUPED_ROW + 65536);
        assert_eq!(prefill_moe_floats(8, true), prefill_moe_floats(8, false), "a decode pass's rows keep their layout");
        assert!(prefill_workspace_bytes(512, true) < prefill_workspace_bytes(400, false));
        assert!(prefill_moe_floats(2048, true) >= 2048 * BATCH_SCRATCH_ROW, "the other stages' row scratch stays beneath it");
    }
}

#[cfg(test)]
mod wide_batch_workspace_tests {
    use super::*;

    #[test]
    fn the_experts_workspace_of_whole_layers_is_what_it_was_up_to_a_chunk() {
        for rows in [1, 256, 1024, 2048, 4095, 4096] {
            assert_eq!(moe_workspace_floats(rows, false), rows * MOE_ROW + 65536, "{rows} rows");
        }
        // (a chunk, 4096 rows, whatever the batch; the other stages' scratch a row beyond it)
        assert_eq!(moe_workspace_floats(6144, false), 4096 * MOE_ROW + 65536);
        assert_eq!(moe_workspace_floats(8192, false), 8192 * BATCH_SCRATCH_ROW);
    }

    #[test]
    fn a_layer_in_parts_takes_a_third_less_of_the_experts_workspace_and_none_more_for_a_wide_batch() {
        assert_eq!(MOE_PART_ROW, 32982);
        for rows in [24, 256, 1024, 2048, 4095, 4096] {
            assert_eq!(moe_workspace_floats(rows, true), rows * MOE_PART_ROW + 65536, "{rows} rows");
        }
        // (up to sixteen rows keep the size they had)
        for rows in 1..=16 {
            assert_eq!(moe_workspace_floats(rows, true), rows * MOE_ROW + 65536, "{rows} rows");
        }
        // (4096 rows' 808 MB are 540: the room a wide batch's rows take; 8192 and up to 10300 rows' other scratch is within the chunk's)
        assert_eq!(moe_workspace_floats(4096, true) * 4 >> 20, 515);
        for rows in [8192, 10_000, 10_300] {
            assert_eq!(moe_workspace_floats(rows, true), moe_workspace_floats(4096, true), "{rows} rows");
        }
        assert!(moe_workspace_floats(PREFILL_ROWS_MAX, true) > moe_workspace_floats(4096, true));
        // (a decode pass's eight rows keep token_moe's layout whatever the batch: 49302 floats a row)
        for rows in 1..=64 {
            assert!(moe_workspace_floats(rows, true) >= rows.min(8) * MOE_ROW + 65536, "{rows} rows");
        }
        // (the native sizes: whole layers 49302 and a layer in parts 32982 floats a row of the chunk, 65536 for the tables)
        assert_eq!((MOE_ROW, MOE_PART_ROW), (49302, 32982));
    }

    #[test]
    fn the_workspace_holds_the_experts_chunk_and_the_other_stages_rows_at_every_width() {
        for parts in [false, true] {
            let (row, scratch) = if parts { (MOE_PART_ROW, PART_SCRATCH_ROW) } else { (MOE_ROW, BATCH_SCRATCH_ROW) };
            for rows in (1..=PREFILL_ROWS_MAX).step_by(7).chain([PREFILL_ROWS_MAX]) {
                let floats = moe_workspace_floats(rows, parts);
                assert!(floats >= rows.min(MOE_CHUNK_ROWS) * row + 65536 && floats >= rows * scratch, "{rows} rows, parts {parts}");
            }
        }
    }
}

#[cfg(test)]
mod reserve_accounting_tests {
    use super::{after_lending_pool, MemoryAccounting};

    #[test]
    fn lending_returns_pool_reserve_but_keeps_kv_and_partial_charges() {
        // Raw fixed state=500, old pool=400; reserves: pool60, KV30 and CPU-partial10.
        // A100-byte stage with one20-byte reserve replaces the pool.
        assert_eq!(after_lending_pool(1000, 400, 60, 100, 20).unwrap(), 660);
        // Without staging, both the pool's raw bytes and its reserve are returned.
        assert_eq!(after_lending_pool(1000, 400, 60, 0, 0).unwrap(), 540);
    }

    #[test]
    fn lending_an_absent_pool_charges_the_new_stage() {
        assert_eq!(after_lending_pool(540, 0, 0, 100, 20).unwrap(), 660);
    }

    #[test]
    fn lending_rejects_unowned_bytes_and_overflow() {
        assert!(after_lending_pool(10, 11, 0, 0, 0).is_err());
        assert!(after_lending_pool(10, 5, 6, 0, 0).is_err());
        assert!(after_lending_pool(u64::MAX, 0, 0, 1, 0).is_err());
    }

    #[test]
    fn memory_snapshot_retains_raw_telemetry_and_disjoint_domains() {
        let snapshot = MemoryAccounting::from_words([900, 2000, 100, 5, 120, 256 << 20,
            400, 60, 3, 200, 20, 1, 100, 20, 1, 3]);
        assert_eq!(snapshot.requested_used, 900);
        assert_eq!(snapshot.effective_used().unwrap(), 1000);
        assert_eq!(snapshot.pool_reserve + snapshot.kv_reserve + snapshot.partial_reserve, snapshot.reserve);
        let record = snapshot.record();
        assert_eq!(record["requested_used_bytes"], 900);
        assert_eq!(record["cpu_partial_reserve_bytes"], 20);
        assert_eq!(record["requested"], true);
        assert_eq!(record["segmented"], true);
        assert_eq!(record["disabled"], false);
        let overflow = MemoryAccounting::from_words([u64::MAX, u64::MAX, 1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1]);
        assert!(overflow.effective_used().is_err());
    }
}

#[cfg(test)]
mod reserve_stage_retry_tests {
    use super::{next_slot_attempt, slot_plan_estimate, stage_only_minimum, Result, RETAINED_CACHE_OOM};

    fn stage_fixture(max_stage: u64, fatal: Option<&str>) -> Result<Vec<u64>> {
        let mut stage = 32;
        let mut attempted = Vec::new();
        loop {
            attempted.push(stage);
            let plan = if let Some(error) = fatal { Err(error.to_owned()) }
                else if stage <= max_stage { Ok(7) }
                else { Err(format!("Straydog GPU: {RETAINED_CACHE_OOM}")) };
            let cache = slot_plan_estimate(plan)?;
            if stage <= max_stage { return Ok(attempted); }
            // The native create repeats its exact fit before allocating and emits this refusal.
            let error = format!("Straydog GPU: {RETAINED_CACHE_OOM}");
            let Some(next) = next_slot_attempt(stage, cache, true, &error) else { return Err(error) };
            stage = next.stage;
        }
    }

    #[test]
    fn reserve_stage_refusal_reaches_the_existing_halving_retry() {
        assert_eq!(stage_fixture(8, None).unwrap(), [32, 16, 8]);
        assert_eq!(slot_plan_estimate(Err(RETAINED_CACHE_OOM.into())).unwrap(), 0);
        assert!(stage_fixture(1, None).is_err(), "stage2 must stop instead of retrying forever");
        assert!(next_slot_attempt(2, 0, true, RETAINED_CACHE_OOM).is_none());
    }

    #[test]
    fn reserve_stage_retry_does_not_swallow_non_oom_or_cleanup_errors() {
        for error in ["invalid expert slot capacity plan", "GPU copy failure", "another failure (code 2)",
                      "Straydog GPU: not enough VRAM for retained expert cache (code 2); cleanup failed"] {
            assert_eq!(stage_fixture(8, Some(error)).unwrap_err(), error);
            assert!(next_slot_attempt(32, 0, true, error).is_none());
        }
        assert!(next_slot_attempt(32, 0, true, "out of memory (file.hpp:1, code 2)").is_some());
    }

    #[test]
    fn reserve_stage_only_floor_keeps_legacy_allowance_and_fixed_reserve() {
        let fixed = 5000 + (4 << 20); // Includes live K/V and CPU-partial reserves already.
        let raw_floor = fixed + 2 * 65536 + 4096;
        assert_eq!(stage_only_minimum(fixed, 2, 65536, 4096, false), raw_floor);
        assert_eq!(stage_only_minimum(fixed, 2, 65536, 4096, true), raw_floor + 32768 + (2 << 20));
    }
}
