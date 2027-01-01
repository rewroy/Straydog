//! GPU memory budget accounting, K/V format encoding, and prefill/slot sizing.

use crate::formats;
use super::*;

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
    pub(super) fn from_words(values: [u64; 16]) -> Self {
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
pub(super) fn after_lending_pool(used: u64, pool_requested: u64, pool_reserve: u64, stage_requested: u64, stage_reserve: u64) -> Result<u64> {
    used.checked_sub(pool_requested).and_then(|bytes| bytes.checked_sub(pool_reserve))
        .and_then(|bytes| bytes.checked_add(stage_requested)).and_then(|bytes| bytes.checked_add(stage_reserve))
        .ok_or_else(|| "Straydog lent pool accounting overflow".into())
}

/// Whether the expert slots keep what they hold across a growth of the K/V (the pool in chunks, gpu/core.hpp's `retained_requested` reads the
/// same), selected before placement: unless STRAYDOG_KV_CACHE_RETAIN=0. Two RTX 3090 (IQ3_S,
/// context 262144, served) grew the K/V for a 95,204-token prompt in 1.60 s with it where they took 3.36 s without, the 19 scenarios of the
/// fixed benchmark as fast (98.9 and 98.7 s) with no error; one RTX 5070 Ti had grown it in 0.12-0.27 s where it took 1.04-1.55 s, and one
/// R9700 in 0.11 s where it took 1.5-1.8 s, its GPU tests passing with it (kv_cache_retain_gpu, kv_growth_vram_gpu, behind_gpu, giveback_gpu).
pub fn kv_cache_retention_requested() -> bool {
    kv_cache_retention_named(std::env::var("STRAYDOG_KV_CACHE_RETAIN").ok().as_deref())
}

pub(super) fn kv_cache_retention_named(value: Option<&str>) -> bool {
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


/// The native library pads every VRAM allocation (allocation_tail in kernels.cpp).
pub const ALLOCATION_TAIL: u64 = 64;
/// The largest batch the ordinary partially resident prefill can borrow cache VRAM for.
pub(crate) const LONG_PREFILL_ROWS: u64 = 4096;
pub(super) const MOE_ROW: u64 = 11 * 4480 + 22;
/// The rows of a prompt batch a fully resident decoder's workspaces hold at most (the native `prefill_rows_max`).
pub const PREFILL_ROWS_MAX: u64 = 16384;
/// The rows whose experts a layer part of a batch runs at once (the native `moe_chunk_rows`): a wider batch runs them in chunks of this many.
pub const MOE_CHUNK_ROWS: u64 = 4096;
/// The floats of the row scratch a batch's stages other than the experts take a row, of whole layers and of a layer in parts (the native
/// `batch_scratch_row` and `part_scratch_row`).
pub(super) const BATCH_SCRATCH_ROW: u64 = 25924;
pub(super) const PART_SCRATCH_ROW: u64 = 13000;
/// The floats of a resident MoE workspace a row of the experts' chunk takes in a layer in parts (the native `moe_compact_row`): MOE_ROW less the F32
/// product rows (7040 floats a row) and the gate and up scratch the grouped FP16 path does not use (9280): its products and inputs are halves, 4800.
pub(super) const MOE_PART_ROW: u64 = 4800 + 11 * 2560 + 22;
/// The floats of a resident MoE workspace a row of a prompt batch takes on CUDA's grouped FP16 and INT8 experts (the native `moe_grouped_row`):
/// MOE_ROW less the F32 gate and up rows and product rows that only the F32 and HIP paths write (21,120 floats a row), with the front their FP16
/// products (3,520), FP16 inputs (1,280), INT8 inputs (640) and scales (80) take in their place. A layer-order batch row 258 -> 196 KB.
pub(super) const MOE_GROUPED_ROW: u64 = 5520 + 11 * 2560 + 22;

/// The floats of a resident MoE workspace for batches of up to `rows` rows (the native `moe_workspace_floats`): the experts' of a chunk and their
/// tables, the row scratch of the batch's other stages, and what a decode pass reads (49302 floats a row of up to sixteen, which keeps what every batch
/// had). `rows` * MOE_ROW + 65536 up to a chunk, where the layers are whole.
pub(crate) fn moe_workspace_floats(rows: u64, parts: bool) -> u64 {
    let (row, scratch) = if parts { (MOE_PART_ROW, PART_SCRATCH_ROW) } else { (MOE_ROW, BATCH_SCRATCH_ROW) };
    (rows.min(MOE_CHUNK_ROWS) * row + 65536).max(rows * scratch).max(rows.min(QWEN_VERIFY_MAX as u64) * MOE_ROW + 65536)
}
/// Rows of the peer's batch one pass of expert-parallel help takes (see `@moe:helper`).
pub(super) const HELP_ROWS: u64 = 2048;
pub const VERIFY_MAX: usize = 8;
/// Expanded speculative/E2 verification capacity for Qwen4 / Qwen3.8 (up to 64 total rows, <= 14 per slot).
pub const QWEN_VERIFY_MAX: usize = 64;
pub const VOCABULARY: u64 = 248320;
/// The floats after a decode head's logits that the device fills with its non-finite checks' verdicts.
pub(super) const DECODE_HEAD_FLAGS: u64 = 64;

/// The workspace of the fully resident decoder's spans for a prefill capacity.
pub fn decoder_workspace_bytes(capacity: u64) -> u64 {
    (capacity * 15364 + 1024 * 2564 + 8) * 4
}

/// The floats of a partially resident prompt batch's MoE workspace at `capacity` rows: MOE_ROW a row, or (`grouped`: CUDA's grouped FP16 and
/// INT8 experts, [`Backend::configure_gemm`]) MOE_GROUPED_ROW, with a decode pass's sixteen rows of MOE_ROW and the other stages' row scratch
/// kept beneath it.
pub(super) fn prefill_moe_floats(capacity: u64, grouped: bool) -> u64 {
    if grouped {
        (capacity * MOE_GROUPED_ROW + 65536).max(capacity.min(QWEN_VERIFY_MAX as u64) * MOE_ROW + 65536).max(capacity * BATCH_SCRATCH_ROW)
    } else {
        capacity * MOE_ROW + 65536
    }
}

pub(super) fn prefill_workspace_bytes(capacity: u64, grouped: bool) -> u64 {
    prefill_moe_floats(capacity, grouped) * 4 + decoder_workspace_bytes(capacity)
}

pub(super) fn widened_prefill_rows(current: u64, free: u64, grouped: bool) -> u64 {
    [LONG_PREFILL_ROWS, 2048, 1024].into_iter()
        .find(|&capacity| capacity > current && prefill_workspace_bytes(capacity, grouped) + 2 * ALLOCATION_TAIL <= free)
        .unwrap_or(current)
}

/// The batches a layer-order pass may take, widest first.
pub(super) const LAYER_CAPACITIES: [u64; 9] = [2048, 1024, 512, 256, 128, 64, 32, 16, 8];

/// The narrowest batch a pass takes to leave its rows' ring room ([`Backend::layer_ring_capacity`]): the narrowest it was measured at.
pub(super) const RING_LEAST_ROWS: u64 = 256;

/// The step a batch is narrowed by to leave its rows' ring room: the experts' tile of 64 rows.
pub(super) const RING_STEP_ROWS: u64 = 64;

/// [`Backend::layer_ring_capacity`] with the slots' `margin`.
pub(super) fn ring_capacity(bank_bytes: u64, free: u64, margin: u64, capacity: u64, rows: u64, ring: bool, held: bool, grouped: bool, width: usize) -> u64 {
    let row = width as u64 * 4;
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
    use super::{prefill_workspace_bytes, ring_capacity, ALLOCATION_TAIL};
    const WIDTH: usize = crate::shape::QWEN38.hc_width();

    /// Decides: a pass whose rows fit whole beside its batch keeps the batch; one whose rows go to the host and move beside the compute steps
    /// its batch down 64 rows at a time until the rows' ring fits beside it, to 256 rows at the least; one whose rows do not move beside the compute, or a batch
    /// with room for the ring already, is left as it is.
    #[test]
    fn a_batch_steps_down_only_to_leave_the_rows_ring_its_room() {
        const MIB: u64 = 1 << 20;
        let (bank, margin, row) = (1060 * MIB, 64 * MIB, WIDTH as u64 * 4);
        // (the 35,910-token pass on the PC: 512-row batches leave the margin and 11 MB beside them)
        let free = bank + prefill_workspace_bytes(512, false) + margin + 3 * ALLOCATION_TAIL + 11 * MIB;
        assert_eq!(ring_capacity(bank, free, margin, 512, 35_910, true, true, false, WIDTH), 384, "the ring of 2 x 512 rows (40 MiB) does not fit, of 2 x 384 does");
        assert_eq!(ring_capacity(bank, free, margin, 512, 35_910, false, true, false, WIDTH), 512, "rows that do not move beside the compute: as before");
        assert_eq!(ring_capacity(bank, free, margin, 512, 200, true, true, false, WIDTH), 512, "200 rows held whole beside the batch: as before");
        // (600 rows, 24.6 MB, fit whole in 30 MiB beside 512-row batches; their ring of two 512-row slots does not)
        let some = bank + prefill_workspace_bytes(512, false) + margin + 3 * ALLOCATION_TAIL + 30 * MIB;
        assert_eq!(ring_capacity(bank, some, margin, 512, 600, true, true, false, WIDTH), 512, "rows held whole: as before");
        assert_eq!(ring_capacity(bank, some, margin, 512, 600, true, false, false, WIDTH), 448, "rows not to be held (STRAYDOG_LAYER_ROWS_VRAM=0) take the ring");
        let roomy = free + 2 * 512 * row + 2 * ALLOCATION_TAIL;
        assert_eq!(ring_capacity(bank, roomy, margin, 512, 35_910, true, true, false, WIDTH), 512, "a ring that fits beside 512 rows: 512");
        let tight = bank + prefill_workspace_bytes(256, false) + margin + 3 * ALLOCATION_TAIL;
        assert_eq!(ring_capacity(bank, tight, margin, 256, 35_910, true, true, false, WIDTH), 256, "no batch of 256 or more leaves the ring room: as it was");
    }
}

/// The rows of a layer-order pass's hidden state (`width` values each: Qwen3.8's 40 KB) that `free` bytes of VRAM hold beside the slots' `margin`.
pub(crate) fn layer_rows_room(free: u64, margin: u64, width: usize) -> u64 {
    free.saturating_sub(margin + 2 * ALLOCATION_TAIL) / (width as u64 * 4)
}

/// Why `rows` rows of `width` values do not fit in `free` bytes beside `margin` ([`layer_rows_room`]); None where they do.
pub(crate) fn layer_rows_refusal(rows: u64, free: u64, margin: u64, width: usize) -> Option<String> {
    let gib = |bytes: u64| bytes as f64 / (1u64 << 30) as f64;
    (rows > layer_rows_room(free, margin, width))
        .then(|| format!("{:.2} GiB of rows, {:.2} GiB of VRAM free", gib(rows * width as u64 * 4), gib(free)))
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
/// BLAS (16), QSA 2-stage histogram (`qsa_two_bytes` = 8 MiB) and attention scores (`max(256*24*2052*4, 64*16*65*258*4)` = 68,689,920 B).
pub(super) const DEVICE_WORKSPACES: u64 = (64 + 64 + 128 + 32 + 16 + 8 << 20) + 64 * 16 * 65 * 258 * 4;

/// The VRAM [`Backend::state_plan`] and `sd_create` count of a budget of one GPU for a partially resident Qwen3.8 without a drafter, K/V
/// in host memory: its workspaces, the indexers and scratch of a K/V of `kv` positions, the recurrent state and the K/V stage.
pub fn partial_state_bytes(kv: u64, context: u64, prefill: u64, budget: u64, shape: crate::shape::Shape) -> u64 {
    let delta_layers = shape.delta_layers() as u64;
    let (delta, conv) = (delta_layers * shape.delta_value_heads as u64 * 128 * 128 * 4, delta_layers * 4 * shape.delta_channels() as u64 * 4);
    let (indexers, scratch) = (shape.attention_layers() as u64 * ((kv / 4 + 1) * 128 + INDEX_HISTORY) * 4, 256 * (kv / 4 + 1) * 4);
    let stage = context.min(budget / 64 / 4096);
    DEVICE_WORKSPACES + (context.min(prefill) * MOE_ROW + 65536) * 4 + delta + conv + 10 * shape.hc_width() as u64 * 4 + indexers + scratch
        + if stage >= 256 { stage * 4096 } else { 0 }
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

    pub(super) fn named(name: Option<&str>) -> KvFormat {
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

pub(super) const RETAINED_CACHE_OOM: &str = "not enough VRAM for retained expert cache (code 2)";

pub(super) fn retained_cache_oom(error: &str) -> bool {
    error.strip_prefix("Straydog GPU: ").unwrap_or(error) == RETAINED_CACHE_OOM
}

/// A stage that does not fit predicts no cache; actual creation still enters the ordinary stage-reduction retry.
pub(super) fn slot_plan_estimate(planned: Result<u64>) -> Result<u64> {
    match planned {
        Err(error) if retained_cache_oom(&error) => Ok(0),
        result => result,
    }
}

pub(super) fn stage_only_minimum(fixed: u64, stage: u64, slot: u64, margin: u64, retained: bool) -> u64 {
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
