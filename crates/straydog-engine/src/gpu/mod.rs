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
use crate::shape::{self, Shape};


mod budget;
mod cpu_experts;
mod dflash2;
mod exec;
mod host_rows;
mod hybrid;
pub mod ledger;
mod prefill;
mod state;
#[cfg(test)]
mod tests;

pub(crate) use budget::moe_workspace_floats;
pub use budget::{
    kv_cache_retention_requested, kv_q8_row, kv_q8_values, kv_row_floats, partial_state_bytes,
    decoder_workspace_bytes, KvFormat, MemoryAccounting, ALLOCATION_TAIL, KV_CACHE_RETAIN_COUNTERS,
    KV_ROW_FLOATS_F16, MOE_CHUNK_ROWS, PREFILL_ROWS_MAX, QWEN_VERIFY_MAX, VERIFY_MAX, VOCABULARY,
};
pub(crate) use budget::{
    layer_rows_refusal, next_slot_attempt, rows_lock_refusal, rows_ring_shape, LONG_PREFILL_ROWS,
};
#[allow(unused_imports)]
use budget::*;

pub use cpu_experts::{
    cpu_error, expert_bytes, load_iq_tables, CpuExperts, SpanAbort, SPAN_ABORTED,
};
pub use dflash2::{
    dflash2_copy_tap, DFlash2BatchSlot, DFlash2IngestSlot, DFlash2RingSnapshot, DFLASH2_BATCH_MAX_PAIRS,
    DFLASH2_BATCH_MAX_SLOTS, DFLASH2_GPU_OPERANDS,
};
#[allow(unused_imports)]
use cpu_experts::*;

pub use host_rows::{
    fail_streamed_chunk, gather_ahead_on, host_alloc, host_free, host_registers_read_only,
    host_visible, lock_host_range, refuse_host_allocations, refuse_host_copies, unlock_host_range,
    zeroed_floats, Filler, HostRows, PageAlignedFloats, PageLock, RowsLock, RowsOverlap,
    RowsOverlapBegin, HOST_NO_MEMORY,
};
#[allow(unused_imports)]
use host_rows::*;

pub use ledger::{Held, Parts};
pub use state::BackendParkedSlotMeta;
pub use straydog_gpu::ffi::sd_batch_slot as BatchSlot;
pub use straydog_gpu::ffi::sd_prefill_slot as PrefillSlot;
pub use straydog_gpu::ffi::sd_verify_commit_slot as VerifyCommitSlot;

/// Per-VRAM-slot device state buffers owned by [`Backend`] when `vram_slots >= 2` (Design §3.1).
/// Slot 1+ buffers are NOT inserted into `Backend.states` under `@delta:`/`@conv:`/`@ple:` keys
/// so `reset_state()` can never wipe inactive slots.
#[derive(Default)]
struct BackendSlotState {
    states: HashMap<String, Entry>,
    #[allow(dead_code)]
    snapshots: HashMap<usize, *mut c_void>,
    #[allow(dead_code)]
    dflash2_rings: Option<(*mut c_void, *mut c_void)>,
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


/// A software wait timeout whose native queues were drained and export counters aligned.
pub const HYBRID_WAIT_RECOVERED: &str = "the GPU wait timed out; the interrupted pass was discarded";

/// A head's rows: each row's first maximum, its logits and its probability when asked.
/// A verification head's rows for drawing the next tokens: every logit, or (`Top`) each row's greatest logits with their
/// tokens, most likely first and the lower token first on a tie. Penalized draws must prove these raw candidates are
/// complete after the penalty, or re-read full logits from retained hidden rows (Sampling::target_read_top).
pub enum Scores {
    Logits(Vec<f32>),
    Top(Vec<Vec<(f32, u32)>>),
    TopZ {
        rows: Vec<Vec<(f32, u32)>>,
        totals: Vec<f64>,
    },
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
    /// Pre-verified, already-formatted host bytes uploaded immediately even while file-backed uploads are deferred.
    Inline(&'a [u8]),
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
/// Whether STRAYDOG_VRAM_DIAGNOSTIC=1: every device allocation then keeps what holds it ([`Backend::memory_items`]).
pub(crate) fn vram_diagnostic() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("STRAYDOG_VRAM_DIAGNOSTIC").as_deref() == Ok("1"))
}

/// Names what a device allocation holds, under [`vram_diagnostic`].
pub(crate) fn vram_tag(handle: *mut c_void, pointer: *const c_void, what: &str) {
    if !vram_diagnostic() || pointer.is_null() {
        return;
    }
    if let Ok(text) = std::ffi::CString::new(what) {
        // SAFETY: a live handle; the library copies the text and leaves an address it does not hold alone.
        unsafe { ffi::sd_label_allocation(handle, pointer.cast_mut(), text.as_ptr()) };
    }
}

/// Names a buffer by the line that asked for it, under [`vram_diagnostic`].
pub(crate) fn vram_tag_caller(handle: *mut c_void, pointer: *const c_void, at: &std::panic::Location<'_>) {
    if vram_diagnostic() {
        let file = at.file().rsplit(['/', '\\']).next().unwrap_or(at.file());
        vram_tag(handle, pointer, &format!("buffer {file}:{}", at.line()));
    }
}

/// A weight's key with its layer numbers taken out, so that one role of every layer sums to one line: `blk.12.attn_qkv` -> `blk.*.attn_qkv`.
fn weight_role(key: &str) -> String {
    key.split('.').map(|part| if !part.is_empty() && part.bytes().all(|byte| byte.is_ascii_digit()) { "*" } else { part })
        .collect::<Vec<_>>().join(".")
}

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

impl StatePart {
    /// Clone a host-backed state part (returns `None` if it owns a VRAM buffer).
    pub fn clone_host(&self) -> Option<Self> {
        self.device.is_none().then(|| Self {
            key: self.key.clone(),
            offset: self.offset,
            pitch: self.pitch,
            width: self.width,
            height: self.height,
            first: self.first,
            data: self.data.clone(),
            device: None,
        })
    }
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

/// Resident pre-converted FP16 vision tower weights cached in spare VRAM (`qwen_vision.rs`).
pub(crate) struct VisionResident {
    pub key: (u64, Option<std::time::SystemTime>, usize, String),
    pub buffer: crate::ops::Buffer,
    pub block_offsets: Vec<([u64; 4], [u64; 8])>,
    pub merger_offsets: ([u64; 2], [u64; 4]),
}

/// Resident shared 256-token Paged KV pool metadata on one [`Backend`] (`SlotLayout::SharedPaged`).
#[derive(Clone, Debug)]
#[allow(dead_code)]
pub(crate) struct PagedKvInfo {
    pub qsa_layers: u32,
    pub total_pages: u32,
    pub max_slots: u32,
    pub max_pages_per_slot: u32,
    pub kv_planes: u32,
    pub kv_pool: *mut c_void,
    pub index_pool: *mut c_void,
}

/// One device, its stream and an explicit VRAM budget.
pub struct Backend {
    handle: *mut c_void,
    pub ordinal: usize,
    cache: HashMap<String, Entry>,
    resident: HashSet<String>,
    plans: HashMap<String, *mut c_void>,
    helper_plans: HashMap<String, *mut c_void>,
    /// Experts on both GPUs: each layer part's rows plan (Backend::register_moe_rows), handed to its decoder layer.
    rows_plans: HashMap<String, *mut c_void>,
    decoder_layers: HashSet<usize>,
    states: IndexMap<String, Entry>,
    checkpoints: Vec<*mut c_void>,
    /// Spare checkpoint buffers prompt captures fill ([`Backend::capture_at`], [`Backend::capture_layer_into`]); each adopted checkpoint trades buffers with its slot.
    captures: Vec<*mut c_void>,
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
    /// The DFlash2 drafter's hidden width and target feature width, once it is created here (Qwen3.8's 2560 and 12800, Qwen4's 2048 and 10240).
    dflash2_dims: Option<(usize, usize)>,
    /// Bytes of ONE DFlash2 KV ring buffer (`k_ring` or `v_ring`) on this GPU.
    dflash2_ring_bytes: u64,
    /// Per-slot VRAM states for E2 continuous slot batching (`IndependentFull` / `SharedPaged`, slots `0..N`).
    vram_slots: Vec<BackendSlotState>,
    /// Device pointers allocated specifically for slots `1..N` (for atomic rollback via `sd_release`).
    vram_slot_allocs: Vec<*mut c_void>,
    pub(crate) active_vram_slot: usize,
    /// Active shared 256-token Paged KV pool (`SlotLayout::SharedPaged`), if created on this GPU.
    pub(crate) paged_kv: Option<PagedKvInfo>,
    /// Host mirror of `page_table_dev[slot][lp]` (updated on every `paged_kv_set_table`) so
    /// `state_copy`/`state_digest`/`export_prefix`/`restore_positions` translate logical ranges
    /// transparently to physical pages with zero binary-format change.
    pub(crate) paged_slot_tables: Vec<Vec<i32>>,
    /// A prompt batch's experts are CUDA's grouped FP16 and INT8 ones (configure_gemm): its workspace rows are MOE_GROUPED_ROW.
    grouped_prompt: std::sync::atomic::AtomicBool,
    slot_size: u64,
    /// The prefill rows before a long prompt's batches took the slots' VRAM (see [`Backend::begin_long_prefill`]).
    long_prefill: Option<u64>,
    /// A long prompt's layer-order pass holds part of the expert pool's VRAM, the rest of the pool keeping its experts ([`Backend::begin_layer_prefill`]).
    slots_lent: bool,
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
    /// The only device, keeping the MTP rows too (Qwen4 on RDNA4, see Group::assign_roles): it holds the first layer as well.
    pub keeps_mtp_rows_alone: bool,
    /// One of two devices that split every layer's experts: its help for the peer's batches
    /// runs in a workspace of its own (`@moe:helper`), beside its own batch.
    pub expert_parallel: bool,
    /// With parts: every routed expert and the whole shared expert here as well (Group::set_experts_both): the experts' workspace a
    /// whole layer's, which the layer's rows plan needs.
    pub experts_both: bool,
    /// Qwen3.8's layers split across this many devices (1, or 2: gpu/qwen_parts.hpp), this one running part `part` of each.
    pub parts: u64,
    pub part: u64,
    /// With parts: the MTP layer (48) in parts too.
    pub mtp_parts: bool,
    /// Host states page-locking beside the weight upload, created by `finish_model_state`.
    pending_host: Vec<(String, u64, u64)>,
    /// While placing before the weights are read: uploads allocated but not yet filled.
    deferred: Option<Vec<Pending>>,
    /// The sizes of the Qwen model this device runs ([`Backend::set_shape`]).
    shape: Shape,
    /// What the load attributed the device's memory to ([`Backend::charge`]).
    ledger: ledger::Ledger,
    /// Whether this device is joined to a peer via [`Backend::link_sums`].
    linked_sums: bool,
    /// Optional resident Qwen vision tower FP16 weights in spare VRAM (auto-released if VRAM is needed).
    pub(crate) vision_resident: Option<VisionResident>,
}

/// Move prompt rows a span left on `from` (layer `from_layer`'s workspace) to `to`'s
/// (`to_layer`'s), device to device.
pub fn prefill_handoff(from: &Backend, to: &Backend, from_layer: usize, to_layer: usize, steps: u64) -> Result<()> {
    // SAFETY: two live devices; the native side checks both workspaces against `steps`.
    check(unsafe { ffi::sd_prefill_handoff(from.handle, to.handle, from_layer as u64, to_layer as u64, steps) })?;
    Ok(())
}

/// The prompt embeddings `from` took ([`Backend::prefill_embed`], layer `layer`'s workspace) into `to`'s, device to device, and tiled
/// there: a batch that starts on both devices crosses the host once.
pub fn prefill_embed_peer(from: &Backend, to: &Backend, layer: usize, steps: u64) -> Result<()> {
    // SAFETY: two live devices; the native side checks both workspaces against `steps`.
    check(unsafe { ffi::sd_prefill_embed_peer(from.handle, to.handle, layer as u64, steps) })?;
    Ok(())
}

/// A prompt batch through layers [begin, end) of two devices' parts (see [`Backend::set_parts`]); the last `output_rows` rows
/// from the second.
#[allow(clippy::too_many_arguments)]
pub fn prefill_parts(first: &Backend, second: &Backend, begin: usize, end: usize, position: u64, steps: u64,
                     input: Option<&[f32]>, output_rows: u64) -> Result<Vec<f32>> {
    if input.is_some_and(|rows| rows.len() as u64 != steps * first.width() as u64) {
        return Err("invalid Straydog prefill span of parts".into());
    }
    let mut output = vec![0f32; output_rows as usize * first.width()];
    let target = if output_rows > 0 { output.as_mut_ptr() } else { std::ptr::null_mut() };
    // SAFETY: two live devices; `steps` rows in or none, the output holds `output_rows` rows.
    check(unsafe {
        ffi::sd_prefill_parts(first.handle, second.handle, begin as u64, end as u64, position, steps,
                              input.map_or(std::ptr::null(), <[f32]>::as_ptr), target, output_rows)
    })?;
    Ok(output)
}

#[allow(clippy::too_many_arguments)]
pub fn prefill_parts_multi(
    first: &Backend,
    second: &Backend,
    begin: usize,
    end: usize,
    slots: &[PrefillSlot],
    input: Option<&[f32]>,
    output_rows: u64,
) -> Result<Vec<f32>> {
    let total_steps: u64 = slots.iter().map(|s| u64::from(s.rows)).sum();
    if input.is_some_and(|rows| rows.len() as u64 != total_steps * first.width() as u64) {
        return Err("invalid Straydog multi-slot prefill span of parts".into());
    }
    let mut output = vec![0f32; output_rows as usize * first.width()];
    let target = if output_rows > 0 { output.as_mut_ptr() } else { std::ptr::null_mut() };
    // SAFETY: validated device handles, slots array, and output capacity.
    check(unsafe {
        ffi::sd_prefill_parts_multi(
            first.handle,
            second.handle,
            begin as u64,
            end as u64,
            slots.as_ptr(),
            slots.len() as u64,
            input.map_or(std::ptr::null(), <[f32]>::as_ptr),
            target,
            output_rows,
        )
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
        let mut backend = Backend {
            handle,
            ordinal,
            cache: HashMap::new(),
            resident: HashSet::new(),
            plans: HashMap::new(),
            helper_plans: HashMap::new(),
            rows_plans: HashMap::new(),
            decoder_layers: HashSet::new(),
            states: IndexMap::new(),
            checkpoints: Vec::new(),
            captures: Vec::new(),
            checkpoint_states: Vec::new(),
            checkpoint_bytes: 0,
            prefill_capacity: 1024,
            slot_bytes: 0,
            slot_stage: 0,
            slot_mirror: true,
            slots_absent: false,
            slot_margin: 0,
            dflash2_dims: None,
            dflash2_ring_bytes: 0,
            vram_slots: Vec::new(),
            vram_slot_allocs: Vec::new(),
            active_vram_slot: 0,
            paged_kv: None,
            paged_slot_tables: Vec::new(),
            grouped_prompt: std::sync::atomic::AtomicBool::new(false),
            long_prefill: None,
            slots_lent: false,
            layer_prefill_pool: None,
            layer_rows: None,
            slot_size: 0,
            registered: Vec::new(),
            batch_capacity,
            logical_capacity: if budget >= 2 << 30 { 4096 } else { 1024 },
            output_capacity,
            keeps_mtp_rows: false,
            keeps_mtp_rows_alone: false,
            expert_parallel: false,
            experts_both: false,
            parts: 1,
            part: 0,
            mtp_parts: false,
            pending_host: Vec::new(),
            deferred: None,
            shape: shape::QWEN38,
            ledger: ledger::Ledger::default(),
            linked_sums: false,
            vision_resident: None,
        };
        // SAFETY: a live handle, before any state or layer.
        check(unsafe { ffi::sd_kv_format(backend.handle, KvFormat::selected().row_bytes() as u32) })?;
        // (the workspaces a device is made with are no model's weights)
        backend.charge(ledger::WORK);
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
            rows_plans: HashMap::new(),
            decoder_layers: HashSet::new(),
            states: IndexMap::new(),
            checkpoints: Vec::new(),
            captures: Vec::new(),
            checkpoint_states: Vec::new(),
            checkpoint_bytes: 0,
            prefill_capacity: 1024,
            slot_bytes: 0,
            slot_stage: 0,
            slot_mirror: true,
            slots_absent: false,
            slot_margin: 0,
            dflash2_dims: None,
            dflash2_ring_bytes: 0,
            vram_slots: Vec::new(),
            vram_slot_allocs: Vec::new(),
            active_vram_slot: 0,
            paged_kv: None,
            paged_slot_tables: Vec::new(),
            grouped_prompt: std::sync::atomic::AtomicBool::new(false),
            long_prefill: None,
            slots_lent: false,
            layer_prefill_pool: None,
            layer_rows: None,
            slot_size: 0,
            registered: Vec::new(),
            batch_capacity: 32,
            logical_capacity: 1024,
            output_capacity: 262144,
            keeps_mtp_rows: false,
            keeps_mtp_rows_alone: false,
            expert_parallel: false,
            experts_both: false,
            parts: 1,
            part: 0,
            mtp_parts: false,
            pending_host: Vec::new(),
            deferred: None,
            shape: shape::QWEN38,
            ledger: ledger::Ledger::default(),
            linked_sums: false,
            vision_resident: None,
        }
    }

    /// Tell the native side the sizes of the Qwen model this device runs (Qwen3.8's until told): before its parts
    /// ([`Backend::set_parts`]) and any layer is registered. A size the GPU library is not built for is refused there.
    pub fn set_shape(&mut self, model: Shape) -> Result<()> {
        let sizes = [model.hidden, model.layers, model.experts, model.routes, model.expert_width, model.hc_rank, shape::DELTA_KEY_HEADS,
                     model.delta_value_heads, model.heads, shape::KV_HEADS].map(|size| size as u64);
        // SAFETY: a live handle and ten sizes.
        check(unsafe { ffi::sd_qwen_model(self.handle, sizes.as_ptr(), sizes.len() as u64) })?;
        self.shape = model;
        Ok(())
    }

    /// The sizes of the Qwen model this device runs.
    pub fn shape(&self) -> Shape {
        self.shape
    }

    /// The values of a hidden row through HyperConnection: the model's four streams of its hidden width.
    pub fn width(&self) -> usize {
        self.shape.hc_width()
    }

    /// The model's hidden width: an embedding's values, a stream's.
    pub fn hidden(&self) -> usize {
        self.shape.hidden
    }

    pub fn handle(&self) -> *mut c_void {
        self.handle
    }

    pub fn has_link_sums(&self) -> bool {
        self.linked_sums
    }

    pub(crate) fn set_linked_sums(&mut self) {
        self.linked_sums = true;
    }

    /// Allocated bytes and the enforced budget, workspace included.
    pub fn memory(&self) -> Result<(u64, u64)> {
        let (mut used, mut budget) = (0, 0);
        // SAFETY: a live handle and two out-parameters.
        check(unsafe { ffi::sd_memory(self.handle, &mut used, &mut budget) })?;
        Ok((used, budget))
    }

    /// Allocated bytes plus retained allocator reserve (`sd_memory_effective`), matching native
    /// allocation admission (`budget_available`).
    pub fn memory_effective(&self) -> Result<(u64, u64)> {
        let (mut used, mut budget) = (0, 0);
        // SAFETY: a live handle and two out-parameters.
        check(unsafe { ffi::sd_memory_effective(self.handle, &mut used, &mut budget) })?;
        Ok((used, budget))
    }

    /// Physical device VRAM `(free_bytes, total_bytes)` queried directly via `hipMemGetInfo` / `cudaMemGetInfo`.
    pub fn device_free_bytes(&self) -> Result<(u64, u64)> {
        let (mut free_bytes, mut total_bytes) = (0, 0);
        // SAFETY: a live handle and two out-parameters.
        check(unsafe { ffi::sd_device_free_bytes(self.handle, &mut free_bytes, &mut total_bytes) })?;
        Ok((free_bytes, total_bytes))
    }

    /// Effective allocatable VRAM `(min(budget - used_effective, physical_free), budget, physical_measured)`
    /// so SharedPaged pool sizing accounts for retained allocator reserve as well as untracked
    /// alignment/runtime/BLAS/WDDM overhead and never triggers `hipMalloc` / `cudaMalloc` OOM.
    pub fn effective_free_vram(&self) -> Result<(u64, u64, bool)> {
        let (used, budget) = self.memory_effective()?;
        let logical_free = budget.saturating_sub(used);
        match self.device_free_bytes() {
            Ok((raw_free, _)) => Ok((logical_free.min(raw_free), budget, true)),
            Err(err) => {
                eprintln!(
                    "WARN Straydog effective_free_vram: device_free_bytes failed ({err}); falling back to conservative logical headroom"
                );
                Ok((logical_free, budget, false))
            }
        }
    }

    /// Under STRAYDOG_VRAM_DIAGNOSTIC=1: the device's allocations summed by what holds them, `(what, bytes, count)`, largest first, then the
    /// totals the library keeps as `(#name, bytes, 0)` (`#used`, `#budget`, `#retained_reserve`, `#allocate_tracked`, `#traced`,
    /// `#device_free`, `#device_total`). The weights are named by their keys with the layer numbers taken out (`weight blk.*.attn_qkv`),
    /// the buffers by the line that asked for them ([`vram_tag_caller`]), the rest by the library's own names or the line of its allocation.
    pub fn memory_items(&self) -> Result<Vec<(String, u64, u64)>> {
        for (key, entry) in &self.cache {
            vram_tag(self.handle, entry.pointer, &format!("weight {}", weight_role(key)));
        }
        // SAFETY: a live handle; a null buffer of no capacity asks only for the length.
        let needed = unsafe { ffi::sd_memory_items(self.handle, std::ptr::null_mut(), 0) };
        if needed == 0 {
            return Err(straydog_gpu::last_error().to_string());
        }
        let mut text = vec![0u8; needed as usize + 4096];
        // SAFETY: a live handle and a buffer of the capacity given.
        let got = unsafe { ffi::sd_memory_items(self.handle, text.as_mut_ptr().cast(), text.len() as u64) };
        text.truncate((got as usize).min(text.len()));
        let text = String::from_utf8_lossy(&text);
        let (mut items, mut totals) = (Vec::new(), Vec::new());
        for line in text.lines() {
            let mut fields = line.rsplitn(3, '\t');
            let (Some(last), Some(middle)) = (fields.next(), fields.next()) else { continue };
            match fields.next() {
                Some(what) => items.push((what.to_string(), middle.parse().unwrap_or(0), last.parse().unwrap_or(0))),
                None => totals.push((middle.to_string(), last.parse().unwrap_or(0), 0)),
            }
        }
        items.sort_by(|a: &(String, u64, u64), b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
        items.extend(totals);
        Ok(items)
    }

    /// Requested bytes plus live allocator reserve for admission; raw memory telemetry is unchanged.
    pub(super) fn budget_memory(&self) -> Result<(u64, u64)> {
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

    /// Margin kept free beside VRAM allocations (expert pool / vision / prefill).
    pub(crate) fn slot_margin(&self) -> u64 {
        self.slot_margin
    }

    /// Release any cached resident vision weights before another allocation or pool rebuild.
    /// Keeps ownership if `release_buffer` fails so the allocation is not leaked.
    pub fn release_vision_resident(&mut self) -> Result<bool> {
        let Some(buffer) = self.vision_resident.as_ref().map(|r| r.buffer) else {
            return Ok(false);
        };
        self.release_buffer(buffer)?;
        self.vision_resident = None;
        Ok(true)
    }

    /// Raise the budget to `budget` and grow the expert pool to what fits then: where it is, its experts kept (sd_expert_slots_grow), or else
    /// placed again with the experts that use it most (as after a K/V growth, [`Backend::grow_kv`]): GPU memory that other programs freed since
    /// the start, under `auto`. The slots before and after (a pool grown where it is holds no expert in the slots it gained until the next
    /// re-pick); a device with no slots placed, or in a long prompt's prefill, only takes the budget.
    pub fn raise_budget(&mut self, budget: u64) -> Result<(u64, u64)> {
        self.release_vision_resident()?;
        let (before, (_, was)) = (self.slots()?.0, self.memory()?);
        // SAFETY: a live handle and plain values (both here and below).
        check(unsafe { ffi::sd_set_budget(self.handle, budget) })?;
        if self.slot_stage > 0 && self.long_prefill.is_none() {
            // (a pool held in chunks grows where it is, its experts kept and the slots it gains filled by the next re-pick: sd_expert_slots_grow)
            if !self.slots_absent && kv_cache_retention_requested() {
                let cache = self.slots_that_fit(self.slot_stage, self.slot_margin, self.slot_size)?;
                let mut grown = 0i32;
                // SAFETY: a live handle and out-parameter, between requests.
                check(unsafe { ffi::sd_expert_slots_grow(self.handle, cache, &mut grown) })?;
                if grown == 1 {
                    return Ok((before, self.slots()?.0));
                }
                let why = match grown {
                    -1 => "its chunks are not kept", -2 => "a prompt pass holds it", -3 => "the larger pool lays out otherwise",
                    -4 => "a group would be smaller", -5 => "it would be no larger", _ => "the device had no room",
                };
                eprintln!("Straydog VRAM: the expert pool is placed again to grow ({why})");
            }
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
        Ok((before, self.slots()?.0))
    }

    /// Resize the expert pool between requests. A reduction releases its old arena before
    /// changing the budget, retaining the fixed state and the staging space a pass needs.
    /// A refused allocation leaves the smaller budget in force and the pool retryable.
    pub fn resize_budget(&mut self, budget: u64) -> Result<(u64, u64)> {
        self.release_vision_resident()?;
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
        // (a pool held in chunks gives whole chunks back where it is, its other experts kept: sd_expert_slots_shrink)
        if !self.slots_absent && kv_cache_retention_requested() {
            let mut shrunk = 0i32;
            // SAFETY: a live handle and out-parameter, between requests.
            check(unsafe { ffi::sd_expert_slots_shrink(self.handle, budget, self.slot_margin, &mut shrunk) })?;
            if shrunk == 1 {
                // SAFETY: a live handle; the pool now fits the smaller budget (native checks it).
                check(unsafe { ffi::sd_set_budget(self.handle, budget) })?;
                return Ok((before, self.hybrid_counts()?[3]));
            }
            let why = match shrunk { -1 => "its chunks are not kept", -2 => "a prompt pass holds it", _ => "whole chunks would not free enough" };
            eprintln!("Straydog VRAM: the expert pool is placed again to shrink ({why})");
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
    pub(super) fn grouped(&self) -> bool {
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

    /// Pause or resume keeping FP16 expansions in the expansion ring (paused while lent to expert slots).
    pub fn pause_expansions(&self, paused: bool) -> Result<()> {
        // SAFETY: a live handle.
        check(unsafe { ffi::sd_expansions_pause(self.handle, i32::from(paused)) }).map(drop)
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

    /// Like [`Backend::wide_q8_decode`], additionally enabling bitwise-exact lanes-wave INT8 WMMA
    /// for 5..=16-vector Q8 GEMVs on RDNA4 (`gfx12 iu8`) and CUDA (`sm_80+ mma.m16n8k32`).
    pub fn wide_q8_wmma_decode(&self) -> Result<()> {
        // SAFETY: a live handle.
        check(unsafe { ffi::sd_decode_options(self.handle, 4 | 8) }).map(drop)
    }

    /// Like [`Backend::wide_q8_wmma_decode`], also setting the FP16 decode WMMA flag (for RDNA4
    /// Lightning Indexer / attention score WMMA alongside wide Q8 GEMV + INT8 WMMA).
    pub fn wide_q8_wmma_decode_half(&self, half: bool) -> Result<()> {
        // SAFETY: a live handle.
        check(unsafe { ffi::sd_decode_options(self.handle, 4 | 8 | (c_int::from(half) << 1)) }).map(drop)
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
                let (mut used, mut budget) = self.budget_memory()?;
                if used + size as u64 > budget && self.release_vision_resident()? {
                    (used, budget) = self.budget_memory()?;
                }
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
            let (mut used, mut budget) = self.budget_memory()?;
            if used + size as u64 > budget && self.release_vision_resident()? {
                (used, budget) = self.budget_memory()?;
            }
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
            Data::Bytes(bytes) | Data::Inline(bytes) => (bytes, None),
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
        let (mut used, mut budget) = self.budget_memory()?;
        if used + size as u64 > budget && self.release_vision_resident()? {
            (used, budget) = self.budget_memory()?;
        }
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
    pub(super) fn prepare_gather(&mut self, operand: &Operand, pieces: &[Piece], size: usize) -> Result<Entry> {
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
        let (mut used, mut budget) = self.budget_memory()?;
        if used + size as u64 > budget && self.release_vision_resident()? {
            (used, budget) = self.budget_memory()?;
        }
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

    /// Mark a completed deferred weight allocation as immutable uploaded weight data using its exact
    /// GPU allocation size so in-place RDNA4 SoA repacking can safely transform it.
    pub fn mark_uploaded(&mut self, pointer: *mut c_void) -> Result<()> {
        // SAFETY: the library verifies `pointer` is a live allocation on this device.
        check(unsafe { ffi::sd_mark_uploaded(self.handle, pointer.cast_const()) }).map(drop)
    }

    /// In-place 16-row SoA repack of a cached `Q8_0` weight tensor on RDNA4 and CUDA.
    /// Returns `Ok(Some(true))` when repacked, `Ok(Some(false))` when eligible Q8_0 was skipped, or `Ok(None)` when not eligible.
    pub fn repack_q8_soa_key(&mut self, key: &str) -> Result<Option<bool>> {
        let Some(&entry) = self.cache.get(key) else {
            return Ok(None);
        };
        if entry.kind != 8 || entry.rows < 16 || entry.rows % 16 != 0 || entry.cols == 0 || entry.cols % 256 != 0 {
            return Ok(None);
        }
        // SAFETY: `entry.pointer` is a live pinned weight allocation of `(entry.rows, entry.cols)` Q8_0.
        let rc = unsafe { ffi::sd_repack_q8_soa(self.handle, entry.pointer.cast_const(), entry.rows, entry.cols) };
        check(rc.min(0))?;
        Ok(Some(rc == 1))
    }

    /// In-place 16-row Marlin-K16 SoA repack of a cached `Q4_K` (12), `Q5_K` (13), or `Q6_K` (14) weight tensor.
    /// Returns `Ok(Some(true))` when repacked, `Ok(Some(false))` when eligible tensor was skipped, or `Ok(None)` when not eligible.
    pub fn repack_kquant_soa_key(&mut self, key: &str) -> Result<Option<bool>> {
        let Some(&entry) = self.cache.get(key) else {
            return Ok(None);
        };
        if !matches!(entry.kind, 12 | 13 | 14)
            || entry.rows < 16
            || entry.rows % 16 != 0
            || entry.cols == 0
            || entry.cols % 256 != 0
        {
            return Ok(None);
        }
        // SAFETY: `entry.pointer` is a live pinned weight allocation of `(entry.rows, entry.cols)` of `entry.kind`.
        let rc = unsafe {
            ffi::sd_repack_kquant_soa(self.handle, entry.pointer.cast_const(), entry.kind, entry.rows, entry.cols)
        };
        check(rc.min(0))?;
        Ok(Some(rc == 1))
    }

    /// Prepare operands and pin them for the life of the placement.
    pub(super) fn operands(&mut self, operands: &[Operand]) -> Result<(Vec<*mut c_void>, Vec<c_int>)> {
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
    pub(super) fn state(&mut self, key: &str, rows: u64, cols: u64, host: bool) -> Result<Entry> {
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
            let (mut used, mut budget) = self.budget_memory()?;
            if used + rows * cols * 4 > budget && self.release_vision_resident()? {
                (used, budget) = self.budget_memory()?;
            }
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

    pub(super) fn state_entry(&self, key: &str) -> Result<Entry> {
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
    pub(super) fn state_plan(&self, context: u64, layers: &[usize], prefill: u64, host_attention: bool)
                  -> Result<Vec<(String, u64, u64, bool)>> {
        self.state_plan_ex(context, layers, prefill, host_attention, false)
    }

    pub(super) fn state_plan_ex(&self, context: u64, layers: &[usize], prefill: u64, host_attention: bool, skip_qsa_kv: bool)
                  -> Result<Vec<(String, u64, u64, bool)>> {
        let mut plan = Vec::new();
        if self.batch_capacity == 256 {
            plan.push(("@moe:workspace".into(), moe_workspace_floats(context.min(prefill), self.parts == 2 && !self.experts_both), 1, false));
            if self.expert_parallel && self.parts == 1 {
                // Help for batches up to 2048 rows at once, longer ones in pieces (layers in parts have no helper).
                plan.push(("@moe:helper".into(), context.min(prefill).min(HELP_ROWS) * MOE_ROW + 65536, 1, false));
            }
            plan.push(("@scratch:qsa".into(), 256 * (context / 4 + 1), 1, false));
        }
        for &layer in layers {
            if layer == 1 && self.output_capacity >= 256 * 33280 {
                plan.push(("@ple:blk.1.".into(), 10, self.width() as u64, false));
            }
            // (a part's: its heads' recurrence and convolution, its K/V head's planes)
            let parts = if layer < self.shape.mtp_layer() || self.mtp_parts { self.parts } else { 1 };
            if !self.shape.is_attention(layer) {
                let head = crate::shape::DELTA_HEAD as u64;
                plan.push((format!("@delta:blk.{layer}."), self.shape.delta_value_heads as u64 * head / parts, head, false));
                if self.batch_capacity == 256 {
                    plan.push((format!("@conv:blk.{layer}."), 4, self.shape.delta_channels() as u64 / parts, false));
                }
            } else if !skip_qsa_kv {
                plan.push((format!("@qsa:blk.{layer}."), context * 4 / parts, kv_row_floats(), host_attention));
                plan.push((format!("@indexer:blk.{layer}."), (context / 4 + 1) * 128 + INDEX_HISTORY, 1, false));
            }
        }
        // (the MTP layer's device: with the layers in parts, or alone, it runs the first layer too)
        if self.keeps_mtp_rows && self.batch_capacity == 256 && layers.contains(&self.shape.mtp_layer())
            && (self.parts == 2 || !layers.contains(&0) || self.keeps_mtp_rows_alone) {
            // A batch's rows after the row before it, and the embeddings of the tokens they pair with.
            plan.push(("@mtp:rows".into(), context.min(prefill) + 1, self.width() as u64, false));
            plan.push(("@mtp:embeddings".into(), context.min(prefill), self.hidden() as u64, false));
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
        self.reserve_model_state_ex(context, layers, prefill, host_attention, false)
    }

    pub fn reserve_model_state_ex(&mut self, context: u64, layers: &[usize], prefill: u64, host_attention: bool, skip_qsa_kv: bool)
                               -> Result<()> {
        self.prefill_capacity = context.min(prefill);
        for (key, rows, cols, host) in self.state_plan_ex(context, layers, prefill, host_attention, skip_qsa_kv)? {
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

    /// Allocate continuous `@qsa:` and `@indexer:` states for attention layers (fallback when
    /// `SharedPaged` planning declines after deferred QSA KV reservation).
    pub fn reserve_continuous_qsa_kv(&mut self, context: u64, layers: &[usize]) -> Result<()> {
        for &layer in layers {
            if self.shape.is_attention(layer) {
                let parts = if layer < self.shape.mtp_layer() || self.mtp_parts { self.parts } else { 1 };
                self.state(&format!("@qsa:blk.{layer}."), context * 4 / parts, kv_row_floats(), false)?;
                self.state(&format!("@indexer:blk.{layer}."), (context / 4 + 1) * 128 + INDEX_HISTORY, 1, false)?;
            }
        }
        self.charge(ledger::STATE);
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
        let (qsa, indexer) = (format!("@qsa:blk.{}.", self.shape.mtp_layer()), format!("@indexer:blk.{}.", self.shape.mtp_layer()));
        self.pending_host.retain(|(key, ..)| *key != qsa);
        for key in [qsa.as_str(), indexer.as_str()] {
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
        self.release_vision_resident()?;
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
        // (a pool whose chunks are kept, placed again here: which of retain_prepare's tests turned it away, or what stopped the keeping)
        if kv_cache_retention_requested() && self.slot_stage > 0 && self.long_prefill.is_none() {
            let mut why = 0i32;
            // SAFETY: a live handle and out-parameter.
            check(unsafe { ffi::sd_expert_slots_retain_why(self.handle, &mut why) })?;
            eprintln!("Straydog K/V: the growth places the expert pool again ({})", retain_why(why));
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

    /// Migrate every layer's K/V from VRAM to mapped host memory at `capacity` positions, preserving `valid` positions, allocate and register
    /// `@kv:stage` if absent, and rebuild the expert slot pool into the reclaimed VRAM.
    pub fn migrate_kv_to_host(&mut self, capacity: u64, valid: u64, context: u64) -> Result<()> {
        crate::host::commit_note("K/V migrate to host");
        // Release expert slots before migrating K/V out of VRAM so the rebuilt pool reclaims the freed VRAM.
        // SAFETY: a live handle, between requests.
        check(unsafe { ffi::sd_expert_slots_release(self.handle) })?;
        crate::host::commit_note("slots released");
        let migrated = self.migrate_kv_layers_to_host(capacity, valid);
        crate::host::commit_note("K/V migrated");
        let result = match migrated {
            Ok(()) => self.ensure_kv_stage(context),
            Err(error) => Err(error),
        };
        if kv_cache_retention_requested() {
            if let Err(error) = &result {
                // SAFETY: a live handle, whose most recent growth owns the classification flag.
                let refused = check(unsafe { ffi::sd_expert_slots_retain_oom(self.handle) })? != 0;
                if !refused && !error.ends_with(crate::model::KV_NO_MEMORY) {
                    self.slots_absent = self.slot_stage > 0;
                    return result;
                }
            }
        }
        self.restore_after_kv_growth()?;
        result
    }

    fn ensure_kv_stage(&mut self, context: u64) -> Result<()> {
        if self.batch_capacity != 256 || self.states.contains_key("@kv:stage") {
            return Ok(());
        }
        let rows = context.min(self.memory()?.1 / 64 / 4096);
        if rows >= 256 {
            self.state("@kv:stage", rows * 4, 256, false)?;
            self.register_kv_stage()?;
        }
        Ok(())
    }

    pub(super) fn migrate_kv_layers_to_host(&mut self, capacity: u64, valid: u64) -> Result<()> {
        let layers: Vec<(String, u64)> = self.states.keys()
            .filter_map(|key| Some((key.clone(), key.strip_prefix("@qsa:blk.")?.strip_suffix('.')?.parse().ok()?)))
            .collect();
        for (key, layer) in layers {
            // Skip layers already migrated to host memory at `capacity` or larger on an earlier retry.
            if self.states.get(&key).is_some_and(|entry| entry.rows >= capacity * 4) && !self.cache.contains_key(&key) {
                continue;
            }
            let (mut state, mut index_state) = (std::ptr::null_mut(), std::ptr::null_mut());
            // SAFETY: a live handle and out-parameters; the layer's states are the native side's.
            check(unsafe { ffi::sd_kv_grow_to_host(self.handle, layer, capacity, valid, &mut state, &mut index_state) })?;
            let entry = self.states.get_mut(&key).ok_or("no such Straydog state")?;
            (entry.pointer, entry.rows) = (state, capacity * 4);
            // A host K/V is never kept in `self.cache`.
            self.cache.remove(&key);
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

    pub(super) fn restore_after_kv_growth(&mut self) -> Result<()> {
        if self.slot_stage > 0 {
            let cache = if self.long_prefill.is_some() { 0 } else { self.slots_that_fit(self.slot_stage, self.slot_margin, self.slot_size)? };
            self.restore_slots(cache)?;
            self.rebalance(0)?;
        }
        Ok(())
    }

    pub(super) fn grow_kv_layers(&mut self, capacity: u64, valid: u64) -> Result<()> {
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

    /// Attach merged output-head (`output.weight`) LoRA factors to this device.
    #[allow(clippy::too_many_arguments)]
    pub fn set_head_lora(
        &mut self,
        a_f32: &[f32],
        b_bytes: &[u8],
        b_f16: bool,
        rank: usize,
        hidden: usize,
        vocab: usize,
        b_stride: usize,
    ) -> Result<()> {
        let elem = if b_f16 { 2 } else { 4 };
        if rank == 0 || a_f32.len() != rank * hidden || b_bytes.len() != rank * b_stride * elem || b_stride == 0 || b_stride > vocab {
            return Err("invalid Straydog head LoRA upload dimensions".into());
        }
        // SAFETY: live device handle and validated host factor buffers.
        check(unsafe {
            ffi::sd_set_head_lora(
                self.handle,
                a_f32.as_ptr(),
                b_bytes.as_ptr().cast(),
                c_int::from(b_f16),
                rank as u64,
                hidden as u64,
                vocab as u64,
                b_stride as u64,
            )
        })?;
        Ok(())
    }

    /// Detach and release any output-head LoRA factors on this device.
    pub fn clear_head_lora(&mut self) -> Result<()> {
        // SAFETY: live device handle; rank = 0 releases existing buffers and clears state.
        check(unsafe {
            ffi::sd_set_head_lora(self.handle, std::ptr::null(), std::ptr::null(), 0, 0, 0, 0, 0)
        })?;
        Ok(())
    }

}

pub const HYBRID_COUNTERS: [&str; 11] = ["gpu_experts", "cpu_experts", "streamed_experts", "cached_experts", "wait_ns",
                                         "cpu_ns", "swapped_experts", "assisted_experts", "prompt_cpu_routes", "layer_ns", "gpu_experts_ns"];

impl Drop for Backend {
    fn drop(&mut self) {
        // (a vacant backend has no device to drain or destroy)
        if self.handle.is_null() {
            return;
        }
        if let Some(resident) = self.vision_resident.take() {
            let _ = self.release_buffer(resident.buffer);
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

/// The words for sd_expert_slots_retain_why's code (hybrid_abi.hpp).
fn retain_why(code: i32) -> &'static str {
    match code {
        0 => "its chunks are kept",
        1 => "it is not held in chunks",
        3 => "a layer-order pass held it",
        4 => "no pool fits beside the longer K/V",
        5 => "its scratch would move",
        6 => "no padding fits",
        7 => "what stays exceeds the budget",
        8 => "the growth's peak does not fit",
        9 => "nothing could be trimmed for the peak",
        10 => "its resize had no room",
        11 => "its finish had no room",
        12 => "the K/V had no VRAM",
        13 => "it could not be made in chunks at the start",
        14 => "it could not be made in chunks where it was placed again",
        _ => "an unknown reason",
    }
}
