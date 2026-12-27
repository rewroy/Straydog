//! NemoChonk-Nano-95B-A7B-Preview multi-GPU / single-GPU inference engine.
//!
//! Supports:
//! - Tensor-parallel multi-GPU placement (1, 2, or 4 GPUs) with full-VRAM resident MXFP4 experts
//!   (e.g. 2x32 GiB GPUs: ~28 GiB/GPU at 262K context, zero host readbacks on decode via device
//!   expert tables).
//! - Single-GPU 3-tier streaming placement (VRAM slots + pinned RAM host tier + direct SSD reads)
//!   with Shortcut MoE prefetching: routing and expert DMA start BEFORE attention/GDP so PCIe
//!   transfers overlap with the token-mixing sublayer and shared expert.
//! - Layer-split placement (consecutive layer ranges across heterogeneous devices).
//! - FP16 MQA KV + BF16 Lightning Indexer K caches in VRAM (2.5 GiB at 262K) or mapped pinned
//!   host memory (up to 1M context on 16 GiB GPUs).
//! - Whole-sequence state snapshots (GDP recurrent states + conv histories + MQA KV/indexer rows)
//!   for multi-turn checkpoints and `--keep-conversation`.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::ffi::c_void;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Instant;

static NEXT_LINEAGE: AtomicU64 = AtomicU64::new(1);

const MQA_PAGE_ROWS: usize = 4096;

use super::mtp::{MtpDrafter, MtpSnapshot};
use super::{AttentionKind, FfnKind, Hparams};
use crate::arch::served::{Draw, Proposal, SlotLayout};
use crate::arch::{Tensor, Tensors};
use crate::experts::{Columns, Contents, Counts, DeviceExperts, Layout, Reader, Role};
use crate::formats;
use crate::gpu::{ledger, Backend, Result};
use crate::ops::{self, Buffer, Linear};
use straydog_gpu::ffi::sd_nemo_moe_split;

type P = *const c_void;
type M = *mut c_void;

/// Maximum rows run through the single-launch decode / speculative verify / inline-bases path.
pub const DECODE_ROWS: usize = 6;

/// Index into `slot_gdp_backup` / `slot_gdp_restore_tables` reserved for pre-pass GDP save/restore
/// during E2 continuous batching (`n_i <= DECODE_ROWS - 1 == 5`, so intermediate backups only use `0..4`).
const PRE_BACKUP_IDX: usize = DECODE_ROWS - 2;

const MAX_E2_GRAPHS: usize = 16;
const MAX_SEEN_KEYS: usize = 128;
const E2_GRAPH_KEY_BIT: u64 = 1u64 << 63;

/// Per-slot input for [`Engine::forward_batch`].
pub struct BatchSlotInput<'a> {
    pub slot: usize,
    pub tokens: &'a [u32],
    /// `Some((top_k, temperature))` for GPU Top-K / Top-K+Z readback; `None` for full logits.
    pub top_k: Option<(usize, Option<f64>)>,
}

/// Per-slot readback payload returned by [`Engine::forward_batch`].
pub enum BatchSlotRead {
    TopK {
        rows: Vec<Vec<(f32, u32)>>,
        totals: Option<Vec<f64>>,
    },
    FullLogits(Vec<f32>),
}

/// Per-slot output returned by [`Engine::forward_batch`].
pub struct BatchSlotOutput {
    pub slot: usize,
    pub row_off: usize,
    pub rows: usize,
    pub pos0: usize,
    pub read: BatchSlotRead,
}

#[derive(Clone, Debug)]
struct BatchRewindEntry {
    slot: usize,
    row_off: usize,
    rows: usize,
    pos0: usize,
}

#[derive(Clone, Copy, Debug)]
struct BatchSlotSpec {
    slot: usize,
    row_off: usize,
    rows: usize,
    pos0: usize,
    idx_groups: usize,
    use_indexer: bool,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct E2GraphKey {
    /// Participating slots in batch order: `(slot, rows, idx_bucket)`.
    /// `idx_bucket == 0` means dense MQA (`pos0 + rows <= index_top_k`);
    /// otherwise `idx_bucket = (pos0 + rows).div_ceil(2048)`.
    slots: Vec<(usize, usize, usize)>,
}

#[derive(Default)]
struct E2GraphCache {
    entries: HashMap<E2GraphKey, (u64, u64)>,
    seen: HashMap<E2GraphKey, u32>,
    free_ids: Vec<u64>,
    next_id: u64,
    clock: u64,
}

impl E2GraphCache {
    #[inline]
    fn phys_key(phys_id: u64) -> u64 {
        E2_GRAPH_KEY_BIT | phys_id
    }

    fn lookup(&mut self, key: &E2GraphKey) -> Option<u64> {
        let entry = self.entries.get_mut(key)?;
        self.clock = self.clock.wrapping_add(1);
        entry.1 = self.clock;
        Some(Self::phys_key(entry.0))
    }

    /// Returns `true` when `key` has already completed 2 eager runs and is ready to be captured.
    fn should_capture(&mut self, key: &E2GraphKey) -> bool {
        if let Some(count) = self.seen.get_mut(key) {
            if *count >= 2 {
                return true;
            }
            *count += 1;
            return false;
        }
        if self.seen.len() >= MAX_SEEN_KEYS {
            self.seen.clear();
        }
        self.seen.insert(key.clone(), 1);
        false
    }

    fn reserve_id(&mut self) -> u64 {
        if let Some(id) = self.free_ids.pop() {
            return id;
        }
        if (self.next_id as usize) < MAX_E2_GRAPHS {
            let id = self.next_id;
            self.next_id += 1;
            return id;
        }
        // Immediately evict the LRU victim (and clear its `seen` count so evicted keys must earn
        // 2 eager runs again before re-capturing, preventing 3+ slot thrashing).
        let victim = self
            .entries
            .iter()
            .min_by_key(|(_, &(_, last_used))| last_used)
            .map(|(k, _)| k.clone())
            .expect("E2GraphCache full with no entries");
        let (phys_id, _) = self.entries.remove(&victim).unwrap();
        self.seen.remove(&victim);
        phys_id
    }

    fn recycle_id(&mut self, phys_id: u64) {
        if !self.free_ids.contains(&phys_id) {
            self.free_ids.push(phys_id);
        }
    }

    fn insert(&mut self, key: E2GraphKey, phys_id: u64) {
        self.clock = self.clock.wrapping_add(1);
        self.entries.insert(key, (phys_id, self.clock));
    }

    fn invalidate(&mut self, key: &E2GraphKey) {
        if let Some((phys_id, _)) = self.entries.remove(key) {
            self.recycle_id(phys_id);
        }
    }

    fn clear(&mut self) {
        self.entries.clear();
        self.seen.clear();
        self.free_ids.clear();
        self.next_id = 0;
        self.clock = 0;
    }
}

/// Build a single-launch `nemo_gdp_restore_all` pointer table (`layers * 4` u64s:
/// `[dst_st, src_st, dst_cv, src_cv]` per GDP layer).
/// When `save_to_backup` is true, copies `state -> backup`; otherwise `backup -> state`.
fn build_gdp_copy_table(
    gpu: &mut Backend,
    gdp_map: &BTreeMap<usize, GdpState>,
    mut backup_for: impl FnMut(usize) -> (Buffer, Buffer),
    save_to_backup: bool,
) -> Result<Buffer> {
    let mut ptrs = Vec::with_capacity(gdp_map.len() * 4);
    for (&l, gdp) in gdp_map {
        let (b_st, b_cv) = backup_for(l);
        if save_to_backup {
            ptrs.push(b_st.base() as u64);
            ptrs.push(gdp.state.base() as u64);
            ptrs.push(b_cv.base() as u64);
            ptrs.push(gdp.conv_history.base() as u64);
        } else {
            ptrs.push(gdp.state.base() as u64);
            ptrs.push(b_st.base() as u64);
            ptrs.push(gdp.conv_history.base() as u64);
            ptrs.push(b_cv.base() as u64);
        }
    }
    let bytes: &[u8] = unsafe { std::slice::from_raw_parts(ptrs.as_ptr().cast(), ptrs.len() * 8) };
    gpu.upload_bytes(bytes)
}

/// Pure VRAM formula for one slot's pre-pass GDP save/restore state on TP PartLink.
fn pre_backup_vram_formula(
    need_pre_backup: bool,
    has_mtp_backups: bool,
    gdp_layers: usize,
    gdp_bytes_total: u64,
) -> u64 {
    if !need_pre_backup {
        return 0;
    }
    let tbl_bytes = (gdp_layers * 4 * 8) as u64;
    if has_mtp_backups {
        tbl_bytes
    } else {
        gdp_bytes_total.saturating_add(tbl_bytes.saturating_mul(2))
    }
}

/// Compute `(idx_bucket, idx_groups)` for one E2 batch slot, clamping `bucket * 2048` to `ctx_limit`
/// (critical at `FixedSplit` slot boundaries where `slot_rows` is not a multiple of 2048).
fn e2_idx_groups(pos0: usize, rows: usize, index_top_k: usize, ctx_limit: usize) -> (usize, usize) {
    let n_kv = pos0 + rows;
    if n_kv > index_top_k {
        let bucket = n_kv.div_ceil(2048);
        (bucket, (bucket * 2048).min(ctx_limit))
    } else {
        (0, n_kv)
    }
}

/// Default GEMM scratch per device (64 MiB — holds large FP16 expansions and GDP prefill scratch).
pub const DEFAULT_SCRATCH_BYTES: u64 = 64 << 20;

/// Error string recognized by `served::Session` as a recoverable inter-GPU part-link timeout
/// (triggers checkpoint reset and resume instead of aborting the request as fatal).
pub(super) const NEMO_VOID_PASS: &str = "a NemoChonk part link's wait gave up: the pass is void";

/// Settings for creating one NemoChonk [`Engine`].
#[derive(Debug, Clone)]
pub struct Settings {
    /// Maximum sequence length in tokens (up to `hp.context_length`, e.g. 262_144..=1_048_576).
    pub context: usize,
    /// Maximum tokens per forward pass (prefill batch size, e.g. 256..=2048).
    pub batch: usize,
    /// Layer range this engine runs (`0..40` for TP or single GPU; subrange for layer-split PP).
    pub layers: std::ops::Range<usize>,
    /// True when all routed experts of `layers` fit permanently in VRAM on each TP shard.
    pub resident_experts: bool,
    /// VRAM slots per device when streaming (`!resident_experts`).
    pub expert_slots: usize,
    /// Host-tier pinned RAM budget per device when streaming (`!resident_experts`).
    pub host_expert_bytes: u64,
    /// Place MQA KV + indexer K caches in pinned host memory (mapped to device) when VRAM is tight.
    pub host_kv: bool,
    /// GEMM scratch buffer size per device.
    pub scratch_bytes: u64,
    /// Enable FP16 GEMM operands (F32 accumulation) for prefill batches.
    pub half_gemm: bool,
    /// Extra VRAM bytes to hold back when sizing single-GPU streaming expert slots (e.g. for MTP).
    pub mtp_reserve_bytes: u64,
}

pub(super) use crate::arch::common::{as_linear, dims_2d, row_bytes, upload_f32_tensor, Dense};

/// Mapped pinned host (`sd_host_state`) or VRAM-resident KV buffer for one MQA layer.
#[derive(Clone, Copy)]
pub(super) struct KvStorage(Buffer);

impl KvStorage {
    pub(super) fn alloc(gpu: &mut Backend, _ordinal: usize, bytes: u64, host: bool) -> Result<Self> {
        let buf = if host {
            gpu.host_buffer(bytes)?
        } else {
            gpu.buffer(bytes)?
        };
        Ok(KvStorage(buf))
    }

    pub(super) fn buffer(&self) -> Buffer {
        self.0
    }

    pub(super) fn bytes(&self) -> u64 {
        self.0.bytes
    }

    pub(super) fn slice(&self, offset_bytes: u64, bytes: u64) -> Self {
        KvStorage(self.0.slice(offset_bytes, bytes))
    }

    pub(super) fn base(&self) -> *mut c_void {
        self.0.base()
    }

    pub(super) fn zero(&self, gpu: &mut Backend) -> Result<()> {
        gpu.zero(&self.0)
    }

    pub(super) fn read_prefix(&self, gpu: &mut Backend, bytes: usize) -> Result<Vec<u8>> {
        self.read_range(gpu, 0, bytes)
    }

    pub(super) fn write_prefix(&self, gpu: &mut Backend, data: &[u8]) -> Result<()> {
        self.write_range(gpu, 0, data)
    }

    fn read_range(&self, gpu: &mut Backend, byte_offset: u64, bytes: usize) -> Result<Vec<u8>> {
        let mut out = vec![0u8; bytes];
        if bytes > 0 {
            gpu.read_buffer(&self.0, byte_offset as usize, &mut out)?;
        }
        Ok(out)
    }

    fn write_range(&self, gpu: &mut Backend, byte_offset: u64, data: &[u8]) -> Result<()> {
        if !data.is_empty() {
            gpu.write_buffer(&self.0, byte_offset, data)?;
        }
        Ok(())
    }
}

/// Paged byte buffer for MQA KV / Lightning Indexer snapshots (`MQA_PAGE_ROWS`-row `Arc` pages + tail)
/// enabling incremental snapshots that copy only new tokens and share immutable prefix pages.
#[derive(Default, Clone)]
struct MqaBuf {
    pages: Vec<Arc<Vec<u8>>>,
    tail: Vec<u8>,
    rows: usize,
    row_bytes: usize,
}

impl MqaBuf {
    fn len(&self) -> usize {
        self.pages.iter().map(|p| p.len()).sum::<usize>() + self.tail.len()
    }

    fn extend_into(&self, out: &mut Vec<u8>) {
        for page in &self.pages {
            out.extend_from_slice(page);
        }
        out.extend_from_slice(&self.tail);
    }

    fn for_each_chunk(&self, mut f: impl FnMut(u64, &[u8]) -> Result<()>) -> Result<()> {
        let mut off = 0u64;
        for page in &self.pages {
            f(off, page)?;
            off += page.len() as u64;
        }
        if !self.tail.is_empty() {
            f(off, &self.tail)?;
        }
        Ok(())
    }

    fn from_flat(data: Vec<u8>, rows: usize, row_bytes: usize) -> Self {
        if rows == 0 || row_bytes == 0 || data.is_empty() {
            return MqaBuf { pages: Vec::new(), tail: data, rows, row_bytes };
        }
        let page_bytes = MQA_PAGE_ROWS * row_bytes;
        if data.len() < page_bytes {
            return MqaBuf { pages: Vec::new(), tail: data, rows, row_bytes };
        }
        let mut pages = Vec::with_capacity(data.len() / page_bytes);
        let mut at = 0usize;
        while at + page_bytes <= data.len() {
            pages.push(Arc::new(data[at..at + page_bytes].to_vec()));
            at += page_bytes;
        }
        let tail = data[at..].to_vec();
        MqaBuf { pages, tail, rows, row_bytes }
    }

    fn capture_incremental(
        kv: &KvStorage,
        gpu: &mut Backend,
        pos: usize,
        row_bytes: usize,
        base: Option<&MqaBuf>,
    ) -> Result<Self> {
        if pos == 0 || row_bytes == 0 {
            return Ok(MqaBuf { pages: Vec::new(), tail: Vec::new(), rows: pos, row_bytes });
        }
        let page_bytes = MQA_PAGE_ROWS * row_bytes;
        if let Some(b) = base {
            if b.row_bytes == row_bytes && b.rows <= pos {
                let mut pages = b.pages.clone();
                if b.rows == pos {
                    return Ok(MqaBuf { pages, tail: b.tail.clone(), rows: pos, row_bytes });
                }
                let delta_bytes = (pos - b.rows) * row_bytes;
                let delta = kv.read_range(gpu, (b.rows * row_bytes) as u64, delta_bytes)?;
                let mut combined = Vec::with_capacity(b.tail.len() + delta.len());
                combined.extend_from_slice(&b.tail);
                combined.extend_from_slice(&delta);
                let mut at = 0usize;
                while at + page_bytes <= combined.len() {
                    pages.push(Arc::new(combined[at..at + page_bytes].to_vec()));
                    at += page_bytes;
                }
                let tail = combined[at..].to_vec();
                return Ok(MqaBuf { pages, tail, rows: pos, row_bytes });
            }
        }
        let raw = kv.read_range(gpu, 0, pos * row_bytes)?;
        Ok(Self::from_flat(raw, pos, row_bytes))
    }
}

#[derive(Clone, Copy)]
pub(super) struct MqaState {
    pub(super) k_cache: KvStorage,
    pub(super) v_cache: KvStorage,
    pub(super) idx_k_cache: KvStorage,
}

#[derive(Clone, Copy)]
struct GdpState {
    state: Buffer,        // [h_share, 128, 64] F32
    conv_history: Buffer, // [3, channels_share] F32
}

struct LayerWeights {
    hc_attn_read: Buffer,
    hc_attn_write: Buffer,
    hc_attn_mix: Buffer,
    attn_norm: Buffer,
    // Attention/GDP projections
    attn_q: Dense,
    attn_k: Dense,
    attn_v: Dense,
    attn_output: Dense,
    // GDP-only
    attn_gate: Option<Dense>,
    ssm_conv1d: Option<Buffer>,
    ssm_alpha: Option<Dense>,
    ssm_beta: Option<Dense>,
    /// Packed [alpha(h_share); beta(3*h_share)] Q8_0 SoA (48 rows = 3 tiles) for single-launch decode/verify.
    ssm_ab: Option<Dense>,
    ssm_a: Option<Buffer>,
    ssm_dt_bias: Option<Buffer>,
    ssm_norm: Option<Buffer>,
    // MQA-only (Lightning Indexer)
    idx_q_norm: Option<Buffer>,
    idx_q_norm_b: Option<Buffer>,
    idx_k_norm: Option<Buffer>,
    idx_k_norm_b: Option<Buffer>,
    idx_attn_q_b: Option<Dense>,
    idx_attn_k: Option<Dense>,
    idx_proj: Option<Dense>,
    // FFN (None for FFN-less layers)
    hc_ffn_read: Option<Buffer>,
    hc_ffn_write: Option<Buffer>,
    hc_ffn_mix: Option<Buffer>,
    ffn_norm: Option<Buffer>,
    // Dense FFN-only
    ffn_up: Option<Dense>,
    ffn_down: Option<Dense>,
    // Shortcut Latent MoE-only
    hc_moe_read: Option<Buffer>,
    ffn_pre_exp_norm: Option<Buffer>,
    ffn_gate_inp: Option<Dense>,
    exp_probs_b: Option<Buffer>,
    ffn_latent_down: Option<Dense>,
    ffn_routed_norm: Option<Buffer>,
    ffn_latent_up: Option<Dense>,
    ffn_up_shexp: Option<Dense>,
    ffn_down_shexp: Option<Dense>,
    // Expert format metadata & optional resident device table
    expert_kinds: [u32; 2],
    expert_offsets: [u64; 2],
    expert_slot_bytes: u64,
    resident_table: Option<Buffer>,
}

pub(super) struct Work {
    streams: Buffer,      // [batch, 3, width]
    embed_in: Buffer,     // [batch, width]
    pub(super) attn_in: Buffer,      // [batch, width]
    pub(super) shortcut: Buffer,     // [batch, width]
    pub(super) ffn_in: Buffer,       // [batch, width]
    pub(super) sub_out: Buffer,      // [batch, width]
    pub(super) sub_part: Buffer,     // [batch, width]
    // GDP buffers
    gdp_qkv: Buffer,      // [batch, channels_share]
    gdp_gate: Buffer,     // [batch, h_share * 64]
    gdp_alpha: Buffer,    // [batch, h_share]
    gdp_beta: Buffer,     // [batch, 3 * h_share]
    gdp_ab: Buffer,       // [DECODE_ROWS, 4 * h_share] packed [alpha, beta] for decode/verify
    gdp_out: Buffer,      // [batch, h_share * 64]
    gdp_scratch: Buffer,  // dynamic chunk prefill scratch
    // MQA buffers
    pub(super) mqa_q: Buffer,        // [batch, q_share * 256]
    pub(super) mqa_k: Buffer,        // [batch, 256]
    pub(super) mqa_v: Buffer,        // [batch, 256]
    pub(super) mqa_out: Buffer,      // [batch, q_share * 256]
    pub(super) mqa_scratch: Buffer,  // split-K scratch for decode
    pub(super) idx_k: Buffer,        // [batch, 128]
    pub(super) idx_q_in: Buffer,     // [batch, width]
    pub(super) idx_q: Buffer,        // [batch, 4 * 128]
    pub(super) idx_w: Buffer,        // [batch, 4]
    pub(super) idx_scores: Buffer,   // [batch, context] (allocated lazily or capped to idx_batch * context)
    pub(super) idx_selected: Buffer, // [batch, 2048]
    pub(super) idx_dummy: Buffer,    // 64 bytes dummy for rope=0
    positions: Buffer,    // [batch] i32
    visible: Buffer,      // [batch] i32
    // Dense FFN / Shared Expert intermediate
    pub(super) ffn_hidden: Buffer,   // [batch, max(dense_ff_share, expert_ff_share)]
    pub(super) shared_out: Buffer,   // [batch, width]
    // MoE buffers
    pub(super) router_logits: Buffer,  // [batch, experts]
    pub(super) route_ids: Buffer,      // [batch, top_k] i32
    pub(super) route_weights: Buffer,  // [batch, top_k] f32
    pub(super) latent: Buffer,         // [batch, 768]
    pub(super) routed_part: Buffer,    // [batch, 768]
    pub(super) routed_sum: Buffer,     // [batch, 768]
    pub(super) routed_normed: Buffer,  // [batch, 768]
    pub(super) routed_up: Buffer,      // [batch, width]
    pub(super) moe_ar_part: Buffer,    // [batch, width + 768]: packed [shared_out, routed_part] for single AllReduce
    pub(super) moe_ar_sum: Buffer,     // [batch, width + 768]: reduced [shared_sum, routed_sum] for single AllReduce
    pub(super) moe_product: Buffer,    // [moe_routes_cap, expert_ff_share]
    pub(super) moe_tables: Buffer,     // metadata buffer for grouped MoE
    pub(super) moe_gtok: Buffer,       // [moe_routes_cap * 2] i32
    pub(super) moe_gw: Buffer,         // [moe_routes_cap] f32
    // Head
    pub(super) head_in: Buffer,      // [batch, width]
    pub(super) logits: Buffer,       // [DECODE_ROWS, vocab_share]
    pub(super) topk_scratch: Buffer, // GPU top-K stage-1 scratch
    pub(super) topk_out: Buffer,     // GPU top-K vals + ids + Z
    pub(super) scratch: Buffer,      // GEMM scratch
}

const COMBINED_GRAPH_TAG: u64 = 0xFFFF;

#[derive(Clone)]
struct SlotState {
    lineage: u64,
    position: usize,
    history: Vec<u32>,
    images: Vec<(usize, Arc<Vec<f32>>)>,
    graph_dense_warm: bool,
    graph_sparse_warm: bool,
    graph_sparse_bucket: Option<usize>,
    verify_dense_warm: [bool; DECODE_ROWS + 1],
    verify_sparse_warm: [bool; DECODE_ROWS + 1],
    verify_sparse_bucket: [Option<usize>; DECODE_ROWS + 1],
}

impl SlotState {
    fn new_empty() -> Self {
        Self {
            lineage: NEXT_LINEAGE.fetch_add(1, Ordering::Relaxed),
            position: 0,
            history: Vec::new(),
            images: Vec::new(),
            graph_dense_warm: false,
            graph_sparse_warm: false,
            graph_sparse_bucket: None,
            verify_dense_warm: [false; DECODE_ROWS + 1],
            verify_sparse_warm: [false; DECODE_ROWS + 1],
            verify_sparse_bucket: [None; DECODE_ROWS + 1],
        }
    }
}

pub(super) struct Shard {
    pub(super) gpu: Backend,
    h_share: usize,
    pub(super) q_share: usize,
    channels_share: usize,
    pub(super) expert_ff_share: usize,
    pub(super) vocab_first: usize,
    pub(super) vocab_rows: usize,
    layers: BTreeMap<usize, LayerWeights>,
    hc_head_read: Option<Buffer>,
    output_norm: Option<Buffer>,
    pub(super) output: Option<Dense>,
    gdp: BTreeMap<usize, GdpState>,
    /// Per GDP layer verify backups (`DECODE_ROWS` slots of `(state, conv)`), allocated on demand when MTP attaches.
    gdp_backup: BTreeMap<usize, Vec<(Buffer, Buffer)>>,
    /// Per backup slot device table of `[dst_st, src_st, dst_cv, src_cv]` for single-launch restore.
    gdp_restore_tables: Vec<Buffer>,
    mqa: BTreeMap<usize, MqaState>,
    /// Canonical per-slot state views when `total_slots > 1`.
    slot_gdp: Vec<BTreeMap<usize, GdpState>>,
    slot_gdp_backup: Vec<BTreeMap<usize, Vec<(Buffer, Buffer)>>>,
    slot_gdp_restore_tables: Vec<Vec<Buffer>>,
    /// Dedicated pre-pass GDP backups (used only when MTP is absent on TP PartLink).
    slot_gdp_pre_backup: Vec<BTreeMap<usize, (Buffer, Buffer)>>,
    /// Per-slot single-launch tables (`state -> backup`) for pre-pass GDP save on TP PartLink.
    slot_gdp_pre_save_tables: Vec<Buffer>,
    /// Per-slot single-launch tables (`backup -> state`) for pre-pass GDP restore on TP PartLink.
    slot_gdp_pre_restore_tables: Vec<Buffer>,
    slot_mqa: Vec<BTreeMap<usize, MqaState>>,
    /// Full-context MQA KV view reserved for `FixedSplit` combined-single mode.
    combined_mqa: Option<BTreeMap<usize, MqaState>>,
    experts: Option<DeviceExperts>,
    resident_experts: bool,
    /// Max rows scored simultaneously by Lightning Indexer (keeps `idx_scores` bounded).
    pub(super) idx_score_rows: usize,
    pub(super) work: Work,
    pub(super) topk_host: Vec<u32>,
}

/// Whole-sequence state snapshot of one NemoChonk [`Engine`].
#[derive(Default, Clone)]
pub struct Snapshot {
    lineage: u64,
    position: usize,
    history: Vec<u32>,
    /// Per GDP layer (in ascending layer order), per TP shard: (state_bytes, conv_history_bytes).
    gdp: Vec<Vec<(Vec<u8>, Vec<u8>)>>,
    /// Per MQA layer (in ascending layer order): (k_buf, v_buf, idx_k_buf) from shard 0 (replicated across shards).
    mqa: Vec<(MqaBuf, MqaBuf, MqaBuf)>,
    /// Optional companion MTP layer 40 state when an MTP drafter is attached.
    mtp: Option<MtpSnapshot>,
}

impl Snapshot {
    pub fn lineage(&self) -> u64 {
        self.lineage
    }

    pub fn position(&self) -> usize {
        self.position
    }


    pub fn history(&self) -> &[u32] {
        &self.history
    }

    pub fn bytes(&self) -> u64 {
        let gdp: u64 = self
            .gdp
            .iter()
            .flat_map(|s| s.iter())
            .map(|(a, b)| (a.len() + b.len()) as u64)
            .sum();
        let mqa: u64 = self
            .mqa
            .iter()
            .map(|(k, v, ik)| (k.len() + v.len() + ik.len()) as u64)
            .sum();
        let mtp = self.mtp.as_ref().map_or(0, MtpSnapshot::bytes);
        gdp + mqa + mtp + (self.history.len() * 4) as u64
    }

    pub fn to_bytes(&self) -> Result<Vec<u8>> {
        let mut out = Vec::with_capacity(self.bytes() as usize + 1024);
        out.extend_from_slice(if self.mtp.is_some() { b"NEMO2\0\0\0" } else { b"NEMO1\0\0\0" });
        out.extend_from_slice(&(self.position as u64).to_le_bytes());
        out.extend_from_slice(&(self.history.len() as u64).to_le_bytes());
        for &tok in &self.history {
            out.extend_from_slice(&tok.to_le_bytes());
        }
        out.extend_from_slice(&(self.gdp.len() as u64).to_le_bytes());
        for shards in &self.gdp {
            out.extend_from_slice(&(shards.len() as u64).to_le_bytes());
            for (st, cv) in shards {
                out.extend_from_slice(&(st.len() as u64).to_le_bytes());
                out.extend_from_slice(st);
                out.extend_from_slice(&(cv.len() as u64).to_le_bytes());
                out.extend_from_slice(cv);
            }
        }
        out.extend_from_slice(&(self.mqa.len() as u64).to_le_bytes());
        for (k, v, ik) in &self.mqa {
            out.extend_from_slice(&(k.len() as u64).to_le_bytes());
            k.extend_into(&mut out);
            out.extend_from_slice(&(v.len() as u64).to_le_bytes());
            v.extend_into(&mut out);
            out.extend_from_slice(&(ik.len() as u64).to_le_bytes());
            ik.extend_into(&mut out);
        }
        if let Some(m) = &self.mtp {
            out.extend_from_slice(&(m.mtp_pos as u64).to_le_bytes());
            out.extend_from_slice(&(u64::from(m.has_pending_h)).to_le_bytes());
            out.extend_from_slice(&(m.pending_h.len() as u64).to_le_bytes());
            out.extend_from_slice(&m.pending_h);
            out.extend_from_slice(&(m.k_bytes.len() as u64).to_le_bytes());
            out.extend_from_slice(&m.k_bytes);
            out.extend_from_slice(&(m.v_bytes.len() as u64).to_le_bytes());
            out.extend_from_slice(&m.v_bytes);
            out.extend_from_slice(&(m.idx_k_bytes.len() as u64).to_le_bytes());
            out.extend_from_slice(&m.idx_k_bytes);
        }
        Ok(out)
    }

    pub fn from_bytes(data: &[u8]) -> Result<Self> {
        let mut r = crate::arch::common::BinReader::new(data, "nemochonk snapshot");
        let magic = r.read_bytes(8)?;
        let has_mtp = match magic {
            b"NEMO1\0\0\0" => false,
            b"NEMO2\0\0\0" => true,
            _ => return Err("invalid nemochonk snapshot header".into()),
        };
        let position = r.read_usize()?;
        let hlen = r.read_count(4)?;
        let mut history = Vec::with_capacity(hlen);
        for _ in 0..hlen {
            history.push(r.read_u32()?);
        }
        let gdp_layers = r.read_count(8)?;
        let mut gdp = Vec::with_capacity(gdp_layers);
        for _ in 0..gdp_layers {
            let n_shards = r.read_count(16)?;
            let mut shards = Vec::with_capacity(n_shards);
            for _ in 0..n_shards {
                let st = r.read_len_prefixed()?;
                let cv = r.read_len_prefixed()?;
                shards.push((st, cv));
            }
            gdp.push(shards);
        }
        let mqa_layers = r.read_count(24)?;
        let mut mqa = Vec::with_capacity(mqa_layers);
        for _ in 0..mqa_layers {
            let k_raw = r.read_len_prefixed()?;
            let v_raw = r.read_len_prefixed()?;
            let ik_raw = r.read_len_prefixed()?;
            let (kl, vl, ikl) = (k_raw.len(), v_raw.len(), ik_raw.len());
            if position == 0 {
                if kl != 0 || vl != 0 || ikl != 0 {
                    return Err("nemochonk snapshot non-empty MQA KV at position 0".into());
                }
            } else if kl % position != 0 || vl % position != 0 || ikl % position != 0 {
                return Err("nemochonk snapshot MQA KV length not divisible by position".into());
            }
            let k_rb = if position > 0 { kl / position } else { 0 };
            let v_rb = if position > 0 { vl / position } else { 0 };
            let ik_rb = if position > 0 { ikl / position } else { 0 };
            mqa.push((
                MqaBuf::from_flat(k_raw, position, k_rb),
                MqaBuf::from_flat(v_raw, position, v_rb),
                MqaBuf::from_flat(ik_raw, position, ik_rb),
            ));
        }
        let mtp = if has_mtp {
            let mtp_pos = r.read_usize()?;
            let has_pending_h = r.read_u64()? != 0;
            let pending_h = r.read_len_prefixed()?;
            let k_bytes = r.read_len_prefixed()?;
            let v_bytes = r.read_len_prefixed()?;
            let idx_k_bytes = r.read_len_prefixed()?;
            Some(MtpSnapshot { mtp_pos, has_pending_h, pending_h, k_bytes, v_bytes, idx_k_bytes })
        } else {
            None
        };
        r.finish()?;
        Ok(Snapshot { lineage: 0, position, history, gdp, mqa, mtp })
    }
}

pub struct Engine<'a, T: Tensors> {
    hp: Hparams,
    settings: Settings,
    tensors: &'a T,
    shards: Vec<Shard>,
    linked: bool,
    part_linked: bool,
    part_dirty: bool,
    last_used_part: bool,
    last_verify_rows: usize,
    graph_dense_warm: bool,
    graph_sparse_warm: bool,
    graph_sparse_bucket: Option<usize>,
    verify_dense_warm: [bool; DECODE_ROWS + 1],
    verify_sparse_warm: [bool; DECODE_ROWS + 1],
    verify_sparse_bucket: [Option<usize>; DECODE_ROWS + 1],
    lineage: u64,
    position: usize,
    history: Vec<u32>,
    /// Optional companion single-layer MTP drafter (layer 40).
    mtp: Option<MtpDrafter>,
    /// Encoded image spans `(start_pos, flat_rows)` spliced into embeddings during prefill.
    images: Vec<(usize, Arc<Vec<f32>>)>,
    last_verify_base: Option<usize>,
    last_verify_tokens: Vec<u32>,
    last_batch_rows: usize,
    batch_rewinds: Vec<BatchRewindEntry>,
    e2_graphs: E2GraphCache,
    inject_void_passes: usize,
    inject_e2_graph_miss: bool,
    draft_calls: usize,
    draft_accepted: Vec<usize>,
    draft_seconds: f64,
    /// Multi-slot S1 configuration (defaults to `Single` with 1 slot).
    slot_layout: SlotLayout,
    total_slots: usize,
    slot_rows: usize,
    active_slot: usize,
    combined_single: bool,
    slots: Vec<SlotState>,
    combined_graph_dense_warm: bool,
    combined_graph_sparse_warm: bool,
    combined_graph_sparse_bucket: Option<usize>,
    combined_verify_dense_warm: [bool; DECODE_ROWS + 1],
    combined_verify_sparse_warm: [bool; DECODE_ROWS + 1],
    combined_verify_sparse_bucket: [Option<usize>; DECODE_ROWS + 1],
}

/// All-reduce `n * cols` floats across TP shards. Uses zero-host-event P2P `link_sum` on decode
/// (required for HIP/CUDA graph capture), FP16-packed `sum_devices_half` on prefill when `half`,
/// and falls back to `ops::sum_devices` otherwise.
pub(super) fn sum_shards(
    shards: &mut [Shard],
    linked: bool,
    link_cap: usize,
    n: usize,
    cols: usize,
    half: bool,
    bufs: impl Fn(&Shard) -> (P, M),
) -> Result<()> {
    let count = (n * cols) as u64;
    if linked && n <= DECODE_ROWS && count <= link_cap as u64 {
        for shard in shards.iter_mut() {
            let (part, out) = bufs(shard);
            shard.gpu.link_sum(part, count, out, false)?;
        }
        Ok(())
    } else if half && n > DECODE_ROWS && shards.iter().all(|s| s.work.scratch.bytes >= count * 2) {
        let devs: Vec<&Backend> = shards.iter().map(|s| &s.gpu).collect();
        let parts: Vec<P> = shards.iter().map(|s| bufs(s).0).collect();
        let outs: Vec<M> = shards.iter().map(|s| bufs(s).1).collect();
        let halves: Vec<M> = shards.iter().map(|s| s.work.scratch.base()).collect();
        ops::sum_devices_half(&devs, &outs, &parts, &halves, count)
    } else {
        let devs: Vec<&Backend> = shards.iter().map(|s| &s.gpu).collect();
        let parts: Vec<P> = shards.iter().map(|s| bufs(s).0).collect();
        let outs: Vec<M> = shards.iter().map(|s| bufs(s).1).collect();
        ops::sum_devices(&devs, &outs, &parts, count)
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn linear_opt(
    gpu: &mut Backend,
    w: &Dense,
    input: P,
    input_stride: u64,
    steps: u64,
    output: M,
    output_stride: u64,
    scratch: &Buffer,
    half: bool,
) -> Result<()> {
    if cfg!(feature = "hip") && half && steps > DECODE_ROWS as u64 && steps <= 64 {
        let item = [as_linear(w, input, output)];
        gpu.muse_wmma_linears(&item, steps, input_stride, output_stride, scratch)
    } else if steps >= 32 && half {
        gpu.linear_gemm(&w.buffer, w.kind, w.rows, w.cols, 0, input, input_stride, steps, output, output_stride, scratch, true)
    } else {
        gpu.linear(&w.buffer, w.kind, w.rows, w.cols, 0, input, input_stride, steps, output, output_stride, scratch)
    }
}

pub(super) fn linear_opt_relu2(
    gpu: &mut Backend,
    w: &Dense,
    input: P,
    input_stride: u64,
    steps: u64,
    output: M,
    output_stride: u64,
    clamp: f32,
    scratch: &Buffer,
    half: bool,
) -> Result<()> {
    if steps <= DECODE_ROWS as u64
        && w.kind == 8
        && output_stride == w.rows
        && gpu.linear_relu2(&w.buffer, w.kind, w.rows, w.cols, input, input_stride, steps, output, output_stride, clamp)?
    {
        return Ok(());
    }
    linear_opt(gpu, w, input, input_stride, steps, output, output_stride, scratch, half)?;
    gpu.nemo_clamped_relu2(output, steps * w.rows, clamp, output)
}

/// Dispatch a list of projections in uniform-kind batches so mixed BF16 + quantized lists
/// stay on the exact same Q8/F32 kernels for `n == 1` as individual `linear_opt` calls do for `n >= 2`.
pub(super) fn linears_by_kind(
    gpu: &mut Backend,
    items: &[Linear],
    steps: u64,
    input_stride: u64,
    output_stride: u64,
    scratch: &Buffer,
) -> Result<()> {
    let mut done = [false; 8];
    debug_assert!(items.len() <= done.len());
    let mut group = Vec::with_capacity(items.len());
    for i in 0..items.len() {
        if done[i] {
            continue;
        }
        group.clear();
        let kind = items[i].kind;
        for j in i..items.len() {
            if !done[j] && items[j].kind == kind {
                done[j] = true;
                group.push(items[j]);
            }
        }
        gpu.linears(&group, steps, input_stride, output_stride, scratch)?;
    }
    Ok(())
}

fn upload_f32_slice(gpu: &mut Backend, tensor: &Tensor<'_>, name: &str, first: usize, count: usize) -> Result<Buffer> {
    let mut vals = Vec::new();
    if tensor.kind == 0 {
        let start = first * 4;
        let end = (first + count) * 4;
        let slice = tensor.data.get(start..end).ok_or_else(|| format!("{name} slice out of range"))?;
        return gpu.upload_bytes(slice);
    }
    formats::decode_into(tensor.kind, tensor.data, &mut vals)
        .map_err(|e| format!("{name}: {e}"))?;
    let slice = vals.get(first..first + count).ok_or_else(|| format!("{name} slice out of range"))?;
    let bytes: &[u8] = unsafe { std::slice::from_raw_parts(slice.as_ptr().cast(), slice.len() * 4) };
    gpu.upload_bytes(bytes)
}

fn maybe_repack_q8(gpu: &mut Backend, buffer: &Buffer, kind: u32, rows: u64, cols: u64) -> Result<()> {
    if cfg!(feature = "hip") && kind == 8 {
        let _ = gpu.repack_q8_soa(buffer, rows, cols)?;
    }
    Ok(())
}

pub(super) fn upload_dense_whole(gpu: &mut Backend, tensor: &Tensor<'_>, name: &str) -> Result<Dense> {
    let (cols, rows) = dims_2d(tensor, name)?;
    let buffer = gpu.upload_bytes(tensor.data)?;
    maybe_repack_q8(gpu, &buffer, tensor.kind, rows as u64, cols as u64)?;
    Ok(Dense { buffer, kind: tensor.kind, rows: rows as u64, cols: cols as u64 })
}

pub(super) fn upload_dense_rows(gpu: &mut Backend, tensor: &Tensor<'_>, name: &str, row_first: usize, row_count: usize) -> Result<Dense> {
    let d = crate::arch::common::upload_dense_rows(gpu, tensor, name, row_first, row_count, false)?;
    maybe_repack_q8(gpu, &d.buffer, d.kind, d.rows, d.cols)?;
    Ok(d)
}

pub(super) fn upload_dense_cols(gpu: &mut Backend, tensor: &Tensor<'_>, name: &str, col_first: usize, col_count: usize) -> Result<Dense> {
    let d = crate::arch::common::upload_dense_cols(gpu, tensor, name, col_first, col_count, false)?;
    maybe_repack_q8(gpu, &d.buffer, d.kind, d.rows, d.cols)?;
    Ok(d)
}

/// Gather rows for `r` substeps of heads `h_first..h_first+h_share` from a `[cols, width_per_head * total_h * r]` matrix.
fn upload_gdp_r_rows(
    gpu: &mut Backend,
    tensor: &Tensor<'_>,
    name: &str,
    total_h: usize,
    h_first: usize,
    h_share: usize,
    w_per_h: usize,
    r: usize,
) -> Result<Dense> {
    let (cols, total_rows) = dims_2d(tensor, name)?;
    if total_rows != total_h * w_per_h * r {
        return Err(format!("{name}: expected {} rows, got {total_rows}", total_h * w_per_h * r));
    }
    if h_first == 0 && h_share == total_h {
        return upload_dense_whole(gpu, tensor, name);
    }
    let rb = row_bytes(tensor.kind, cols)?;
    let mut packed = Vec::with_capacity(r * h_share * w_per_h * rb);
    for sub in 0..r {
        let r0 = (sub * total_h + h_first) * w_per_h;
        let r1 = r0 + h_share * w_per_h;
        packed.extend_from_slice(&tensor.data[r0 * rb..r1 * rb]);
    }
    let buffer = gpu.upload_bytes(&packed)?;
    let rows = (r * h_share * w_per_h) as u64;
    maybe_repack_q8(gpu, &buffer, tensor.kind, rows, cols as u64)?;
    Ok(Dense { buffer, kind: tensor.kind, rows, cols: cols as u64 })
}

/// Gather conv1d taps `[4, channels]` for TP heads `h_first..h_first+h_share`.
fn upload_gdp_conv1d(
    gpu: &mut Backend,
    tensor: &Tensor<'_>,
    name: &str,
    total_h: usize,
    h_first: usize,
    h_share: usize,
    d: usize,
    v: usize,
    r: usize,
) -> Result<Buffer> {
    let mut vals = Vec::new();
    if tensor.kind == 0 {
        vals.resize(tensor.data.len() / 4, 0.0f32);
        unsafe {
            std::ptr::copy_nonoverlapping(tensor.data.as_ptr(), vals.as_mut_ptr().cast::<u8>(), tensor.data.len());
        }
    } else {
        formats::decode_into(tensor.kind, tensor.data, &mut vals)
            .map_err(|e| format!("{name}: {e}"))?;
    }
    if h_first == 0 && h_share == total_h {
        let bytes: &[u8] = unsafe { std::slice::from_raw_parts(vals.as_ptr().cast(), vals.len() * 4) };
        return gpu.upload_bytes(bytes);
    }
    let channels_share = h_share * (d + r * (d + v));
    let mut packed = Vec::with_capacity(channels_share * 4);
    let mut push_range = |ch0: usize, count: usize| {
        packed.extend_from_slice(&vals[ch0 * 4..(ch0 + count) * 4]);
    };
    // q
    push_range(h_first * d, h_share * d);
    // k (r substeps)
    let k_base = total_h * d;
    for sub in 0..r {
        push_range(k_base + (sub * total_h + h_first) * d, h_share * d);
    }
    // v (r substeps)
    let v_base = total_h * d * (1 + r);
    for sub in 0..r {
        push_range(v_base + (sub * total_h + h_first) * v, h_share * v);
    }
    let bytes: &[u8] = unsafe { std::slice::from_raw_parts(packed.as_ptr().cast(), packed.len() * 4) };
    gpu.upload_bytes(bytes)
}

fn layer_index(name: &str) -> Option<usize> {
    let rest = name.strip_prefix("blk.")?;
    let dot = rest.find('.')?;
    rest[..dot].parse().ok()
}

fn is_tp_divided_tensor(hp: &Hparams, name: &str, parts: usize) -> bool {
    if name == "output.weight" {
        return true;
    }
    let Some(l) = layer_index(name) else {
        return false;
    };
    let Some(plan) = hp.layers.get(l) else {
        return false;
    };
    let suffix = name.split_once('.').and_then(|(_, r)| r.split_once('.')).map(|(_, s)| s).unwrap_or("");
    match suffix {
        "attn_q.weight" | "attn_output.weight" | "attn_gate.weight"
        | "ssm_conv1d.weight" | "ssm_alpha.weight" | "ssm_beta.weight"
        | "ssm_a.weight" | "ssm_dt.bias" | "ssm_norm.weight"
        | "ffn_up.weight" | "ffn_down.weight"
        | "ffn_up_shexp.weight" | "ffn_down_shexp.weight" => true,
        "ffn_gate_inp.weight" => parts == 2 && hp.experts % 2 == 0 && !hp.router_bias_on_logits,
        "attn_k.weight" | "attn_v.weight" => plan.attention == AttentionKind::Gdp,
        _ => false,
    }
}

/// Exact fixed non-expert VRAM bytes per TP shard (dense weights + head + GDP states + work buffers + optional KV).
pub fn fixed_vram_bytes(
    hp: &Hparams,
    files: &crate::pinned::Pinned,
    settings: &Settings,
    parts: usize,
    kv_in_vram: bool,
) -> u64 {
    let p = parts.max(1) as u64;
    let w = hp.width as u64;
    let b = settings.batch as u64;
    let h_share = (hp.ssm_groups / parts.max(1)) as u64;
    let q_share = (hp.heads / parts.max(1)) as u64;
    let ch_share = h_share * (hp.ssm_state_size + hp.ssm_householder * (hp.ssm_state_size + hp.ssm_value_dim)) as u64;

    let mut gdp_count = 0u64;
    let mut mqa_count = 0u64;
    for l in settings.layers.clone() {
        match hp.layers[l].attention {
            AttentionKind::Gdp => gdp_count += 1,
            AttentionKind::Mqa => mqa_count += 1,
        }
    }

    let has_head = settings.layers.end == hp.layers.len();
    let mut weights_bytes = 0u64;
    for (name, bytes) in files.tensor_bytes() {
        if name == "token_embd.weight" || name.ends_with("_exps.weight") {
            continue;
        }
        let in_range = match layer_index(name) {
            Some(l) => settings.layers.contains(&l),
            None => has_head && (name == "hc_head_read.weight" || name == "output_norm.weight" || name == "output.weight"),
        };
        if !in_range {
            continue;
        }
        let shard_bytes = if is_tp_divided_tensor(hp, name, parts) {
            bytes.div_ceil(p)
        } else {
            bytes
        };
        // Small non-F32 1D norms/biases expand to F32 on upload (at most 2x).
        weights_bytes += shard_bytes;
    }

    let gdp_states = gdp_count * (h_share * 128 * 64 * 4 + 3 * ch_share * 4);
    // Indexer keys stay in VRAM (only 256 MiB/layer even at 1M ctx) so `index_select` validates
    // inside device allocations and scans at full VRAM bandwidth; K/V spills to mapped host memory.
    let kv_bytes = if kv_in_vram {
        mqa_count * settings.context as u64 * (2 * hp.head_dim as u64 + hp.index_dim as u64) * 2
    } else {
        mqa_count * settings.context as u64 * hp.index_dim as u64 * 2
    };
    let idx_rows = idx_score_rows_for(settings.context, settings.batch) as u64;
    let work = b * (3 * w + 8 * w + ch_share + h_share * 128 + q_share * 512 + 4096 / p + 768 * 6 + hp.experts as u64) * 4
        + b * hp.experts_used as u64 * (4096 / p) * 4
        + idx_rows * settings.context as u64 * 4
        + Backend::nemo_gdp_scratch_bytes(h_share, b)
        + settings.scratch_bytes
        + (48 << 20); // alignment, F32 norm expansion, and small buffers margin
    weights_bytes + gdp_states + kv_bytes + work
}

/// Number of rows scored simultaneously by the Lightning Indexer (caps `idx_scores` to <= 64 MiB).
fn idx_score_rows_for(context: usize, batch: usize) -> usize {
    let max_floats = 16 * 1024 * 1024; // 64 MiB
    (max_floats / context.max(1)).clamp(1, batch.max(1))
}

/// Total snapshot bytes at `position` tokens for this engine's layer range.
pub fn snapshot_bytes_at(hp: &Hparams, layers: std::ops::Range<usize>, position: usize) -> u64 {
    let mut gdp_layers = 0u64;
    let mut mqa_layers = 0u64;
    for l in layers {
        match hp.layers[l].attention {
            AttentionKind::Gdp => gdp_layers += 1,
            AttentionKind::Mqa => mqa_layers += 1,
        }
    }
    let gdp = gdp_layers * ((hp.ssm_groups * hp.ssm_state_size * hp.ssm_value_dim) as u64 * 4
        + (3 * hp.gdp_channels()) as u64 * 4);
    let mqa = mqa_layers * position as u64 * (2 * hp.head_dim + hp.index_dim) as u64 * 2;
    gdp + mqa + position as u64 * 4
}

/// Build the 2-role `Layout` (`up_exps`, `down_exps`) for TP shard `part` of `parts`.
pub fn expert_layout<T: Tensors>(
    hp: &Hparams,
    tensors: &T,
    layers: std::ops::Range<usize>,
    part: usize,
    parts: usize,
    resident: bool,
) -> Result<(Layout, BTreeMap<usize, ([u32; 2], [u64; 2], u64)>)> {
    let files = tensors.files()?;
    let mut layer_roles: Vec<Option<Vec<Role>>> = vec![None; hp.layers.len()];
    let mut down_cols: Vec<(usize, Columns)> = Vec::new();
    let mut meta = BTreeMap::new();

    for l in layers {
        let FfnKind::Moe { expert_ff } = hp.layers[l].ffn else { continue };
        let ff_share = expert_ff / parts;
        let up_name = format!("blk.{l}.ffn_up_exps.weight");
        let dn_name = format!("blk.{l}.ffn_down_exps.weight");
        let up_t = tensors.tensor(&up_name)?;
        let dn_t = tensors.tensor(&dn_name)?;
        let (up_file, up_base) = tensors.location(&up_name).ok_or_else(|| format!("missing location for {up_name}"))?;
        let (dn_file, dn_base) = tensors.location(&dn_name).ok_or_else(|| format!("missing location for {dn_name}"))?;

        let up_rb = row_bytes(up_t.kind, hp.latent_size)?;
        let up_stride = (expert_ff * up_rb) as u64;
        let up_bytes = (ff_share * up_rb) as u64;
        let up_role = Role {
            file: up_file,
            base: up_base + (part * ff_share * up_rb) as u64,
            stride: up_stride,
            bytes: up_bytes,
        };

        let dn_full_rb = row_bytes(dn_t.kind, expert_ff)?;
        let dn_stride = (hp.latent_size * dn_full_rb) as u64;
        let dn_role = Role {
            file: dn_file,
            base: dn_base,
            stride: dn_stride,
            bytes: dn_stride,
        };
        let dn_kept_bytes = if parts > 1 {
            if !resident {
                return Err("multi-GPU NemoChonk TP streaming requires full-VRAM resident experts; use --split-mode layer for streaming across GPUs".into());
            }
            let skip = row_bytes(dn_t.kind, part * ff_share)? as u64;
            let take = row_bytes(dn_t.kind, ff_share)? as u64;
            down_cols.push((l, Columns { row_bytes: dn_full_rb as u64, skip, take }));
            hp.latent_size as u64 * take
        } else {
            dn_stride
        };

        layer_roles[l] = Some(vec![up_role, dn_role]);
        meta.insert(l, ([up_t.kind, dn_t.kind], [0, up_bytes], up_bytes + dn_kept_bytes));
    }

    let mut layout = Layout::new(&files, layer_roles, tensors.verifier())?.with_experts(hp.experts);
    for (l, cols) in down_cols {
        layout.keep_columns(l, 1, cols)?;
    }
    Ok((layout, meta))
}

impl<'a, T: Tensors> Engine<'a, T> {
    pub fn new(
        hp: Hparams,
        tensors: &'a T,
        devices: &[(usize, u64)],
        settings: Settings,
        reader: Arc<Reader>,
        progress: &(dyn Fn(&str, u64, u64) + Sync),
    ) -> Result<Self> {
        let parts = devices.len();
        if parts == 0 {
            return Err("NemoChonk engine requires at least one GPU".into());
        }
        if hp.ssm_groups % parts != 0 || hp.heads % parts != 0 {
            return Err(format!("NemoChonk cannot tensor-split across {parts} GPUs"));
        }
        for l in settings.layers.clone() {
            match hp.layers[l].ffn {
                FfnKind::Dense { ff } if ff % parts != 0 || (ff / parts) % 32 != 0 => {
                    return Err(format!("NemoChonk dense ff={ff} is not divisible into 32-aligned shares for {parts} GPUs"));
                }
                FfnKind::Moe { expert_ff } if expert_ff % parts != 0 || (expert_ff / parts) % 32 != 0 => {
                    return Err(format!("NemoChonk expert_ff={expert_ff} is not divisible into 32-aligned shares for {parts} GPUs"));
                }
                _ => {}
            }
        }
        if parts > 1 && !settings.resident_experts {
            return Err("NemoChonk multi-GPU tensor parallel requires full-VRAM resident experts".into());
        }

        let has_moe = settings.layers.clone().any(|l| matches!(hp.layers[l].ffn, FfnKind::Moe { .. }));
        let has_head = settings.layers.end == hp.layers.len();
        let mut shards = Vec::with_capacity(parts);

        let total_layers = settings.layers.len() as u64;
        for (part, &(ordinal, budget)) in devices.iter().enumerate() {
            let mut gpu = Backend::new(ordinal, budget)?;
            gpu.wide_q8_wmma_decode_half(settings.half_gemm)?;
            gpu.configure_gemm(2, settings.half_gemm)?;
            gpu.charge(ledger::WORK);

            let h_share = hp.ssm_groups / parts;
            let q_share = hp.heads / parts;
            let channels_share = h_share * (hp.ssm_state_size + hp.ssm_householder * (hp.ssm_state_size + hp.ssm_value_dim));
            let expert_ff_share = hp.layers.iter().find_map(|l| match l.ffn {
                FfnKind::Moe { expert_ff } => Some(expert_ff / parts),
                _ => None,
            }).unwrap_or(4096 / parts);
            let max_ff_share = hp.layers.iter().filter_map(|l| match l.ffn {
                FfnKind::Dense { ff } => Some(ff / parts),
                FfnKind::Moe { expert_ff } => Some(expert_ff / parts),
                FfnKind::None => None,
            }).max().unwrap_or(4096 / parts);

            let vocab_base = hp.vocabulary / parts;
            let vocab_rem = hp.vocabulary % parts;
            let vocab_first = part * vocab_base + part.min(vocab_rem);
            let vocab_rows = vocab_base + usize::from(part < vocab_rem);

            let (exp_layout, exp_meta) = if has_moe {
                let (layout, meta) = expert_layout(&hp, tensors, settings.layers.clone(), part, parts, settings.resident_experts)?;
                (Some(Arc::new(layout)), meta)
            } else {
                (None, BTreeMap::new())
            };

            let mut layers_map = BTreeMap::new();
            let mut gdp_map = BTreeMap::new();
            let mut mqa_map = BTreeMap::new();

            for (idx, l) in settings.layers.clone().enumerate() {
                if part == 0 {
                    progress("weights", idx as u64, total_layers);
                }
                let pfx = |s: &str| format!("blk.{l}.{s}");
                let load_f32 = |gpu: &mut Backend, s: &str| -> Result<Buffer> {
                    let n = pfx(s);
                    upload_f32_tensor(gpu, &tensors.tensor(&n)?, &n)
                };
                let hc_attn_read = load_f32(&mut gpu, "hc_attn_read.weight")?;
                let hc_attn_write = load_f32(&mut gpu, "hc_attn_write.weight")?;
                let hc_attn_mix = load_f32(&mut gpu, "hc_attn_mix.weight")?;
                let attn_norm = load_f32(&mut gpu, "attn_norm.weight")?;

                let (attn_q, attn_k, attn_v, attn_output,
                     attn_gate, ssm_conv1d, ssm_alpha, ssm_beta, ssm_ab, ssm_a, ssm_dt_bias, ssm_norm,
                     idx_q_norm, idx_q_norm_b, idx_k_norm, idx_k_norm_b, idx_attn_q_b, idx_attn_k, idx_proj) =
                match hp.layers[l].attention {
                    AttentionKind::Gdp => {
                        let h_first = part * h_share;
                        let q = upload_dense_rows(&mut gpu, &tensors.tensor(&pfx("attn_q.weight"))?, &pfx("attn_q.weight"),
                            h_first * hp.ssm_state_size, h_share * hp.ssm_state_size)?;
                        let k = upload_gdp_r_rows(&mut gpu, &tensors.tensor(&pfx("attn_k.weight"))?, &pfx("attn_k.weight"),
                            hp.ssm_groups, h_first, h_share, hp.ssm_state_size, hp.ssm_householder)?;
                        let v = upload_gdp_r_rows(&mut gpu, &tensors.tensor(&pfx("attn_v.weight"))?, &pfx("attn_v.weight"),
                            hp.ssm_groups, h_first, h_share, hp.ssm_value_dim, hp.ssm_householder)?;
                        let gate = upload_dense_rows(&mut gpu, &tensors.tensor(&pfx("attn_gate.weight"))?, &pfx("attn_gate.weight"),
                            h_first * hp.ssm_value_dim, h_share * hp.ssm_value_dim)?;
                        let out = upload_dense_cols(&mut gpu, &tensors.tensor(&pfx("attn_output.weight"))?, &pfx("attn_output.weight"),
                            h_first * hp.ssm_value_dim, h_share * hp.ssm_value_dim)?;
                        let conv = upload_gdp_conv1d(&mut gpu, &tensors.tensor(&pfx("ssm_conv1d.weight"))?, &pfx("ssm_conv1d.weight"),
                            hp.ssm_groups, h_first, h_share, hp.ssm_state_size, hp.ssm_value_dim, hp.ssm_householder)?;
                        let alpha_t = tensors.tensor(&pfx("ssm_alpha.weight"))?;
                        let beta_t = tensors.tensor(&pfx("ssm_beta.weight"))?;
                        let alpha = upload_dense_rows(&mut gpu, &alpha_t, &pfx("ssm_alpha.weight"), h_first, h_share)?;
                        let beta = upload_gdp_r_rows(&mut gpu, &beta_t, &pfx("ssm_beta.weight"),
                            hp.ssm_groups, h_first, h_share, 1, hp.ssm_householder)?;
                        let ab = if cfg!(feature = "hip") && alpha_t.kind == 8 && beta_t.kind == 8
                            && ((1 + hp.ssm_householder) * h_share) % 16 == 0
                        {
                            let (cols, _) = dims_2d(&alpha_t, &pfx("ssm_alpha.weight"))?;
                            let rb = row_bytes(8, cols)?;
                            let total_rows = (1 + hp.ssm_householder) * h_share;
                            let mut packed = Vec::with_capacity(total_rows * rb);
                            packed.extend_from_slice(&alpha_t.data[h_first * rb..(h_first + h_share) * rb]);
                            for sub in 0..hp.ssm_householder {
                                let r0 = sub * hp.ssm_groups + h_first;
                                packed.extend_from_slice(&beta_t.data[r0 * rb..(r0 + h_share) * rb]);
                            }
                            let buf = gpu.upload_bytes(&packed)?;
                            maybe_repack_q8(&mut gpu, &buf, 8, total_rows as u64, cols as u64)?;
                            Some(Dense { buffer: buf, kind: 8, rows: total_rows as u64, cols: cols as u64 })
                        } else {
                            None
                        };
                        let s_a = upload_f32_slice(&mut gpu, &tensors.tensor(&pfx("ssm_a.weight"))?, &pfx("ssm_a.weight"),
                            h_first, h_share)?;
                        let dt = upload_f32_slice(&mut gpu, &tensors.tensor(&pfx("ssm_dt.bias"))?, &pfx("ssm_dt.bias"),
                            h_first, h_share)?;
                        let sn = upload_f32_slice(&mut gpu, &tensors.tensor(&pfx("ssm_norm.weight"))?, &pfx("ssm_norm.weight"),
                            h_first * hp.ssm_value_dim, h_share * hp.ssm_value_dim)?;

                        gpu.charge(ledger::WEIGHTS);
                        let st_buf = gpu.buffer((h_share * hp.ssm_state_size * hp.ssm_value_dim * 4) as u64)?;
                        let cv_buf = gpu.buffer((3 * channels_share * 4) as u64)?;
                        gdp_map.insert(l, GdpState { state: st_buf, conv_history: cv_buf });
                        gpu.charge(ledger::STATE);
                        (q, k, v, out, Some(gate), Some(conv), Some(alpha), Some(beta), ab, Some(s_a), Some(dt), Some(sn),
                         None, None, None, None, None, None, None)
                    }
                    AttentionKind::Mqa => {
                        let q_first = part * q_share;
                        let q = upload_dense_rows(&mut gpu, &tensors.tensor(&pfx("attn_q.weight"))?, &pfx("attn_q.weight"),
                            q_first * hp.head_dim, q_share * hp.head_dim)?;
                        let k = upload_dense_whole(&mut gpu, &tensors.tensor(&pfx("attn_k.weight"))?, &pfx("attn_k.weight"))?;
                        let v = upload_dense_whole(&mut gpu, &tensors.tensor(&pfx("attn_v.weight"))?, &pfx("attn_v.weight"))?;
                        let out = upload_dense_cols(&mut gpu, &tensors.tensor(&pfx("attn_output.weight"))?, &pfx("attn_output.weight"),
                            q_first * hp.head_dim, q_share * hp.head_dim)?;

                        let qn = load_f32(&mut gpu, "indexer.q_norm.weight")?;
                        let qnb = load_f32(&mut gpu, "indexer.q_norm.bias")?;
                        let kn = load_f32(&mut gpu, "indexer.k_norm.weight")?;
                        let knb = load_f32(&mut gpu, "indexer.k_norm.bias")?;
                        let iqb = upload_dense_whole(&mut gpu, &tensors.tensor(&pfx("indexer.attn_q_b.weight"))?, &pfx("indexer.attn_q_b.weight"))?;
                        let ik = upload_dense_whole(&mut gpu, &tensors.tensor(&pfx("indexer.attn_k.weight"))?, &pfx("indexer.attn_k.weight"))?;
                        let ip = upload_dense_whole(&mut gpu, &tensors.tensor(&pfx("indexer.proj.weight"))?, &pfx("indexer.proj.weight"))?;

                        gpu.charge(ledger::WEIGHTS);
                        let kv_bytes = (settings.context * hp.head_dim * 2) as u64;
                        let ik_bytes = (settings.context * hp.index_dim * 2) as u64;
                        let k_cache = KvStorage::alloc(&mut gpu, ordinal, kv_bytes, settings.host_kv)?;
                        let v_cache = KvStorage::alloc(&mut gpu, ordinal, kv_bytes, settings.host_kv)?;
                        // Keep indexer keys in VRAM so `index_select` validates inside device
                        // allocations and scans at full VRAM bandwidth even in host-KV mode.
                        let idx_k_cache = KvStorage::alloc(&mut gpu, ordinal, ik_bytes, false)?;
                        mqa_map.insert(l, MqaState { k_cache, v_cache, idx_k_cache });
                        gpu.charge(ledger::STATE);
                        (q, k, v, out, None, None, None, None, None, None, None, None,
                         Some(qn), Some(qnb), Some(kn), Some(knb), Some(iqb), Some(ik), Some(ip))
                    }
                };

                let (hc_ffn_read, hc_ffn_write, hc_ffn_mix, ffn_norm,
                     ffn_up, ffn_down,
                     hc_moe_read, ffn_pre_exp_norm, ffn_gate_inp, exp_probs_b,
                     ffn_latent_down, ffn_routed_norm, ffn_latent_up, ffn_up_shexp, ffn_down_shexp,
                     expert_kinds, expert_offsets, expert_slot_bytes, resident_table) =
                match hp.layers[l].ffn {
                    FfnKind::None => (
                        None, None, None, None, None, None,
                        None, None, None, None, None, None, None, None, None,
                        [0, 0], [0, 0], 0, None,
                    ),
                    FfnKind::Dense { ff } => {
                        let ff_s = ff / parts;
                        let up = upload_dense_rows(&mut gpu, &tensors.tensor(&pfx("ffn_up.weight"))?, &pfx("ffn_up.weight"), part * ff_s, ff_s)?;
                        let dn = upload_dense_cols(&mut gpu, &tensors.tensor(&pfx("ffn_down.weight"))?, &pfx("ffn_down.weight"), part * ff_s, ff_s)?;
                        (
                            Some(load_f32(&mut gpu, "hc_ffn_read.weight")?),
                            Some(load_f32(&mut gpu, "hc_ffn_write.weight")?),
                            Some(load_f32(&mut gpu, "hc_ffn_mix.weight")?),
                            Some(load_f32(&mut gpu, "ffn_norm.weight")?),
                            Some(up),
                            Some(dn),
                            None, None, None, None, None, None, None, None, None,
                            [0, 0], [0, 0], 0, None,
                        )
                    }
                    FfnKind::Moe { expert_ff } => {
                        let ff_s = expert_ff / parts;
                        let up_sh = upload_dense_rows(&mut gpu, &tensors.tensor(&pfx("ffn_up_shexp.weight"))?, &pfx("ffn_up_shexp.weight"), part * ff_s, ff_s)?;
                        let dn_sh = upload_dense_cols(&mut gpu, &tensors.tensor(&pfx("ffn_down_shexp.weight"))?, &pfx("ffn_down_shexp.weight"), part * ff_s, ff_s)?;
                        let gate_inp_t = tensors.tensor(&pfx("ffn_gate_inp.weight"))?;
                        let gate_inp = if parts == 2 && hp.experts % 2 == 0 && gate_inp_t.kind == 0 && !hp.router_bias_on_logits {
                            let share = hp.experts / 2;
                            upload_dense_rows(&mut gpu, &gate_inp_t, &pfx("ffn_gate_inp.weight"), part * share, share)?
                        } else {
                            upload_dense_whole(&mut gpu, &gate_inp_t, &pfx("ffn_gate_inp.weight"))?
                        };
                        let lat_dn = upload_dense_whole(&mut gpu, &tensors.tensor(&pfx("ffn_latent_down.weight"))?, &pfx("ffn_latent_down.weight"))?;
                        let lat_up = upload_dense_whole(&mut gpu, &tensors.tensor(&pfx("ffn_latent_up.weight"))?, &pfx("ffn_latent_up.weight"))?;
                        let (kinds, offsets, slot_bytes) = exp_meta[&l];
                        let res_table = None;
                        (
                            Some(load_f32(&mut gpu, "hc_ffn_read.weight")?),
                            Some(load_f32(&mut gpu, "hc_ffn_write.weight")?),
                            Some(load_f32(&mut gpu, "hc_ffn_mix.weight")?),
                            Some(load_f32(&mut gpu, "ffn_norm.weight")?),
                            None,
                            None,
                            Some(load_f32(&mut gpu, "hc_moe_read.weight")?),
                            Some(load_f32(&mut gpu, "ffn_pre_exp_norm.weight")?),
                            Some(gate_inp),
                            Some(load_f32(&mut gpu, "exp_probs_b.bias")?),
                            Some(lat_dn),
                            Some(load_f32(&mut gpu, "ffn_routed_norm.weight")?),
                            Some(lat_up),
                            Some(up_sh),
                            Some(dn_sh),
                            kinds,
                            offsets,
                            slot_bytes,
                            res_table,
                        )
                    }
                };

                layers_map.insert(l, LayerWeights {
                    hc_attn_read, hc_attn_write, hc_attn_mix, attn_norm,
                    attn_q, attn_k, attn_v, attn_output,
                    attn_gate, ssm_conv1d, ssm_alpha, ssm_beta, ssm_ab, ssm_a, ssm_dt_bias, ssm_norm,
                    idx_q_norm, idx_q_norm_b, idx_k_norm, idx_k_norm_b, idx_attn_q_b, idx_attn_k, idx_proj,
                    hc_ffn_read, hc_ffn_write, hc_ffn_mix, ffn_norm,
                    ffn_up, ffn_down,
                    hc_moe_read, ffn_pre_exp_norm, ffn_gate_inp, exp_probs_b,
                    ffn_latent_down, ffn_routed_norm, ffn_latent_up, ffn_up_shexp, ffn_down_shexp,
                    expert_kinds, expert_offsets, expert_slot_bytes, resident_table,
                });
            }

            let (hc_head_read, output_norm, output) = if has_head {
                let hr = upload_f32_tensor(&mut gpu, &tensors.tensor("hc_head_read.weight")?, "hc_head_read.weight")?;
                let on = upload_f32_tensor(&mut gpu, &tensors.tensor("output_norm.weight")?, "output_norm.weight")?;
                let out = upload_dense_rows(&mut gpu, &tensors.tensor("output.weight")?, "output.weight", vocab_first, vocab_rows)?;
                (Some(hr), Some(on), Some(out))
            } else {
                (None, None, None)
            };

            gpu.charge(ledger::WEIGHTS);
            let b = settings.batch;
            let w = hp.width;
            let idx_score_rows = idx_score_rows_for(settings.context, b);
            let moe_routes_cap = (b * hp.experts_used).max(DECODE_ROWS * hp.experts_used);
            let floats = |gpu: &mut Backend, n: usize| gpu.buffer((n.max(1) * 4) as u64);
            let work = Work {
                streams: floats(&mut gpu, b * 3 * w)?,
                embed_in: floats(&mut gpu, b * w)?,
                attn_in: floats(&mut gpu, b * w)?,
                shortcut: floats(&mut gpu, b * w)?,
                ffn_in: floats(&mut gpu, b * w)?,
                sub_out: floats(&mut gpu, b * w)?,
                sub_part: floats(&mut gpu, b * w)?,
                gdp_qkv: floats(&mut gpu, b * channels_share)?,
                gdp_gate: floats(&mut gpu, b * h_share * hp.ssm_value_dim)?,
                gdp_alpha: floats(&mut gpu, b * h_share)?,
                gdp_beta: floats(&mut gpu, b * hp.ssm_householder * h_share)?,
                gdp_ab: floats(&mut gpu, DECODE_ROWS * (1 + hp.ssm_householder) * h_share)?,
                gdp_out: floats(&mut gpu, b * h_share * hp.ssm_value_dim)?,
                gdp_scratch: gpu.buffer(Backend::nemo_gdp_scratch_bytes(h_share as u64, b as u64).max(64))?,
                mqa_q: floats(&mut gpu, b * q_share * hp.head_dim)?,
                mqa_k: floats(&mut gpu, b * hp.head_dim)?,
                mqa_v: floats(&mut gpu, b * hp.head_dim)?,
                mqa_out: floats(&mut gpu, b * q_share * hp.head_dim)?,
                mqa_scratch: floats(&mut gpu, DECODE_ROWS * q_share * 16 * (hp.head_dim + 2))?,
                idx_k: floats(&mut gpu, b * hp.index_dim)?,
                idx_q_in: floats(&mut gpu, b * w)?,
                idx_q: floats(&mut gpu, b * hp.index_heads * hp.index_dim)?,
                idx_w: floats(&mut gpu, b * hp.index_heads)?,
                idx_scores: floats(&mut gpu, idx_score_rows * settings.context)?,
                idx_selected: floats(&mut gpu, b * hp.index_top_k)?,
                idx_dummy: gpu.buffer(64)?,
                positions: floats(&mut gpu, b)?,
                visible: floats(&mut gpu, b)?,
                ffn_hidden: floats(&mut gpu, b * max_ff_share)?,
                shared_out: floats(&mut gpu, b * w)?,
                router_logits: floats(&mut gpu, b * hp.experts)?,
                route_ids: floats(&mut gpu, b * hp.experts_used)?,
                route_weights: floats(&mut gpu, b * hp.experts_used)?,
                latent: floats(&mut gpu, b * hp.latent_size)?,
                routed_part: floats(&mut gpu, b * hp.latent_size)?,
                routed_sum: floats(&mut gpu, b * hp.latent_size)?,
                routed_normed: floats(&mut gpu, b * hp.latent_size)?,
                routed_up: floats(&mut gpu, b * w)?,
                moe_ar_part: floats(&mut gpu, b * (w + hp.latent_size))?,
                moe_ar_sum: floats(&mut gpu, b * (w + hp.latent_size))?,
                moe_product: floats(&mut gpu, moe_routes_cap * expert_ff_share)?,
                moe_tables: gpu.buffer((hp.experts * 24 + (moe_routes_cap / 64 + 2) * 8 + 64).max(4096) as u64)?,
                moe_gtok: floats(&mut gpu, moe_routes_cap * 2)?,
                moe_gw: floats(&mut gpu, moe_routes_cap)?,
                head_in: floats(&mut gpu, b * w)?,
                logits: floats(&mut gpu, DECODE_ROWS * vocab_rows.max(1))?,
                topk_scratch: gpu.buffer((DECODE_ROWS * (1024 + 64) * 8) as u64)?,
                topk_out: gpu.buffer(((DECODE_ROWS * (64 * 2 + 1) + 1) * 4) as u64)?,
                scratch: gpu.buffer(settings.scratch_bytes)?,
            };

            // Allocate expert store AFTER all dense weights, states, head, and work buffers so
            // streaming slots use the exact remaining VRAM headroom without risking mid-load OOM.
            gpu.charge(ledger::WORK);
            let mut experts_store = if let Some(layout) = exp_layout {
                let store = if settings.resident_experts {
                    DeviceExperts::resident(&mut gpu, layout, reader.clone(), hp.experts)?
                } else {
                    let (used, total_budget) = gpu.memory()?;
                    let avail = total_budget
                        .saturating_sub(used)
                        .saturating_sub(256 << 20)
                        .saturating_sub(settings.mtp_reserve_bytes);
                    let max_fit = (avail / layout.slot_bytes().max(1)) as usize;
                    let slots = if settings.expert_slots > 0 {
                        settings.expert_slots.min(max_fit)
                    } else {
                        max_fit
                    };
                    if slots < 16 {
                        return Err(format!(
                            "NemoChonk needs at least {} MiB free VRAM for expert slots (got {} MiB after dense/KV/work)",
                            (layout.slot_bytes() * 16) >> 20,
                            avail >> 20
                        ));
                    }
                    DeviceExperts::new(&mut gpu, layout, reader.clone(), slots, settings.host_expert_bytes)?
                };
                Some(store)
            } else {
                None
            };

            if settings.resident_experts {
                if let Some(store) = experts_store.as_mut() {
                    let all_ids: Vec<usize> = (0..hp.experts).collect();
                    let moe_layers_list: Vec<usize> = settings
                        .layers
                        .clone()
                        .filter(|&l| matches!(hp.layers[l].ffn, FfnKind::Moe { .. }))
                        .collect();
                    let total_moe = moe_layers_list.len() as u64;
                    for (mi, l) in moe_layers_list.into_iter().enumerate() {
                        if part == 0 {
                            progress("experts", mi as u64, total_moe);
                        }
                        for chunk in all_ids.chunks(64) {
                            let _ = store.acquire(&mut gpu, l, chunk)?;
                            store.release(&mut gpu)?;
                        }
                        let (bases, sb) = store
                            .resident_bases(l, &all_ids)
                            .ok_or_else(|| format!("resident expert table missing experts in layer {l}"))?;
                        let tbl = gpu.buffer((hp.experts * 8) as u64)?;
                        gpu.expert_table(&tbl, &bases, sb)?;
                        layers_map.get_mut(&l).unwrap().resident_table = Some(tbl);
                    }
                }
            }

            gpu.charge(ledger::EXPERTS);
            shards.push(Shard {
                gpu,
                h_share,
                q_share,
                channels_share,
                expert_ff_share,
                vocab_first,
                vocab_rows,
                layers: layers_map,
                hc_head_read,
                output_norm,
                output,
                gdp: gdp_map,
                gdp_backup: BTreeMap::new(),
                gdp_restore_tables: Vec::new(),
                mqa: mqa_map,
                slot_gdp: Vec::new(),
                slot_gdp_backup: Vec::new(),
                slot_gdp_restore_tables: Vec::new(),
                slot_gdp_pre_backup: Vec::new(),
                slot_gdp_pre_save_tables: Vec::new(),
                slot_gdp_pre_restore_tables: Vec::new(),
                slot_mqa: Vec::new(),
                combined_mqa: None,
                experts: experts_store,
                resident_experts: settings.resident_experts,
                idx_score_rows,
                work,
                topk_host: vec![0u32; DECODE_ROWS * (64 * 2 + 1) + 1],
            });
        }
        progress("weights", total_layers, total_layers);

        // Link two TP shards for zero-host-event P2P all-reduce and PartLink streaming on decode/verify.
        let link_cap = (DECODE_ROWS * (hp.width + hp.latent_size)) as u64;
        let linked = if let [first, second] = &mut shards[..] {
            Backend::link_sums(&mut first.gpu, &mut second.gpu, link_cap).is_ok()
        } else {
            false
        };
        let part_linked = if let [first, second] = &mut shards[..] {
            Backend::link_parts(&mut first.gpu, &mut second.gpu, link_cap).is_ok()
        } else {
            false
        };

        let context = settings.context;
        Ok(Engine {
            hp,
            settings,
            tensors,
            shards,
            linked,
            part_linked,
            part_dirty: false,
            last_used_part: false,
            last_verify_rows: 1,
            graph_dense_warm: false,
            graph_sparse_warm: false,
            graph_sparse_bucket: None,
            verify_dense_warm: [false; DECODE_ROWS + 1],
            verify_sparse_warm: [false; DECODE_ROWS + 1],
            verify_sparse_bucket: [None; DECODE_ROWS + 1],
            lineage: NEXT_LINEAGE.fetch_add(1, Ordering::Relaxed),
            position: 0,
            history: Vec::new(),
            mtp: None,
            images: Vec::new(),
            last_verify_base: None,
            last_verify_tokens: Vec::new(),
            last_batch_rows: 0,
            batch_rewinds: Vec::new(),
            e2_graphs: E2GraphCache::default(),
            inject_void_passes: 0,
            inject_e2_graph_miss: false,
            draft_calls: 0,
            draft_accepted: Vec::new(),
            draft_seconds: 0.0,
            slot_layout: SlotLayout::Single,
            total_slots: 1,
            slot_rows: context,
            active_slot: 0,
            combined_single: false,
            slots: Vec::new(),
            combined_graph_dense_warm: false,
            combined_graph_sparse_warm: false,
            combined_graph_sparse_bucket: None,
            combined_verify_dense_warm: [false; DECODE_ROWS + 1],
            combined_verify_sparse_warm: [false; DECODE_ROWS + 1],
            combined_verify_sparse_bucket: [None; DECODE_ROWS + 1],
        })
    }

    pub fn hparams(&self) -> &Hparams {
        &self.hp
    }

    pub fn lineage(&self) -> u64 {
        self.lineage
    }

    pub fn history(&self) -> &[u32] {
        &self.history
    }

    pub fn position(&self) -> usize {
        self.position
    }

    /// Maximum sequence length usable by the currently active S1 slot (`slot_rows` in `FixedSplit`,
    /// or full `settings.context` in `Single` / `IndependentFull` / `combined_single`).
    pub fn active_context_limit(&self) -> usize {
        if self.slot_layout == SlotLayout::FixedSplit && !self.combined_single {
            self.slot_rows
        } else {
            self.settings.context
        }
    }

    pub fn total_slots(&self) -> usize {
        self.total_slots
    }

    pub fn slot_layout(&self) -> SlotLayout {
        self.slot_layout
    }

    pub fn slot_context(&self) -> usize {
        self.slot_rows
    }

    fn need_pre_backup(&self) -> bool {
        self.shards.len() >= 2 && self.part_linked
    }

    /// Per-GPU VRAM bytes required by one slot's pre-pass GDP save/restore state on TP PartLink.
    fn pre_backup_slot_vram_bytes(&self) -> u64 {
        let Some(shard) = self.shards.first() else {
            return 0;
        };
        let gdp_bytes: u64 = shard.gdp.values().map(|g| g.state.bytes + g.conv_history.bytes).sum();
        pre_backup_vram_formula(
            self.need_pre_backup(),
            !shard.gdp_backup.is_empty(),
            shard.gdp.len(),
            gdp_bytes,
        )
    }

    /// Per-GPU VRAM bytes needed for slot 0's pre-pass GDP backup when entering multi-slot mode
    /// on TP PartLink (non-zero when MTP is absent: ~20 MiB/GPU for 1 GDP backup + tables).
    pub fn slot0_pre_backup_vram_bytes(&self) -> u64 {
        self.pre_backup_slot_vram_bytes()
    }

    /// Per-GPU VRAM bytes required by one additional full S1 slot (`IndependentFull`:
    /// MQA KV + idx_k + GDP states + GDP verify backups/tables + pre-pass backup + MTP slot + 128 MiB Graph margin).
    pub fn one_slot_vram_bytes(&self) -> u64 {
        let Some(shard) = self.shards.first() else {
            return 0;
        };
        let mqa: u64 = shard
            .mqa
            .values()
            .map(|m| m.k_cache.bytes() + m.v_cache.bytes() + m.idx_k_cache.bytes())
            .sum();
        let gdp: u64 = shard.gdp.values().map(|g| g.state.bytes + g.conv_history.bytes).sum();
        let backup: u64 = shard
            .gdp_backup
            .values()
            .flat_map(|v| v.iter())
            .map(|(st, cv)| st.bytes + cv.bytes)
            .sum();
        let tables: u64 = shard.gdp_restore_tables.iter().map(|b| b.bytes).sum();
        let mtp = self.mtp.as_ref().map_or(0, MtpDrafter::one_slot_vram_bytes);
        mqa.saturating_add(gdp)
            .saturating_add(backup)
            .saturating_add(tables)
            .saturating_add(self.pre_backup_slot_vram_bytes())
            .saturating_add(mtp)
            .saturating_add(128 << 20)
    }

    /// Per-GPU VRAM bytes required by one additional `FixedSplit` S1 slot (shares MQA KV via
    /// sub-slices, allocates GDP states + GDP backups/tables + pre-pass backup + MTP buffers + 128 MiB Graph margin).
    pub fn fixed_split_extra_vram_bytes(&self) -> u64 {
        let Some(shard) = self.shards.first() else {
            return 0;
        };
        let gdp: u64 = shard.gdp.values().map(|g| g.state.bytes + g.conv_history.bytes).sum();
        let backup: u64 = shard
            .gdp_backup
            .values()
            .flat_map(|v| v.iter())
            .map(|(st, cv)| st.bytes + cv.bytes)
            .sum();
        let tables: u64 = shard.gdp_restore_tables.iter().map(|b| b.bytes).sum();
        let mtp = self.mtp.as_ref().map_or(0, MtpDrafter::fixed_split_extra_vram_bytes);
        gdp.saturating_add(backup)
            .saturating_add(tables)
            .saturating_add(self.pre_backup_slot_vram_bytes())
            .saturating_add(mtp)
            .saturating_add(128 << 20)
    }

    /// Configure multi-slot S1 VRAM state after `N=1` weights, experts, and MTP are all placed.
    /// Rolls back all newly allocated buffers on error so `Single` remains completely untouched.
    pub fn configure_slots(&mut self, total_slots: usize, layout: SlotLayout, slot_rows: usize) -> Result<()> {
        if total_slots <= 1 || layout == SlotLayout::Single {
            return Ok(());
        }
        if self.total_slots > 1 {
            return Err("NemoChonk S1 slots are already configured".into());
        }
        if !self.settings.resident_experts || self.settings.host_kv {
            return Err("NemoChonk S1 multi-slot requires full-VRAM resident experts and VRAM KV".into());
        }
        if layout == SlotLayout::FixedSplit
            && (slot_rows == 0 || slot_rows.saturating_mul(total_slots) > self.settings.context)
        {
            return Err(format!(
                "invalid NemoChonk FixedSplit geometry: {total_slots} x {slot_rows} > context {}",
                self.settings.context
            ));
        }

        let kv_row_b = (self.hp.head_dim * 2) as u64;
        let ik_row_b = (self.hp.index_dim * 2) as u64;
        let backup_slots = DECODE_ROWS - 1;
        let need_pre_backup = self.need_pre_backup();
        let mut newly_alloc: Vec<Vec<Buffer>> = vec![Vec::new(); self.shards.len()];
        let mut built_gdp: Vec<Vec<BTreeMap<usize, GdpState>>> = Vec::with_capacity(self.shards.len());
        let mut built_bk: Vec<Vec<BTreeMap<usize, Vec<(Buffer, Buffer)>>>> = Vec::with_capacity(self.shards.len());
        let mut built_tbl: Vec<Vec<Vec<Buffer>>> = Vec::with_capacity(self.shards.len());
        let mut built_pre_bk: Vec<Vec<BTreeMap<usize, (Buffer, Buffer)>>> = Vec::with_capacity(self.shards.len());
        let mut built_pre_save: Vec<Vec<Buffer>> = Vec::with_capacity(self.shards.len());
        let mut built_pre_restore: Vec<Vec<Buffer>> = Vec::with_capacity(self.shards.len());
        let mut built_mqa: Vec<Vec<BTreeMap<usize, MqaState>>> = Vec::with_capacity(self.shards.len());
        let mut built_comb: Vec<Option<BTreeMap<usize, MqaState>>> = Vec::with_capacity(self.shards.len());

        let build_res: Result<()> = (|| {
            for (shard, tracked) in self.shards.iter_mut().zip(&mut newly_alloc) {
                let has_backups = !shard.gdp_backup.is_empty();
                let mut per_gdp = Vec::with_capacity(total_slots);
                let mut per_bk = Vec::with_capacity(total_slots);
                let mut per_tbl = Vec::with_capacity(total_slots);
                per_gdp.push(shard.gdp.clone());
                per_bk.push(shard.gdp_backup.clone());
                per_tbl.push(shard.gdp_restore_tables.clone());

                for _ in 1..total_slots {
                    let mut gdp_map = BTreeMap::new();
                    for (&l, base_g) in &shard.gdp {
                        let st = shard.gpu.buffer(base_g.state.bytes)?;
                        tracked.push(st);
                        let cv = shard.gpu.buffer(base_g.conv_history.bytes)?;
                        tracked.push(cv);
                        gdp_map.insert(l, GdpState { state: st, conv_history: cv });
                    }
                    let (bk_map, tbls) = if has_backups {
                        let mut backups = BTreeMap::new();
                        for (&l, gdp) in &gdp_map {
                            let mut bslots = Vec::with_capacity(backup_slots);
                            for _ in 0..backup_slots {
                                let st = shard.gpu.buffer(gdp.state.bytes)?;
                                tracked.push(st);
                                let cv = shard.gpu.buffer(gdp.conv_history.bytes)?;
                                tracked.push(cv);
                                bslots.push((st, cv));
                            }
                            backups.insert(l, bslots);
                        }
                        let mut restore_tables = Vec::with_capacity(backup_slots);
                        for bslot in 0..backup_slots {
                            let tbl = build_gdp_copy_table(
                                &mut shard.gpu,
                                &gdp_map,
                                |l| backups[&l][bslot],
                                false,
                            )?;
                            tracked.push(tbl);
                            restore_tables.push(tbl);
                        }
                        (backups, restore_tables)
                    } else {
                        (BTreeMap::new(), Vec::new())
                    };
                    per_gdp.push(gdp_map);
                    per_bk.push(bk_map);
                    per_tbl.push(tbls);
                }

                let mut per_pre_bk = Vec::new();
                let mut per_pre_save = Vec::new();
                let mut per_pre_restore = Vec::new();
                if need_pre_backup {
                    if has_backups {
                        per_pre_save.reserve(total_slots);
                        per_pre_restore.reserve(total_slots);
                        for s in 0..total_slots {
                            let save_tbl = build_gdp_copy_table(
                                &mut shard.gpu,
                                &per_gdp[s],
                                |l| per_bk[s][&l][PRE_BACKUP_IDX],
                                true,
                            )?;
                            tracked.push(save_tbl);
                            per_pre_save.push(save_tbl);
                            per_pre_restore.push(per_tbl[s][PRE_BACKUP_IDX]);
                        }
                    } else {
                        per_pre_bk.reserve(total_slots);
                        per_pre_save.reserve(total_slots);
                        per_pre_restore.reserve(total_slots);
                        for s in 0..total_slots {
                            let mut pre_bk_map = BTreeMap::new();
                            for (&l, gdp) in &per_gdp[s] {
                                let st = shard.gpu.buffer(gdp.state.bytes)?;
                                tracked.push(st);
                                let cv = shard.gpu.buffer(gdp.conv_history.bytes)?;
                                tracked.push(cv);
                                pre_bk_map.insert(l, (st, cv));
                            }
                            let save_tbl = build_gdp_copy_table(
                                &mut shard.gpu,
                                &per_gdp[s],
                                |l| pre_bk_map[&l],
                                true,
                            )?;
                            tracked.push(save_tbl);
                            let restore_tbl = build_gdp_copy_table(
                                &mut shard.gpu,
                                &per_gdp[s],
                                |l| pre_bk_map[&l],
                                false,
                            )?;
                            tracked.push(restore_tbl);
                            per_pre_bk.push(pre_bk_map);
                            per_pre_save.push(save_tbl);
                            per_pre_restore.push(restore_tbl);
                        }
                    }
                }

                let mut per_mqa = Vec::with_capacity(total_slots);
                match layout {
                    SlotLayout::IndependentFull => {
                        per_mqa.push(shard.mqa.clone());
                        for _ in 1..total_slots {
                            let ord = shard.gpu.ordinal;
                            let mut mqa_map = BTreeMap::new();
                            for (&l, base_m) in &shard.mqa {
                                let k = KvStorage::alloc(&mut shard.gpu, ord, base_m.k_cache.bytes(), false)?;
                                tracked.push(k.buffer());
                                let v = KvStorage::alloc(&mut shard.gpu, ord, base_m.v_cache.bytes(), false)?;
                                tracked.push(v.buffer());
                                let ik = KvStorage::alloc(&mut shard.gpu, ord, base_m.idx_k_cache.bytes(), false)?;
                                tracked.push(ik.buffer());
                                mqa_map.insert(l, MqaState { k_cache: k, v_cache: v, idx_k_cache: ik });
                            }
                            per_mqa.push(mqa_map);
                        }
                        built_comb.push(None);
                    }
                    SlotLayout::FixedSplit => {
                        let base_mqa = shard.mqa.clone();
                        let kv_slice = (slot_rows as u64) * kv_row_b;
                        let ik_slice = (slot_rows as u64) * ik_row_b;
                        for s in 0..total_slots {
                            let mut mqa_map = BTreeMap::new();
                            for (&l, base_m) in &base_mqa {
                                mqa_map.insert(
                                    l,
                                    MqaState {
                                        k_cache: base_m.k_cache.slice((s as u64) * kv_slice, kv_slice),
                                        v_cache: base_m.v_cache.slice((s as u64) * kv_slice, kv_slice),
                                        idx_k_cache: base_m.idx_k_cache.slice((s as u64) * ik_slice, ik_slice),
                                    },
                                );
                            }
                            per_mqa.push(mqa_map);
                        }
                        built_comb.push(Some(base_mqa));
                    }
                    _ => return Err(format!("unsupported NemoChonk slot layout {:?}", layout)),
                }

                built_gdp.push(per_gdp);
                built_bk.push(per_bk);
                built_tbl.push(per_tbl);
                built_pre_bk.push(per_pre_bk);
                built_pre_save.push(per_pre_save);
                built_pre_restore.push(per_pre_restore);
                built_mqa.push(per_mqa);
            }
            if let Some(mtp) = self.mtp.as_mut() {
                mtp.configure_slots(&mut self.shards, &self.hp, total_slots, layout, slot_rows)?;
            }
            Ok(())
        })();

        if let Err(err) = build_res {
            for (shard, bufs) in self.shards.iter_mut().zip(newly_alloc) {
                for buf in bufs {
                    let _ = shard.gpu.release_buffer(buf);
                }
            }
            return Err(err);
        }

        for (i, shard) in self.shards.iter_mut().enumerate() {
            shard.gdp = built_gdp[i][0].clone();
            shard.gdp_backup = built_bk[i][0].clone();
            shard.gdp_restore_tables = built_tbl[i][0].clone();
            shard.mqa = built_mqa[i][0].clone();
            shard.slot_gdp = std::mem::take(&mut built_gdp[i]);
            shard.slot_gdp_backup = std::mem::take(&mut built_bk[i]);
            shard.slot_gdp_restore_tables = std::mem::take(&mut built_tbl[i]);
            shard.slot_gdp_pre_backup = std::mem::take(&mut built_pre_bk[i]);
            shard.slot_gdp_pre_save_tables = std::mem::take(&mut built_pre_save[i]);
            shard.slot_gdp_pre_restore_tables = std::mem::take(&mut built_pre_restore[i]);
            shard.slot_mqa = std::mem::take(&mut built_mqa[i]);
            shard.combined_mqa = built_comb[i].take();
        }
        self.charge(ledger::STATE);
        self.slot_layout = layout;
        self.total_slots = total_slots;
        self.slot_rows = if layout == SlotLayout::FixedSplit {
            slot_rows
        } else {
            self.settings.context
        };
        self.active_slot = 0;
        self.combined_single = false;
        self.slots = (0..total_slots).map(|_| SlotState::new_empty()).collect();
        Ok(())
    }

    fn save_active_slot(&mut self) {
        if let Some(st) = self.slots.get_mut(self.active_slot) {
            st.lineage = self.lineage;
            st.position = self.position;
            std::mem::swap(&mut st.history, &mut self.history);
            std::mem::swap(&mut st.images, &mut self.images);
            st.graph_dense_warm = self.graph_dense_warm;
            st.graph_sparse_warm = self.graph_sparse_warm;
            st.graph_sparse_bucket = self.graph_sparse_bucket;
            st.verify_dense_warm = self.verify_dense_warm;
            st.verify_sparse_warm = self.verify_sparse_warm;
            st.verify_sparse_bucket = self.verify_sparse_bucket;
        }
    }

    fn load_active_slot(&mut self) {
        if let Some(st) = self.slots.get_mut(self.active_slot) {
            self.lineage = st.lineage;
            self.position = st.position;
            std::mem::swap(&mut self.history, &mut st.history);
            std::mem::swap(&mut self.images, &mut st.images);
            self.graph_dense_warm = st.graph_dense_warm;
            self.graph_sparse_warm = st.graph_sparse_warm;
            self.graph_sparse_bucket = st.graph_sparse_bucket;
            self.verify_dense_warm = st.verify_dense_warm;
            self.verify_sparse_warm = st.verify_sparse_warm;
            self.verify_sparse_bucket = st.verify_sparse_bucket;
        }
        for shard in &mut self.shards {
            if let Some(g) = shard.slot_gdp.get(self.active_slot) {
                shard.gdp = g.clone();
            }
            if let Some(b) = shard.slot_gdp_backup.get(self.active_slot) {
                shard.gdp_backup = b.clone();
            }
            if let Some(t) = shard.slot_gdp_restore_tables.get(self.active_slot) {
                shard.gdp_restore_tables = t.clone();
            }
            if let Some(m) = shard.slot_mqa.get(self.active_slot) {
                shard.mqa = m.clone();
            }
        }
    }

    /// Switch active S1 slot in O(1) (each slot owns its own MTP `pending_h_buf`, so deferred
    /// `pending_ingest` stays intact without flushing). No-op when `total_slots == 1` or `slot == active_slot`.
    pub fn select_slot(&mut self, slot: usize) -> Result<()> {
        if self.total_slots <= 1 || slot == self.active_slot {
            return Ok(());
        }
        if slot >= self.total_slots {
            return Err(format!("NemoChonk slot {slot} out of range (total {})", self.total_slots));
        }
        if self.combined_single {
            return Err("cannot switch NemoChonk S1 slot while in combined-single mode".into());
        }
        self.last_verify_base = None;
        self.last_verify_tokens.clear();
        self.last_batch_rows = 0;
        self.batch_rewinds.clear();
        self.save_active_slot();
        self.active_slot = slot;
        self.load_active_slot();
        if let Some(mtp) = self.mtp.as_mut() {
            mtp.select_slot(slot);
        }
        Ok(())
    }

    /// Reset only S1 slot `slot` without disturbing any other live or kept slot.
    pub fn reset_slot(&mut self, slot: usize) {
        if self.total_slots <= 1 {
            self.reset();
            return;
        }
        if slot >= self.total_slots {
            return;
        }
        self.batch_rewinds.retain(|r| r.slot != slot);
        if slot == self.active_slot {
            self.reset();
            return;
        }
        if let Some(st) = self.slots.get_mut(slot) {
            st.lineage = NEXT_LINEAGE.fetch_add(1, Ordering::Relaxed);
            st.position = 0;
            st.history.clear();
            st.images.clear();
        }
        for shard in &mut self.shards {
            if let Some(gdp_map) = shard.slot_gdp.get(slot) {
                for gdp in gdp_map.values() {
                    let _ = shard.gpu.zero(&gdp.state);
                    let _ = shard.gpu.zero(&gdp.conv_history);
                }
            }
            if let Some(mqa_map) = shard.slot_mqa.get(slot) {
                for mqa in mqa_map.values() {
                    let _ = mqa.k_cache.zero(&mut shard.gpu);
                    let _ = mqa.v_cache.zero(&mut shard.gpu);
                    let _ = mqa.idx_k_cache.zero(&mut shard.gpu);
                }
            }
        }
        if let Some(mtp) = self.mtp.as_mut() {
            mtp.reset_slot(&mut self.shards, slot);
        }
    }

    /// Toggle temporary full-context combined-single mode on `FixedSplit` layouts (Design §3.3 (B)):
    /// resets all slots and bumps every slot's `lineage` so `same_lineage_rewind` never skips copies
    /// across split/combine transitions, and switches to dedicated `combined_mqa` and Graph keys.
    pub fn set_combined_single(&mut self, combined: bool) -> Result<()> {
        if self.slot_layout != SlotLayout::FixedSplit || self.combined_single == combined {
            return Ok(());
        }
        if self.active_slot != 0 {
            self.select_slot(0)?;
        }
        for s in 0..self.total_slots {
            self.reset_slot(s);
        }
        if combined {
            for shard in &mut self.shards {
                if let Some(cmqa) = &shard.combined_mqa {
                    shard.mqa = cmqa.clone();
                }
            }
        } else {
            for shard in &mut self.shards {
                shard.mqa = shard.slot_mqa[0].clone();
            }
        }
        self.combined_single = combined;
        self.e2_graphs.clear();
        self.last_batch_rows = 0;
        self.batch_rewinds.clear();
        self.lineage = NEXT_LINEAGE.fetch_add(1, Ordering::Relaxed);
        if let Some(mtp) = self.mtp.as_mut() {
            mtp.set_combined_single(&mut self.shards, combined);
        }
        Ok(())
    }

    fn graph_slot_tag(&self) -> u64 {
        if self.combined_single {
            COMBINED_GRAPH_TAG
        } else {
            self.active_slot as u64
        }
    }

    pub fn batch_size(&self) -> usize {
        self.settings.batch
    }

    pub fn gpus(&self) -> impl Iterator<Item = &Backend> {
        self.shards.iter().map(|s| &s.gpu)
    }

    pub fn check_device_health(&mut self) -> Result<()> {
        self.shards.iter_mut().try_for_each(|s| s.gpu.check_health())
    }

    /// Borrow GPU 0 together with its idle prefill workspace buffers for zero-permanent-VRAM vision encoding.
    pub fn gpu0_and_vision_scratch(&mut self) -> (&mut Backend, crate::nemo_vision::VisionScratch) {
        let s = &mut self.shards[0];
        let scratch = crate::nemo_vision::VisionScratch {
            scratch: Some(s.work.scratch),
            streams: Some(s.work.streams),
            embed_in: Some(s.work.embed_in),
            attn_in: Some(s.work.attn_in),
            shortcut: Some(s.work.shortcut),
            ffn_in: Some(s.work.ffn_in),
            sub_out: Some(s.work.sub_out),
            sub_part: Some(s.work.sub_part),
            mqa_q: Some(s.work.mqa_q),
        };
        (&mut s.gpu, scratch)
    }

    /// Set encoded image spans `(start_pos, flat_rows)` to splice into token embeddings during prefill.
    pub fn set_images(&mut self, spans: Vec<(usize, Arc<Vec<f32>>)>) {
        self.images = spans;
    }

    pub fn reset(&mut self) {
        self.lineage = NEXT_LINEAGE.fetch_add(1, Ordering::Relaxed);
        self.position = 0;
        self.history.clear();
        self.images.clear();
        self.last_verify_base = None;
        self.last_verify_tokens.clear();
        // Do NOT clear `last_batch_rows` here: if the active slot fails mid-round and is reset,
        // sibling slots in the same E2 batch round may still read their FullLogits slice!
        self.batch_rewinds.retain(|r| r.slot != self.active_slot);
        for shard in &mut self.shards {
            for gdp in shard.gdp.values() {
                let _ = shard.gpu.zero(&gdp.state);
                let _ = shard.gpu.zero(&gdp.conv_history);
            }
            for mqa in shard.mqa.values() {
                let _ = mqa.k_cache.zero(&mut shard.gpu);
                let _ = mqa.v_cache.zero(&mut shard.gpu);
                let _ = mqa.idx_k_cache.zero(&mut shard.gpu);
            }
        }
        if let Some(mtp) = self.mtp.as_mut() {
            mtp.reset(&mut self.shards);
        }
    }

    fn ensure_mtp_backups(&mut self) -> Result<()> {
        if self.shards[0].output.is_none() {
            return Err("NemoChonk MTP requires the trunk engine to hold the output head".into());
        }
        // Allocate the intermediate GDP verify backup slots and single-launch restore tables BEFORE
        // loading MTP so MTP's optional Q4 draft-head headroom check sees exact post-backup VRAM.
        let backup_slots = DECODE_ROWS - 1;
        for shard in &mut self.shards {
            if shard.gdp_backup.is_empty() {
                let mut backups = BTreeMap::new();
                for (&l, gdp) in &shard.gdp {
                    let mut slots = Vec::with_capacity(backup_slots);
                    for _ in 0..backup_slots {
                        let st = shard.gpu.buffer(gdp.state.bytes)?;
                        let cv = shard.gpu.buffer(gdp.conv_history.bytes)?;
                        slots.push((st, cv));
                    }
                    backups.insert(l, slots);
                }
                let mut restore_tables = Vec::with_capacity(backup_slots);
                for slot in 0..backup_slots {
                    let mut ptrs = Vec::with_capacity(shard.gdp.len() * 4);
                    for (&l, gdp) in &shard.gdp {
                        let (b_st, b_cv) = &backups[&l][slot];
                        ptrs.push(gdp.state.base() as u64);
                        ptrs.push(b_st.base() as u64);
                        ptrs.push(gdp.conv_history.base() as u64);
                        ptrs.push(b_cv.base() as u64);
                    }
                    let bytes: &[u8] = unsafe { std::slice::from_raw_parts(ptrs.as_ptr().cast(), ptrs.len() * 8) };
                    restore_tables.push(shard.gpu.upload_bytes(bytes)?);
                }
                shard.gdp_backup = backups;
                shard.gdp_restore_tables = restore_tables;
            }
        }
        Ok(())
    }

    /// Count what each device allocated since the last charge as `part`'s ([`Backend::charge`]).
    fn charge(&mut self, part: &'static str) {
        self.shards.iter_mut().for_each(|shard| shard.gpu.charge(part));
    }

    fn install_mtp(&mut self, drafter: MtpDrafter, host_experts: bool) -> (usize, bool) {
        self.charge(ledger::DRAFTER);
        let max_drafts = drafter.max_drafts;
        let verify_cap = (max_drafts + 1).max(4).min(DECODE_ROWS);
        self.draft_accepted = vec![0; verify_cap];
        self.mtp = Some(drafter);
        (max_drafts, host_experts)
    }

    /// Attach an authenticated pinned NemoChonk MTP GGUF drafter onto these GPU(s). Returns `(max_drafts, host_experts)`.
    pub fn attach_mtp_pinned(
        &mut self,
        pinned: &crate::pinned::Pinned,
        mtp_host_kv: bool,
        host_experts: bool,
        draft_max_override: Option<usize>,
    ) -> Result<(usize, bool)> {
        self.charge(ledger::WORK);
        self.ensure_mtp_backups()?;
        self.charge(ledger::STATE);
        let drafter = MtpDrafter::load_pinned(
            pinned,
            &self.hp,
            &mut self.shards,
            self.settings.context,
            self.settings.batch,
            mtp_host_kv,
            host_experts,
            draft_max_override,
        )?;
        Ok(self.install_mtp(drafter, host_experts))
    }

    /// Attach a companion unpinned local NemoChonk MTP GGUF drafter onto these GPU(s). Returns `(max_drafts, host_experts)`.
    pub fn attach_mtp(
        &mut self,
        path: &Path,
        mtp_host_kv: bool,
        host_experts: bool,
        draft_max_override: Option<usize>,
    ) -> Result<(usize, bool)> {
        self.charge(ledger::WORK);
        self.ensure_mtp_backups()?;
        self.charge(ledger::STATE);
        let drafter = MtpDrafter::load(
            path,
            &self.hp,
            &mut self.shards,
            self.settings.context,
            self.settings.batch,
            mtp_host_kv,
            host_experts,
            draft_max_override,
        )?;
        Ok(self.install_mtp(drafter, host_experts))
    }

    pub fn has_mtp(&self) -> bool {
        self.mtp.is_some()
    }

    pub fn verify_rows(&self) -> usize {
        self.mtp.as_ref().map_or(1, |m| (m.max_drafts + 1).max(4).min(DECODE_ROWS))
    }

    pub fn take_draft_stats(&mut self) -> Option<(usize, Vec<usize>, f64)> {
        self.mtp.as_ref()?;
        let rows = self.verify_rows();
        let calls = std::mem::take(&mut self.draft_calls);
        let accepted = std::mem::replace(&mut self.draft_accepted, vec![0; rows]);
        let seconds = std::mem::take(&mut self.draft_seconds);
        Some((calls, accepted, seconds * 1e3))
    }

    fn decode_embeddings(&self, tokens: &[u32]) -> Result<Vec<f32>> {
        crate::arch::common::decode_embeddings(self.tensors, self.hp.width, tokens)
    }

    /// Decode embeddings for `tokens` starting at sequence position `pos0`, splicing encoded
    /// image spans at matching positions without indexing `token_embd` by synthetic image IDs.
    fn decode_embeddings_at(&self, tokens: &[u32], pos0: usize) -> Result<(Vec<f32>, bool)> {
        crate::arch::common::decode_embeddings_with_images(self.tensors, self.hp.width, &self.images, tokens, pos0)
    }

    fn ensure_part_clean(&mut self) -> Result<()> {
        if self.part_dirty && self.part_linked {
            self.shards[0].gpu.part_reset()?;
            self.part_dirty = false;
        }
        Ok(())
    }

    fn check_part_failed(&mut self) -> Result<()> {
        if self.shards.len() >= 2 && self.last_used_part {
            let mut failed = false;
            for shard in &mut self.shards {
                if shard.gpu.part_failed()? {
                    failed = true;
                }
            }
            if failed {
                self.part_dirty = true;
                return Err(NEMO_VOID_PASS.into());
            }
        }
        Ok(())
    }

    /// Propose up to `max` speculative tokens after `anchor` using the companion MTP layer.
    pub fn draft(&mut self, anchor: u32, max: usize, draw: Option<Draw>) -> Result<Option<Proposal>> {
        if self.mtp.is_none() {
            return Ok(None);
        }
        self.ensure_part_clean()?;
        let t0 = Instant::now();
        let tensors = self.tensors;
        let hp = &self.hp;
        let embed = tensors.tensor("token_embd.weight")?;
        let w = hp.width;
        let rb = row_bytes(embed.kind, w)?;
        let decode_one = |tok: u32| -> Result<Vec<f32>> {
            let start = tok as usize * rb;
            let row_data = embed
                .data
                .get(start..start + rb)
                .ok_or_else(|| format!("token id {tok} out of vocabulary range"))?;
            let mut out = vec![0.0f32; w];
            formats::decode_slice(embed.kind, row_data, &mut out)?;
            Ok(out)
        };
        let ctx = self.active_context_limit();
        let mtp = self.mtp.as_mut().unwrap();
        let res = mtp.draft(
            &mut self.shards,
            self.linked,
            self.part_linked,
            hp,
            ctx,
            anchor,
            max,
            draw,
            self.settings.half_gemm,
            decode_one,
        );
        if res.is_err() && self.part_linked && self.shards.len() >= 2 {
            self.part_dirty = true;
        }
        let proposal = res?;
        self.draft_calls += 1;
        self.draft_seconds += t0.elapsed().as_secs_f64();
        Ok(Some(proposal))
    }

    pub fn drawn_row(&self, slot: usize, into: &mut Vec<f32>) -> Result<()> {
        let mtp = self.mtp.as_ref().ok_or("no NemoChonk MTP drafter attached")?;
        mtp.drawn_row(slot, into)
    }

    /// Execute the speculative verification forward pass (`1..=DECODE_ROWS`) leaving `[n, vocab]`
    /// logits on GPU and saving per-row GDP state backups so `rewind_verify(keep)` restores in O(1).
    fn run_verify_pass(&mut self, tokens: &[u32]) -> Result<usize> {
        let n = tokens.len();
        if n == 0 || n > DECODE_ROWS {
            return Err(format!("NemoChonk verify expects 1..={DECODE_ROWS} tokens, got {n}"));
        }
        let ctx_limit = self.active_context_limit();
        if self.position + n > ctx_limit {
            return Err(format!(
                "NemoChonk verify sequence length {} exceeds context {ctx_limit}",
                self.position + n
            ));
        }
        if self.shards[0].output.is_none() {
            return Err("NemoChonk verify requires the trunk engine to hold the output head".into());
        }
        self.ensure_part_clean()?;
        self.last_used_part = false;
        self.last_batch_rows = 0;
        self.batch_rewinds.clear();

        let pos0 = self.position;
        let positions: Vec<i32> = (0..n).map(|i| (pos0 + i) as i32).collect();
        let visible: Vec<i32> = (0..n).map(|i| (pos0 + i + 1) as i32).collect();
        let decoded = self.decode_embeddings(tokens)?;
        for shard in &mut self.shards {
            shard.gpu.write_buffer(&shard.work.embed_in, 0, &decoded)?;
            shard.gpu.write_buffer(&shard.work.positions, 0, &positions)?;
            shard.gpu.write_buffer(&shard.work.visible, 0, &visible)?;
        }

        let can_graph = self.shards[0].resident_experts && (self.shards.len() == 1 || self.linked || self.part_linked);
        if can_graph {
            let n_kv = pos0 + n;
            let use_indexer = n_kv > self.hp.index_top_k;
            let slot_tag = self.graph_slot_tag() << 40;
            let (key, idx_groups, warm, force_recapture) = if !use_indexer {
                let w = if self.combined_single {
                    self.combined_verify_dense_warm[n]
                } else {
                    self.verify_dense_warm[n]
                };
                (slot_tag | (10u64 + n as u64), n_kv, w, false)
            } else {
                let bucket = n_kv.div_ceil(2048);
                let groups = (bucket * 2048).min(ctx_limit);
                let (w, cur_bucket) = if self.combined_single {
                    (self.combined_verify_sparse_warm[n], self.combined_verify_sparse_bucket[n])
                } else {
                    (self.verify_sparse_warm[n], self.verify_sparse_bucket[n])
                };
                let stale = cur_bucket != Some(bucket);
                (slot_tag | (20u64 + n as u64), groups, w, stale)
            };

            if !warm {
                self.run_verify_body(n, pos0, idx_groups)?;
                if use_indexer {
                    if self.combined_single {
                        self.combined_verify_sparse_warm[n] = true;
                    } else {
                        self.verify_sparse_warm[n] = true;
                    }
                } else if self.combined_single {
                    self.combined_verify_dense_warm[n] = true;
                } else {
                    self.verify_dense_warm[n] = true;
                }
            } else {
                let mut replayed = false;
                if !force_recapture {
                    let mut gpus: Vec<&mut Backend> = self.shards.iter_mut().map(|s| &mut s.gpu).collect();
                    replayed = Backend::graph_run_all(&mut gpus, key)?;
                }
                if !replayed {
                    for shard in &mut self.shards {
                        shard.gpu.graph_begin()?;
                    }
                    let recorded = self.run_verify_body(n, pos0, idx_groups);
                    let keep = recorded.is_ok();
                    for shard in &mut self.shards {
                        shard.gpu.graph_end(key, keep)?;
                    }
                    recorded?;
                    if use_indexer {
                        if self.combined_single {
                            self.combined_verify_sparse_bucket[n] = Some(n_kv.div_ceil(2048));
                        } else {
                            self.verify_sparse_bucket[n] = Some(n_kv.div_ceil(2048));
                        }
                    }
                    let mut gpus: Vec<&mut Backend> = self.shards.iter_mut().map(|s| &mut s.gpu).collect();
                    if !Backend::graph_run_all(&mut gpus, key)? {
                        return Err("recorded NemoChonk verify graph went missing".into());
                    }
                }
                if self.shards.len() >= 2 && self.part_linked {
                    self.last_used_part = true;
                }
            }
        } else {
            self.run_verify_body(n, pos0, pos0 + n)?;
        }

        self.position += n;
        self.history.extend_from_slice(tokens);
        self.last_verify_base = Some(pos0);
        self.last_verify_tokens.clear();
        self.last_verify_tokens.extend_from_slice(tokens);
        self.last_verify_rows = n;
        Ok(n)
    }

    /// Speculative verification forward pass (`1..=DECODE_ROWS`) returning flat `[n, vocab]` logits
    /// and saving per-row GDP state backups so `rewind_verify(keep)` restores the exact state in O(1).
    pub fn forward_verify_flat(&mut self, tokens: &[u32]) -> Result<Vec<f32>> {
        let n = self.run_verify_pass(tokens)?;
        let vocab = self.hp.vocabulary;
        let mut flat = vec![0.0f32; n * vocab];
        if self.shards.len() == 1 {
            let s = &mut self.shards[0];
            s.gpu.read_buffer(&s.work.logits, 0, &mut flat)?;
        } else {
            // Overlap PCIe D2H transfers across all TP shards simultaneously via async read_start/read_finish.
            for shard in &mut self.shards {
                let bytes = (n * shard.vocab_rows * 4) as u64;
                shard.gpu.read_start(&shard.work.logits, 0, bytes)?;
            }
            let mut buf = Vec::new();
            for shard in &mut self.shards {
                buf.resize(n * shard.vocab_rows, 0.0f32);
                shard.gpu.read_finish(&mut buf)?;
                for r in 0..n {
                    let src = &buf[r * shard.vocab_rows..(r + 1) * shard.vocab_rows];
                    let dst_off = r * vocab + shard.vocab_first;
                    flat[dst_off..dst_off + shard.vocab_rows].copy_from_slice(src);
                }
            }
        }
        self.check_part_failed()?;
        Ok(flat)
    }

    fn read_topk_rows(&mut self, n: usize, top_k: usize) -> Result<Vec<Vec<(f32, u32)>>> {
        let check_part = self.shards.len() >= 2 && self.last_used_part;
        let mut views: Vec<crate::arch::common::TopkShard<'_>> = self
            .shards
            .iter_mut()
            .map(|s| crate::arch::common::TopkShard {
                gpu: &mut s.gpu,
                logits: &s.work.logits,
                topk_scratch: &s.work.topk_scratch,
                topk_out: &s.work.topk_out,
                topk_host: &mut s.topk_host,
                vocab_first: s.vocab_first,
                vocab_rows: s.vocab_rows,
            })
            .collect();
        let (rows, part_failed) = crate::arch::common::read_sharded_topk(&mut views, n, top_k, check_part, None)?;
        if part_failed {
            self.part_dirty = true;
            return Err(NEMO_VOID_PASS.into());
        }
        Ok(rows)
    }

    fn read_topk_rows_z(&mut self, n: usize, top_k: usize, temperature: f64) -> Result<(Vec<Vec<(f32, u32)>>, Vec<f64>)> {
        let check_part = self.shards.len() >= 2 && self.last_used_part;
        let mut views: Vec<crate::arch::common::TopkShard<'_>> = self
            .shards
            .iter_mut()
            .map(|s| crate::arch::common::TopkShard {
                gpu: &mut s.gpu,
                logits: &s.work.logits,
                topk_scratch: &s.work.topk_scratch,
                topk_out: &s.work.topk_out,
                topk_host: &mut s.topk_host,
                vocab_first: s.vocab_first,
                vocab_rows: s.vocab_rows,
            })
            .collect();
        let (rows, totals, part_failed) =
            crate::arch::common::read_sharded_topk_z(&mut views, n, top_k, temperature, check_part, None)?;
        if part_failed {
            self.part_dirty = true;
            return Err(NEMO_VOID_PASS.into());
        }
        Ok((rows, totals))
    }

    /// Fast speculative verify returning sorted top-`top_k` `(logit, token_id)` per row computed
    /// on GPU (reading bytes instead of 1-3 MiB of full logits). Full logits remain in VRAM for
    /// [`last_verify_logits`](Self::last_verify_logits) if sampling proof falls back.
    pub fn forward_verify_top(&mut self, tokens: &[u32], top_k: usize) -> Result<Vec<Vec<(f32, u32)>>> {
        if top_k == 0 || top_k > 64 {
            return Err(format!("NemoChonk verify_top expects 1..=64, got {top_k}"));
        }
        let n = self.run_verify_pass(tokens)?;
        self.read_topk_rows(n, top_k)
    }

    /// Fast speculative verify returning sorted top-`top_k` `(logit, token_id)` and exact softmax
    /// partition sum `Z` per row computed on GPU.
    pub fn forward_verify_top_z(
        &mut self,
        tokens: &[u32],
        top_k: usize,
        temperature: f64,
    ) -> Result<(Vec<Vec<(f32, u32)>>, Vec<f64>)> {
        if top_k == 0 || top_k > 64 {
            return Err(format!("NemoChonk verify_top_z expects 1..=64, got {top_k}"));
        }
        if !(temperature.is_finite() && temperature > 0.0) {
            return Err(format!("NemoChonk verify_top_z invalid temperature {temperature}"));
        }
        let n = self.run_verify_pass(tokens)?;
        self.read_topk_rows_z(n, top_k, temperature)
    }

    /// Speculative verification forward pass (`1..=DECODE_ROWS`) returning per-row logits.
    pub fn forward_verify(&mut self, tokens: &[u32]) -> Result<Vec<Vec<f32>>> {
        let vocab = self.hp.vocabulary;
        let flat = self.forward_verify_flat(tokens)?;
        Ok(flat.chunks_exact(vocab).map(<[f32]>::to_vec).collect())
    }

    /// Full `n`-row verify body (repeat_rows + all layers with GDP backup + all-row head) — 100% graph-capturable.
    fn run_verify_body(&mut self, n: usize, pos0: usize, idx_groups: usize) -> Result<()> {
        let w = self.hp.width as u64;
        for shard in &mut self.shards {
            shard.gpu.repeat_rows(shard.work.embed_in.base(), n as u64, 3, w, shard.work.streams.base())?;
        }
        let layer_range = self.settings.layers.clone();
        let last_layer = layer_range.end;
        for l in layer_range.clone() {
            if n >= 64 {
                crate::progress::touch();
            }
            let skip_pre = l > layer_range.start;
            let next_l = (l + 1 < last_layer).then_some(l + 1);
            self.run_layer(l, n, pos0, idx_groups, skip_pre, next_l, true)?;
        }
        self.run_head(n, true)
    }

    /// Test hook: force the next `count` E2 batch passes to report a PartLink void pass after
    /// execution so inline pre-pass GDP restore + retry and exhausted-retry paths can be verified.
    pub fn void_next_passes(&mut self, count: usize) {
        self.inject_void_passes = count;
    }

    /// Test hook: force the next cached E2 graph replay to simulate a partial replay miss (after
    /// mutating GDP state in place) so pre-pass GDP restore + eager fallback can be verified.
    pub fn inject_e2_graph_miss_once(&mut self) {
        self.inject_e2_graph_miss = true;
    }

    /// Whether this engine supports E2 continuous slot batching (shared GEMM/MoE/Head + per-slot GDP/MQA).
    pub fn supports_e2_batch(&self) -> bool {
        self.total_slots > 1
            && !self.combined_single
            && self.shards.iter().all(|s| s.resident_experts)
            && self.shards.first().is_some_and(|s| s.output.is_some())
            && (self.shards.len() == 1 || self.part_linked)
            && crate::arch::common::e2_batch_enabled()
    }

    /// Maximum combined decode/verify rows accepted by [`Engine::forward_batch`].
    pub fn e2_max_total_rows(&self) -> usize {
        if self.supports_e2_batch() {
            DECODE_ROWS.min(self.settings.batch)
        } else {
            0
        }
    }

    fn slot_pos(&self, slot: usize) -> usize {
        if self.total_slots <= 1 || slot == self.active_slot {
            self.position
        } else {
            self.slots[slot].position
        }
    }

    fn save_gdp_pre_state(&mut self, slot: usize) -> Result<()> {
        for shard in &mut self.shards {
            if let (Some(tbl), Some(first_gdp)) = (
                shard.slot_gdp_pre_save_tables.get(slot),
                shard.slot_gdp.get(slot).and_then(|m| m.values().next()),
            ) {
                shard.gpu.nemo_gdp_restore_all(
                    tbl,
                    shard.gdp.len() as u64,
                    first_gdp.state.bytes,
                    first_gdp.conv_history.bytes,
                )?;
            }
        }
        Ok(())
    }

    fn restore_gdp_pre_state(&mut self, slot: usize) -> Result<()> {
        for shard in &mut self.shards {
            if let (Some(tbl), Some(first_gdp)) = (
                shard.slot_gdp_pre_restore_tables.get(slot),
                shard.slot_gdp.get(slot).and_then(|m| m.values().next()),
            ) {
                shard.gpu.nemo_gdp_restore_all(
                    tbl,
                    shard.gdp.len() as u64,
                    first_gdp.state.bytes,
                    first_gdp.conv_history.bytes,
                )?;
            }
        }
        Ok(())
    }

    /// Execute one E2 continuous-batched forward pass across 2+ distinct S1 slots, sharing dense
    /// projections, Shortcut MoE, and output head while keeping per-slot GDP and MQA states isolated.
    pub fn forward_batch(&mut self, inputs: &[BatchSlotInput<'_>]) -> Result<Vec<BatchSlotOutput>> {
        if !self.supports_e2_batch() {
            return Err("NemoChonk E2 batch decode is not supported in this placement".into());
        }
        if inputs.len() < 2 {
            return Err(format!("NemoChonk E2 forward_batch expects >= 2 slots, got {}", inputs.len()));
        }
        let ctx_limit = self.active_context_limit();
        let max_rows = self.e2_max_total_rows();
        let vocab = self.hp.vocabulary;
        let has_mtp = self.mtp.is_some();

        let mut seen_slots = BTreeSet::new();
        let mut total_n = 0usize;
        let mut specs = Vec::with_capacity(inputs.len());
        let mut key_slots = Vec::with_capacity(inputs.len());
        let mut all_tokens = Vec::with_capacity(max_rows);
        let mut positions = Vec::with_capacity(max_rows);
        let mut visible = Vec::with_capacity(max_rows);

        for inp in inputs {
            if inp.slot >= self.total_slots {
                return Err(format!(
                    "NemoChonk E2 batch slot {} out of range (total {})",
                    inp.slot, self.total_slots
                ));
            }
            if !seen_slots.insert(inp.slot) {
                return Err(format!("NemoChonk E2 batch duplicate slot {}", inp.slot));
            }
            let rows = inp.tokens.len();
            if rows == 0 {
                return Err(format!("NemoChonk E2 batch slot {} has empty tokens", inp.slot));
            }
            for &tok in inp.tokens {
                if (tok as usize) >= vocab {
                    return Err(format!("NemoChonk E2 batch token id {tok} out of vocabulary range {vocab}"));
                }
            }
            if let Some((top_k, temp)) = inp.top_k {
                if top_k == 0 || top_k > 64 {
                    return Err(format!("NemoChonk E2 batch invalid top_k {top_k} (expected 1..=64)"));
                }
                if let Some(t) = temp {
                    if !(t.is_finite() && t > 0.0) {
                        return Err(format!("NemoChonk E2 batch invalid temperature {t}"));
                    }
                }
            }
            let pos0 = self.slot_pos(inp.slot);
            if has_mtp && pos0 < 1 {
                return Err(format!(
                    "NemoChonk E2 batch slot {} has pos0=0 while MTP is attached (prefill required first)",
                    inp.slot
                ));
            }
            if rows > 1 && self.shards[0].slot_gdp_backup[inp.slot].is_empty() {
                return Err(format!(
                    "NemoChonk E2 batch slot {} requested {rows} rows without GDP backup buffers",
                    inp.slot
                ));
            }
            let n_kv = pos0 + rows;
            if n_kv > ctx_limit {
                return Err(format!(
                    "NemoChonk E2 batch slot {} sequence length {n_kv} exceeds context {ctx_limit}",
                    inp.slot
                ));
            }
            let row_off = total_n;
            total_n += rows;
            if total_n > max_rows {
                return Err(format!(
                    "NemoChonk E2 batch total rows {total_n} exceeds max {max_rows}"
                ));
            }
            let use_indexer = n_kv > self.hp.index_top_k;
            let (idx_bucket, idx_groups) = e2_idx_groups(pos0, rows, self.hp.index_top_k, ctx_limit);
            specs.push(BatchSlotSpec {
                slot: inp.slot,
                row_off,
                rows,
                pos0,
                idx_groups,
                use_indexer,
            });
            key_slots.push((inp.slot, rows, idx_bucket));
            all_tokens.extend_from_slice(inp.tokens);
            for r in 0..rows {
                positions.push((pos0 + r) as i32);
                visible.push((pos0 + r + 1) as i32);
            }
        }

        self.last_verify_base = None;
        self.last_verify_tokens.clear();
        self.last_verify_rows = 0;
        self.last_batch_rows = 0;
        self.batch_rewinds.clear();
        self.ensure_part_clean()?;
        self.last_used_part = false;

        let decoded = self.decode_embeddings(&all_tokens)?;
        for shard in &mut self.shards {
            shard.gpu.write_buffer(&shard.work.embed_in, 0, &decoded)?;
            shard.gpu.write_buffer(&shard.work.positions, 0, &positions)?;
            shard.gpu.write_buffer(&shard.work.visible, 0, &visible)?;
        }

        let need_pre_backup = self.need_pre_backup();
        let can_graph = self.shards[0].resident_experts && (self.shards.len() == 1 || self.part_linked);
        let graph_key = E2GraphKey { slots: key_slots };

        // Save pre-pass GDP state ONCE outside graph capture so any partial graph-replay miss
        // or NEMO_VOID_PASS retry can cleanly restore every slot's recurrent state.
        if need_pre_backup {
            for spec in &specs {
                self.save_gdp_pre_state(spec.slot)?;
            }
        }

        for attempt in 0..2usize {
            let use_graph = attempt == 0 && can_graph;
            self.last_used_part = false;

            if use_graph {
                if let Some(phys_key) = self.e2_graphs.lookup(&graph_key) {
                    let run_res = if self.inject_e2_graph_miss {
                        self.inject_e2_graph_miss = false;
                        // Mutate GDP state in place via the graph first, then report a partial miss
                        // so recovery MUST restore pre-pass GDP before re-running eagerly.
                        let mut gpus: Vec<&mut Backend> = self.shards.iter_mut().map(|s| &mut s.gpu).collect();
                        let _ = Backend::graph_run_all(&mut gpus, phys_key)?;
                        Ok(false)
                    } else {
                        let mut gpus: Vec<&mut Backend> = self.shards.iter_mut().map(|s| &mut s.gpu).collect();
                        Backend::graph_run_all(&mut gpus, phys_key)
                    };
                    match run_res {
                        Err(err) => {
                            if self.part_linked {
                                self.part_dirty = true;
                            }
                            return Err(err);
                        }
                        Ok(true) => {
                            if self.shards.len() >= 2 && self.part_linked {
                                self.last_used_part = true;
                            }
                        }
                        Ok(false) => {
                            // Partial replay miss: one GPU may have mutated GDP in place.
                            // Invalidate, reset PartLink, restore pre-pass GDP, and run eagerly.
                            self.e2_graphs.invalidate(&graph_key);
                            if self.part_linked {
                                self.part_dirty = true;
                                self.ensure_part_clean()?;
                            }
                            if need_pre_backup {
                                for spec in &specs {
                                    self.restore_gdp_pre_state(spec.slot)?;
                                }
                            }
                            if let Err(err) = self.run_verify_batch_body(total_n, &specs) {
                                if self.part_linked {
                                    self.part_dirty = true;
                                }
                                return Err(err);
                            }
                        }
                    }
                } else if self.e2_graphs.should_capture(&graph_key) {
                    let phys_id = self.e2_graphs.reserve_id();
                    let phys_key = E2GraphCache::phys_key(phys_id);
                    let mut begun = 0usize;
                    let mut begin_err: Option<String> = None;
                    for shard in &mut self.shards {
                        match shard.gpu.graph_begin() {
                            Ok(()) => begun += 1,
                            Err(err) => {
                                begin_err = Some(err);
                                break;
                            }
                        }
                    }
                    if let Some(err) = begin_err {
                        for shard in &mut self.shards[..begun] {
                            let _ = shard.gpu.graph_end(phys_key, false);
                        }
                        self.e2_graphs.recycle_id(phys_id);
                        if self.part_linked {
                            self.part_dirty = true;
                        }
                        return Err(err);
                    }
                    let recorded = self.run_verify_batch_body(total_n, &specs);
                    let keep = recorded.is_ok();
                    let mut end_err: Option<String> = None;
                    for shard in &mut self.shards {
                        if let Err(err) = shard.gpu.graph_end(phys_key, keep) {
                            if end_err.is_none() {
                                end_err = Some(err);
                            }
                        }
                    }
                    if let Err(err) = recorded {
                        self.e2_graphs.recycle_id(phys_id);
                        if self.part_linked {
                            self.part_dirty = true;
                        }
                        return Err(err);
                    }
                    if let Some(err) = end_err {
                        self.e2_graphs.recycle_id(phys_id);
                        if self.part_linked {
                            self.part_dirty = true;
                        }
                        return Err(err);
                    }
                    self.e2_graphs.insert(graph_key.clone(), phys_id);
                    let replay_res = {
                        let mut gpus: Vec<&mut Backend> = self.shards.iter_mut().map(|s| &mut s.gpu).collect();
                        Backend::graph_run_all(&mut gpus, phys_key)
                    };
                    match replay_res {
                        Err(err) => {
                            if self.part_linked {
                                self.part_dirty = true;
                            }
                            return Err(err);
                        }
                        Ok(false) => {
                            self.e2_graphs.invalidate(&graph_key);
                            if self.part_linked {
                                self.part_dirty = true;
                            }
                            return Err("recorded NemoChonk E2 batch graph went missing".into());
                        }
                        Ok(true) => {
                            if self.shards.len() >= 2 && self.part_linked {
                                self.last_used_part = true;
                            }
                        }
                    }
                } else if let Err(err) = self.run_verify_batch_body(total_n, &specs) {
                    if self.part_linked {
                        self.part_dirty = true;
                    }
                    return Err(err);
                }
            } else if let Err(err) = self.run_verify_batch_body(total_n, &specs) {
                if self.part_linked {
                    self.part_dirty = true;
                }
                return Err(err);
            }

            // Readback GPU Top-K / Top-K+Z for slots requesting it, and check PartLink status.
            let check_part = self.shards.len() >= 2 && self.last_used_part;
            let mut topk_slices = Vec::new();
            for (inp, spec) in inputs.iter().zip(&specs) {
                if let Some((top_k, temperature)) = inp.top_k {
                    topk_slices.push(crate::arch::common::BatchTopkSlice {
                        row_off: spec.row_off,
                        rows: spec.rows,
                        top_k,
                        temperature,
                    });
                }
            }

            let (topk_results, part_failed) = if !topk_slices.is_empty() {
                let mut views: Vec<crate::arch::common::TopkShard<'_>> = self
                    .shards
                    .iter_mut()
                    .map(|s| crate::arch::common::TopkShard {
                        gpu: &mut s.gpu,
                        logits: &s.work.logits,
                        topk_scratch: &s.work.topk_scratch,
                        topk_out: &s.work.topk_out,
                        topk_host: &mut s.topk_host,
                        vocab_first: s.vocab_first,
                        vocab_rows: s.vocab_rows,
                    })
                    .collect();
                match crate::arch::common::read_sharded_topk_batch(&mut views, &topk_slices, check_part, None) {
                    Ok(res) => res,
                    Err(err) => {
                        if self.part_linked {
                            self.part_dirty = true;
                        }
                        return Err(err);
                    }
                }
            } else {
                let mut failed = false;
                if check_part {
                    for shard in &mut self.shards {
                        match shard.gpu.part_failed() {
                            Ok(true) => failed = true,
                            Ok(false) => {}
                            Err(err) => {
                                self.part_dirty = true;
                                return Err(err);
                            }
                        }
                    }
                }
                (Vec::new(), failed)
            };

            let injected_void = if self.inject_void_passes > 0 {
                self.inject_void_passes -= 1;
                true
            } else {
                false
            };
            if part_failed || injected_void {
                self.part_dirty = true;
                if attempt == 0 && need_pre_backup {
                    self.ensure_part_clean()?;
                    for spec in &specs {
                        self.restore_gdp_pre_state(spec.slot)?;
                    }
                    continue;
                }
                if need_pre_backup {
                    for spec in &specs {
                        let _ = self.restore_gdp_pre_state(spec.slot);
                    }
                }
                return Err(NEMO_VOID_PASS.into());
            }

            self.last_batch_rows = total_n;
            let mut topk_iter = topk_results.into_iter();
            let mut outputs = Vec::with_capacity(inputs.len());
            for (inp, spec) in inputs.iter().zip(&specs) {
                let read = if inp.top_k.is_some() {
                    let res = topk_iter.next().expect("topk result count mismatch");
                    BatchSlotRead::TopK { rows: res.rows, totals: res.totals }
                } else {
                    match self.read_batch_logits_slice(spec.row_off, spec.rows) {
                        Ok(logits) => BatchSlotRead::FullLogits(logits),
                        Err(err) => {
                            if self.part_linked {
                                self.part_dirty = true;
                            }
                            return Err(err);
                        }
                    }
                };
                outputs.push(BatchSlotOutput {
                    slot: spec.slot,
                    row_off: spec.row_off,
                    rows: spec.rows,
                    pos0: spec.pos0,
                    read,
                });
            }
            self.batch_rewinds = specs
                .iter()
                .map(|s| BatchRewindEntry {
                    slot: s.slot,
                    row_off: s.row_off,
                    rows: s.rows,
                    pos0: s.pos0,
                })
                .collect();
            return Ok(outputs);
        }

        Err(NEMO_VOID_PASS.into())
    }

    /// Read full `[rows * vocab]` logits for rows `[row_off .. row_off + rows)` from the last E2 batch pass.
    pub fn read_batch_logits_slice(&mut self, row_off: usize, rows: usize) -> Result<Vec<f32>> {
        if self.shards.first().is_none_or(|s| s.output.is_none()) {
            return Err("this NemoChonk engine runs only a subrange of layers (no head)".into());
        }
        if rows == 0 || row_off.saturating_add(rows) > self.last_batch_rows {
            return Err(format!(
                "NemoChonk E2 batch logits slice [{row_off}..+{rows}) out of last_batch_rows={}",
                self.last_batch_rows
            ));
        }
        let vocab = self.hp.vocabulary;
        let mut flat = vec![0.0f32; rows * vocab];
        if self.shards.len() == 1 {
            let s = &mut self.shards[0];
            // `read_buffer` takes an element offset (f32 count), NOT a byte offset!
            let elem_off = row_off * s.vocab_rows;
            s.gpu.read_buffer(&s.work.logits, elem_off, &mut flat)?;
        } else {
            for shard in &mut self.shards {
                let byte_off = (row_off * shard.vocab_rows * 4) as u64;
                let bytes = (rows * shard.vocab_rows * 4) as u64;
                shard.gpu.read_start(&shard.work.logits, byte_off, bytes)?;
            }
            let mut buf = Vec::new();
            for shard in &mut self.shards {
                buf.resize(rows * shard.vocab_rows, 0.0f32);
                shard.gpu.read_finish(&mut buf)?;
                for r in 0..rows {
                    let src = &buf[r * shard.vocab_rows..(r + 1) * shard.vocab_rows];
                    let dst_off = r * vocab + shard.vocab_first;
                    flat[dst_off..dst_off + shard.vocab_rows].copy_from_slice(src);
                }
            }
        }
        Ok(flat)
    }

    /// Commit one slot after [`Engine::forward_batch`]: rewind its GDP state if `accepted_tokens.len() < rows_fed`,
    /// advance its `position`/`history`, update draft statistics, and sync its per-slot MTP state.
    pub fn commit_batch_slot(
        &mut self,
        slot: usize,
        row_off: usize,
        rows_fed: usize,
        pos0: usize,
        path: &[usize],
        accepted_tokens: &[u32],
    ) -> Result<()> {
        let keep = accepted_tokens.len();
        if keep == 0 {
            return Err("NemoChonk E2 commit_batch_slot requires at least 1 accepted token".into());
        }
        if path.len() != keep || path.iter().enumerate().any(|(i, &node)| node != i) {
            return Err(format!("NemoChonk E2 requires linear contiguous path, got {path:?}"));
        }
        let idx = self
            .batch_rewinds
            .iter()
            .position(|e| e.slot == slot)
            .ok_or_else(|| format!("NemoChonk E2 commit_batch_slot: no pending batch record for slot {slot}"))?;
        let entry = self.batch_rewinds[idx].clone();
        if entry.row_off != row_off || entry.rows != rows_fed || entry.pos0 != pos0 || keep > rows_fed {
            return Err(format!(
                "NemoChonk E2 commit_batch_slot mismatch for slot {slot}: expected ({}, {}, {}), got ({row_off}, {rows_fed}, {pos0}) keep={keep}",
                entry.row_off, entry.rows, entry.pos0
            ));
        }
        self.batch_rewinds.remove(idx);

        if keep < rows_fed {
            for shard in &mut self.shards {
                if let Some(tbl) = shard
                    .slot_gdp_restore_tables
                    .get(slot)
                    .and_then(|tables| tables.get(keep - 1))
                {
                    if let Some(first_gdp) = shard.slot_gdp[slot].values().next() {
                        shard.gpu.nemo_gdp_restore_all(
                            tbl,
                            shard.gdp.len() as u64,
                            first_gdp.state.bytes,
                            first_gdp.conv_history.bytes,
                        )?;
                    }
                } else {
                    for (&l, gdp) in &shard.slot_gdp[slot] {
                        let (b_st, b_cv) = &shard.slot_gdp_backup[slot][&l][keep - 1];
                        shard.gpu.copy(b_st.base(), gdp.state.base(), gdp.state.bytes)?;
                        shard.gpu.copy(b_cv.base(), gdp.conv_history.base(), gdp.conv_history.bytes)?;
                    }
                }
            }
        }

        if self.total_slots <= 1 || slot == self.active_slot {
            self.position = pos0 + keep;
            self.history.truncate(pos0);
            self.history.extend_from_slice(accepted_tokens);
        } else if let Some(st) = self.slots.get_mut(slot) {
            st.position = pos0 + keep;
            st.history.truncate(pos0);
            st.history.extend_from_slice(accepted_tokens);
        }

        if rows_fed > 1 {
            if let Some(stat) = self.draft_accepted.get_mut(keep - 1) {
                *stat += 1;
            }
        }

        if self.mtp.is_some() {
            let prev_slot = self.active_slot;
            self.mtp.as_mut().unwrap().select_slot(slot);
            let ctx_limit = self.active_context_limit();
            let res: Result<()> = (|| {
                self.ensure_part_clean()?;
                let need_flush = {
                    let m = self.mtp.as_ref().unwrap();
                    let anchor_ok = pos0
                        .checked_sub(1)
                        .is_some_and(|p| m.drafted_anchor_matches(p, accepted_tokens[0]));
                    !anchor_ok && m.has_pending_ingest()
                };
                if need_flush {
                    let pend_toks = self.mtp.as_ref().unwrap().pending_ingest_tokens_clone();
                    let pend_embds = self.decode_embeddings(&pend_toks)?;
                    let mtp = self.mtp.as_mut().unwrap();
                    mtp.flush_pending_ingest(
                        &mut self.shards,
                        self.linked,
                        self.part_linked,
                        &self.hp,
                        ctx_limit,
                        &pend_embds,
                        self.settings.half_gemm,
                    )?;
                }
                let kept_embds = self.decode_embeddings(accepted_tokens)?;
                let mtp = self.mtp.as_mut().unwrap();
                mtp.ingest_verified_from(
                    &mut self.shards,
                    self.linked,
                    self.part_linked,
                    &self.hp,
                    ctx_limit,
                    row_off,
                    pos0,
                    accepted_tokens,
                    &kept_embds,
                    self.settings.half_gemm,
                )?;
                Ok(())
            })();
            if res.is_err() && self.part_linked && self.shards.len() >= 2 {
                self.part_dirty = true;
            }
            self.mtp.as_mut().unwrap().select_slot(prev_slot);
            res?;
        }
        Ok(())
    }

    /// Re-align MTP active slot with the engine's `active_slot` after an E2 batch round.
    pub fn sync_batch_slot(&mut self) {
        if let Some(mtp) = self.mtp.as_mut() {
            mtp.select_slot(self.active_slot);
        }
    }

    /// Full E2 batched verify body (repeat_rows + all layers + all-row head) — 100% graph-capturable.
    fn run_verify_batch_body(&mut self, total_n: usize, specs: &[BatchSlotSpec]) -> Result<()> {
        let w = self.hp.width as u64;
        for shard in &mut self.shards {
            shard
                .gpu
                .repeat_rows(shard.work.embed_in.base(), total_n as u64, 3, w, shard.work.streams.base())?;
        }
        let layer_range = self.settings.layers.clone();
        let last_layer = layer_range.end;
        for l in layer_range.clone() {
            let skip_pre = l > layer_range.start;
            let next_l = (l + 1 < last_layer).then_some(l + 1);
            let (prefetched_routes, deferred_route_part) = self.run_layer_pre_attn(l, total_n, skip_pre)?;
            self.run_layer_token_mixer_batch(l, total_n, specs)?;
            self.run_layer_post_attn_and_ffn(l, total_n, next_l, prefetched_routes, deferred_route_part)?;
        }
        self.run_head(total_n, true)
    }

    /// Rewind after `forward_verify`, keeping the first `keep` tokens (`1..=verified.len()`)
    /// and syncing both GDP states (on-GPU D2D copy) and MTP layer 40 state.
    pub fn rewind_verify(&mut self, keep: usize) -> Result<()> {
        let base = self.last_verify_base.take().ok_or("no NemoChonk verify to rewind")?;
        if keep == 0 || keep > self.last_verify_tokens.len() {
            return Err(format!(
                "NemoChonk rewind keep {keep} out of 1..={}",
                self.last_verify_tokens.len()
            ));
        }
        if keep < self.last_verify_tokens.len() {
            for shard in &mut self.shards {
                if let Some(tbl) = shard.gdp_restore_tables.get(keep - 1) {
                    if let Some(first_gdp) = shard.gdp.values().next() {
                        shard.gpu.nemo_gdp_restore_all(
                            tbl,
                            shard.gdp.len() as u64,
                            first_gdp.state.bytes,
                            first_gdp.conv_history.bytes,
                        )?;
                    }
                } else {
                    for (&l, gdp) in &shard.gdp {
                        let (b_st, b_cv) = &shard.gdp_backup[&l][keep - 1];
                        shard.gpu.copy(b_st.base(), gdp.state.base(), gdp.state.bytes)?;
                        shard.gpu.copy(b_cv.base(), gdp.conv_history.base(), gdp.conv_history.bytes)?;
                    }
                }
            }
        }
        self.position = base + keep;
        self.history.truncate(self.position);
        let accepted = keep - 1;
        if let Some(slot) = self.draft_accepted.get_mut(accepted) {
            *slot += 1;
        }

        if self.mtp.is_some() {
            self.ensure_part_clean()?;
            let kept_tokens = self.last_verify_tokens[..keep].to_vec();
            let need_flush = {
                let m = self.mtp.as_ref().unwrap();
                let anchor_ok = base
                    .checked_sub(1)
                    .is_some_and(|p| m.drafted_anchor_matches(p, kept_tokens[0]));
                !anchor_ok && m.has_pending_ingest()
            };
            if need_flush {
                let pend_toks = self.mtp.as_ref().unwrap().pending_ingest_tokens_clone();
                let pend_embds = self.decode_embeddings(&pend_toks)?;
                let ctx_limit = self.active_context_limit();
                let mtp = self.mtp.as_mut().unwrap();
                let fres = mtp.flush_pending_ingest(
                    &mut self.shards,
                    self.linked,
                    self.part_linked,
                    &self.hp,
                    ctx_limit,
                    &pend_embds,
                    self.settings.half_gemm,
                );
                if fres.is_err() && self.part_linked && self.shards.len() >= 2 {
                    self.part_dirty = true;
                }
                fres?;
            }
            let kept_embds = self.decode_embeddings(&kept_tokens)?;
            let ctx_limit = self.active_context_limit();
            let mtp = self.mtp.as_mut().unwrap();
            let res = mtp.ingest_verified(
                &mut self.shards,
                self.linked,
                self.part_linked,
                &self.hp,
                ctx_limit,
                base,
                &kept_tokens,
                &kept_embds,
                self.settings.half_gemm,
            );
            if res.is_err() && self.part_linked && self.shards.len() >= 2 {
                self.part_dirty = true;
            }
            res?;
        }
        Ok(())
    }

    /// Run a forward pass over `tokens` (at most `settings.batch`), advancing the held sequence,
    /// and returning the vocabulary logits after the last token (when this engine holds the head).
    pub fn forward(&mut self, tokens: &[u32]) -> Result<Vec<f32>> {
        self.pass(tokens, None)?
            .ok_or_else(|| "this NemoChonk engine runs only a subrange of layers (no head)".into())
    }

    /// Single-step / prefill decode fast path returning sorted top-`top_k` `(logit, token_id)` for
    /// the last token computed on GPU (reading 8..512 bytes instead of 512 KiB of full logits).
    pub fn forward_top(&mut self, tokens: &[u32], top_k: usize) -> Result<Vec<(f32, u32)>> {
        if top_k == 0 || top_k > 64 {
            return Err(format!("NemoChonk forward_top expects 1..=64, got {top_k}"));
        }
        if !self.pass_run(tokens, None)? {
            return Err("this NemoChonk engine runs only a subrange of layers (no head)".into());
        }
        let mut rows = self.read_topk_rows(1, top_k)?;
        Ok(rows.pop().unwrap_or_default())
    }

    /// Single-step / prefill decode fast path returning sorted top-`top_k` `(logit, token_id)` and
    /// exact softmax partition sum `Z` for the last token computed on GPU.
    pub fn forward_top_p(&mut self, tokens: &[u32], top_k: usize, temperature: f64) -> Result<(Vec<(f32, u32)>, f64)> {
        if top_k == 0 || top_k > 64 {
            return Err(format!("NemoChonk forward_top_p expects 1..=64, got {top_k}"));
        }
        if !(temperature.is_finite() && temperature > 0.0) {
            return Err(format!("NemoChonk forward_top_p invalid temperature {temperature}"));
        }
        if !self.pass_run(tokens, None)? {
            return Err("this NemoChonk engine runs only a subrange of layers (no head)".into());
        }
        let (mut rows, mut totals) = self.read_topk_rows_z(1, top_k, temperature)?;
        Ok((rows.pop().unwrap_or_default(), totals.pop().unwrap_or(0.0)))
    }

    /// Read back the full vocabulary logits produced by the immediately preceding `forward_top`,
    /// `forward_top_p`, `forward_verify_top`, or `forward_verify_top_z` pass.
    pub fn last_verify_logits(&mut self) -> Result<Vec<f32>> {
        if self.settings.layers.end != self.hp.layers.len() {
            return Err("this NemoChonk engine runs only a subrange of layers (no head)".into());
        }
        let n = self.last_verify_rows.max(1);
        let vocab = self.hp.vocabulary;
        let mut logits = vec![0.0f32; n * vocab];
        if self.shards.len() == 1 {
            let s = &mut self.shards[0];
            s.gpu.read_buffer(&s.work.logits, 0, &mut logits)?;
        } else {
            for shard in &mut self.shards {
                let bytes = (n * shard.vocab_rows * 4) as u64;
                shard.gpu.read_start(&shard.work.logits, 0, bytes)?;
            }
            let mut buf = Vec::new();
            for shard in &mut self.shards {
                buf.resize(n * shard.vocab_rows, 0.0f32);
                shard.gpu.read_finish(&mut buf)?;
                for r in 0..n {
                    let src = &buf[r * shard.vocab_rows..(r + 1) * shard.vocab_rows];
                    let dst_off = r * vocab + shard.vocab_first;
                    logits[dst_off..dst_off + shard.vocab_rows].copy_from_slice(src);
                }
            }
        }
        Ok(logits)
    }

    /// Run this engine's layers over `tokens` (or continue from `incoming_streams` `[n, 3, width]`
    /// handed over from an earlier layer-split engine). Returns `Some(logits)` if this engine
    /// owns the output head, else `None` (call `read_streams` to hand off to the next engine).
    pub fn pass(&mut self, tokens: &[u32], incoming_streams: Option<&[f32]>) -> Result<Option<Vec<f32>>> {
        if !self.pass_run(tokens, incoming_streams)? {
            self.check_part_failed()?;
            return Ok(None);
        }
        let mut logits = vec![0.0f32; self.hp.vocabulary];
        for shard in &mut self.shards {
            let slice = &mut logits[shard.vocab_first..shard.vocab_first + shard.vocab_rows];
            shard.gpu.read_buffer(&shard.work.logits, 0, slice)?;
        }
        self.check_part_failed()?;
        Ok(Some(logits))
    }

    fn pass_run(&mut self, tokens: &[u32], incoming_streams: Option<&[f32]>) -> Result<bool> {
        let n = tokens.len();
        if n == 0 || n > self.settings.batch {
            return Err(format!("NemoChonk pass expects 1..={} tokens, got {n}", self.settings.batch));
        }
        let ctx_limit = self.active_context_limit();
        if self.position + n > ctx_limit {
            return Err(format!(
                "NemoChonk sequence length {} exceeds context {ctx_limit}",
                self.position + n
            ));
        }
        self.ensure_part_clean()?;
        self.last_used_part = false;
        self.last_verify_rows = 1;
        self.last_batch_rows = 0;
        self.batch_rewinds.clear();

        let w = self.hp.width;
        let pos0 = self.position;
        let positions: Vec<i32> = (0..n).map(|i| (pos0 + i) as i32).collect();
        let visible: Vec<i32> = (0..n).map(|i| (pos0 + i + 1) as i32).collect();

        // Stage embeddings or incoming 3-stream tensor onto every TP shard.
        let mut decoded_embds: Option<Vec<f32>> = None;
        if let Some(streams) = incoming_streams {
            if streams.len() != n * 3 * w {
                return Err("NemoChonk incoming streams size mismatch".into());
            }
            for shard in &mut self.shards {
                shard.gpu.write_buffer(&shard.work.streams, 0, streams)?;
                shard.gpu.write_buffer(&shard.work.positions, 0, &positions)?;
                shard.gpu.write_buffer(&shard.work.visible, 0, &visible)?;
            }
        } else {
            let (decoded, used_image) = self.decode_embeddings_at(tokens, pos0)?;
            if used_image {
                self.lineage = NEXT_LINEAGE.fetch_add(1, Ordering::Relaxed);
            }
            for shard in &mut self.shards {
                shard.gpu.write_buffer(&shard.work.embed_in, 0, &decoded)?;
                shard.gpu.write_buffer(&shard.work.positions, 0, &positions)?;
                shard.gpu.write_buffer(&shard.work.visible, 0, &visible)?;
            }
            decoded_embds = Some(decoded);
        }

        let can_graph = incoming_streams.is_none()
            && n == 1
            && self.mtp.is_none()
            && self.shards[0].resident_experts
            && self.shards[0].output.is_some()
            && (self.shards.len() == 1 || self.linked || self.part_linked);

        if can_graph {
            let n_kv = pos0 + 1;
            let use_indexer = n_kv > self.hp.index_top_k;
            let slot_tag = self.graph_slot_tag() << 40;
            let (key, idx_groups, warm, force_recapture) = if !use_indexer {
                let w = if self.combined_single {
                    self.combined_graph_dense_warm
                } else {
                    self.graph_dense_warm
                };
                (slot_tag | 1u64, n_kv, w, false)
            } else {
                let bucket = n_kv.div_ceil(2048);
                let groups = (bucket * 2048).min(ctx_limit);
                let (w, cur_bucket) = if self.combined_single {
                    (self.combined_graph_sparse_warm, self.combined_graph_sparse_bucket)
                } else {
                    (self.graph_sparse_warm, self.graph_sparse_bucket)
                };
                let stale = cur_bucket != Some(bucket);
                (slot_tag | 2u64, groups, w, stale)
            };

            if !warm {
                // First token in this mode runs uncaptured so lazy buffers (e.g. index_rows) allocate safely.
                self.run_decode_body(pos0, idx_groups)?;
                if use_indexer {
                    if self.combined_single {
                        self.combined_graph_sparse_warm = true;
                    } else {
                        self.graph_sparse_warm = true;
                    }
                } else if self.combined_single {
                    self.combined_graph_dense_warm = true;
                } else {
                    self.graph_dense_warm = true;
                }
            } else {
                let mut replayed = false;
                if !force_recapture {
                    let mut gpus: Vec<&mut Backend> = self.shards.iter_mut().map(|s| &mut s.gpu).collect();
                    replayed = Backend::graph_run_all(&mut gpus, key)?;
                }
                if !replayed {
                    for shard in &mut self.shards {
                        shard.gpu.graph_begin()?;
                    }
                    let recorded = self.run_decode_body(pos0, idx_groups);
                    let keep = recorded.is_ok();
                    for shard in &mut self.shards {
                        shard.gpu.graph_end(key, keep)?;
                    }
                    recorded?;
                    if use_indexer {
                        if self.combined_single {
                            self.combined_graph_sparse_bucket = Some(n_kv.div_ceil(2048));
                        } else {
                            self.graph_sparse_bucket = Some(n_kv.div_ceil(2048));
                        }
                    }
                    let mut gpus: Vec<&mut Backend> = self.shards.iter_mut().map(|s| &mut s.gpu).collect();
                    if !Backend::graph_run_all(&mut gpus, key)? {
                        return Err("recorded NemoChonk decode graph went missing".into());
                    }
                }
                if self.shards.len() >= 2 && self.part_linked {
                    self.last_used_part = true;
                }
            }

            self.position += 1;
            self.history.push(tokens[0]);
            return Ok(true);
        }

        if incoming_streams.is_none() {
            for shard in &mut self.shards {
                shard.gpu.repeat_rows(shard.work.embed_in.base(), n as u64, 3, w as u64, shard.work.streams.base())?;
            }
        }

        let layer_range = self.settings.layers.clone();
        let last_layer = layer_range.end;
        let idx_groups = pos0 + n;
        for l in layer_range.clone() {
            if n >= 64 {
                crate::progress::touch();
            }
            let skip_pre = l > layer_range.start;
            let next_l = (l + 1 < last_layer).then_some(l + 1);
            self.run_layer(l, n, pos0, idx_groups, skip_pre, next_l, false)?;
        }

        self.position += n;
        self.history.extend_from_slice(tokens);

        // Final head on last row if this engine holds the head.
        if self.shards[0].output.is_none() {
            return Ok(false);
        }
        self.run_head(n, false)?;
        if let (Some(mtp), Some(embds)) = (self.mtp.as_mut(), decoded_embds.as_deref()) {
            if mtp.has_pending_ingest() {
                let pend_toks = mtp.pending_ingest_tokens_clone();
                let pend_embds = self.decode_embeddings(&pend_toks)?;
                let mtp_mut = self.mtp.as_mut().unwrap();
                mtp_mut.flush_pending_ingest(
                    &mut self.shards,
                    self.linked,
                    self.part_linked,
                    &self.hp,
                    ctx_limit,
                    &pend_embds,
                    self.settings.half_gemm,
                )?;
            }
            let mtp = self.mtp.as_mut().unwrap();
            let res = mtp.ingest_trunk_pass(
                &mut self.shards,
                self.linked,
                self.part_linked,
                &self.hp,
                ctx_limit,
                pos0,
                n,
                embds,
                self.settings.half_gemm,
            );
            if res.is_err() && self.part_linked && self.shards.len() >= 2 {
                self.part_dirty = true;
            }
            res?;
            if self.shards.len() >= 2 && self.part_linked && n <= DECODE_ROWS {
                self.last_used_part = true;
            }
        }
        Ok(true)
    }

    /// Full 1-token decode body (repeat_rows + all layers + output head) — 100% graph-capturable.
    fn run_decode_body(&mut self, pos0: usize, idx_groups: usize) -> Result<()> {
        let w = self.hp.width as u64;
        for shard in &mut self.shards {
            shard.gpu.repeat_rows(shard.work.embed_in.base(), 1, 3, w, shard.work.streams.base())?;
        }
        let layer_range = self.settings.layers.clone();
        let last_layer = layer_range.end;
        for l in layer_range.clone() {
            let skip_pre = l > layer_range.start;
            let next_l = (l + 1 < last_layer).then_some(l + 1);
            self.run_layer(l, 1, pos0, idx_groups, skip_pre, next_l, false)?;
        }
        self.run_head(1, false)
    }

    fn run_head(&mut self, n: usize, all_logits: bool) -> Result<()> {
        let w = self.hp.width;
        let half = self.settings.half_gemm;
        let need_all_h = all_logits || self.mtp.is_some();
        for shard in &mut self.shards {
            let hr = shard.hc_head_read.as_ref().unwrap();
            let on = shard.output_norm.as_ref().unwrap();
            let head = shard.output.as_ref().unwrap();
            if need_all_h {
                shard.gpu.nemo_hc_read(
                    shard.work.streams.base(),
                    n as u64,
                    w as u64,
                    hr.base(),
                    on.base(),
                    shard.work.head_in.base(),
                    None,
                    self.hp.rms_eps,
                )?;
                let (h_ptr, out_rows) = if all_logits {
                    (shard.work.head_in.base() as P, n as u64)
                } else {
                    (shard.work.head_in.at((n - 1) * w) as P, 1u64)
                };
                linear_opt(
                    &mut shard.gpu,
                    head,
                    h_ptr,
                    w as u64,
                    out_rows,
                    shard.work.logits.base(),
                    head.rows,
                    &shard.work.scratch,
                    half,
                )?;
            } else {
                let last_stream = shard.work.streams.at((n - 1) * 3 * w);
                shard.gpu.nemo_hc_read(
                    last_stream,
                    1,
                    w as u64,
                    hr.base(),
                    on.base(),
                    shard.work.head_in.base(),
                    None,
                    self.hp.rms_eps,
                )?;
                linear_opt(
                    &mut shard.gpu,
                    head,
                    shard.work.head_in.base(),
                    w as u64,
                    1,
                    shard.work.logits.base(),
                    head.rows,
                    &shard.work.scratch,
                    half,
                )?;
            }
        }
        Ok(())
    }

    /// Read the current 3-stream activations `[n, 3, width]` from shard 0 (for layer-split handoff).
    pub fn read_streams(&mut self, n: usize) -> Result<Vec<f32>> {
        let mut out = vec![0.0f32; n * 3 * self.hp.width];
        let shard = &mut self.shards[0];
        shard.gpu.read_buffer(&shard.work.streams, 0, &mut out)?;
        Ok(out)
    }

    /// Final HC write of a layer, fused with the next layer's pre-attention (+ optional shortcut MoE) HC read!
    fn finish_layer_hc_write(
        &mut self,
        l: usize,
        next_l: Option<usize>,
        n: usize,
        from_attn: bool,
        update_fn: impl Fn(&Shard) -> P,
    ) -> Result<()> {
        let w = self.hp.width as u64;
        let rms_eps = self.hp.rms_eps;
        let next_is_moe = next_l.is_some_and(|nl| matches!(self.hp.layers[nl].ffn, FfnKind::Moe { .. }));
        for shard in &mut self.shards {
            let lw = &shard.layers[&l];
            let (mix, ww) = if from_attn {
                (lw.hc_attn_mix.base(), lw.hc_attn_write.base())
            } else {
                (
                    lw.hc_ffn_mix.as_ref().unwrap().base(),
                    lw.hc_ffn_write.as_ref().unwrap().base(),
                )
            };
            let upd = update_fn(shard);
            if let Some(nl) = next_l {
                let nlw = &shard.layers[&nl];
                let second = if next_is_moe {
                    Some((
                        nlw.hc_moe_read.as_ref().unwrap().base() as P,
                        nlw.ffn_pre_exp_norm.as_ref().unwrap().base() as P,
                        shard.work.shortcut.base(),
                    ))
                } else {
                    None
                };
                shard.gpu.nemo_hc_write_read(
                    shard.work.streams.base(),
                    n as u64,
                    w,
                    mix,
                    ww,
                    upd,
                    nlw.hc_attn_read.base(),
                    nlw.attn_norm.base(),
                    shard.work.attn_in.base(),
                    second,
                    rms_eps,
                )?;
            } else {
                shard.gpu.nemo_hc_write(shard.work.streams.base(), n as u64, w, mix, ww, upd)?;
            }
        }
        Ok(())
    }

    /// PartLink-fused final HC write of a layer (`u = part + peer + extra`), fused with the next
    /// layer's pre-attention (+ optional shortcut MoE) HC read in a single kernel launch.
    #[allow(clippy::too_many_arguments)]
    fn finish_layer_hc_write_part(
        &mut self,
        l: usize,
        next_l: Option<usize>,
        n: usize,
        from_attn: bool,
        channel: u32,
        part_fn: impl Fn(&Shard) -> P,
        extra_fn: Option<&dyn Fn(&Shard) -> P>,
    ) -> Result<()> {
        let w = self.hp.width as u64;
        let rms_eps = self.hp.rms_eps;
        let next_is_moe = next_l.is_some_and(|nl| matches!(self.hp.layers[nl].ffn, FfnKind::Moe { .. }));
        for shard in &mut self.shards {
            let lw = &shard.layers[&l];
            let (mix, ww) = if from_attn {
                (lw.hc_attn_mix.base(), lw.hc_attn_write.base())
            } else {
                (
                    lw.hc_ffn_mix.as_ref().unwrap().base(),
                    lw.hc_ffn_write.as_ref().unwrap().base(),
                )
            };
            let part = part_fn(shard);
            let extra = extra_fn.map(|f| f(shard));
            if let Some(nl) = next_l {
                let nlw = &shard.layers[&nl];
                let second = if next_is_moe {
                    Some((
                        nlw.hc_moe_read.as_ref().unwrap().base() as P,
                        nlw.ffn_pre_exp_norm.as_ref().unwrap().base() as P,
                        shard.work.shortcut.base(),
                    ))
                } else {
                    None
                };
                shard.gpu.nemo_hc_write_read_part(
                    channel,
                    shard.work.streams.base(),
                    n as u64,
                    w,
                    mix,
                    ww,
                    part,
                    extra,
                    nlw.hc_attn_read.base(),
                    nlw.attn_norm.base(),
                    shard.work.attn_in.base(),
                    second,
                    rms_eps,
                )?;
            } else {
                shard.gpu.nemo_hc_write_part(channel, shard.work.streams.base(), n as u64, w, mix, ww, part, extra)?;
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn run_layer(
        &mut self,
        l: usize,
        n: usize,
        pos0: usize,
        idx_groups: usize,
        skip_pre_attn_read: bool,
        next_l: Option<usize>,
        save_gdp_backup: bool,
    ) -> Result<()> {
        let (prefetched_routes, deferred_route_part) = self.run_layer_pre_attn(l, n, skip_pre_attn_read)?;
        self.run_layer_token_mixer_single(l, n, pos0, idx_groups, save_gdp_backup)?;
        self.run_layer_post_attn_and_ffn(l, n, next_l, prefetched_routes, deferred_route_part)
    }

    /// Pre-attention HC read (skipped when fused into the previous layer's HC write) plus
    /// Shortcut MoE router + `latent_down` (which ALWAYS run every MoE layer).
    fn run_layer_pre_attn(
        &mut self,
        l: usize,
        n: usize,
        skip_pre_attn_read: bool,
    ) -> Result<(Option<Vec<i32>>, Option<u64>)> {
        let hp = &self.hp;
        let w = hp.width as u64;
        let half = self.settings.half_gemm;
        let is_moe = matches!(hp.layers[l].ffn, FfnKind::Moe { .. });
        let is_decode = n <= DECODE_ROWS;
        let streaming_decode = is_moe && is_decode && !self.shards[0].resident_experts;

        // 1. Pre-attention HC read (+ Shortcut MoE HC read in the same launch!) — skipped when
        //    already fused into the previous layer's final HC write.
        if !skip_pre_attn_read {
            for shard in &mut self.shards {
                let lw = &shard.layers[&l];
                let second = if is_moe {
                    Some((
                        lw.hc_moe_read.as_ref().unwrap().base() as P,
                        lw.ffn_pre_exp_norm.as_ref().unwrap().base() as P,
                        shard.work.shortcut.base(),
                    ))
                } else {
                    None
                };
                shard.gpu.nemo_hc_read(
                    shard.work.streams.base(),
                    n as u64,
                    w,
                    lw.hc_attn_read.base(),
                    lw.attn_norm.base(),
                    shard.work.attn_in.base(),
                    second,
                    hp.rms_eps,
                )?;
            }
        }

        // 2. Shortcut MoE router + latent_down BEFORE attention/GDP!
        //    When streaming on single GPU, prefetch the selected experts immediately so PCIe DMA
        //    overlaps behind the entire GDP/MQA sublayer and shared expert!
        let mut prefetched_routes: Option<Vec<i32>> = None;
        let mut deferred_route_part: Option<u64> = None;
        if is_moe {
            let sharded_router = self.shards.len() == 2
                && self.shards[0].layers[&l].ffn_gate_inp.as_ref().unwrap().rows < hp.experts as u64;
            if sharded_router {
                let share = self.shards[0].layers[&l].ffn_gate_inp.as_ref().unwrap().rows;
                if is_decode && self.part_linked {
                    self.last_used_part = true;
                    for shard in &mut self.shards {
                        let lw = &shard.layers[&l];
                        let gate_inp = lw.ffn_gate_inp.as_ref().unwrap();
                        let lat_dn = lw.ffn_latent_down.as_ref().unwrap();
                        shard.gpu.nemo_router_shard_send(
                            2,
                            &gate_inp.buffer,
                            share,
                            w,
                            shard.work.shortcut.base(),
                            n as u64,
                            shard.work.router_logits.base(),
                        )?;
                        // Overlap Channel 2 router logit P2P transfer behind ffn_latent_down (and the entire
                        // attention + shared-expert pipeline when resident, ~100 us of free overlap!).
                        linear_opt(
                            &mut shard.gpu,
                            lat_dn,
                            shard.work.shortcut.base(),
                            w,
                            n as u64,
                            shard.work.latent.base(),
                            hp.latent_size as u64,
                            &shard.work.scratch,
                            half,
                        )?;
                    }
                    if self.shards[0].resident_experts {
                        deferred_route_part = Some(share);
                    } else {
                        for (idx, shard) in self.shards.iter_mut().enumerate() {
                            let lw = &shard.layers[&l];
                            let bias = lw.exp_probs_b.as_ref().unwrap();
                            shard.gpu.nemo_route_part(
                                2,
                                idx as u32,
                                shard.work.router_logits.base(),
                                Some(bias.base()),
                                n as u64,
                                share,
                                hp.experts_used as u64,
                                1,
                                hp.route_normalize,
                                hp.route_scale,
                                shard.work.route_ids.base(),
                                shard.work.route_weights.base(),
                            )?;
                        }
                    }
                } else {
                    for (idx, shard) in self.shards.iter_mut().enumerate() {
                        let lw = &shard.layers[&l];
                        let gate_inp = lw.ffn_gate_inp.as_ref().unwrap();
                        let lat_dn = lw.ffn_latent_down.as_ref().unwrap();
                        linear_opt(
                            &mut shard.gpu,
                            gate_inp,
                            shard.work.shortcut.base(),
                            w,
                            n as u64,
                            shard.work.moe_ar_part.at(idx * share as usize),
                            hp.experts as u64,
                            &shard.work.scratch,
                            half,
                        )?;
                        linear_opt(
                            &mut shard.gpu,
                            lat_dn,
                            shard.work.shortcut.base(),
                            w,
                            n as u64,
                            shard.work.latent.base(),
                            hp.latent_size as u64,
                            &shard.work.scratch,
                            half,
                        )?;
                    }
                    let devs: Vec<&Backend> = self.shards.iter().map(|s| &s.gpu).collect();
                    let outs: Vec<M> = self.shards.iter().map(|s| s.work.router_logits.base()).collect();
                    let parts: Vec<P> = self.shards.iter().map(|s| s.work.moe_ar_part.base() as P).collect();
                    ops::gather_owned(&devs, &outs, &parts, &[0, share], n as u64, share, hp.experts as u64)?;
                    for shard in &mut self.shards {
                        let lw = &shard.layers[&l];
                        let bias = lw.exp_probs_b.as_ref().unwrap();
                        shard.gpu.route(
                            shard.work.router_logits.base(),
                            Some(bias.base()),
                            n as u64,
                            hp.experts as u64,
                            hp.experts_used as u64,
                            1,
                            hp.route_normalize,
                            hp.route_scale,
                            shard.work.route_ids.base(),
                            shard.work.route_weights.base(),
                        )?;
                    }
                }
            } else {
                if streaming_decode && !hp.router_bias_on_logits {
                    self.shards[0].gpu.route_mailbox_clear()?;
                }
                for (idx, shard) in self.shards.iter_mut().enumerate() {
                    let lw = &shard.layers[&l];
                    let gate_inp = lw.ffn_gate_inp.as_ref().unwrap();
                    let bias = lw.exp_probs_b.as_ref().unwrap();
                    let lat_dn = lw.ffn_latent_down.as_ref().unwrap();
                    if hp.router_bias_on_logits {
                        shard.gpu.linear(
                            &gate_inp.buffer,
                            gate_inp.kind,
                            gate_inp.rows,
                            gate_inp.cols,
                            0,
                            shard.work.shortcut.base(),
                            w,
                            n as u64,
                            shard.work.router_logits.base(),
                            hp.experts as u64,
                            &shard.work.scratch,
                        )?;
                        for r in 0..n {
                            shard.gpu.add(
                                bias.base(),
                                hp.experts as u64,
                                shard.work.router_logits.at(r * hp.experts),
                            )?;
                        }
                        shard.gpu.route(
                            shard.work.router_logits.base(),
                            None,
                            n as u64,
                            hp.experts as u64,
                            hp.experts_used as u64,
                            1,
                            hp.route_normalize,
                            hp.route_scale,
                            shard.work.route_ids.base(),
                            shard.work.route_weights.base(),
                        )?;
                    } else if streaming_decode && idx == 0 {
                        shard.gpu.linear_route_published(
                            &gate_inp.buffer,
                            gate_inp.kind,
                            hp.experts as u64,
                            w,
                            shard.work.shortcut.base(),
                            n as u64,
                            shard.work.router_logits.base(),
                            Some(bias.base()),
                            hp.experts_used as u64,
                            1,
                            hp.route_normalize,
                            hp.route_scale,
                            shard.work.route_ids.base(),
                            shard.work.route_weights.base(),
                            &shard.work.scratch,
                        )?;
                    } else if half && n > 64 {
                        // Batch router + latent_down in ONE linears() call so `shortcut` converts to FP16 only once!
                        let items = [
                            as_linear(gate_inp, shard.work.shortcut.base(), shard.work.router_logits.base()),
                            as_linear(lat_dn, shard.work.shortcut.base(), shard.work.latent.base()),
                        ];
                        shard.gpu.linears(&items, n as u64, w, 0, &shard.work.scratch)?;
                        shard.gpu.route(
                            shard.work.router_logits.base(),
                            Some(bias.base()),
                            n as u64,
                            hp.experts as u64,
                            hp.experts_used as u64,
                            1,
                            hp.route_normalize,
                            hp.route_scale,
                            shard.work.route_ids.base(),
                            shard.work.route_weights.base(),
                        )?;
                        continue;
                    } else {
                        shard.gpu.linear_route(
                            &gate_inp.buffer,
                            gate_inp.kind,
                            hp.experts as u64,
                            w,
                            shard.work.shortcut.base(),
                            n as u64,
                            shard.work.router_logits.base(),
                            Some(bias.base()),
                            hp.experts_used as u64,
                            1,
                            hp.route_normalize,
                            hp.route_scale,
                            shard.work.route_ids.base(),
                            shard.work.route_weights.base(),
                            &shard.work.scratch,
                        )?;
                    }
                    // Project shortcut -> latent [n, 768] while router runs/finishes.
                    linear_opt(
                        &mut shard.gpu,
                        lat_dn,
                        shard.work.shortcut.base(),
                        w,
                        n as u64,
                        shard.work.latent.base(),
                        hp.latent_size as u64,
                        &shard.work.scratch,
                        half,
                    )?;
                }

                if streaming_decode {
                    let mut routes = vec![0i32; n * hp.experts_used];
                    if hp.router_bias_on_logits {
                        let s0 = &mut self.shards[0];
                        s0.gpu.read_buffer(&s0.work.route_ids, 0, &mut routes)?;
                    } else {
                        self.shards[0].gpu.route_mailbox_wait(&mut routes)?;
                    }
                    let unique: Vec<usize> = routes.iter().map(|&e| e as usize).collect::<BTreeSet<_>>().into_iter().collect();
                    let shard = &mut self.shards[0];
                    if let Some(store) = shard.experts.as_mut() {
                        store.prefetch(&mut shard.gpu, l, &unique, true)?;
                    }
                    prefetched_routes = Some(routes);
                }
            }
        }
        Ok((prefetched_routes, deferred_route_part))
    }

    fn run_layer_token_mixer_single(
        &mut self,
        l: usize,
        n: usize,
        pos0: usize,
        idx_groups: usize,
        save_gdp_backup: bool,
    ) -> Result<()> {
        let hp = &self.hp;
        let w = hp.width as u64;
        let half = self.settings.half_gemm;
        let is_decode = n <= DECODE_ROWS;

        // 3. Token mixer: GDP or MQA (+ Lightning Indexer when n_kv > 2048).
        let multi = self.shards.len() > 1;
        let use_part = multi && self.part_linked && is_decode;
        if use_part {
            self.last_used_part = true;
        }
        match hp.layers[l].attention {
            AttentionKind::Gdp => {
                // Split projections and GDP recurrence into two loops across shards so GPU 1 starts
                // immediately instead of waiting behind GPU 0's full host queuing sequence.
                for shard in &mut self.shards {
                    let lw = &shard.layers[&l];
                    let ch = shard.channels_share as u64;
                    let q_cols = (shard.h_share * hp.ssm_state_size) as u64;
                    let k_cols = (hp.ssm_householder * shard.h_share * hp.ssm_state_size) as u64;
                    let gate = lw.attn_gate.as_ref().unwrap();
                    let alpha = lw.ssm_alpha.as_ref().unwrap();
                    let beta = lw.ssm_beta.as_ref().unwrap();
                    if n <= DECODE_ROWS {
                        // Identical uniform-kind batching across n = 1..=DECODE_ROWS guarantees 0-ULP
                        // parity between single-token decode and multi-row MTP verify on Q8_0 SoA!
                        let qkv_items = [
                            as_linear(&lw.attn_q, shard.work.attn_in.base(), shard.work.gdp_qkv.at(0)),
                            as_linear(&lw.attn_k, shard.work.attn_in.base(), shard.work.gdp_qkv.at(q_cols as usize)),
                            as_linear(&lw.attn_v, shard.work.attn_in.base(), shard.work.gdp_qkv.at((q_cols + k_cols) as usize)),
                        ];
                        linears_by_kind(&mut shard.gpu, &qkv_items, n as u64, w, ch, &shard.work.scratch)?;
                        if let Some(ab) = &lw.ssm_ab {
                            let gab_items = [
                                as_linear(gate, shard.work.attn_in.base(), shard.work.gdp_gate.base()),
                                as_linear(ab, shard.work.attn_in.base(), shard.work.gdp_ab.base()),
                            ];
                            linears_by_kind(&mut shard.gpu, &gab_items, n as u64, w, 0, &shard.work.scratch)?;
                        } else {
                            let gab_items = [
                                as_linear(gate, shard.work.attn_in.base(), shard.work.gdp_gate.base()),
                                as_linear(alpha, shard.work.attn_in.base(), shard.work.gdp_alpha.base()),
                                as_linear(beta, shard.work.attn_in.base(), shard.work.gdp_beta.base()),
                            ];
                            linears_by_kind(&mut shard.gpu, &gab_items, n as u64, w, 0, &shard.work.scratch)?;
                        }
                    } else if half && n > 64 {
                        // Batch shared-input projections so attn_in is converted to FP16 only twice (not 6x).
                        let qkv_items = [
                            as_linear(&lw.attn_q, shard.work.attn_in.base(), shard.work.gdp_qkv.at(0)),
                            as_linear(&lw.attn_k, shard.work.attn_in.base(), shard.work.gdp_qkv.at(q_cols as usize)),
                            as_linear(&lw.attn_v, shard.work.attn_in.base(), shard.work.gdp_qkv.at((q_cols + k_cols) as usize)),
                        ];
                        shard.gpu.linears(&qkv_items, n as u64, w, ch, &shard.work.scratch)?;
                        let gab_items = [
                            as_linear(gate, shard.work.attn_in.base(), shard.work.gdp_gate.base()),
                            as_linear(alpha, shard.work.attn_in.base(), shard.work.gdp_alpha.base()),
                            as_linear(beta, shard.work.attn_in.base(), shard.work.gdp_beta.base()),
                        ];
                        shard.gpu.linears(&gab_items, n as u64, w, 0, &shard.work.scratch)?;
                    } else {
                        linear_opt(&mut shard.gpu, &lw.attn_q, shard.work.attn_in.base(), w, n as u64, shard.work.gdp_qkv.at(0), ch, &shard.work.scratch, half)?;
                        linear_opt(&mut shard.gpu, &lw.attn_k, shard.work.attn_in.base(), w, n as u64, shard.work.gdp_qkv.at(q_cols as usize), ch, &shard.work.scratch, half)?;
                        linear_opt(&mut shard.gpu, &lw.attn_v, shard.work.attn_in.base(), w, n as u64, shard.work.gdp_qkv.at((q_cols + k_cols) as usize), ch, &shard.work.scratch, half)?;
                        linear_opt(&mut shard.gpu, gate, shard.work.attn_in.base(), w, n as u64, shard.work.gdp_gate.base(), gate.rows, &shard.work.scratch, half)?;
                        linear_opt(&mut shard.gpu, alpha, shard.work.attn_in.base(), w, n as u64, shard.work.gdp_alpha.base(), alpha.rows, &shard.work.scratch, half)?;
                        linear_opt(&mut shard.gpu, beta, shard.work.attn_in.base(), w, n as u64, shard.work.gdp_beta.base(), beta.rows, &shard.work.scratch, half)?;
                    }
                }
                for shard in &mut self.shards {
                    let lw = &shard.layers[&l];
                    let gdp = &shard.gdp[&l];
                    let (a_ptr, b_ptr) = if n <= DECODE_ROWS && lw.ssm_ab.is_some() {
                        (shard.work.gdp_ab.base() as P, std::ptr::null())
                    } else {
                        (shard.work.gdp_alpha.base() as P, shard.work.gdp_beta.base() as P)
                    };
                    if save_gdp_backup && n > 1 {
                        let backups = &shard.gdp_backup[&l];
                        let mut b_states = [std::ptr::null_mut(); DECODE_ROWS];
                        let mut b_convs = [std::ptr::null_mut(); DECODE_ROWS];
                        let b_count = n - 1;
                        for r in 0..b_count {
                            b_states[r] = backups[r].0.base();
                            b_convs[r] = backups[r].1.base();
                        }
                        shard.gpu.nemo_gdp_backup(
                            shard.work.gdp_qkv.base(),
                            gdp.conv_history.base(),
                            lw.ssm_conv1d.as_ref().unwrap().base(),
                            shard.work.gdp_gate.base(),
                            a_ptr,
                            b_ptr,
                            lw.ssm_dt_bias.as_ref().unwrap().base(),
                            lw.ssm_a.as_ref().unwrap().base(),
                            lw.ssm_norm.as_ref().unwrap().base(),
                            gdp.state.base(),
                            shard.h_share as u64,
                            n as u64,
                            hp.ssm_decay_min,
                            hp.norm_eps,
                            hp.rms_eps,
                            &b_states[..b_count],
                            &b_convs[..b_count],
                            shard.work.gdp_out.base(),
                        )?;
                    } else {
                        let scratch = (n > 8).then_some(&shard.work.gdp_scratch);
                        shard.gpu.nemo_gdp(
                            shard.work.gdp_qkv.base(),
                            gdp.conv_history.base(),
                            lw.ssm_conv1d.as_ref().unwrap().base(),
                            shard.work.gdp_gate.base(),
                            a_ptr,
                            b_ptr,
                            lw.ssm_dt_bias.as_ref().unwrap().base(),
                            lw.ssm_a.as_ref().unwrap().base(),
                            lw.ssm_norm.as_ref().unwrap().base(),
                            gdp.state.base(),
                            shard.h_share as u64,
                            n as u64,
                            hp.ssm_decay_min,
                            hp.norm_eps,
                            hp.rms_eps,
                            scratch,
                            shard.work.gdp_out.base(),
                        )?;
                    }
                    if use_part {
                        shard.gpu.linear_send(
                            0,
                            &lw.attn_output.buffer,
                            lw.attn_output.kind,
                            lw.attn_output.rows,
                            lw.attn_output.cols,
                            shard.work.gdp_out.base(),
                            n as u64,
                            shard.work.sub_part.base(),
                        )?;
                    } else {
                        let dst = if multi { shard.work.sub_part.base() } else { shard.work.sub_out.base() };
                        linear_opt(&mut shard.gpu, &lw.attn_output, shard.work.gdp_out.base(), lw.attn_output.cols, n as u64, dst, w, &shard.work.scratch, half)?;
                    }
                }
            }
            AttentionKind::Mqa => {
                let n_kv = pos0 + n;
                let use_indexer = n_kv > hp.index_top_k;
                let idx_scale = 1.0f32 / ((hp.index_heads * hp.index_dim) as f32).sqrt();
                let attn_scale = 1.0f32 / (hp.head_dim as f32).sqrt();

                let tp_split_idx = use_indexer && self.shards.len() == 2 && n >= 128 && idx_groups >= 16384;
                let mid = n / 2;
                let kv_cap = self.active_context_limit() as u64;
                for (s_idx, shard) in self.shards.iter_mut().enumerate() {
                    let lw = &shard.layers[&l];
                    let ik = lw.idx_attn_k.as_ref().unwrap();
                    if n <= DECODE_ROWS {
                        // Uniform-kind batch across n = 1..=DECODE_ROWS keeps exact GEMV parity and saves launches.
                        let items = [
                            as_linear(&lw.attn_q, shard.work.attn_in.base(), shard.work.mqa_q.base()),
                            as_linear(&lw.attn_k, shard.work.attn_in.base(), shard.work.mqa_k.base()),
                            as_linear(&lw.attn_v, shard.work.attn_in.base(), shard.work.mqa_v.base()),
                            as_linear(ik, shard.work.attn_in.base(), shard.work.idx_k.base()),
                        ];
                        linears_by_kind(&mut shard.gpu, &items, n as u64, w, 0, &shard.work.scratch)?;
                        if use_indexer {
                            let ip = lw.idx_proj.as_ref().unwrap();
                            linear_opt(&mut shard.gpu, ip, shard.work.attn_in.base(), w, n as u64, shard.work.idx_w.base(), ip.rows, &shard.work.scratch, half)?;
                        }
                    } else if half && n > 64 {
                        if use_indexer {
                            let ip = lw.idx_proj.as_ref().unwrap();
                            let items = [
                                as_linear(&lw.attn_q, shard.work.attn_in.base(), shard.work.mqa_q.base()),
                                as_linear(&lw.attn_k, shard.work.attn_in.base(), shard.work.mqa_k.base()),
                                as_linear(&lw.attn_v, shard.work.attn_in.base(), shard.work.mqa_v.base()),
                                as_linear(ik, shard.work.attn_in.base(), shard.work.idx_k.base()),
                                as_linear(ip, shard.work.attn_in.base(), shard.work.idx_w.base()),
                            ];
                            shard.gpu.linears(&items, n as u64, w, 0, &shard.work.scratch)?;
                        } else {
                            let items = [
                                as_linear(&lw.attn_q, shard.work.attn_in.base(), shard.work.mqa_q.base()),
                                as_linear(&lw.attn_k, shard.work.attn_in.base(), shard.work.mqa_k.base()),
                                as_linear(&lw.attn_v, shard.work.attn_in.base(), shard.work.mqa_v.base()),
                                as_linear(ik, shard.work.attn_in.base(), shard.work.idx_k.base()),
                            ];
                            shard.gpu.linears(&items, n as u64, w, 0, &shard.work.scratch)?;
                        }
                    } else {
                        linear_opt(&mut shard.gpu, &lw.attn_q, shard.work.attn_in.base(), w, n as u64, shard.work.mqa_q.base(), lw.attn_q.rows, &shard.work.scratch, half)?;
                        linear_opt(&mut shard.gpu, &lw.attn_k, shard.work.attn_in.base(), w, n as u64, shard.work.mqa_k.base(), hp.head_dim as u64, &shard.work.scratch, half)?;
                        linear_opt(&mut shard.gpu, &lw.attn_v, shard.work.attn_in.base(), w, n as u64, shard.work.mqa_v.base(), hp.head_dim as u64, &shard.work.scratch, half)?;
                        linear_opt(&mut shard.gpu, ik, shard.work.attn_in.base(), w, n as u64, shard.work.idx_k.base(), hp.index_dim as u64, &shard.work.scratch, half)?;
                    }
                    shard.gpu.nemo_layernorm(
                        shard.work.idx_k.base(),
                        Some(lw.idx_k_norm.as_ref().unwrap().base()),
                        Some(lw.idx_k_norm_b.as_ref().unwrap().base()),
                        n as u64,
                        hp.index_dim as u64,
                        hp.norm_eps,
                        shard.work.idx_k.base(),
                    )?;
                    let mqa = &shard.mqa[&l];
                    shard.gpu.nemo_kv_append(
                        shard.work.mqa_k.base(),
                        shard.work.mqa_v.base(),
                        Some(shard.work.idx_k.base()),
                        shard.work.positions.base(),
                        n as u64,
                        hp.head_dim as u64,
                        hp.index_dim as u64,
                        mqa.k_cache.base(),
                        mqa.v_cache.base(),
                        Some(mqa.idx_k_cache.base()),
                        kv_cap,
                    )?;

                    if use_indexer {
                        let (r_begin, r_end) = if tp_split_idx {
                            if s_idx == 0 { (0, mid) } else { (mid, n) }
                        } else {
                            (0, n)
                        };
                        let r_len = r_end - r_begin;
                        shard.gpu.nemo_layernorm(
                            shard.work.attn_in.at(r_begin * w as usize),
                            Some(lw.idx_q_norm.as_ref().unwrap().base()),
                            Some(lw.idx_q_norm_b.as_ref().unwrap().base()),
                            r_len as u64,
                            w,
                            hp.norm_eps,
                            shard.work.idx_q_in.at(r_begin * w as usize),
                        )?;
                        let iqb = lw.idx_attn_q_b.as_ref().unwrap();
                        let ip = lw.idx_proj.as_ref().unwrap();
                        linear_opt(
                            &mut shard.gpu,
                            iqb,
                            shard.work.idx_q_in.at(r_begin * w as usize),
                            w,
                            r_len as u64,
                            shard.work.idx_q.at(r_begin * hp.index_heads * hp.index_dim),
                            iqb.rows,
                            &shard.work.scratch,
                            half,
                        )?;
                        if n > DECODE_ROWS && !(half && n > 64) {
                            linear_opt(&mut shard.gpu, ip, shard.work.attn_in.base(), w, n as u64, shard.work.idx_w.base(), ip.rows, &shard.work.scratch, half)?;
                        }
                        // BF16-tagged pointer (bit 0 set) matches sd_op_index_select's state_bf16 reader.
                        let tagged_ik = (mqa.idx_k_cache.base() as usize | 1) as P;
                        let score_cap = shard.idx_score_rows * self.settings.context;
                        let step_rows = (score_cap / idx_groups.max(1)).clamp(1, r_len);
                        for r0 in (r_begin..r_end).step_by(step_rows) {
                            let rc = (r_end - r0).min(step_rows);
                            shard.gpu.index_select(
                                shard.work.idx_q.at(r0 * hp.index_heads * hp.index_dim),
                                tagged_ik,
                                shard.work.idx_w.at(r0 * hp.index_heads),
                                shard.work.visible.at(r0),
                                rc as u64,
                                idx_groups as u64,
                                hp.index_heads as u64,
                                hp.index_dim as u64,
                                idx_scale,
                                (0, &shard.work.positions, &shard.work.idx_dummy),
                                shard.work.idx_scores.base(),
                                hp.index_top_k as u64,
                                shard.work.idx_selected.at(r0 * hp.index_top_k),
                                None,
                            )?;
                        }
                    }
                }
                if tp_split_idx {
                    // Simultaneous bidirectional P2P exchange of the two halves of idx_selected (~160 us vs 1,092 us serial!).
                    let b0 = (mid * hp.index_top_k * 4) as u64;
                    let b1 = ((n - mid) * hp.index_top_k * 4) as u64;
                    ops::nemo_exchange_halves(
                        &self.shards[0].gpu,
                        &self.shards[1].gpu,
                        self.shards[0].work.idx_selected.base(),
                        self.shards[1].work.idx_selected.base(),
                        b0,
                        b1,
                    )?;
                }
                let kv_cap = self.active_context_limit() as u64;
                for shard in &mut self.shards {
                    let lw = &shard.layers[&l];
                    let mqa = &shard.mqa[&l];
                    let selected = use_indexer.then_some((shard.work.idx_selected.base() as P, hp.index_top_k as u64));
                    let scratch = (n <= DECODE_ROWS).then_some(&shard.work.mqa_scratch);
                    shard.gpu.nemo_mqa_attention(
                        shard.work.mqa_q.base(),
                        mqa.k_cache.base(),
                        mqa.v_cache.base(),
                        kv_cap,
                        shard.work.positions.base(),
                        selected,
                        n as u64,
                        shard.q_share as u64,
                        hp.head_dim as u64,
                        attn_scale,
                        scratch,
                        shard.work.mqa_out.base(),
                    )?;
                    if use_part {
                        shard.gpu.linear_send(
                            0,
                            &lw.attn_output.buffer,
                            lw.attn_output.kind,
                            lw.attn_output.rows,
                            lw.attn_output.cols,
                            shard.work.mqa_out.base(),
                            n as u64,
                            shard.work.sub_part.base(),
                        )?;
                    } else {
                        let dst = if multi { shard.work.sub_part.base() } else { shard.work.sub_out.base() };
                        linear_opt(&mut shard.gpu, &lw.attn_output, shard.work.mqa_out.base(), lw.attn_output.cols, n as u64, dst, w, &shard.work.scratch, half)?;
                    }
                }
            }
        }
        Ok(())
    }

    /// E2 continuous-batched token mixer: shares Q/K/V/gate/alpha/beta/indexer/attn_output
    /// projections across all `total_n` rows, running per-slot GDP recurrence or MQA KV/attention.
    fn run_layer_token_mixer_batch(&mut self, l: usize, total_n: usize, specs: &[BatchSlotSpec]) -> Result<()> {
        let hp = &self.hp;
        let w = hp.width as u64;
        let half = self.settings.half_gemm;
        let multi = self.shards.len() > 1;
        let use_part = multi && self.part_linked;
        if use_part {
            self.last_used_part = true;
        }
        match hp.layers[l].attention {
            AttentionKind::Gdp => {
                for shard in &mut self.shards {
                    let lw = &shard.layers[&l];
                    let ch = shard.channels_share as u64;
                    let q_cols = (shard.h_share * hp.ssm_state_size) as u64;
                    let k_cols = (hp.ssm_householder * shard.h_share * hp.ssm_state_size) as u64;
                    let gate = lw.attn_gate.as_ref().unwrap();
                    let alpha = lw.ssm_alpha.as_ref().unwrap();
                    let beta = lw.ssm_beta.as_ref().unwrap();
                    let qkv_items = [
                        as_linear(&lw.attn_q, shard.work.attn_in.base(), shard.work.gdp_qkv.at(0)),
                        as_linear(&lw.attn_k, shard.work.attn_in.base(), shard.work.gdp_qkv.at(q_cols as usize)),
                        as_linear(&lw.attn_v, shard.work.attn_in.base(), shard.work.gdp_qkv.at((q_cols + k_cols) as usize)),
                    ];
                    linears_by_kind(&mut shard.gpu, &qkv_items, total_n as u64, w, ch, &shard.work.scratch)?;
                    if let Some(ab) = &lw.ssm_ab {
                        let gab_items = [
                            as_linear(gate, shard.work.attn_in.base(), shard.work.gdp_gate.base()),
                            as_linear(ab, shard.work.attn_in.base(), shard.work.gdp_ab.base()),
                        ];
                        linears_by_kind(&mut shard.gpu, &gab_items, total_n as u64, w, 0, &shard.work.scratch)?;
                    } else {
                        let gab_items = [
                            as_linear(gate, shard.work.attn_in.base(), shard.work.gdp_gate.base()),
                            as_linear(alpha, shard.work.attn_in.base(), shard.work.gdp_alpha.base()),
                            as_linear(beta, shard.work.attn_in.base(), shard.work.gdp_beta.base()),
                        ];
                        linears_by_kind(&mut shard.gpu, &gab_items, total_n as u64, w, 0, &shard.work.scratch)?;
                    }
                }
                for shard in &mut self.shards {
                    let lw = &shard.layers[&l];
                    let gate = lw.attn_gate.as_ref().unwrap();
                    let alpha = lw.ssm_alpha.as_ref().unwrap();
                    let beta = lw.ssm_beta.as_ref().unwrap();
                    for spec in specs {
                        let gdp = &shard.slot_gdp[spec.slot][&l];
                        let qkv_ptr = shard.work.gdp_qkv.at(spec.row_off * shard.channels_share);
                        let gate_ptr = shard.work.gdp_gate.at(spec.row_off * gate.rows as usize);
                        let (a_ptr, b_ptr) = if let Some(ab) = &lw.ssm_ab {
                            (shard.work.gdp_ab.at(spec.row_off * ab.rows as usize) as P, std::ptr::null())
                        } else {
                            (
                                shard.work.gdp_alpha.at(spec.row_off * alpha.rows as usize) as P,
                                shard.work.gdp_beta.at(spec.row_off * beta.rows as usize) as P,
                            )
                        };
                        let out_ptr = shard.work.gdp_out.at(spec.row_off * shard.h_share * hp.ssm_value_dim);
                        if spec.rows > 1 {
                            let backups = &shard.slot_gdp_backup[spec.slot][&l];
                            let mut b_states = [std::ptr::null_mut(); DECODE_ROWS];
                            let mut b_convs = [std::ptr::null_mut(); DECODE_ROWS];
                            let b_count = spec.rows - 1;
                            debug_assert!(b_count <= PRE_BACKUP_IDX);
                            for r in 0..b_count {
                                b_states[r] = backups[r].0.base();
                                b_convs[r] = backups[r].1.base();
                            }
                            shard.gpu.nemo_gdp_backup(
                                qkv_ptr,
                                gdp.conv_history.base(),
                                lw.ssm_conv1d.as_ref().unwrap().base(),
                                gate_ptr,
                                a_ptr,
                                b_ptr,
                                lw.ssm_dt_bias.as_ref().unwrap().base(),
                                lw.ssm_a.as_ref().unwrap().base(),
                                lw.ssm_norm.as_ref().unwrap().base(),
                                gdp.state.base(),
                                shard.h_share as u64,
                                spec.rows as u64,
                                hp.ssm_decay_min,
                                hp.norm_eps,
                                hp.rms_eps,
                                &b_states[..b_count],
                                &b_convs[..b_count],
                                out_ptr,
                            )?;
                        } else {
                            shard.gpu.nemo_gdp(
                                qkv_ptr,
                                gdp.conv_history.base(),
                                lw.ssm_conv1d.as_ref().unwrap().base(),
                                gate_ptr,
                                a_ptr,
                                b_ptr,
                                lw.ssm_dt_bias.as_ref().unwrap().base(),
                                lw.ssm_a.as_ref().unwrap().base(),
                                lw.ssm_norm.as_ref().unwrap().base(),
                                gdp.state.base(),
                                shard.h_share as u64,
                                1,
                                hp.ssm_decay_min,
                                hp.norm_eps,
                                hp.rms_eps,
                                None,
                                out_ptr,
                            )?;
                        }
                    }
                    if use_part {
                        shard.gpu.linear_send(
                            0,
                            &lw.attn_output.buffer,
                            lw.attn_output.kind,
                            lw.attn_output.rows,
                            lw.attn_output.cols,
                            shard.work.gdp_out.base(),
                            total_n as u64,
                            shard.work.sub_part.base(),
                        )?;
                    } else {
                        let dst = if multi { shard.work.sub_part.base() } else { shard.work.sub_out.base() };
                        linear_opt(
                            &mut shard.gpu,
                            &lw.attn_output,
                            shard.work.gdp_out.base(),
                            lw.attn_output.cols,
                            total_n as u64,
                            dst,
                            w,
                            &shard.work.scratch,
                            half,
                        )?;
                    }
                }
            }
            AttentionKind::Mqa => {
                let any_indexer = specs.iter().any(|s| s.use_indexer);
                let idx_scale = 1.0f32 / ((hp.index_heads * hp.index_dim) as f32).sqrt();
                let attn_scale = 1.0f32 / (hp.head_dim as f32).sqrt();
                let kv_cap = self.active_context_limit() as u64;

                for shard in &mut self.shards {
                    let lw = &shard.layers[&l];
                    let ik = lw.idx_attn_k.as_ref().unwrap();
                    let items = [
                        as_linear(&lw.attn_q, shard.work.attn_in.base(), shard.work.mqa_q.base()),
                        as_linear(&lw.attn_k, shard.work.attn_in.base(), shard.work.mqa_k.base()),
                        as_linear(&lw.attn_v, shard.work.attn_in.base(), shard.work.mqa_v.base()),
                        as_linear(ik, shard.work.attn_in.base(), shard.work.idx_k.base()),
                    ];
                    linears_by_kind(&mut shard.gpu, &items, total_n as u64, w, 0, &shard.work.scratch)?;
                    if any_indexer {
                        let ip = lw.idx_proj.as_ref().unwrap();
                        linear_opt(
                            &mut shard.gpu,
                            ip,
                            shard.work.attn_in.base(),
                            w,
                            total_n as u64,
                            shard.work.idx_w.base(),
                            ip.rows,
                            &shard.work.scratch,
                            half,
                        )?;
                        shard.gpu.nemo_layernorm(
                            shard.work.attn_in.base(),
                            Some(lw.idx_q_norm.as_ref().unwrap().base()),
                            Some(lw.idx_q_norm_b.as_ref().unwrap().base()),
                            total_n as u64,
                            w,
                            hp.norm_eps,
                            shard.work.idx_q_in.base(),
                        )?;
                        let iqb = lw.idx_attn_q_b.as_ref().unwrap();
                        linear_opt(
                            &mut shard.gpu,
                            iqb,
                            shard.work.idx_q_in.base(),
                            w,
                            total_n as u64,
                            shard.work.idx_q.base(),
                            iqb.rows,
                            &shard.work.scratch,
                            half,
                        )?;
                    }
                    shard.gpu.nemo_layernorm(
                        shard.work.idx_k.base(),
                        Some(lw.idx_k_norm.as_ref().unwrap().base()),
                        Some(lw.idx_k_norm_b.as_ref().unwrap().base()),
                        total_n as u64,
                        hp.index_dim as u64,
                        hp.norm_eps,
                        shard.work.idx_k.base(),
                    )?;

                    for spec in specs {
                        let mqa = &shard.slot_mqa[spec.slot][&l];
                        shard.gpu.nemo_kv_append(
                            shard.work.mqa_k.at(spec.row_off * hp.head_dim),
                            shard.work.mqa_v.at(spec.row_off * hp.head_dim),
                            Some(shard.work.idx_k.at(spec.row_off * hp.index_dim)),
                            shard.work.positions.at(spec.row_off),
                            spec.rows as u64,
                            hp.head_dim as u64,
                            hp.index_dim as u64,
                            mqa.k_cache.base(),
                            mqa.v_cache.base(),
                            Some(mqa.idx_k_cache.base()),
                            kv_cap,
                        )?;
                        if spec.use_indexer {
                            let tagged_ik = (mqa.idx_k_cache.base() as usize | 1) as P;
                            let score_cap = shard.idx_score_rows * self.settings.context;
                            let step_rows = (score_cap / spec.idx_groups.max(1)).clamp(1, spec.rows);
                            let r_end = spec.row_off + spec.rows;
                            for r0 in (spec.row_off..r_end).step_by(step_rows) {
                                let rc = (r_end - r0).min(step_rows);
                                shard.gpu.index_select(
                                    shard.work.idx_q.at(r0 * hp.index_heads * hp.index_dim),
                                    tagged_ik,
                                    shard.work.idx_w.at(r0 * hp.index_heads),
                                    shard.work.visible.at(r0),
                                    rc as u64,
                                    spec.idx_groups as u64,
                                    hp.index_heads as u64,
                                    hp.index_dim as u64,
                                    idx_scale,
                                    (0, &shard.work.positions, &shard.work.idx_dummy),
                                    shard.work.idx_scores.base(),
                                    hp.index_top_k as u64,
                                    shard.work.idx_selected.at(r0 * hp.index_top_k),
                                    None,
                                )?;
                            }
                        }
                        let selected = spec
                            .use_indexer
                            .then_some((shard.work.idx_selected.at(spec.row_off * hp.index_top_k) as P, hp.index_top_k as u64));
                        shard.gpu.nemo_mqa_attention(
                            shard.work.mqa_q.at(spec.row_off * shard.q_share * hp.head_dim),
                            mqa.k_cache.base(),
                            mqa.v_cache.base(),
                            kv_cap,
                            shard.work.positions.at(spec.row_off),
                            selected,
                            spec.rows as u64,
                            shard.q_share as u64,
                            hp.head_dim as u64,
                            attn_scale,
                            Some(&shard.work.mqa_scratch),
                            shard.work.mqa_out.at(spec.row_off * shard.q_share * hp.head_dim),
                        )?;
                    }
                    if use_part {
                        shard.gpu.linear_send(
                            0,
                            &lw.attn_output.buffer,
                            lw.attn_output.kind,
                            lw.attn_output.rows,
                            lw.attn_output.cols,
                            shard.work.mqa_out.base(),
                            total_n as u64,
                            shard.work.sub_part.base(),
                        )?;
                    } else {
                        let dst = if multi { shard.work.sub_part.base() } else { shard.work.sub_out.base() };
                        linear_opt(
                            &mut shard.gpu,
                            &lw.attn_output,
                            shard.work.mqa_out.base(),
                            lw.attn_output.cols,
                            total_n as u64,
                            dst,
                            w,
                            &shard.work.scratch,
                            half,
                        )?;
                    }
                }
            }
        }
        Ok(())
    }

    fn run_layer_post_attn_and_ffn(
        &mut self,
        l: usize,
        n: usize,
        next_l: Option<usize>,
        prefetched_routes: Option<Vec<i32>>,
        mut deferred_route_part: Option<u64>,
    ) -> Result<()> {
        let hp = &self.hp;
        let w = hp.width as u64;
        let half = self.settings.half_gemm;
        let is_moe = matches!(hp.layers[l].ffn, FfnKind::Moe { .. });
        let is_decode = n <= DECODE_ROWS;
        let multi = self.shards.len() > 1;
        let linked = self.linked;
        let use_part = multi && self.part_linked && is_decode;

        // Selective SDMA overlap for resident TP=2 MoE prefill:
        //   1) attn_out (12.6 MiB) transfers asynchronously on SDMA behind routed_experts (~1,200 us >> ~850 us)
        //      while routed_experts writes routed_part directly to moe_ar_part[n*w..] (bytes 24..30 MiB, disjoint
        //      from half_self at bytes 0..12 MiB!).
        //   2) shared_shexp writes shared_out into moe_ar_part[0..n*w], then ONE single sum_devices_half_kernel
        //      (full 25.5 GB/s direct P2P kernel!) reduces [shared_out, routed_part] with zero SDMA idle stall!
        if is_moe && !is_decode && self.shards.len() == 2 && half && self.shards[0].resident_experts {
            let attn_count = n as u64 * w;
            let total_w = w as usize + hp.latent_size;
            let link_cap = DECODE_ROWS * (hp.width + hp.latent_size);
            // 4a. Launch async P2P copy of attn_out (`sub_part`) on SDMA copy engine.
            {
                let devs: Vec<&Backend> = self.shards.iter().map(|s| &s.gpu).collect();
                let parts: Vec<P> = self.shards.iter().map(|s| s.work.sub_part.base() as P).collect();
                let half_self: Vec<M> = self.shards.iter().map(|s| s.work.moe_ar_part.base()).collect();
                let half_inbox: Vec<M> = self.shards.iter().map(|s| s.work.moe_ar_sum.base()).collect();
                ops::muse_sum_half_start(&devs, &parts, &half_self, &half_inbox, attn_count)?;
            }
            // 4b. Compute routed_experts in parallel while attn_out transfers over PCIe!
            //     Writes routed_part directly into moe_ar_part[n*w..] (offset 24 MiB >= 12 MiB half_self).
            for shard in &mut self.shards {
                let lw = &shard.layers[&l];
                let tbl = lw.resident_table.as_ref().unwrap();
                shard.gpu.nemo_experts_grouped_device(
                    tbl.base(),
                    hp.experts as u64,
                    lw.expert_slot_bytes,
                    lw.expert_offsets,
                    lw.expert_kinds,
                    hp.latent_size as u64,
                    shard.expert_ff_share as u64,
                    n as u64,
                    hp.experts_used as u64,
                    shard.work.route_ids.base(),
                    Some(shard.work.route_weights.base()),
                    shard.work.latent.base(),
                    hp.latent_size as u64,
                    hp.relu_clamp,
                    shard.work.moe_product.base(),
                    shard.work.moe_ar_part.at(n * w as usize),
                    hp.latent_size as u64,
                    &shard.work.moe_tables,
                    shard.work.moe_gtok.base(),
                    shard.work.moe_gw.base(),
                )?;
            }
            // 4c. Finish attn_out AllReduce (already arrived!) and run fused post-attn HC write + pre-FFN HC read.
            {
                let devs: Vec<&Backend> = self.shards.iter().map(|s| &s.gpu).collect();
                let outs: Vec<M> = self.shards.iter().map(|s| s.work.sub_out.base()).collect();
                let half_self: Vec<P> = self.shards.iter().map(|s| s.work.moe_ar_part.base() as P).collect();
                let half_inbox: Vec<P> = self.shards.iter().map(|s| s.work.moe_ar_sum.base() as P).collect();
                ops::muse_sum_half_finish(&devs, &outs, &half_self, &half_inbox, attn_count)?;
            }
            for shard in &mut self.shards {
                let lw = &shard.layers[&l];
                shard.gpu.nemo_hc_write_read(
                    shard.work.streams.base(),
                    n as u64,
                    w,
                    lw.hc_attn_mix.base(),
                    lw.hc_attn_write.base(),
                    shard.work.sub_out.base(),
                    lw.hc_ffn_read.as_ref().unwrap().base(),
                    lw.ffn_norm.as_ref().unwrap().base(),
                    shard.work.ffn_in.base(),
                    None,
                    hp.rms_eps,
                )?;
                let up_sh = lw.ffn_up_shexp.as_ref().unwrap();
                let dn_sh = lw.ffn_down_shexp.as_ref().unwrap();
                linear_opt(&mut shard.gpu, up_sh, shard.work.ffn_in.base(), w, n as u64, shard.work.ffn_hidden.base(), up_sh.rows, &shard.work.scratch, half)?;
                shard.gpu.nemo_clamped_relu2(
                    shard.work.ffn_hidden.base(),
                    n as u64 * up_sh.rows,
                    hp.relu_clamp,
                    shard.work.ffn_hidden.base(),
                )?;
                linear_opt(&mut shard.gpu, dn_sh, shard.work.ffn_hidden.base(), dn_sh.cols, n as u64, shard.work.moe_ar_part.base(), w, &shard.work.scratch, half)?;
            }
            // 5b. Single combined direct-P2P AllReduce for [shared_out (n*w), routed_part (n*768)]!
            sum_shards(&mut self.shards, linked, link_cap, n, total_w, half, |s| {
                (s.work.moe_ar_part.base() as P, s.work.moe_ar_sum.base())
            })?;
            for shard in &mut self.shards {
                let lw = &shard.layers[&l];
                shard.gpu.rms_norm(
                    shard.work.moe_ar_sum.at(n * w as usize) as P,
                    lw.ffn_routed_norm.as_ref().unwrap(),
                    n as u64,
                    hp.latent_size as u64,
                    hp.rms_eps,
                    shard.work.routed_normed.base(),
                )?;
                let lat_up = lw.ffn_latent_up.as_ref().unwrap();
                linear_opt(&mut shard.gpu, lat_up, shard.work.routed_normed.base(), hp.latent_size as u64, n as u64, shard.work.routed_up.base(), w, &shard.work.scratch, half)?;
                shard.gpu.add(shard.work.routed_up.base(), attn_count, shard.work.moe_ar_sum.base())?;
            }
            return self.finish_layer_hc_write(l, next_l, n, false, |s| s.work.moe_ar_sum.base() as P);
        }

        let link_cap = DECODE_ROWS * (hp.width + hp.latent_size);
        if multi && !use_part {
            sum_shards(&mut self.shards, linked, link_cap, n, w as usize, half, |s| (s.work.sub_part.base() as P, s.work.sub_out.base()))?;
        }

        // 4 & 5. Post-attention HC write fused with next HC read + FFN sublayer (None / Dense / Shortcut Latent MoE).
        match hp.layers[l].ffn {
            FfnKind::None => {
                if use_part {
                    self.finish_layer_hc_write_part(l, next_l, n, true, 0, |s| s.work.sub_part.base() as P, None)
                } else {
                    self.finish_layer_hc_write(l, next_l, n, true, |s| s.work.sub_out.base() as P)
                }
            }
            FfnKind::Dense { .. } => {
                for shard in &mut self.shards {
                    let lw = &shard.layers[&l];
                    if use_part {
                        shard.gpu.nemo_hc_write_read_part(
                            0,
                            shard.work.streams.base(),
                            n as u64,
                            w,
                            lw.hc_attn_mix.base(),
                            lw.hc_attn_write.base(),
                            shard.work.sub_part.base(),
                            None,
                            lw.hc_ffn_read.as_ref().unwrap().base(),
                            lw.ffn_norm.as_ref().unwrap().base(),
                            shard.work.ffn_in.base(),
                            None,
                            hp.rms_eps,
                        )?;
                    } else {
                        shard.gpu.nemo_hc_write_read(
                            shard.work.streams.base(),
                            n as u64,
                            w,
                            lw.hc_attn_mix.base(),
                            lw.hc_attn_write.base(),
                            shard.work.sub_out.base(),
                            lw.hc_ffn_read.as_ref().unwrap().base(),
                            lw.ffn_norm.as_ref().unwrap().base(),
                            shard.work.ffn_in.base(),
                            None,
                            hp.rms_eps,
                        )?;
                    }
                    let up = lw.ffn_up.as_ref().unwrap();
                    let dn = lw.ffn_down.as_ref().unwrap();
                    linear_opt_relu2(&mut shard.gpu, up, shard.work.ffn_in.base(), w, n as u64, shard.work.ffn_hidden.base(), up.rows, hp.relu_clamp, &shard.work.scratch, half)?;
                    if use_part {
                        shard.gpu.linear_send(
                            0,
                            &dn.buffer,
                            dn.kind,
                            dn.rows,
                            dn.cols,
                            shard.work.ffn_hidden.base(),
                            n as u64,
                            shard.work.sub_part.base(),
                        )?;
                    } else {
                        let dst = if multi { shard.work.sub_part.base() } else { shard.work.sub_out.base() };
                        linear_opt(&mut shard.gpu, dn, shard.work.ffn_hidden.base(), dn.cols, n as u64, dst, w, &shard.work.scratch, half)?;
                    }
                }
                if use_part {
                    self.finish_layer_hc_write_part(l, next_l, n, false, 0, |s| s.work.sub_part.base() as P, None)
                } else {
                    if multi {
                        sum_shards(&mut self.shards, linked, link_cap, n, w as usize, half, |s| (s.work.sub_part.base() as P, s.work.sub_out.base()))?;
                    }
                    self.finish_layer_hc_write(l, next_l, n, false, |s| s.work.sub_out.base() as P)
                }
            }
            FfnKind::Moe { .. } => {
                // Zero-link_sum dual-channel PartLink decode/verify pipeline for TP=2 resident MoE:
                //   ch 0: attn_output -> hc_write_read_part(0); then ffn_down_shexp sends on ch 0
                //         and transfers over PCIe 100% hidden behind routed_experts + routed_norm + latent_up!
                //   ch 1: routed_experts down epilogue streams 768-dim routed_part on ch 1 -> nemo_rms_norm_part(1)!
                //   ch 0: finish_layer_hc_write_part(0, shared_out, Some(routed_up)) consumes already-arrived
                //         shared_out + routed_up in registers with zero link_sum and zero tm_add_kernel!
                if use_part && self.shards[0].resident_experts {
                    for shard in &mut self.shards {
                        let lw = &shard.layers[&l];
                        shard.gpu.nemo_hc_write_read_part(
                            0,
                            shard.work.streams.base(),
                            n as u64,
                            w,
                            lw.hc_attn_mix.base(),
                            lw.hc_attn_write.base(),
                            shard.work.sub_part.base(),
                            None,
                            lw.hc_ffn_read.as_ref().unwrap().base(),
                            lw.ffn_norm.as_ref().unwrap().base(),
                            shard.work.ffn_in.base(),
                            None,
                            hp.rms_eps,
                        )?;
                        let up_sh = lw.ffn_up_shexp.as_ref().unwrap();
                        let dn_sh = lw.ffn_down_shexp.as_ref().unwrap();
                        linear_opt_relu2(&mut shard.gpu, up_sh, shard.work.ffn_in.base(), w, n as u64, shard.work.ffn_hidden.base(), up_sh.rows, hp.relu_clamp, &shard.work.scratch, half)?;
                        shard.gpu.linear_send(
                            0,
                            &dn_sh.buffer,
                            dn_sh.kind,
                            dn_sh.rows,
                            dn_sh.cols,
                            shard.work.ffn_hidden.base(),
                            n as u64,
                            shard.work.shared_out.base(),
                        )?;
                    }
                    if let Some(share) = deferred_route_part.take() {
                        for (idx, shard) in self.shards.iter_mut().enumerate() {
                            let lw = &shard.layers[&l];
                            let bias = lw.exp_probs_b.as_ref().unwrap();
                            shard.gpu.nemo_route_part(
                                2,
                                idx as u32,
                                shard.work.router_logits.base(),
                                Some(bias.base()),
                                n as u64,
                                share,
                                hp.experts_used as u64,
                                1,
                                hp.route_normalize,
                                hp.route_scale,
                                shard.work.route_ids.base(),
                                shard.work.route_weights.base(),
                            )?;
                        }
                    }
                    for shard in &mut self.shards {
                        let lw = &shard.layers[&l];
                        let tbl = lw.resident_table.as_ref().unwrap();
                        let send_split = sd_nemo_moe_split {
                            ffn_first: 0,
                            ffn_rows: shard.expert_ff_share as u64,
                            hidden_first: 0,
                            hidden_rows: hp.latent_size as u64,
                            stages: 3,
                            send: 2, // channel 1
                        };
                        shard.gpu.nemo_experts_2role(
                            None,
                            Some((tbl.base(), hp.experts as u64, shard.work.route_ids.base())),
                            lw.expert_slot_bytes,
                            lw.expert_offsets,
                            lw.expert_kinds,
                            hp.latent_size as u64,
                            shard.expert_ff_share as u64,
                            n as u64,
                            hp.experts_used as u64,
                            shard.work.latent.base(),
                            hp.latent_size as u64,
                            Some(shard.work.route_weights.base()),
                            hp.relu_clamp,
                            false,
                            shard.work.moe_product.base(),
                            shard.work.routed_part.base(),
                            hp.latent_size as u64,
                            Some(send_split),
                        )?;
                    }
                    for shard in &mut self.shards {
                        let lw = &shard.layers[&l];
                        shard.gpu.nemo_rms_norm_part(
                            1,
                            shard.work.routed_part.base(),
                            lw.ffn_routed_norm.as_ref().unwrap(),
                            n as u64,
                            hp.latent_size as u64,
                            hp.rms_eps,
                            shard.work.routed_normed.base(),
                        )?;
                        let lat_up = lw.ffn_latent_up.as_ref().unwrap();
                        linear_opt(&mut shard.gpu, lat_up, shard.work.routed_normed.base(), hp.latent_size as u64, n as u64, shard.work.routed_up.base(), w, &shard.work.scratch, half)?;
                    }
                    return self.finish_layer_hc_write_part(
                        l,
                        next_l,
                        n,
                        false,
                        0,
                        |s| s.work.shared_out.base() as P,
                        Some(&|s| s.work.routed_up.base() as P),
                    );
                }

                // Pack [shared_out (n*width), routed_part (n*768)] into one contiguous buffer so
                // both reduce in ONE single PCIe AllReduce instead of two, then both shards compute
                // routed_norm -> latent_up + shared_sum in parallel.
                let ar_elems = n * (w as usize + hp.latent_size);
                let combined_ar = multi && if is_decode {
                    linked && ar_elems <= link_cap
                } else {
                    half && self.shards.iter().all(|s| s.work.scratch.bytes >= (ar_elems * 2) as u64)
                };

                // 5a. Fused post-attention HC write + pre-FFN HC read + Shared expert.
                for shard in &mut self.shards {
                    let lw = &shard.layers[&l];
                    shard.gpu.nemo_hc_write_read(
                        shard.work.streams.base(),
                        n as u64,
                        w,
                        lw.hc_attn_mix.base(),
                        lw.hc_attn_write.base(),
                        shard.work.sub_out.base(),
                        lw.hc_ffn_read.as_ref().unwrap().base(),
                        lw.ffn_norm.as_ref().unwrap().base(),
                        shard.work.ffn_in.base(),
                        None,
                        hp.rms_eps,
                    )?;
                    let up_sh = lw.ffn_up_shexp.as_ref().unwrap();
                    let dn_sh = lw.ffn_down_shexp.as_ref().unwrap();
                    linear_opt_relu2(&mut shard.gpu, up_sh, shard.work.ffn_in.base(), w, n as u64, shard.work.ffn_hidden.base(), up_sh.rows, hp.relu_clamp, &shard.work.scratch, half)?;
                    let shared_dst = if combined_ar { shard.work.moe_ar_part.base() } else { shard.work.shared_out.base() };
                    linear_opt(&mut shard.gpu, dn_sh, shard.work.ffn_hidden.base(), dn_sh.cols, n as u64, shared_dst, w, &shard.work.scratch, half)?;
                }

                // 5b. Routed experts in 768-dim latent space.
                if self.shards[0].resident_experts && is_decode {
                    // Full-VRAM resident decode: ZERO host readbacks!
                    for shard in &mut self.shards {
                        let lw = &shard.layers[&l];
                        let tbl = lw.resident_table.as_ref().unwrap();
                        let dst = if combined_ar {
                            shard.work.moe_ar_part.at(n * w as usize)
                        } else if multi {
                            shard.work.routed_part.base()
                        } else {
                            shard.work.routed_sum.base()
                        };
                        shard.gpu.nemo_experts_2role(
                            None,
                            Some((tbl.base(), hp.experts as u64, shard.work.route_ids.base())),
                            lw.expert_slot_bytes,
                            lw.expert_offsets,
                            lw.expert_kinds,
                            hp.latent_size as u64,
                            shard.expert_ff_share as u64,
                            n as u64,
                            hp.experts_used as u64,
                            shard.work.latent.base(),
                            hp.latent_size as u64,
                            Some(shard.work.route_weights.base()),
                            hp.relu_clamp,
                            false,
                            shard.work.moe_product.base(),
                            dst,
                            hp.latent_size as u64,
                            None,
                        )?;
                    }
                } else if is_decode {
                    // Single-GPU streaming decode: experts were prefetched BEFORE GDP/MQA!
                    let routes = match prefetched_routes {
                        Some(r) => r,
                        None => {
                            let mut r = vec![0i32; n * hp.experts_used];
                            let s0 = &mut self.shards[0];
                            s0.gpu.read_buffer(&s0.work.route_ids, 0, &mut r)?;
                            r
                        }
                    };
                    let unique: Vec<usize> = routes.iter().map(|&e| e as usize).collect::<BTreeSet<_>>().into_iter().collect();
                    let shard = &mut self.shards[0];
                    let lw = &shard.layers[&l];
                    let store = shard.experts.as_mut().unwrap();
                    let slots = store.acquire(&mut shard.gpu, l, &unique)?;
                    let bases: Vec<u64> = routes
                        .iter()
                        .map(|&e| slots[unique.binary_search(&(e as usize)).unwrap()].base() as u64)
                        .collect();
                    shard.gpu.nemo_experts_2role(
                        Some(&bases),
                        None,
                        lw.expert_slot_bytes,
                        lw.expert_offsets,
                        lw.expert_kinds,
                        hp.latent_size as u64,
                        shard.expert_ff_share as u64,
                        n as u64,
                        hp.experts_used as u64,
                        shard.work.latent.base(),
                        hp.latent_size as u64,
                        Some(shard.work.route_weights.base()),
                        hp.relu_clamp,
                        false,
                        shard.work.moe_product.base(),
                        shard.work.routed_sum.base(),
                        hp.latent_size as u64,
                        None,
                    )?;
                    store.release(&mut shard.gpu)?;
                } else if self.shards[0].resident_experts {
                    // Resident prefill: 100% GPU-side route grouping + WMMA + deterministic reduction
                    // (ZERO host readback, ZERO CPU grouping, ZERO H2D metadata upload!).
                    for shard in &mut self.shards {
                        let lw = &shard.layers[&l];
                        let tbl = lw.resident_table.as_ref().unwrap();
                        let dst = if combined_ar {
                            shard.work.moe_ar_part.at(n * w as usize)
                        } else if multi {
                            shard.work.routed_part.base()
                        } else {
                            shard.work.routed_sum.base()
                        };
                        shard.gpu.nemo_experts_grouped_device(
                            tbl.base(),
                            hp.experts as u64,
                            lw.expert_slot_bytes,
                            lw.expert_offsets,
                            lw.expert_kinds,
                            hp.latent_size as u64,
                            shard.expert_ff_share as u64,
                            n as u64,
                            hp.experts_used as u64,
                            shard.work.route_ids.base(),
                            Some(shard.work.route_weights.base()),
                            shard.work.latent.base(),
                            hp.latent_size as u64,
                            hp.relu_clamp,
                            shard.work.moe_product.base(),
                            dst,
                            hp.latent_size as u64,
                            &shard.work.moe_tables,
                            shard.work.moe_gtok.base(),
                            shard.work.moe_gw.base(),
                        )?;
                    }
                } else {
                    // Streaming prefill (n > DECODE_ROWS): host-grouped wave-streamed execution.
                    let mut route_ids = vec![0i32; n * hp.experts_used];
                    let mut route_w = vec![0.0f32; n * hp.experts_used];
                    {
                        let s0 = &mut self.shards[0];
                        s0.gpu.read_buffer(&s0.work.route_ids, 0, &mut route_ids)?;
                        s0.gpu.read_buffer(&s0.work.route_weights, 0, &mut route_w)?;
                    }

                    // Group routes by expert id in a flat Vec (avoids BTreeMap overhead on 16K routes/layer).
                    let mut by_expert: Vec<Vec<(i32, f32)>> = vec![Vec::new(); hp.experts];
                    for tok in 0..n {
                        for k in 0..hp.experts_used {
                            let idx = tok * hp.experts_used + k;
                            by_expert[route_ids[idx] as usize].push((tok as i32, route_w[idx]));
                        }
                    }
                    let active_experts: Vec<usize> = by_expert
                        .iter()
                        .enumerate()
                        .filter_map(|(e, list)| (!list.is_empty()).then_some(e))
                        .collect();

                    for shard in &mut self.shards {
                        let dst_buf = if multi { &shard.work.routed_part } else { &shard.work.routed_sum };
                        shard.gpu.zero(dst_buf)?;
                        let lw = &shard.layers[&l];
                        let store = shard.experts.as_mut().unwrap();
                        let wave_cap = if shard.resident_experts {
                            active_experts.len().max(1)
                        } else {
                            store.capacity().0.clamp(16, 64)
                        };
                        let was_streaming = !shard.resident_experts;
                        if was_streaming {
                            store.set_streaming(&mut shard.gpu, true)?;
                        }
                        let waves: Vec<&[usize]> = active_experts.chunks(wave_cap).collect();
                        for (wi, wave) in waves.iter().enumerate() {
                            if was_streaming && wi + 1 < waves.len() {
                                store.prefetch(&mut shard.gpu, l, waves[wi + 1], true)?;
                            }
                            let mut g_bases = Vec::with_capacity(wave.len());
                            let mut g_firsts = Vec::with_capacity(wave.len());
                            let mut g_counts = Vec::with_capacity(wave.len());
                            let mut g_toks = Vec::new();
                            let mut g_ws = Vec::new();

                            let slots = if shard.resident_experts {
                                let (bases, _) = store
                                    .resident_bases(l, wave)
                                    .ok_or_else(|| format!("missing resident experts in layer {l}"))?;
                                for (&e, base) in wave.iter().zip(bases) {
                                    let list = &by_expert[e];
                                    g_bases.push(base);
                                    g_firsts.push(g_toks.len() as u32);
                                    g_counts.push(list.len() as u32);
                                    for &(t, w_val) in list {
                                        g_toks.push(t);
                                        g_ws.push(w_val);
                                    }
                                }
                                None
                            } else {
                                let acquired = store.acquire(&mut shard.gpu, l, wave)?;
                                for (&e, slot) in wave.iter().zip(&acquired) {
                                    let list = &by_expert[e];
                                    g_bases.push(slot.base() as u64);
                                    g_firsts.push(g_toks.len() as u32);
                                    g_counts.push(list.len() as u32);
                                    for &(t, w_val) in list {
                                        g_toks.push(t);
                                        g_ws.push(w_val);
                                    }
                                }
                                Some(acquired)
                            };

                            let total_r = g_toks.len();
                            shard.gpu.write_buffer(&shard.work.moe_gtok, 0, &g_toks)?;
                            shard.gpu.write_buffer(&shard.work.moe_gw, 0, &g_ws)?;
                            let dst_ptr = if multi { shard.work.routed_part.base() } else { shard.work.routed_sum.base() };
                            shard.gpu.nemo_experts_grouped(
                                &g_bases,
                                &g_firsts,
                                &g_counts,
                                lw.expert_slot_bytes,
                                lw.expert_offsets,
                                lw.expert_kinds,
                                hp.latent_size as u64,
                                shard.expert_ff_share as u64,
                                total_r as u64,
                                shard.work.moe_gtok.base(),
                                Some(shard.work.moe_gw.base()),
                                shard.work.latent.base(),
                                hp.latent_size as u64,
                                hp.relu_clamp,
                                shard.work.moe_product.base(),
                                dst_ptr,
                                hp.latent_size as u64,
                                &shard.work.moe_tables,
                                None,
                            )?;
                            if slots.is_some() {
                                store.release(&mut shard.gpu)?;
                            }
                        }
                        if was_streaming {
                            store.set_streaming(&mut shard.gpu, false)?;
                        }
                    }
                }

                if combined_ar {
                    // Single combined PCIe AllReduce for [shared_out (n*width), routed_part (n*768)]!
                    let total_w = w as usize + hp.latent_size;
                    sum_shards(&mut self.shards, linked, link_cap, n, total_w, half, |s| {
                        (s.work.moe_ar_part.base() as P, s.work.moe_ar_sum.base())
                    })?;
                    // Both shards run routed_norm -> latent_up + shared_sum -> HC write in parallel.
                    for shard in &mut self.shards {
                        let lw = &shard.layers[&l];
                        shard.gpu.rms_norm(
                            shard.work.moe_ar_sum.at(n * w as usize) as P,
                            lw.ffn_routed_norm.as_ref().unwrap(),
                            n as u64,
                            hp.latent_size as u64,
                            hp.rms_eps,
                            shard.work.routed_normed.base(),
                        )?;
                        let lat_up = lw.ffn_latent_up.as_ref().unwrap();
                        linear_opt(&mut shard.gpu, lat_up, shard.work.routed_normed.base(), hp.latent_size as u64, n as u64, shard.work.routed_up.base(), w, &shard.work.scratch, half)?;
                        shard.gpu.add(shard.work.routed_up.base(), n as u64 * w, shard.work.moe_ar_sum.base())?;
                    }
                    return self.finish_layer_hc_write(l, next_l, n, false, |s| s.work.moe_ar_sum.base() as P);
                }

                // 5c. All-reduce routed [n, 768] across TP shards (only 3 KiB on decode!).
                if multi {
                    sum_shards(&mut self.shards, linked, link_cap, n, hp.latent_size, half, |s| (s.work.routed_part.base() as P, s.work.routed_sum.base()))?;
                }

                // 5d. routed_norm (768) -> latent_up (768 -> 3072) + shared_out -> HC write.
                for (idx, shard) in self.shards.iter_mut().enumerate() {
                    let lw = &shard.layers[&l];
                    if !multi || idx == 0 {
                        shard.gpu.rms_norm(
                            shard.work.routed_sum.base(),
                            lw.ffn_routed_norm.as_ref().unwrap(),
                            n as u64,
                            hp.latent_size as u64,
                            hp.rms_eps,
                            shard.work.routed_normed.base(),
                        )?;
                        let lat_up = lw.ffn_latent_up.as_ref().unwrap();
                        linear_opt(&mut shard.gpu, lat_up, shard.work.routed_normed.base(), hp.latent_size as u64, n as u64, shard.work.routed_up.base(), w, &shard.work.scratch, half)?;
                        // Add routed_up into shared_out on shard 0 so one sum_devices combines
                        // every shard's partial shared_out + routed_up into sub_out!
                        shard.gpu.add(shard.work.routed_up.base(), n as u64 * w, shard.work.shared_out.base())?;
                    }
                }
                if multi {
                    sum_shards(&mut self.shards, linked, link_cap, n, w as usize, half, |s| (s.work.shared_out.base() as P, s.work.sub_out.base()))?;
                }
                self.finish_layer_hc_write(l, next_l, n, false, |s| {
                    if multi { s.work.sub_out.base() as P } else { s.work.shared_out.base() as P }
                })
            }
        }
    }

    pub fn snapshot(&mut self) -> Result<Snapshot> {
        self.snapshot_with_base(None)
    }

    pub fn snapshot_with_base(&mut self, base: Option<&Snapshot>) -> Result<Snapshot> {
        let pos = self.position;
        let gdp_layers: Vec<usize> = self.shards[0].gdp.keys().copied().collect();
        let mqa_layers: Vec<usize> = self.shards[0].mqa.keys().copied().collect();

        let mut gdp = Vec::with_capacity(gdp_layers.len());
        for l in gdp_layers {
            let mut per_shard = Vec::with_capacity(self.shards.len());
            for shard in &mut self.shards {
                let st = &shard.gdp[&l];
                let mut sb = vec![0u8; st.state.bytes as usize];
                let mut cb = vec![0u8; st.conv_history.bytes as usize];
                shard.gpu.read_buffer(&st.state, 0, &mut sb)?;
                shard.gpu.read_buffer(&st.conv_history, 0, &mut cb)?;
                per_shard.push((sb, cb));
            }
            gdp.push(per_shard);
        }

        let base_ok = base.filter(|b| {
            b.lineage != 0
                && b.lineage == self.lineage
                && b.position <= pos
                && b.mqa.len() == mqa_layers.len()
                && self.history.starts_with(&b.history)
        });
        let kv_rb = self.hp.head_dim * 2;
        let ik_rb = self.hp.index_dim * 2;
        let mut mqa = Vec::with_capacity(mqa_layers.len());
        let shard0 = &mut self.shards[0];
        for (mi, l) in mqa_layers.into_iter().enumerate() {
            let st = &shard0.mqa[&l];
            let base_mqa = base_ok.map(|b| &b.mqa[mi]);
            let kb = MqaBuf::capture_incremental(&st.k_cache, &mut shard0.gpu, pos, kv_rb, base_mqa.map(|m| &m.0))?;
            let vb = MqaBuf::capture_incremental(&st.v_cache, &mut shard0.gpu, pos, kv_rb, base_mqa.map(|m| &m.1))?;
            let ikb = MqaBuf::capture_incremental(&st.idx_k_cache, &mut shard0.gpu, pos, ik_rb, base_mqa.map(|m| &m.2))?;
            mqa.push((kb, vb, ikb));
        }

        let mtp = if self.mtp.is_some() {
            if self.mtp.as_ref().unwrap().has_pending_ingest() {
                let pend_toks = self.mtp.as_ref().unwrap().pending_ingest_tokens_clone();
                let pend_embds = self.decode_embeddings(&pend_toks)?;
                let ctx_limit = self.active_context_limit();
                let mtp_mut = self.mtp.as_mut().unwrap();
                mtp_mut.flush_pending_ingest(
                    &mut self.shards,
                    self.linked,
                    self.part_linked,
                    &self.hp,
                    ctx_limit,
                    &pend_embds,
                    self.settings.half_gemm,
                )?;
            }
            Some(self.mtp.as_ref().unwrap().snapshot(&mut self.shards, &self.hp)?)
        } else {
            None
        };

        Ok(Snapshot {
            lineage: self.lineage,
            position: pos,
            history: self.history.clone(),
            gdp,
            mqa,
            mtp,
        })
    }

    pub fn restore(&mut self, snap: &Snapshot) -> Result<()> {
        let gdp_layers: Vec<usize> = self.shards[0].gdp.keys().copied().collect();
        let mqa_layers: Vec<usize> = self.shards[0].mqa.keys().copied().collect();
        if snap.gdp.len() != gdp_layers.len() || snap.mqa.len() != mqa_layers.len() {
            return Err("nemochonk snapshot layer count mismatch".into());
        }
        if snap.position > self.active_context_limit() {
            return Err("nemochonk snapshot position exceeds context".into());
        }
        let same_lineage_rewind = snap.lineage != 0
            && snap.lineage == self.lineage
            && snap.position <= self.position
            && self.history.starts_with(&snap.history);
        for (idx, l) in gdp_layers.into_iter().enumerate() {
            if snap.gdp[idx].len() != self.shards.len() {
                return Err("nemochonk snapshot TP shard count mismatch".into());
            }
            for (si, shard) in self.shards.iter_mut().enumerate() {
                let st = &shard.gdp[&l];
                let (sb, cb) = &snap.gdp[idx][si];
                shard.gpu.write_buffer(&st.state, 0, sb)?;
                shard.gpu.write_buffer(&st.conv_history, 0, cb)?;
            }
        }
        if !same_lineage_rewind {
            for (idx, l) in mqa_layers.into_iter().enumerate() {
                let (kb, vb, ikb) = &snap.mqa[idx];
                for shard in &mut self.shards {
                    let st = &shard.mqa[&l];
                    kb.for_each_chunk(|off, data| st.k_cache.write_range(&mut shard.gpu, off, data))?;
                    vb.for_each_chunk(|off, data| st.v_cache.write_range(&mut shard.gpu, off, data))?;
                    ikb.for_each_chunk(|off, data| st.idx_k_cache.write_range(&mut shard.gpu, off, data))?;
                }
            }
            self.lineage = if snap.lineage != 0 {
                snap.lineage
            } else {
                NEXT_LINEAGE.fetch_add(1, Ordering::Relaxed)
            };
        }
        self.position = snap.position;
        self.history = snap.history.clone();
        self.last_verify_base = None;
        self.last_verify_tokens.clear();
        self.last_batch_rows = 0;
        self.batch_rewinds.clear();
        if let Some(mtp) = self.mtp.as_mut() {
            match &snap.mtp {
                Some(ms) => mtp.restore(&mut self.shards, ms)?,
                None => mtp.reset(&mut self.shards),
            }
        }
        Ok(())
    }

    pub fn counts(&self) -> (u64, u64, u64) {
        self.shards
            .iter()
            .filter_map(|s| s.experts.as_ref().map(DeviceExperts::counts))
            .fold((0, 0, 0), |a, c| (a.0 + c.hits, a.1 + c.host_hits, a.2 + c.drive_reads))
    }

    pub fn store_counts(&self) -> Option<Counts> {
        self.shards
            .iter()
            .filter_map(|s| s.experts.as_ref().map(DeviceExperts::counts))
            .reduce(|a, b| a + b)
    }

    pub fn contents(&self) -> Contents {
        self.shards
            .first()
            .and_then(|s| s.experts.as_ref())
            .map(DeviceExperts::contents)
            .unwrap_or_default()
    }

    /// How many passes used each expert since the start, as the store counts them. None where every expert is resident: the passes take them
    /// without the store, which then counted their load alone.
    pub fn expert_uses(&self) -> Vec<(usize, usize, u32)> {
        self.shards.first().filter(|shard| !shard.resident_experts).and_then(|shard| shard.experts.as_ref()).map(DeviceExperts::uses).unwrap_or_default()
    }

    /// The page-locked host bytes of the devices' expert stores.
    pub fn expert_host_bytes(&self) -> u64 {
        self.shards.iter().filter_map(|shard| shard.experts.as_ref()).map(|experts| experts.host_memory().2).sum()
    }

    pub fn warm(&mut self, vram: &[(usize, usize)], host: &[(usize, usize)]) -> Result<(usize, usize, usize)> {
        if self.shards.first().is_none_or(|s| s.resident_experts || s.experts.is_none()) {
            return Ok((0, vram.len(), host.len()));
        }
        let shard = &mut self.shards[0];
        let store = shard.experts.as_mut().unwrap();
        store.warm(&mut shard.gpu, vram, host)
    }

    pub fn poll(&mut self) -> Result<usize> {
        let mut inflight = 0usize;
        for shard in &mut self.shards {
            if let Some(store) = shard.experts.as_mut() {
                inflight += store.poll(&mut shard.gpu)?;
            }
        }
        Ok(inflight)
    }

    pub fn settle(&mut self) -> Result<()> {
        for shard in &mut self.shards {
            if let Some(store) = shard.experts.as_mut() {
                store.settle(&mut shard.gpu)?;
            }
        }
        Ok(())
    }

    pub fn make_room(&mut self) -> Result<bool> {
        let mut ready = true;
        for shard in &mut self.shards {
            if let Some(store) = shard.experts.as_mut() {
                if !shard.resident_experts {
                    ready &= store.make_room(&mut shard.gpu, 4, 4)?;
                }
            }
        }
        Ok(ready)
    }

    pub fn tend_memory(&mut self) -> Result<()> {
        let Some(avail) = crate::host::effective_available_bytes() else {
            return Ok(());
        };
        if avail >= crate::host::TEND_FLOOR_BYTES {
            return Ok(());
        }
        let streaming_shards = self
            .shards
            .iter()
            .filter(|s| s.experts.is_some() && !s.resident_experts)
            .count()
            .max(1) as u64;
        let need = crate::host::TEND_TARGET_BYTES
            .saturating_sub(avail)
            .div_ceil(streaming_shards);
        for shard in &mut self.shards {
            if let Some(store) = shard.experts.as_mut() {
                if !shard.resident_experts {
                    let _ = store.give_back(&mut shard.gpu, need)?;
                }
            }
        }
        Ok(())
    }

    pub fn devices_per_expert(&self) -> usize {
        self.shards.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn paged_mqa_snapshot_wire_roundtrip() {
        let rows = MQA_PAGE_ROWS + 37;
        let kv_rb = 16usize;
        let ik_rb = 8usize;
        let k_data: Vec<u8> = (0..rows * kv_rb).map(|i| (i.wrapping_mul(31) & 0xff) as u8).collect();
        let v_data: Vec<u8> = (0..rows * kv_rb).map(|i| (i.wrapping_mul(17) & 0xff) as u8).collect();
        let ik_data: Vec<u8> = (0..rows * ik_rb).map(|i| (i.wrapping_mul(13) & 0xff) as u8).collect();
        let snap = Snapshot {
            lineage: 7,
            position: rows,
            history: (0..rows as u32).collect(),
            gdp: vec![vec![(vec![1u8, 2, 3, 4], vec![5u8, 6, 7, 8])]],
            mqa: vec![(
                MqaBuf::from_flat(k_data.clone(), rows, kv_rb),
                MqaBuf::from_flat(v_data.clone(), rows, kv_rb),
                MqaBuf::from_flat(ik_data.clone(), rows, ik_rb),
            )],
            mtp: None,
        };
        assert_eq!(snap.mqa[0].0.pages.len(), 1);
        assert_eq!(snap.mqa[0].0.tail.len(), 37 * kv_rb);
        let wire = snap.to_bytes().expect("serialize");
        let back = Snapshot::from_bytes(&wire).expect("deserialize");
        assert_eq!(back.position, rows);
        assert_eq!(back.lineage, 0);
        assert_eq!(back.history, snap.history);
        assert_eq!(back.gdp, snap.gdp);
        assert_eq!(back.mqa[0].0.pages.len(), 1);
        let mut flat_k = Vec::new();
        back.mqa[0].0.extend_into(&mut flat_k);
        assert_eq!(flat_k, k_data);
        let mut flat_v = Vec::new();
        back.mqa[0].1.extend_into(&mut flat_v);
        assert_eq!(flat_v, v_data);
        let mut flat_ik = Vec::new();
        back.mqa[0].2.extend_into(&mut flat_ik);
        assert_eq!(flat_ik, ik_data);
    }

    #[test]
    fn snapshot_from_bytes_rejects_forged_counts_and_indivisible_mqa() {
        let mut bad = Vec::new();
        bad.extend_from_slice(b"NEMO1\0\0\0");
        bad.extend_from_slice(&1u64.to_le_bytes());
        bad.extend_from_slice(&u64::MAX.to_le_bytes()); // forged huge hlen
        assert!(Snapshot::from_bytes(&bad).is_err());

        // Valid header + 1 MQA layer whose k length (5 bytes) is not divisible by position (3).
        let mut indiv = Vec::new();
        indiv.extend_from_slice(b"NEMO1\0\0\0");
        indiv.extend_from_slice(&3u64.to_le_bytes()); // position = 3
        indiv.extend_from_slice(&0u64.to_le_bytes()); // hlen = 0
        indiv.extend_from_slice(&0u64.to_le_bytes()); // gdp_layers = 0
        indiv.extend_from_slice(&1u64.to_le_bytes()); // mqa_layers = 1
        indiv.extend_from_slice(&5u64.to_le_bytes()); // kl = 5 (5 % 3 != 0)
        indiv.extend_from_slice(&[0u8; 5]);
        indiv.extend_from_slice(&0u64.to_le_bytes());
        indiv.extend_from_slice(&0u64.to_le_bytes());
        assert!(Snapshot::from_bytes(&indiv).is_err());
    }

    #[test]
    fn e2_graph_cache_promotes_at_seen2_evicts_lru_and_isolates_bit63() {
        let mut cache = E2GraphCache::default();
        let make_key = |a: usize, b: usize, c: usize, d: usize, bkt: usize| E2GraphKey {
            slots: vec![(a, 1, bkt), (b, 1, bkt), (c, 1, bkt), (d, 2, bkt)],
        };

        // 4+ slots unique keys, promoted only after 2 eager runs (3rd pass captures).
        let k0 = make_key(0, 1, 2, 3, 0);
        assert!(cache.lookup(&k0).is_none());
        assert!(!cache.should_capture(&k0)); // eager #1
        assert!(!cache.should_capture(&k0)); // eager #2
        assert!(cache.should_capture(&k0));  // ready on 3rd pass
        let id0 = cache.reserve_id();
        assert_eq!(id0, 0);
        assert_ne!(E2GraphCache::phys_key(id0) & E2_GRAPH_KEY_BIT, 0);
        cache.insert(k0.clone(), id0);
        assert_eq!(cache.lookup(&k0), Some(E2GraphCache::phys_key(0)));

        // Fill all MAX_E2_GRAPHS entries (k0..k15), then touch k0 so k1 becomes LRU victim.
        let mut keys = vec![k0.clone()];
        for i in 1..MAX_E2_GRAPHS {
            let ki = make_key(0, 1, 2, 3, i);
            let id = cache.reserve_id();
            assert_eq!(id, i as u64);
            cache.insert(ki.clone(), id);
            keys.push(ki);
        }
        assert_eq!(cache.entries.len(), MAX_E2_GRAPHS);
        assert!(cache.lookup(&keys[0]).is_some()); // touch k0; k1 is now oldest

        // Reserving when full immediately evicts LRU victim k1 (and clears its `seen` entry so
        // it must earn 2 eager runs before re-capturing, preventing 3+ slot thrashing).
        let evicted_id = cache.reserve_id();
        assert_eq!(evicted_id, 1);
        assert!(cache.lookup(&keys[1]).is_none());
        assert!(!cache.should_capture(&keys[1])); // eager #1 after eviction
        assert!(!cache.should_capture(&keys[1])); // eager #2 after eviction
        assert!(cache.should_capture(&keys[1]));  // ready on 3rd pass
        // Recycling returns the ID cleanly to the next reserve_id().
        cache.recycle_id(evicted_id);
        assert_eq!(cache.reserve_id(), 1);
        let k_new = make_key(3, 2, 1, 0, 99);
        cache.insert(k_new.clone(), 1);
        assert_eq!(cache.lookup(&k_new), Some(E2GraphCache::phys_key(1)));

        // Invalidate removes entry and recycles its physical ID.
        cache.invalidate(&k_new);
        assert!(cache.lookup(&k_new).is_none());
        assert_eq!(cache.reserve_id(), 1);

        // Seen map stays bounded by MAX_SEEN_KEYS.
        cache.clear();
        for i in 0..(MAX_SEEN_KEYS + 32) {
            let k = make_key(0, 1, 2, 3, i);
            assert!(!cache.should_capture(&k));
            assert!(cache.seen.len() <= MAX_SEEN_KEYS);
        }
    }

    #[test]
    fn e2_pre_backup_vram_and_fixed_split_idx_groups_clamping() {
        let gdp_layers = 18usize;
        let gdp_bytes = 20u64 << 20; // ~20 MiB/GPU on TP=2
        let tbl_bytes = (gdp_layers * 4 * 8) as u64;

        // TP=1 (no PartLink): zero pre-backup VRAM overhead regardless of MTP.
        assert_eq!(pre_backup_vram_formula(false, true, gdp_layers, gdp_bytes), 0);
        assert_eq!(pre_backup_vram_formula(false, false, gdp_layers, gdp_bytes), 0);

        // TP=2 PartLink + MTP present: reuses backup index 4, only adds save table (~576 B/slot).
        assert_eq!(pre_backup_vram_formula(true, true, gdp_layers, gdp_bytes), tbl_bytes);

        // TP=2 PartLink + MTP absent: allocates 1 GDP backup + save & restore tables per slot (incl. slot 0).
        assert_eq!(
            pre_backup_vram_formula(true, false, gdp_layers, gdp_bytes),
            gdp_bytes + 2 * tbl_bytes
        );

        // FixedSplit 3-way split of 131072 context => slot_rows = (131072 / 3) & !31 = 43680.
        // Near the boundary (pos0 = 43678, rows = 2 => n_kv = 43680), bucket = ceil(43680 / 2048) = 22,
        // bucket * 2048 = 45056 > 43680, so idx_groups MUST clamp to ctx_limit = 43680!
        let slot_rows = (131_072usize / 3) & !31;
        assert_eq!(slot_rows, 43_680);
        assert_eq!(e2_idx_groups(2040, 2, 2048, slot_rows), (0, 2042)); // dense MQA
        assert_eq!(e2_idx_groups(2048, 2, 2048, slot_rows), (2, 4096)); // sparse bucket 2
        assert_eq!(e2_idx_groups(slot_rows - 2, 2, 2048, slot_rows), (22, slot_rows)); // clamped!
    }
}
