//! 52-layer Dense SwiGLU Transformer engine for Muse-Glimmer-1.5-30B (`arch = "muse-glimmer"`).
//!
//! Supports:
//! - Single-GPU and 2-GPU tensor parallelism (`32Q/2KV -> 16Q/1KV`, `19968 -> 9984` FFN, sharded `lm_head`)
//! - 3:1 hybrid Sliding-Window Attention (39 SWA layers, window 2048, NeoX RoPE) + Full NoPE (13 layers)
//! - Unweighted embedding RMSNorm (`1e-5`), QK-norm (`1e-5`), fused sigmoid attention output gating,
//!   pre-norm (`1e-5`), post-norm (`1e-8`), `logit_scale`, and `final_logit_softcapping`
//! - Zero-host-event 2-GPU P2P `link_sum` and full 52-layer + head HIP/CUDA graph capture
//! - Mapped pinned host K/V spill (`sd_host_state`) and automatic trailing-layer FFN host spill on tight 16 GB GPUs
//! - Multi-row verify forward pass and target-layer hidden taps (`[2, 14, 26, 38, 50]`) for companion DFlash2 drafting.

use std::ffi::c_void;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Instant;

use crate::arch::served::{DraftTree, SlotLayout};
use crate::arch::{Tensor, Tensors};
use crate::gpu::{ledger, Backend, Result};
use crate::ops::{self, Buffer};

use super::dflash::DFlashDrafter;
use super::lora;
use super::Hparams;

type P = *const c_void;
type M = *mut c_void;

/// Default GEMM scratch bytes per GPU (64 MiB).
pub const DEFAULT_SCRATCH_BYTES: u64 = 64 << 20;
/// Maximum rows verified in one speculative verify pass (matches DFlash2 `block_size = 16`).
pub const MAX_VERIFY_ROWS: usize = 16;
/// Bytes per KV head for symmetric per-group-32 INT8 Full-layer KV cache
/// (`128` int8 values + `4` FP16 scales + `8` zero pad bytes = 16-byte aligned).
pub const KV_Q8_HEAD_BYTES: usize = 144;

/// Full-attention KV caches use Q8_0 (144 B/head) instead of FP16 (256 B/head);
/// SWA ring layers always remain FP16.
pub fn kv_int8_enabled() -> bool {
    true
}

/// DFlash2 builds a best-first speculative draft tree verified in one pass.
pub fn tree_enabled() -> bool {
    true
}

/// Whether E2 continuous slot batching is enabled for Muse-Glimmer (`STRAYDOG_E2_BATCH=0` disables).
pub fn e2_batch_enabled() -> bool {
    crate::arch::common::e2_batch_enabled()
}

/// Whether Snapshot-based CoW Prefix Sharing is enabled on `SlotLayout::SharedPaged`
/// (Stage M3b; default OFF until opted in via `STRAYDOG_MUSE_PREFIX_SHARE=1`).
pub fn prefix_share_enabled() -> bool {
    std::env::var("STRAYDOG_MUSE_PREFIX_SHARE").is_ok_and(|v| v == "1")
}

/// Per-slot input to [`Engine::forward_batch`].
pub struct BatchSlotInput<'a> {
    pub slot: usize,
    pub tokens: &'a [u32],
    /// Optional tree/linear-chain depths (`[tokens.len()]`) and ancestor matrix (`[tokens.len() * 16]`).
    /// When `Some`, runs tree attention for this slot; when `None`, runs plain 1-row attention.
    pub tree: Option<(&'a [u32], &'a [u8])>,
    /// `Some((top_k, temp))` reads packed GPU top-K (or top-K + softmax Z when `temp.is_some()`);
    /// `None` reads full `[tokens.len() * vocab]` logits for this slot.
    pub top_k: Option<(usize, Option<f64>)>,
}

/// Per-slot readback payload from [`Engine::forward_batch`].
pub enum BatchSlotRead {
    TopK {
        rows: Vec<Vec<(f32, u32)>>,
        totals: Option<Vec<f64>>,
    },
    FullLogits(Vec<f32>),
}

/// Per-slot output from [`Engine::forward_batch`].
pub struct BatchSlotOutput {
    pub slot: usize,
    pub row_off: usize,
    pub rows: usize,
    pub pos0: usize,
    pub read: BatchSlotRead,
}

#[derive(Debug, Clone)]
pub struct Settings {
    pub context: usize,
    pub batch: usize,
    pub host_kv: bool,
    /// Store Full-attention KV caches in per-group-32 INT8 (144 B/head) while keeping SWA rings FP16.
    pub kv_q8: bool,
    /// Number of trailing layers whose FFN matrices (`gate`/`up`/`down`) are placed in mapped pinned host memory.
    pub host_ffn_layers: usize,
    pub scratch_bytes: u64,
    /// Optional FP16 weight expansion ring bytes per GPU (`sd_expansions`) for TP=2 staggered prefill.
    pub expansion_bytes: u64,
    pub half_gemm: bool,
}

pub(super) use crate::arch::common::{
    as_linear, decode_embeddings, slice_dense_cols, slice_dense_rows, upload_dense_cols,
    upload_dense_rows, upload_f32_tensor, Dense,
};

#[derive(Clone, Copy)]
struct KvCache {
    k: Buffer,
    v: Buffer,
    /// Capacity in rows (`window + batch` for SWA ring; `context` or `slot_rows` for Full layers).
    rows: usize,
    is_ring: bool,
    kv_q8: bool,
}

enum LayerFfn {
    Resident {
        gate: Dense,
        up: Dense,
        down: Dense,
    },
    /// All three FFN weight matrices packed contiguously (256-byte aligned) in one pinned host
    /// allocation and streamed into a ping-pong VRAM staging slot via `helper_stream` PCIe DMA.
    HostStaged {
        pack: Buffer,
        total_bytes: u64,
        gate_bytes: u64,
        up_off: u64,
        up_bytes: u64,
        down_off: u64,
        down_bytes: u64,
        gate_kind: u32,
        gate_rows: u64,
        gate_cols: u64,
        up_kind: u32,
        up_rows: u64,
        up_cols: u64,
        down_kind: u32,
        down_rows: u64,
        down_cols: u64,
    },
}

/// Merged LoRA adapter terms at one projection on one device:
/// `a` is `[rank, cols]` F32 (this device's column slice); `b` is `[rank, width]` F32 transposed with each adapter's scale pre-multiplied.
struct LoraSite {
    a: Buffer,
    b: Buffer,
    rank: u64,
    cols: u64,
}

/// What [`Engine::attach_lora`] attached, for the server to report.
#[derive(Debug, Clone)]
pub struct AttachedLora {
    pub name: String,
    pub sha256: String,
    pub strength: f32,
    pub rank: usize,
    /// The weights it changes (projections and the embedding).
    pub sites: usize,
}

/// Add the merged LoRA term (if any) to `out` (`n` rows of `width`) of a projection whose input is `x`.
fn add_lora(
    gpu: &mut Backend,
    site: Option<&LoraSite>,
    lora_t: Option<&Buffer>,
    x: P,
    x_half: bool,
    n: usize,
    width: u64,
    out: M,
) -> Result<()> {
    if let Some(site) = site {
        let t = lora_t.ok_or("missing LoRA projection buffer")?;
        gpu.muse_lora_add(x, x_half, n as u64, site.cols, site.a.base() as P, site.b.base() as P, site.rank, width, out, t.base())?;
    }
    Ok(())
}

fn upload_f32s(gpu: &mut Backend, values: &[f32]) -> Result<Buffer> {
    // SAFETY: f32 has no padding; the slice is read as its bytes.
    let bytes: &[u8] = unsafe { std::slice::from_raw_parts(values.as_ptr().cast(), values.len() * 4) };
    gpu.upload_bytes(bytes)
}

fn merge_lora_site(
    gpu: &mut Backend,
    slot: &mut Option<LoraSite>,
    new_a: &[f32],
    new_b_t: &[f32],
    add_rank: usize,
    cols: usize,
    width: usize,
) -> Result<()> {
    if let Some(prev) = slot.take() {
        let total_rank = prev.rank as usize + add_rank;
        if total_rank > 4096 {
            *slot = Some(prev);
            return Err(format!("combined LoRA rank {total_rank} exceeds limit 4096"));
        }
        let mut a = vec![0.0f32; prev.rank as usize * cols];
        if let Err(err) = gpu.read_buffer(&prev.a, 0, &mut a) {
            *slot = Some(prev);
            return Err(err);
        }
        a.extend_from_slice(new_a);
        let mut b = vec![0.0f32; prev.rank as usize * width];
        if let Err(err) = gpu.read_buffer(&prev.b, 0, &mut b) {
            *slot = Some(prev);
            return Err(err);
        }
        b.extend_from_slice(new_b_t);
        let a_buf = match upload_f32s(gpu, &a) {
            Ok(buf) => buf,
            Err(err) => {
                *slot = Some(prev);
                return Err(err);
            }
        };
        let b_buf = match upload_f32s(gpu, &b) {
            Ok(buf) => buf,
            Err(err) => {
                let _ = gpu.release_buffer(a_buf);
                *slot = Some(prev);
                return Err(err);
            }
        };
        gpu.release_buffer(prev.a)?;
        gpu.release_buffer(prev.b)?;
        *slot = Some(LoraSite {
            a: a_buf,
            b: b_buf,
            rank: total_rank as u64,
            cols: cols as u64,
        });
    } else {
        let a_buf = upload_f32s(gpu, new_a)?;
        let b_buf = match upload_f32s(gpu, new_b_t) {
            Ok(buf) => buf,
            Err(err) => {
                let _ = gpu.release_buffer(a_buf);
                return Err(err);
            }
        };
        *slot = Some(LoraSite {
            a: a_buf,
            b: b_buf,
            rank: add_rank as u64,
            cols: cols as u64,
        });
    }
    Ok(())
}

struct LayerWeights {
    attn_norm: Buffer,
    post_attn_norm: Buffer,
    attn_q: Dense,
    attn_k: Dense,
    attn_v: Dense,
    attn_gate: Dense,
    attn_q_norm: Buffer,
    attn_k_norm: Buffer,
    attn_output: Dense,
    ffn_norm: Buffer,
    post_ffw_norm: Buffer,
    ffn: LayerFfn,
    /// Merged LoRA adapters' terms on `attn_output` and `ffn_down` ([`Engine::attach_lora`]); `None` without adapters.
    lora_attn_output: Option<LoraSite>,
    lora_ffn_down: Option<LoraSite>,
}

const STEP_POS_WORDS: usize = 0;   // [MAX_VERIFY_ROWS] i32 (bytes 0..64)
const STEP_ROPE_WORDS: usize = 16; // [MAX_VERIFY_ROWS] i32 (bytes 64..128)
const STEP_ANC_WORDS: usize = 32;  // [MAX_VERIFY_ROWS * MAX_VERIFY_ROWS] u8 (bytes 128..384)
const STEP_META_WORDS: usize = 96; // 384 B total metadata (stays tiny; keeps embed_in at exact 8,192 B for d0!)

pub(super) struct Work {
    embed_in: Buffer,      // [batch, width]
    step_meta: Buffer,     // packed [pos, rope_pos, tree_ancestors] (384 B: 1 tiny H2D write on decode/verify)
    slot_descs: Buffer,    // [layers, MAX_VERIFY_ROWS] sd_muse_slot_attn_desc (64 B each, ~52 KiB for E2 batched ops)
    x: Buffer,             // [batch, width]
    normed: Buffer,        // [batch, width]
    q: Buffer,             // [batch, q_share * head_dim]
    k: Buffer,             // [batch, kv_share * head_dim]
    v: Buffer,             // [batch, kv_share * head_dim]
    attn_gate: Buffer,     // [batch, q_share * head_dim]
    attn_out: Buffer,      // [batch, q_share * head_dim]
    pub(super) attn_scratch: Buffer,  // [MAX_VERIFY_ROWS, q_share, 16, head_dim + 2]
    sub_part: Buffer,      // [batch, width]
    sub_out: Buffer,       // [batch, width]
    ffn_gate: Buffer,      // [batch, ffn_share]
    ffn_up: Buffer,        // [batch, ffn_share]
    ffn_hidden: Buffer,    // [batch, ffn_share]
    positions: Buffer,     // [batch] i32 (prefill batches > MAX_VERIFY_ROWS)
    pub(super) head_in: Buffer,       // [MAX_VERIFY_ROWS, width]
    pub(super) logits: Buffer,        // [MAX_VERIFY_ROWS * vocab_rows + 1] (+1 word for piggybacked part_status)
    topk_scratch: Buffer,             // [MAX_VERIFY_ROWS, 1024] * 8 bytes (argmax/top-k stage1)
    topk_out: Buffer,                 // [MAX_VERIFY_ROWS * (64 * 2 + 1) + 1] u32 packed [vals, ids, z, part_status]
    pub(super) scratch: Buffer,
}

const COMBINED_GRAPH_TAG: u64 = 0xFFFF;

#[derive(Clone)]
struct SlotState {
    lineage: u64,
    swa_valid_from: usize,
    position: usize,
    history: Vec<u32>,
    images: Vec<(usize, Arc<Vec<f32>>)>,
    graph_warm: bool,
    verify_graph_warm: [bool; MAX_VERIFY_ROWS + 1],
    verify_tree_graph_warm: [bool; MAX_VERIFY_ROWS + 1],
}

impl SlotState {
    fn new_empty() -> Self {
        Self {
            lineage: next_lineage_id(),
            swa_valid_from: 0,
            position: 0,
            history: Vec::new(),
            images: Vec::new(),
            graph_warm: false,
            verify_graph_warm: [false; MAX_VERIFY_ROWS + 1],
            verify_tree_graph_warm: [false; MAX_VERIFY_ROWS + 1],
        }
    }
}

pub(super) struct Shard {
    pub(super) gpu: Backend,
    q_share: usize,
    kv_share: usize,
    ffn_share: usize,
    pub(super) vocab_first: usize,
    pub(super) vocab_rows: usize,
    ones: Buffer,        // [width] all 1.0f32 for unweighted embedding RMSNorm
    rope_freqs: Buffer,  // [head_dim / 2] f32 inverse frequencies
    layers: Vec<LayerWeights>,
    kv: Vec<KvCache>,
    kv_compact_table: Buffer,
    /// Canonical per-slot KV views and compact tables when `total_slots > 1`.
    slot_kvs: Vec<Vec<KvCache>>,
    slot_compact_tables: Vec<Buffer>,
    /// Per-slot GPU page tables (`[max_logical_pages] i32`) when `slot_layout == SharedPaged`.
    slot_page_tables: Vec<Buffer>,
    page_table_len: usize,
    /// Full-context KV view and compact table reserved for `FixedSplit` combined-single mode.
    combined_kv: Option<Vec<KvCache>>,
    combined_kv_compact_table: Option<Buffer>,
    output_norm: Buffer,
    pub(super) output: Dense,
    ffn_stage: Option<[Buffer; 2]>,
    /// Intermediate `[batch, max_lora_rank]` F32 projection buffer allocated when LoRA adapters are attached.
    lora_t: Option<Buffer>,
    pub(super) work: Work,
    logits_host: Vec<f32>,
    topk_host: Vec<u32>,
}

/// Number of full-attention rows per immutable shared snapshot page (4,096 rows = 576 KiB/layer at Q8_0).
const FULL_PAGE_ROWS: usize = 4096;
/// Number of SWA rows per immutable shared snapshot page (256 rows = 64 KiB/layer at FP16).
const SWA_PAGE_ROWS: usize = 256;

static NEXT_LINEAGE_ID: AtomicU64 = AtomicU64::new(1);

fn next_lineage_id() -> u64 {
    NEXT_LINEAGE_ID.fetch_add(1, Ordering::Relaxed)
}

fn alloc_uninit_bytes(len: usize) -> Vec<u8> {
    let mut v = Vec::with_capacity(len);
    // SAFETY: `u8` has no drop glue; callers overwrite every byte in `0..len` via
    // `ptr::copy_nonoverlapping` and/or `muse_kv_transfer_batch` D2H before reading.
    unsafe {
        v.set_len(len);
    }
    v
}

#[derive(Clone)]
enum LayerKv {
    /// Flat contiguous bytes (from disk `Snapshot::from_bytes` or empty layer).
    Raw(Vec<u8>),
    /// Active sliding-window slice `[start_pos, start_pos + rows)` stored as immutable
    /// `SWA_PAGE_ROWS`-row `Arc<Vec<u8>>` pages covering `[first_page * SWA_PAGE_ROWS, end_page * SWA_PAGE_ROWS)`
    /// plus a trailing partial page `[end_page * SWA_PAGE_ROWS, start_pos + rows)`, so multi-turn
    /// incremental checkpoints share 7/8 of the SWA window via O(1) `Arc::clone` with zero memcpy/page-faults.
    SwaPaged {
        start_pos: usize,
        rows: usize,
        row_bytes: usize,
        first_page: usize,
        pages: Vec<Arc<Vec<u8>>>,
        tail: Vec<u8>,
    },
    /// Full-attention prefix `[0, position)` stored as immutable `FULL_PAGE_ROWS`-row `Arc<Vec<u8>>`
    /// pages plus a trailing partial page (< `FULL_PAGE_ROWS` rows), enabling O(1) prefix sharing
    /// across multi-turn agent checkpoints with zero PCIe re-reads of prior tokens.
    Paged {
        pages: Vec<Arc<Vec<u8>>>,
        tail: Vec<u8>,
        total_bytes: usize,
    },
}

impl LayerKv {
    fn len_bytes(&self) -> usize {
        match self {
            LayerKv::Raw(v) => v.len(),
            LayerKv::SwaPaged { rows, row_bytes, .. } => rows * row_bytes,
            LayerKv::Paged { total_bytes, .. } => *total_bytes,
        }
    }

    /// Iterate contiguous chronological slices `(seq_pos, bytes)` covering `[start_pos, start_pos + rows)`.
    fn for_each_swa_slice<'a>(&'a self, mut f: impl FnMut(usize, &'a [u8])) {
        let LayerKv::SwaPaged { start_pos, rows, row_bytes, first_page, pages, tail, .. } = self else {
            return;
        };
        if *rows == 0 || *row_bytes == 0 {
            return;
        }
        let end_pos = *start_pos + *rows;
        for (idx, page) in pages.iter().enumerate() {
            let p_start = (*first_page + idx) * SWA_PAGE_ROWS;
            let p_end = p_start + SWA_PAGE_ROWS;
            let lo = (*start_pos).max(p_start);
            let hi = end_pos.min(p_end);
            if lo < hi {
                let off = (lo - p_start) * *row_bytes;
                let len = (hi - lo) * *row_bytes;
                f(lo, &page[off..off + len]);
            }
        }
        if !tail.is_empty() {
            let tail_base = (*first_page + pages.len()) * SWA_PAGE_ROWS;
            let lo = (*start_pos).max(tail_base);
            let hi = end_pos;
            if lo < hi {
                let off = (lo - tail_base) * *row_bytes;
                let len = (hi - lo) * *row_bytes;
                f(lo, &tail[off..off + len]);
            }
        }
    }

    fn write_flat_to(&self, out: &mut Vec<u8>) {
        match self {
            LayerKv::Raw(v) => {
                out.extend_from_slice(&(v.len() as u64).to_le_bytes());
                out.extend_from_slice(v);
            }
            LayerKv::SwaPaged { rows, row_bytes, .. } => {
                // Export only the active chronological sliding window `[start_pos, start_pos + rows)`
                // so serialized bytes match `snapshot_bytes_at` and stay independent of `cache_rows` / `batch`.
                let flat_len = *rows * *row_bytes;
                out.extend_from_slice(&(flat_len as u64).to_le_bytes());
                if flat_len == 0 {
                    return;
                }
                let before = out.len();
                self.for_each_swa_slice(|_, slice| out.extend_from_slice(slice));
                debug_assert_eq!(out.len() - before, flat_len);
            }
            LayerKv::Paged { pages, tail, total_bytes } => {
                out.extend_from_slice(&(*total_bytes as u64).to_le_bytes());
                for p in pages {
                    out.extend_from_slice(p);
                }
                out.extend_from_slice(tail);
            }
        }
    }
}

/// Staged ring-window snapshot (`[start_pos, start_pos + rows)`) using `SWA_PAGE_ROWS` immutable
/// `Arc<Vec<u8>>` pages plus a trailing partial page, reusing overlapping pages and tail prefix
/// from a prior same-lineage `base` snapshot whenever available.
struct StagedRingWindow {
    start_pos: usize,
    rows: usize,
    cache_rows: usize,
    row_bytes: usize,
    first_page: usize,
    reused_k: Vec<Arc<Vec<u8>>>,
    reused_v: Vec<Arc<Vec<u8>>>,
    new_pages_k: Vec<(Vec<u8>, usize, usize, usize)>,
    new_pages_v: Vec<(Vec<u8>, usize, usize, usize)>,
    tail_k: Vec<u8>,
    tail_v: Vec<u8>,
    tail_d2h_pos: usize,
    tail_d2h_rows: usize,
    tail_dst_off: usize,
}

impl StagedRingWindow {
    fn into_layer_kv(mut self) -> (LayerKv, LayerKv) {
        for (pk, _, _, _) in self.new_pages_k {
            self.reused_k.push(Arc::new(pk));
        }
        for (pv, _, _, _) in self.new_pages_v {
            self.reused_v.push(Arc::new(pv));
        }
        (
            LayerKv::SwaPaged {
                start_pos: self.start_pos,
                rows: self.rows,
                row_bytes: self.row_bytes,
                first_page: self.first_page,
                pages: self.reused_k,
                tail: self.tail_k,
            },
            LayerKv::SwaPaged {
                start_pos: self.start_pos,
                rows: self.rows,
                row_bytes: self.row_bytes,
                first_page: self.first_page,
                pages: self.reused_v,
                tail: self.tail_v,
            },
        )
    }
}

fn stage_ring_window(
    start_pos: usize,
    end_pos: usize,
    cache_rows: usize,
    row_b: usize,
    base_kv: Option<(usize, &LayerKv, &LayerKv)>,
) -> StagedRingWindow {
    let rows = end_pos.saturating_sub(start_pos);
    if rows == 0 {
        return StagedRingWindow {
            start_pos,
            rows: 0,
            cache_rows,
            row_bytes: row_b,
            first_page: start_pos / SWA_PAGE_ROWS,
            reused_k: Vec::new(),
            reused_v: Vec::new(),
            new_pages_k: Vec::new(),
            new_pages_v: Vec::new(),
            tail_k: Vec::new(),
            tail_v: Vec::new(),
            tail_d2h_pos: end_pos,
            tail_d2h_rows: 0,
            tail_dst_off: 0,
        };
    }
    let page_bytes = SWA_PAGE_ROWS * row_b;
    let first_page = start_pos / SWA_PAGE_ROWS;
    let end_page = end_pos / SWA_PAGE_ROWS;
    let tail_rows = end_pos % SWA_PAGE_ROWS;
    let tail_bytes = tail_rows * row_b;

    let base_layer = base_kv.and_then(|(b_end, bk, bv)| match (bk, bv) {
        (
            LayerKv::SwaPaged {
                start_pos: bsp,
                row_bytes: brb,
                first_page: bfp,
                pages: bpk,
                tail: btk,
                ..
            },
            LayerKv::SwaPaged { pages: bpv, tail: btv, .. },
        ) if *brb == row_b
            && *bsp <= start_pos
            && b_end >= start_pos
            && b_end <= end_pos
            && bpk.len() == bpv.len()
            && btk.len() == btv.len() =>
        {
            Some((b_end, *bfp, bpk, btk, bpv, btv))
        }
        _ => None,
    });

    let mut reused_k = Vec::with_capacity(end_page.saturating_sub(first_page));
    let mut reused_v = Vec::with_capacity(end_page.saturating_sub(first_page));
    let mut next_page = first_page;
    if let Some((_, bfp, bpk, _, bpv, _)) = base_layer {
        let b_end_page = bfp + bpk.len();
        if first_page >= bfp && first_page <= b_end_page {
            let reuse_end = end_page.min(b_end_page);
            for p in first_page..reuse_end {
                reused_k.push(Arc::clone(&bpk[p - bfp]));
                reused_v.push(Arc::clone(&bpv[p - bfp]));
            }
            next_page = reuse_end;
        }
    }

    let mut new_pages_k = Vec::with_capacity(end_page.saturating_sub(next_page));
    let mut new_pages_v = Vec::with_capacity(end_page.saturating_sub(next_page));
    for p in next_page..end_page {
        let p_start = p * SWA_PAGE_ROWS;
        let p_end = p_start + SWA_PAGE_ROWS;
        let need_lo = start_pos.max(p_start);
        let mut pk = alloc_uninit_bytes(page_bytes);
        let mut pv = alloc_uninit_bytes(page_bytes);
        if need_lo > p_start {
            let pad = (need_lo - p_start) * row_b;
            pk[..pad].fill(0);
            pv[..pad].fill(0);
        }
        let (d2h_pos, d2h_rows, dst_off) = if let Some((b_end, bfp, bpk, btk, _, btv)) = base_layer {
            let b_end_page = bfp + bpk.len();
            if p == b_end_page && !btk.is_empty() && b_end > need_lo && btk.len() <= page_bytes {
                let copy_lo = need_lo - p_start;
                let copy_hi = (b_end - p_start).min(btk.len() / row_b);
                let off = copy_lo * row_b;
                let len = copy_hi.saturating_sub(copy_lo) * row_b;
                if len > 0 {
                    // SAFETY: `btk`/`btv` and `pk`/`pv` are non-overlapping and in bounds.
                    unsafe {
                        std::ptr::copy_nonoverlapping(btk.as_ptr().add(off), pk.as_mut_ptr().add(off), len);
                        std::ptr::copy_nonoverlapping(btv.as_ptr().add(off), pv.as_mut_ptr().add(off), len);
                    }
                }
                let rem_start = p_start + copy_hi;
                (rem_start, p_end - rem_start, copy_hi * row_b)
            } else {
                (need_lo, p_end - need_lo, (need_lo - p_start) * row_b)
            }
        } else {
            (need_lo, p_end - need_lo, (need_lo - p_start) * row_b)
        };
        new_pages_k.push((pk, d2h_pos, d2h_rows, dst_off));
        new_pages_v.push((pv, d2h_pos, d2h_rows, dst_off));
    }

    let mut tail_k = alloc_uninit_bytes(tail_bytes);
    let mut tail_v = alloc_uninit_bytes(tail_bytes);
    let tail_base = end_page * SWA_PAGE_ROWS;
    let (tail_d2h_pos, tail_d2h_rows, tail_dst_off) = if tail_rows == 0 {
        (end_pos, 0, 0)
    } else {
        let need_lo = start_pos.max(tail_base);
        if need_lo > tail_base {
            let pad = (need_lo - tail_base) * row_b;
            tail_k[..pad].fill(0);
            tail_v[..pad].fill(0);
        }
        if let Some((b_end, bfp, bpk, btk, _, btv)) = base_layer {
            let b_end_page = bfp + bpk.len();
            if b_end_page == end_page && !btk.is_empty() && b_end > need_lo && btk.len() <= tail_bytes {
                let copy_lo = need_lo - tail_base;
                let copy_hi = (b_end - tail_base).min(btk.len() / row_b);
                let off = copy_lo * row_b;
                let len = copy_hi.saturating_sub(copy_lo) * row_b;
                if len > 0 {
                    // SAFETY: `btk`/`btv` and `tail_k`/`tail_v` are non-overlapping and in bounds.
                    unsafe {
                        std::ptr::copy_nonoverlapping(btk.as_ptr().add(off), tail_k.as_mut_ptr().add(off), len);
                        std::ptr::copy_nonoverlapping(btv.as_ptr().add(off), tail_v.as_mut_ptr().add(off), len);
                    }
                }
                let rem_start = tail_base + copy_hi;
                (rem_start, end_pos - rem_start, copy_hi * row_b)
            } else {
                (need_lo, end_pos - need_lo, (need_lo - tail_base) * row_b)
            }
        } else {
            (need_lo, end_pos - need_lo, (need_lo - tail_base) * row_b)
        }
    };
    StagedRingWindow {
        start_pos,
        rows,
        cache_rows,
        row_bytes: row_b,
        first_page,
        reused_k,
        reused_v,
        new_pages_k,
        new_pages_v,
        tail_k,
        tail_v,
        tail_d2h_pos,
        tail_d2h_rows,
        tail_dst_off,
    }
}

/// Whole-sequence DFlash2 KV ring snapshot for one Muse-Glimmer [`Engine`].
#[derive(Default, Clone)]
struct DFlashSnapshot {
    ring_begin: usize,
    ring_end: usize,
    /// Per shard (TP shards hold distinct DFlash2 KV heads), per DFlash2 layer: `(k_kv, v_kv)`.
    kv: Vec<Vec<(LayerKv, LayerKv)>>,
}

impl DFlashSnapshot {
    fn bytes(&self) -> u64 {
        self.kv
            .iter()
            .flat_map(|s| s.iter())
            .map(|(k, v)| (k.len_bytes() + v.len_bytes()) as u64)
            .sum()
    }
}

/// Whole-sequence state snapshot of one Muse-Glimmer [`Engine`].
#[derive(Default, Clone)]
pub struct Snapshot {
    lineage: u64,
    position: usize,
    history: Vec<u32>,
    /// Per shard (TP shards hold distinct KV heads), per layer: `(k_kv, v_kv)`.
    kv: Vec<Vec<(LayerKv, LayerKv)>>,
    /// Optional companion DFlash2 KV ring snapshot covering `[ring_begin, ring_end)`.
    dflash: Option<DFlashSnapshot>,
    /// In-memory metadata for exact CoW prefix-sharing eligibility (M3b); imported snapshots leave
    /// `lineage == 0`, which structurally disables prefix sharing for them.
    kv_q8: bool,
    lora_sig: Vec<(String, u64)>,
    images: Vec<(usize, Arc<Vec<f32>>)>,
}

fn images_in_prefix(images: &[(usize, Arc<Vec<f32>>)], pos: usize, width: usize) -> Vec<(usize, Arc<Vec<f32>>)> {
    if pos == 0 || width == 0 || images.is_empty() {
        return Vec::new();
    }
    let mut out: Vec<(usize, Arc<Vec<f32>>)> = images
        .iter()
        .filter(|(start, _)| *start < pos)
        .map(|(start, buf)| (*start, Arc::clone(buf)))
        .collect();
    out.sort_by_key(|(start, _)| *start);
    out
}

fn images_prefix_equal(
    a: &[(usize, Arc<Vec<f32>>)],
    b: &[(usize, Arc<Vec<f32>>)],
    pos: usize,
    width: usize,
) -> bool {
    let ap = images_in_prefix(a, pos, width);
    let bp = images_in_prefix(b, pos, width);
    if ap.len() != bp.len() {
        return false;
    }
    for ((sa, ba), (sb, bb)) in ap.iter().zip(bp.iter()) {
        if sa != sb {
            return false;
        }
        if Arc::ptr_eq(ba, bb) {
            continue;
        }
        let rows_a = (ba.len() / width).min(pos.saturating_sub(*sa));
        let rows_b = (bb.len() / width).min(pos.saturating_sub(*sb));
        if rows_a != rows_b {
            return false;
        }
        let elems = rows_a * width;
        if ba[..elems].iter().zip(&bb[..elems]).any(|(x, y)| x.to_bits() != y.to_bits()) {
            return false;
        }
    }
    true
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
        let base: u64 = self
            .kv
            .iter()
            .flat_map(|s| s.iter())
            .map(|(k, v)| (k.len_bytes() + v.len_bytes()) as u64)
            .sum();
        base + self.dflash.as_ref().map_or(0, DFlashSnapshot::bytes)
    }

    pub fn to_bytes(&self) -> Result<Vec<u8>> {
        let mut out = Vec::with_capacity(64 + self.history.len() * 4 + self.bytes() as usize);
        out.extend_from_slice(&(self.position as u64).to_le_bytes());
        out.extend_from_slice(&(self.history.len() as u64).to_le_bytes());
        for &t in &self.history {
            out.extend_from_slice(&t.to_le_bytes());
        }
        out.extend_from_slice(&(self.kv.len() as u64).to_le_bytes());
        for shard in &self.kv {
            out.extend_from_slice(&(shard.len() as u64).to_le_bytes());
            for (k, v) in shard {
                k.write_flat_to(&mut out);
                v.write_flat_to(&mut out);
            }
        }
        match &self.dflash {
            None => out.extend_from_slice(&0u64.to_le_bytes()),
            Some(df) => {
                out.extend_from_slice(&1u64.to_le_bytes());
                out.extend_from_slice(&(df.ring_begin as u64).to_le_bytes());
                out.extend_from_slice(&(df.ring_end as u64).to_le_bytes());
                out.extend_from_slice(&(df.kv.len() as u64).to_le_bytes());
                for shard in &df.kv {
                    out.extend_from_slice(&(shard.len() as u64).to_le_bytes());
                    for (k, v) in shard {
                        k.write_flat_to(&mut out);
                        v.write_flat_to(&mut out);
                    }
                }
            }
        }
        Ok(out)
    }

    pub fn from_bytes(data: &[u8]) -> Result<Self> {
        let mut r = crate::arch::common::BinReader::new(data, "muse-glimmer snapshot");
        let position = r.read_usize()?;
        let hist_len = r.read_count(4)?;
        let mut history = Vec::with_capacity(hist_len);
        for _ in 0..hist_len {
            history.push(r.read_u32()?);
        }
        let shard_count = r.read_count(8)?;
        let mut kv = Vec::with_capacity(shard_count);
        for _ in 0..shard_count {
            let layer_count = r.read_count(16)?;
            let mut layers = Vec::with_capacity(layer_count);
            for _ in 0..layer_count {
                let k = r.read_len_prefixed()?;
                let v = r.read_len_prefixed()?;
                layers.push((LayerKv::Raw(k), LayerKv::Raw(v)));
            }
            kv.push(layers);
        }
        let dflash = if r.remaining() == 0 {
            None
        } else {
            let has_df = r.read_u64()?;
            match has_df {
                0 => None,
                1 => {
                    let ring_begin = r.read_usize()?;
                    let ring_end = r.read_usize()?;
                    if ring_begin > ring_end || ring_end > position {
                        return Err(format!(
                            "muse-glimmer snapshot invalid dflash ring range {ring_begin}..{ring_end} (pos {position})"
                        ));
                    }
                    let df_shards = r.read_count(8)?;
                    let mut df_kv = Vec::with_capacity(df_shards);
                    for _ in 0..df_shards {
                        let df_layers = r.read_count(16)?;
                        let mut layers = Vec::with_capacity(df_layers);
                        for _ in 0..df_layers {
                            let k = r.read_len_prefixed()?;
                            let v = r.read_len_prefixed()?;
                            if k.len() != v.len() {
                                return Err("muse-glimmer snapshot dflash K/V byte length mismatch".into());
                            }
                            layers.push((LayerKv::Raw(k), LayerKv::Raw(v)));
                        }
                        df_kv.push(layers);
                    }
                    Some(DFlashSnapshot { ring_begin, ring_end, kv: df_kv })
                }
                _ => return Err(format!("muse-glimmer snapshot invalid dflash flag {has_df}")),
            }
        };
        r.finish()?;
        Ok(Snapshot {
            lineage: 0,
            position,
            history,
            kv,
            dflash,
            kv_q8: false,
            lora_sig: Vec::new(),
            images: Vec::new(),
        })
    }
}

pub struct Engine<'a, T: Tensors> {
    hp: Hparams,
    settings: Settings,
    tensors: &'a T,
    shards: Vec<Shard>,
    linked: bool,
    part_linked: bool,
    part_link_rows: usize,
    link_dirty: bool,
    part_dirty: bool,
    last_used_link: bool,
    last_used_part: bool,
    graph_warm: bool,
    verify_graph_warm: [bool; MAX_VERIFY_ROWS + 1],
    verify_tree_graph_warm: [bool; MAX_VERIFY_ROWS + 1],
    lineage: u64,
    /// Earliest sequence position guaranteed intact in every GPU SWA ring buffer.
    swa_valid_from: usize,
    position: usize,
    history: Vec<u32>,
    /// Optional companion DFlash2 block-diffusion speculative drafter sharing these GPUs & lm_head.
    dflash: Option<DFlashDrafter>,
    last_verify_base: Option<usize>,
    last_verify_len: usize,
    last_verify_tree: Option<Vec<u32>>,
    draft_calls: usize,
    draft_accepted: Vec<usize>,
    draft_seconds: f64,
    /// Image token spans for the current prompt: `(start_pos, flat_rows [tokens * width])`.
    images: Vec<(usize, Arc<Vec<f32>>)>,
    /// Reusable packed host staging buffer for `Work::step_meta`.
    step_meta_host: [u32; STEP_META_WORDS],
    /// LoRA adapters' terms on the token embedding (host side, pre-transposed/scaled), and what was attached.
    lora_embedding: Vec<lora::EmbeddingLora>,
    adapters: Vec<AttachedLora>,
    /// Whether `shard.work.logits` holds raw `lm_head` outputs awaiting lazy softcap before full D2H readback.
    logits_need_softcap: bool,
    logits_softcap_rows: usize,
    /// Multi-slot S1 configuration (defaults to `Single` with 1 slot).
    slot_layout: SlotLayout,
    total_slots: usize,
    slot_rows: usize,
    active_slot: usize,
    combined_single: bool,
    slots: Vec<SlotState>,
    combined_graph_warm: bool,
    combined_verify_graph_warm: [bool; MAX_VERIFY_ROWS + 1],
    combined_verify_tree_graph_warm: [bool; MAX_VERIFY_ROWS + 1],
    /// Bounded E2 batched-forward graph hit/capture table keyed with bit 63 set (P1-3, P1-9).
    /// Values: `1..=2` = eager hit count, `u32::MAX` = captured on GPU.
    e2_graphs: std::collections::HashMap<u64, u32>,
    e2_graphs_captured: usize,
    /// Dynamic 13-layer Full-attention page pool active when `slot_layout == SlotLayout::SharedPaged`.
    paged_pool: Option<super::paged_kv::PagedKvPool>,
    /// Snapshot-based CoW prefix sharing toggle (M3b; initialized from `STRAYDOG_MUSE_PREFIX_SHARE=1`).
    prefix_share: bool,
    prefix_share_hits: u64,
    prefix_share_pages_saved: u64,
    #[cfg(test)]
    inject_fail_cow_copy: Option<usize>,
    #[cfg(test)]
    inject_fail_pt_upload: Option<usize>,
}

fn align256(n: u64) -> u64 {
    (n + 255) & !255
}

#[allow(clippy::too_many_arguments)]
fn upload_host_ffn_pack(
    gpu: &mut Backend,
    gate_t: &Tensor<'_>,
    gate_name: &str,
    up_t: &Tensor<'_>,
    up_name: &str,
    down_t: &Tensor<'_>,
    down_name: &str,
    ffn_first: usize,
    ffn_share: usize,
) -> Result<LayerFfn> {
    let (gate_data, gate_kind, gate_rows, gate_cols) = slice_dense_rows(gate_t, gate_name, ffn_first, ffn_share)?;
    let (up_data, up_kind, up_rows, up_cols) = slice_dense_rows(up_t, up_name, ffn_first, ffn_share)?;
    let (down_data, down_kind, down_rows, down_cols) = slice_dense_cols(down_t, down_name, ffn_first, ffn_share)?;
    let gate_bytes = gate_data.len() as u64;
    let up_bytes = up_data.len() as u64;
    let down_bytes = down_data.len() as u64;
    let up_off = align256(gate_bytes);
    let down_off = align256(up_off + up_bytes);
    let total_bytes = align256(down_off + down_bytes);
    let pack = gpu.host_buffer(total_bytes)?;
    gpu.write_buffer(&pack, 0, gate_data)?;
    gpu.write_buffer(&pack, up_off, up_data)?;
    gpu.write_buffer(&pack, down_off, &down_data)?;
    Ok(LayerFfn::HostStaged {
        pack,
        total_bytes,
        gate_bytes,
        up_off,
        up_bytes,
        down_off,
        down_bytes,
        gate_kind,
        gate_rows,
        gate_cols,
        up_kind,
        up_rows,
        up_cols,
        down_kind,
        down_rows,
        down_cols,
    })
}

const fn prefill_q8_enabled() -> bool {
    !cfg!(feature = "hip")
}

const fn hip_target_wmma_enabled() -> bool {
    cfg!(feature = "hip")
}

#[allow(clippy::too_many_arguments)]
pub(super) fn linear_opt(
    gpu: &mut Backend,
    m: &Dense,
    input: P,
    in_stride: u64,
    steps: u64,
    output: M,
    out_stride: u64,
    scratch: &Buffer,
    half: bool,
) -> Result<()> {
    gpu.linear_gemm(&m.buffer, m.kind, m.rows, m.cols, 0, input, in_stride, steps, output, out_stride, scratch, half)
}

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
    if linked && n <= MAX_VERIFY_ROWS && count <= link_cap as u64 {
        for shard in shards.iter_mut() {
            let (part, out) = bufs(shard);
            shard.gpu.link_sum(part, count, out, false)?;
        }
        Ok(())
    } else if half && n > MAX_VERIFY_ROWS && shards.iter().all(|s| s.work.scratch.bytes >= count * 2) {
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

fn is_tp_divided_tensor(name: &str) -> bool {
    if name == "output.weight" {
        return true;
    }
    let Some(rest) = name.strip_prefix("blk.") else {
        return false;
    };
    let Some(dot) = rest.find('.') else {
        return false;
    };
    matches!(
        &rest[dot + 1..],
        "attn_q.weight"
            | "attn_k.weight"
            | "attn_v.weight"
            | "attn_gate.weight"
            | "attn_output.weight"
            | "ffn_gate.weight"
            | "ffn_up.weight"
            | "ffn_down.weight"
    )
}

/// Estimate exact per-GPU VRAM bytes for Muse-Glimmer (weights + KV + work buffers).
pub fn estimate_vram_bytes(
    hp: &Hparams,
    files: &crate::pinned::Pinned,
    settings: &Settings,
    parts: usize,
) -> (u64, u64) {
    let p = parts.max(1) as u64;
    let host_ffn_start = hp.layers.saturating_sub(settings.host_ffn_layers);
    let mut weights = 0u64;
    let mut ffn_by_layer = vec![0u64; hp.layers];
    for (name, bytes) in files.tensor_bytes() {
        if name == "token_embd.weight" {
            continue;
        }
        let shard_bytes = if is_tp_divided_tensor(name) { bytes.div_ceil(p) } else { bytes };
        if let Some(rest) = name.strip_prefix("blk.") {
            if let Some(dot) = rest.find('.') {
                if let Ok(l) = rest[..dot].parse::<usize>() {
                    let suf = &rest[dot + 1..];
                    let is_ffn = matches!(suf, "ffn_gate.weight" | "ffn_up.weight" | "ffn_down.weight");
                    if is_ffn && l < hp.layers {
                        ffn_by_layer[l] += shard_bytes;
                    }
                    if is_ffn && l >= host_ffn_start {
                        continue;
                    }
                }
            }
        }
        weights += shard_bytes;
    }
    let max_layer_ffn = ffn_by_layer.iter().copied().max().unwrap_or(0);
    let dma_stage_bytes = if settings.host_ffn_layers > 0 { 2 * (max_layer_ffn + 1024) } else { 0 };

    let kv_share = (hp.kv_heads / parts.max(1)) as u64;
    let q_share = (hp.heads / parts.max(1)) as u64;
    let ffn_share = (hp.ffn / parts.max(1)) as u64;
    let swa_ring = (hp.sliding_window + settings.batch) as u64;
    let swa_kv = hp.swa_layers() as u64 * 2 * swa_ring * kv_share * hp.head_dim as u64 * 2;
    let full_head_bytes = if settings.kv_q8 { KV_Q8_HEAD_BYTES as u64 } else { hp.head_dim as u64 * 2 };
    let full_rows = settings.context.next_multiple_of(super::paged_kv::MUSE_KV_PAGE_SIZE) as u64;
    let full_kv = if settings.host_kv {
        0
    } else {
        hp.full_layers() as u64 * 2 * full_rows * kv_share * full_head_bytes
    };
    let b = settings.batch as u64;
    let w = hp.width as u64;
    let vocab_rows = (hp.vocabulary as u64).div_ceil(p);
    let work = b * (5 * w + 3 * q_share * hp.head_dim as u64 + 2 * kv_share * hp.head_dim as u64 + 3 * ffn_share + 1) * 4
        + MAX_VERIFY_ROWS as u64 * (q_share * 64 * (hp.head_dim as u64 + 2) + w + vocab_rows) * 4
        + settings.scratch_bytes
        + settings.expansion_bytes
        + dma_stage_bytes
        + (32 << 20);
    (weights + swa_kv + full_kv + work, max_layer_ffn)
}

impl<'a, T: Tensors> Engine<'a, T> {
    pub fn new(
        hp: Hparams,
        tensors: &'a T,
        devices: &[(usize, u64)],
        settings: Settings,
        progress: &(dyn Fn(&str, u64, u64) + Sync),
    ) -> Result<Self> {
        let parts = devices.len();
        if parts == 0 {
            return Err("Muse-Glimmer engine requires at least one GPU".into());
        }
        if hp.heads % parts != 0 || hp.kv_heads % parts != 0 || hp.ffn % parts != 0 {
            return Err(format!(
                "Muse-Glimmer cannot tensor-split heads={}/kv={}/ffn={} across {parts} GPUs",
                hp.heads, hp.kv_heads, hp.ffn
            ));
        }
        let q_share = hp.heads / parts;
        let kv_share = hp.kv_heads / parts;
        let ffn_share = hp.ffn / parts;
        if ffn_share % 256 != 0 && ffn_share % 32 != 0 {
            return Err(format!("Muse-Glimmer ffn_share={ffn_share} is not block-aligned"));
        }

        let host_ffn_start = hp.layers.saturating_sub(settings.host_ffn_layers);
        let mut shards = Vec::with_capacity(parts);

        let freqs_host: Vec<f32> = (0..hp.head_dim / 2)
            .map(|i| 1.0f32 / hp.rope_base.powf((2 * i) as f32 / hp.head_dim as f32))
            .collect();
        let ones_host = vec![1.0f32; hp.width];
        let ones_bytes: &[u8] = unsafe { std::slice::from_raw_parts(ones_host.as_ptr().cast(), ones_host.len() * 4) };
        let freqs_bytes: &[u8] = unsafe { std::slice::from_raw_parts(freqs_host.as_ptr().cast(), freqs_host.len() * 4) };

        for (part, &(ordinal, budget)) in devices.iter().enumerate() {
            let mut gpu = Backend::new(ordinal, budget)?;
            // Enable wide Q8 GEMV kernels for Q4_K / Q5_K / Q6_K / IQ4_XS / Q8_0 (1..=6 rows)
            // so both base decode and speculative verification stay on fast INT8 dot-product kernels
            // with bitwise-identical logits between n=1 and n=2..=6.
            gpu.wide_q8_wmma_decode()?;
            gpu.muse_fast_vec1(true)?;
            gpu.configure_gemm(2, settings.half_gemm)?;
            if settings.expansion_bytes > 0 {
                gpu.keep_expansions(settings.expansion_bytes)?;
            }
            gpu.charge(ledger::WORK);

            let q_first = part * q_share;
            let kv_first = part * kv_share;
            let ffn_first = part * ffn_share;
            let vocab_base = hp.vocabulary / parts;
            let vocab_rem = hp.vocabulary % parts;
            let vocab_first = part * vocab_base + part.min(vocab_rem);
            let vocab_rows = vocab_base + usize::from(part < vocab_rem);

            let ones = gpu.upload_bytes(ones_bytes)?;
            let rope_freqs = gpu.upload_bytes(freqs_bytes)?;

            let mut layers = Vec::with_capacity(hp.layers);
            let mut kv = Vec::with_capacity(hp.layers);
            let mut max_host_ffn_bytes = 0u64;

            for l in 0..hp.layers {
                if part == 0 {
                    progress("weights", l as u64, hp.layers as u64);
                }
                let pfx = |s: &str| format!("blk.{l}.{s}");
                let load_f32 = |gpu: &mut Backend, s: &str| -> Result<Buffer> {
                    let name = pfx(s);
                    upload_f32_tensor(gpu, &tensors.tensor(&name)?, &name)
                };
                let ffn_host = l >= host_ffn_start;

                let attn_norm = load_f32(&mut gpu, "attn_norm.weight")?;
                let post_attn_norm = load_f32(&mut gpu, "post_attention_norm.weight")?;
                let attn_q = upload_dense_rows(&mut gpu, &tensors.tensor(&pfx("attn_q.weight"))?, &pfx("attn_q.weight"), q_first * hp.head_dim, q_share * hp.head_dim, false)?;
                let attn_k = upload_dense_rows(&mut gpu, &tensors.tensor(&pfx("attn_k.weight"))?, &pfx("attn_k.weight"), kv_first * hp.head_dim, kv_share * hp.head_dim, false)?;
                let attn_v = upload_dense_rows(&mut gpu, &tensors.tensor(&pfx("attn_v.weight"))?, &pfx("attn_v.weight"), kv_first * hp.head_dim, kv_share * hp.head_dim, false)?;
                let attn_gate = upload_dense_rows(&mut gpu, &tensors.tensor(&pfx("attn_gate.weight"))?, &pfx("attn_gate.weight"), q_first * hp.head_dim, q_share * hp.head_dim, false)?;
                let attn_q_norm = load_f32(&mut gpu, "attn_q_norm.weight")?;
                let attn_k_norm = load_f32(&mut gpu, "attn_k_norm.weight")?;
                let attn_output = upload_dense_cols(&mut gpu, &tensors.tensor(&pfx("attn_output.weight"))?, &pfx("attn_output.weight"), q_first * hp.head_dim, q_share * hp.head_dim, false)?;

                let ffn_norm = load_f32(&mut gpu, "ffn_norm.weight")?;
                let post_ffw_norm = load_f32(&mut gpu, "post_ffw_norm.weight")?;
                let ffn = if ffn_host {
                    let packed = upload_host_ffn_pack(
                        &mut gpu,
                        &tensors.tensor(&pfx("ffn_gate.weight"))?,
                        &pfx("ffn_gate.weight"),
                        &tensors.tensor(&pfx("ffn_up.weight"))?,
                        &pfx("ffn_up.weight"),
                        &tensors.tensor(&pfx("ffn_down.weight"))?,
                        &pfx("ffn_down.weight"),
                        ffn_first,
                        ffn_share,
                    )?;
                    if let LayerFfn::HostStaged { total_bytes, .. } = &packed {
                        max_host_ffn_bytes = max_host_ffn_bytes.max(*total_bytes);
                    }
                    packed
                } else {
                    let gate = upload_dense_rows(&mut gpu, &tensors.tensor(&pfx("ffn_gate.weight"))?, &pfx("ffn_gate.weight"), ffn_first, ffn_share, false)?;
                    let up = upload_dense_rows(&mut gpu, &tensors.tensor(&pfx("ffn_up.weight"))?, &pfx("ffn_up.weight"), ffn_first, ffn_share, false)?;
                    let down = upload_dense_cols(&mut gpu, &tensors.tensor(&pfx("ffn_down.weight"))?, &pfx("ffn_down.weight"), ffn_first, ffn_share, false)?;
                    LayerFfn::Resident { gate, up, down }
                };

                layers.push(LayerWeights {
                    attn_norm,
                    post_attn_norm,
                    attn_q,
                    attn_k,
                    attn_v,
                    attn_gate,
                    attn_q_norm,
                    attn_k_norm,
                    attn_output,
                    ffn_norm,
                    post_ffw_norm,
                    ffn,
                    lora_attn_output: None,
                    lora_ffn_down: None,
                });
                gpu.charge(ledger::WEIGHTS);

                let is_swa = hp.swa[l];
                let kv_q8 = !is_swa && settings.kv_q8;
                // Round Full-layer physical capacity up to a 256-token page multiple so
                // `SharedPaged` base-pool configuration always reuses slot 0's Full KV in-place
                // even for non-256-multiple `--ctx-size` (e.g. `--ctx-size 1000000`, P1-2).
                let cache_rows = if is_swa {
                    hp.sliding_window + settings.batch
                } else {
                    settings.context.next_multiple_of(super::paged_kv::MUSE_KV_PAGE_SIZE)
                };
                let head_bytes = if kv_q8 { KV_Q8_HEAD_BYTES } else { hp.head_dim * 2 };
                let kv_bytes = (cache_rows * kv_share * head_bytes) as u64;
                let use_host_kv = !is_swa && settings.host_kv;
                let k_buf = if use_host_kv { gpu.host_buffer(kv_bytes)? } else { gpu.buffer(kv_bytes)? };
                let v_buf = if use_host_kv { gpu.host_buffer(kv_bytes)? } else { gpu.buffer(kv_bytes)? };
                kv.push(KvCache { k: k_buf, v: v_buf, rows: cache_rows, is_ring: is_swa, kv_q8 });
                gpu.charge(ledger::STATE);
            }

            let output_norm = upload_f32_tensor(&mut gpu, &tensors.tensor("output_norm.weight")?, "output_norm.weight")?;
            let output = upload_dense_rows(&mut gpu, &tensors.tensor("output.weight")?, "output.weight", vocab_first, vocab_rows, false)?;
            gpu.charge(ledger::WEIGHTS);
            let ffn_stage = if max_host_ffn_bytes > 0 {
                Some([gpu.buffer(max_host_ffn_bytes)?, gpu.buffer(max_host_ffn_bytes)?])
            } else {
                None
            };

            let b = settings.batch;
            let w = hp.width;
            let floats = |gpu: &mut Backend, n: usize| gpu.buffer((n * 4) as u64);
            let work = Work {
                embed_in: floats(&mut gpu, b * w)?,
                step_meta: floats(&mut gpu, STEP_META_WORDS)?,
                slot_descs: gpu.buffer((hp.layers * MAX_VERIFY_ROWS * std::mem::size_of::<straydog_gpu::ffi::sd_muse_slot_attn_desc>()) as u64)?,
                x: floats(&mut gpu, b * w)?,
                normed: floats(&mut gpu, b * w)?,
                q: floats(&mut gpu, b * q_share * hp.head_dim)?,
                k: floats(&mut gpu, b * kv_share * hp.head_dim)?,
                v: floats(&mut gpu, b * kv_share * hp.head_dim)?,
                attn_gate: floats(&mut gpu, b * q_share * hp.head_dim)?,
                attn_out: floats(&mut gpu, b * q_share * hp.head_dim)?,
                attn_scratch: floats(&mut gpu, MAX_VERIFY_ROWS * q_share * 64 * (hp.head_dim + 2))?,
                sub_part: floats(&mut gpu, b * w)?,
                sub_out: floats(&mut gpu, b * w)?,
                ffn_gate: floats(&mut gpu, b * ffn_share)?,
                ffn_up: floats(&mut gpu, b * ffn_share)?,
                ffn_hidden: floats(&mut gpu, b * ffn_share)?,
                positions: floats(&mut gpu, b)?,
                head_in: floats(&mut gpu, MAX_VERIFY_ROWS * w)?,
                logits: floats(&mut gpu, MAX_VERIFY_ROWS * vocab_rows + 1)?,
                topk_scratch: gpu.buffer((MAX_VERIFY_ROWS * (1024 + 64) * 8) as u64)?,
                topk_out: gpu.buffer(((MAX_VERIFY_ROWS * (64 * 2 + 1) + 1) * 4) as u64)?,
                scratch: gpu.buffer(settings.scratch_bytes)?,
            };

            let kv_compact_table = gpu.buffer((hp.layers as u64) * Backend::MUSE_KV_LAYER_DESC_BYTES)?;
            let k_ptrs: Vec<P> = kv.iter().map(|c| c.k.base() as P).collect();
            let v_ptrs: Vec<P> = kv.iter().map(|c| c.v.base() as P).collect();
            let c_rows: Vec<u64> = kv.iter().map(|c| c.rows as u64).collect();
            let c_ring: Vec<std::ffi::c_int> = kv.iter().map(|c| std::ffi::c_int::from(c.is_ring)).collect();
            let c_q8: Vec<std::ffi::c_int> = kv.iter().map(|c| std::ffi::c_int::from(c.kv_q8)).collect();
            gpu.muse_kv_table_init(
                &kv_compact_table,
                &k_ptrs,
                &v_ptrs,
                &c_rows,
                &c_ring,
                &c_q8,
                kv_share as u64,
            )?;

            shards.push(Shard {
                gpu,
                q_share,
                kv_share,
                ffn_share,
                vocab_first,
                vocab_rows,
                ones,
                rope_freqs,
                layers,
                kv,
                kv_compact_table,
                slot_kvs: Vec::new(),
                slot_compact_tables: Vec::new(),
                slot_page_tables: Vec::new(),
                page_table_len: 0,
                combined_kv: None,
                combined_kv_compact_table: None,
                output_norm,
                output,
                ffn_stage,
                lora_t: None,
                work,
                logits_host: vec![0.0f32; MAX_VERIFY_ROWS * vocab_rows + 1],
                topk_host: vec![0u32; MAX_VERIFY_ROWS * (64 * 2 + 1) + 1],
            });
        }
        progress("weights", hp.layers as u64, hp.layers as u64);

        let linked = if let [first, second] = &mut shards[..] {
            Backend::link_sums(&mut first.gpu, &mut second.gpu, (16 * hp.width) as u64).is_ok()
        } else {
            false
        };
        let (part_linked, part_link_rows) = if let [first, second] = &mut shards[..] {
            // 64 * width (~1.8 MiB/GPU) covers both 16-row target E2 verify and 4-slot x 16-row
            // batched DFlash2 drafting over PartLink; fall back to the original 16 * width if tight.
            if Backend::link_parts(&mut first.gpu, &mut second.gpu, (64 * hp.width) as u64).is_ok() {
                (true, 64)
            } else if Backend::link_parts(&mut first.gpu, &mut second.gpu, (16 * hp.width) as u64).is_ok() {
                (true, 16)
            } else {
                (false, 0)
            }
        } else {
            (false, 0)
        };
        shards.iter_mut().for_each(|shard| shard.gpu.charge(ledger::WORK));

        let context = settings.context;
        Ok(Engine {
            hp,
            settings,
            tensors,
            shards,
            linked,
            part_linked,
            part_link_rows,
            link_dirty: false,
            part_dirty: false,
            last_used_link: false,
            last_used_part: false,
            graph_warm: false,
            verify_graph_warm: [false; MAX_VERIFY_ROWS + 1],
            verify_tree_graph_warm: [false; MAX_VERIFY_ROWS + 1],
            lineage: next_lineage_id(),
            swa_valid_from: 0,
            position: 0,
            history: Vec::new(),
            dflash: None,
            last_verify_base: None,
            last_verify_len: 0,
            last_verify_tree: None,
            draft_calls: 0,
            draft_accepted: Vec::new(),
            draft_seconds: 0.0,
            images: Vec::new(),
            step_meta_host: [0u32; STEP_META_WORDS],
            lora_embedding: Vec::new(),
            adapters: Vec::new(),
            logits_need_softcap: false,
            logits_softcap_rows: 0,
            slot_layout: SlotLayout::Single,
            total_slots: 1,
            slot_rows: context,
            active_slot: 0,
            combined_single: false,
            slots: Vec::new(),
            combined_graph_warm: false,
            combined_verify_graph_warm: [false; MAX_VERIFY_ROWS + 1],
            combined_verify_tree_graph_warm: [false; MAX_VERIFY_ROWS + 1],
            e2_graphs: std::collections::HashMap::new(),
            e2_graphs_captured: 0,
            paged_pool: None,
            prefix_share: prefix_share_enabled(),
            prefix_share_hits: 0,
            prefix_share_pages_saved: 0,
            #[cfg(test)]
            inject_fail_cow_copy: None,
            #[cfg(test)]
            inject_fail_pt_upload: None,
        })
    }

    /// Total FP16 expansion bytes per shard for all resident quantized layer matrices (used to cap
    /// the pinned FP16 weight-expansion cache for multi-batch prefill).
    pub fn full_fp16_expansion_bytes(&self) -> u64 {
        let Some(shard) = self.shards.first() else {
            return 0;
        };
        let fp16_aligned = |m: &Dense| -> u64 {
            if m.kind == 1 {
                0
            } else {
                (m.rows * m.cols * 2 + 255) & !255
            }
        };
        let mut total = 0u64;
        for layer in &shard.layers {
            total += fp16_aligned(&layer.attn_q)
                + fp16_aligned(&layer.attn_k)
                + fp16_aligned(&layer.attn_v)
                + fp16_aligned(&layer.attn_gate)
                + fp16_aligned(&layer.attn_output);
            if let LayerFfn::Resident { gate, up, down } = &layer.ffn {
                total += fp16_aligned(gate) + fp16_aligned(up) + fp16_aligned(down);
            }
        }
        total
    }

    /// Allocate a pinned FP16 expansion cache of `bytes` per GPU after all model, adapter, drafter
    /// and vision weights are placed. Safe to skip if `bytes == 0`.
    pub fn enable_expansion_cache(&mut self, bytes: u64) -> Result<()> {
        if bytes == 0 || self.settings.expansion_bytes > 0 {
            return Ok(());
        }
        for shard in &self.shards {
            shard.gpu.keep_expansions(bytes)?;
        }
        self.settings.expansion_bytes = bytes;
        Ok(())
    }

    /// Count what each device allocated since the last charge as `part`'s ([`Backend::charge`]).
    pub fn charge(&mut self, part: &'static str) {
        self.shards.iter_mut().for_each(|shard| shard.gpu.charge(part));
    }

    /// Each layer's K/V bytes, whether they lie in host memory, and whether its feed-forward weights do: every device's.
    pub fn shown_layers(&self) -> serde_json::Value {
        let layers = 0..self.hp.layers;
        let bytes = |layer: usize| self.shards.iter().map(|shard| shard.kv[layer].k.bytes + shard.kv[layer].v.bytes).sum::<u64>();
        serde_json::json!({
            "kv_bytes": layers.clone().map(bytes).collect::<Vec<_>>(),
            "kv_host": layers.clone().map(|layer| self.settings.host_kv && !self.hp.swa[layer]).collect::<Vec<_>>(),
            "ffn_host": layers.map(|layer| matches!(self.shards[0].layers[layer].ffn, LayerFfn::HostStaged { .. })).collect::<Vec<_>>(),
        })
    }

    /// Add a LoRA adapter (a GGUF adapter file) at `strength` (`--lora` is 1): its terms on `attn_output`, `ffn_down` and the
    /// token embedding are added where those are computed ([`lora`]), on every device its share. Only before the first pass, so
    /// that no graph recorded without it is replayed; an adapter that changes any other weight, or does not fit, is refused.
    pub fn attach_lora(&mut self, path: &Path, strength: f32) -> Result<AttachedLora> {
        let adapter = lora::read(path, super::ARCHITECTURE, strength)?;
        self.attach_adapter(&adapter)
    }

    /// [`Engine::attach_lora`] for an adapter already read.
    pub fn attach_adapter(&mut self, adapter: &lora::Adapter) -> Result<AttachedLora> {
        if self.position != 0
            || self.graph_warm
            || self.verify_graph_warm.iter().chain(&self.verify_tree_graph_warm).any(|warm| *warm)
        {
            return Err("a LoRA adapter is attached before the engine's first pass".into());
        }
        let attn_in = self.hp.heads * self.hp.head_dim;
        let width = self.hp.width;
        lora::check(adapter, self.hp.layers, width, attn_in, self.hp.ffn, self.hp.vocabulary)?;
        for (part, shard) in self.shards.iter_mut().enumerate() {
            let attn_share = shard.q_share * self.hp.head_dim;
            let ffn_share = shard.ffn_share;
            let mut max_rank = 0u64;
            for (l, layer) in shard.layers.iter_mut().enumerate() {
                for (site, first, share, slot) in [
                    (lora::SITES[0], part * attn_share, attn_share, &mut layer.lora_attn_output),
                    (lora::SITES[1], part * ffn_share, ffn_share, &mut layer.lora_ffn_down),
                ] {
                    if let Some(pair) = adapter.pairs.get(&format!("blk.{l}.{site}")) {
                        let a_cols = lora::a_columns(pair, first, share);
                        let b_t = lora::b_transposed_scaled(pair);
                        merge_lora_site(&mut shard.gpu, slot, &a_cols, &b_t, pair.rank, share, width)?;
                    }
                    if let Some(s) = slot.as_ref() {
                        max_rank = max_rank.max(s.rank);
                    }
                }
            }
            if max_rank > 0 {
                let need_bytes = (self.settings.batch as u64) * max_rank * 4;
                if shard.lora_t.as_ref().is_none_or(|buf| buf.bytes < need_bytes) {
                    let new_buf = shard.gpu.buffer(need_bytes)?;
                    if let Some(old) = shard.lora_t.replace(new_buf) {
                        shard.gpu.release_buffer(old)?;
                    }
                }
            }
        }
        if let Some(pair) = adapter.pairs.get(lora::EMBEDDING) {
            self.lora_embedding.push(lora::EmbeddingLora::from_pair(pair));
        }
        let attached = AttachedLora {
            name: adapter.name.clone(),
            sha256: adapter.sha256.clone(),
            strength: adapter.strength,
            rank: adapter.rank(),
            sites: adapter.pairs.len(),
        };
        self.adapters.push(attached.clone());
        Ok(attached)
    }

    /// The LoRA adapters attached ([`Engine::attach_lora`]), in order.
    pub fn adapters(&self) -> &[AttachedLora] {
        &self.adapters
    }

    pub fn hparams(&self) -> &Hparams {
        &self.hp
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

    pub fn active_slot(&self) -> usize {
        self.active_slot
    }

    pub fn slot_context(&self) -> usize {
        self.slot_rows
    }

    /// Per-GPU VRAM bytes required by one additional full S1 slot (`IndependentFull`:
    /// Full KV + SWA ring + DFlash2 ring + `kv_compact_table` + 128 MiB Graph margin).
    pub fn one_slot_vram_bytes(&self) -> u64 {
        let Some(shard) = self.shards.first() else {
            return 0;
        };
        let kv_total: u64 = shard.kv.iter().map(|c| c.k.bytes + c.v.bytes).sum();
        let table_bytes = (self.hp.layers as u64) * Backend::MUSE_KV_LAYER_DESC_BYTES;
        let dflash_rings = self.dflash.as_ref().map_or(0, DFlashDrafter::ring_bytes_per_shard);
        kv_total
            .saturating_add(table_bytes)
            .saturating_add(dflash_rings)
            .saturating_add(128 << 20)
    }

    /// Per-GPU VRAM bytes required by one additional `FixedSplit` S1 slot (shares Full KV via
    /// sub-slices, allocates SWA ring + DFlash2 ring + `kv_compact_table` + 128 MiB Graph margin).
    pub fn fixed_split_extra_vram_bytes(&self) -> u64 {
        let Some(shard) = self.shards.first() else {
            return 0;
        };
        let swa_total: u64 = shard.kv.iter().filter(|c| c.is_ring).map(|c| c.k.bytes + c.v.bytes).sum();
        let table_bytes = (self.hp.layers as u64) * Backend::MUSE_KV_LAYER_DESC_BYTES;
        let dflash_rings = self.dflash.as_ref().map_or(0, DFlashDrafter::ring_bytes_per_shard);
        swa_total
            .saturating_add(table_bytes)
            .saturating_add(dflash_rings)
            .saturating_add(128 << 20)
    }

    /// Configure multi-slot S1 VRAM state after `N=1` weights, LoRA, DFlash2, vision, and FP16
    /// expansion cache are all placed. Rolls back all newly allocated buffers on error so `Single`
    /// remains completely untouched.
    pub fn configure_slots(&mut self, total_slots: usize, layout: SlotLayout, slot_rows: usize) -> Result<()> {
        if total_slots <= 1 || layout == SlotLayout::Single {
            return Ok(());
        }
        if self.total_slots > 1 {
            return Err("Muse-Glimmer S1 slots are already configured".into());
        }
        if layout == SlotLayout::FixedSplit
            && (slot_rows == 0 || slot_rows.saturating_mul(total_slots) > self.settings.context)
        {
            return Err(format!(
                "invalid Muse-Glimmer FixedSplit geometry: {total_slots} x {slot_rows} > context {}",
                self.settings.context
            ));
        }

        let init_table = |gpu: &mut Backend,
                          kv: &[KvCache],
                          kv_share: usize,
                          pt: Option<P>,
                          pt_len: u64,
                          page_size: u64,
                          tracked: &mut Vec<Buffer>|
         -> Result<Buffer> {
            let tbl = gpu.buffer((kv.len() as u64) * Backend::MUSE_KV_LAYER_DESC_BYTES)?;
            tracked.push(tbl);
            let k_ptrs: Vec<P> = kv.iter().map(|c| c.k.base() as P).collect();
            let v_ptrs: Vec<P> = kv.iter().map(|c| c.v.base() as P).collect();
            let c_rows: Vec<u64> = kv.iter().map(|c| c.rows as u64).collect();
            let c_ring: Vec<std::ffi::c_int> = kv.iter().map(|c| std::ffi::c_int::from(c.is_ring)).collect();
            let c_q8: Vec<std::ffi::c_int> = kv.iter().map(|c| std::ffi::c_int::from(c.kv_q8)).collect();
            gpu.muse_kv_table_init_paged(
                &tbl,
                &k_ptrs,
                &v_ptrs,
                &c_rows,
                &c_ring,
                &c_q8,
                kv_share as u64,
                pt,
                pt_len,
                page_size,
            )?;
            Ok(tbl)
        };

        let mut newly_alloc: Vec<Vec<Buffer>> = vec![Vec::new(); self.shards.len()];
        let mut built_kvs: Vec<Vec<Vec<KvCache>>> = Vec::with_capacity(self.shards.len());
        let mut built_tables: Vec<Vec<Buffer>> = Vec::with_capacity(self.shards.len());
        let mut built_page_tables: Vec<Vec<Buffer>> = Vec::with_capacity(self.shards.len());
        let mut built_combined: Vec<Option<(Vec<KvCache>, Buffer)>> = Vec::with_capacity(self.shards.len());
        let mut built_pool: Option<super::paged_kv::PagedKvPool> = None;
        let mut built_pt_len = 0usize;

        let build_res: Result<()> = (|| {
            if layout == SlotLayout::SharedPaged {
                let page_sz = super::paged_kv::MUSE_KV_PAGE_SIZE;
                let base_pages = self.settings.context.div_ceil(page_sz).max(1);
                // `slot_rows` carries the target physical pool page count when `> base_pages`,
                // else defaults to `base_pages` (minimum 1 full context, up to 1M = 4,096 pages).
                let target_pages = if slot_rows >= base_pages { slot_rows } else { base_pages };
                let pool = super::paged_kv::PagedKvPool::new(total_slots, self.settings.context, target_pages)?;
                built_pt_len = pool.max_logical_pages();
                built_pool = Some(pool);
            }
            for (shard, tracked) in self.shards.iter_mut().zip(&mut newly_alloc) {
                let mut per_slot_kvs: Vec<Vec<KvCache>> = Vec::with_capacity(total_slots);
                let mut per_slot_tables: Vec<Buffer> = Vec::with_capacity(total_slots);
                let mut per_slot_pts: Vec<Buffer> = Vec::new();
                match layout {
                    SlotLayout::IndependentFull => {
                        per_slot_kvs.push(shard.kv.clone());
                        per_slot_tables.push(shard.kv_compact_table);
                        for _ in 1..total_slots {
                            let mut kv = Vec::with_capacity(self.hp.layers);
                            for base_c in &shard.kv {
                                let k = shard.gpu.buffer(base_c.k.bytes)?;
                                tracked.push(k);
                                let v = shard.gpu.buffer(base_c.v.bytes)?;
                                tracked.push(v);
                                kv.push(KvCache {
                                    k,
                                    v,
                                    rows: base_c.rows,
                                    is_ring: base_c.is_ring,
                                    kv_q8: base_c.kv_q8,
                                });
                            }
                            let tbl = init_table(&mut shard.gpu, &kv, shard.kv_share, None, 0, 0, tracked)?;
                            per_slot_kvs.push(kv);
                            per_slot_tables.push(tbl);
                        }
                        built_combined.push(None);
                    }
                    SlotLayout::FixedSplit => {
                        let base_kv = shard.kv.clone();
                        let base_table = shard.kv_compact_table;
                        for s in 0..total_slots {
                            let mut kv = Vec::with_capacity(self.hp.layers);
                            for base_c in &base_kv {
                                if base_c.is_ring {
                                    if s == 0 {
                                        kv.push(*base_c);
                                    } else {
                                        let k = shard.gpu.buffer(base_c.k.bytes)?;
                                        tracked.push(k);
                                        let v = shard.gpu.buffer(base_c.v.bytes)?;
                                        tracked.push(v);
                                        kv.push(KvCache {
                                            k,
                                            v,
                                            rows: base_c.rows,
                                            is_ring: true,
                                            kv_q8: false,
                                        });
                                    }
                                } else {
                                    let head_b = if base_c.kv_q8 { KV_Q8_HEAD_BYTES } else { self.hp.head_dim * 2 };
                                    let row_b = (shard.kv_share * head_b) as u64;
                                    let slice_bytes = (slot_rows as u64) * row_b;
                                    let offset = (s as u64) * slice_bytes;
                                    kv.push(KvCache {
                                        k: base_c.k.slice(offset, slice_bytes),
                                        v: base_c.v.slice(offset, slice_bytes),
                                        rows: slot_rows,
                                        is_ring: false,
                                        kv_q8: base_c.kv_q8,
                                    });
                                }
                            }
                            let tbl = init_table(&mut shard.gpu, &kv, shard.kv_share, None, 0, 0, tracked)?;
                            per_slot_kvs.push(kv);
                            per_slot_tables.push(tbl);
                        }
                        built_combined.push(Some((base_kv, base_table)));
                    }
                    SlotLayout::SharedPaged => {
                        let pool_ref = built_pool.as_ref().unwrap();
                        let pool_rows = pool_ref.total_rows();
                        let pt_len = pool_ref.max_logical_pages();
                        let page_sz = pool_ref.page_size() as u64;
                        let init_unmapped = vec![-1i32; pt_len];
                        let init_bytes: &[u8] = unsafe {
                            std::slice::from_raw_parts(init_unmapped.as_ptr().cast(), pt_len * 4)
                        };
                        // Build shared physical pool KV descriptors across all 13 Full layers.
                        // If `pool_rows <= base_c.rows`, reuse slot 0's Full-layer allocation zero-copy;
                        // otherwise allocate an expanded shared physical pool buffer.
                        let base_kv = shard.kv.clone();
                        let mut shared_full: Vec<Option<KvCache>> = vec![None; self.hp.layers];
                        for (l, base_c) in base_kv.iter().enumerate() {
                            if !base_c.is_ring {
                                if pool_rows <= base_c.rows {
                                    shared_full[l] = Some(KvCache {
                                        k: base_c.k,
                                        v: base_c.v,
                                        rows: pool_rows,
                                        is_ring: false,
                                        kv_q8: base_c.kv_q8,
                                    });
                                } else {
                                    let head_b = if base_c.kv_q8 { KV_Q8_HEAD_BYTES } else { self.hp.head_dim * 2 };
                                    let bytes = (pool_rows * shard.kv_share * head_b) as u64;
                                    let k = shard.gpu.buffer(bytes)?;
                                    tracked.push(k);
                                    let v = shard.gpu.buffer(bytes)?;
                                    tracked.push(v);
                                    shared_full[l] = Some(KvCache {
                                        k,
                                        v,
                                        rows: pool_rows,
                                        is_ring: false,
                                        kv_q8: base_c.kv_q8,
                                    });
                                }
                            }
                        }
                        for s in 0..total_slots {
                            let pt_buf = shard.gpu.buffer((pt_len * 4) as u64)?;
                            tracked.push(pt_buf);
                            shard.gpu.write_buffer(&pt_buf, 0, init_bytes)?;
                            per_slot_pts.push(pt_buf);
                            let mut kv = Vec::with_capacity(self.hp.layers);
                            for (l, base_c) in base_kv.iter().enumerate() {
                                if base_c.is_ring {
                                    if s == 0 {
                                        kv.push(*base_c);
                                    } else {
                                        let k = shard.gpu.buffer(base_c.k.bytes)?;
                                        tracked.push(k);
                                        let v = shard.gpu.buffer(base_c.v.bytes)?;
                                        tracked.push(v);
                                        kv.push(KvCache {
                                            k,
                                            v,
                                            rows: base_c.rows,
                                            is_ring: true,
                                            kv_q8: false,
                                        });
                                    }
                                } else {
                                    kv.push(shared_full[l].unwrap());
                                }
                            }
                            let tbl = init_table(
                                &mut shard.gpu,
                                &kv,
                                shard.kv_share,
                                Some(pt_buf.base() as P),
                                pt_len as u64,
                                page_sz,
                                tracked,
                            )?;
                            per_slot_kvs.push(kv);
                            per_slot_tables.push(tbl);
                        }
                        built_combined.push(None);
                    }
                    _ => return Err(format!("unsupported Muse-Glimmer slot layout {:?}", layout)),
                }
                built_kvs.push(per_slot_kvs);
                built_tables.push(per_slot_tables);
                built_page_tables.push(per_slot_pts);
            }
            if let Some(df) = self.dflash.as_mut() {
                df.configure_slots(&mut self.shards, total_slots)?;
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

        for (((shard, kvs), pts), (tables, combined)) in self
            .shards
            .iter_mut()
            .zip(built_kvs)
            .zip(built_page_tables)
            .zip(built_tables.into_iter().zip(built_combined))
        {
            // If SharedPaged allocated larger shared Full buffers, release superseded slot 0 base Full buffers.
            if layout == SlotLayout::SharedPaged {
                for (l, old_c) in shard.kv.iter().enumerate() {
                    if !old_c.is_ring && kvs[0][l].k.base() != old_c.k.base() {
                        let _ = shard.gpu.release_buffer(old_c.k);
                        let _ = shard.gpu.release_buffer(old_c.v);
                    }
                }
                let _ = shard.gpu.release_buffer(shard.kv_compact_table);
            }
            shard.kv = kvs[0].clone();
            shard.kv_compact_table = tables[0];
            shard.slot_kvs = kvs;
            shard.slot_compact_tables = tables;
            shard.slot_page_tables = pts;
            shard.page_table_len = built_pt_len;
            if let Some((ckv, ctbl)) = combined {
                shard.combined_kv = Some(ckv);
                shard.combined_kv_compact_table = Some(ctbl);
            }
        }
        self.charge(ledger::STATE);
        self.slot_layout = layout;
        self.total_slots = total_slots;
        self.slot_rows = if layout == SlotLayout::FixedSplit {
            slot_rows
        } else {
            self.settings.context
        };
        self.paged_pool = built_pool;
        self.active_slot = 0;
        self.combined_single = false;
        self.slots = (0..total_slots).map(|_| SlotState::new_empty()).collect();
        Ok(())
    }

    fn save_active_slot(&mut self) {
        if let Some(st) = self.slots.get_mut(self.active_slot) {
            st.lineage = self.lineage;
            st.swa_valid_from = self.swa_valid_from;
            st.position = self.position;
            std::mem::swap(&mut st.history, &mut self.history);
            std::mem::swap(&mut st.images, &mut self.images);
            st.graph_warm = self.graph_warm;
            st.verify_graph_warm = self.verify_graph_warm;
            st.verify_tree_graph_warm = self.verify_tree_graph_warm;
        }
    }

    fn load_active_slot(&mut self) {
        if let Some(st) = self.slots.get_mut(self.active_slot) {
            self.lineage = st.lineage;
            self.swa_valid_from = st.swa_valid_from;
            self.position = st.position;
            std::mem::swap(&mut self.history, &mut st.history);
            std::mem::swap(&mut self.images, &mut st.images);
            self.graph_warm = st.graph_warm;
            self.verify_graph_warm = st.verify_graph_warm;
            self.verify_tree_graph_warm = st.verify_tree_graph_warm;
        }
        for shard in &mut self.shards {
            if let Some(kv) = shard.slot_kvs.get(self.active_slot) {
                shard.kv = kv.clone();
            }
            if let Some(&tbl) = shard.slot_compact_tables.get(self.active_slot) {
                shard.kv_compact_table = tbl;
            }
        }
    }

    /// Switch active S1 slot to `slot` in O(1), flushing any deferred DFlash2 tap on the previous
    /// slot before switching. No-op when `total_slots == 1` or `slot == active_slot`.
    pub fn select_slot(&mut self, slot: usize) -> Result<()> {
        if self.total_slots <= 1 || slot == self.active_slot {
            return Ok(());
        }
        if slot >= self.total_slots {
            return Err(format!("Muse-Glimmer slot {slot} out of range (total {})", self.total_slots));
        }
        if self.combined_single {
            return Err("cannot switch Muse-Glimmer S1 slot while in combined-single mode".into());
        }
        // Flush any deferred DFlash2 tap into the outgoing slot's KV ring before switching.
        if let Some(df) = self.dflash.as_mut() {
            if let Err(err) = df.flush_pending(&mut self.shards, self.linked, self.part_linked, self.settings.half_gemm) {
                if self.shards.len() > 1 {
                    self.part_dirty = true;
                    self.link_dirty = true;
                }
                return Err(format!("Straydog engine lost: Muse-Glimmer flush_pending before slot switch failed: {err}"));
            }
        }
        self.last_verify_base = None;
        self.last_verify_len = 0;
        self.last_verify_tree = None;
        self.save_active_slot();
        self.active_slot = slot;
        self.load_active_slot();
        if let Some(df) = self.dflash.as_mut() {
            df.select_slot(slot);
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
        if slot == self.active_slot {
            self.reset();
            return;
        }
        if let Some(st) = self.slots.get_mut(slot) {
            st.lineage = next_lineage_id();
            st.swa_valid_from = 0;
            st.position = 0;
            st.history.clear();
            st.images.clear();
        }
        if self.slot_layout == SlotLayout::SharedPaged {
            // NEVER zero the shared physical Full-KV pool; release only `slot`'s owned pages into
            // `deferred_free` (preserving admission reservation across cold-start `resume()` resets;
            // `release_slot` clears the reservation when the slot transitions to `Free`).
            if let Some(pool) = self.paged_pool.as_mut() {
                pool.clear_slot_pages(slot);
            }
            // Upload cleared page table; if upload fails, sticky `slot_table_dirty[slot]` remains
            // true so the next `ensure_paged_write` retries and propagates any persistent error.
            let _sync_ok = self.sync_slot_page_table(slot).is_ok();
            for shard in &mut self.shards {
                if let Some(kvs) = shard.slot_kvs.get(slot) {
                    for kv in kvs {
                        if kv.is_ring {
                            let _ = shard.gpu.zero(&kv.k);
                            let _ = shard.gpu.zero(&kv.v);
                        }
                    }
                }
            }
        } else {
            for shard in &mut self.shards {
                if let Some(kvs) = shard.slot_kvs.get(slot) {
                    for kv in kvs {
                        let _ = shard.gpu.zero(&kv.k);
                        let _ = shard.gpu.zero(&kv.v);
                    }
                }
            }
        }
        if let Some(df) = self.dflash.as_mut() {
            df.reset_slot(slot, 0);
        }
    }

    /// Bytes required per GPU for 1 physical 256-token Full-KV page across all Full layers (K+V).
    pub fn paged_pool_page_bundle_bytes(&self) -> u64 {
        let Some(shard) = self.shards.first() else {
            return 0;
        };
        let full_layers = shard.kv.iter().filter(|kv| !kv.is_ring).count() as u64;
        let head_b = if self.settings.kv_q8 { KV_Q8_HEAD_BYTES as u64 } else { self.hp.head_dim as u64 * 2 };
        full_layers * 2 * (super::paged_kv::MUSE_KV_PAGE_SIZE as u64) * (shard.kv_share as u64) * head_b
    }

    pub fn set_prefix_share(&mut self, enabled: bool) {
        self.prefix_share = enabled;
    }

    pub fn prefix_share_active(&self) -> bool {
        self.prefix_share && self.slot_layout == SlotLayout::SharedPaged && self.paged_pool.is_some()
    }

    pub fn prefix_share_stats(&self) -> (u64, u64) {
        (self.prefix_share_hits, self.prefix_share_pages_saved)
    }

    fn lora_signature(&self) -> Vec<(String, u64)> {
        self.adapters
            .iter()
            .map(|a| (a.sha256.clone(), (a.strength as f64).to_bits()))
            .collect()
    }

    fn slot_snapshot_meta(&self, slot: usize) -> Option<(u64, usize, &[u32], &[(usize, Arc<Vec<f32>>)])> {
        if slot == self.active_slot {
            Some((self.lineage, self.position, &self.history, &self.images))
        } else {
            self.slots
                .get(slot)
                .map(|st| (st.lineage, st.position, st.history.as_slice(), st.images.as_slice()))
        }
    }

    /// Invalidate only the SWA and DFlash2 rings on `slot` after a recoverable PartLink void pass,
    /// rewinding `position`/`history`/pages back to `valid_len` (the last committed token count
    /// before the void pass) while preserving Full-KV pages `[0..valid_len)`, lineage, and
    /// `admitted_seq` so the subsequent retry restores its own checkpoint in-place with fresh rings.
    pub fn invalidate_rings_for_void(&mut self, slot: usize, valid_len: usize) -> bool {
        if self.slot_layout != SlotLayout::SharedPaged || slot >= self.total_slots {
            return false;
        }
        let keep_len = if slot == self.active_slot {
            let keep = valid_len.min(self.position);
            self.position = keep;
            self.history.truncate(keep);
            self.swa_valid_from = usize::MAX;
            self.last_verify_base = None;
            self.last_verify_len = 0;
            self.last_verify_tree = None;
            keep
        } else if let Some(st) = self.slots.get_mut(slot) {
            let keep = valid_len.min(st.position);
            st.position = keep;
            st.history.truncate(keep);
            st.swa_valid_from = usize::MAX;
            keep
        } else {
            return false;
        };
        self.truncate_slot_paged(slot, keep_len);
        if let Some(df) = self.dflash.as_mut() {
            df.invalidate_slot_ring(slot);
        }
        true
    }

    /// Find an eligible live/kept source slot whose GPU Full-KV pages `[0..floor(P/256))` match
    /// `snap` bit-for-bit (`lineage`, token history, image spans, LoRA signature, and `kv_q8`).
    /// Prefers an already-`Active` source slot (0 extra pinned tail), then the shortest materialized
    /// `Kept` slot. Returns `Some((src_slot, shared_full_pages))`.
    pub fn plan_prefix_share(
        &self,
        dst_slot: usize,
        snap: &Snapshot,
        active_slots: &[usize],
    ) -> Option<(usize, usize)> {
        if !self.prefix_share_active() {
            return None;
        }
        let pool = self.paged_pool.as_ref()?;
        let shared_full_pages = snap.position / super::paged_kv::MUSE_KV_PAGE_SIZE;
        if shared_full_pages == 0 || snap.lineage == 0 {
            return None;
        }
        if snap.kv_q8 != self.settings.kv_q8 || snap.lora_sig != self.lora_signature() {
            return None;
        }
        // Check destination slot's images against snapshot images over `[0..snap.position)`.
        // Note: on a fresh/Free slot `dst_images` is empty until `set_images` runs after admission,
        // so image prompts on Free slots conservatively skip prefix sharing (safe, never mismatches).
        let (_, _, _, dst_images) = self.slot_snapshot_meta(dst_slot)?;
        if !images_prefix_equal(dst_images, &snap.images, snap.position, self.hp.width) {
            return None;
        }
        // If tokens contain any image token inside `[0..snap.position)` and `snap.images` is empty
        // (e.g. an imported or skipped-image snapshot), refuse sharing to avoid image mismatch.
        let has_img_tok = snap.history.iter().any(|&t| t >= crate::vision::IMAGE_TOKEN);
        if has_img_tok && snap.images.is_empty() {
            return None;
        }

        let mut best: Option<(bool, usize, usize)> = None; // (not_active, src_mat_pages, src_slot)
        for src_slot in 0..self.total_slots {
            if src_slot == dst_slot {
                continue;
            }
            if pool.slot_materialized_pages(src_slot) < shared_full_pages {
                continue;
            }
            let Some((src_lineage, src_pos, src_hist, src_images)) = self.slot_snapshot_meta(src_slot) else {
                continue;
            };
            if src_lineage != snap.lineage || src_pos < snap.position {
                continue;
            }
            if src_hist.len() < snap.position || src_hist[..snap.position] != snap.history[..] {
                continue;
            }
            if !images_prefix_equal(src_images, &snap.images, snap.position, self.hp.width) {
                continue;
            }
            let key = (!active_slots.contains(&src_slot), pool.slot_materialized_pages(src_slot), src_slot);
            if best.is_none_or(|cur| key < cur) {
                best = Some(key);
            }
        }
        best.map(|(_, _, src_slot)| (src_slot, shared_full_pages))
    }

    pub fn slot_prefix_intact_at(&self, slot: usize, snap: &Snapshot) -> bool {
        if snap.lineage == 0 {
            return false;
        }
        let Some((lineage, pos, hist, _)) = self.slot_snapshot_meta(slot) else {
            return false;
        };
        lineage == snap.lineage
            && pos >= snap.position
            && hist.len() >= snap.position
            && hist[..snap.position] == snap.history[..]
    }

    pub fn can_admit_paged_pages(&self, required_tokens: usize, active_slots: &[usize]) -> bool {
        self.paged_pool
            .as_ref()
            .is_none_or(|pool| pool.can_reserve_with_active(required_tokens, active_slots))
    }

    pub fn can_admit_paged_pages_keeping(
        &self,
        slot: usize,
        required_tokens: usize,
        active_slots: &[usize],
        keep_intact_pages: usize,
    ) -> bool {
        self.paged_pool.as_ref().is_none_or(|pool| {
            pool.can_reserve_keeping_slot_prefix(slot, required_tokens, active_slots, keep_intact_pages)
        })
    }

    pub fn can_admit_paged_pages_sharing(
        &self,
        required_tokens: usize,
        active_slots: &[usize],
        src_slot: usize,
        shared_full_pages: usize,
    ) -> bool {
        self.paged_pool.as_ref().is_some_and(|pool| {
            pool.can_reserve_with_active_sharing(required_tokens, active_slots, src_slot, shared_full_pages)
        })
    }

    pub fn reserve_slot_pages(
        &mut self,
        slot: usize,
        required_tokens: usize,
        bounded: bool,
        fresh_admit: bool,
    ) -> Result<bool> {
        let Some(pool) = self.paged_pool.as_mut() else {
            return Ok(true);
        };
        pool.reserve_slot(slot, required_tokens, bounded, fresh_admit)
    }

    pub fn reserve_slot_pages_keeping(
        &mut self,
        slot: usize,
        required_tokens: usize,
        keep_intact_pages: usize,
        bounded: bool,
        fresh_admit: bool,
    ) -> Result<bool> {
        let Some(pool) = self.paged_pool.as_mut() else {
            return Ok(true);
        };
        pool.reserve_slot_keeping_prefix(slot, required_tokens, keep_intact_pages, bounded, fresh_admit)
    }

    pub fn reserve_slot_pages_for_share(
        &mut self,
        slot: usize,
        required_tokens: usize,
        src_slot: usize,
        shared_full_pages: usize,
        bounded: bool,
        fresh_admit: bool,
    ) -> Result<bool> {
        let Some(pool) = self.paged_pool.as_mut() else {
            return Ok(false);
        };
        pool.reserve_slot_for_share(slot, required_tokens, src_slot, shared_full_pages, bounded, fresh_admit)
    }

    pub fn release_slot_reservation(&mut self, slot: usize) {
        if let Some(pool) = self.paged_pool.as_mut() {
            pool.release_slot_reservation(slot);
        }
    }

    /// Release `slot` completely to `Free`: clears GPU pages AND admission reservation.
    pub fn release_slot(&mut self, slot: usize) {
        self.reset_slot(slot);
        self.release_slot_reservation(slot);
    }

    pub fn shrink_slot_reservation(&mut self, slot: usize) {
        if let Some(pool) = self.paged_pool.as_mut() {
            pool.shrink_reservation_to_materialized(slot);
        }
    }

    pub fn select_preemption_victim(&self, requester_slot: usize, active_slots: &[usize]) -> Option<usize> {
        self.paged_pool
            .as_ref()
            .and_then(|pool| pool.select_preemption_victim(requester_slot, active_slots))
    }

    pub fn paged_pool_stats(&self) -> Option<(usize, usize, usize, usize)> {
        self.paged_pool.as_ref().map(|p| {
            (p.total_pages(), p.free_pages_now(), p.deferred_pages_count(), p.total_reserved_pages())
        })
    }

    /// Device pointer of shard 0's first Full-attention layer K cache (used by tests to verify
    /// zero-copy in-place reuse when configuring base-size `SharedPaged` pools).
    pub fn first_full_kv_k_ptr(&self) -> Option<usize> {
        self.shards
            .first()
            .and_then(|s| s.kv.iter().find(|c| !c.is_ring))
            .map(|c| c.k.base() as usize)
    }

    fn upload_slot_page_table_slice(&mut self, slot: usize, host_pt: &[i32]) -> Result<()> {
        let bytes: &[u8] = unsafe {
            std::slice::from_raw_parts(host_pt.as_ptr().cast(), host_pt.len() * 4)
        };
        for shard in &mut self.shards {
            #[cfg(test)]
            if let Some(rem) = self.inject_fail_pt_upload.as_mut() {
                if *rem == 0 {
                    self.inject_fail_pt_upload = None;
                    return Err("injected GPU page-table upload failure".into());
                }
                *rem -= 1;
            }
            if let Some(&pt_buf) = shard.slot_page_tables.get(slot) {
                shard.gpu.write_buffer(&pt_buf, 0, bytes)?;
            }
        }
        Ok(())
    }

    fn sync_slot_page_table(&mut self, slot: usize) -> Result<()> {
        let Some(host_pt) = self.paged_pool.as_ref().map(|p| p.build_host_page_table(slot)) else {
            return Ok(());
        };
        match self.upload_slot_page_table_slice(slot, &host_pt) {
            Ok(()) => {
                if let Some(pool) = self.paged_pool.as_mut() {
                    pool.clear_table_dirty(slot);
                }
                Ok(())
            }
            Err(err) => {
                if let Some(pool) = self.paged_pool.as_mut() {
                    pool.mark_table_dirty(slot);
                }
                Err(err)
            }
        }
    }

    /// Ensure `[pos0, pos1)` on `slot` has mapped, privately writable Full-KV pages on GPU using
    /// 2-phase CoW (`M3a`):
    /// 1. `prepare_cow_plan` pops only destination physical pages from `free_list` without mutating
    ///    `refcounts`, `slot_pages`, or reservations (reclaiming `deferred_free` after host-blocking
    ///    stream sync across all shards if needed).
    /// 2. Executes GPU `muse_kv_copy_page` across all shards; on any error, calls `abort_cow_plan`
    ///    (sending all allocated `dst` pages to `deferred_free` and setting sticky `table_dirty = true`).
    /// 3. Uploads `plan.provisional_table` to all shards; on any error, calls `abort_cow_plan`.
    /// 4. Commits `commit_cow_plan` ONLY after all GPU copies and page-table uploads succeed.
    fn ensure_paged_write(&mut self, slot: usize, pos0: usize, pos1: usize) -> Result<()> {
        if self.slot_layout != SlotLayout::SharedPaged {
            return Ok(());
        }
        if pos1 <= pos0 {
            if self.paged_pool.as_ref().is_some_and(|p| p.is_table_dirty(slot)) {
                self.sync_slot_page_table(slot)?;
            }
            return Ok(());
        }
        let plan = {
            let pool = self.paged_pool.as_mut().ok_or("missing SharedPaged pool")?;
            match pool.prepare_cow_plan(slot, pos0, pos1) {
                Ok(p) => p,
                Err(first_err) => {
                    if pool.deferred_pages_count() == 0 {
                        return Err(first_err);
                    }
                    // Host-blocking stream sync across all shards so every prior GPU kernel reading
                    // deferred-free physical pages has finished before any page is reclaimed.
                    for shard in &mut self.shards {
                        // SAFETY: empty batch with sync=true only calls hipStreamSynchronize(d.stream).
                        unsafe {
                            shard.gpu.muse_kv_transfer_batch(&[], &[], &[], true, true)?;
                        }
                    }
                    pool.reclaim_all_synced();
                    pool.prepare_cow_plan(slot, pos0, pos1)?
                }
            }
        };
        if !plan.cow_copies.is_empty() {
            let layers = self.hp.layers as u64;
            let page_sz = super::paged_kv::MUSE_KV_PAGE_SIZE as u64;
            for &(_lp, src_p, dst_p) in &plan.cow_copies {
                for shard in &mut self.shards {
                    #[cfg(test)]
                    if let Some(rem) = self.inject_fail_cow_copy.as_mut() {
                        if *rem == 0 {
                            self.inject_fail_cow_copy = None;
                            if let Some(pool) = self.paged_pool.as_mut() {
                                pool.abort_cow_plan(plan);
                            }
                            return Err("injected GPU muse_kv_copy_page failure".into());
                        }
                        *rem -= 1;
                    }
                    let tbl = shard
                        .slot_compact_tables
                        .get(slot)
                        .copied()
                        .unwrap_or(shard.kv_compact_table);
                    if let Err(err) = shard.gpu.muse_kv_copy_page(
                        &tbl,
                        layers,
                        shard.kv_share as u64,
                        src_p as u64,
                        dst_p as u64,
                        page_sz,
                    ) {
                        if let Some(pool) = self.paged_pool.as_mut() {
                            pool.abort_cow_plan(plan);
                        }
                        return Err(err);
                    }
                }
            }
        }
        if plan.table_dirty {
            if let Err(err) = self.upload_slot_page_table_slice(slot, &plan.provisional_table) {
                if let Some(pool) = self.paged_pool.as_mut() {
                    pool.abort_cow_plan(plan);
                }
                return Err(err);
            }
        }
        if let Some(pool) = self.paged_pool.as_mut() {
            pool.commit_cow_plan(plan);
        }
        Ok(())
    }

    fn truncate_slot_paged(&mut self, slot: usize, keep_tokens: usize) {
        if self.slot_layout != SlotLayout::SharedPaged {
            return;
        }
        let changed = self
            .paged_pool
            .as_mut()
            .is_some_and(|pool| pool.truncate_slot(slot, keep_tokens));
        if changed {
            // If upload fails, sticky `slot_table_dirty[slot]` remains true for retry before next GPU read.
            let _sync_ok = self.sync_slot_page_table(slot).is_ok();
        }
    }

    /// Toggle temporary full-context combined-single mode on `FixedSplit` layouts (Design §3.3 (B)):
    /// resets all slots and bumps every slot's `lineage` so `prefix_intact` never skips copies across
    /// split/combine transitions, and switches to dedicated `combined_kv`, `combined_kv_compact_table`,
    /// and Graph keys.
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
                if let (Some(ckv), Some(ctbl)) = (&shard.combined_kv, shard.combined_kv_compact_table) {
                    shard.kv = ckv.clone();
                    shard.kv_compact_table = ctbl;
                }
            }
        } else {
            for shard in &mut self.shards {
                shard.kv = shard.slot_kvs[0].clone();
                shard.kv_compact_table = shard.slot_compact_tables[0];
            }
        }
        self.combined_single = combined;
        self.lineage = next_lineage_id();
        if let Some(df) = self.dflash.as_mut() {
            df.set_combined_single(combined);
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

    pub fn gpu0_mut(&mut self) -> &mut Backend {
        &mut self.shards[0].gpu
    }

    /// Set the encoded image spans (`(start_pos, flat_rows)`) to splice into token embeddings during prefill.
    pub fn set_images(&mut self, spans: Vec<(usize, Arc<Vec<f32>>)>) {
        self.images = spans;
    }

    /// Attach a companion DFlash2 GGUF drafter onto the same GPU(s). Returns `(block_size, max_drafts)`.
    pub fn attach_dflash(&mut self, path: &Path) -> Result<(usize, usize)> {
        self.attach_dflash_with(path, None)
    }

    /// Whether every target projection uses a Q8-wide format (`Q8_0/Q4_K/Q5_K/Q6_K/IQ4_XS` with
    /// `cols % 256 == 0`) that supports bitwise-identical verify widths up to `MAX_VERIFY_ROWS = 16`.
    fn all_q8_wide_projections(&self) -> bool {
        let ok_mat = |kind: u32, cols: u64| matches!(kind, 8 | 12 | 13 | 14 | 23) && cols % 256 == 0;
        self.shards.iter().all(|s| {
            ok_mat(s.output.kind, s.output.cols)
                && s.layers.iter().all(|lw| {
                    ok_mat(lw.attn_q.kind, lw.attn_q.cols)
                        && ok_mat(lw.attn_k.kind, lw.attn_k.cols)
                        && ok_mat(lw.attn_v.kind, lw.attn_v.cols)
                        && ok_mat(lw.attn_gate.kind, lw.attn_gate.cols)
                        && ok_mat(lw.attn_output.kind, lw.attn_output.cols)
                        && match &lw.ffn {
                            LayerFfn::Resident { gate, up, down } => {
                                ok_mat(gate.kind, gate.cols)
                                    && ok_mat(up.kind, up.cols)
                                    && ok_mat(down.kind, down.cols)
                            }
                            LayerFfn::HostStaged {
                                gate_kind, gate_cols, up_kind, up_cols, down_kind, down_cols, ..
                            } => {
                                ok_mat(*gate_kind, *gate_cols)
                                    && ok_mat(*up_kind, *up_cols)
                                    && ok_mat(*down_kind, *down_cols)
                            }
                        }
                })
        })
    }

    fn reset_links_if_dirty(&mut self) -> Result<()> {
        if self.shards.len() < 2 {
            return Ok(());
        }
        if self.part_linked && self.part_dirty {
            self.shards[0].gpu.part_reset()?;
            self.part_dirty = false;
        }
        if self.linked && self.link_dirty {
            self.shards[0].gpu.link_reset()?;
            self.link_dirty = false;
        }
        Ok(())
    }

    fn check_links(&mut self, used_part: bool, used_link: bool) -> Result<()> {
        if self.shards.len() < 2 {
            return Ok(());
        }
        if used_part {
            for shard in &mut self.shards {
                if shard.gpu.part_failed()? {
                    self.part_dirty = true;
                    return Err(format!("Muse-Glimmer two-GPU {}", crate::arch::served::PART_LINK_VOID_SUFFIX));
                }
            }
        }
        if used_link {
            for shard in &mut self.shards {
                if shard.gpu.link_failed()? {
                    self.link_dirty = true;
                    return Err(format!("Muse-Glimmer two-GPU sum {}", crate::arch::served::PART_LINK_VOID_SUFFIX));
                }
            }
        }
        Ok(())
    }

    /// Attach a companion DFlash2 GGUF drafter with an optional explicit draft count override.
    pub fn attach_dflash_with(&mut self, path: &Path, emit_override: Option<usize>) -> Result<(usize, usize)> {
        let tap_cap = super::dflash::tap_cap_for_batch(self.settings.batch);
        let tensors = self.tensors;
        let width = self.hp.width;
        let lora_embedding = &self.lora_embedding;
        let drafter = DFlashDrafter::load(path, &self.hp, &mut self.shards, tap_cap, emit_override, |tok| {
            let mut row = decode_embeddings(tensors, width, &[tok])?;
            for emb in lora_embedding {
                emb.add_row(tok, &mut row);
            }
            Ok(row)
        })?;
        self.finish_attach_dflash(drafter)
    }

    /// Attach a verified pinned companion DFlash2 GGUF drafter opened via [`crate::pinned::Pinned::open`].
    pub fn attach_dflash_pinned_with(
        &mut self,
        pinned: &crate::pinned::Pinned,
        emit_override: Option<usize>,
    ) -> Result<(usize, usize)> {
        let tap_cap = super::dflash::tap_cap_for_batch(self.settings.batch);
        let tensors = self.tensors;
        let width = self.hp.width;
        let lora_embedding = &self.lora_embedding;
        let drafter = DFlashDrafter::load_pinned(pinned, &self.hp, &mut self.shards, tap_cap, emit_override, |tok| {
            let mut row = decode_embeddings(tensors, width, &[tok])?;
            for emb in lora_embedding {
                emb.add_row(tok, &mut row);
            }
            Ok(row)
        })?;
        self.finish_attach_dflash(drafter)
    }

    fn finish_attach_dflash(&mut self, mut drafter: DFlashDrafter) -> Result<(usize, usize)> {
        self.charge(ledger::DRAFTER);
        // Non-Q8-wide target models (e.g. Q3_K/IQ3) only keep bitwise greedy parity up to 6 verify rows (5 drafts).
        if !self.all_q8_wide_projections() && drafter.emit_drafts > 5 {
            drafter.emit_drafts = 5;
        }
        let bs = drafter.hp.block_size;
        let emit = drafter.emit_drafts;
        self.draft_accepted = vec![0; emit + 1];
        for shard in &mut self.shards {
            shard.gpu.muse_fast_vec1(false)?;
        }
        self.dflash = Some(drafter);
        Ok((bs, emit))
    }

    pub fn verify_rows(&self) -> usize {
        self.dflash.as_ref().map_or(1, |d| d.emit_drafts + 1)
    }

    pub fn has_dflash(&self) -> bool {
        self.dflash.is_some()
    }

    pub fn dflash_snapshot_shape(&self) -> Option<(usize, usize, usize, usize)> {
        self.dflash.as_ref().map(DFlashDrafter::snapshot_shape)
    }

    pub fn take_draft_stats(&mut self) -> Option<(usize, Vec<usize>, f64)> {
        self.dflash.as_ref()?;
        let rows = self.verify_rows();
        let calls = std::mem::take(&mut self.draft_calls);
        let accepted = std::mem::replace(&mut self.draft_accepted, vec![0; rows]);
        let seconds = std::mem::take(&mut self.draft_seconds);
        Some((calls, accepted, seconds * 1e3))
    }

    /// Propose up to `max_drafts` speculative tokens after `anchor` without advancing target state.
    pub fn draft(&mut self, anchor: u32, max_drafts: usize) -> Result<Vec<u32>> {
        let Some(df) = self.dflash.as_ref() else {
            return Ok(Vec::new());
        };
        let block_size = df.hp.block_size;
        let emit_drafts = max_drafts.min(df.emit_drafts);
        if emit_drafts == 0 || self.position + emit_drafts + 1 > self.active_context_limit() {
            return Ok(Vec::new());
        }
        let anchor_emb = self.decode_embeddings(&[anchor])?;
        self.reset_links_if_dirty()?;

        let t0 = Instant::now();
        let half = self.settings.half_gemm;
        let linked = self.linked;
        let part_linked = self.part_linked;
        let pos = self.position;
        let used_part = self.shards.len() > 1 && part_linked && block_size <= 16;
        let used_link = self.shards.len() > 1 && !used_part && linked && block_size <= 16;
        let drafted = {
            let df = self.dflash.as_mut().unwrap();
            df.flush_pending(&mut self.shards, linked, part_linked, half)?;
            df.draft(&mut self.shards, linked, part_linked, &self.hp, &anchor_emb, anchor, block_size, emit_drafts, pos, half)
        };
        // Link timeout flags (`part_links[0].state[2]` / `link.state`) are sticky, so verifying
        // once at the end of `verify()` catches any timeout from either `draft()` or `verify()`
        // without paying 8 blocking D2H hipMemcpy + 2 hipStreamSynchronize stalls per draft call.
        let drafted = match drafted {
            Ok(v) => v,
            Err(e) => {
                if used_part {
                    self.part_dirty = true;
                }
                if used_link {
                    self.link_dirty = true;
                }
                return Err(e);
            }
        };
        self.draft_calls += 1;
        self.draft_seconds += t0.elapsed().as_secs_f64();
        Ok(drafted)
    }

    /// Propose up to `max_drafts` speculative tokens drawn from DFlash2's calibrated sparse
    /// candidate distributions for exact Leviathan speculative sampling (`min(1, p/q)` + residual).
    pub fn draft_sampled(
        &mut self,
        anchor: u32,
        max_drafts: usize,
        sampling: &crate::sampling::Sampling,
        seed: u64,
    ) -> Result<(Vec<u32>, Vec<Vec<(u32, f64)>>)> {
        let Some(df) = self.dflash.as_ref() else {
            return Ok((Vec::new(), Vec::new()));
        };
        let block_size = df.hp.block_size;
        let emit_drafts = max_drafts.min(df.emit_drafts);
        if emit_drafts == 0 || self.position + emit_drafts + 1 > self.active_context_limit() {
            return Ok((Vec::new(), Vec::new()));
        }
        let anchor_emb = self.decode_embeddings(&[anchor])?;
        self.reset_links_if_dirty()?;

        let t0 = Instant::now();
        let half = self.settings.half_gemm;
        let linked = self.linked;
        let part_linked = self.part_linked;
        let pos = self.position;
        let used_part = self.shards.len() > 1 && part_linked && block_size <= 16;
        let used_link = self.shards.len() > 1 && !used_part && linked && block_size <= 16;
        let out = {
            let df = self.dflash.as_mut().unwrap();
            df.flush_pending(&mut self.shards, linked, part_linked, half)?;
            df.draft_with_sampling(
                &mut self.shards,
                linked,
                part_linked,
                &self.hp,
                &anchor_emb,
                anchor,
                block_size,
                emit_drafts,
                pos,
                half,
                Some((sampling, seed)),
            )
        };
        let out = match out {
            Ok(v) => v,
            Err(e) => {
                if used_part {
                    self.part_dirty = true;
                }
                if used_link {
                    self.link_dirty = true;
                }
                return Err(e);
            }
        };
        self.draft_calls += 1;
        self.draft_seconds += t0.elapsed().as_secs_f64();
        Ok(out)
    }

    /// Propose a deterministic best-first speculative draft tree rooted at `anchor` using DFlash2's
    /// single-pass hidden states + host bilinear `CandidateSelector` (zero extra GPU drafter passes).
    pub fn draft_tree(
        &mut self,
        anchor: u32,
        max_nodes: usize,
        max_depth: usize,
        temperature: f64,
    ) -> Result<Option<DraftTree>> {
        let Some(df) = self.dflash.as_ref() else {
            return Ok(None);
        };
        let block_size = df.hp.block_size;
        let emit_drafts = df.emit_drafts;
        let avail = self.active_context_limit().saturating_sub(self.position);
        let cap_nodes = max_nodes.min(emit_drafts + 1).min(MAX_VERIFY_ROWS).min(avail);
        let cap_depth = max_depth.min(emit_drafts);
        if cap_nodes < 2 || cap_depth == 0 {
            return Ok(None);
        }
        let anchor_emb = self.decode_embeddings(&[anchor])?;
        self.reset_links_if_dirty()?;

        let t0 = Instant::now();
        let half = self.settings.half_gemm;
        let linked = self.linked;
        let part_linked = self.part_linked;
        let pos = self.position;
        let used_part = self.shards.len() > 1 && part_linked && block_size <= 16;
        let used_link = self.shards.len() > 1 && !used_part && linked && block_size <= 16;
        let tree = {
            let df = self.dflash.as_mut().unwrap();
            df.flush_pending(&mut self.shards, linked, part_linked, half)?;
            df.draft_tree(
                &mut self.shards,
                linked,
                part_linked,
                &self.hp,
                &anchor_emb,
                anchor,
                block_size,
                emit_drafts,
                cap_nodes,
                cap_depth,
                pos,
                half,
                temperature,
            )
        };
        let tree = match tree {
            Ok(v) => v,
            Err(e) => {
                if used_part {
                    self.part_dirty = true;
                }
                if used_link {
                    self.link_dirty = true;
                }
                return Err(e);
            }
        };
        self.draft_calls += 1;
        self.draft_seconds += t0.elapsed().as_secs_f64();
        Ok((tree.tokens.len() >= 2).then_some(tree))
    }

    /// Batched multi-slot DFlash2 speculative tree drafting for E2 continuous slot batching (S2-3).
    /// Flushes any deferred prefill taps on participating slots, shares all 5-layer DFlash2 GEMM
    /// weight reads + TP all-reduces + one shared `lm_head` + one D2H sync across slots, and
    /// includes 1x inline `PartLink` void retry.
    pub fn draft_trees_batch(
        &mut self,
        requests: &[crate::arch::served::BatchDraftSlot],
    ) -> Result<Option<Vec<Option<DraftTree>>>> {
        let Some(df) = self.dflash.as_ref() else {
            return Ok(None);
        };
        if requests.is_empty() {
            return Ok(Some(Vec::new()));
        }
        let emit_drafts = df.emit_drafts;
        let block_size = df.hp.block_size;
        let half = self.settings.half_gemm;
        let linked = self.linked;
        let part_linked = self.part_linked;

        // Reset dirty TP links before flushing deferred taps, and always restore `active_slot`.
        self.reset_links_if_dirty()?;
        self.flush_active_pending()?;
        let saved_active = self.active_slot;
        for req in requests {
            if req.slot >= self.total_slots {
                if let Some(df) = self.dflash.as_mut() {
                    df.select_slot(saved_active);
                }
                return Err(format!(
                    "Muse-Glimmer draft_trees_batch slot {} out of range (total {})",
                    req.slot, self.total_slots
                ));
            }
            if let Some(df) = self.dflash.as_mut() {
                df.select_slot(req.slot);
                if let Err(err) = df.flush_pending(&mut self.shards, linked, part_linked, half) {
                    df.select_slot(saved_active);
                    self.part_dirty = true;
                    self.link_dirty = true;
                    return Err(err);
                }
            }
        }
        if let Some(df) = self.dflash.as_mut() {
            df.select_slot(saved_active);
        }

        // Decode anchor embeddings per slot; isolate per-slot embedding errors so peers stay intact.
        let mut embs: Vec<Vec<f32>> = Vec::with_capacity(requests.len());
        let mut positions: Vec<usize> = Vec::with_capacity(requests.len());
        let mut cap_nodes_list: Vec<usize> = Vec::with_capacity(requests.len());
        let mut cap_depth_list: Vec<usize> = Vec::with_capacity(requests.len());
        for req in requests {
            let pos = self.slot_position(req.slot);
            let avail = self.slot_rows.saturating_sub(pos);
            let mut cap_nodes = req.max_nodes.min(emit_drafts + 1).min(MAX_VERIFY_ROWS).min(avail);
            let mut cap_depth = req.max_depth.min(emit_drafts);
            let emb = if cap_nodes >= 2 && cap_depth >= 1 {
                match self.decode_embeddings_for_slot(req.slot, &[req.anchor], pos) {
                    Ok(v) => v,
                    Err(_) => {
                        cap_nodes = 0;
                        cap_depth = 0;
                        Vec::new()
                    }
                }
            } else {
                Vec::new()
            };
            embs.push(emb);
            positions.push(pos);
            cap_nodes_list.push(cap_nodes);
            cap_depth_list.push(cap_depth);
        }

        let df_reqs: Vec<super::dflash::DFlashBatchDraftReq<'_>> = requests
            .iter()
            .enumerate()
            .map(|(i, req)| super::dflash::DFlashBatchDraftReq {
                slot: req.slot,
                embeddings: &embs[i],
                anchor: req.anchor,
                max_nodes: cap_nodes_list[i],
                max_depth: cap_depth_list[i],
                start_pos: positions[i],
                temperature: req.temperature,
            })
            .collect();

        let used_part = self.shards.len() > 1 && part_linked && block_size <= 16;
        let used_link = self.shards.len() > 1 && !used_part && linked && block_size <= 16;
        let t0 = Instant::now();
        for attempt in 0..2 {
            self.reset_links_if_dirty()?;
            let res = {
                let df = self.dflash.as_mut().unwrap();
                df.draft_trees_batch(
                    &mut self.shards,
                    linked,
                    part_linked,
                    self.part_link_rows,
                    &self.hp,
                    &df_reqs,
                    half,
                )
            };
            if let Some(df) = self.dflash.as_mut() {
                df.select_slot(saved_active);
            }
            match res {
                Ok(trees) => {
                    if used_part {
                        let mut part_failed = false;
                        for shard in &mut self.shards {
                            if shard.gpu.part_failed()? {
                                part_failed = true;
                            }
                        }
                        if part_failed {
                            self.part_dirty = true;
                            if attempt == 0 {
                                continue;
                            }
                            return Err(format!(
                                "Muse-Glimmer DFlash2 batch draft {}",
                                crate::arch::served::PART_LINK_VOID_SUFFIX
                            ));
                        }
                    }
                    if let Err(err) = self.check_links(false, used_link) {
                        if attempt == 0 && err.ends_with(crate::arch::served::PART_LINK_VOID_SUFFIX) {
                            continue;
                        }
                        return Err(err);
                    }
                    let active_runs = cap_nodes_list
                        .iter()
                        .zip(&cap_depth_list)
                        .filter(|&(&cn, &cd)| cn >= 2 && cd >= 1)
                        .count();
                    self.draft_calls += active_runs;
                    self.draft_seconds += t0.elapsed().as_secs_f64();
                    return Ok(Some(trees));
                }
                Err(e) => {
                    if used_part {
                        self.part_dirty = true;
                    }
                    if used_link {
                        self.link_dirty = true;
                    }
                    return Err(e);
                }
            }
        }
        Err("Muse-Glimmer DFlash2 batch draft retry exhausted".into())
    }

    /// Rewind after `forward_verify`, keeping the first `keep` tokens and ingesting their target taps into DFlash2.
    pub fn rewind_verify(&mut self, keep: usize) -> Result<()> {
        let base = self.last_verify_base.take().ok_or("no Muse-Glimmer verify to rewind")?;
        self.last_verify_tree = None;
        if keep == 0 || keep > self.last_verify_len {
            return Err(format!("Muse-Glimmer rewind keep {keep} out of 1..={}", self.last_verify_len));
        }
        self.position = base + keep;
        self.history.truncate(self.position);
        self.truncate_slot_paged(self.active_slot, self.position);
        let accepted = keep - 1;
        if let Some(slot) = self.draft_accepted.get_mut(accepted) {
            *slot += 1;
        }
        if let Some(df) = self.dflash.as_mut() {
            if let Err(err) = df.ingest(&mut self.shards, self.linked, self.part_linked, base, keep, self.settings.half_gemm) {
                self.part_dirty = true;
                self.link_dirty = true;
                return Err(err);
            }
        }
        Ok(())
    }

    /// Compact KV caches and DFlash2 target taps along the winning tree node path `path`
    /// (`0 == path[0] < path[1] < ... < last_verify_len`) and ingest their target taps into DFlash2.
    pub fn rewind_verify_tree(&mut self, path: &[usize]) -> Result<()> {
        let base = self.last_verify_base.take().ok_or("no Muse-Glimmer tree verify to rewind")?;
        let tree_tokens = self.last_verify_tree.take().ok_or("no Muse-Glimmer tree tokens to rewind")?;
        let keep = path.len();
        if keep == 0 || keep > self.last_verify_len || path[0] != 0 {
            return Err(format!("Muse-Glimmer invalid tree rewind path {:?}", path));
        }
        for w in path.windows(2) {
            if w[1] <= w[0] || w[1] >= self.last_verify_len {
                return Err(format!("Muse-Glimmer non-monotonic tree rewind path {:?}", path));
            }
        }
        let non_contiguous = path.iter().enumerate().any(|(m, &p)| m != p);
        if non_contiguous {
            // CoW guard before writing compacted rows into `base..base+keep`.
            self.ensure_paged_write(self.active_slot, base, base + keep)?;
            let path_u32: Vec<u32> = path.iter().map(|&p| p as u32).collect();
            let layers = self.hp.layers as u64;
            for shard in &mut self.shards {
                shard.gpu.muse_kv_compact_batch(
                    &shard.kv_compact_table,
                    layers,
                    shard.kv_share as u64,
                    base as u64,
                    &path_u32,
                )?;
            }
            if let Some(df) = self.dflash.as_mut() {
                df.compact_tap(&mut self.shards, path)?;
            }
        }
        self.position = base + keep;
        self.history.truncate(base);
        for &node_idx in path {
            self.history.push(tree_tokens[node_idx]);
        }
        self.truncate_slot_paged(self.active_slot, self.position);
        let accepted = keep - 1;
        if let Some(slot) = self.draft_accepted.get_mut(accepted) {
            *slot += 1;
        }
        if let Some(df) = self.dflash.as_mut() {
            if let Err(err) = df.ingest(&mut self.shards, self.linked, self.part_linked, base, keep, self.settings.half_gemm) {
                self.part_dirty = true;
                self.link_dirty = true;
                return Err(err);
            }
        }
        Ok(())
    }

    pub fn reset(&mut self) {
        self.lineage = next_lineage_id();
        self.swa_valid_from = 0;
        self.position = 0;
        self.history.clear();
        self.images.clear();
        self.last_verify_base = None;
        self.last_verify_len = 0;
        self.last_verify_tree = None;
        if self.slot_layout == SlotLayout::SharedPaged {
            // NEVER zero the shared physical Full-KV pool; release only `active_slot`'s pages
            // while preserving active admission reservation across cold-start `resume()` resets!
            let active = self.active_slot;
            if let Some(pool) = self.paged_pool.as_mut() {
                pool.clear_slot_pages(active);
            }
            // If upload fails, sticky `slot_table_dirty[active]` stays true for retry before next GPU read.
            let _sync_ok = self.sync_slot_page_table(active).is_ok();
            for shard in &mut self.shards {
                for kv in &shard.kv {
                    if kv.is_ring {
                        let _ = shard.gpu.zero(&kv.k);
                        let _ = shard.gpu.zero(&kv.v);
                    }
                }
            }
        } else {
            for shard in &mut self.shards {
                for kv in &shard.kv {
                    let _ = shard.gpu.zero(&kv.k);
                    let _ = shard.gpu.zero(&kv.v);
                }
            }
        }
        if let Some(df) = self.dflash.as_mut() {
            df.reset_slot(self.active_slot, 0);
        }
    }

    /// Decode token embeddings (`token_embd.weight`) on host and return `[tokens.len(), width]`.
    pub fn decode_embeddings(&self, tokens: &[u32]) -> Result<Vec<f32>> {
        let (mut out, _) = crate::arch::common::decode_embeddings_with_images(self.tensors, self.hp.width, &[], tokens, 0)?;
        if !self.lora_embedding.is_empty() {
            let w = self.hp.width;
            for (i, &tok) in tokens.iter().enumerate() {
                let row = &mut out[i * w..(i + 1) * w];
                for emb in &self.lora_embedding {
                    emb.add_row(tok, row);
                }
            }
        }
        Ok(out)
    }

    /// Decode token embeddings starting at sequence position `pos0`, splicing any encoded image
    /// span rows at their matching sequence positions (without indexing `token_embd` by synthetic image IDs).
    fn decode_embeddings_at(&self, tokens: &[u32], pos0: usize) -> Result<Vec<f32>> {
        if self.images.is_empty() {
            return self.decode_embeddings(tokens);
        }
        let (mut out, _) = crate::arch::common::decode_embeddings_with_images(
            self.tensors,
            self.hp.width,
            &self.images,
            tokens,
            pos0,
        )?;
        if !self.lora_embedding.is_empty() {
            let w = self.hp.width;
            for (i, &tok) in tokens.iter().enumerate() {
                let pos = pos0 + i;
                if self.images.iter().any(|(start, rows)| pos >= *start && pos < start + rows.len() / w) {
                    continue;
                }
                let row = &mut out[i * w..(i + 1) * w];
                for emb in &self.lora_embedding {
                    emb.add_row(tok, row);
                }
            }
        }
        Ok(out)
    }

    /// Decode token embeddings for explicit S1 `slot` starting at `pos0`, using that slot's own
    /// image spans (P1-10).
    fn decode_embeddings_for_slot(&self, slot: usize, tokens: &[u32], pos0: usize) -> Result<Vec<f32>> {
        let imgs: &[(usize, Arc<Vec<f32>>)] = if slot == self.active_slot {
            &self.images
        } else {
            self.slots.get(slot).map_or(&[], |s| s.images.as_slice())
        };
        if imgs.is_empty() {
            return self.decode_embeddings(tokens);
        }
        let (mut out, _) = crate::arch::common::decode_embeddings_with_images(
            self.tensors,
            self.hp.width,
            imgs,
            tokens,
            pos0,
        )?;
        if !self.lora_embedding.is_empty() {
            let w = self.hp.width;
            for (i, &tok) in tokens.iter().enumerate() {
                let pos = pos0 + i;
                if imgs.iter().any(|(start, rows)| pos >= *start && pos < start + rows.len() / w) {
                    continue;
                }
                let row = &mut out[i * w..(i + 1) * w];
                for emb in &self.lora_embedding {
                    emb.add_row(tok, row);
                }
            }
        }
        Ok(out)
    }

    /// Whether this Muse-Glimmer engine supports E2 continuous slot batching right now.
    pub fn supports_e2_batch(&self) -> bool {
        e2_batch_enabled()
            && self.total_slots >= 2
            && !self.combined_single
            && self.settings.host_ffn_layers == 0
    }

    /// Maximum total rows across all slots in one E2 batched pass (decoupled from `verify_rows()` so
    /// plain / LoRA / small-draft configs still batch cleanly, and Q8-wide uses full 16 rows, P0-2 / P1-4).
    pub fn e2_max_total_rows(&self) -> usize {
        if self.all_q8_wide_projections() {
            MAX_VERIFY_ROWS
        } else {
            6usize.max(self.total_slots).min(MAX_VERIFY_ROWS)
        }
    }

    /// Sequence position of explicit S1 `slot` without switching GPU state.
    pub fn slot_position(&self, slot: usize) -> usize {
        if slot == self.active_slot {
            self.position
        } else {
            self.slots.get(slot).map_or(0, |s| s.position)
        }
    }

    /// Flush any deferred DFlash2 prefill tap on the currently active slot before E2 overwrites `df.tap` (P1-2).
    pub fn flush_active_pending(&mut self) -> Result<()> {
        if let Some(df) = self.dflash.as_mut() {
            if let Err(err) = df.flush_pending(&mut self.shards, self.linked, self.part_linked, self.settings.half_gemm) {
                df.reset(self.position);
                if self.shards.len() > 1 {
                    self.part_dirty = true;
                    self.link_dirty = true;
                }
                return Err(format!("Straydog engine lost: Muse-Glimmer flush_pending failed: {err}"));
            }
        }
        Ok(())
    }

    /// Restore DFlash2's `active_slot` cursor to match `Engine.active_slot` after an E2 commit wave (P0-3).
    pub fn sync_dflash_slot(&mut self) {
        if let Some(df) = self.dflash.as_mut() {
            df.select_slot(self.active_slot);
        }
    }

    /// Execute one E2 continuous-batch forward pass sharing all 52-layer GEMMs and `lm_head` across
    /// `inputs.len() >= 2` slots while running per-slot KV append and GQA attention on each slot's
    /// own `slot_kvs[slot]` slice. Includes 1x inline `PartLink` void-pass retry before any slot
    /// state is committed (P1-5).
    pub fn forward_batch(&mut self, inputs: &[BatchSlotInput<'_>]) -> Result<Vec<BatchSlotOutput>> {
        if !self.supports_e2_batch() {
            return Err("Muse-Glimmer E2 batching is not enabled for this placement".into());
        }
        if inputs.len() < 2 {
            return Err(format!("Muse-Glimmer forward_batch expects >= 2 slots, got {}", inputs.len()));
        }
        let max_rows = self.e2_max_total_rows();
        let mut total_rows = 0usize;
        let mut seen_mask = 0u32;
        let mut specs: Vec<(usize, usize, usize, usize, bool)> = Vec::with_capacity(inputs.len());
        for inp in inputs {
            if inp.slot >= self.total_slots || inp.slot >= 32 {
                return Err(format!("Muse-Glimmer batch slot {} out of range (total {})", inp.slot, self.total_slots));
            }
            if (seen_mask & (1u32 << inp.slot)) != 0 {
                return Err(format!("duplicate slot {} in Muse-Glimmer forward_batch", inp.slot));
            }
            seen_mask |= 1u32 << inp.slot;
            let r = inp.tokens.len();
            if r == 0 || (inp.tree.is_none() && r > 1) {
                return Err(format!("Muse-Glimmer batch slot {} invalid rows={} (tree={})", inp.slot, r, inp.tree.is_some()));
            }
            let pos0 = self.slot_position(inp.slot);
            // Enforce FixedSplit/IndependentFull KV bounds strictly (P1-10).
            if pos0 + r > self.slot_rows {
                return Err(format!(
                    "Muse-Glimmer batch slot {} context overflow: {} + {} > slot_rows {}",
                    inp.slot, pos0, r, self.slot_rows
                ));
            }
            if let Some((depths, ancestors)) = inp.tree {
                if depths.len() != r || ancestors.len() < r * 16 {
                    return Err(format!("Muse-Glimmer batch slot {} invalid tree metadata", inp.slot));
                }
            }
            specs.push((inp.slot, total_rows, r, pos0, inp.tree.is_some()));
            total_rows += r;
        }
        if total_rows == 0 || total_rows > max_rows {
            return Err(format!("Muse-Glimmer forward_batch total rows {total_rows} exceeds limit {max_rows}"));
        }

        // Ensure SharedPaged Full-KV pages are mapped and privately writable for every slot in the batch.
        if self.slot_layout == SlotLayout::SharedPaged {
            for &(slot, _, r, pos0, _) in &specs {
                if let Err(err) = self.ensure_paged_write(slot, pos0, pos0 + r) {
                    for &(prev_slot, _, _, prev_pos0, _) in &specs {
                        self.truncate_slot_paged(prev_slot, prev_pos0);
                    }
                    return Err(err);
                }
            }
        }

        // Flush any deferred prefill tap before `muse_tap_copy` writes into `df.tap` (P1-2).
        self.flush_active_pending()?;
        self.last_verify_base = None;
        self.last_verify_len = 0;
        self.last_verify_tree = None;

        // Decode per-slot embeddings (respecting each slot's own images and pos0, P1-10) and pack step_meta.
        let mut decoded = Vec::with_capacity(total_rows * self.hp.width);
        let mut has_any_tree = false;
        self.step_meta_host.fill(0);
        for (inp, &(slot, row_off, r, pos0, _is_tree)) in inputs.iter().zip(&specs) {
            let emb = self.decode_embeddings_for_slot(slot, inp.tokens, pos0)?;
            decoded.extend_from_slice(&emb);
            for j in 0..r {
                self.step_meta_host[STEP_POS_WORDS + row_off + j] = (pos0 + j) as i32 as u32;
            }
            if let Some((depths, ancestors)) = inp.tree {
                has_any_tree = true;
                for j in 0..r {
                    self.step_meta_host[STEP_ROPE_WORDS + row_off + j] = (pos0 + depths[j] as usize) as i32 as u32;
                }
                let anc_words = r * 4; // 16 bytes per row = 4 u32 words
                for w_idx in 0..anc_words {
                    let base = w_idx * 4;
                    let b0 = *ancestors.get(base).unwrap_or(&0);
                    let b1 = *ancestors.get(base + 1).unwrap_or(&0);
                    let b2 = *ancestors.get(base + 2).unwrap_or(&0);
                    let b3 = *ancestors.get(base + 3).unwrap_or(&0);
                    self.step_meta_host[STEP_ANC_WORDS + row_off * 4 + w_idx] = u32::from_ne_bytes([b0, b1, b2, b3]);
                }
            } else {
                for j in 0..r {
                    self.step_meta_host[STEP_ROPE_WORDS + row_off + j] = (pos0 + j) as i32 as u32;
                }
            }
        }
        let meta_words = if has_any_tree {
            STEP_ANC_WORDS + total_rows * 4
        } else {
            STEP_ROPE_WORDS + total_rows
        };
        let max_slot_rows = specs.iter().map(|&(_, _, r, _, _)| r).max().unwrap_or(1);
        let use_slot_descs = self.settings.half_gemm
            && specs.len() <= MAX_VERIFY_ROWS
            && self
                .shards
                .first()
                .is_some_and(|s| s.kv_share > 0 && s.q_share / s.kv_share == 16 && self.hp.head_dim == 128)
            && self.shards.iter().all(|s| s.gpu.muse_supports_batched_attn());
        let per_shard_descs: Vec<Vec<straydog_gpu::ffi::sd_muse_slot_attn_desc>> = if use_slot_descs {
            let num_slots = specs.len();
            self.shards
                .iter()
                .map(|shard| {
                    let mut v = Vec::with_capacity(self.hp.layers * num_slots);
                    for l in 0..self.hp.layers {
                        for &(slot, row_off, r, _, is_tree) in &specs {
                            let kv = &shard.slot_kvs[slot][l];
                            let hb = if kv.kv_q8 { 144u32 } else { 256u32 };
                            let flags = u32::from(kv.is_ring)
                                | (u32::from(is_tree) << 1)
                                | (u32::from(kv.kv_q8) << 2);
                            let (pt_ptr, pt_len, psize) = if self.slot_layout == SlotLayout::SharedPaged && !kv.is_ring {
                                (
                                    shard.slot_page_tables[slot].base() as *const i32,
                                    shard.page_table_len as u32,
                                    super::paged_kv::MUSE_KV_PAGE_SIZE as u32,
                                )
                            } else {
                                (std::ptr::null(), 0u32, 0u32)
                            };
                            v.push(straydog_gpu::ffi::sd_muse_slot_attn_desc {
                                k_cache: kv.k.base(),
                                v_cache: kv.v.base(),
                                page_table: pt_ptr,
                                cache_rows: kv.rows as u64,
                                k_head_bytes: hb,
                                v_head_bytes: hb,
                                row_off: row_off as u32,
                                rows: r as u32,
                                flags,
                                page_size: psize,
                                page_table_len: pt_len,
                                reserved: 0,
                            });
                        }
                    }
                    v
                })
                .collect()
        } else {
            Vec::new()
        };

        // Collect Top-K slices ONLY for slots that requested Top-K; slots requesting full logits
        // (e.g. constrained decoding) read only their own slice without disabling Top-K for peers (P1-7).
        let mut topk_slices: Vec<crate::arch::common::BatchTopkSlice> = Vec::with_capacity(inputs.len());
        let mut topk_slot_indices: Vec<usize> = Vec::with_capacity(inputs.len());
        for (idx, (inp, &(_, row_off, r, _, _))) in inputs.iter().zip(&specs).enumerate() {
            if let Some((k, temp)) = inp.top_k {
                topk_slices.push(crate::arch::common::BatchTopkSlice {
                    row_off,
                    rows: r,
                    top_k: k,
                    temperature: temp,
                });
                topk_slot_indices.push(idx);
            }
        }

        // Run shared forward + readback with 1x inline PartLink void retry before committing any slot (P1-5).
        for attempt in 0..2 {
            self.reset_links_if_dirty()?;
            for (si, shard) in self.shards.iter_mut().enumerate() {
                shard.gpu.write_buffer(&shard.work.embed_in, 0, &decoded)?;
                shard.gpu.write_buffer(&shard.work.step_meta, 0, &self.step_meta_host[..meta_words])?;
                if use_slot_descs {
                    shard.gpu.write_buffer(&shard.work.slot_descs, 0, &per_shard_descs[si])?;
                }
            }
            let multi = self.shards.len() > 1;
            let link_cap = MAX_VERIFY_ROWS * self.hp.width;
            let use_part = multi && self.part_linked && total_rows <= MAX_VERIFY_ROWS && total_rows * self.hp.width <= link_cap;
            self.last_used_part = use_part;
            self.last_used_link = multi && !use_part && self.linked && total_rows * self.hp.width <= link_cap;

            // With `use_slot_descs`, per-slot KV pointers and row ranges live in `work.slot_descs`,
            // so the captured graph is slot-ID independent (supports up to 16 slots with zero
            // combinatorial explosion)! Fallback per-slot path keeps the original <= 4 slot key.
            const MAX_E2_GRAPHS: usize = 16;
            let graph_key = if self.shards.len() == 1 || self.linked || self.part_linked {
                if use_slot_descs {
                    Some(
                        (1u64 << 63)
                            | (1u64 << 60)
                            | ((total_rows as u64) << 32)
                            | ((specs.len() as u64) << 16)
                            | ((max_slot_rows as u64) << 8)
                            | u64::from(has_any_tree),
                    )
                } else if specs.len() <= 4 {
                    let mut k = 1u64 << 63;
                    for (idx, &(slot, _, r, _, is_tree)) in specs.iter().enumerate() {
                        let entry = ((slot as u64 & 0x1F) << 6) | ((r as u64 & 0x1F) << 1) | u64::from(is_tree);
                        k |= entry << (idx * 11);
                    }
                    k |= (specs.len() as u64) << 44;
                    Some(k)
                } else {
                    None
                }
            } else {
                None
            };

            if let Some(key) = graph_key {
                let state = self.e2_graphs.get(&key).copied().unwrap_or(0);
                if state == u32::MAX {
                    let mut gpus: Vec<&mut Backend> = self.shards.iter_mut().map(|s| &mut s.gpu).collect();
                    let replayed = Backend::graph_run_all(&mut gpus, key)?;
                    if !replayed {
                        self.run_body_batched(&specs, total_rows, max_slot_rows, has_any_tree, use_slot_descs)?;
                        // Re-arm capture if backend cleared graphs (e.g. after weight repack).
                        self.e2_graphs.insert(key, 2);
                        self.e2_graphs_captured = self.e2_graphs_captured.saturating_sub(1);
                    }
                } else if state >= 2 && self.e2_graphs_captured < MAX_E2_GRAPHS {
                    let mut begun = 0usize;
                    let mut begin_err = None;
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
                            let _ = shard.gpu.graph_end(key, false);
                        }
                        return Err(err);
                    }
                    let recorded = self.run_body_batched(&specs, total_rows, max_slot_rows, has_any_tree, use_slot_descs);
                    let keep = recorded.is_ok();
                    for shard in &mut self.shards {
                        shard.gpu.graph_end(key, keep)?;
                    }
                    recorded?;
                    self.e2_graphs.insert(key, u32::MAX);
                    self.e2_graphs_captured += 1;
                    let mut gpus: Vec<&mut Backend> = self.shards.iter_mut().map(|s| &mut s.gpu).collect();
                    if !Backend::graph_run_all(&mut gpus, key)? {
                        return Err("recorded Muse-Glimmer E2 graph went missing".into());
                    }
                } else {
                    self.run_body_batched(&specs, total_rows, max_slot_rows, has_any_tree, use_slot_descs)?;
                    if self.e2_graphs.len() < 128 || self.e2_graphs.contains_key(&key) {
                        self.e2_graphs.insert(key, state.saturating_add(1));
                    }
                }
            } else {
                self.run_body_batched(&specs, total_rows, max_slot_rows, has_any_tree, use_slot_descs)?;
            }

            self.logits_need_softcap = (self.hp.logit_scale - 1.0).abs() > 1e-7 || self.hp.final_logit_softcap > 0.0;
            self.logits_softcap_rows = total_rows;

            let check_part = self.shards.len() >= 2 && self.last_used_part;
            let mut topk_results: Vec<Option<crate::arch::common::BatchTopkResult>> = (0..inputs.len()).map(|_| None).collect();
            if !topk_slices.is_empty() {
                if self.logits_need_softcap && self.hp.logit_scale <= 0.0 {
                    self.ensure_logits_softcapped()?;
                }
                let softcap = self.logits_need_softcap.then_some(crate::arch::common::LogitSoftcap {
                    scale: self.hp.logit_scale,
                    softcap: self.hp.final_logit_softcap,
                });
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
                let (batch_res, part_failed) =
                    crate::arch::common::read_sharded_topk_batch(&mut views, &topk_slices, check_part, softcap)?;
                if part_failed {
                    self.part_dirty = true;
                    if attempt == 0 {
                        continue;
                    }
                    return Err(format!("Muse-Glimmer two-GPU {}", crate::arch::served::PART_LINK_VOID_SUFFIX));
                }
                if let Err(err) = self.check_links(false, self.last_used_link) {
                    if attempt == 0 && err.ends_with(crate::arch::served::PART_LINK_VOID_SUFFIX) {
                        continue;
                    }
                    return Err(err);
                }
                for (slot_idx, res) in topk_slot_indices.iter().copied().zip(batch_res) {
                    topk_results[slot_idx] = Some(res);
                }
            } else {
                // No slot requested Top-K: verify PartLink/Link status before reading full logits.
                if check_part {
                    let mut part_failed = false;
                    for shard in &mut self.shards {
                        if shard.gpu.part_failed()? {
                            part_failed = true;
                        }
                    }
                    if part_failed {
                        self.part_dirty = true;
                        if attempt == 0 {
                            continue;
                        }
                        return Err(format!("Muse-Glimmer two-GPU {}", crate::arch::served::PART_LINK_VOID_SUFFIX));
                    }
                }
                if let Err(err) = self.check_links(false, self.last_used_link) {
                    if attempt == 0 && err.ends_with(crate::arch::served::PART_LINK_VOID_SUFFIX) {
                        continue;
                    }
                    return Err(err);
                }
            }

            let mut outputs = Vec::with_capacity(specs.len());
            for (idx, &(slot, row_off, rows, pos0, _)) in specs.iter().enumerate() {
                let read = if let Some(res) = topk_results[idx].take() {
                    BatchSlotRead::TopK {
                        rows: res.rows,
                        totals: res.totals,
                    }
                } else {
                    BatchSlotRead::FullLogits(self.read_batch_logits_slice(row_off, rows)?)
                };
                outputs.push(BatchSlotOutput {
                    slot,
                    row_off,
                    rows,
                    pos0,
                    read,
                });
            }
            return Ok(outputs);
        }
        Err("Muse-Glimmer forward_batch retry exhausted".into())
    }

    /// Read full `[rows * vocab]` logits for one slot's slice `[row_off .. row_off + rows]`
    /// from the last `forward_batch` pass (e.g. penalty fallback). Always applies softcap across
    /// ALL `N` rows first and never writes `part_status` into `work.logits` (P0-4).
    pub fn read_batch_logits_slice(&mut self, row_off: usize, rows: usize) -> Result<Vec<f32>> {
        if rows == 0 || row_off + rows > self.logits_softcap_rows {
            return Err(format!(
                "Muse-Glimmer read_batch_logits_slice out of bounds: {row_off} + {rows} > {}",
                self.logits_softcap_rows
            ));
        }
        self.ensure_logits_softcapped()?;
        let vocab = self.hp.vocabulary;
        let mut out = vec![0.0f32; rows * vocab];
        for shard in &mut self.shards {
            let len = rows * shard.vocab_rows;
            let elem_off = row_off * shard.vocab_rows;
            let dst = &mut shard.logits_host[..len];
            shard.gpu.read_buffer(&shard.work.logits, elem_off, dst)?;
            for r in 0..rows {
                let src = &dst[r * shard.vocab_rows..(r + 1) * shard.vocab_rows];
                let off = r * vocab + shard.vocab_first;
                out[off..off + shard.vocab_rows].copy_from_slice(src);
            }
        }
        Ok(out)
    }

    /// Commit one slot's accepted tokens after [`Engine::forward_batch`]: compacts KV and DFlash2
    /// target tap within this slot's disjoint sub-slice (`row_off .. row_off + rows_fed`), ingests
    /// into this slot's DFlash2 ring (`ingest_at`), and updates `position`, `history`, and
    /// `swa_valid_from` directly on `slot` (P0-1, P0-2, P0-3).
    #[allow(clippy::too_many_arguments)]
    pub fn commit_batch_slot(
        &mut self,
        slot: usize,
        row_off: usize,
        rows_fed: usize,
        pos0: usize,
        path: &[usize],
        accepted_tokens: &[u32],
    ) -> Result<()> {
        let keep = path.len();
        if keep == 0 || keep > rows_fed || path[0] != 0 || accepted_tokens.len() != keep {
            return Err(format!("Muse-Glimmer invalid batch commit for slot {slot}: keep={keep}, rows_fed={rows_fed}"));
        }
        for w in path.windows(2) {
            if w[1] <= w[0] || w[1] >= rows_fed {
                return Err(format!("Muse-Glimmer non-monotonic batch path {:?} for slot {slot}", path));
            }
        }
        let non_contiguous = path.iter().enumerate().any(|(m, &p)| m != p);
        if non_contiguous {
            // CoW guard before writing compacted rows into `pos0..pos0+keep`.
            self.ensure_paged_write(slot, pos0, pos0 + keep)?;
            let path_u32: Vec<u32> = path.iter().map(|&p| p as u32).collect();
            let layers = self.hp.layers as u64;
            for shard in &mut self.shards {
                let tbl = shard
                    .slot_compact_tables
                    .get(slot)
                    .copied()
                    .unwrap_or(shard.kv_compact_table);
                shard.gpu.muse_kv_compact_batch(
                    &tbl,
                    layers,
                    shard.kv_share as u64,
                    pos0 as u64,
                    &path_u32,
                )?;
            }
            if let Some(df) = self.dflash.as_mut() {
                df.compact_tap_at(&mut self.shards, row_off, rows_fed, path)?;
            }
        }
        let new_pos = pos0 + keep;
        self.truncate_slot_paged(slot, new_pos);
        let swa_ring = self.hp.sliding_window + self.settings.batch;
        let min_valid = (pos0 + rows_fed).saturating_sub(swa_ring);
        if slot == self.active_slot {
            self.position = new_pos;
            self.history.truncate(pos0);
            self.history.extend_from_slice(accepted_tokens);
            self.swa_valid_from = self.swa_valid_from.max(min_valid);
        } else if let Some(st) = self.slots.get_mut(slot) {
            st.position = new_pos;
            st.history.truncate(pos0);
            st.history.extend_from_slice(accepted_tokens);
            st.swa_valid_from = st.swa_valid_from.max(min_valid);
        }
        if rows_fed > 1 {
            let accepted = keep - 1;
            if let Some(bucket) = self.draft_accepted.get_mut(accepted) {
                *bucket += 1;
            }
        }
        if let Some(df) = self.dflash.as_mut() {
            df.select_slot(slot);
            if df.ingest_at(&mut self.shards, self.linked, self.part_linked, row_off, pos0, keep, self.settings.half_gemm).is_err() {
                // Target KV & position are already committed; match `commit_batch_slots` by
                // resetting only the drafter state rather than failing the committed target slot.
                df.reset_slot(slot, 0);
                self.part_dirty = true;
                self.link_dirty = true;
            }
        }
        Ok(())
    }

    /// Commit 2+ E2 slots together with per-slot error isolation (S2-4): validates each slot
    /// independently, compacts per-slot non-contiguous KV caches, packs all valid accepted target
    /// taps into `df.tap[0..total_keep]` in one launch, and runs ONE batched DFlash2 `fc` + 5-layer
    /// K/V GEMM ingest across valid slots.
    pub fn commit_batch_slots(&mut self, items: &[crate::arch::served::BatchCommitSlot<'_>]) -> Vec<Result<()>> {
        if items.is_empty() {
            return Vec::new();
        }
        if items.len() == 1 {
            let it = &items[0];
            return vec![self.commit_batch_slot(it.slot, it.row_off, it.rows_fed, it.pos0, it.path, it.accepted_tokens)];
        }
        // Validate every item individually (slot range, duplicates, monotonic path, slice ordering).
        let mut results: Vec<Result<()>> = (0..items.len()).map(|_| Ok(())).collect();
        let mut valid_indices: Vec<usize> = Vec::with_capacity(items.len());
        let mut seen_slots = 0u32;
        let mut prev_end = 0usize;
        let mut total_keep = 0usize;
        for (idx, it) in items.iter().enumerate() {
            let keep = it.path.len();
            if it.slot >= self.total_slots || it.slot >= 32 {
                results[idx] = Err(format!(
                    "Muse-Glimmer batch commit slot {} out of range (total {})",
                    it.slot, self.total_slots
                ));
                continue;
            }
            if (seen_slots & (1u32 << it.slot)) != 0 {
                results[idx] = Err(format!("duplicate slot {} in Muse-Glimmer commit_batch_slots", it.slot));
                continue;
            }
            if keep == 0 || keep > it.rows_fed || it.path[0] != 0 || it.accepted_tokens.len() != keep {
                results[idx] = Err(format!(
                    "Muse-Glimmer invalid batch commit for slot {}: keep={keep}, rows_fed={}",
                    it.slot, it.rows_fed
                ));
                continue;
            }
            let mono_ok = it.path.windows(2).all(|w| w[1] > w[0] && w[1] < it.rows_fed);
            if !mono_ok {
                results[idx] = Err(format!(
                    "Muse-Glimmer non-monotonic batch path {:?} for slot {}",
                    it.path, it.slot
                ));
                continue;
            }
            if it.row_off < prev_end {
                results[idx] = Err(format!(
                    "Muse-Glimmer overlapping or unsorted batch commit slices: row_off={} < prev_end={prev_end}",
                    it.row_off
                ));
                continue;
            }
            seen_slots |= 1u32 << it.slot;
            prev_end = it.row_off + it.rows_fed;
            total_keep += keep;
            valid_indices.push(idx);
        }
        if valid_indices.is_empty() {
            return results;
        }
        if valid_indices.len() == 1 || total_keep > MAX_VERIFY_ROWS || prev_end > MAX_VERIFY_ROWS {
            for idx in valid_indices {
                let it = &items[idx];
                results[idx] =
                    self.commit_batch_slot(it.slot, it.row_off, it.rows_fed, it.pos0, it.path, it.accepted_tokens);
            }
            return results;
        }

        // 1. Per-slot KV compaction (isolated per slot) and CPU cursor/history update.
        let layers = self.hp.layers as u64;
        let swa_ring = self.hp.sliding_window + self.settings.batch;
        let mut global_path: Vec<usize> = Vec::with_capacity(total_keep);
        let mut df_entries: Vec<(usize, usize, usize)> = Vec::with_capacity(valid_indices.len());
        let mut committed_indices: Vec<usize> = Vec::with_capacity(valid_indices.len());
        for idx in valid_indices {
            let it = &items[idx];
            let keep = it.path.len();
            let non_contiguous = it.path.iter().enumerate().any(|(m, &p)| m != p);
            if non_contiguous {
                let mut compact_err = self.ensure_paged_write(it.slot, it.pos0, it.pos0 + keep).err();
                if compact_err.is_none() {
                    let path_u32: Vec<u32> = it.path.iter().map(|&p| p as u32).collect();
                    for shard in &mut self.shards {
                        let tbl = shard
                            .slot_compact_tables
                            .get(it.slot)
                            .copied()
                            .unwrap_or(shard.kv_compact_table);
                        if let Err(err) = shard.gpu.muse_kv_compact_batch(
                            &tbl,
                            layers,
                            shard.kv_share as u64,
                            it.pos0 as u64,
                            &path_u32,
                        ) {
                            compact_err = Some(err);
                            break;
                        }
                    }
                }
                if let Some(err) = compact_err {
                    results[idx] = Err(err);
                    continue;
                }
            }
            let new_pos = it.pos0 + keep;
            self.truncate_slot_paged(it.slot, new_pos);
            let min_valid = (it.pos0 + it.rows_fed).saturating_sub(swa_ring);
            if it.slot == self.active_slot {
                self.position = new_pos;
                self.history.truncate(it.pos0);
                self.history.extend_from_slice(it.accepted_tokens);
                self.swa_valid_from = self.swa_valid_from.max(min_valid);
            } else if let Some(st) = self.slots.get_mut(it.slot) {
                st.position = new_pos;
                st.history.truncate(it.pos0);
                st.history.extend_from_slice(it.accepted_tokens);
                st.swa_valid_from = st.swa_valid_from.max(min_valid);
            }
            if it.rows_fed > 1 {
                let accepted = keep - 1;
                if let Some(bucket) = self.draft_accepted.get_mut(accepted) {
                    *bucket += 1;
                }
            }
            for &p in it.path {
                global_path.push(it.row_off + p);
            }
            df_entries.push((it.slot, it.pos0, keep));
            committed_indices.push(idx);
        }

        // 2. ONE global tap compact + ONE batched DFlash2 `fc` + 5-layer K/V GEMM ingest.
        // Target KV is already committed; if the speculative drafter ingest fails, reset only the
        // drafter rings and mark TP links dirty without failing the healthy target slots.
        if !committed_indices.is_empty() {
            if let Some(df) = self.dflash.as_mut() {
                if let Err(err) = df
                    .compact_tap_global(&mut self.shards, prev_end, &global_path)
                    .and_then(|()| {
                        df.ingest_batch_slots(
                            &mut self.shards,
                            self.linked,
                            self.part_linked,
                            &df_entries,
                            self.settings.half_gemm,
                        )
                    })
                {
                    eprintln!("WARN Straydog Muse-Glimmer: resetting DFlash2 rings after batch ingest error ({err})");
                    for &idx in &committed_indices {
                        df.reset_slot(items[idx].slot, 0);
                    }
                    self.part_dirty = true;
                    self.link_dirty = true;
                }
            }
        }
        results
    }

    /// Execute all 52 resident layers + `lm_head` for an E2 multi-slot batch of `n` total rows.
    /// Shares all GEMM/Norm/Head launches across all `n` rows while running per-slot QK-norm/RoPE/KV
    /// and GQA attention on each slot's own `slot_kvs[slot][l]`.
    fn run_body_batched(
        &mut self,
        specs: &[(usize, usize, usize, usize, bool)],
        n: usize,
        max_slot_rows: usize,
        has_any_tree: bool,
        use_slot_descs: bool,
    ) -> Result<()> {
        let w = self.hp.width as u64;
        let head_dim = self.hp.head_dim as u64;
        let attn_scale = 1.0f32 / (self.hp.head_dim as f32).sqrt();
        let half = self.settings.half_gemm;
        let multi = self.shards.len() > 1;
        let linked = self.linked;
        let link_cap = MAX_VERIFY_ROWS * self.hp.width;
        let use_part = multi && self.part_linked && n <= MAX_VERIFY_ROWS && n * self.hp.width <= link_cap;
        let hip_wmma = half && n <= MAX_VERIFY_ROWS && hip_target_wmma_enabled();

        // 0. Embedding RMSNorm + Layer 0 Pre-Attn RMSNorm across all N rows.
        for shard in &mut self.shards {
            shard.gpu.rms_norm(
                shard.work.embed_in.base(),
                &shard.ones,
                n as u64,
                w,
                self.hp.rms_eps,
                shard.work.x.base(),
            )?;
            shard.gpu.rms_norm(
                shard.work.x.base(),
                &shard.layers[0].attn_norm,
                n as u64,
                w,
                self.hp.rms_eps,
                shard.work.normed.base(),
            )?;
        }

        // 1. All 52 resident layers.
        for l in 0..self.hp.layers {
            // Optional DFlash2 target-layer tap across all N rows (disjoint per-slot ranges).
            if let Some(df) = &self.dflash {
                if let Some(slot_idx) = df.hp.target_layers.iter().position(|&tl| tl == l) {
                    for (shard, df_shard) in self.shards.iter_mut().zip(&df.shards) {
                        if slot_idx >= df_shard.tap_first && slot_idx < df_shard.tap_first + df_shard.tap_share {
                            shard.gpu.muse_tap_copy(
                                shard.work.x.base() as P,
                                df_shard.tap.base(),
                                n as u64,
                                w,
                                df_shard.tap_share as u64,
                                (slot_idx - df_shard.tap_first) as u64,
                            )?;
                        }
                    }
                }
            }

            let is_swa = self.hp.swa[l];
            let window = if is_swa { self.hp.sliding_window as u64 } else { 0 };

            // 1a. Shared Q/K/V/Gate GEMM across all N rows, then per-slot QK-norm/RoPE/KV append.
            for shard in &mut self.shards {
                let lw = &shard.layers[l];
                let items = [
                    as_linear(&lw.attn_q, shard.work.normed.base(), shard.work.q.base()),
                    as_linear(&lw.attn_k, shard.work.normed.base(), shard.work.k.base()),
                    as_linear(&lw.attn_v, shard.work.normed.base(), shard.work.v.base()),
                    as_linear(&lw.attn_gate, shard.work.normed.base(), shard.work.attn_gate.base()),
                ];
                if hip_wmma {
                    shard.gpu.muse_wmma_linears(&items, n as u64, w, 0, &shard.work.scratch)?;
                } else {
                    shard.gpu.linears(&items, n as u64, w, 0, &shard.work.scratch)?;
                }

                if use_slot_descs {
                    // ONE fused QK-norm + RoPE + KV-append launch across all E2 slots via GPU descriptor (S2-5).
                    let desc_words_per_slot = std::mem::size_of::<straydog_gpu::ffi::sd_muse_slot_attn_desc>() / 4;
                    let layer_desc_ptr = shard.work.slot_descs.at(l * specs.len() * desc_words_per_slot) as P;
                    let kv_q8 = shard.slot_kvs[specs[0].0][l].kv_q8;
                    shard.gpu.muse_qk_norm_rope_kv_batched(
                        shard.work.q.base(),
                        shard.work.k.base() as P,
                        shard.work.v.base() as P,
                        &lw.attn_q_norm,
                        &lw.attn_k_norm,
                        shard.work.step_meta.at(STEP_POS_WORDS) as P,
                        shard.work.step_meta.at(STEP_ROPE_WORDS) as P,
                        is_swa.then_some(&shard.rope_freqs),
                        layer_desc_ptr,
                        specs.len() as u64,
                        n as u64,
                        shard.q_share as u64,
                        shard.kv_share as u64,
                        head_dim,
                        self.hp.rms_eps,
                        kv_q8,
                    )?;
                } else {
                    let q_row = shard.q_share * self.hp.head_dim;
                    let kv_row = shard.kv_share * self.hp.head_dim;
                    for &(slot, row_off, r, _, is_tree) in specs {
                        let kv = &shard.slot_kvs[slot][l];
                        let pos_ptr = shard.work.step_meta.at(STEP_POS_WORDS + row_off);
                        let q_ptr = shard.work.q.at(row_off * q_row);
                        let k_ptr = shard.work.k.at(row_off * kv_row);
                        let v_ptr = shard.work.v.at(row_off * kv_row);
                        let paged_full = self.slot_layout == SlotLayout::SharedPaged && !kv.is_ring;
                        if paged_full {
                            let pt = Some(shard.slot_page_tables[slot].base() as P);
                            shard.gpu.muse_qk_norm_rope_kv_paged(
                                q_ptr,
                                k_ptr,
                                v_ptr,
                                &lw.attn_q_norm,
                                &lw.attn_k_norm,
                                pos_ptr,
                                is_tree.then_some(shard.work.step_meta.at(STEP_ROPE_WORDS + row_off) as P),
                                is_swa.then_some(&shard.rope_freqs),
                                r as u64,
                                shard.q_share as u64,
                                shard.kv_share as u64,
                                head_dim,
                                self.hp.rms_eps,
                                kv.k.base(),
                                kv.v.base(),
                                kv.rows as u64,
                                kv.is_ring,
                                kv.kv_q8,
                                pt,
                                shard.page_table_len as u64,
                                super::paged_kv::MUSE_KV_PAGE_SIZE as u64,
                            )?;
                        } else if is_tree {
                            shard.gpu.muse_qk_norm_rope_kv_tree(
                                q_ptr,
                                k_ptr,
                                v_ptr,
                                &lw.attn_q_norm,
                                &lw.attn_k_norm,
                                pos_ptr,
                                shard.work.step_meta.at(STEP_ROPE_WORDS + row_off),
                                is_swa.then_some(&shard.rope_freqs),
                                r as u64,
                                shard.q_share as u64,
                                shard.kv_share as u64,
                                head_dim,
                                self.hp.rms_eps,
                                kv.k.base(),
                                kv.v.base(),
                                kv.rows as u64,
                                kv.is_ring,
                                kv.kv_q8,
                            )?;
                        } else {
                            shard.gpu.muse_qk_norm_rope_kv(
                                q_ptr,
                                k_ptr,
                                v_ptr,
                                &lw.attn_q_norm,
                                &lw.attn_k_norm,
                                pos_ptr,
                                is_swa.then_some(&shard.rope_freqs),
                                r as u64,
                                shard.q_share as u64,
                                shard.kv_share as u64,
                                head_dim,
                                self.hp.rms_eps,
                                kv.k.base(),
                                kv.v.base(),
                                kv.rows as u64,
                                kv.is_ring,
                                kv.kv_q8,
                            )?;
                        }
                    }
                }
            }

            // 1b. Batched or per-slot GQA Attention (non-fused LoRA), then shared O-proj across all N rows.
            for shard in &mut self.shards {
                let lw = &shard.layers[l];
                if use_slot_descs {
                    let desc_words_per_slot = std::mem::size_of::<straydog_gpu::ffi::sd_muse_slot_attn_desc>() / 4;
                    let layer_desc_ptr = shard.work.slot_descs.at(l * specs.len() * desc_words_per_slot) as P;
                    let kv_q8 = shard.slot_kvs[specs[0].0][l].kv_q8;
                    shard.gpu.muse_gqa_attention_batched(
                        shard.work.q.base() as P,
                        layer_desc_ptr,
                        specs.len() as u64,
                        shard.work.step_meta.at(STEP_POS_WORDS) as P,
                        shard.work.step_meta.at(STEP_ROPE_WORDS) as P,
                        has_any_tree.then_some(shard.work.step_meta.at(STEP_ANC_WORDS) as P),
                        window,
                        Some(shard.work.attn_gate.base() as P),
                        n as u64,
                        max_slot_rows as u64,
                        shard.q_share as u64,
                        shard.kv_share as u64,
                        head_dim,
                        attn_scale,
                        kv_q8,
                        has_any_tree,
                        Some(&shard.work.attn_scratch),
                        shard.work.attn_out.base(),
                    )?;
                } else {
                    let q_row = shard.q_share * self.hp.head_dim;
                    for &(slot, row_off, r, _, is_tree) in specs {
                        let kv = &shard.slot_kvs[slot][l];
                        let pos_ptr = shard.work.step_meta.at(STEP_POS_WORDS + row_off);
                        let q_ptr = shard.work.q.at(row_off * q_row);
                        let gate_ptr = shard.work.attn_gate.at(row_off * q_row);
                        let out_ptr = shard.work.attn_out.at(row_off * q_row);
                        let paged_full = self.slot_layout == SlotLayout::SharedPaged && !kv.is_ring;
                        if paged_full {
                            let pt = Some(shard.slot_page_tables[slot].base() as P);
                            shard.gpu.muse_gqa_attention_paged(
                                q_ptr,
                                kv.k.base(),
                                kv.v.base(),
                                kv.rows as u64,
                                pos_ptr,
                                is_tree.then_some(shard.work.step_meta.at(STEP_ROPE_WORDS + row_off) as P),
                                is_tree.then_some(shard.work.step_meta.at(STEP_ANC_WORDS + row_off * 4) as P),
                                -1,
                                window,
                                Some(gate_ptr),
                                r as u64,
                                shard.q_share as u64,
                                shard.kv_share as u64,
                                head_dim,
                                attn_scale,
                                kv.kv_q8,
                                Some(&shard.work.attn_scratch),
                                out_ptr,
                                pt,
                                shard.page_table_len as u64,
                                super::paged_kv::MUSE_KV_PAGE_SIZE as u64,
                                None,
                                0,
                                None,
                            )?;
                        } else if is_tree {
                            shard.gpu.muse_gqa_attention_tree(
                                q_ptr,
                                kv.k.base(),
                                kv.v.base(),
                                kv.rows as u64,
                                pos_ptr,
                                shard.work.step_meta.at(STEP_ROPE_WORDS + row_off),
                                shard.work.step_meta.at(STEP_ANC_WORDS + row_off * 4),
                                window,
                                Some(gate_ptr),
                                r as u64,
                                shard.q_share as u64,
                                shard.kv_share as u64,
                                head_dim,
                                attn_scale,
                                kv.kv_q8,
                                Some(&shard.work.attn_scratch),
                                out_ptr,
                            )?;
                        } else {
                            shard.gpu.muse_gqa_attention(
                                q_ptr,
                                kv.k.base(),
                                kv.v.base(),
                                kv.rows as u64,
                                pos_ptr,
                                window,
                                Some(gate_ptr),
                                r as u64,
                                shard.q_share as u64,
                                shard.kv_share as u64,
                                head_dim,
                                attn_scale,
                                kv.kv_q8,
                                Some(&shard.work.attn_scratch),
                                out_ptr,
                            )?;
                        }
                    }
                }

                // Shared O-projection (+ LoRA if attached) across all N rows.
                if use_part {
                    let fused_send = n <= 8 || (matches!(lw.attn_output.kind, 8 | 12 | 13 | 14 | 23) && lw.attn_output.cols % 256 == 0);
                    if let Some(site) = &lw.lora_attn_output {
                        let lora_t = shard.lora_t.as_ref().ok_or("missing LoRA projection buffer")?;
                        if hip_wmma {
                            shard.gpu.muse_lora_proj_a(
                                shard.work.attn_out.base() as P,
                                false,
                                n as u64,
                                site.cols,
                                site.a.base() as P,
                                site.rank,
                                lora_t.base(),
                            )?;
                            shard.gpu.muse_wmma_linear_send_lora(
                                0,
                                &lw.attn_output.buffer,
                                lw.attn_output.kind,
                                lw.attn_output.rows,
                                lw.attn_output.cols,
                                shard.work.attn_out.base(),
                                n as u64,
                                shard.work.sub_part.base(),
                                site.b.base() as P,
                                lora_t.base() as P,
                                site.rank,
                                &shard.work.scratch,
                            )?;
                        } else {
                            linear_opt(&mut shard.gpu, &lw.attn_output, shard.work.attn_out.base(), lw.attn_output.cols, n as u64, shard.work.sub_part.base(), w, &shard.work.scratch, half)?;
                            shard.gpu.muse_lora_add_send(
                                0,
                                shard.work.attn_out.base() as P,
                                false,
                                n as u64,
                                site.cols,
                                site.a.base() as P,
                                site.b.base() as P,
                                site.rank,
                                w,
                                shard.work.sub_part.base(),
                                lora_t.base(),
                            )?;
                        }
                    } else if hip_wmma {
                        shard.gpu.muse_wmma_linear_send(
                            0,
                            &lw.attn_output.buffer,
                            lw.attn_output.kind,
                            lw.attn_output.rows,
                            lw.attn_output.cols,
                            shard.work.attn_out.base(),
                            n as u64,
                            shard.work.sub_part.base(),
                        )?;
                    } else if fused_send {
                        shard.gpu.linear_send(
                            0,
                            &lw.attn_output.buffer,
                            lw.attn_output.kind,
                            lw.attn_output.rows,
                            lw.attn_output.cols,
                            shard.work.attn_out.base(),
                            n as u64,
                            shard.work.sub_part.base(),
                        )?;
                    } else {
                        linear_opt(&mut shard.gpu, &lw.attn_output, shard.work.attn_out.base(), lw.attn_output.cols, n as u64, shard.work.sub_part.base(), w, &shard.work.scratch, half)?;
                        shard.gpu.part_send(0, shard.work.sub_part.base() as P, n as u64, w, 0, w)?;
                    }
                } else {
                    let dst = if multi { shard.work.sub_part.base() } else { shard.work.sub_out.base() };
                    if let (true, Some(site)) = (hip_wmma, &lw.lora_attn_output) {
                        let lora_t = shard.lora_t.as_ref().ok_or("missing LoRA projection buffer")?;
                        shard.gpu.muse_lora_proj_a(
                            shard.work.attn_out.base() as P,
                            false,
                            n as u64,
                            site.cols,
                            site.a.base() as P,
                            site.rank,
                            lora_t.base(),
                        )?;
                        shard.gpu.muse_wmma_linear_lora(
                            &lw.attn_output.buffer,
                            lw.attn_output.kind,
                            lw.attn_output.rows,
                            lw.attn_output.cols,
                            shard.work.attn_out.base(),
                            n as u64,
                            dst,
                            site.b.base() as P,
                            lora_t.base() as P,
                            site.rank,
                            &shard.work.scratch,
                        )?;
                    } else {
                        if hip_wmma {
                            let item = [as_linear(&lw.attn_output, shard.work.attn_out.base(), dst)];
                            shard.gpu.muse_wmma_linears(&item, n as u64, lw.attn_output.cols, w, &shard.work.scratch)?;
                        } else {
                            linear_opt(&mut shard.gpu, &lw.attn_output, shard.work.attn_out.base(), lw.attn_output.cols, n as u64, dst, w, &shard.work.scratch, half)?;
                        }
                        add_lora(&mut shard.gpu, lw.lora_attn_output.as_ref(), shard.lora_t.as_ref(), shard.work.attn_out.base() as P, false, n, w, dst)?;
                    }
                }
            }

            if multi && !use_part {
                sum_shards(&mut self.shards, linked, link_cap, n, self.hp.width, half, |s| (s.work.sub_part.base() as P, s.work.sub_out.base()))?;
            }

            // 1c. Shared Post-Attn Norm + Pre-FFN Norm + SwiGLU FFN across all N rows.
            for shard in &mut self.shards {
                let lw = &shard.layers[l];
                if use_part {
                    shard.gpu.muse_post_add_pre_norm_part(
                        0,
                        shard.work.sub_part.base(),
                        &lw.post_attn_norm,
                        self.hp.post_norm_eps,
                        shard.work.x.base(),
                        Some((&lw.ffn_norm, self.hp.rms_eps, shard.work.normed.base())),
                        n as u64,
                        w,
                    )?;
                } else {
                    shard.gpu.muse_post_add_pre_norm(
                        shard.work.sub_out.base(),
                        &lw.post_attn_norm,
                        self.hp.post_norm_eps,
                        shard.work.x.base(),
                        Some((&lw.ffn_norm, self.hp.rms_eps, shard.work.normed.base())),
                        n as u64,
                        w,
                    )?;
                }
                let dst = if multi { shard.work.sub_part.base() } else { shard.work.sub_out.base() };
                let LayerFfn::Resident { gate, up, down } = &shard.layers[l].ffn else {
                    return Err("Muse-Glimmer E2 batch requires resident FFN layers".into());
                };
                let lora_ffn = shard.layers[l].lora_ffn_down.as_ref();
                let fused_gate_up_done = if n >= 2
                    && n <= MAX_VERIFY_ROWS
                    && hip_wmma
                    && matches!(gate.kind, 8 | 12)
                    && gate.kind == up.kind
                {
                    let lora_arg = match lora_ffn {
                        Some(site) => {
                            let lora_t = shard.lora_t.as_ref().ok_or("missing LoRA projection buffer")?;
                            Some((site.a.base() as P, site.rank, lora_t.base()))
                        }
                        None => None,
                    };
                    shard.gpu.muse_fused_gate_up_swiglu_steps(
                        &gate.buffer,
                        gate.kind,
                        &up.buffer,
                        up.kind,
                        gate.rows,
                        gate.cols,
                        n as u64,
                        shard.work.normed.base() as P,
                        shard.work.ffn_hidden.base(),
                        lora_arg,
                    )?
                } else {
                    false
                };
                if fused_gate_up_done {
                    if let Some(site) = lora_ffn {
                        let lora_t = shard.lora_t.as_ref().ok_or("missing LoRA projection buffer")?;
                        if use_part {
                            shard.gpu.muse_wmma_linear_send_lora(
                                0,
                                &down.buffer,
                                down.kind,
                                down.rows,
                                down.cols,
                                shard.work.ffn_hidden.base(),
                                n as u64,
                                shard.work.sub_part.base(),
                                site.b.base() as P,
                                lora_t.base() as P,
                                site.rank,
                                &shard.work.scratch,
                            )?;
                        } else {
                            shard.gpu.muse_wmma_linear_lora(
                                &down.buffer,
                                down.kind,
                                down.rows,
                                down.cols,
                                shard.work.ffn_hidden.base(),
                                n as u64,
                                dst,
                                site.b.base() as P,
                                lora_t.base() as P,
                                site.rank,
                                &shard.work.scratch,
                            )?;
                        }
                    } else if use_part {
                        shard.gpu.muse_wmma_linear_send(
                            0,
                            &down.buffer,
                            down.kind,
                            down.rows,
                            down.cols,
                            shard.work.ffn_hidden.base(),
                            n as u64,
                            shard.work.sub_part.base(),
                        )?;
                    } else {
                        let item = [as_linear(down, shard.work.ffn_hidden.base(), dst)];
                        shard.gpu.muse_wmma_linears(&item, n as u64, down.cols, w, &shard.work.scratch)?;
                    }
                } else {
                    let items = [
                        as_linear(gate, shard.work.normed.base(), shard.work.ffn_gate.base()),
                        as_linear(up, shard.work.normed.base(), shard.work.ffn_up.base()),
                    ];
                    if hip_wmma {
                        shard.gpu.muse_wmma_linears(&items, n as u64, w, shard.ffn_share as u64, &shard.work.scratch)?;
                    } else {
                        shard.gpu.linears(&items, n as u64, w, shard.ffn_share as u64, &shard.work.scratch)?;
                    }
                    if let (true, Some(site)) = (hip_wmma, lora_ffn) {
                        let lora_t = shard.lora_t.as_ref().ok_or("missing LoRA projection buffer")?;
                        shard.gpu.muse_swiglu_lora_a(
                            shard.work.ffn_gate.base() as P,
                            shard.work.ffn_up.base() as P,
                            n as u64,
                            shard.ffn_share as u64,
                            site.a.base() as P,
                            site.rank,
                            shard.work.ffn_hidden.base(),
                            lora_t.base(),
                        )?;
                        if use_part {
                            shard.gpu.muse_wmma_linear_send_lora(
                                0,
                                &down.buffer,
                                down.kind,
                                down.rows,
                                down.cols,
                                shard.work.ffn_hidden.base(),
                                n as u64,
                                shard.work.sub_part.base(),
                                site.b.base() as P,
                                lora_t.base() as P,
                                site.rank,
                                &shard.work.scratch,
                            )?;
                        } else {
                            shard.gpu.muse_wmma_linear_lora(
                                &down.buffer,
                                down.kind,
                                down.rows,
                                down.cols,
                                shard.work.ffn_hidden.base(),
                                n as u64,
                                dst,
                                site.b.base() as P,
                                lora_t.base() as P,
                                site.rank,
                                &shard.work.scratch,
                            )?;
                        }
                    } else {
                        shard.gpu.swiglu(
                            shard.work.ffn_gate.base(),
                            shard.work.ffn_up.base(),
                            n as u64,
                            shard.ffn_share as u64,
                            0.0,
                            None,
                            shard.work.ffn_hidden.base(),
                        )?;
                        if use_part {
                            let fused_send = n <= 8 || (matches!(down.kind, 8 | 12 | 13 | 14 | 23) && down.cols % 256 == 0);
                            if let Some(site) = lora_ffn {
                                let lora_t = shard.lora_t.as_ref().ok_or("missing LoRA projection buffer")?;
                                linear_opt(&mut shard.gpu, down, shard.work.ffn_hidden.base(), down.cols, n as u64, shard.work.sub_part.base(), w, &shard.work.scratch, half)?;
                                shard.gpu.muse_lora_add_send(
                                    0,
                                    shard.work.ffn_hidden.base() as P,
                                    false,
                                    n as u64,
                                    site.cols,
                                    site.a.base() as P,
                                    site.b.base() as P,
                                    site.rank,
                                    w,
                                    shard.work.sub_part.base(),
                                    lora_t.base(),
                                )?;
                            } else if hip_wmma {
                                shard.gpu.muse_wmma_linear_send(
                                    0,
                                    &down.buffer,
                                    down.kind,
                                    down.rows,
                                    down.cols,
                                    shard.work.ffn_hidden.base(),
                                    n as u64,
                                    shard.work.sub_part.base(),
                                )?;
                            } else if fused_send {
                                shard.gpu.linear_send(
                                    0,
                                    &down.buffer,
                                    down.kind,
                                    down.rows,
                                    down.cols,
                                    shard.work.ffn_hidden.base(),
                                    n as u64,
                                    shard.work.sub_part.base(),
                                )?;
                            } else {
                                linear_opt(&mut shard.gpu, down, shard.work.ffn_hidden.base(), down.cols, n as u64, shard.work.sub_part.base(), w, &shard.work.scratch, half)?;
                                shard.gpu.part_send(0, shard.work.sub_part.base() as P, n as u64, w, 0, w)?;
                            }
                        } else if hip_wmma {
                            let item = [as_linear(down, shard.work.ffn_hidden.base(), dst)];
                            shard.gpu.muse_wmma_linears(&item, n as u64, down.cols, w, &shard.work.scratch)?;
                            add_lora(&mut shard.gpu, lora_ffn, shard.lora_t.as_ref(), shard.work.ffn_hidden.base() as P, false, n, w, dst)?;
                        } else {
                            linear_opt(&mut shard.gpu, down, shard.work.ffn_hidden.base(), down.cols, n as u64, dst, w, &shard.work.scratch, half)?;
                            add_lora(&mut shard.gpu, lora_ffn, shard.lora_t.as_ref(), shard.work.ffn_hidden.base() as P, false, n, w, dst)?;
                        }
                    }
                }
            }

            if multi && !use_part {
                sum_shards(&mut self.shards, linked, link_cap, n, self.hp.width, half, |s| (s.work.sub_part.base() as P, s.work.sub_out.base()))?;
            }

            // 1d. Post-FFN Norm + next layer Pre-Attn Norm (or fused output_norm into head_in).
            let has_next = l + 1 < self.hp.layers;
            for shard in &mut self.shards {
                let post_w = &shard.layers[l].post_ffw_norm;
                let pre = if has_next {
                    Some((&shard.layers[l + 1].attn_norm, self.hp.rms_eps, shard.work.normed.base()))
                } else {
                    Some((&shard.output_norm, self.hp.rms_eps, shard.work.head_in.base()))
                };
                if use_part {
                    shard.gpu.muse_post_add_pre_norm_part(
                        0,
                        shard.work.sub_part.base(),
                        post_w,
                        self.hp.post_norm_eps,
                        shard.work.x.base(),
                        pre,
                        n as u64,
                        w,
                    )?;
                } else {
                    shard.gpu.muse_post_add_pre_norm(
                        shard.work.sub_out.base(),
                        post_w,
                        self.hp.post_norm_eps,
                        shard.work.x.base(),
                        pre,
                        n as u64,
                        w,
                    )?;
                }
            }
        }

        // 2. Shared lm_head across all N rows (output_norm already fused into head_in).
        self.run_head(n, true, true)
    }

    /// Forward pass returning logits for the last token of `tokens`.
    pub fn forward(&mut self, tokens: &[u32]) -> Result<Vec<f32>> {
        let mut out = Vec::new();
        self.forward_rows_into(tokens, false, &mut out)?;
        Ok(out)
    }

    /// Single-step decode fast path returning sorted top-`top_k` `(logit, token_id)` for the last token
    /// computed on GPU (reading 8..512 bytes instead of 1.05 MB); full logits stay in VRAM for fallback.
    pub fn forward_top(&mut self, tokens: &[u32], top_k: usize) -> Result<Vec<(f32, u32)>> {
        if top_k == 0 || top_k > 64 {
            return Err(format!("Muse-Glimmer forward_top expects 1..=64, got {top_k}"));
        }
        self.forward_rows_run(tokens, false)?;
        let mut rows = self.read_verify_top(1, top_k)?;
        Ok(rows.pop().unwrap_or_default())
    }

    /// Single-step decode fast path returning sorted top-`top_k` `(logit, token_id)` and exact softmax
    /// partition sum `Z` for the last token computed on GPU with fused inline softcap.
    pub fn forward_top_p(&mut self, tokens: &[u32], top_k: usize, temperature: f64) -> Result<(Vec<(f32, u32)>, f64)> {
        if top_k == 0 || top_k > 64 {
            return Err(format!("Muse-Glimmer forward_top_p expects 1..=64, got {top_k}"));
        }
        if !(temperature.is_finite() && temperature > 0.0) {
            return Err(format!("Muse-Glimmer forward_top_p invalid temperature {temperature}"));
        }
        self.forward_rows_run(tokens, false)?;
        let (mut rows, mut totals) = self.read_verify_top_z(1, top_k, temperature)?;
        Ok((rows.pop().unwrap_or_default(), totals.pop().unwrap_or(0.0)))
    }

    /// Speculative verify forward pass (`1..=MAX_VERIFY_ROWS`) returning flat `[tokens.len() * vocab]` logits.
    pub fn forward_verify_flat(&mut self, tokens: &[u32]) -> Result<Vec<f32>> {
        let mut out = Vec::new();
        self.forward_verify_into(tokens, &mut out)?;
        Ok(out)
    }

    /// Speculative verify forward pass (`1..=MAX_VERIFY_ROWS`) writing flat `[tokens.len() * vocab]`
    /// logits into a reusable buffer `into` (avoiding per-pass 4.85 MB zero-init allocation).
    pub fn forward_verify_into(&mut self, tokens: &[u32], into: &mut Vec<f32>) -> Result<()> {
        if tokens.is_empty() || tokens.len() > MAX_VERIFY_ROWS {
            return Err(format!("Muse-Glimmer verify expects 1..={MAX_VERIFY_ROWS} tokens, got {}", tokens.len()));
        }
        self.forward_rows_into(tokens, true, into)
    }

    /// Speculative tree verify writing flat `[tree.tokens.len() * vocab]` logits into `into`.
    pub fn forward_verify_tree_into(&mut self, tree: &DraftTree, into: &mut Vec<f32>) -> Result<()> {
        let n = tree.tokens.len();
        if n == 0 || n > MAX_VERIFY_ROWS {
            return Err(format!("Muse-Glimmer tree verify expects 1..={MAX_VERIFY_ROWS} tokens, got {n}"));
        }
        let pos0 = self.position;
        let rope_pos: Vec<i32> = tree.depths.iter().map(|&d| (pos0 + d as usize) as i32).collect();
        let out_rows = self.forward_rows_run_tree(&tree.tokens, true, Some((&rope_pos, &tree.ancestors)))?;
        self.read_logits_into(out_rows, into)
    }

    /// Fast speculative tree verify returning exact raw top-`top_k` `(logit, token_id)` per node.
    pub fn forward_verify_tree_top(&mut self, tree: &DraftTree, top_k: usize) -> Result<Vec<Vec<(f32, u32)>>> {
        let n = tree.tokens.len();
        if n == 0 || n > MAX_VERIFY_ROWS {
            return Err(format!("Muse-Glimmer tree verify expects 1..={MAX_VERIFY_ROWS} tokens, got {n}"));
        }
        if top_k == 0 || top_k > 64 {
            return Err(format!("Muse-Glimmer verify_top expects 1..=64, got {top_k}"));
        }
        let pos0 = self.position;
        let rope_pos: Vec<i32> = tree.depths.iter().map(|&d| (pos0 + d as usize) as i32).collect();
        self.forward_rows_run_tree(&tree.tokens, true, Some((&rope_pos, &tree.ancestors)))?;
        self.read_verify_top(n, top_k)
    }

    /// Fast speculative tree verify returning exact raw top-`top_k` `(logit, token_id)` and softmax
    /// partition sums `Z` per node.
    pub fn forward_verify_tree_top_z(
        &mut self,
        tree: &DraftTree,
        top_k: usize,
        temperature: f64,
    ) -> Result<(Vec<Vec<(f32, u32)>>, Vec<f64>)> {
        let n = tree.tokens.len();
        if n == 0 || n > MAX_VERIFY_ROWS {
            return Err(format!("Muse-Glimmer tree verify expects 1..={MAX_VERIFY_ROWS} tokens, got {n}"));
        }
        if top_k == 0 || top_k > 64 {
            return Err(format!("Muse-Glimmer verify_top_z expects 1..=64, got {top_k}"));
        }
        if !(temperature.is_finite() && temperature > 0.0) {
            return Err(format!("Muse-Glimmer verify_top_z invalid temperature {temperature}"));
        }
        let pos0 = self.position;
        let rope_pos: Vec<i32> = tree.depths.iter().map(|&d| (pos0 + d as usize) as i32).collect();
        self.forward_rows_run_tree(&tree.tokens, true, Some((&rope_pos, &tree.ancestors)))?;
        self.read_verify_top_z(n, top_k, temperature)
    }

    /// Fast speculative verify returning exact raw top-`top_k` `(logit, token_id)` per row
    /// computed on GPU (reading 48..3,072 bytes instead of 4.85 MB). Full logits remain in VRAM
    /// for [`read_last_logits`](Self::read_last_logits) if a presence-penalty proof needs fallback.
    pub fn forward_verify_top(&mut self, tokens: &[u32], top_k: usize) -> Result<Vec<Vec<(f32, u32)>>> {
        let n = tokens.len();
        if n == 0 || n > MAX_VERIFY_ROWS {
            return Err(format!("Muse-Glimmer verify expects 1..={MAX_VERIFY_ROWS} tokens, got {n}"));
        }
        if top_k == 0 || top_k > 64 {
            return Err(format!("Muse-Glimmer verify_top expects 1..=64, got {top_k}"));
        }
        self.forward_rows_run(tokens, true)?;
        self.read_verify_top(n, top_k)
    }

    fn read_verify_top(&mut self, n: usize, top_k: usize) -> Result<Vec<Vec<(f32, u32)>>> {
        if self.logits_need_softcap && self.hp.logit_scale <= 0.0 {
            self.ensure_logits_softcapped()?;
        }
        let check_part = self.shards.len() >= 2 && self.last_used_part;
        let softcap = self.logits_need_softcap.then_some(crate::arch::common::LogitSoftcap {
            scale: self.hp.logit_scale,
            softcap: self.hp.final_logit_softcap,
        });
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
        let (rows, part_failed) = crate::arch::common::read_sharded_topk(&mut views, n, top_k, check_part, softcap)?;
        if part_failed {
            self.part_dirty = true;
            return Err(format!("Muse-Glimmer two-GPU {}", crate::arch::served::PART_LINK_VOID_SUFFIX));
        }
        self.check_links(false, self.last_used_link)?;
        Ok(rows)
    }

    /// Fast speculative verify returning exact raw top-`top_k` `(logit, token_id)` per row
    /// together with each row's exact softmax partition sum `Z = sum_j exp((l_j - max) / temperature)`
    /// computed on GPU in a single pass. Full logits remain in VRAM for [`read_last_logits`](Self::read_last_logits).
    pub fn forward_verify_top_z(
        &mut self,
        tokens: &[u32],
        top_k: usize,
        temperature: f64,
    ) -> Result<(Vec<Vec<(f32, u32)>>, Vec<f64>)> {
        let n = tokens.len();
        if n == 0 || n > MAX_VERIFY_ROWS {
            return Err(format!("Muse-Glimmer verify expects 1..={MAX_VERIFY_ROWS} tokens, got {n}"));
        }
        if top_k == 0 || top_k > 64 {
            return Err(format!("Muse-Glimmer verify_top_z expects 1..=64, got {top_k}"));
        }
        if !(temperature.is_finite() && temperature > 0.0) {
            return Err(format!("Muse-Glimmer verify_top_z invalid temperature {temperature}"));
        }
        self.forward_rows_run(tokens, true)?;
        self.read_verify_top_z(n, top_k, temperature)
    }

    fn read_verify_top_z(&mut self, n: usize, top_k: usize, temperature: f64) -> Result<(Vec<Vec<(f32, u32)>>, Vec<f64>)> {
        let check_part = self.shards.len() >= 2 && self.last_used_part;
        let softcap = Some(if self.logits_need_softcap {
            crate::arch::common::LogitSoftcap {
                scale: self.hp.logit_scale,
                softcap: self.hp.final_logit_softcap,
            }
        } else {
            crate::arch::common::LogitSoftcap::NONE
        });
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
            crate::arch::common::read_sharded_topk_z(&mut views, n, top_k, temperature, check_part, softcap)?;
        if part_failed {
            self.part_dirty = true;
            return Err(format!("Muse-Glimmer two-GPU {}", crate::arch::served::PART_LINK_VOID_SUFFIX));
        }
        self.check_links(false, self.last_used_link)?;
        Ok((rows, totals))
    }

    /// Read the full `[last_verify_len * vocab]` logits retained in VRAM from the last verify pass.
    pub fn read_last_logits(&mut self) -> Result<Vec<f32>> {
        let out_rows = self.last_verify_len;
        if out_rows == 0 {
            return Err("no Muse-Glimmer verify logits available".into());
        }
        let mut results = Vec::new();
        self.read_logits_into(out_rows, &mut results)?;
        Ok(results)
    }

    /// Speculative verify forward pass (`1..=MAX_VERIFY_ROWS`) returning logits for EVERY row.
    pub fn forward_verify(&mut self, tokens: &[u32]) -> Result<Vec<Vec<f32>>> {
        let flat = self.forward_verify_flat(tokens)?;
        let vocab = self.hp.vocabulary;
        Ok(flat.chunks_exact(vocab).map(|row| row.to_vec()).collect())
    }

    fn forward_rows_into(&mut self, tokens: &[u32], all_logits: bool, into: &mut Vec<f32>) -> Result<()> {
        let out_rows = self.forward_rows_run(tokens, all_logits)?;
        self.read_logits_into(out_rows, into)
    }

    fn forward_rows_run(&mut self, tokens: &[u32], all_logits: bool) -> Result<usize> {
        self.forward_rows_run_tree(tokens, all_logits, None)
    }

    fn forward_rows_run_tree(
        &mut self,
        tokens: &[u32],
        all_logits: bool,
        tree: Option<(&[i32], &[u8])>,
    ) -> Result<usize> {
        let n = tokens.len();
        if n == 0 {
            return Err("Muse-Glimmer forward called with 0 tokens".into());
        }
        if n > self.settings.batch {
            return Err(format!("Muse-Glimmer batch {n} exceeds configured batch {}", self.settings.batch));
        }
        let ctx_limit = self.active_context_limit();
        if self.position + n > ctx_limit {
            return Err(format!(
                "Muse-Glimmer context overflow: {} + {n} > {ctx_limit}",
                self.position
            ));
        }
        let is_tree = tree.is_some();

        if let Some(df) = self.dflash.as_mut() {
            df.prepare_for_tap(&mut self.shards, self.linked, self.part_linked, n, self.settings.half_gemm)?;
        }

        let pos0 = self.position;
        if self.slot_layout == SlotLayout::SharedPaged {
            self.ensure_paged_write(self.active_slot, pos0, pos0 + n)?;
        }
        self.reset_links_if_dirty()?;
        let multi = self.shards.len() > 1;
        let use_part = multi && self.part_linked && n <= MAX_VERIFY_ROWS;
        let use_link = multi && !use_part && self.linked && n <= MAX_VERIFY_ROWS;
        self.last_used_part = use_part;
        self.last_used_link = use_link;
        let decoded = self.decode_embeddings_at(tokens, pos0)?;
        if n <= MAX_VERIFY_ROWS {
            let pack = &mut self.step_meta_host;
            for i in 0..n {
                pack[STEP_POS_WORDS + i] = ((pos0 + i) as i32) as u32;
            }
            let meta_words = if let Some((rope_pos, ancestors)) = tree {
                for (i, &rp) in rope_pos.iter().enumerate() {
                    pack[STEP_ROPE_WORDS + i] = rp as u32;
                }
                let anc_words = ancestors.len().div_ceil(4);
                for w_idx in 0..anc_words {
                    let base = w_idx * 4;
                    let b0 = *ancestors.get(base).unwrap_or(&0);
                    let b1 = *ancestors.get(base + 1).unwrap_or(&0);
                    let b2 = *ancestors.get(base + 2).unwrap_or(&0);
                    let b3 = *ancestors.get(base + 3).unwrap_or(&0);
                    pack[STEP_ANC_WORDS + w_idx] = u32::from_ne_bytes([b0, b1, b2, b3]);
                }
                STEP_ANC_WORDS + anc_words
            } else {
                n
            };
            for shard in &mut self.shards {
                shard.gpu.write_buffer(&shard.work.embed_in, 0, &decoded)?;
                shard.gpu.write_buffer(&shard.work.step_meta, 0, &self.step_meta_host[..meta_words])?;
            }
        } else {
            let positions: Vec<i32> = (0..n).map(|i| (pos0 + i) as i32).collect();
            for shard in &mut self.shards {
                shard.gpu.write_buffer(&shard.work.embed_in, 0, &decoded)?;
                shard.gpu.write_buffer(&shard.work.positions, 0, &positions)?;
            }
        }

        // Graph capture for single-token decode (Key 1 without drafter, Key 101 shared with verify n=1
        // when DFlash2 is attached), linear multi-row verify (Key 100 + n), and tree verify (Key 150 + n).
        // When `host_ffn_layers > 0`, capture the VRAM-resident prefix `0..host_ffn_start` as a partial
        // graph while kicking off async PCIe DMA prefetch for layer `host_ffn_start` beforehand, then
        // run the trailing host-staged layers and head eagerly.
        let host_ffn_start = self.hp.layers.saturating_sub(self.settings.host_ffn_layers);
        let full_graph = host_ffn_start == self.hp.layers;
        let resident_graph_ok = host_ffn_start > 0;
        let can_graph_decode = n == 1
            && !all_logits
            && !is_tree
            && resident_graph_ok
            && (self.shards.len() == 1 || self.linked || self.part_linked);
        let can_graph_verify = all_logits
            && n >= 1
            && n <= MAX_VERIFY_ROWS
            && resident_graph_ok
            && (self.shards.len() == 1 || self.linked || self.part_linked);

        if can_graph_decode || can_graph_verify {
            if !full_graph {
                self.prefetch_first_host_ffn(host_ffn_start)?;
            }
            let use_base_key = can_graph_decode && self.dflash.is_none();
            let slot_tag = self.graph_slot_tag() << 40;
            let (key, warm) = if use_base_key {
                let w = if self.combined_single { self.combined_graph_warm } else { self.graph_warm };
                (slot_tag | 1u64, w)
            } else if is_tree {
                let w = if self.combined_single {
                    self.combined_verify_tree_graph_warm[n]
                } else {
                    self.verify_tree_graph_warm[n]
                };
                (slot_tag | (150u64 + n as u64), w)
            } else {
                let w = if self.combined_single {
                    self.combined_verify_graph_warm[n]
                } else {
                    self.verify_graph_warm[n]
                };
                (slot_tag | (100u64 + n as u64), w)
            };
            if !warm {
                self.run_body_range(pos0, n, all_logits, is_tree, 0, host_ffn_start, true, full_graph)?;
                if use_base_key {
                    if self.combined_single {
                        self.combined_graph_warm = true;
                    } else {
                        self.graph_warm = true;
                    }
                } else if is_tree {
                    if self.combined_single {
                        self.combined_verify_tree_graph_warm[n] = true;
                    } else {
                        self.verify_tree_graph_warm[n] = true;
                    }
                } else if self.combined_single {
                    self.combined_verify_graph_warm[n] = true;
                } else {
                    self.verify_graph_warm[n] = true;
                }
            } else {
                let mut gpus: Vec<&mut Backend> = self.shards.iter_mut().map(|s| &mut s.gpu).collect();
                let replayed = Backend::graph_run_all(&mut gpus, key)?;
                if !replayed {
                    let mut begun = 0usize;
                    let mut begin_err = None;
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
                            let _ = shard.gpu.graph_end(key, false);
                        }
                        return Err(err);
                    }
                    let recorded = self.run_body_range(pos0, n, all_logits, is_tree, 0, host_ffn_start, true, full_graph);
                    let keep = recorded.is_ok();
                    for shard in &mut self.shards {
                        shard.gpu.graph_end(key, keep)?;
                    }
                    recorded?;
                    let mut gpus: Vec<&mut Backend> = self.shards.iter_mut().map(|s| &mut s.gpu).collect();
                    if !Backend::graph_run_all(&mut gpus, key)? {
                        return Err("recorded Muse-Glimmer graph went missing".into());
                    }
                }
            }
            if !full_graph {
                self.run_body_range(pos0, n, all_logits, is_tree, host_ffn_start, self.hp.layers, false, true)?;
            }
        } else {
            self.prefetch_first_host_ffn(host_ffn_start)?;
            self.run_body_range(pos0, n, all_logits, is_tree, 0, self.hp.layers, true, true)?;
        }

        let out_rows = if all_logits { n } else { 1 };
        self.logits_need_softcap = (self.hp.logit_scale - 1.0).abs() > 1e-7 || self.hp.final_logit_softcap > 0.0;
        self.logits_softcap_rows = out_rows;
        if !self.images.is_empty() {
            let w = self.hp.width;
            if self.images.iter().any(|(start, rows)| {
                let end = *start + rows.len() / w;
                pos0 < end && pos0 + n > *start
            }) {
                self.lineage = next_lineage_id();
            }
        }
        self.position += n;
        let swa_ring = self.hp.sliding_window + self.settings.batch;
        self.swa_valid_from = self.swa_valid_from.max(self.position.saturating_sub(swa_ring));
        if is_tree {
            self.last_verify_base = Some(pos0);
            self.last_verify_len = n;
            self.last_verify_tree = Some(tokens.to_vec());
        } else {
            self.history.extend_from_slice(tokens);
            self.last_verify_tree = None;
            if all_logits {
                self.last_verify_base = Some(pos0);
                self.last_verify_len = n;
            } else {
                self.last_verify_len = 1;
                if let Some(df) = self.dflash.as_mut() {
                    if n >= df.hp.sliding_window {
                        df.defer_tap(pos0, n);
                    } else {
                        df.ingest(&mut self.shards, self.linked, self.part_linked, pos0, n, self.settings.half_gemm)?;
                    }
                }
            }
        }

        Ok(out_rows)
    }

    fn ensure_logits_softcapped(&mut self) -> Result<()> {
        if !self.logits_need_softcap || self.logits_softcap_rows == 0 {
            return Ok(());
        }
        let out_rows = self.logits_softcap_rows;
        for shard in &mut self.shards {
            shard.gpu.muse_logit_softcap(
                shard.work.logits.base(),
                (out_rows * shard.vocab_rows) as u64,
                self.hp.logit_scale,
                self.hp.final_logit_softcap,
            )?;
        }
        self.logits_need_softcap = false;
        Ok(())
    }

    fn read_logits_into(&mut self, out_rows: usize, results: &mut Vec<f32>) -> Result<()> {
        self.ensure_logits_softcapped()?;
        let vocab = self.hp.vocabulary;
        let total = out_rows * vocab;
        if results.len() != total {
            results.resize(total, 0.0f32);
        }
        const MAX_ASYNC_READBACK: u64 = 8 << 20;
        let can_async = self
            .shards
            .iter()
            .all(|s| (((out_rows * s.vocab_rows + 1) * 4) as u64) <= MAX_ASYNC_READBACK);
        let check_part_inline = can_async && self.shards.len() >= 2 && self.last_used_part;
        if can_async {
            for shard in &mut self.shards {
                let len = out_rows * shard.vocab_rows;
                let read_words = if check_part_inline {
                    shard.gpu.part_status(shard.work.logits.at(len))?;
                    len + 1
                } else {
                    len
                };
                shard.gpu.read_start(&shard.work.logits, 0, (read_words * 4) as u64)?;
            }
            let mut part_failed = false;
            for shard in &mut self.shards {
                let len = out_rows * shard.vocab_rows;
                let words = len + usize::from(check_part_inline);
                let dst = &mut shard.logits_host[..words];
                shard.gpu.read_finish(dst)?;
                if check_part_inline && dst[len].to_bits() != 0 {
                    part_failed = true;
                }
                for r in 0..out_rows {
                    let src = &dst[r * shard.vocab_rows..(r + 1) * shard.vocab_rows];
                    let off = r * vocab + shard.vocab_first;
                    results[off..off + shard.vocab_rows].copy_from_slice(src);
                }
            }
            if part_failed {
                self.part_dirty = true;
                return Err(format!("Muse-Glimmer two-GPU {}", crate::arch::served::PART_LINK_VOID_SUFFIX));
            }
            self.check_links(false, self.last_used_link)?;
        } else {
            for shard in &mut self.shards {
                let len = out_rows * shard.vocab_rows;
                let dst = &mut shard.logits_host[..len];
                shard.gpu.read_buffer(&shard.work.logits, 0, dst)?;
                for r in 0..out_rows {
                    let src = &dst[r * shard.vocab_rows..(r + 1) * shard.vocab_rows];
                    let off = r * vocab + shard.vocab_first;
                    results[off..off + shard.vocab_rows].copy_from_slice(src);
                }
            }
            self.check_links(self.last_used_part, self.last_used_link)?;
        }
        Ok(())
    }

    fn prefetch_first_host_ffn(&mut self, host_ffn_start: usize) -> Result<()> {
        if host_ffn_start < self.hp.layers {
            for shard in &mut self.shards {
                if let (Some(stage), LayerFfn::HostStaged { pack, total_bytes, .. }) =
                    (&shard.ffn_stage, &shard.layers[host_ffn_start].ffn)
                {
                    shard.gpu.muse_dma_prefetch(&stage[0], pack, *total_bytes, 0)?;
                }
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn run_body_range(
        &mut self,
        pos0: usize,
        n: usize,
        all_logits: bool,
        is_tree: bool,
        start_layer: usize,
        end_layer: usize,
        do_embed: bool,
        do_head: bool,
    ) -> Result<()> {
        let w = self.hp.width as u64;
        let head_dim = self.hp.head_dim as u64;
        let attn_scale = 1.0f32 / (self.hp.head_dim as f32).sqrt();
        let half = self.settings.half_gemm;
        let multi = self.shards.len() > 1;
        let linked = self.linked;
        let link_cap = MAX_VERIFY_ROWS * self.hp.width;
        let use_part = multi && self.part_linked && n <= MAX_VERIFY_ROWS && n * self.hp.width <= link_cap;
        let hip_wmma = half && n <= MAX_VERIFY_ROWS && hip_target_wmma_enabled();

        // 0. Unweighted embedding RMSNorm (`eps = rms_eps`) + layer 0 pre-attn RMSNorm.
        let use_step = n <= MAX_VERIFY_ROWS;
        if do_embed {
            for shard in &mut self.shards {
                shard.gpu.rms_norm(
                    shard.work.embed_in.base(),
                    &shard.ones,
                    n as u64,
                    w,
                    self.hp.rms_eps,
                    shard.work.x.base(),
                )?;
                shard.gpu.rms_norm(
                    shard.work.x.base(),
                    &shard.layers[0].attn_norm,
                    n as u64,
                    w,
                    self.hp.rms_eps,
                    shard.work.normed.base(),
                )?;
            }
        }

        let host_ffn_start = self.hp.layers.saturating_sub(self.settings.host_ffn_layers);

        // 1. Layers `start_layer..end_layer`.
        for l in start_layer..end_layer {
            if n >= 64 {
                crate::progress::touch();
            }
            let attn_lora = self.shards[0].layers[l].lora_attn_output.is_some();
            let down_lora = self.shards[0].layers[l].lora_ffn_down.is_some();
            // Optional DFlash2 target-layer input tap (`inpL` before layer `l`) in 1 fused kernel launch.
            // Copy only the trailing `min(n, tap_cap)` rows so large prefill batches skip older rows outside DFlash2's sliding window.
            if let Some(df) = &self.dflash {
                if let Some(slot) = df.hp.target_layers.iter().position(|&tl| tl == l) {
                    let copy_rows = n.min(df.tap_cap);
                    let x_off = (n - copy_rows) * self.hp.width;
                    for (shard, df_shard) in self.shards.iter_mut().zip(&df.shards) {
                        if slot >= df_shard.tap_first && slot < df_shard.tap_first + df_shard.tap_share {
                            shard.gpu.muse_tap_copy(
                                shard.work.x.at(x_off) as P,
                                df_shard.tap.base(),
                                copy_rows as u64,
                                w,
                                df_shard.tap_share as u64,
                                (slot - df_shard.tap_first) as u64,
                            )?;
                        }
                    }
                }
            }

            let is_swa = self.hp.swa[l];
            let window = if is_swa { self.hp.sliding_window as u64 } else { 0 };

            // 1a. Q, K, V, Gate + QK-norm/RoPE/KV append queued on ALL shards first, then Attention + O-proj,
            // keeping multi-GPU prefill streams tightly synchronized with zero host-submission skew!
            for shard in &mut self.shards {
                let lw = &shard.layers[l];
                // Fuse [q, k, v, gate] into one launch with per-matrix output stride (output_stride = 0):
                // n <= 16 uses bitwise-identical Q8 GEMV/WMMA; n > 16 uses direct W4A8 INT8 WMMA prefill.
                let items = [
                    as_linear(&lw.attn_q, shard.work.normed.base(), shard.work.q.base()),
                    as_linear(&lw.attn_k, shard.work.normed.base(), shard.work.k.base()),
                    as_linear(&lw.attn_v, shard.work.normed.base(), shard.work.v.base()),
                    as_linear(&lw.attn_gate, shard.work.normed.base(), shard.work.attn_gate.base()),
                ];
                if hip_wmma || (n > MAX_VERIFY_ROWS && half) {
                    shard.gpu.muse_wmma_linears(&items, n as u64, w, 0, &shard.work.scratch)?;
                } else {
                    shard.gpu.linears(&items, n as u64, w, 0, &shard.work.scratch)?;
                }

                let kv = &shard.kv[l];
                let pos_ptr = if use_step { shard.work.step_meta.at(STEP_POS_WORDS) } else { shard.work.positions.base() };
                let paged_full = self.slot_layout == SlotLayout::SharedPaged && !kv.is_ring;
                if paged_full {
                    let pt = Some(shard.slot_page_tables[self.active_slot].base() as P);
                    shard.gpu.muse_qk_norm_rope_kv_paged(
                        shard.work.q.base(),
                        shard.work.k.base(),
                        shard.work.v.base(),
                        &lw.attn_q_norm,
                        &lw.attn_k_norm,
                        pos_ptr,
                        is_tree.then_some(shard.work.step_meta.at(STEP_ROPE_WORDS) as P),
                        is_swa.then_some(&shard.rope_freqs),
                        n as u64,
                        shard.q_share as u64,
                        shard.kv_share as u64,
                        head_dim,
                        self.hp.rms_eps,
                        kv.k.base(),
                        kv.v.base(),
                        kv.rows as u64,
                        kv.is_ring,
                        kv.kv_q8,
                        pt,
                        shard.page_table_len as u64,
                        super::paged_kv::MUSE_KV_PAGE_SIZE as u64,
                    )?;
                } else if is_tree {
                    shard.gpu.muse_qk_norm_rope_kv_tree(
                        shard.work.q.base(),
                        shard.work.k.base(),
                        shard.work.v.base(),
                        &lw.attn_q_norm,
                        &lw.attn_k_norm,
                        pos_ptr,
                        shard.work.step_meta.at(STEP_ROPE_WORDS),
                        is_swa.then_some(&shard.rope_freqs),
                        n as u64,
                        shard.q_share as u64,
                        shard.kv_share as u64,
                        head_dim,
                        self.hp.rms_eps,
                        kv.k.base(),
                        kv.v.base(),
                        kv.rows as u64,
                        kv.is_ring,
                        kv.kv_q8,
                    )?;
                } else {
                    shard.gpu.muse_qk_norm_rope_kv(
                        shard.work.q.base(),
                        shard.work.k.base(),
                        shard.work.v.base(),
                        &lw.attn_q_norm,
                        &lw.attn_k_norm,
                        pos_ptr,
                        is_swa.then_some(&shard.rope_freqs),
                        n as u64,
                        shard.q_share as u64,
                        shard.kv_share as u64,
                        head_dim,
                        self.hp.rms_eps,
                        kv.k.base(),
                        kv.v.base(),
                        kv.rows as u64,
                        kv.is_ring,
                        kv.kv_q8,
                    )?;
                }
            }

            for shard in &mut self.shards {
                let lw = &shard.layers[l];
                let kv = &shard.kv[l];
                let pos_ptr = if use_step { shard.work.step_meta.at(STEP_POS_WORDS) } else { shard.work.positions.base() };
                let fuse_attn_lora = hip_wmma && n <= MAX_VERIFY_ROWS && lw.lora_attn_output.is_some();
                let paged_full = self.slot_layout == SlotLayout::SharedPaged && !kv.is_ring;
                if paged_full {
                    let pt = Some(shard.slot_page_tables[self.active_slot].base() as P);
                    let (la_ptr, la_rank, lt_ptr) = if let (true, Some(site)) = (fuse_attn_lora, &lw.lora_attn_output) {
                        let lora_t = shard.lora_t.as_ref().ok_or("missing LoRA projection buffer")?;
                        (Some(site.a.base() as P), site.rank, Some(lora_t.base()))
                    } else {
                        (None, 0, None)
                    };
                    let scratch_ref = if n <= MAX_VERIFY_ROWS {
                        Some(&shard.work.attn_scratch)
                    } else {
                        Some(&shard.work.scratch)
                    };
                    let pos0_hint = if !is_tree && n > MAX_VERIFY_ROWS { pos0 as i64 } else { -1 };
                    shard.gpu.muse_gqa_attention_paged(
                        shard.work.q.base(),
                        kv.k.base(),
                        kv.v.base(),
                        kv.rows as u64,
                        pos_ptr,
                        is_tree.then_some(shard.work.step_meta.at(STEP_ROPE_WORDS) as P),
                        is_tree.then_some(shard.work.step_meta.at(STEP_ANC_WORDS) as P),
                        pos0_hint,
                        window,
                        Some(shard.work.attn_gate.base()),
                        n as u64,
                        shard.q_share as u64,
                        shard.kv_share as u64,
                        head_dim,
                        attn_scale,
                        kv.kv_q8,
                        scratch_ref,
                        shard.work.attn_out.base(),
                        pt,
                        shard.page_table_len as u64,
                        super::paged_kv::MUSE_KV_PAGE_SIZE as u64,
                        la_ptr,
                        la_rank,
                        lt_ptr,
                    )?;
                } else if is_tree {
                    if let (true, Some(site)) = (fuse_attn_lora, &lw.lora_attn_output) {
                        let lora_t = shard.lora_t.as_ref().ok_or("missing LoRA projection buffer")?;
                        shard.gpu.muse_gqa_attention_tree_lora(
                            shard.work.q.base(),
                            kv.k.base(),
                            kv.v.base(),
                            kv.rows as u64,
                            pos_ptr,
                            shard.work.step_meta.at(STEP_ROPE_WORDS),
                            shard.work.step_meta.at(STEP_ANC_WORDS),
                            window,
                            Some(shard.work.attn_gate.base()),
                            n as u64,
                            shard.q_share as u64,
                            shard.kv_share as u64,
                            head_dim,
                            attn_scale,
                            kv.kv_q8,
                            Some(&shard.work.attn_scratch),
                            shard.work.attn_out.base(),
                            site.a.base() as P,
                            site.rank,
                            lora_t.base(),
                        )?;
                    } else {
                        shard.gpu.muse_gqa_attention_tree(
                            shard.work.q.base(),
                            kv.k.base(),
                            kv.v.base(),
                            kv.rows as u64,
                            pos_ptr,
                            shard.work.step_meta.at(STEP_ROPE_WORDS),
                            shard.work.step_meta.at(STEP_ANC_WORDS),
                            window,
                            Some(shard.work.attn_gate.base()),
                            n as u64,
                            shard.q_share as u64,
                            shard.kv_share as u64,
                            head_dim,
                            attn_scale,
                            kv.kv_q8,
                            Some(&shard.work.attn_scratch),
                            shard.work.attn_out.base(),
                        )?;
                    }
                } else if n <= MAX_VERIFY_ROWS {
                    if let (true, Some(site)) = (fuse_attn_lora, &lw.lora_attn_output) {
                        let lora_t = shard.lora_t.as_ref().ok_or("missing LoRA projection buffer")?;
                        shard.gpu.muse_gqa_attention_lora(
                            shard.work.q.base(),
                            kv.k.base(),
                            kv.v.base(),
                            kv.rows as u64,
                            pos_ptr,
                            window,
                            Some(shard.work.attn_gate.base()),
                            n as u64,
                            shard.q_share as u64,
                            shard.kv_share as u64,
                            head_dim,
                            attn_scale,
                            kv.kv_q8,
                            Some(&shard.work.attn_scratch),
                            shard.work.attn_out.base(),
                            site.a.base() as P,
                            site.rank,
                            lora_t.base(),
                        )?;
                    } else {
                        shard.gpu.muse_gqa_attention(
                            shard.work.q.base(),
                            kv.k.base(),
                            kv.v.base(),
                            kv.rows as u64,
                            pos_ptr,
                            window,
                            Some(shard.work.attn_gate.base()),
                            n as u64,
                            shard.q_share as u64,
                            shard.kv_share as u64,
                            head_dim,
                            attn_scale,
                            kv.kv_q8,
                            Some(&shard.work.attn_scratch),
                            shard.work.attn_out.base(),
                        )?;
                    }
                } else {
                    shard.gpu.muse_gqa_attention_prefill(
                        shard.work.q.base(),
                        kv.k.base(),
                        kv.v.base(),
                        kv.rows as u64,
                        pos_ptr,
                        pos0 as u64,
                        window,
                        Some(shard.work.attn_gate.base()),
                        n as u64,
                        shard.q_share as u64,
                        shard.kv_share as u64,
                        head_dim,
                        attn_scale,
                        kv.kv_q8,
                        Some(&shard.work.scratch),
                        shard.work.attn_out.base(),
                    )?;
                }

                if use_part {
                    let fused_send = n <= 8 || (matches!(lw.attn_output.kind, 8 | 12 | 13 | 14 | 23) && lw.attn_output.cols % 256 == 0);
                    if let Some(site) = &lw.lora_attn_output {
                        let lora_t = shard.lora_t.as_ref().ok_or("missing LoRA projection buffer")?;
                        if hip_wmma {
                            if !fuse_attn_lora {
                                shard.gpu.muse_lora_proj_a(
                                    shard.work.attn_out.base() as P,
                                    false,
                                    n as u64,
                                    site.cols,
                                    site.a.base() as P,
                                    site.rank,
                                    lora_t.base(),
                                )?;
                            }
                            shard.gpu.muse_wmma_linear_send_lora(
                                0,
                                &lw.attn_output.buffer,
                                lw.attn_output.kind,
                                lw.attn_output.rows,
                                lw.attn_output.cols,
                                shard.work.attn_out.base(),
                                n as u64,
                                shard.work.sub_part.base(),
                                site.b.base() as P,
                                lora_t.base() as P,
                                site.rank,
                                &shard.work.scratch,
                            )?;
                        } else {
                            linear_opt(&mut shard.gpu, &lw.attn_output, shard.work.attn_out.base(), lw.attn_output.cols, n as u64, shard.work.sub_part.base(), w, &shard.work.scratch, half)?;
                            shard.gpu.muse_lora_add_send(
                                0,
                                shard.work.attn_out.base() as P,
                                false,
                                n as u64,
                                site.cols,
                                site.a.base() as P,
                                site.b.base() as P,
                                site.rank,
                                w,
                                shard.work.sub_part.base(),
                                lora_t.base(),
                            )?;
                        }
                    } else if hip_wmma {
                        shard.gpu.muse_wmma_linear_send(
                            0,
                            &lw.attn_output.buffer,
                            lw.attn_output.kind,
                            lw.attn_output.rows,
                            lw.attn_output.cols,
                            shard.work.attn_out.base(),
                            n as u64,
                            shard.work.sub_part.base(),
                        )?;
                    } else if fused_send {
                        shard.gpu.linear_send(
                            0,
                            &lw.attn_output.buffer,
                            lw.attn_output.kind,
                            lw.attn_output.rows,
                            lw.attn_output.cols,
                            shard.work.attn_out.base(),
                            n as u64,
                            shard.work.sub_part.base(),
                        )?;
                    } else {
                        linear_opt(&mut shard.gpu, &lw.attn_output, shard.work.attn_out.base(), lw.attn_output.cols, n as u64, shard.work.sub_part.base(), w, &shard.work.scratch, half)?;
                        shard.gpu.part_send(0, shard.work.sub_part.base() as P, n as u64, w, 0, w)?;
                    }
                } else {
                    let fused_o_sum = n == 1 && multi && linked && self.hp.width <= 8192 && !attn_lora;
                    if fused_o_sum {
                        shard.gpu.linear_link_sum_set(
                            &lw.attn_output.buffer,
                            lw.attn_output.kind,
                            lw.attn_output.rows,
                            lw.attn_output.cols,
                            shard.work.attn_out.base(),
                            shard.work.sub_part.base(),
                            shard.work.sub_out.base(),
                        )?;
                    } else {
                        let dst = if multi { shard.work.sub_part.base() } else { shard.work.sub_out.base() };
                        if let (true, Some(site)) = (hip_wmma, &lw.lora_attn_output) {
                            let lora_t = shard.lora_t.as_ref().ok_or("missing LoRA projection buffer")?;
                            if !fuse_attn_lora {
                                shard.gpu.muse_lora_proj_a(
                                    shard.work.attn_out.base() as P,
                                    false,
                                    n as u64,
                                    site.cols,
                                    site.a.base() as P,
                                    site.rank,
                                    lora_t.base(),
                                )?;
                            }
                            shard.gpu.muse_wmma_linear_lora(
                                &lw.attn_output.buffer,
                                lw.attn_output.kind,
                                lw.attn_output.rows,
                                lw.attn_output.cols,
                                shard.work.attn_out.base(),
                                n as u64,
                                dst,
                                site.b.base() as P,
                                lora_t.base() as P,
                                site.rank,
                                &shard.work.scratch,
                            )?;
                        } else {
                            if hip_wmma || (n > MAX_VERIFY_ROWS && half) {
                                let item = [as_linear(&lw.attn_output, shard.work.attn_out.base(), dst)];
                                shard.gpu.muse_wmma_linears(&item, n as u64, lw.attn_output.cols, w, &shard.work.scratch)?;
                            } else {
                                linear_opt(&mut shard.gpu, &lw.attn_output, shard.work.attn_out.base(), lw.attn_output.cols, n as u64, dst, w, &shard.work.scratch, half)?;
                            }
                            add_lora(&mut shard.gpu, lw.lora_attn_output.as_ref(), shard.lora_t.as_ref(), shard.work.attn_out.base() as P, false, n, w, dst)?;
                        }
                    }
                }
            }

            if multi && !use_part && !(n == 1 && linked && self.hp.width <= 8192 && !attn_lora) {
                sum_shards(&mut self.shards, linked, link_cap, n, self.hp.width, half, |s| (s.work.sub_part.base() as P, s.work.sub_out.base()))?;
            }

            // 1b. Fused Post-attn RMSNorm (`1e-8`) + residual add + Pre-FFN RMSNorm (`1e-5`) -> SwiGLU FFN.
            for shard in &mut self.shards {
                let lw = &shard.layers[l];
                if use_part {
                    shard.gpu.muse_post_add_pre_norm_part(
                        0,
                        shard.work.sub_part.base(),
                        &lw.post_attn_norm,
                        self.hp.post_norm_eps,
                        shard.work.x.base(),
                        Some((&lw.ffn_norm, self.hp.rms_eps, shard.work.normed.base())),
                        n as u64,
                        w,
                    )?;
                } else {
                    shard.gpu.muse_post_add_pre_norm(
                        shard.work.sub_out.base(),
                        &lw.post_attn_norm,
                        self.hp.post_norm_eps,
                        shard.work.x.base(),
                        Some((&lw.ffn_norm, self.hp.rms_eps, shard.work.normed.base())),
                        n as u64,
                        w,
                    )?;
                }
                let dst = if multi { shard.work.sub_part.base() } else { shard.work.sub_out.base() };
                match &shard.layers[l].ffn {
                    LayerFfn::Resident { gate, up, down } => {
                        let lora_ffn = shard.layers[l].lora_ffn_down.as_ref();
                        let fused_gate_up_done = if ((n == 1 && self.dflash.is_none()) || (n >= 2 && n <= MAX_VERIFY_ROWS))
                            && hip_wmma
                            && matches!(gate.kind, 8 | 12)
                            && gate.kind == up.kind
                        {
                            let lora_arg = match lora_ffn {
                                Some(site) => {
                                    let lora_t = shard.lora_t.as_ref().ok_or("missing LoRA projection buffer")?;
                                    Some((site.a.base() as P, site.rank, lora_t.base()))
                                }
                                None => None,
                            };
                            shard.gpu.muse_fused_gate_up_swiglu_steps(
                                &gate.buffer,
                                gate.kind,
                                &up.buffer,
                                up.kind,
                                gate.rows,
                                gate.cols,
                                n as u64,
                                shard.work.normed.base() as P,
                                shard.work.ffn_hidden.base(),
                                lora_arg,
                            )?
                        } else {
                            false
                        };
                        if fused_gate_up_done {
                            if let Some(site) = lora_ffn {
                                let lora_t = shard.lora_t.as_ref().ok_or("missing LoRA projection buffer")?;
                                if use_part {
                                    shard.gpu.muse_wmma_linear_send_lora(
                                        0,
                                        &down.buffer,
                                        down.kind,
                                        down.rows,
                                        down.cols,
                                        shard.work.ffn_hidden.base(),
                                        n as u64,
                                        shard.work.sub_part.base(),
                                        site.b.base() as P,
                                        lora_t.base() as P,
                                        site.rank,
                                        &shard.work.scratch,
                                    )?;
                                } else {
                                    shard.gpu.muse_wmma_linear_lora(
                                        &down.buffer,
                                        down.kind,
                                        down.rows,
                                        down.cols,
                                        shard.work.ffn_hidden.base(),
                                        n as u64,
                                        dst,
                                        site.b.base() as P,
                                        lora_t.base() as P,
                                        site.rank,
                                        &shard.work.scratch,
                                    )?;
                                }
                            } else if use_part {
                                shard.gpu.muse_wmma_linear_send(
                                    0,
                                    &down.buffer,
                                    down.kind,
                                    down.rows,
                                    down.cols,
                                    shard.work.ffn_hidden.base(),
                                    n as u64,
                                    shard.work.sub_part.base(),
                                )?;
                            } else if n == 1 && multi && linked && self.hp.width <= 8192 {
                                shard.gpu.linear_link_sum_set(
                                    &down.buffer,
                                    down.kind,
                                    down.rows,
                                    down.cols,
                                    shard.work.ffn_hidden.base(),
                                    shard.work.sub_part.base(),
                                    shard.work.sub_out.base(),
                                )?;
                            } else {
                                let item = [as_linear(down, shard.work.ffn_hidden.base(), dst)];
                                shard.gpu.muse_wmma_linears(&item, n as u64, down.cols, w, &shard.work.scratch)?;
                            }
                            continue;
                        }
                        let items = [
                            as_linear(gate, shard.work.normed.base(), shard.work.ffn_gate.base()),
                            as_linear(up, shard.work.normed.base(), shard.work.ffn_up.base()),
                        ];
                        if hip_wmma || (n > MAX_VERIFY_ROWS && half) {
                            shard.gpu.muse_wmma_linears(&items, n as u64, w, shard.ffn_share as u64, &shard.work.scratch)?;
                        } else {
                            shard.gpu.linears(&items, n as u64, w, shard.ffn_share as u64, &shard.work.scratch)?;
                        }
                        let down_q8_prefill = n > MAX_VERIFY_ROWS
                            && half
                            && prefill_q8_enabled()
                            && matches!(down.kind, 8 | 12 | 13 | 14 | 23)
                            && down.cols % 256 == 0;
                        let down_small_hip_wmma = cfg!(feature = "hip")
                            && n > MAX_VERIFY_ROWS
                            && n <= 64
                            && half
                            && !down_q8_prefill
                            && hip_target_wmma_enabled()
                            && matches!(down.kind, 8 | 12 | 13 | 14 | 23)
                            && down.cols % 256 == 0;
                        if n > MAX_VERIFY_ROWS && half && !down_q8_prefill && !down_small_hip_wmma {
                            shard.gpu.muse_swiglu_half(
                                shard.work.ffn_gate.base(),
                                shard.work.ffn_up.base(),
                                n as u64,
                                shard.ffn_share as u64,
                                shard.work.ffn_hidden.base(),
                            )?;
                            shard.gpu.linear_gemm_half(
                                &down.buffer,
                                down.kind,
                                down.rows,
                                down.cols,
                                0,
                                shard.work.ffn_hidden.base(),
                                n as u64,
                                dst,
                                w,
                                &shard.work.scratch,
                            )?;
                            add_lora(&mut shard.gpu, shard.layers[l].lora_ffn_down.as_ref(), shard.lora_t.as_ref(), shard.work.ffn_hidden.base() as P, true, n, w, dst)?;
                        } else if let (true, false, Some(site)) = (hip_wmma, down_q8_prefill, shard.layers[l].lora_ffn_down.as_ref()) {
                            let lora_t = shard.lora_t.as_ref().ok_or("missing LoRA projection buffer")?;
                            shard.gpu.muse_swiglu_lora_a(
                                shard.work.ffn_gate.base() as P,
                                shard.work.ffn_up.base() as P,
                                n as u64,
                                shard.ffn_share as u64,
                                site.a.base() as P,
                                site.rank,
                                shard.work.ffn_hidden.base(),
                                lora_t.base(),
                            )?;
                            if use_part {
                                shard.gpu.muse_wmma_linear_send_lora(
                                    0,
                                    &down.buffer,
                                    down.kind,
                                    down.rows,
                                    down.cols,
                                    shard.work.ffn_hidden.base(),
                                    n as u64,
                                    shard.work.sub_part.base(),
                                    site.b.base() as P,
                                    lora_t.base() as P,
                                    site.rank,
                                    &shard.work.scratch,
                                )?;
                            } else {
                                shard.gpu.muse_wmma_linear_lora(
                                    &down.buffer,
                                    down.kind,
                                    down.rows,
                                    down.cols,
                                    shard.work.ffn_hidden.base(),
                                    n as u64,
                                    dst,
                                    site.b.base() as P,
                                    lora_t.base() as P,
                                    site.rank,
                                    &shard.work.scratch,
                                )?;
                            }
                        } else if down_q8_prefill && !down_lora {
                            let fused_done = shard.gpu.muse_swiglu_q8_linear(
                                shard.work.ffn_gate.base() as P,
                                shard.work.ffn_up.base() as P,
                                &down.buffer,
                                down.kind,
                                down.rows,
                                down.cols,
                                n as u64,
                                dst,
                                w,
                                &shard.work.scratch,
                            )?;
                            if !fused_done {
                                shard.gpu.swiglu(
                                    shard.work.ffn_gate.base(),
                                    shard.work.ffn_up.base(),
                                    n as u64,
                                    shard.ffn_share as u64,
                                    0.0,
                                    None,
                                    shard.work.ffn_hidden.base(),
                                )?;
                                let item = [as_linear(down, shard.work.ffn_hidden.base(), dst)];
                                shard.gpu.muse_wmma_linears(&item, n as u64, down.cols, w, &shard.work.scratch)?;
                            }
                        } else {
                            shard.gpu.swiglu(
                                shard.work.ffn_gate.base(),
                                shard.work.ffn_up.base(),
                                n as u64,
                                shard.ffn_share as u64,
                                0.0,
                                None,
                                shard.work.ffn_hidden.base(),
                            )?;
                            if down_q8_prefill || down_small_hip_wmma {
                                let item = [as_linear(down, shard.work.ffn_hidden.base(), dst)];
                                shard.gpu.muse_wmma_linears(&item, n as u64, down.cols, w, &shard.work.scratch)?;
                                add_lora(&mut shard.gpu, shard.layers[l].lora_ffn_down.as_ref(), shard.lora_t.as_ref(), shard.work.ffn_hidden.base() as P, false, n, w, dst)?;
                            } else if use_part {
                                let fused_send = n <= 8 || (matches!(down.kind, 8 | 12 | 13 | 14 | 23) && down.cols % 256 == 0);
                                if let Some(site) = shard.layers[l].lora_ffn_down.as_ref() {
                                    let lora_t = shard.lora_t.as_ref().ok_or("missing LoRA projection buffer")?;
                                    linear_opt(&mut shard.gpu, down, shard.work.ffn_hidden.base(), down.cols, n as u64, shard.work.sub_part.base(), w, &shard.work.scratch, half)?;
                                    shard.gpu.muse_lora_add_send(
                                        0,
                                        shard.work.ffn_hidden.base() as P,
                                        false,
                                        n as u64,
                                        site.cols,
                                        site.a.base() as P,
                                        site.b.base() as P,
                                        site.rank,
                                        w,
                                        shard.work.sub_part.base(),
                                        lora_t.base(),
                                    )?;
                                } else if hip_wmma {
                                    shard.gpu.muse_wmma_linear_send(
                                        0,
                                        &down.buffer,
                                        down.kind,
                                        down.rows,
                                        down.cols,
                                        shard.work.ffn_hidden.base(),
                                        n as u64,
                                        shard.work.sub_part.base(),
                                    )?;
                                } else if fused_send {
                                    shard.gpu.linear_send(
                                        0,
                                        &down.buffer,
                                        down.kind,
                                        down.rows,
                                        down.cols,
                                        shard.work.ffn_hidden.base(),
                                        n as u64,
                                        shard.work.sub_part.base(),
                                    )?;
                                } else {
                                    linear_opt(&mut shard.gpu, down, shard.work.ffn_hidden.base(), down.cols, n as u64, shard.work.sub_part.base(), w, &shard.work.scratch, half)?;
                                    shard.gpu.part_send(0, shard.work.sub_part.base() as P, n as u64, w, 0, w)?;
                                }
                            } else if n == 1 && multi && linked && self.hp.width <= 8192 && !down_lora {
                                shard.gpu.linear_link_sum_set(
                                    &down.buffer,
                                    down.kind,
                                    down.rows,
                                    down.cols,
                                    shard.work.ffn_hidden.base(),
                                    shard.work.sub_part.base(),
                                    shard.work.sub_out.base(),
                                )?;
                            } else if hip_wmma {
                                let item = [as_linear(down, shard.work.ffn_hidden.base(), dst)];
                                shard.gpu.muse_wmma_linears(&item, n as u64, down.cols, w, &shard.work.scratch)?;
                                add_lora(&mut shard.gpu, shard.layers[l].lora_ffn_down.as_ref(), shard.lora_t.as_ref(), shard.work.ffn_hidden.base() as P, false, n, w, dst)?;
                            } else {
                                linear_opt(&mut shard.gpu, down, shard.work.ffn_hidden.base(), down.cols, n as u64, dst, w, &shard.work.scratch, half)?;
                                add_lora(&mut shard.gpu, shard.layers[l].lora_ffn_down.as_ref(), shard.lora_t.as_ref(), shard.work.ffn_hidden.base() as P, false, n, w, dst)?;
                            }
                        }
                    }
                    LayerFfn::HostStaged {
                        gate_bytes,
                        up_off,
                        up_bytes,
                        down_off,
                        down_bytes,
                        gate_kind,
                        gate_rows,
                        gate_cols,
                        up_kind,
                        up_rows,
                        up_cols,
                        down_kind,
                        down_rows,
                        down_cols,
                        ..
                    } => {
                        let slot = ((l - host_ffn_start) & 1) as u32;
                        let stage = shard.ffn_stage.as_ref().ok_or("missing Muse-Glimmer DMA stage buffers")?;
                        shard.gpu.muse_dma_wait(slot)?;
                        // Immediately kick off next layer's DMA into the sibling ping-pong slot so it overlaps with this FFN + next Attention!
                        if l + 1 < self.hp.layers {
                            if let LayerFfn::HostStaged { pack: next_pack, total_bytes: next_bytes, .. } = &shard.layers[l + 1].ffn {
                                let next_slot = slot ^ 1;
                                shard.gpu.muse_dma_prefetch(&stage[next_slot as usize], next_pack, *next_bytes, next_slot)?;
                            }
                        }
                        let slot_buf = &stage[slot as usize];
                        let gate = Dense { buffer: slot_buf.slice(0, *gate_bytes), kind: *gate_kind, rows: *gate_rows, cols: *gate_cols };
                        let up = Dense { buffer: slot_buf.slice(*up_off, *up_bytes), kind: *up_kind, rows: *up_rows, cols: *up_cols };
                        let down = Dense { buffer: slot_buf.slice(*down_off, *down_bytes), kind: *down_kind, rows: *down_rows, cols: *down_cols };
                        let items = [
                            as_linear(&gate, shard.work.normed.base(), shard.work.ffn_gate.base()),
                            as_linear(&up, shard.work.normed.base(), shard.work.ffn_up.base()),
                        ];
                        if hip_wmma || (n > MAX_VERIFY_ROWS && half) {
                            shard.gpu.muse_wmma_linears(&items, n as u64, w, shard.ffn_share as u64, &shard.work.scratch)?;
                        } else {
                            shard.gpu.linears(&items, n as u64, w, shard.ffn_share as u64, &shard.work.scratch)?;
                        }
                        let down_q8_prefill = n > MAX_VERIFY_ROWS
                            && half
                            && prefill_q8_enabled()
                            && matches!(down.kind, 8 | 12 | 13 | 14 | 23)
                            && down.cols % 256 == 0;
                        let down_small_hip_wmma = cfg!(feature = "hip")
                            && n > MAX_VERIFY_ROWS
                            && n <= 64
                            && half
                            && !down_q8_prefill
                            && hip_target_wmma_enabled()
                            && matches!(down.kind, 8 | 12 | 13 | 14 | 23)
                            && down.cols % 256 == 0;
                        if n > MAX_VERIFY_ROWS && half && !down_q8_prefill && !down_small_hip_wmma {
                            shard.gpu.muse_swiglu_half(
                                shard.work.ffn_gate.base(),
                                shard.work.ffn_up.base(),
                                n as u64,
                                shard.ffn_share as u64,
                                shard.work.ffn_hidden.base(),
                            )?;
                            shard.gpu.linear_gemm_half(
                                &down.buffer,
                                down.kind,
                                down.rows,
                                down.cols,
                                0,
                                shard.work.ffn_hidden.base(),
                                n as u64,
                                dst,
                                w,
                                &shard.work.scratch,
                            )?;
                            add_lora(&mut shard.gpu, shard.layers[l].lora_ffn_down.as_ref(), shard.lora_t.as_ref(), shard.work.ffn_hidden.base() as P, true, n, w, dst)?;
                        } else if let (true, false, Some(site)) = (hip_wmma, down_q8_prefill, shard.layers[l].lora_ffn_down.as_ref()) {
                            let lora_t = shard.lora_t.as_ref().ok_or("missing LoRA projection buffer")?;
                            shard.gpu.muse_swiglu_lora_a(
                                shard.work.ffn_gate.base() as P,
                                shard.work.ffn_up.base() as P,
                                n as u64,
                                shard.ffn_share as u64,
                                site.a.base() as P,
                                site.rank,
                                shard.work.ffn_hidden.base(),
                                lora_t.base(),
                            )?;
                            if use_part {
                                shard.gpu.muse_wmma_linear_send_lora(
                                    0,
                                    &down.buffer,
                                    down.kind,
                                    down.rows,
                                    down.cols,
                                    shard.work.ffn_hidden.base(),
                                    n as u64,
                                    shard.work.sub_part.base(),
                                    site.b.base() as P,
                                    lora_t.base() as P,
                                    site.rank,
                                    &shard.work.scratch,
                                )?;
                            } else {
                                shard.gpu.muse_wmma_linear_lora(
                                    &down.buffer,
                                    down.kind,
                                    down.rows,
                                    down.cols,
                                    shard.work.ffn_hidden.base(),
                                    n as u64,
                                    dst,
                                    site.b.base() as P,
                                    lora_t.base() as P,
                                    site.rank,
                                    &shard.work.scratch,
                                )?;
                            }
                        } else if down_q8_prefill && !down_lora {
                            let fused_done = shard.gpu.muse_swiglu_q8_linear(
                                shard.work.ffn_gate.base() as P,
                                shard.work.ffn_up.base() as P,
                                &down.buffer,
                                down.kind,
                                down.rows,
                                down.cols,
                                n as u64,
                                dst,
                                w,
                                &shard.work.scratch,
                            )?;
                            if !fused_done {
                                shard.gpu.swiglu(
                                    shard.work.ffn_gate.base(),
                                    shard.work.ffn_up.base(),
                                    n as u64,
                                    shard.ffn_share as u64,
                                    0.0,
                                    None,
                                    shard.work.ffn_hidden.base(),
                                )?;
                                let item = [as_linear(&down, shard.work.ffn_hidden.base(), dst)];
                                shard.gpu.muse_wmma_linears(&item, n as u64, down.cols, w, &shard.work.scratch)?;
                            }
                        } else {
                            shard.gpu.swiglu(
                                shard.work.ffn_gate.base(),
                                shard.work.ffn_up.base(),
                                n as u64,
                                shard.ffn_share as u64,
                                0.0,
                                None,
                                shard.work.ffn_hidden.base(),
                            )?;
                            if down_q8_prefill || down_small_hip_wmma {
                                let item = [as_linear(&down, shard.work.ffn_hidden.base(), dst)];
                                shard.gpu.muse_wmma_linears(&item, n as u64, down.cols, w, &shard.work.scratch)?;
                                add_lora(&mut shard.gpu, shard.layers[l].lora_ffn_down.as_ref(), shard.lora_t.as_ref(), shard.work.ffn_hidden.base() as P, false, n, w, dst)?;
                            } else if use_part {
                                let fused_send = n <= 8 || (matches!(down.kind, 8 | 12 | 13 | 14 | 23) && down.cols % 256 == 0);
                                if let Some(site) = shard.layers[l].lora_ffn_down.as_ref() {
                                    let lora_t = shard.lora_t.as_ref().ok_or("missing LoRA projection buffer")?;
                                    linear_opt(&mut shard.gpu, &down, shard.work.ffn_hidden.base(), down.cols, n as u64, shard.work.sub_part.base(), w, &shard.work.scratch, half)?;
                                    shard.gpu.muse_lora_add_send(
                                        0,
                                        shard.work.ffn_hidden.base() as P,
                                        false,
                                        n as u64,
                                        site.cols,
                                        site.a.base() as P,
                                        site.b.base() as P,
                                        site.rank,
                                        w,
                                        shard.work.sub_part.base(),
                                        lora_t.base(),
                                    )?;
                                } else if hip_wmma {
                                    shard.gpu.muse_wmma_linear_send(
                                        0,
                                        &down.buffer,
                                        down.kind,
                                        down.rows,
                                        down.cols,
                                        shard.work.ffn_hidden.base(),
                                        n as u64,
                                        shard.work.sub_part.base(),
                                    )?;
                                } else if fused_send {
                                    shard.gpu.linear_send(
                                        0,
                                        &down.buffer,
                                        down.kind,
                                        down.rows,
                                        down.cols,
                                        shard.work.ffn_hidden.base(),
                                        n as u64,
                                        shard.work.sub_part.base(),
                                    )?;
                                } else {
                                    linear_opt(&mut shard.gpu, &down, shard.work.ffn_hidden.base(), down.cols, n as u64, shard.work.sub_part.base(), w, &shard.work.scratch, half)?;
                                    shard.gpu.part_send(0, shard.work.sub_part.base() as P, n as u64, w, 0, w)?;
                                }
                            } else if n == 1 && multi && linked && self.hp.width <= 8192 && !down_lora {
                                shard.gpu.linear_link_sum_set(
                                    &down.buffer,
                                    down.kind,
                                    down.rows,
                                    down.cols,
                                    shard.work.ffn_hidden.base(),
                                    shard.work.sub_part.base(),
                                    shard.work.sub_out.base(),
                                )?;
                            } else if hip_wmma {
                                let item = [as_linear(&down, shard.work.ffn_hidden.base(), dst)];
                                shard.gpu.muse_wmma_linears(&item, n as u64, down.cols, w, &shard.work.scratch)?;
                                add_lora(&mut shard.gpu, shard.layers[l].lora_ffn_down.as_ref(), shard.lora_t.as_ref(), shard.work.ffn_hidden.base() as P, false, n, w, dst)?;
                            } else {
                                linear_opt(&mut shard.gpu, &down, shard.work.ffn_hidden.base(), down.cols, n as u64, dst, w, &shard.work.scratch, half)?;
                                add_lora(&mut shard.gpu, shard.layers[l].lora_ffn_down.as_ref(), shard.lora_t.as_ref(), shard.work.ffn_hidden.base() as P, false, n, w, dst)?;
                            }
                        }
                        shard.gpu.muse_dma_release(slot)?;
                    }
                }
            }

            if multi && !use_part && !(n == 1 && linked && self.hp.width <= 8192 && !down_lora) {
                sum_shards(&mut self.shards, linked, link_cap, n, self.hp.width, half, |s| (s.work.sub_part.base() as P, s.work.sub_out.base()))?;
            }

            // 1c. Fused Post-FFN RMSNorm (`1e-8`) + residual add (+ next layer's Pre-attn RMSNorm,
            //     or final output_norm directly into head_in when decoding/verifying all rows).
            let has_next = l + 1 < self.hp.layers;
            let fuse_head_norm = !has_next && do_head && n <= MAX_VERIFY_ROWS && (all_logits || n == 1);
            for shard in &mut self.shards {
                let post_w = &shard.layers[l].post_ffw_norm;
                let pre = if has_next {
                    Some((&shard.layers[l + 1].attn_norm, self.hp.rms_eps, shard.work.normed.base()))
                } else if fuse_head_norm {
                    Some((&shard.output_norm, self.hp.rms_eps, shard.work.head_in.base()))
                } else {
                    None
                };
                if use_part {
                    shard.gpu.muse_post_add_pre_norm_part(
                        0,
                        shard.work.sub_part.base(),
                        post_w,
                        self.hp.post_norm_eps,
                        shard.work.x.base(),
                        pre,
                        n as u64,
                        w,
                    )?;
                } else {
                    shard.gpu.muse_post_add_pre_norm(
                        shard.work.sub_out.base(),
                        post_w,
                        self.hp.post_norm_eps,
                        shard.work.x.base(),
                        pre,
                        n as u64,
                        w,
                    )?;
                }
            }
        }

        // 2. Final output_norm (`1e-5`) -> lm_head.
        if do_head {
            let head_norm_fused = end_layer == self.hp.layers && n <= MAX_VERIFY_ROWS && (all_logits || n == 1);
            self.run_head(n, all_logits, head_norm_fused)
        } else {
            Ok(())
        }
    }

    fn run_head(&mut self, n: usize, all_logits: bool, head_norm_fused: bool) -> Result<()> {
        let w = self.hp.width as u64;
        let half = self.settings.half_gemm;
        let (out_first, out_rows) = if all_logits { (0usize, n) } else { (n - 1, 1usize) };
        for shard in &mut self.shards {
            if !head_norm_fused {
                let x_slice = shard.work.x.at(out_first * self.hp.width);
                shard.gpu.rms_norm(
                    x_slice,
                    &shard.output_norm,
                    out_rows as u64,
                    w,
                    self.hp.rms_eps,
                    shard.work.head_in.base(),
                )?;
            }
            if half && out_rows <= MAX_VERIFY_ROWS && hip_target_wmma_enabled() {
                let lm_item = [as_linear(&shard.output, shard.work.head_in.base(), shard.work.logits.base())];
                shard.gpu.muse_wmma_linears(&lm_item, out_rows as u64, w, shard.output.rows, &shard.work.scratch)?;
            } else {
                linear_opt(
                    &mut shard.gpu,
                    &shard.output,
                    shard.work.head_in.base(),
                    w,
                    out_rows as u64,
                    shard.work.logits.base(),
                    shard.output.rows,
                    &shard.work.scratch,
                    half,
                )?;
            }
        }
        Ok(())
    }

    pub fn lineage(&self) -> u64 {
        self.lineage
    }

    pub fn history(&self) -> &[u32] {
        &self.history
    }

    pub fn snapshot(&mut self) -> Result<Snapshot> {
        self.snapshot_at_with_base(self.position, None)
    }

    /// Snapshot the exact KV state at `capture_pos <= self.position`.
    pub fn snapshot_at(&mut self, capture_pos: usize) -> Result<Snapshot> {
        self.snapshot_at_with_base(capture_pos, None)
    }

    /// Snapshot the exact KV state at `capture_pos <= self.position`, incrementally reusing
    /// unchanged `Arc<Vec<u8>>` Full-layer pages and overlapping SWA window rows from `base`
    /// whenever `base` is an exact same-lineage prefix of `self.history[..capture_pos]`.
    /// Cuts multi-turn 65K-262K checkpoint PCIe D2H from hundreds of MB down to ~1 MB!
    pub fn snapshot_at_with_base(&mut self, capture_pos: usize, base: Option<&Snapshot>) -> Result<Snapshot> {
        if capture_pos > self.position {
            return Err(format!("muse-glimmer snapshot_at {capture_pos} exceeds position {}", self.position));
        }
        if self.position - capture_pos > self.settings.batch {
            return Err(format!(
                "muse-glimmer snapshot_at lag {} exceeds batch {}",
                self.position - capture_pos,
                self.settings.batch
            ));
        }
        // Sync DFlash2 active slot and flush any deferred prefill tap into DFlash2's KV ring before snapshotting (S1-3).
        self.sync_dflash_slot();
        self.flush_active_pending()?;
        // Verify TP=2 links after flush: `run_ingest_body` uses PartLink/Link for trailing chunks <= 16 rows.
        // If a link void occurred, invalidate the tainted DFlash2 ring and snapshot with `dflash: None`
        // rather than persisting corrupt drafter KV into checkpoints or base-page reuse chains.
        let dflash_links_ok = if self.dflash.is_some() && self.shards.len() > 1 {
            match self.check_links(self.part_linked, self.linked) {
                Ok(()) => true,
                Err(err) if err.contains(crate::arch::served::PART_LINK_VOID_SUFFIX) => {
                    if let Some(df) = self.dflash.as_mut() {
                        df.reset(self.position);
                    }
                    false
                }
                Err(err) => return Err(err),
            }
        } else {
            true
        };
        let base = base.filter(|b| {
            b.lineage != 0
                && b.lineage == self.lineage
                && b.position <= capture_pos
                && b.kv.len() == self.shards.len()
                && self.history.len() >= b.position
                && self.history[..b.position] == b.history
        });

        enum StagedLayer {
            Swa {
                start_pos: usize,
                rows: usize,
                cache_rows: usize,
                row_bytes: usize,
                first_page: usize,
                reused_k: Vec<Arc<Vec<u8>>>,
                reused_v: Vec<Arc<Vec<u8>>>,
                /// `(page_buf, d2h_seq_pos, d2h_rows, dst_byte_off)`
                new_pages_k: Vec<(Vec<u8>, usize, usize, usize)>,
                new_pages_v: Vec<(Vec<u8>, usize, usize, usize)>,
                tail_k: Vec<u8>,
                tail_v: Vec<u8>,
                tail_d2h_pos: usize,
                tail_d2h_rows: usize,
                tail_dst_off: usize,
            },
            Full {
                reused_k: Vec<Arc<Vec<u8>>>,
                reused_v: Vec<Arc<Vec<u8>>>,
                /// `(page_index, buf, copy_start_row, copy_rows, dst_byte_off)`
                new_pages_k: Vec<(usize, Vec<u8>, usize, usize, usize)>,
                new_pages_v: Vec<(usize, Vec<u8>, usize, usize, usize)>,
                tail_k: Vec<u8>,
                tail_v: Vec<u8>,
                tail_d2h_row: usize,
                tail_d2h_rows: usize,
                tail_dst_off: usize,
                total_bytes: usize,
            },
        }

        let mut staged: Vec<Vec<StagedLayer>> = Vec::with_capacity(self.shards.len());
        for (si, shard) in self.shards.iter().enumerate() {
            let mut per_layer = Vec::with_capacity(self.hp.layers);
            for l in 0..self.hp.layers {
                let cache = &shard.kv[l];
                let row_b = shard.kv_share * if cache.kv_q8 { KV_Q8_HEAD_BYTES } else { self.hp.head_dim * 2 };
                if cache.is_ring {
                    let win = self.hp.sliding_window.min(cache.rows);
                    let rows = capture_pos.min(win);
                    let start_pos = capture_pos - rows;
                    let page_bytes = SWA_PAGE_ROWS * row_b;
                    let first_page = start_pos / SWA_PAGE_ROWS;
                    let end_page = capture_pos / SWA_PAGE_ROWS;
                    let tail_rows = capture_pos % SWA_PAGE_ROWS;
                    let tail_bytes = tail_rows * row_b;

                    let base_swa = base.and_then(|b| match (&b.kv[si][l].0, &b.kv[si][l].1) {
                        (
                            LayerKv::SwaPaged {
                                start_pos: bsp,
                                row_bytes: brb,
                                first_page: bfp,
                                pages: bpk,
                                tail: btk,
                                ..
                            },
                            LayerKv::SwaPaged { pages: bpv, tail: btv, .. },
                        ) if *brb == row_b && *bsp <= start_pos && bpk.len() == bpv.len() && btk.len() == btv.len() => {
                            Some((b.position, *bfp, bpk, btk, bpv, btv))
                        }
                        _ => None,
                    });

                    let mut reused_k = Vec::with_capacity(end_page.saturating_sub(first_page));
                    let mut reused_v = Vec::with_capacity(end_page.saturating_sub(first_page));
                    let mut next_page = first_page;
                    if let Some((_, bfp, bpk, _, bpv, _)) = base_swa {
                        let b_end_page = bfp + bpk.len();
                        if first_page >= bfp && first_page <= b_end_page {
                            let reuse_end = end_page.min(b_end_page);
                            for p in first_page..reuse_end {
                                reused_k.push(Arc::clone(&bpk[p - bfp]));
                                reused_v.push(Arc::clone(&bpv[p - bfp]));
                            }
                            next_page = reuse_end;
                        }
                    }

                    let mut new_pages_k = Vec::with_capacity(end_page.saturating_sub(next_page));
                    let mut new_pages_v = Vec::with_capacity(end_page.saturating_sub(next_page));
                    for p in next_page..end_page {
                        let p_start = p * SWA_PAGE_ROWS;
                        let p_end = p_start + SWA_PAGE_ROWS;
                        let need_lo = start_pos.max(p_start);
                        let mut pk = alloc_uninit_bytes(page_bytes);
                        let mut pv = alloc_uninit_bytes(page_bytes);
                        // Zero any unused leading rows `< start_pos` in the first partial page so no uninit bytes leak.
                        if need_lo > p_start {
                            let pad = (need_lo - p_start) * row_b;
                            pk[..pad].fill(0);
                            pv[..pad].fill(0);
                        }
                        let (d2h_pos, d2h_rows, dst_off) = if let Some((b_pos, bfp, bpk, btk, _, btv)) = base_swa {
                            let b_end_page = bfp + bpk.len();
                            if p == b_end_page && !btk.is_empty() && b_pos > need_lo && btk.len() <= page_bytes {
                                let copy_lo = need_lo - p_start;
                                let copy_hi = (b_pos - p_start).min(btk.len() / row_b);
                                let off = copy_lo * row_b;
                                let len = copy_hi.saturating_sub(copy_lo) * row_b;
                                if len > 0 {
                                    // SAFETY: `btk`/`btv` and `pk`/`pv` are non-overlapping and in bounds.
                                    unsafe {
                                        std::ptr::copy_nonoverlapping(btk.as_ptr().add(off), pk.as_mut_ptr().add(off), len);
                                        std::ptr::copy_nonoverlapping(btv.as_ptr().add(off), pv.as_mut_ptr().add(off), len);
                                    }
                                }
                                let rem_start = p_start + copy_hi;
                                (rem_start, p_end - rem_start, copy_hi * row_b)
                            } else {
                                (need_lo, p_end - need_lo, (need_lo - p_start) * row_b)
                            }
                        } else {
                            (need_lo, p_end - need_lo, (need_lo - p_start) * row_b)
                        };
                        new_pages_k.push((pk, d2h_pos, d2h_rows, dst_off));
                        new_pages_v.push((pv, d2h_pos, d2h_rows, dst_off));
                    }

                    let mut tail_k = alloc_uninit_bytes(tail_bytes);
                    let mut tail_v = alloc_uninit_bytes(tail_bytes);
                    let tail_base = end_page * SWA_PAGE_ROWS;
                    let (tail_d2h_pos, tail_d2h_rows, tail_dst_off) = if tail_rows == 0 || rows == 0 {
                        (capture_pos, 0, 0)
                    } else {
                        let need_lo = start_pos.max(tail_base);
                        if need_lo > tail_base {
                            let pad = (need_lo - tail_base) * row_b;
                            tail_k[..pad].fill(0);
                            tail_v[..pad].fill(0);
                        }
                        if let Some((b_pos, bfp, bpk, btk, _, btv)) = base_swa {
                            let b_end_page = bfp + bpk.len();
                            if b_end_page == end_page && !btk.is_empty() && b_pos > need_lo && btk.len() <= tail_bytes {
                                let copy_lo = need_lo - tail_base;
                                let copy_hi = (b_pos - tail_base).min(btk.len() / row_b);
                                let off = copy_lo * row_b;
                                let len = copy_hi.saturating_sub(copy_lo) * row_b;
                                if len > 0 {
                                    // SAFETY: `btk`/`btv` and `tail_k`/`tail_v` are non-overlapping and in bounds.
                                    unsafe {
                                        std::ptr::copy_nonoverlapping(btk.as_ptr().add(off), tail_k.as_mut_ptr().add(off), len);
                                        std::ptr::copy_nonoverlapping(btv.as_ptr().add(off), tail_v.as_mut_ptr().add(off), len);
                                    }
                                }
                                let rem_start = tail_base + copy_hi;
                                (rem_start, capture_pos - rem_start, copy_hi * row_b)
                            } else {
                                (need_lo, capture_pos - need_lo, (need_lo - tail_base) * row_b)
                            }
                        } else {
                            (need_lo, capture_pos - need_lo, (need_lo - tail_base) * row_b)
                        }
                    };
                    per_layer.push(StagedLayer::Swa {
                        start_pos,
                        rows,
                        cache_rows: cache.rows,
                        row_bytes: row_b,
                        first_page,
                        reused_k,
                        reused_v,
                        new_pages_k,
                        new_pages_v,
                        tail_k,
                        tail_v,
                        tail_d2h_pos,
                        tail_d2h_rows,
                        tail_dst_off,
                    });
                } else {
                    let page_bytes = FULL_PAGE_ROWS * row_b;
                    let full_pages = capture_pos / FULL_PAGE_ROWS;
                    let tail_rows = capture_pos % FULL_PAGE_ROWS;
                    let tail_bytes = tail_rows * row_b;
                    let total_bytes = capture_pos * row_b;

                    let base_paged = base.and_then(|b| match (&b.kv[si][l].0, &b.kv[si][l].1) {
                        (
                            LayerKv::Paged { pages: bpk, tail: btk, .. },
                            LayerKv::Paged { pages: bpv, tail: btv, .. },
                        ) if bpk.len() == bpv.len() && btk.len() == btv.len() => Some((b.position, bpk, btk, bpv, btv)),
                        _ => None,
                    });

                    let mut reused_k = Vec::with_capacity(full_pages);
                    let mut reused_v = Vec::with_capacity(full_pages);
                    let prev_full = if let Some((_, bpk, _, bpv, _)) = base_paged {
                        let keep = bpk.len().min(full_pages);
                        for p in 0..keep {
                            reused_k.push(Arc::clone(&bpk[p]));
                            reused_v.push(Arc::clone(&bpv[p]));
                        }
                        keep
                    } else {
                        0
                    };

                    let mut new_pages_k = Vec::with_capacity(full_pages - prev_full);
                    let mut new_pages_v = Vec::with_capacity(full_pages - prev_full);
                    for p in prev_full..full_pages {
                        let page_row0 = p * FULL_PAGE_ROWS;
                        let mut pk = alloc_uninit_bytes(page_bytes);
                        let mut pv = alloc_uninit_bytes(page_bytes);
                        let (copy_row0, copy_rows, dst_off) = if let Some((_, bpk, btk, _, btv)) = base_paged {
                            if p == bpk.len() && !btk.is_empty() && btk.len() <= page_bytes {
                                let b_tail_rows = btk.len() / row_b;
                                // SAFETY: `btk`/`btv` fit inside `pk`/`pv` and do not alias.
                                unsafe {
                                    std::ptr::copy_nonoverlapping(btk.as_ptr(), pk.as_mut_ptr(), btk.len());
                                    std::ptr::copy_nonoverlapping(btv.as_ptr(), pv.as_mut_ptr(), btv.len());
                                }
                                (page_row0 + b_tail_rows, FULL_PAGE_ROWS - b_tail_rows, btk.len())
                            } else {
                                (page_row0, FULL_PAGE_ROWS, 0)
                            }
                        } else {
                            (page_row0, FULL_PAGE_ROWS, 0)
                        };
                        new_pages_k.push((p, pk, copy_row0, copy_rows, dst_off));
                        new_pages_v.push((p, pv, copy_row0, copy_rows, dst_off));
                    }

                    let mut tail_k = alloc_uninit_bytes(tail_bytes);
                    let mut tail_v = alloc_uninit_bytes(tail_bytes);
                    let (tail_d2h_row, tail_d2h_rows, tail_dst_off) = if tail_rows == 0 {
                        (capture_pos, 0, 0)
                    } else if let Some((b_pos, bpk, btk, _, btv)) = base_paged {
                        if bpk.len() == full_pages && !btk.is_empty() && btk.len() <= tail_bytes {
                            // SAFETY: `btk`/`btv` fit inside `tail_k`/`tail_v` and do not alias.
                            unsafe {
                                std::ptr::copy_nonoverlapping(btk.as_ptr(), tail_k.as_mut_ptr(), btk.len());
                                std::ptr::copy_nonoverlapping(btv.as_ptr(), tail_v.as_mut_ptr(), btv.len());
                            }
                            (b_pos, capture_pos - b_pos, btk.len())
                        } else {
                            (full_pages * FULL_PAGE_ROWS, tail_rows, 0)
                        }
                    } else {
                        (full_pages * FULL_PAGE_ROWS, tail_rows, 0)
                    };

                    per_layer.push(StagedLayer::Full {
                        reused_k,
                        reused_v,
                        new_pages_k,
                        new_pages_v,
                        tail_k,
                        tail_v,
                        tail_d2h_row,
                        tail_d2h_rows,
                        tail_dst_off,
                        total_bytes,
                    });
                }
            }
            staged.push(per_layer);
        }

        let mut staged_df: Option<(usize, usize, Vec<Vec<StagedRingWindow>>)> = if dflash_links_ok {
            self.dflash.as_ref().map(|df| {
                let df_win = df.hp.sliding_window;
                let floor = df.ring_end.saturating_sub(df_win);
                let df_end = df.ring_end.min(capture_pos);
                let df_begin = df.ring_begin.max(floor).min(df_end);
                let base_df = base.and_then(|b| b.dflash.as_ref()).filter(|bdf| {
                    bdf.kv.len() == df.shards.len()
                        && bdf.ring_begin <= df_begin
                        && bdf.ring_end >= df_begin
                        && bdf.ring_end <= df_end
                });
                let mut per_shard = Vec::with_capacity(df.shards.len());
                for si in 0..df.shards.len() {
                    let df_kv_share = df.hp.kv_heads / df.shards.len().max(1);
                    let row_b = df_kv_share * df.hp.head_dim * 2;
                    let mut layers = Vec::with_capacity(df.hp.layers);
                    for l in 0..df.hp.layers {
                        let base_kv = base_df.and_then(|bdf| {
                            let (bk, bv) = bdf.kv.get(si)?.get(l)?;
                            Some((bdf.ring_end, bk, bv))
                        });
                        layers.push(stage_ring_window(df_begin, df_end, df_win, row_b, base_kv));
                    }
                    per_shard.push(layers);
                }
                (df_begin, df_end, per_shard)
            })
        } else {
            None
        };

        // Queue async D2H transfers across ALL layers and ALL shards first, then sync every shard
        // unconditionally before returning so no in-flight DMA can outlive `staged` even on error.
        let mut queue_res: Result<()> = Ok(());
        let mut any_queued = false;
        let df_ref = self.dflash.as_ref();
        let pool_ref = self.paged_pool.as_ref();
        let active_slot_id = self.active_slot;
        for (si, shard) in self.shards.iter_mut().enumerate() {
            let mut dev_ptrs = Vec::with_capacity(self.hp.layers * 4 + 32);
            let mut host_ptrs = Vec::with_capacity(self.hp.layers * 4 + 32);
            let mut sizes = Vec::with_capacity(self.hp.layers * 4 + 32);
            for (l, layer) in staged[si].iter_mut().enumerate() {
                let cache = &shard.kv[l];
                let row_b = shard.kv_share * if cache.kv_q8 { KV_Q8_HEAD_BYTES } else { self.hp.head_dim * 2 };
                let k_base = cache.k.base() as *const u8;
                let v_base = cache.v.base() as *const u8;
                match layer {
                    StagedLayer::Swa {
                        new_pages_k,
                        new_pages_v,
                        tail_k,
                        tail_v,
                        tail_d2h_pos,
                        tail_d2h_rows,
                        tail_dst_off,
                        cache_rows,
                        ..
                    } => {
                        let cr = *cache_rows;
                        let mut queue_ring = |seq_pos: usize, nrows: usize, dst_off: usize, kd: &mut [u8], vd: &mut [u8]| {
                            if nrows == 0 {
                                return;
                            }
                            let slot0 = seq_pos % cr;
                            let first_rows = (cr - slot0).min(nrows);
                            let first_bytes = first_rows * row_b;
                            let second_rows = nrows - first_rows;
                            let second_bytes = second_rows * row_b;
                            // SAFETY: byte offsets lie within allocated GPU ring and host page/tail buffers.
                            unsafe {
                                dev_ptrs.push(k_base.add(slot0 * row_b) as P);
                                host_ptrs.push(kd.as_mut_ptr().add(dst_off) as M);
                                sizes.push(first_bytes as u64);
                                dev_ptrs.push(v_base.add(slot0 * row_b) as P);
                                host_ptrs.push(vd.as_mut_ptr().add(dst_off) as M);
                                sizes.push(first_bytes as u64);
                                if second_bytes > 0 {
                                    dev_ptrs.push(k_base as P);
                                    host_ptrs.push(kd.as_mut_ptr().add(dst_off + first_bytes) as M);
                                    sizes.push(second_bytes as u64);
                                    dev_ptrs.push(v_base as P);
                                    host_ptrs.push(vd.as_mut_ptr().add(dst_off + first_bytes) as M);
                                    sizes.push(second_bytes as u64);
                                }
                            }
                        };
                        for ((pk, pos, nrows, dst_off), (pv, _, _, _)) in
                            new_pages_k.iter_mut().zip(new_pages_v.iter_mut())
                        {
                            queue_ring(*pos, *nrows, *dst_off, pk, pv);
                        }
                        queue_ring(*tail_d2h_pos, *tail_d2h_rows, *tail_dst_off, tail_k, tail_v);
                    }
                    StagedLayer::Full {
                        new_pages_k,
                        new_pages_v,
                        tail_k,
                        tail_v,
                        tail_d2h_row,
                        tail_d2h_rows,
                        tail_dst_off,
                        ..
                    } => {
                        let slot_id = active_slot_id;
                        let mut queue_full_d2h = |row0: usize, nrows: usize, dst_off: usize, kd: &mut [u8], vd: &mut [u8]| -> Result<()> {
                            if nrows == 0 {
                                return Ok(());
                            }
                            if let Some(pool) = pool_ref {
                                // Contiguous-page DMA coalescing for SharedPaged Full layers.
                                for run in pool.coalesced_runs(slot_id, row0, row0 + nrows)? {
                                    let rel = run.logical_row_start - row0;
                                    let nbytes = run.rows * row_b;
                                    // SAFETY: physical runs & host slices lie within allocated GPU/host buffers.
                                    unsafe {
                                        dev_ptrs.push(k_base.add(run.phys_row_start * row_b) as P);
                                        host_ptrs.push(kd.as_mut_ptr().add(dst_off + rel * row_b) as M);
                                        sizes.push(nbytes as u64);
                                        dev_ptrs.push(v_base.add(run.phys_row_start * row_b) as P);
                                        host_ptrs.push(vd.as_mut_ptr().add(dst_off + rel * row_b) as M);
                                        sizes.push(nbytes as u64);
                                    }
                                }
                            } else {
                                let nbytes = nrows * row_b;
                                // SAFETY: byte offsets lie within GPU KV buffer and allocated host buffer.
                                unsafe {
                                    dev_ptrs.push(k_base.add(row0 * row_b) as P);
                                    host_ptrs.push(kd.as_mut_ptr().add(dst_off) as M);
                                    sizes.push(nbytes as u64);
                                    dev_ptrs.push(v_base.add(row0 * row_b) as P);
                                    host_ptrs.push(vd.as_mut_ptr().add(dst_off) as M);
                                    sizes.push(nbytes as u64);
                                }
                            }
                            Ok(())
                        };
                        for ((_, pk, row0, nrows, dst_off), (_, pv, _, _, _)) in
                            new_pages_k.iter_mut().zip(new_pages_v.iter_mut())
                        {
                            if let Err(err) = queue_full_d2h(*row0, *nrows, *dst_off, pk, pv) {
                                queue_res = Err(err);
                                break;
                            }
                        }
                        if queue_res.is_ok() {
                            if let Err(err) = queue_full_d2h(*tail_d2h_row, *tail_d2h_rows, *tail_dst_off, tail_k, tail_v) {
                                queue_res = Err(err);
                            }
                        }
                    }
                }
                if queue_res.is_err() {
                    break;
                }
            }
            if queue_res.is_err() {
                break;
            }
            if let (Some(df), Some((_, _, df_shards))) = (df_ref, staged_df.as_mut()) {
                for (l, ring) in df_shards[si].iter_mut().enumerate() {
                    if ring.rows == 0 {
                        continue;
                    }
                    let (k_buf, v_buf) = df.layer_ring_buffers(si, l);
                    let k_base = k_buf.base() as *const u8;
                    let v_base = v_buf.base() as *const u8;
                    let cr = ring.cache_rows;
                    let row_b = ring.row_bytes;
                    let mut queue_ring = |seq_pos: usize, nrows: usize, dst_off: usize, kd: &mut [u8], vd: &mut [u8]| {
                        if nrows == 0 {
                            return;
                        }
                        let slot0 = seq_pos % cr;
                        let first_rows = (cr - slot0).min(nrows);
                        let first_bytes = first_rows * row_b;
                        let second_bytes = (nrows - first_rows) * row_b;
                        // SAFETY: byte offsets lie within allocated GPU DFlash2 ring and host buffers.
                        unsafe {
                            dev_ptrs.push(k_base.add(slot0 * row_b) as P);
                            host_ptrs.push(kd.as_mut_ptr().add(dst_off) as M);
                            sizes.push(first_bytes as u64);
                            dev_ptrs.push(v_base.add(slot0 * row_b) as P);
                            host_ptrs.push(vd.as_mut_ptr().add(dst_off) as M);
                            sizes.push(first_bytes as u64);
                            if second_bytes > 0 {
                                dev_ptrs.push(k_base as P);
                                host_ptrs.push(kd.as_mut_ptr().add(dst_off + first_bytes) as M);
                                sizes.push(second_bytes as u64);
                                dev_ptrs.push(v_base as P);
                                host_ptrs.push(vd.as_mut_ptr().add(dst_off + first_bytes) as M);
                                sizes.push(second_bytes as u64);
                            }
                        }
                    };
                    for ((pk, pos, nrows, dst_off), (pv, _, _, _)) in
                        ring.new_pages_k.iter_mut().zip(ring.new_pages_v.iter_mut())
                    {
                        queue_ring(*pos, *nrows, *dst_off, pk, pv);
                    }
                    queue_ring(ring.tail_d2h_pos, ring.tail_d2h_rows, ring.tail_dst_off, &mut ring.tail_k, &mut ring.tail_v);
                }
            }
            if !sizes.is_empty() {
                any_queued = true;
                // SAFETY: `staged` and `staged_df` stay allocated and unaliased until all shard syncs complete below.
                if let Err(err) = unsafe {
                    shard.gpu.muse_kv_transfer_batch(&dev_ptrs, &host_ptrs, &sizes, true, false)
                } {
                    queue_res = Err(err);
                    break;
                }
            }
        }
        let mut sync_res: Result<()> = Ok(());
        if any_queued {
            for shard in &mut self.shards {
                // SAFETY: empty batch sync only waits for previously queued transfers.
                if let Err(err) = unsafe { shard.gpu.muse_kv_transfer_batch(&[], &[], &[], true, true) } {
                    if sync_res.is_ok() {
                        sync_res = Err(err);
                    }
                }
            }
        }
        queue_res?;
        sync_res?;

        let mut kv: Vec<Vec<(LayerKv, LayerKv)>> = Vec::with_capacity(staged.len());
        for shard_layers in staged {
            let mut per_layer = Vec::with_capacity(shard_layers.len());
            for layer in shard_layers {
                match layer {
                    StagedLayer::Swa {
                        start_pos,
                        rows,
                        row_bytes,
                        first_page,
                        mut reused_k,
                        mut reused_v,
                        new_pages_k,
                        new_pages_v,
                        tail_k,
                        tail_v,
                        ..
                    } => {
                        for (pk, _, _, _) in new_pages_k {
                            reused_k.push(Arc::new(pk));
                        }
                        for (pv, _, _, _) in new_pages_v {
                            reused_v.push(Arc::new(pv));
                        }
                        per_layer.push((
                            LayerKv::SwaPaged {
                                start_pos,
                                rows,
                                row_bytes,
                                first_page,
                                pages: reused_k,
                                tail: tail_k,
                            },
                            LayerKv::SwaPaged {
                                start_pos,
                                rows,
                                row_bytes,
                                first_page,
                                pages: reused_v,
                                tail: tail_v,
                            },
                        ));
                    }
                    StagedLayer::Full {
                        mut reused_k,
                        mut reused_v,
                        new_pages_k,
                        new_pages_v,
                        tail_k,
                        tail_v,
                        total_bytes,
                        ..
                    } => {
                        for (_, pk, _, _, _) in new_pages_k {
                            reused_k.push(Arc::new(pk));
                        }
                        for (_, pv, _, _, _) in new_pages_v {
                            reused_v.push(Arc::new(pv));
                        }
                        per_layer.push((
                            LayerKv::Paged { pages: reused_k, tail: tail_k, total_bytes },
                            LayerKv::Paged { pages: reused_v, tail: tail_v, total_bytes },
                        ));
                    }
                }
            }
            kv.push(per_layer);
        }
        let dflash = staged_df.map(|(ring_begin, ring_end, df_shards)| {
            let mut df_kv = Vec::with_capacity(df_shards.len());
            for shard_rings in df_shards {
                let mut per_layer = Vec::with_capacity(shard_rings.len());
                for ring in shard_rings {
                    per_layer.push(ring.into_layer_kv());
                }
                df_kv.push(per_layer);
            }
            DFlashSnapshot { ring_begin, ring_end, kv: df_kv }
        });
        Ok(Snapshot {
            lineage: self.lineage,
            position: capture_pos,
            history: self.history[..capture_pos].to_vec(),
            kv,
            dflash,
            kv_q8: self.settings.kv_q8,
            lora_sig: self.lora_signature(),
            images: images_in_prefix(&self.images, capture_pos, self.hp.width),
        })
    }

    pub fn restore(&mut self, snap: &Snapshot) -> Result<()> {
        self.restore_impl(snap, None)
    }

    /// Snapshot-based CoW Prefix Sharing restore (`M3b`):
    /// Zero-copy shares the complete `floor(P/256)` Full-KV pages (`refcount++`) from `src_slot`
    /// into `self.active_slot`, allocates ONLY the 1 fractional tail page when `P % 256 > 0`
    /// (never calling `ensure_paged_write` over the shared `[0..floor(P/256)*256)` prefix), and
    /// restores ONLY the fractional Full tail + 39-layer SWA rings + DFlash2 rings from `snap`.
    /// On any error, rolls back `active_slot` cleanly (decrementing refcounts on shared pages and
    /// leaving `src_slot` intact).
    pub fn restore_ring_and_tail_with_shared_full(
        &mut self,
        snap: &Snapshot,
        src_slot: usize,
        shared_full_pages: usize,
    ) -> Result<()> {
        if self.slot_layout != SlotLayout::SharedPaged {
            return Err("muse-glimmer prefix sharing requires SharedPaged layout".into());
        }
        if src_slot == self.active_slot {
            return Err("muse-glimmer prefix sharing cannot share slot with itself".into());
        }
        let expected_pages = snap.position / super::paged_kv::MUSE_KV_PAGE_SIZE;
        if shared_full_pages == 0 || shared_full_pages != expected_pages {
            return Err(format!(
                "muse-glimmer prefix sharing page count mismatch: got {shared_full_pages}, expected {expected_pages}"
            ));
        }
        if snap.lineage == 0 || snap.kv_q8 != self.settings.kv_q8 || snap.lora_sig != self.lora_signature() {
            return Err("muse-glimmer prefix sharing snapshot metadata mismatch".into());
        }
        {
            let (src_lineage, src_pos, src_hist, src_images) = self
                .slot_snapshot_meta(src_slot)
                .ok_or("muse-glimmer prefix sharing source slot out of range")?;
            if src_lineage != snap.lineage
                || src_pos < snap.position
                || src_hist.len() < snap.position
                || src_hist[..snap.position] != snap.history[..]
                || !images_prefix_equal(src_images, &snap.images, snap.position, self.hp.width)
                || !images_prefix_equal(&self.images, &snap.images, snap.position, self.hp.width)
            {
                return Err("muse-glimmer prefix sharing source slot no longer matches snapshot".into());
            }
        }
        self.restore_impl(snap, Some((src_slot, shared_full_pages)))?;
        self.prefix_share_hits += 1;
        self.prefix_share_pages_saved += shared_full_pages as u64;
        Ok(())
    }

    fn restore_impl(&mut self, snap: &Snapshot, share: Option<(usize, usize)>) -> Result<()> {
        if snap.kv.len() != self.shards.len() {
            return Err("muse-glimmer snapshot shard count mismatch".into());
        }
        if snap.position > self.active_context_limit() {
            return Err("muse-glimmer snapshot position exceeds context".into());
        }
        for (si, shard_kv) in snap.kv.iter().enumerate() {
            if shard_kv.len() != self.hp.layers {
                return Err("muse-glimmer snapshot layer count mismatch".into());
            }
            let shard = &self.shards[si];
            for (l, (kb, vb)) in shard_kv.iter().enumerate() {
                let cache = &shard.kv[l];
                let row_b = shard.kv_share * if cache.kv_q8 { KV_Q8_HEAD_BYTES } else { self.hp.head_dim * 2 };
                let compact_expected = snap.position.min(self.hp.sliding_window.min(cache.rows)) * row_b;
                let legacy_expected = if cache.is_ring {
                    snap.position.min(cache.rows) * row_b
                } else {
                    snap.position * row_b
                };
                let ok = match kb {
                    LayerKv::SwaPaged { .. } => {
                        kb.len_bytes() == compact_expected && vb.len_bytes() == compact_expected
                    }
                    LayerKv::Raw(_) if cache.is_ring => {
                        (kb.len_bytes() == compact_expected || kb.len_bytes() == legacy_expected)
                            && vb.len_bytes() == kb.len_bytes()
                    }
                    LayerKv::Raw(_) | LayerKv::Paged { .. } => {
                        kb.len_bytes() == legacy_expected && vb.len_bytes() == legacy_expected
                    }
                };
                if !ok {
                    let expected = if cache.is_ring { compact_expected } else { legacy_expected };
                    return Err(format!(
                        "muse-glimmer snapshot layer {l} byte mismatch: got ({}, {}), expected {expected}",
                        kb.len_bytes(),
                        vb.len_bytes()
                    ));
                }
            }
        }

        let shared_rows = share.map_or(0, |(_, pages)| pages * super::paged_kv::MUSE_KV_PAGE_SIZE);
        let same_lineage = snap.lineage != 0 && snap.lineage == self.lineage;
        let prefix_intact = share.is_none()
            && same_lineage
            && self.position >= snap.position
            && self.history.len() >= snap.position
            && self.history[..snap.position] == snap.history;
        let need_swa_from = snap.position.saturating_sub(self.hp.sliding_window);
        let swa_intact = prefix_intact && self.swa_valid_from <= need_swa_from;
        let mut restored_swa_from: Option<usize> = None;

        // Validate optional DFlash2 ring snapshot compatibility and check whether VRAM rings are already intact.
        let df_compat = match (&self.dflash, &snap.dflash) {
            (Some(df), Some(dfs))
                if dfs.kv.len() == df.shards.len()
                    && dfs.ring_begin <= dfs.ring_end
                    && dfs.ring_end <= snap.position
                    && (dfs.ring_end - dfs.ring_begin) <= df.hp.sliding_window =>
            {
                let df_rows = dfs.ring_end - dfs.ring_begin;
                let df_kv_share = df.hp.kv_heads / df.shards.len().max(1);
                let expected = df_rows * df_kv_share * df.hp.head_dim * 2;
                let ok = dfs.kv.iter().all(|s| {
                    s.len() == df.hp.layers
                        && s.iter().all(|(k, v)| k.len_bytes() == expected && v.len_bytes() == expected)
                });
                if ok {
                    let df_floor = df.ring_end.saturating_sub(df.hp.sliding_window);
                    let df_intact = prefix_intact
                        && df.ring_begin <= dfs.ring_begin
                        && df_floor <= dfs.ring_begin
                        && df.ring_end >= dfs.ring_end;
                    Some((dfs.ring_begin, dfs.ring_end, df_intact))
                } else {
                    None
                }
            }
            _ => None,
        };

        // In SharedPaged mode:
        // - With CoW Prefix Sharing (`Some((src_slot, shared_full_pages))`): clear old pages,
        //   zero-copy share `[0..shared_full_pages)` via `refcount++`, and allocate ONLY the
        //   fractional tail `[shared_rows..snap.position)` (never calling `ensure_paged_write`
        //   over shared pages!).
        // - Without sharing: ensure `[0..snap.position)` is mapped and privately owned before H2D.
        if let Some((src_slot, shared_full_pages)) = share {
            let active = self.active_slot;
            let prep_res = {
                let pool = self.paged_pool.as_mut().ok_or("missing SharedPaged pool")?;
                pool.clear_slot_pages(active);
                pool.share_prefix_pages(src_slot, active, shared_full_pages)
            }
            .and_then(|()| {
                if snap.position > shared_rows {
                    self.ensure_paged_write(active, shared_rows, snap.position)
                } else {
                    self.sync_slot_page_table(active)
                }
            });
            if let Err(err) = prep_res {
                self.position = 0;
                self.history.clear();
                self.lineage = next_lineage_id();
                self.swa_valid_from = 0;
                if let Some(pool) = self.paged_pool.as_mut() {
                    pool.clear_slot_pages(active);
                }
                let _sync_ok = self.sync_slot_page_table(active).is_ok();
                return Err(err);
            }
        } else if self.slot_layout == SlotLayout::SharedPaged && !prefix_intact && snap.position > 0 {
            // P0-1: When overwriting an unrelated prefix (`!prefix_intact`), drop any stale shared
            // page references BEFORE `ensure_paged_write` so we never trigger useless CoW copies
            // or overcharge `unique_materialized` beyond the slot's admission reservation!
            let active = self.active_slot;
            if self.paged_pool.as_ref().is_some_and(|p| p.slot_has_shared_pages(active)) {
                if let Some(pool) = self.paged_pool.as_mut() {
                    pool.clear_slot_pages(active);
                }
            }
            self.ensure_paged_write(active, 0, snap.position)?;
        }

        let mut queue_res: Result<()> = Ok(());
        let mut any_queued = false;
        let df_ref = self.dflash.as_ref();
        let pool_ref = self.paged_pool.as_ref();
        let active_slot_id = self.active_slot;
        for (si, shard) in self.shards.iter_mut().enumerate() {
            let mut dev_ptrs = Vec::with_capacity(self.hp.layers * 4 + 32);
            let mut host_ptrs = Vec::with_capacity(self.hp.layers * 4 + 32);
            let mut sizes = Vec::with_capacity(self.hp.layers * 4 + 32);
            for l in 0..self.hp.layers {
                let cache = &shard.kv[l];
                let row_b = shard.kv_share * if cache.kv_q8 { KV_Q8_HEAD_BYTES } else { self.hp.head_dim * 2 };
                if prefix_intact {
                    if !cache.is_ring {
                        continue; // Full-layer rows [0..snap.position) remain 100% untouched in VRAM!
                    }
                    if swa_intact {
                        continue; // Active SWA window [need_swa_from..snap.position) untouched in VRAM!
                    }
                }
                let (kb, vb) = &snap.kv[si][l];
                let compact_swa_rows = snap.position.min(self.hp.sliding_window.min(cache.rows));
                let compact_swa_raw = cache.is_ring
                    && snap.position > self.hp.sliding_window
                    && matches!(kb, LayerKv::Raw(k) if k.len() == compact_swa_rows * row_b);
                if cache.is_ring {
                    let from = match kb {
                        LayerKv::SwaPaged { start_pos, .. } => *start_pos,
                        LayerKv::Raw(_) if compact_swa_raw => snap.position - compact_swa_rows,
                        _ => snap.position.saturating_sub(cache.rows),
                    };
                    restored_swa_from = Some(restored_swa_from.map_or(from, |cur| cur.max(from)));
                }
                if kb.len_bytes() == 0 {
                    continue;
                }
                let k_base = cache.k.base() as *const u8;
                let v_base = cache.v.base() as *const u8;
                match (kb, vb) {
                    (LayerKv::Raw(k), LayerKv::Raw(v)) if compact_swa_raw => {
                        let start_pos = snap.position - compact_swa_rows;
                        let slot0 = start_pos % cache.rows;
                        let first_rows = (cache.rows - slot0).min(compact_swa_rows);
                        let first_bytes = first_rows * row_b;
                        let second_bytes = k.len() - first_bytes;
                        // SAFETY: byte offsets lie within allocated GPU ring and compact chronological slice.
                        unsafe {
                            dev_ptrs.push(k_base.add(slot0 * row_b) as P);
                            host_ptrs.push(k.as_ptr() as M);
                            sizes.push(first_bytes as u64);
                            dev_ptrs.push(v_base.add(slot0 * row_b) as P);
                            host_ptrs.push(v.as_ptr() as M);
                            sizes.push(first_bytes as u64);
                            if second_bytes > 0 {
                                dev_ptrs.push(k_base as P);
                                host_ptrs.push(k.as_ptr().add(first_bytes) as M);
                                sizes.push(second_bytes as u64);
                                dev_ptrs.push(v_base as P);
                                host_ptrs.push(v.as_ptr().add(first_bytes) as M);
                                sizes.push(second_bytes as u64);
                            }
                        }
                    }
                    (LayerKv::Raw(k), LayerKv::Raw(v)) => {
                        if let (false, Some(pool)) = (cache.is_ring, pool_ref) {
                            let nrows = k.len() / row_b;
                            let start_r = shared_rows.min(nrows);
                            if start_r < nrows {
                                match pool.coalesced_runs(active_slot_id, start_r, nrows) {
                                    Ok(runs) => {
                                        for run in runs {
                                            let nbytes = run.rows * row_b;
                                            unsafe {
                                                dev_ptrs.push(k_base.add(run.phys_row_start * row_b) as P);
                                                host_ptrs.push(k.as_ptr().add(run.logical_row_start * row_b) as M);
                                                sizes.push(nbytes as u64);
                                                dev_ptrs.push(v_base.add(run.phys_row_start * row_b) as P);
                                                host_ptrs.push(v.as_ptr().add(run.logical_row_start * row_b) as M);
                                                sizes.push(nbytes as u64);
                                            }
                                        }
                                    }
                                    Err(err) => {
                                        queue_res = Err(err);
                                        break;
                                    }
                                }
                            }
                        } else {
                            dev_ptrs.push(k_base as P);
                            host_ptrs.push(k.as_ptr() as M);
                            sizes.push(k.len() as u64);
                            dev_ptrs.push(v_base as P);
                            host_ptrs.push(v.as_ptr() as M);
                            sizes.push(v.len() as u64);
                        }
                    }
                    (LayerKv::SwaPaged { .. }, LayerKv::SwaPaged { .. }) => {
                        let mut k_slices = Vec::with_capacity(10);
                        let mut v_slices = Vec::with_capacity(10);
                        kb.for_each_swa_slice(|pos, s| k_slices.push((pos, s)));
                        vb.for_each_swa_slice(|pos, s| v_slices.push((pos, s)));
                        for ((seq_pos, ks), (_, vs)) in k_slices.into_iter().zip(v_slices.into_iter()) {
                            let n_rows = ks.len() / row_b;
                            let slot0 = seq_pos % cache.rows;
                            let first_rows = (cache.rows - slot0).min(n_rows);
                            let first_bytes = first_rows * row_b;
                            let second_bytes = ks.len() - first_bytes;
                            // SAFETY: byte offsets lie within allocated GPU ring and snapshot pages/tail.
                            unsafe {
                                dev_ptrs.push(k_base.add(slot0 * row_b) as P);
                                host_ptrs.push(ks.as_ptr() as M);
                                sizes.push(first_bytes as u64);
                                dev_ptrs.push(v_base.add(slot0 * row_b) as P);
                                host_ptrs.push(vs.as_ptr() as M);
                                sizes.push(first_bytes as u64);
                                if second_bytes > 0 {
                                    dev_ptrs.push(k_base as P);
                                    host_ptrs.push(ks.as_ptr().add(first_bytes) as M);
                                    sizes.push(second_bytes as u64);
                                    dev_ptrs.push(v_base as P);
                                    host_ptrs.push(vs.as_ptr().add(first_bytes) as M);
                                    sizes.push(second_bytes as u64);
                                }
                            }
                        }
                    }
                    (
                        LayerKv::Paged { pages: pk, tail: tk, .. },
                        LayerKv::Paged { pages: pv, tail: tv, .. },
                    ) => {
                        let mut logical_row = 0usize;
                        for (page_k, page_v) in pk.iter().zip(pv.iter()) {
                            let nrows = page_k.len() / row_b;
                            let seg_end = logical_row + nrows;
                            if let (false, Some(pool)) = (cache.is_ring, pool_ref) {
                                let copy_start = logical_row.max(shared_rows);
                                if copy_start < seg_end {
                                    match pool.coalesced_runs(active_slot_id, copy_start, seg_end) {
                                        Ok(runs) => {
                                            for run in runs {
                                                let rel = run.logical_row_start - logical_row;
                                                let nbytes = run.rows * row_b;
                                                unsafe {
                                                    dev_ptrs.push(k_base.add(run.phys_row_start * row_b) as P);
                                                    host_ptrs.push(page_k.as_ptr().add(rel * row_b) as M);
                                                    sizes.push(nbytes as u64);
                                                    dev_ptrs.push(v_base.add(run.phys_row_start * row_b) as P);
                                                    host_ptrs.push(page_v.as_ptr().add(rel * row_b) as M);
                                                    sizes.push(nbytes as u64);
                                                }
                                            }
                                        }
                                        Err(err) => {
                                            queue_res = Err(err);
                                            break;
                                        }
                                    }
                                }
                            } else {
                                // SAFETY: byte offsets lie within GPU Full KV buffer.
                                unsafe {
                                    dev_ptrs.push(k_base.add(logical_row * row_b) as P);
                                    host_ptrs.push(page_k.as_ptr() as M);
                                    sizes.push(page_k.len() as u64);
                                    dev_ptrs.push(v_base.add(logical_row * row_b) as P);
                                    host_ptrs.push(page_v.as_ptr() as M);
                                    sizes.push(page_v.len() as u64);
                                }
                            }
                            logical_row = seg_end;
                        }
                        if queue_res.is_err() {
                            break;
                        }
                        if !tk.is_empty() {
                            let nrows = tk.len() / row_b;
                            let seg_end = logical_row + nrows;
                            if let (false, Some(pool)) = (cache.is_ring, pool_ref) {
                                let copy_start = logical_row.max(shared_rows);
                                if copy_start < seg_end {
                                    match pool.coalesced_runs(active_slot_id, copy_start, seg_end) {
                                        Ok(runs) => {
                                            for run in runs {
                                                let rel = run.logical_row_start - logical_row;
                                                let nbytes = run.rows * row_b;
                                                unsafe {
                                                    dev_ptrs.push(k_base.add(run.phys_row_start * row_b) as P);
                                                    host_ptrs.push(tk.as_ptr().add(rel * row_b) as M);
                                                    sizes.push(nbytes as u64);
                                                    dev_ptrs.push(v_base.add(run.phys_row_start * row_b) as P);
                                                    host_ptrs.push(tv.as_ptr().add(rel * row_b) as M);
                                                    sizes.push(nbytes as u64);
                                                }
                                            }
                                        }
                                        Err(err) => {
                                            queue_res = Err(err);
                                            break;
                                        }
                                    }
                                }
                            } else {
                                // SAFETY: byte offsets lie within GPU Full KV buffer.
                                unsafe {
                                    dev_ptrs.push(k_base.add(logical_row * row_b) as P);
                                    host_ptrs.push(tk.as_ptr() as M);
                                    sizes.push(tk.len() as u64);
                                    dev_ptrs.push(v_base.add(logical_row * row_b) as P);
                                    host_ptrs.push(tv.as_ptr() as M);
                                    sizes.push(tv.len() as u64);
                                }
                            }
                        }
                    }
                    _ => {
                        queue_res = Err("muse-glimmer snapshot mismatched K/V storage variants".into());
                        break;
                    }
                }
            }
            if let (Some(df), Some(dfs), Some((df_begin, df_end, false))) =
                (df_ref, snap.dflash.as_ref(), df_compat)
            {
                let df_rows = df_end - df_begin;
                if df_rows > 0 {
                    let cr = df.hp.sliding_window;
                    let df_kv_share = df.hp.kv_heads / df.shards.len().max(1);
                    let row_b = df_kv_share * df.hp.head_dim * 2;
                    for (l, (kb, vb)) in dfs.kv[si].iter().enumerate() {
                        let (k_buf, v_buf) = df.layer_ring_buffers(si, l);
                        let k_base = k_buf.base() as *const u8;
                        let v_base = v_buf.base() as *const u8;
                        match (kb, vb) {
                            (LayerKv::Raw(k), LayerKv::Raw(v)) => {
                                let slot0 = df_begin % cr;
                                let first_rows = (cr - slot0).min(df_rows);
                                let first_bytes = first_rows * row_b;
                                let second_bytes = k.len() - first_bytes;
                                // SAFETY: byte offsets lie within allocated GPU DFlash2 ring and validated Raw slice.
                                unsafe {
                                    dev_ptrs.push(k_base.add(slot0 * row_b) as P);
                                    host_ptrs.push(k.as_ptr() as M);
                                    sizes.push(first_bytes as u64);
                                    dev_ptrs.push(v_base.add(slot0 * row_b) as P);
                                    host_ptrs.push(v.as_ptr() as M);
                                    sizes.push(first_bytes as u64);
                                    if second_bytes > 0 {
                                        dev_ptrs.push(k_base as P);
                                        host_ptrs.push(k.as_ptr().add(first_bytes) as M);
                                        sizes.push(second_bytes as u64);
                                        dev_ptrs.push(v_base as P);
                                        host_ptrs.push(v.as_ptr().add(first_bytes) as M);
                                        sizes.push(second_bytes as u64);
                                    }
                                }
                            }
                            (LayerKv::SwaPaged { .. }, LayerKv::SwaPaged { .. }) => {
                                let mut k_slices = Vec::with_capacity(10);
                                let mut v_slices = Vec::with_capacity(10);
                                kb.for_each_swa_slice(|pos, s| k_slices.push((pos, s)));
                                vb.for_each_swa_slice(|pos, s| v_slices.push((pos, s)));
                                for ((seq_pos, ks), (_, vs)) in k_slices.into_iter().zip(v_slices.into_iter()) {
                                    let n_rows = ks.len() / row_b;
                                    let slot0 = seq_pos % cr;
                                    let first_rows = (cr - slot0).min(n_rows);
                                    let first_bytes = first_rows * row_b;
                                    let second_bytes = ks.len() - first_bytes;
                                    // SAFETY: byte offsets lie within allocated GPU DFlash2 ring and snapshot pages.
                                    unsafe {
                                        dev_ptrs.push(k_base.add(slot0 * row_b) as P);
                                        host_ptrs.push(ks.as_ptr() as M);
                                        sizes.push(first_bytes as u64);
                                        dev_ptrs.push(v_base.add(slot0 * row_b) as P);
                                        host_ptrs.push(vs.as_ptr() as M);
                                        sizes.push(first_bytes as u64);
                                        if second_bytes > 0 {
                                            dev_ptrs.push(k_base as P);
                                            host_ptrs.push(ks.as_ptr().add(first_bytes) as M);
                                            sizes.push(second_bytes as u64);
                                            dev_ptrs.push(v_base as P);
                                            host_ptrs.push(vs.as_ptr().add(first_bytes) as M);
                                            sizes.push(second_bytes as u64);
                                        }
                                    }
                                }
                            }
                            _ => {
                                queue_res = Err("muse-glimmer snapshot mismatched DFlash2 K/V storage variants".into());
                                break;
                            }
                        }
                    }
                }
            }
            if queue_res.is_err() {
                break;
            }
            if !sizes.is_empty() {
                any_queued = true;
                // SAFETY: `snap.kv` and `snap.dflash` stay borrowed until all shard syncs complete below.
                if let Err(err) = unsafe {
                    shard.gpu.muse_kv_transfer_batch(&dev_ptrs, &host_ptrs, &sizes, false, false)
                } {
                    queue_res = Err(err);
                    break;
                }
            }
        }
        let mut sync_res: Result<()> = Ok(());
        if any_queued {
            for shard in &mut self.shards {
                // SAFETY: empty batch sync only waits for previously queued H2D transfers.
                if let Err(err) = unsafe { shard.gpu.muse_kv_transfer_batch(&[], &[], &[], false, true) } {
                    if sync_res.is_ok() {
                        sync_res = Err(err);
                    }
                }
            }
        }
        if let Err(err) = queue_res.and(sync_res) {
            if share.is_some() {
                let active = self.active_slot;
                self.position = 0;
                self.history.clear();
                self.lineage = next_lineage_id();
                self.swa_valid_from = 0;
                if let Some(pool) = self.paged_pool.as_mut() {
                    pool.clear_slot_pages(active);
                }
                let _sync_ok = self.sync_slot_page_table(active).is_ok();
            }
            return Err(err);
        }
        self.position = snap.position;
        self.history = snap.history.clone();
        self.last_verify_base = None;
        self.last_verify_len = 0;
        self.last_verify_tree = None;
        if prefix_intact {
            if let Some(from) = restored_swa_from {
                self.swa_valid_from = from;
            }
            if let Some(df) = self.dflash.as_mut() {
                if let Some((df_begin, df_end, false)) = df_compat {
                    df.restore_cursors(df_begin, df_end);
                } else {
                    df.rewind(self.position);
                }
            }
        } else {
            self.lineage = if snap.lineage != 0 { snap.lineage } else { next_lineage_id() };
            self.swa_valid_from = restored_swa_from.unwrap_or(need_swa_from);
            if let Some(df) = self.dflash.as_mut() {
                if let Some((df_begin, df_end, _)) = df_compat {
                    df.restore_cursors(df_begin, df_end);
                } else {
                    df.reset(self.position);
                }
            }
        }
        self.truncate_slot_paged(self.active_slot, snap.position);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn row_pattern(pos: usize, row_bytes: usize, salt: u8) -> Vec<u8> {
        (0..row_bytes)
            .map(|i| (((pos * 31 + (pos >> 8) * 17 + i * 7) ^ (salt as usize)) & 0xff) as u8)
            .collect()
    }

    #[test]
    fn snapshot_swa_paged_and_full_paged_flat_roundtrip() {
        let window = 320usize;
        let row_bytes = 6usize;

        for pos in [0usize, 3, 255, 256, 257, 400, 600, 777, 1300] {
            let swa_rows = pos.min(window);
            let start_pos = pos - swa_rows;
            let first_page = start_pos / SWA_PAGE_ROWS;
            let end_page = pos / SWA_PAGE_ROWS;
            let mut swa_pages_k = Vec::new();
            let mut swa_pages_v = Vec::new();
            for p in first_page..end_page {
                let mut pk = vec![0u8; SWA_PAGE_ROWS * row_bytes];
                let mut pv = vec![0u8; SWA_PAGE_ROWS * row_bytes];
                for r in 0..SWA_PAGE_ROWS {
                    let seq = p * SWA_PAGE_ROWS + r;
                    if seq >= start_pos && seq < pos {
                        pk[r * row_bytes..(r + 1) * row_bytes].copy_from_slice(&row_pattern(seq, row_bytes, 1));
                        pv[r * row_bytes..(r + 1) * row_bytes].copy_from_slice(&row_pattern(seq, row_bytes, 2));
                    }
                }
                swa_pages_k.push(Arc::new(pk));
                swa_pages_v.push(Arc::new(pv));
            }
            let tail_rows = pos % SWA_PAGE_ROWS;
            let mut swa_tail_k = vec![0u8; tail_rows * row_bytes];
            let mut swa_tail_v = vec![0u8; tail_rows * row_bytes];
            for r in 0..tail_rows {
                let seq = end_page * SWA_PAGE_ROWS + r;
                if seq >= start_pos && seq < pos {
                    swa_tail_k[r * row_bytes..(r + 1) * row_bytes].copy_from_slice(&row_pattern(seq, row_bytes, 1));
                    swa_tail_v[r * row_bytes..(r + 1) * row_bytes].copy_from_slice(&row_pattern(seq, row_bytes, 2));
                }
            }

            let mut full_flat_k = Vec::new();
            let mut full_flat_v = Vec::new();
            for p in 0..pos {
                full_flat_k.extend_from_slice(&row_pattern(p, row_bytes, 3));
                full_flat_v.extend_from_slice(&row_pattern(p, row_bytes, 4));
            }
            let page_b = 4 * row_bytes;
            let mut pages_k = Vec::new();
            let mut pages_v = Vec::new();
            let full_pages = full_flat_k.len() / page_b;
            for pi in 0..full_pages {
                pages_k.push(Arc::new(full_flat_k[pi * page_b..(pi + 1) * page_b].to_vec()));
                pages_v.push(Arc::new(full_flat_v[pi * page_b..(pi + 1) * page_b].to_vec()));
            }
            let tail_k = full_flat_k[full_pages * page_b..].to_vec();
            let tail_v = full_flat_v[full_pages * page_b..].to_vec();

            let snap = Snapshot {
                lineage: 42,
                position: pos,
                history: (0..pos as u32).collect(),
                kv: vec![vec![
                    (
                        LayerKv::SwaPaged {
                            start_pos,
                            rows: swa_rows,
                            row_bytes,
                            first_page,
                            pages: swa_pages_k,
                            tail: swa_tail_k,
                        },
                        LayerKv::SwaPaged {
                            start_pos,
                            rows: swa_rows,
                            row_bytes,
                            first_page,
                            pages: swa_pages_v,
                            tail: swa_tail_v,
                        },
                    ),
                    (
                        LayerKv::Paged { pages: pages_k, tail: tail_k, total_bytes: full_flat_k.len() },
                        LayerKv::Paged { pages: pages_v, tail: tail_v, total_bytes: full_flat_v.len() },
                    ),
                ]],
                dflash: None,
                ..Snapshot::default()
            };

            let encoded = snap.to_bytes().expect("encode");
            let decoded = Snapshot::from_bytes(&encoded).expect("decode");
            assert_eq!(decoded.position(), pos);
            assert_eq!(decoded.lineage(), 0);
            assert_eq!(decoded.history(), snap.history());
            assert_eq!(decoded.bytes(), snap.bytes());

            let (LayerKv::Raw(dk), LayerKv::Raw(dv)) = &decoded.kv[0][0] else {
                panic!("expected Raw after from_bytes");
            };
            assert_eq!(dk.len(), swa_rows * row_bytes);
            assert_eq!(dv.len(), swa_rows * row_bytes);
            for (idx, p) in (start_pos..pos).enumerate() {
                assert_eq!(&dk[idx * row_bytes..(idx + 1) * row_bytes], &row_pattern(p, row_bytes, 1));
                assert_eq!(&dv[idx * row_bytes..(idx + 1) * row_bytes], &row_pattern(p, row_bytes, 2));
            }

            let (LayerKv::Raw(fk), LayerKv::Raw(fv)) = &decoded.kv[0][1] else {
                panic!("expected Raw after from_bytes");
            };
            assert_eq!(fk, &full_flat_k);
            assert_eq!(fv, &full_flat_v);
        }
    }

    #[test]
    fn snapshot_from_bytes_rejects_oversized_counts_without_allocating() {
        let mut bad = Vec::new();
        bad.extend_from_slice(&1u64.to_le_bytes()); // position
        bad.extend_from_slice(&u64::MAX.to_le_bytes()); // forged huge hist_len
        assert!(Snapshot::from_bytes(&bad).is_err());

        let mut bad_shards = Vec::new();
        bad_shards.extend_from_slice(&0u64.to_le_bytes());
        bad_shards.extend_from_slice(&0u64.to_le_bytes());
        bad_shards.extend_from_slice(&(1u64 << 40).to_le_bytes()); // forged huge shard_count
        assert!(Snapshot::from_bytes(&bad_shards).is_err());
    }

    #[test]
    fn snapshot_dflash_ring_roundtrip_and_validation() {
        let row_bytes = 24usize;
        let pos = 1000usize;
        let df_begin = 300usize;
        let df_end = 950usize;
        let df_rows = df_end - df_begin;
        let first_page = df_begin / SWA_PAGE_ROWS;
        let end_page = df_end / SWA_PAGE_ROWS;
        let tail_rows = df_end % SWA_PAGE_ROWS;
        let mut pages_k = Vec::new();
        let mut pages_v = Vec::new();
        for p in first_page..end_page {
            let mut pk = vec![0u8; SWA_PAGE_ROWS * row_bytes];
            let mut pv = vec![0u8; SWA_PAGE_ROWS * row_bytes];
            let p0 = p * SWA_PAGE_ROWS;
            for r in 0..SWA_PAGE_ROWS {
                let seq = p0 + r;
                if seq >= df_begin && seq < df_end {
                    pk[r * row_bytes..(r + 1) * row_bytes].copy_from_slice(&row_pattern(seq, row_bytes, 11));
                    pv[r * row_bytes..(r + 1) * row_bytes].copy_from_slice(&row_pattern(seq, row_bytes, 12));
                }
            }
            pages_k.push(Arc::new(pk));
            pages_v.push(Arc::new(pv));
        }
        let mut tail_k = vec![0u8; tail_rows * row_bytes];
        let mut tail_v = vec![0u8; tail_rows * row_bytes];
        let t0 = end_page * SWA_PAGE_ROWS;
        for r in 0..tail_rows {
            let seq = t0 + r;
            if seq >= df_begin {
                tail_k[r * row_bytes..(r + 1) * row_bytes].copy_from_slice(&row_pattern(seq, row_bytes, 11));
                tail_v[r * row_bytes..(r + 1) * row_bytes].copy_from_slice(&row_pattern(seq, row_bytes, 12));
            }
        }
        let snap = Snapshot {
            lineage: 7,
            position: pos,
            history: (0..pos as u32).collect(),
            kv: vec![vec![(LayerKv::Raw(vec![1u8; 8]), LayerKv::Raw(vec![2u8; 8]))]],
            dflash: Some(DFlashSnapshot {
                ring_begin: df_begin,
                ring_end: df_end,
                kv: vec![vec![(
                    LayerKv::SwaPaged {
                        start_pos: df_begin,
                        rows: df_rows,
                        row_bytes,
                        first_page,
                        pages: pages_k,
                        tail: tail_k,
                    },
                    LayerKv::SwaPaged {
                        start_pos: df_begin,
                        rows: df_rows,
                        row_bytes,
                        first_page,
                        pages: pages_v,
                        tail: tail_v,
                    },
                )]],
            }),
            ..Snapshot::default()
        };
        let encoded = snap.to_bytes().expect("encode with dflash");
        let decoded = Snapshot::from_bytes(&encoded).expect("decode with dflash");
        assert_eq!(decoded.bytes(), snap.bytes());
        let df = decoded.dflash.as_ref().expect("dflash snapshot present");
        assert_eq!((df.ring_begin, df.ring_end), (df_begin, df_end));
        let (LayerKv::Raw(dk), LayerKv::Raw(dv)) = &df.kv[0][0] else {
            panic!("expected Raw dflash kv after from_bytes");
        };
        assert_eq!(dk.len(), df_rows * row_bytes);
        assert_eq!(dv.len(), df_rows * row_bytes);
        for (idx, seq) in (df_begin..df_end).enumerate() {
            assert_eq!(&dk[idx * row_bytes..(idx + 1) * row_bytes], &row_pattern(seq, row_bytes, 11));
            assert_eq!(&dv[idx * row_bytes..(idx + 1) * row_bytes], &row_pattern(seq, row_bytes, 12));
        }

        // Reject invalid dflash flag and out-of-range cursors.
        let mut bad_flag = encoded.clone();
        // Truncate to before has_df=1 and forge has_df=2 by crafting minimal payload:
        bad_flag.clear();
        bad_flag.extend_from_slice(&10u64.to_le_bytes()); // pos
        bad_flag.extend_from_slice(&0u64.to_le_bytes()); // hist
        bad_flag.extend_from_slice(&0u64.to_le_bytes()); // shards
        bad_flag.extend_from_slice(&2u64.to_le_bytes()); // invalid has_df
        assert!(Snapshot::from_bytes(&bad_flag).is_err());

        let mut bad_range = Vec::new();
        bad_range.extend_from_slice(&10u64.to_le_bytes()); // pos
        bad_range.extend_from_slice(&0u64.to_le_bytes()); // hist
        bad_range.extend_from_slice(&0u64.to_le_bytes()); // shards
        bad_range.extend_from_slice(&1u64.to_le_bytes()); // has_df
        bad_range.extend_from_slice(&5u64.to_le_bytes()); // ring_begin
        bad_range.extend_from_slice(&11u64.to_le_bytes()); // ring_end > pos
        assert!(Snapshot::from_bytes(&bad_range).is_err());
    }

    #[test]
    fn stage_ring_window_wraparound_base_reuse_and_restore_match_exact() {
        let cr = 2048usize;
        let row_b = 16usize;

        // Helper: simulate GPU ring fill for [begin, end) and execute D2H copies scheduled by StagedRingWindow.
        let fill_ring = |begin: usize, end: usize| -> (Vec<u8>, Vec<u8>) {
            let mut rk = vec![0xAAu8; cr * row_b];
            let mut rv = vec![0x55u8; cr * row_b];
            for pos in begin..end {
                let slot = pos % cr;
                rk[slot * row_b..(slot + 1) * row_b].copy_from_slice(&row_pattern(pos, row_b, 31));
                rv[slot * row_b..(slot + 1) * row_b].copy_from_slice(&row_pattern(pos, row_b, 37));
            }
            (rk, rv)
        };
        let run_d2h = |ring: &mut StagedRingWindow, rk: &[u8], rv: &[u8]| {
            let copy_range = |seq_pos: usize, nrows: usize, dst_off: usize, kd: &mut [u8], vd: &mut [u8]| {
                if nrows == 0 {
                    return;
                }
                let slot0 = seq_pos % cr;
                let first_rows = (cr - slot0).min(nrows);
                let first_bytes = first_rows * row_b;
                let second_bytes = (nrows - first_rows) * row_b;
                kd[dst_off..dst_off + first_bytes].copy_from_slice(&rk[slot0 * row_b..slot0 * row_b + first_bytes]);
                vd[dst_off..dst_off + first_bytes].copy_from_slice(&rv[slot0 * row_b..slot0 * row_b + first_bytes]);
                if second_bytes > 0 {
                    kd[dst_off + first_bytes..dst_off + first_bytes + second_bytes].copy_from_slice(&rk[..second_bytes]);
                    vd[dst_off + first_bytes..dst_off + first_bytes + second_bytes].copy_from_slice(&rv[..second_bytes]);
                }
            };
            for ((pk, pos, nrows, dst_off), (pv, _, _, _)) in
                ring.new_pages_k.iter_mut().zip(ring.new_pages_v.iter_mut())
            {
                copy_range(*pos, *nrows, *dst_off, pk, pv);
            }
            copy_range(ring.tail_d2h_pos, ring.tail_d2h_rows, ring.tail_dst_off, &mut ring.tail_k, &mut ring.tail_v);
        };
        let verify_restore = |kv: &(LayerKv, LayerKv), begin: usize, end: usize| {
            let mut dst_k = vec![0u8; cr * row_b];
            let mut dst_v = vec![0u8; cr * row_b];
            let mut ks = Vec::new();
            let mut vs = Vec::new();
            kv.0.for_each_swa_slice(|p, s| ks.push((p, s)));
            kv.1.for_each_swa_slice(|p, s| vs.push((p, s)));
            assert_eq!(ks.len(), vs.len());
            for ((seq_pos, kslice), (_, vslice)) in ks.into_iter().zip(vs.into_iter()) {
                let n_rows = kslice.len() / row_b;
                let slot0 = seq_pos % cr;
                let first_rows = (cr - slot0).min(n_rows);
                let first_bytes = first_rows * row_b;
                let second_bytes = kslice.len() - first_bytes;
                dst_k[slot0 * row_b..slot0 * row_b + first_bytes].copy_from_slice(&kslice[..first_bytes]);
                dst_v[slot0 * row_b..slot0 * row_b + first_bytes].copy_from_slice(&vslice[..first_bytes]);
                if second_bytes > 0 {
                    dst_k[..second_bytes].copy_from_slice(&kslice[first_bytes..]);
                    dst_v[..second_bytes].copy_from_slice(&vslice[first_bytes..]);
                }
            }
            for pos in begin..end {
                let slot = pos % cr;
                assert_eq!(&dst_k[slot * row_b..(slot + 1) * row_b], &row_pattern(pos, row_b, 31));
                assert_eq!(&dst_v[slot * row_b..(slot + 1) * row_b], &row_pattern(pos, row_b, 37));
            }
        };

        // 1. Empty range (0 rows) even at non-page-aligned cursor.
        let empty = stage_ring_window(333, 333, cr, row_b, None);
        assert_eq!(empty.rows, 0);
        assert_eq!(empty.tail_d2h_rows, 0);
        let empty_kv = empty.into_layer_kv();
        assert_eq!(empty_kv.0.len_bytes(), 0);

        // 2. Wraparound snapshot #1: [1800, 3848) crosses cr=2048 ring wrap boundary.
        let (rk1, rv1) = fill_ring(1800, 3848);
        let mut s1 = stage_ring_window(1800, 3848, cr, row_b, None);
        run_d2h(&mut s1, &rk1, &rv1);
        let kv1 = s1.into_layer_kv();
        verify_restore(&kv1, 1800, 3848);

        // 3. Incremental snapshot #2 advancing across a page boundary (3848 is mid-page 15, 4120 crosses into page 16):
        //    reuses overlapping full pages from kv1 via Arc::clone and promotes kv1's tail prefix into the new page 15.
        let (rk2, rv2) = fill_ring(2072, 4120);
        let mut s2 = stage_ring_window(2072, 4120, cr, row_b, Some((3848, &kv1.0, &kv1.1)));
        assert!(!s2.reused_k.is_empty(), "expected Arc page reuse from base snapshot");
        assert!(!s2.new_pages_k.is_empty(), "expected new full page promoted from base tail");
        assert_eq!(s2.new_pages_k[0].1, 3848, "new full page must resume D2H right after base tail");
        run_d2h(&mut s2, &rk2, &rv2);
        let kv2 = s2.into_layer_kv();
        // Verify Arc::ptr_eq on reused overlapping pages.
        if let (LayerKv::SwaPaged { first_page: fp1, pages: p1, .. }, LayerKv::SwaPaged { first_page: fp2, pages: p2, .. }) = (&kv1.0, &kv2.0) {
            let shared_idx_in_1 = *fp2 - *fp1;
            assert!(Arc::ptr_eq(&p1[shared_idx_in_1], &p2[0]), "overlapping page must share Arc allocation");
        } else {
            panic!("expected SwaPaged");
        }
        verify_restore(&kv2, 2072, 4120);

        // 4. Short range strictly inside one partial page (start_pos > tail_base) with tail reuse.
        let (rk3, rv3) = fill_ring(260, 290);
        let mut s3a = stage_ring_window(260, 275, cr, row_b, None);
        run_d2h(&mut s3a, &rk3, &rv3);
        let kv3a = s3a.into_layer_kv();
        verify_restore(&kv3a, 260, 275);
        let mut s3b = stage_ring_window(265, 290, cr, row_b, Some((275, &kv3a.0, &kv3a.1)));
        assert_eq!(s3b.tail_d2h_pos, 275);
        assert_eq!(s3b.tail_d2h_rows, 15);
        run_d2h(&mut s3b, &rk3, &rv3);
        let kv3b = s3b.into_layer_kv();
        verify_restore(&kv3b, 265, 290);
    }

    /// Real-GPU 30B Muse-Glimmer verification for Stage M3a (2-phase CoW failure injection for both
    /// `muse_kv_copy_page` and page-table upload + sticky `table_dirty`) and Stage M3b (Snapshot-based
    /// CoW Prefix Sharing: 0-ULP bitwise logit equivalence for both aligned P=512 and fractional P=600,
    /// verified unique physical-page savings, and CoW isolation across slots).
    ///
    /// Run on a GPU host with Muse-Glimmer GGUF:
    /// `MUSE_M3_GGUF=/path/to/model.gguf cargo test -p straydog-engine --features hip --lib real_gpu_m3_cow_failure_injection_and_prefix_sharing_zero_ulp -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn real_gpu_m3_cow_failure_injection_and_prefix_sharing_zero_ulp() {
        let model_path = std::env::var("MUSE_M3_GGUF")
            .expect("set MUSE_M3_GGUF to a Muse-Glimmer-1.5-30B GGUF path");
        let model_dir = std::path::Path::new(&model_path);
        let root = if model_dir.is_file() { model_dir.parent().unwrap() } else { model_dir };
        let id = crate::bundle::Id::find(Some("Muse-Glimmer-1.5-30B"), None, "UD-Q4_K_XL")
            .ok()
            .filter(|&id| crate::bundle::on_demand(id).is_ok_and(|p| p.shards.iter().all(|s| root.join(&s.name).is_file())))
            .unwrap_or_else(|| crate::bundle::register_local(root).expect("register_local"));
        let pins = crate::bundle::on_demand(id).expect("on_demand");
        let data_dir = crate::bundle::default_data_dir(root);
        let files = crate::pinned::Pinned::open(root, &data_dir, &pins).expect("open gguf");
        let hp = Hparams::from_header(&files.header).expect("hparams");
        let dev_count = straydog_gpu::device_count().expect("device_count");
        let devs: Vec<(usize, u64)> = if dev_count >= 2 {
            vec![(0, 28u64 << 30), (1, 28u64 << 30)]
        } else {
            vec![(0, 14u64 << 30)]
        };
        let settings = Settings {
            context: 4096,
            batch: 512,
            host_kv: false,
            kv_q8: true,
            host_ffn_layers: 0,
            scratch_bytes: DEFAULT_SCRATCH_BYTES,
            expansion_bytes: 0,
            half_gemm: true,
        };
        let mut engine = Engine::new(hp, &files, &devs, settings, &|_, _, _| {}).expect("Engine::new");
        engine
            .configure_slots(2, SlotLayout::SharedPaged, 32)
            .expect("configure SharedPaged");
        engine.set_prefix_share(true);

        // 1. Prefill Slot 0 to P1=512 (2 exact pages) and save snap_aligned, then extend to P2=600
        //    (2 full pages + 88 fractional tail rows) and save snap_frac!
        let p512: Vec<u32> = (0..512).map(|i| ((i * 7 + 13) % 1000 + 10) as u32).collect();
        let p88: Vec<u32> = (0..88).map(|i| ((i * 11 + 29) % 1000 + 10) as u32).collect();
        let cont: Vec<u32> = vec![42, 99, 123, 77];

        engine.select_slot(0).unwrap();
        let _ = engine.forward(&p512).expect("prefill 512");
        let snap_aligned = engine.snapshot_at_with_base(512, None).expect("snap 512");
        let _ = engine.forward(&p88).expect("prefill +88 -> 600");
        let snap_frac = engine.snapshot_at_with_base(600, Some(&snap_aligned)).expect("snap 600");
        // Snapshot Slot 0's own continuation logits BEFORE Slot 1 touches anything!
        let slot0_base_logits = engine.forward(&cont).expect("slot0 baseline cont");
        // Rewind Slot 0 back to 600? Keep Slot 0 at 604 (still >= 600, matching both snap_aligned and snap_frac!).
        let unique_after_slot0 = engine.paged_pool.as_ref().unwrap().unique_materialized_pages();
        assert_eq!(unique_after_slot0, 3, "slot 0 at pos=604 must use 3 physical pages");

        // 2. Test BOTH aligned (P=512, 0 tail rows) and fractional (P=600, 88 tail rows) restores on Slot 1:
        //    compare plain `restore` (sharing OFF) vs `restore_ring_and_tail_with_shared_full` (sharing ON) -> 0-ULP!
        let mut plain_frac_logits = Vec::new();
        for (label, snap, expected_shared_pages, expected_extra_unique) in [
            ("aligned_512", &snap_aligned, 2usize, 0usize),
            ("fractional_600", &snap_frac, 2usize, 1usize),
        ] {
            // Baseline: plain restore on Slot 1 (no sharing).
            engine.select_slot(1).unwrap();
            engine.reset();
            engine.restore(snap).expect("plain restore");
            let plain_logits = engine.forward(&cont).expect("plain cont");
            if label == "fractional_600" {
                plain_frac_logits = plain_logits.clone();
            }

            // Reset Slot 1, reclaim deferred pages so unique count is exact.
            engine.reset();
            engine.paged_pool.as_mut().unwrap().reclaim_all_synced();
            let unique_before = engine.paged_pool.as_ref().unwrap().unique_materialized_pages();
            assert_eq!(unique_before, unique_after_slot0);

            // Shared restore via M3b!
            let planned = engine.plan_prefix_share(1, snap, &[0]);
            assert_eq!(planned, Some((0, expected_shared_pages)), "{label}: plan_prefix_share mismatch");
            engine
                .restore_ring_and_tail_with_shared_full(snap, 0, expected_shared_pages)
                .expect("shared restore");
            let unique_after_share = engine.paged_pool.as_ref().unwrap().unique_materialized_pages();
            assert_eq!(
                unique_after_share,
                unique_before + expected_extra_unique,
                "{label}: expected +{expected_extra_unique} unique physical pages, got +{}",
                unique_after_share - unique_before
            );

            let shared_logits = engine.forward(&cont).expect("shared cont");
            let max_ulp_diff = plain_logits
                .iter()
                .zip(&shared_logits)
                .filter(|(a, b)| a.to_bits() != b.to_bits())
                .count();
            assert_eq!(
                max_ulp_diff, 0,
                "{label}: prefix sharing diverged from plain restore ({max_ulp_diff} non-identical floats)!"
            );
            eprintln!(
                "PASS {label}: 0-ULP identical logits ({} floats), saved {} full KV pages (unique {} -> {})",
                plain_logits.len(),
                expected_shared_pages,
                unique_before,
                unique_after_share
            );
        }

        // 3. Stage M3a real-GPU 2-phase CoW failure injection on Slot 1 (currently sharing pages 0 & 1 with Slot 0):
        //    On 2-GPU TP hosts, inject on shard 1 (countdown = 1) so shard 0 SUCCEEDS and shard 1 FAILS,
        //    exercising true partial-shard abort recovery!
        let fail_countdown = usize::from(engine.shards.len() > 1);
        engine.select_slot(1).unwrap();
        let pt_before = engine.paged_pool.as_ref().unwrap().build_host_page_table(1);
        let unique_before_fail = engine.paged_pool.as_ref().unwrap().unique_materialized_pages();
        let def_before_fail = engine.paged_pool.as_ref().unwrap().deferred_pages_count();
        engine.inject_fail_cow_copy = Some(fail_countdown);
        let copy_err = engine.ensure_paged_write(1, 0, 16);
        assert!(copy_err.is_err(), "injected muse_kv_copy_page failure must propagate");
        {
            let pool = engine.paged_pool.as_ref().unwrap();
            assert_eq!(pool.build_host_page_table(1), pt_before, "aborted CoW must not alter slot_pages");
            assert_eq!(pool.unique_materialized_pages(), unique_before_fail);
            assert!(pool.deferred_pages_count() > def_before_fail, "aborted dst page must enter deferred_free");
            assert!(pool.is_table_dirty(1), "aborted CoW must set sticky table_dirty");
            pool.verify_invariants().unwrap();
        }

        //    (b) Inject GPU page-table upload failure on shard 1 after shard 0 uploads provisional table.
        let def_before_pt = engine.paged_pool.as_ref().unwrap().deferred_pages_count();
        engine.inject_fail_pt_upload = Some(fail_countdown);
        let pt_err = engine.ensure_paged_write(1, 0, 16);
        assert!(pt_err.is_err(), "injected page-table upload failure must propagate");
        {
            let pool = engine.paged_pool.as_ref().unwrap();
            assert_eq!(pool.build_host_page_table(1), pt_before, "aborted pt upload must not alter slot_pages");
            assert!(pool.deferred_pages_count() > def_before_pt, "aborted dst page must enter deferred_free");
            assert!(pool.is_table_dirty(1), "aborted pt upload must keep sticky table_dirty");
            pool.verify_invariants().unwrap();
        }

        //    (c) Real CoW retry succeeds, splits page 0 privately, clears sticky table_dirty, and BOTH
        //        Slot 1 (reading its newly CoW-copied page 0!) and Slot 0 remain 0-ULP identical!
        engine.ensure_paged_write(1, 0, 16).expect("CoW retry must succeed");
        {
            let pool = engine.paged_pool.as_ref().unwrap();
            assert!(!pool.is_table_dirty(1));
            assert_ne!(pool.build_host_page_table(1)[0], pt_before[0], "page 0 must now be CoW-split");
            assert_eq!(pool.page_refcount(pt_before[0] as u32), 1, "slot 0 keeps original page 0 privately");
            pool.verify_invariants().unwrap();
        }
        // Verify Slot 1's newly CoW-copied GPU Full-KV page 0 content via in-place `snap_frac` restore
        // (`prefix_intact == true`, zero Full-KV H2D!) and comparing `&cont` logits 0-ULP against `plain_frac_logits`!
        engine.restore(&snap_frac).expect("slot1 in-place restore after cow");
        let slot1_after_cow_logits = engine.forward(&cont).expect("slot1 forward reading CoW page 0");
        let slot1_ulp_diff = plain_frac_logits
            .iter()
            .zip(&slot1_after_cow_logits)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        assert_eq!(
            slot1_ulp_diff, 0,
            "Slot 1 CoW-copied page 0 diverged ({slot1_ulp_diff} non-identical floats)!"
        );
        // Verify Slot 0's GPU Full-KV pages are 0-ULP uncorrupted by restoring `snap_frac` in-place
        // (`prefix_intact == true`, zero Full-KV H2D!) and re-running `&cont` against `slot0_base_logits`!
        engine.select_slot(0).unwrap();
        engine.restore(&snap_frac).expect("slot0 in-place prefix_intact restore");
        let slot0_after_logits = engine.forward(&cont).expect("slot0 forward after cow");
        let slot0_ulp_diff = slot0_base_logits
            .iter()
            .zip(&slot0_after_logits)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        assert_eq!(
            slot0_ulp_diff, 0,
            "Slot 0 diverged after Slot 1 shared/aborted/CoW-split ({slot0_ulp_diff} non-identical floats)!"
        );
        let (hits, pages_saved) = engine.prefix_share_stats();
        assert_eq!((hits, pages_saved), (2, 4));
        eprintln!(
            "PASS M3a+M3b real 30B GPU test (fail_shard={fail_countdown}): hits={hits}, pages_saved={pages_saved}, slot0_ulp_diff=0, slot1_cow_ulp_diff=0"
        );
    }
}
