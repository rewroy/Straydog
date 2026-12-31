//! Companion 5-layer DFlash2 block-diffusion speculative drafter for Muse-Glimmer-1.5-30B
//! (`general.architecture = "dflash"`, `block_size = 16`, `target_layers = [2, 14, 26, 38, 50]`).
//!
//! Runs directly on the target engine's GPU(s) (single-GPU or TP=2), sharing the target's
//! `token_embd` and sharded `output.weight` (`lm_head`), while keeping the two 103 MB BF16
//! bilinear codebooks (`selector_predecessor.weight`, `selector_successor.weight`) in host mmap
//! memory (0 VRAM) via [`crate::dflash2::CandidateSelector`].

use std::collections::HashMap;
use std::ffi::c_void;
use std::fs::File;
use std::path::{Path, PathBuf};

use memmap2::Mmap;
use rayon::prelude::*;
use straydog_gguf::{ModelHeader, TensorInfo};

use crate::arch::graph_cache::E2GraphCache;
use crate::arch::served::DraftTree;
use crate::arch::{Tensor, Tensors};
use crate::dflash2::CandidateSelector;
use crate::gpu::{Backend, Result};
use crate::ops::Buffer;
use crate::pinned::Pinned;

use super::engine::{
    as_linear, linear_opt, upload_dense_cols, upload_dense_rows, upload_f32_tensor,
    Dense, Shard, MAX_VERIFY_ROWS,
};
use super::{DFlashHparams, Hparams};

type P = *const c_void;

struct DFlashLayer {
    attn_norm: Buffer,
    attn_conv_base: Buffer,
    attn_conv_proj: Dense,
    attn_q: Dense,
    attn_k: Dense,
    attn_v: Dense,
    attn_q_norm: Buffer,
    attn_k_norm: Buffer,
    attn_output: Dense,
    ffn_norm: Buffer,
    ffn_conv_base: Buffer,
    ffn_conv_proj: Dense,
    ffn_gate: Dense,
    ffn_up: Dense,
    ffn_down: Dense,
    k_ring: Buffer, // [window, kv_share, head_dim] FP16
    v_ring: Buffer, // [window, kv_share, head_dim] FP16
}

const DRAFT_PARAMS_WORDS: usize = 0; // [3] u64 (6 u32, padded to 8 u32 = 32 bytes)
const DRAFT_POS_WORDS: usize = 8;    // [block_size] i32
const COMBINED_GRAPH_TAG: u64 = 0xFFFF;
const MAX_BATCH_DRAFT_SLOTS: usize = 4;
/// Bit-disjoint backend graph namespaces on the shared Muse-Glimmer `Backend`s:
/// bit 63 = main decoder (`engine.rs`), bit 62 = DFlash2 E2 draft, bit 61 = DFlash2 E2 ingest (solo + batch).
const MUSE_DFLASH_DRAFT_KEY_BIT: u64 = 1u64 << 62;
const MUSE_DFLASH_INGEST_KEY_BIT: u64 = 1u64 << 61;
// Shared 32-slot LRU pool for solo `ingest_at` (previously 16) + batched `ingest_batch_slots` (32) on bit 61.
const MAX_E2_INGEST_GRAPHS: usize = 32;
const MAX_E2_DRAFT_GRAPHS: usize = 16;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum IngestGraphKey {
    Single { slot_tag: u64, tap_off: usize, keep: usize },
    Batch(u64),
}

pub(super) struct DFlashBatchDraftReq<'a> {
    pub slot: usize,
    pub embeddings: &'a [f32],
    pub anchor: u32,
    pub max_nodes: usize,
    pub max_depth: usize,
    pub start_pos: usize,
    pub temperature: f64,
}

struct DFlashBatchWork {
    max_slots: usize,
    h: Buffer,
    draft_meta: Buffer,
    normed: Buffer,
    dyn_w: Buffer,
    conv_in: Buffer,
    q: Buffer,
    k: Buffer,
    v: Buffer,
    attn_out: Buffer,
    sub_part: Buffer,
    sub_out: Buffer,
    ffn_gate: Buffer,
    ffn_up: Buffer,
    ffn_hidden: Buffer,
}

#[derive(Clone)]
struct DFlashSlotState {
    ring_begin: usize,
    ring_end: usize,
    pending_tap: Option<(usize, usize)>,
    graph_warm: [bool; MAX_VERIFY_ROWS + 1],
    ingest_graph_warm: [bool; MAX_VERIFY_ROWS + 1],
}

impl Default for DFlashSlotState {
    fn default() -> Self {
        Self {
            ring_begin: 0,
            ring_end: 0,
            pending_tap: None,
            graph_warm: [false; MAX_VERIFY_ROWS + 1],
            ingest_graph_warm: [false; MAX_VERIFY_ROWS + 1],
        }
    }
}

pub(super) struct DFlashShard {
    q_share: usize,
    kv_share: usize,
    ffn_share: usize,
    pub(super) tap_first: usize,
    pub(super) tap_share: usize,
    fc: Dense,
    enc_norm: Buffer,
    output_norm: Buffer,
    selector_hidden: Dense,
    rope_freqs: Buffer,
    layers: Vec<DFlashLayer>,
    /// Canonical per-slot `(k_ring, v_ring)` buffers for every layer when multi-slot S1 is active.
    slot_rings: Vec<Vec<(Buffer, Buffer)>>,
    // Work buffers (reused across ingest and draft; sized for max(batch, block_size))
    pub(super) tap: Buffer,        // [tap_cap, tap_share * width] F32
    ctx: Buffer,        // [ingest_cap, width] F32
    ctx_part: Option<Buffer>, // [FC_CHUNK, width] F32 when fc is column-split across GPUs
    ctx_k: Buffer,      // [ingest_cap, kv_share * head_dim] F32
    ctx_v: Buffer,      // [ingest_cap, kv_share * head_dim] F32
    ingest_pos: Buffer, // [ingest_cap] i32
    // Draft-block work buffers ([block_size, ...])
    h_template: Buffer, // [block_size - 1, width] pre-filled mask_token embeddings in VRAM
    h: Buffer,          // [block_size, width] (row 0 = 8,192 B, stays within 8 KiB inline H2D threshold)
    draft_meta: Buffer, // packed [params(32B), draft_pos(bs*4B)] (96 B: 1 tiny H2D write)
    normed: Buffer,     // [block_size, width]
    dyn_w: Buffer,      // [block_size, conv_proj_dim]
    conv_in: Buffer,    // [block_size, width]
    q: Buffer,          // [block_size, q_share * head_dim]
    k: Buffer,          // [block_size, kv_share * head_dim]
    v: Buffer,          // [block_size, kv_share * head_dim]
    attn_out: Buffer,   // [block_size, q_share * head_dim]
    sub_part: Buffer,   // [block_size, width]
    sub_out: Buffer,    // [block_size, width]
    ffn_gate: Buffer,   // [block_size, ffn_share]
    ffn_up: Buffer,     // [block_size, ffn_share]
    ffn_hidden: Buffer, // [block_size, ffn_share]
    out_pack: Buffer,   // packed [topk_vals, topk_ids, h_proj] for one parallel D2H DMA per shard
    out_pack_host: Vec<u32>,
    topk_scratch: Buffer, // [block_size, 16, top_k] * 8 bytes
    /// Optional multi-slot batched draft work buffers (`max_slots * block_size` rows), allocated only
    /// when S1/E2 multi-slot (`total_slots >= 2`) is configured so `N=1` VRAM stays untouched.
    batch_work: Option<DFlashBatchWork>,
}

/// Default verified drafts per pass for Muse-Glimmer DFlash2 (1 anchor + 11 drafts = 12 verify rows,
/// matching the pipelined fused Gate+Up+SwiGLU WMMA sweet spot for lossless tree speculation).
pub const DEFAULT_MUSE_DRAFTS: usize = 11;

fn configured_emit_drafts(block_size: usize, emit_override: Option<usize>) -> usize {
    let cap = block_size.saturating_sub(1).max(1);
    emit_override
        .filter(|&n| n >= 1)
        .unwrap_or(DEFAULT_MUSE_DRAFTS)
        .min(cap)
}

enum CodebookBacking {
    Mmap {
        mmap: Mmap,
        pred_range: (usize, usize),
        succ_range: (usize, usize),
    },
    Owned {
        pred: Vec<u8>,
        succ: Vec<u8>,
    },
}

impl CodebookBacking {
    fn slices(&self) -> (&[u8], &[u8]) {
        match self {
            CodebookBacking::Mmap { mmap, pred_range, succ_range } => {
                (&mmap[pred_range.0..pred_range.1], &mmap[succ_range.0..succ_range.1])
            }
            CodebookBacking::Owned { pred, succ } => (pred.as_slice(), succ.as_slice()),
        }
    }
}

pub(super) struct DFlashDrafter {
    pub hp: DFlashHparams,
    pub emit_drafts: usize,
    codebooks: CodebookBacking,
    pred_kind: u32,
    succ_kind: u32,
    pub shards: Vec<DFlashShard>,
    fc_split: bool,
    pub ring_begin: usize,
    pub ring_end: usize,
    pub tap_cap: usize,
    /// Deferred prefill tap `(base_pos, rows)` still sitting in `df_shard.tap` not yet ingested into
    /// the DFlash2 KV ring; discarded for free if a subsequent `>= sliding_window` prefill batch arrives.
    pending_tap: Option<(usize, usize)>,
    draft_meta_host: Vec<u32>,
    graph_warm: [bool; MAX_VERIFY_ROWS + 1],
    ingest_graph_warm: [bool; MAX_VERIFY_ROWS + 1],
    /// Per-slot saved DFlash2 ring cursors and graph warm state when multi-slot S1 is active.
    slots: Vec<DFlashSlotState>,
    active_slot: usize,
    combined_single: bool,
    combined_graph_warm: [bool; MAX_VERIFY_ROWS + 1],
    combined_ingest_graph_warm: [bool; MAX_VERIFY_ROWS + 1],
    /// Bounded symmetric LRU E2 ingest graph cache (solo `ingest_at` + batched `ingest_batch_slots`, bit 61).
    e2_ingest_graphs: E2GraphCache<IngestGraphKey>,
    /// Bounded symmetric LRU E2 batched draft graph cache keyed by `(k, slot_ids, cap_depths)` (bit 62).
    e2_draft_graphs: E2GraphCache<u64>,
    draft_meta_batch_host: Vec<u32>,
}

fn promote_dense_f16(gpu: &mut Backend, m: Dense) -> Result<Dense> {
    if m.kind == 1 {
        return Ok(m);
    }
    let f16_buf = match gpu.buffer(m.rows * m.cols * 2) {
        Ok(b) => b,
        Err(err) => {
            let _ = gpu.release_buffer(m.buffer);
            return Err(err);
        }
    };
    if let Err(err) = gpu.test_expand(&m.buffer, m.kind, m.rows, m.cols, &f16_buf, false) {
        let _ = gpu.release_buffer(f16_buf);
        let _ = gpu.release_buffer(m.buffer);
        return Err(err);
    }
    let _ = gpu.release_buffer(m.buffer);
    Ok(Dense { buffer: f16_buf, kind: 1, rows: m.rows, cols: m.cols })
}

fn is_q8_wide_dense(m: &Dense) -> bool {
    // On CUDA (`sm_80+`), `gemv_q8_wmma` (`mma.sync` INT8) is ~2.5x faster than `dense_q_wmma_cuda_kernel`
    // (FP16-dequant MMA) on DFlash2's Q8_0 layers (21 ms -> 8.4 ms). On HIP RDNA4, `muse_wmma_linears`
    // (`dense_q_wmma_rdna4_kernel`) batches Q/K/V and Gate/Up in 1 launch with LDS staging (~0.4-0.5 ms
    // faster than `gemv_q8_wmma`'s lane-split + separate global Q8 quantize launches).
    cfg!(feature = "cuda") && matches!(m.kind, 8 | 12 | 13 | 14 | 23) && m.cols % 256 == 0
}

fn dense_q_wmma_supported(m: &Dense) -> bool {
    let align = match m.kind {
        1 | 8 => 64,
        12 | 13 | 14 | 23 => 256,
        _ => return false,
    };
    m.cols > 0 && (m.cols % align) == 0
}

fn validate_dflash_file(path: &Path, expected_width: Option<usize>) -> bool {
    let Ok(mut f) = File::open(path) else { return false };
    let Ok(header) = straydog_gguf::inspect(&mut f) else { return false };
    if header.architecture != super::DFLASH_ARCHITECTURE {
        return false;
    }
    let Ok(df) = DFlashHparams::from_header(&header) else { return false };
    expected_width.is_none_or(|w| df.width == w) && df.block_size >= 2 && df.block_size <= MAX_VERIFY_ROWS
}

/// Resolve an explicit `-md` file or directory, or search `root`, `root/dflash*`, `root/../dflash*`, and `root/..`
/// for a Muse-Glimmer DFlash2 GGUF (preferring larger/higher-precision files when multiple exist).
pub fn find_dflash_gguf_in(root: &Path, expected_width: Option<usize>) -> Option<PathBuf> {
    crate::arch::common::find_gguf_sidecar_in(root, "dflash", true, |p| validate_dflash_file(p, expected_width))
}

/// Search `root`, `root/dflash`, and `root/../dflash` for a compatible Muse-Glimmer DFlash2 GGUF.
pub fn find_dflash_gguf(root: &Path, target: &Hparams) -> Option<PathBuf> {
    find_dflash_gguf_in(root, Some(target.width))
}

/// Default cap for target-layer tap buffering (matches Muse-Glimmer DFlash2's 2048 sliding window).
pub const DEFAULT_DFLASH_TAP_CAP: usize = 2048;

/// Compute the target-layer tap capacity for a given prefill batch size.
pub fn tap_cap_for_batch(batch: usize) -> usize {
    batch.min(DEFAULT_DFLASH_TAP_CAP).max(MAX_VERIFY_ROWS)
}

/// Estimate per-GPU VRAM bytes required to host the companion DFlash2 drafter from an already-parsed header.
pub fn estimate_dflash_vram_bytes_from_header(header: &ModelHeader, parts: usize, tap_cap: usize) -> Result<u64> {
    let df = DFlashHparams::from_header(header)?;
    let p = parts.max(1) as u64;
    let n_taps = df.target_layers.len();
    let fc_split = parts > 1 && n_taps >= parts && df.width % 256 == 0;
    let max_tap_share = if fc_split { n_taps.div_ceil(parts) } else { n_taps };
    let mut weights = 0u64;
    for t in &header.tensors {
        if t.name == "selector_predecessor.weight" || t.name == "selector_successor.weight" {
            continue; // host-resident BF16 codebooks (0 VRAM)
        }
        if fc_split && t.name == "fc.weight" {
            weights += (t.bytes * max_tap_share as u64).div_ceil(n_taps as u64);
            continue;
        }
        let divided = t.name.ends_with(".attn_q.weight")
            || t.name.ends_with(".attn_k.weight")
            || t.name.ends_with(".attn_v.weight")
            || t.name.ends_with(".attn_output.weight")
            || t.name.ends_with(".ffn_gate.weight")
            || t.name.ends_with(".ffn_up.weight")
            || t.name.ends_with(".ffn_down.weight");
        weights += if divided { t.bytes.div_ceil(p) } else { t.bytes };
    }
    let kv_share = (df.kv_heads / parts.max(1)) as u64;
    let q_share = (df.heads / parts.max(1)) as u64;
    let ffn_share = (df.ffn / parts.max(1)) as u64;
    let rings = df.layers as u64 * 2 * df.sliding_window as u64 * kv_share * df.head_dim as u64 * 2;
    let eff_tap_cap = tap_cap.min(df.sliding_window.max(MAX_VERIFY_ROWS)).max(MAX_VERIFY_ROWS) as u64;
    let ingest_cap = eff_tap_cap.max(df.block_size as u64);
    let tap = eff_tap_cap * max_tap_share as u64 * df.width as u64 * 4;
    let ctx = ingest_cap * df.width as u64 * 4;
    let ctx_part = if fc_split { 256 * df.width as u64 * 4 } else { 0 };
    let ctx_kv = 2 * ingest_cap * kv_share * df.head_dim as u64 * 4;
    let ingest_pos = ingest_cap * 4;
    let bs = df.block_size as u64;
    let top_k = df.selector_top_k.max(1) as u64;
    let pack_words = bs * (2 * top_k + df.selector_rank as u64);
    let block_work = (bs * (6 * df.width as u64 + df.conv_proj_dim() as u64 + 2 * q_share * df.head_dim as u64
        + 2 * kv_share * df.head_dim as u64 + 3 * ffn_share)
        + pack_words) * 4
        + bs * 32 * top_k * 8
        + (32 << 20);
    Ok(weights + rings + tap + ctx + ctx_part + ctx_kv + ingest_pos + block_work)
}

/// Estimate per-GPU VRAM bytes required to host the companion DFlash2 drafter on `parts` GPUs.
pub fn estimate_dflash_vram_bytes(path: &Path, parts: usize, tap_cap: usize) -> Result<u64> {
    let mut f = File::open(path).map_err(|e| format!("open DFlash GGUF {}: {e}", path.display()))?;
    let header = straydog_gguf::inspect(&mut f).map_err(|e| format!("inspect DFlash GGUF: {e}"))?;
    estimate_dflash_vram_bytes_from_header(&header, parts, tap_cap)
}

fn tensor_from_mmap<'a>(mmap: &'a Mmap, map: &HashMap<&str, &TensorInfo>, name: &str) -> Result<Tensor<'a>> {
    let info = map
        .get(name)
        .ok_or_else(|| format!("DFlash GGUF missing tensor '{name}'"))?;
    let start = info.offset as usize;
    let end = start
        .checked_add(info.bytes as usize)
        .ok_or_else(|| format!("DFlash tensor '{name}' range overflow"))?;
    let data = mmap
        .get(start..end)
        .ok_or_else(|| format!("DFlash tensor '{name}' out of file bounds"))?;
    Ok(Tensor {
        kind: info.quant_type,
        dims: info.dimensions.iter().map(|&d| d as usize).collect(),
        data,
    })
}

impl DFlashDrafter {
    pub fn load(
        path: &Path,
        target: &Hparams,
        shards: &mut [Shard],
        tap_cap: usize,
        emit_override: Option<usize>,
        decode_token: impl Fn(u32) -> Result<Vec<f32>>,
    ) -> Result<Self> {
        let mut file = File::open(path).map_err(|e| format!("open DFlash GGUF {}: {e}", path.display()))?;
        let header: ModelHeader = straydog_gguf::inspect(&mut file).map_err(|e| format!("inspect DFlash GGUF: {e}"))?;
        // SAFETY: read-only mapping of the DFlash GGUF file kept alive inside DFlashDrafter.
        let mmap = unsafe { Mmap::map(&file).map_err(|e| format!("mmap DFlash GGUF: {e}"))? };
        let tmap: HashMap<&str, &TensorInfo> = header.tensors.iter().map(|t| (t.name.as_str(), t)).collect();
        let pred_info = tmap.get("selector_predecessor.weight").ok_or("DFlash missing selector_predecessor.weight")?;
        let succ_info = tmap.get("selector_successor.weight").ok_or("DFlash missing selector_successor.weight")?;
        let pred_end = (pred_info.offset as usize).checked_add(pred_info.bytes as usize).ok_or("DFlash predecessor range overflow")?;
        let succ_end = (succ_info.offset as usize).checked_add(succ_info.bytes as usize).ok_or("DFlash successor range overflow")?;
        if pred_end > mmap.len() || succ_end > mmap.len() {
            return Err("DFlash selector codebook out of bounds".into());
        }
        let pred_range = (pred_info.offset as usize, pred_end);
        let succ_range = (succ_info.offset as usize, succ_end);
        let pred_kind = pred_info.quant_type;
        let succ_kind = succ_info.quant_type;
        let (hp, fc_split, eff_tap_cap, df_shards) = Self::load_weights(
            &header,
            target,
            shards,
            tap_cap,
            &mmap[pred_range.0..pred_range.1],
            pred_kind,
            &mmap[succ_range.0..succ_range.1],
            succ_kind,
            |name| tensor_from_mmap(&mmap, &tmap, name),
            decode_token,
        )?;
        let draft_meta_host = vec![0u32; DRAFT_POS_WORDS + hp.block_size];
        let emit_drafts = configured_emit_drafts(hp.block_size, emit_override);
        Ok(Self {
            hp,
            emit_drafts,
            codebooks: CodebookBacking::Mmap { mmap, pred_range, succ_range },
            pred_kind,
            succ_kind,
            shards: df_shards,
            fc_split,
            ring_begin: 0,
            ring_end: 0,
            tap_cap: eff_tap_cap,
            pending_tap: None,
            draft_meta_host,
            graph_warm: [false; MAX_VERIFY_ROWS + 1],
            ingest_graph_warm: [false; MAX_VERIFY_ROWS + 1],
            slots: Vec::new(),
            active_slot: 0,
            combined_single: false,
            combined_graph_warm: [false; MAX_VERIFY_ROWS + 1],
            combined_ingest_graph_warm: [false; MAX_VERIFY_ROWS + 1],
            e2_ingest_graphs: E2GraphCache::new(MAX_E2_INGEST_GRAPHS, 2, 128, MUSE_DFLASH_INGEST_KEY_BIT),
            e2_draft_graphs: E2GraphCache::new(MAX_E2_DRAFT_GRAPHS, 2, 128, MUSE_DFLASH_DRAFT_KEY_BIT),
            draft_meta_batch_host: Vec::new(),
        })
    }

    /// Load a verified pinned DFlash2 GGUF opened via [`Pinned::open`]. Every weight tensor and both
    /// host-resident selector codebooks are authenticated block-by-block against their fs-verity tree.
    pub fn load_pinned(
        pinned: &Pinned,
        target: &Hparams,
        shards: &mut [Shard],
        tap_cap: usize,
        emit_override: Option<usize>,
        decode_token: impl Fn(u32) -> Result<Vec<f32>>,
    ) -> Result<Self> {
        let (pred_kind, _) = pinned.tensor_shape("selector_predecessor.weight")?;
        let (succ_kind, _) = pinned.tensor_shape("selector_successor.weight")?;
        let pred = pinned.tensor_copy("selector_predecessor.weight")?;
        let succ = pinned.tensor_copy("selector_successor.weight")?;
        let (hp, fc_split, eff_tap_cap, df_shards) = Self::load_weights(
            &pinned.header,
            target,
            shards,
            tap_cap,
            &pred,
            pred_kind,
            &succ,
            succ_kind,
            |name| pinned.tensor(name),
            decode_token,
        )?;
        let draft_meta_host = vec![0u32; DRAFT_POS_WORDS + hp.block_size];
        let emit_drafts = configured_emit_drafts(hp.block_size, emit_override);
        Ok(Self {
            hp,
            emit_drafts,
            codebooks: CodebookBacking::Owned { pred, succ },
            pred_kind,
            succ_kind,
            shards: df_shards,
            fc_split,
            ring_begin: 0,
            ring_end: 0,
            tap_cap: eff_tap_cap,
            pending_tap: None,
            draft_meta_host,
            graph_warm: [false; MAX_VERIFY_ROWS + 1],
            ingest_graph_warm: [false; MAX_VERIFY_ROWS + 1],
            slots: Vec::new(),
            active_slot: 0,
            combined_single: false,
            combined_graph_warm: [false; MAX_VERIFY_ROWS + 1],
            combined_ingest_graph_warm: [false; MAX_VERIFY_ROWS + 1],
            e2_ingest_graphs: E2GraphCache::new(MAX_E2_INGEST_GRAPHS, 2, 128, MUSE_DFLASH_INGEST_KEY_BIT),
            e2_draft_graphs: E2GraphCache::new(MAX_E2_DRAFT_GRAPHS, 2, 128, MUSE_DFLASH_DRAFT_KEY_BIT),
            draft_meta_batch_host: Vec::new(),
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn load_weights<'a>(
        header: &ModelHeader,
        target: &Hparams,
        shards: &mut [Shard],
        tap_cap: usize,
        pred_bytes: &[u8],
        pred_kind: u32,
        succ_bytes: &[u8],
        succ_kind: u32,
        get: impl Fn(&str) -> Result<Tensor<'a>>,
        decode_token: impl Fn(u32) -> Result<Vec<f32>>,
    ) -> Result<(DFlashHparams, bool, usize, Vec<DFlashShard>)> {
        let hp = DFlashHparams::from_header(header)?;
        let tap_cap = tap_cap.min(hp.sliding_window.max(MAX_VERIFY_ROWS)).max(MAX_VERIFY_ROWS);
        if hp.width != target.width {
            return Err(format!("DFlash width {} != target width {}", hp.width, target.width));
        }
        if hp.block_size < 2 || hp.block_size > MAX_VERIFY_ROWS {
            return Err(format!("unsupported DFlash block_size {}", hp.block_size));
        }
        let parts = shards.len();
        if hp.heads % parts != 0 || hp.kv_heads % parts != 0 || hp.ffn % parts != 0 {
            return Err(format!(
                "DFlash cannot TP-split heads={}/kv={}/ffn={} across {parts} GPUs",
                hp.heads, hp.kv_heads, hp.ffn
            ));
        }
        // Validate codebook dimensions and formats (BF16, Q8_0, etc.) against target vocabulary upfront.
        let _ = CandidateSelector::with_kinds(
            pred_bytes,
            pred_kind,
            succ_bytes,
            succ_kind,
            target.vocabulary,
            hp.selector_rank,
        )?;

        let q_share = hp.heads / parts;
        let kv_share = hp.kv_heads / parts;
        let ffn_share = hp.ffn / parts;
        let freqs_host: Vec<f32> = (0..hp.head_dim / 2)
            .map(|i| 1.0f32 / hp.rope_base.powf((2 * i) as f32 / hp.head_dim as f32))
            .collect();
        let freqs_bytes: &[u8] = unsafe { std::slice::from_raw_parts(freqs_host.as_ptr().cast(), freqs_host.len() * 4) };

        let mut mask_row = decode_token(hp.mask_token_id)?;
        if (hp.embedding_scale - 1.0).abs() > 1e-7 {
            for v in &mut mask_row {
                *v *= hp.embedding_scale;
            }
        }
        let mut mask_template = Vec::with_capacity((hp.block_size - 1) * hp.width);
        for _ in 1..hp.block_size {
            mask_template.extend_from_slice(&mask_row);
        }
        let ingest_cap = tap_cap.max(hp.block_size);
        let n_taps = hp.target_layers.len();
        // Column-split `fc.weight` and `tap` across TP shards even when `n_taps` is odd
        // (e.g. 5 target layers -> 3 + 2 on TP=2, both exact multiples of 256 cols at width=6656).
        let fc_split = parts > 1 && n_taps >= parts && hp.width % 256 == 0;
        let mut df_shards = Vec::with_capacity(parts);
        let mut allocated: Vec<Vec<Buffer>> = vec![Vec::new(); parts];

        let build_res = (|| -> Result<()> {
            for (part, shard) in shards.iter_mut().enumerate() {
                let gpu = &mut shard.gpu;
                let tracked = &mut allocated[part];
                let q_first = part * q_share;
                let kv_first = part * kv_share;
                let ffn_first = part * ffn_share;
                let (tap_first, tap_share) = if fc_split {
                    let base = n_taps / parts;
                    let extra = n_taps % parts;
                    (part * base + part.min(extra), base + usize::from(part < extra))
                } else {
                    (0, n_taps)
                };
                let fc_col_first = tap_first * hp.width;
                let fc_col_share = tap_share * hp.width;

                let track_buf = |tracked: &mut Vec<Buffer>, b: Buffer| -> Buffer {
                    tracked.push(b);
                    b
                };
                let track_dense = |tracked: &mut Vec<Buffer>, d: Dense| -> Dense {
                    tracked.push(d.buffer);
                    d
                };
                // Keep quantized weights (Q4_K/Q5_K/Q6_K/Q8_0/IQ4_XS) compact in VRAM so direct quantized
                // WMMA (dense_q_wmma on RDNA4 & CUDA sm_80+) reads 2-3.5x fewer bytes than F16 without
                // bloating VRAM. Only promote BF16 (kind 30, e.g. conv_proj and selector_hidden) -> F16
                // once at load time (0 extra bytes of VRAM, eliminating per-pass BF16 expand + BLAS launches).
                let maybe_bf16_to_f16 = |gpu: &mut Backend, m: Dense| -> Result<Dense> {
                    if m.kind == 30 { promote_dense_f16(gpu, m) } else { Ok(m) }
                };

                let fc = track_dense(
                    tracked,
                    if fc_split {
                        upload_dense_cols(gpu, &get("fc.weight")?, "fc.weight", fc_col_first, fc_col_share, false)?
                    } else {
                        upload_dense_rows(gpu, &get("fc.weight")?, "fc.weight", 0, hp.width, false)?
                    },
                );
                let enc_norm = track_buf(tracked, upload_f32_tensor(gpu, &get("enc.output_norm.weight")?, "enc.output_norm.weight")?);
                let output_norm = track_buf(tracked, upload_f32_tensor(gpu, &get("output_norm.weight")?, "output_norm.weight")?);
                let selector_hidden = upload_dense_rows(
                    gpu,
                    &get("selector_hidden.weight")?,
                    "selector_hidden.weight",
                    0,
                    hp.selector_rank,
                    false,
                )?;
                let selector_hidden = track_dense(tracked, maybe_bf16_to_f16(gpu, selector_hidden)?);
                let rope_freqs = track_buf(tracked, gpu.upload_bytes(freqs_bytes)?);

                let mut layers = Vec::with_capacity(hp.layers);
                for l in 0..hp.layers {
                    let pfx = |s: &str| format!("blk.{l}.{s}");
                    let load_f32 = |gpu: &mut Backend, tracked: &mut Vec<Buffer>, s: &str| -> Result<Buffer> {
                        let n = pfx(s);
                        let b = upload_f32_tensor(gpu, &get(&n)?, &n)?;
                        tracked.push(b);
                        Ok(b)
                    };
                    let attn_norm = load_f32(gpu, tracked, "attn_norm.weight")?;
                    let attn_conv_base = load_f32(gpu, tracked, "attn_conv_base")?;
                    let attn_conv_proj = upload_dense_rows(gpu, &get(&pfx("attn_conv_proj.weight"))?, &pfx("attn_conv_proj.weight"), 0, hp.conv_proj_dim(), false)?;
                    let attn_conv_proj = track_dense(tracked, maybe_bf16_to_f16(gpu, attn_conv_proj)?);
                    let attn_q = track_dense(tracked, upload_dense_rows(gpu, &get(&pfx("attn_q.weight"))?, &pfx("attn_q.weight"), q_first * hp.head_dim, q_share * hp.head_dim, false)?);
                    let attn_k = track_dense(tracked, upload_dense_rows(gpu, &get(&pfx("attn_k.weight"))?, &pfx("attn_k.weight"), kv_first * hp.head_dim, kv_share * hp.head_dim, false)?);
                    let attn_v = track_dense(tracked, upload_dense_rows(gpu, &get(&pfx("attn_v.weight"))?, &pfx("attn_v.weight"), kv_first * hp.head_dim, kv_share * hp.head_dim, false)?);
                    let attn_q_norm = load_f32(gpu, tracked, "attn_q_norm.weight")?;
                    let attn_k_norm = load_f32(gpu, tracked, "attn_k_norm.weight")?;
                    let attn_output = track_dense(tracked, upload_dense_cols(gpu, &get(&pfx("attn_output.weight"))?, &pfx("attn_output.weight"), q_first * hp.head_dim, q_share * hp.head_dim, false)?);
                    let ffn_norm = load_f32(gpu, tracked, "ffn_norm.weight")?;
                    let ffn_conv_base = load_f32(gpu, tracked, "ffn_conv_base")?;
                    let ffn_conv_proj = upload_dense_rows(gpu, &get(&pfx("ffn_conv_proj.weight"))?, &pfx("ffn_conv_proj.weight"), 0, hp.conv_proj_dim(), false)?;
                    let ffn_conv_proj = track_dense(tracked, maybe_bf16_to_f16(gpu, ffn_conv_proj)?);
                    let ffn_gate = track_dense(tracked, upload_dense_rows(gpu, &get(&pfx("ffn_gate.weight"))?, &pfx("ffn_gate.weight"), ffn_first, ffn_share, false)?);
                    let ffn_up = track_dense(tracked, upload_dense_rows(gpu, &get(&pfx("ffn_up.weight"))?, &pfx("ffn_up.weight"), ffn_first, ffn_share, false)?);
                    let ffn_down = track_dense(tracked, upload_dense_cols(gpu, &get(&pfx("ffn_down.weight"))?, &pfx("ffn_down.weight"), ffn_first, ffn_share, false)?);

                    let ring_bytes = (hp.sliding_window * kv_share * hp.head_dim * 2) as u64;
                    let k_ring = track_buf(tracked, gpu.buffer(ring_bytes)?);
                    let v_ring = track_buf(tracked, gpu.buffer(ring_bytes)?);

                    layers.push(DFlashLayer {
                        attn_norm,
                        attn_conv_base,
                        attn_conv_proj,
                        attn_q,
                        attn_k,
                        attn_v,
                        attn_q_norm,
                        attn_k_norm,
                        attn_output,
                        ffn_norm,
                        ffn_conv_base,
                        ffn_conv_proj,
                        ffn_gate,
                        ffn_up,
                        ffn_down,
                        k_ring,
                        v_ring,
                    });
                }

                let alloc_bytes = |gpu: &mut Backend, tracked: &mut Vec<Buffer>, bytes: u64| -> Result<Buffer> {
                    let b = gpu.buffer(bytes)?;
                    tracked.push(b);
                    Ok(b)
                };
                let floats = |gpu: &mut Backend, tracked: &mut Vec<Buffer>, n: usize| alloc_bytes(gpu, tracked, (n * 4) as u64);
                let bs = hp.block_size;
                let w = hp.width;
                let h_template = floats(gpu, tracked, (bs - 1) * w)?;
                gpu.write_buffer(&h_template, 0, &mask_template)?;
                let top_k = hp.selector_top_k.max(1);
                let pack_words = bs * (2 * top_k + hp.selector_rank);
                df_shards.push(DFlashShard {
                    q_share,
                    kv_share,
                    ffn_share,
                    tap_first,
                    tap_share,
                    fc,
                    enc_norm,
                    output_norm,
                    selector_hidden,
                    rope_freqs,
                    layers,
                    slot_rings: Vec::new(),
                    tap: floats(gpu, tracked, tap_cap * tap_share * w)?,
                    ctx: floats(gpu, tracked, ingest_cap * w)?,
                    ctx_part: if fc_split { Some(floats(gpu, tracked, 256 * w)?) } else { None },
                    ctx_k: floats(gpu, tracked, ingest_cap * kv_share * hp.head_dim)?,
                    ctx_v: floats(gpu, tracked, ingest_cap * kv_share * hp.head_dim)?,
                    ingest_pos: floats(gpu, tracked, ingest_cap)?,
                    h_template,
                    h: floats(gpu, tracked, bs * w)?,
                    draft_meta: floats(gpu, tracked, DRAFT_POS_WORDS + bs)?,
                    normed: floats(gpu, tracked, bs * w)?,
                    dyn_w: floats(gpu, tracked, bs * hp.conv_proj_dim())?,
                    conv_in: floats(gpu, tracked, bs * w)?,
                    q: floats(gpu, tracked, bs * q_share * hp.head_dim)?,
                    k: floats(gpu, tracked, bs * kv_share * hp.head_dim)?,
                    v: floats(gpu, tracked, bs * kv_share * hp.head_dim)?,
                    attn_out: floats(gpu, tracked, bs * q_share * hp.head_dim)?,
                    sub_part: floats(gpu, tracked, bs * w)?,
                    sub_out: floats(gpu, tracked, bs * w)?,
                    ffn_gate: floats(gpu, tracked, bs * ffn_share)?,
                    ffn_up: floats(gpu, tracked, bs * ffn_share)?,
                    ffn_hidden: floats(gpu, tracked, bs * ffn_share)?,
                    out_pack: alloc_bytes(gpu, tracked, (pack_words * 4) as u64)?,
                    out_pack_host: vec![0u32; pack_words],
                    topk_scratch: alloc_bytes(gpu, tracked, (bs * 32 * top_k * 8) as u64)?,
                    batch_work: None,
                });
            }
            Ok(())
        })();

        if let Err(err) = build_res {
            for (shard, bufs) in shards.iter_mut().zip(allocated) {
                for buf in bufs {
                    let _ = shard.gpu.release_buffer(buf);
                }
            }
            return Err(err);
        }

        Ok((hp, fc_split, tap_cap, df_shards))
    }

    /// Per-GPU VRAM bytes needed by one additional S1 slot's DFlash2 KV rings.
    pub fn ring_bytes_per_shard(&self) -> u64 {
        let Some(df0) = self.shards.first() else {
            return 0;
        };
        df0.layers.iter().map(|ly| ly.k_ring.bytes + ly.v_ring.bytes).sum()
    }

    /// Allocate independent DFlash2 KV rings for `total_slots` S1 slots (slot 0 reuses existing rings).
    /// Rolls back all newly allocated buffers on error so `Single` remains untouched.
    pub fn configure_slots(&mut self, shards: &mut [Shard], total_slots: usize) -> Result<()> {
        if total_slots <= 1 {
            return Ok(());
        }
        let mut newly_alloc: Vec<Vec<Buffer>> = vec![Vec::new(); shards.len()];
        let mut built: Vec<Vec<Vec<(Buffer, Buffer)>>> = Vec::with_capacity(shards.len());
        let mut built_batch: Vec<DFlashBatchWork> = Vec::with_capacity(shards.len());
        let max_batch_slots = total_slots.min(MAX_BATCH_DRAFT_SLOTS);
        let max_rows = max_batch_slots * self.hp.block_size;
        let w = self.hp.width;
        let conv_dim = self.hp.conv_proj_dim();
        let meta_stride = DRAFT_POS_WORDS + self.hp.block_size;
        let build_res: Result<()> = (|| {
            for ((shard, df), tracked) in shards.iter_mut().zip(&self.shards).zip(&mut newly_alloc) {
                let mut per_slot: Vec<Vec<(Buffer, Buffer)>> = Vec::with_capacity(total_slots);
                per_slot.push(df.layers.iter().map(|ly| (ly.k_ring, ly.v_ring)).collect());
                for _ in 1..total_slots {
                    let mut rings = Vec::with_capacity(df.layers.len());
                    for ly in &df.layers {
                        let k = shard.gpu.buffer(ly.k_ring.bytes)?;
                        tracked.push(k);
                        let v = shard.gpu.buffer(ly.v_ring.bytes)?;
                        tracked.push(v);
                        rings.push((k, v));
                    }
                    per_slot.push(rings);
                }
                built.push(per_slot);
                let alloc_f = |gpu: &mut Backend, tr: &mut Vec<Buffer>, n: usize| -> Result<Buffer> {
                    let b = gpu.buffer((n * 4) as u64)?;
                    tr.push(b);
                    Ok(b)
                };
                built_batch.push(DFlashBatchWork {
                    max_slots: max_batch_slots,
                    h: alloc_f(&mut shard.gpu, tracked, max_rows * w)?,
                    draft_meta: alloc_f(&mut shard.gpu, tracked, max_batch_slots * meta_stride)?,
                    normed: alloc_f(&mut shard.gpu, tracked, max_rows * w)?,
                    dyn_w: alloc_f(&mut shard.gpu, tracked, max_rows * conv_dim)?,
                    conv_in: alloc_f(&mut shard.gpu, tracked, max_rows * w)?,
                    q: alloc_f(&mut shard.gpu, tracked, max_rows * df.q_share * self.hp.head_dim)?,
                    k: alloc_f(&mut shard.gpu, tracked, max_rows * df.kv_share * self.hp.head_dim)?,
                    v: alloc_f(&mut shard.gpu, tracked, max_rows * df.kv_share * self.hp.head_dim)?,
                    attn_out: alloc_f(&mut shard.gpu, tracked, max_rows * df.q_share * self.hp.head_dim)?,
                    sub_part: alloc_f(&mut shard.gpu, tracked, max_rows * w)?,
                    sub_out: alloc_f(&mut shard.gpu, tracked, max_rows * w)?,
                    ffn_gate: alloc_f(&mut shard.gpu, tracked, max_rows * df.ffn_share)?,
                    ffn_up: alloc_f(&mut shard.gpu, tracked, max_rows * df.ffn_share)?,
                    ffn_hidden: alloc_f(&mut shard.gpu, tracked, max_rows * df.ffn_share)?,
                });
            }
            Ok(())
        })();
        if let Err(err) = build_res {
            for (shard, bufs) in shards.iter_mut().zip(newly_alloc) {
                for buf in bufs {
                    let _ = shard.gpu.release_buffer(buf);
                }
            }
            return Err(err);
        }
        for ((df, per_slot), bw) in self.shards.iter_mut().zip(built).zip(built_batch) {
            df.slot_rings = per_slot;
            df.batch_work = Some(bw);
        }
        self.draft_meta_batch_host = vec![0u32; max_batch_slots * meta_stride];
        self.slots = vec![DFlashSlotState::default(); total_slots];
        self.active_slot = 0;
        self.save_active_slot();
        Ok(())
    }

    fn save_active_slot(&mut self) {
        if let Some(st) = self.slots.get_mut(self.active_slot) {
            st.ring_begin = self.ring_begin;
            st.ring_end = self.ring_end;
            st.pending_tap = self.pending_tap;
            st.graph_warm = self.graph_warm;
            st.ingest_graph_warm = self.ingest_graph_warm;
        }
    }

    fn load_active_slot(&mut self) {
        if let Some(st) = self.slots.get(self.active_slot) {
            self.ring_begin = st.ring_begin;
            self.ring_end = st.ring_end;
            self.pending_tap = st.pending_tap;
            self.graph_warm = st.graph_warm;
            self.ingest_graph_warm = st.ingest_graph_warm;
        }
        for df in &mut self.shards {
            if let Some(rings) = df.slot_rings.get(self.active_slot) {
                for (ly, &(k, v)) in df.layers.iter_mut().zip(rings) {
                    ly.k_ring = k;
                    ly.v_ring = v;
                }
            }
        }
    }

    /// Switch active DFlash2 KV rings and cursors to `slot` in O(1). Caller must flush any pending
    /// tap on the previous slot before calling this.
    pub fn select_slot(&mut self, slot: usize) {
        if self.slots.is_empty() || slot == self.active_slot {
            return;
        }
        debug_assert!(slot < self.slots.len());
        self.save_active_slot();
        self.active_slot = slot;
        self.load_active_slot();
    }

    /// Reset only `slot`'s DFlash2 ring cursors without disturbing any other slot.
    pub fn reset_slot(&mut self, slot: usize, floor_pos: usize) {
        if self.slots.is_empty() || slot == self.active_slot {
            self.reset(floor_pos);
            self.save_active_slot();
            return;
        }
        if let Some(st) = self.slots.get_mut(slot) {
            st.ring_begin = floor_pos;
            st.ring_end = floor_pos;
            st.pending_tap = None;
        }
    }

    /// Mark `slot`'s DFlash2 ring cursors empty after a recoverable PartLink void pass so the next
    /// in-place checkpoint restore always reloads the ring from snapshot.
    pub(super) fn invalidate_slot_ring(&mut self, slot: usize) {
        self.reset_slot(slot, 0);
    }

    /// Toggle combined-single mode (uses a distinct Graph key tag so combined passes never alias
    /// with split-slot graphs).
    pub fn set_combined_single(&mut self, combined: bool) {
        self.combined_single = combined;
        for s in 0..self.slots.len().max(1) {
            self.reset_slot(s, 0);
        }
    }

    fn graph_slot_tag(&self) -> u64 {
        if self.combined_single {
            COMBINED_GRAPH_TAG
        } else {
            self.active_slot as u64
        }
    }

    pub fn reset(&mut self, floor_pos: usize) {
        self.ring_begin = floor_pos;
        self.ring_end = floor_pos;
        self.pending_tap = None;
    }

    /// Restore the DFlash2 KV ring valid range `[ring_begin, ring_end)` after a checkpoint H2D restore.
    pub fn restore_cursors(&mut self, ring_begin: usize, ring_end: usize) {
        let end = ring_end;
        let begin = ring_begin.min(end).max(end.saturating_sub(self.hp.sliding_window));
        self.ring_begin = begin;
        self.ring_end = end;
        self.pending_tap = None;
    }

    /// Access one shard/layer's GPU KV ring buffers `(k_ring, v_ring)` for checkpoint D2H/H2D transfers.
    pub(super) fn layer_ring_buffers(&self, shard: usize, layer: usize) -> (&Buffer, &Buffer) {
        let ly = &self.shards[shard].layers[layer];
        (&ly.k_ring, &ly.v_ring)
    }

    /// Snapshot geometry `(layers, sliding_window, kv_heads, head_dim)` of the attached DFlash2 drafter.
    pub fn snapshot_shape(&self) -> (usize, usize, usize, usize) {
        (self.hp.layers, self.hp.sliding_window, self.hp.kv_heads, self.hp.head_dim)
    }

    /// Rewind the DFlash2 KV ring to `new_pos` after a same-lineage target rewind,
    /// keeping all ring entries not overwritten by positions in `new_pos..ring_end`.
    pub fn rewind(&mut self, new_pos: usize) {
        self.pending_tap = None;
        let floor = self.ring_end.saturating_sub(self.hp.sliding_window);
        self.ring_end = self.ring_end.min(new_pos);
        self.ring_begin = self.ring_begin.max(floor).min(self.ring_end);
    }

    /// Record a completed `forward` batch's tap as pending without immediately running `df.fc` + K/V
    /// projection; if another full-window batch follows immediately (multi-batch prefill), it skips
    /// projecting discarded intermediate tokens altogether.
    pub fn defer_tap(&mut self, base_pos: usize, rows: usize) {
        self.pending_tap = Some((base_pos, rows));
    }

    /// Before overwriting `df_shard.tap` with a new batch of `next_rows`: discard any pending tap
    /// if `next_rows >= sliding_window`, otherwise flush it into the KV ring first.
    pub fn prepare_for_tap(&mut self, shards: &mut [Shard], linked: bool, part_linked: bool, next_rows: usize, half: bool) -> Result<()> {
        if let Some((base_pos, rows)) = self.pending_tap.take() {
            if next_rows < self.hp.sliding_window {
                self.ingest(shards, linked, part_linked, base_pos, rows, half)?;
            }
        }
        Ok(())
    }

    /// Flush any deferred tap into the DFlash2 KV ring (called before drafting).
    pub fn flush_pending(&mut self, shards: &mut [Shard], linked: bool, part_linked: bool, half: bool) -> Result<()> {
        if let Some((base_pos, rows)) = self.pending_tap.take() {
            self.ingest(shards, linked, part_linked, base_pos, rows, half)?;
        }
        Ok(())
    }

    /// Ingest the trailing `min(rows, sliding_window)` tapped target-layer features
    /// (written at positions `base_pos..base_pos + rows`) into every DFlash2 layer's FP16 KV ring.
    /// Chunks `fc` into slices of at most 256 rows so `feat_dim = 33,280` never exceeds 64 MiB scratch,
    /// and graph-captures small decode/verify ingests (`keep <= MAX_VERIFY_ROWS`).
    pub fn ingest(&mut self, shards: &mut [Shard], linked: bool, part_linked: bool, base_pos: usize, rows: usize, half: bool) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        let copy_rows = rows.min(self.tap_cap);
        let tap_base_pos = base_pos + (rows - copy_rows);
        let skip = copy_rows.saturating_sub(self.hp.sliding_window);
        let keep = copy_rows - skip;
        let start_pos = tap_base_pos + skip;

        let positions: Vec<i32> = (0..keep).map(|i| (start_pos + i) as i32).collect();
        for (shard, df) in shards.iter_mut().zip(&mut self.shards) {
            shard.gpu.write_buffer(&df.ingest_pos, 0, &positions)?;
        }

        let can_graph = skip == 0
            && keep >= 1
            && keep <= MAX_VERIFY_ROWS
            && (!self.fc_split || shards.len() == 1 || linked || part_linked);
        if can_graph {
            let key = (self.graph_slot_tag() << 40) | (300u64 + keep as u64);
            let warm = if self.combined_single {
                self.combined_ingest_graph_warm[keep]
            } else {
                self.ingest_graph_warm[keep]
            };
            if !warm {
                self.run_ingest_body(shards, linked, part_linked, skip, keep, half)?;
                if self.combined_single {
                    self.combined_ingest_graph_warm[keep] = true;
                } else {
                    self.ingest_graph_warm[keep] = true;
                }
            } else {
                let mut gpus: Vec<&mut Backend> = shards.iter_mut().map(|s| &mut s.gpu).collect();
                let replayed = Backend::graph_run_all(&mut gpus, key)?;
                if !replayed {
                    let mut begun = 0usize;
                    let mut begin_err = None;
                    for shard in shards.iter_mut() {
                        match shard.gpu.graph_begin() {
                            Ok(()) => begun += 1,
                            Err(err) => {
                                begin_err = Some(err);
                                break;
                            }
                        }
                    }
                    if let Some(err) = begin_err {
                        for shard in shards[..begun].iter_mut() {
                            let _ = shard.gpu.graph_end(key, false);
                        }
                        return Err(err);
                    }
                    let recorded = self.run_ingest_body(shards, linked, part_linked, skip, keep, half);
                    let keep_graph = recorded.is_ok();
                    for shard in shards.iter_mut() {
                        shard.gpu.graph_end(key, keep_graph)?;
                    }
                    recorded?;
                    let mut gpus: Vec<&mut Backend> = shards.iter_mut().map(|s| &mut s.gpu).collect();
                    if !Backend::graph_run_all(&mut gpus, key)? {
                        return Err("recorded Muse-Glimmer DFlash2 ingest graph went missing".into());
                    }
                }
            }
        } else {
            self.run_ingest_body(shards, linked, part_linked, skip, keep, half)?;
        }

        if self.ring_begin == self.ring_end || start_pos > self.ring_end {
            self.ring_begin = start_pos;
        } else {
            self.ring_begin = self.ring_begin.min(start_pos);
        }
        self.ring_end = start_pos + keep;
        if self.ring_end > self.ring_begin + self.hp.sliding_window {
            self.ring_begin = self.ring_end - self.hp.sliding_window;
        }
        Ok(())
    }

    /// Ingest `keep` target tap rows starting at `tap_off` inside `df.tap` into the active slot's
    /// DFlash2 KV ring at `base_pos..base_pos + keep`. Uses a distinct graph key carrying `tap_off`
    /// whenever `tap_off > 0` so E2 never aliases E1's `tap_off == 0` graph (P0-2).
    #[allow(clippy::too_many_arguments)]
    pub fn ingest_at(
        &mut self,
        shards: &mut [Shard],
        linked: bool,
        part_linked: bool,
        tap_off: usize,
        base_pos: usize,
        keep: usize,
        half: bool,
    ) -> Result<()> {
        if keep == 0 {
            return Ok(());
        }
        if tap_off == 0 {
            return self.ingest(shards, linked, part_linked, base_pos, keep, half);
        }
        if tap_off + keep > self.tap_cap || keep > MAX_VERIFY_ROWS {
            return Err(format!(
                "DFlash2 ingest_at out of bounds: tap_off={tap_off}, keep={keep}, tap_cap={}",
                self.tap_cap
            ));
        }
        let positions: Vec<i32> = (0..keep).map(|i| (base_pos + i) as i32).collect();
        for (shard, df) in shards.iter_mut().zip(&mut self.shards) {
            shard.gpu.write_buffer(&df.ingest_pos, 0, &positions)?;
        }
        let key = IngestGraphKey::Single {
            slot_tag: self.graph_slot_tag(),
            tap_off,
            keep,
        };
        let graph_eligible = !self.fc_split || shards.len() == 1 || linked || part_linked;
        if graph_eligible {
            if let Some(phys_key) = self.e2_ingest_graphs.lookup(&key) {
                let mut gpus: Vec<&mut Backend> = shards.iter_mut().map(|s| &mut s.gpu).collect();
                let replayed = Backend::graph_run_all(&mut gpus, phys_key)?;
                if !replayed {
                    self.run_ingest_body(shards, linked, part_linked, tap_off, keep, half)?;
                    // Re-arm capture if backend cleared graphs (e.g. after weight repack).
                    self.e2_ingest_graphs.invalidate(&key);
                }
            } else if self.e2_ingest_graphs.should_capture(&key) {
                // Capture only shapes seen at least twice so one-off tail lengths never consume graph slots (P1-3).
                let phys_id = self.e2_ingest_graphs.reserve_id();
                let phys_key = self.e2_ingest_graphs.phys_key(phys_id);
                let mut begun = 0usize;
                let mut begin_err = None;
                for shard in shards.iter_mut() {
                    match shard.gpu.graph_begin() {
                        Ok(()) => begun += 1,
                        Err(err) => {
                            begin_err = Some(err);
                            break;
                        }
                    }
                }
                if let Some(err) = begin_err {
                    for shard in shards[..begun].iter_mut() {
                        let _ = shard.gpu.graph_end(phys_key, false);
                    }
                    self.e2_ingest_graphs.recycle_id(phys_id);
                    return Err(err);
                }
                let recorded = self.run_ingest_body(shards, linked, part_linked, tap_off, keep, half);
                let keep_graph = recorded.is_ok();
                let mut end_err = None;
                for shard in shards.iter_mut() {
                    if let Err(err) = shard.gpu.graph_end(phys_key, keep_graph) {
                        if end_err.is_none() {
                            end_err = Some(err);
                        }
                    }
                }
                if let Err(err) = recorded {
                    self.e2_ingest_graphs.recycle_id(phys_id);
                    return Err(err);
                }
                if let Some(err) = end_err {
                    self.e2_ingest_graphs.recycle_id(phys_id);
                    return Err(err);
                }
                self.e2_ingest_graphs.insert(key, phys_id);
                let mut gpus: Vec<&mut Backend> = shards.iter_mut().map(|s| &mut s.gpu).collect();
                if !Backend::graph_run_all(&mut gpus, phys_key)? {
                    self.e2_ingest_graphs.invalidate(&key);
                    return Err("recorded Muse-Glimmer E2 DFlash2 ingest graph went missing".into());
                }
            } else {
                self.run_ingest_body(shards, linked, part_linked, tap_off, keep, half)?;
            }
        } else {
            self.run_ingest_body(shards, linked, part_linked, tap_off, keep, half)?;
        }
        if self.ring_begin == self.ring_end || base_pos > self.ring_end {
            self.ring_begin = base_pos;
        } else {
            self.ring_begin = self.ring_begin.min(base_pos);
        }
        self.ring_end = base_pos + keep;
        if self.ring_end > self.ring_begin + self.hp.sliding_window {
            self.ring_begin = self.ring_end - self.hp.sliding_window;
        }
        Ok(())
    }

    /// Compact accepted target tap rows from all committing E2 slots into `df.tap[0..global_path.len()]`
    /// in one GPU launch. `global_path` must be strictly increasing within `0..max_rows.min(16)`.
    pub fn compact_tap_global(&mut self, shards: &mut [Shard], max_rows: usize, global_path: &[usize]) -> Result<()> {
        if global_path.is_empty() || global_path.iter().enumerate().all(|(m, &p)| m == p) {
            return Ok(());
        }
        if max_rows > self.tap_cap || global_path.len() > MAX_VERIFY_ROWS {
            return Err(format!(
                "DFlash2 compact_tap_global out of bounds: max_rows={max_rows}, len={}, tap_cap={}",
                global_path.len(),
                self.tap_cap
            ));
        }
        let path_u32: Vec<u32> = global_path.iter().map(|&p| p as u32).collect();
        for (shard, df) in shards.iter_mut().zip(&mut self.shards) {
            let feat_dim = df.tap_share * self.hp.width;
            shard.gpu.muse_tap_compact(df.tap.base(), max_rows as u64, feat_dim as u64, &path_u32)?;
        }
        Ok(())
    }

    /// Batched E2 DFlash2 ingest across 2+ slots (S2-4): `df.tap[0..total_keep]` already holds the
    /// packed accepted taps for `entries = [(slot, pos0, keep)]` (`total_keep <= 16`). Runs ONE shared
    /// `fc` (+ TP all-reduce) + `enc_norm` + 5-layer `K/V` GEMM pass, then writes each slot's slice
    /// directly into its own `slot_rings[slot][l]`, with bounded Graph capture for steady-state shapes.
    #[allow(clippy::too_many_arguments)]
    pub fn ingest_batch_slots(
        &mut self,
        shards: &mut [Shard],
        linked: bool,
        part_linked: bool,
        entries: &[(usize, usize, usize)], // (slot, pos0, keep)
        half: bool,
    ) -> Result<()> {
        if entries.is_empty() {
            return Ok(());
        }
        let total_keep: usize = entries.iter().map(|&(_, _, k)| k).sum();
        if total_keep == 0 {
            return Ok(());
        }
        if total_keep > MAX_VERIFY_ROWS || total_keep > self.tap_cap {
            return Err(format!(
                "DFlash2 ingest_batch_slots out of bounds: total_keep={total_keep}, tap_cap={}",
                self.tap_cap
            ));
        }
        if self.shards.iter().any(|df| df.slot_rings.is_empty()) {
            return Err("DFlash2 ingest_batch_slots requires configured multi-slot rings".into());
        }
        let mut positions: Vec<i32> = Vec::with_capacity(total_keep);
        for &(_, pos0, keep) in entries {
            for j in 0..keep {
                positions.push((pos0 + j) as i32);
            }
        }
        for (shard, df) in shards.iter_mut().zip(&mut self.shards) {
            shard.gpu.write_buffer(&df.ingest_pos, 0, &positions)?;
        }

        let graph_eligible = entries.len() <= 4
            && (!self.fc_split || shards.len() == 1 || linked || part_linked);
        if graph_eligible {
            let mut raw = (entries.len() as u64) << 56;
            for (ci, &(slot, _, keep)) in entries.iter().enumerate() {
                let packed = ((slot as u64 & 0x1F) << 5) | (keep as u64 & 0x1F);
                raw |= packed << (ci * 10);
            }
            let key = IngestGraphKey::Batch(raw);
            if let Some(phys_key) = self.e2_ingest_graphs.lookup(&key) {
                let mut gpus: Vec<&mut Backend> = shards.iter_mut().map(|s| &mut s.gpu).collect();
                let replayed = Backend::graph_run_all(&mut gpus, phys_key)?;
                if !replayed {
                    self.run_ingest_batch_body(shards, linked, part_linked, entries, total_keep, half)?;
                    self.e2_ingest_graphs.invalidate(&key);
                }
            } else if self.e2_ingest_graphs.should_capture(&key) {
                let phys_id = self.e2_ingest_graphs.reserve_id();
                let phys_key = self.e2_ingest_graphs.phys_key(phys_id);
                let mut begun = 0usize;
                let mut begin_err = None;
                for shard in shards.iter_mut() {
                    match shard.gpu.graph_begin() {
                        Ok(()) => begun += 1,
                        Err(err) => {
                            begin_err = Some(err);
                            break;
                        }
                    }
                }
                if begin_err.is_some() {
                    for shard in shards[..begun].iter_mut() {
                        let _ = shard.gpu.graph_end(phys_key, false);
                    }
                    self.e2_ingest_graphs.recycle_id(phys_id);
                    self.e2_ingest_graphs.disable(key);
                    self.run_ingest_batch_body(shards, linked, part_linked, entries, total_keep, half)?;
                } else {
                    let recorded = self.run_ingest_batch_body(shards, linked, part_linked, entries, total_keep, half);
                    let mut end_ok = recorded.is_ok();
                    for shard in shards.iter_mut() {
                        if shard.gpu.graph_end(phys_key, end_ok).is_err() {
                            end_ok = false;
                        }
                    }
                    if recorded.is_ok() && end_ok {
                        self.e2_ingest_graphs.insert(key, phys_id);
                        let mut gpus: Vec<&mut Backend> = shards.iter_mut().map(|s| &mut s.gpu).collect();
                        if !Backend::graph_run_all(&mut gpus, phys_key)? {
                            self.e2_ingest_graphs.invalidate(&key);
                            return Err("recorded Muse-Glimmer E2 batch DFlash2 ingest graph went missing".into());
                        }
                    } else {
                        self.e2_ingest_graphs.recycle_id(phys_id);
                        self.e2_ingest_graphs.disable(key);
                        self.run_ingest_batch_body(shards, linked, part_linked, entries, total_keep, half)?;
                    }
                }
            } else {
                self.run_ingest_batch_body(shards, linked, part_linked, entries, total_keep, half)?;
            }
        } else {
            self.run_ingest_batch_body(shards, linked, part_linked, entries, total_keep, half)?;
        }

        // Update each participating slot's ring cursor `[ring_begin, ring_end)`.
        let win = self.hp.sliding_window;
        for &(slot, base_pos, keep) in entries {
            if keep == 0 {
                continue;
            }
            let (rb, re) = self.slot_ring_bounds(slot);
            let mut new_begin = if rb == re || base_pos > re { base_pos } else { rb.min(base_pos) };
            let new_end = base_pos + keep;
            if new_end > new_begin + win {
                new_begin = new_end - win;
            }
            if self.slots.is_empty() || slot == self.active_slot {
                self.ring_begin = new_begin;
                self.ring_end = new_end;
                if let Some(st) = self.slots.get_mut(slot) {
                    st.ring_begin = new_begin;
                    st.ring_end = new_end;
                }
            } else if let Some(st) = self.slots.get_mut(slot) {
                st.ring_begin = new_begin;
                st.ring_end = new_end;
            }
        }
        Ok(())
    }

    fn run_ingest_batch_body(
        &mut self,
        shards: &mut [Shard],
        linked: bool,
        part_linked: bool,
        entries: &[(usize, usize, usize)], // (slot, pos0, keep)
        total_keep: usize,
        half: bool,
    ) -> Result<()> {
        let w = self.hp.width as u64;
        let head_dim = self.hp.head_dim as u64;
        let multi = shards.len() > 1;
        let link_cap = 16 * self.hp.width;

        // 1. ONE shared `fc` (+ TP all-reduce) over all `total_keep <= 16` packed tap rows.
        if self.fc_split && multi {
            let use_part = part_linked && total_keep <= MAX_VERIFY_ROWS && total_keep * self.hp.width <= link_cap;
            let use_link = !use_part && linked && total_keep <= MAX_VERIFY_ROWS && total_keep * self.hp.width <= link_cap;
            for (shard, df) in shards.iter_mut().zip(&mut self.shards) {
                let feat_dim = (df.tap_share * self.hp.width) as u64;
                let tap_ptr = df.tap.base() as P;
                let fc_q8 = is_q8_wide_dense(&df.fc);
                if use_part {
                    if total_keep <= 16 && fc_q8 {
                        shard.gpu.linear_send(0, &df.fc.buffer, df.fc.kind, df.fc.rows, df.fc.cols, tap_ptr, total_keep as u64, df.sub_part.base())?;
                    } else if half && (1..=16).contains(&total_keep) {
                        shard.gpu.muse_wmma_linear_send(0, &df.fc.buffer, df.fc.kind, df.fc.rows, df.fc.cols, tap_ptr, total_keep as u64, df.sub_part.base())?;
                    } else {
                        linear_opt(&mut shard.gpu, &df.fc, tap_ptr, feat_dim, total_keep as u64, df.sub_part.base(), w, &shard.work.scratch, half)?;
                        shard.gpu.part_send(0, df.sub_part.base() as P, total_keep as u64, w, 0, w)?;
                    }
                } else {
                    let part_dst = if use_link {
                        df.sub_part.base()
                    } else {
                        df.ctx_part.as_ref().ok_or("missing DFlash2 fc partial buffer")?.base()
                    };
                    if total_keep <= 16 && fc_q8 {
                        let fc_item = [as_linear(&df.fc, tap_ptr, part_dst)];
                        shard.gpu.linears(&fc_item, total_keep as u64, feat_dim, w, &shard.work.scratch)?;
                    } else if half {
                        let fc_item = [as_linear(&df.fc, tap_ptr, part_dst)];
                        shard.gpu.muse_wmma_linears(&fc_item, total_keep as u64, feat_dim, w, &shard.work.scratch)?;
                    } else {
                        linear_opt(&mut shard.gpu, &df.fc, tap_ptr, feat_dim, total_keep as u64, part_dst, w, &shard.work.scratch, half)?;
                    }
                }
            }
            let count = (total_keep * self.hp.width) as u64;
            if use_part {
                for (shard, df) in shards.iter_mut().zip(&mut self.shards) {
                    shard.gpu.part_receive(0, df.sub_part.base() as P, count, df.ctx.base())?;
                }
            } else if use_link {
                for (shard, df) in shards.iter_mut().zip(&mut self.shards) {
                    shard.gpu.link_sum(df.sub_part.base() as P, count, df.ctx.base(), false)?;
                }
            } else {
                let devs: Vec<&Backend> = shards.iter().map(|s| &s.gpu).collect();
                let parts: Vec<P> = self
                    .shards
                    .iter()
                    .map(|df| df.ctx_part.as_ref().unwrap().base() as P)
                    .collect();
                let outs: Vec<*mut c_void> = self.shards.iter().map(|df| df.ctx.base()).collect();
                crate::ops::sum_devices(&devs, &outs, &parts, count)?;
            }
        } else {
            for (shard, df) in shards.iter_mut().zip(&mut self.shards) {
                let feat_dim = (df.tap_share * self.hp.width) as u64;
                let fc_q8 = is_q8_wide_dense(&df.fc);
                let tap_ptr = df.tap.base() as P;
                if total_keep <= 16 && fc_q8 {
                    let fc_item = [as_linear(&df.fc, tap_ptr, df.ctx.base())];
                    shard.gpu.linears(&fc_item, total_keep as u64, feat_dim, w, &shard.work.scratch)?;
                } else if half {
                    let fc_item = [as_linear(&df.fc, tap_ptr, df.ctx.base())];
                    shard.gpu.muse_wmma_linears(&fc_item, total_keep as u64, feat_dim, w, &shard.work.scratch)?;
                } else {
                    linear_opt(&mut shard.gpu, &df.fc, tap_ptr, feat_dim, total_keep as u64, df.ctx.base(), w, &shard.work.scratch, half)?;
                }
            }
        }

        // 2. ONE shared `enc_norm` + 5-layer `K/V` GEMM over `total_keep`, then scatter into each slot's ring.
        for (shard, df) in shards.iter_mut().zip(&mut self.shards) {
            shard.gpu.rms_norm(df.ctx.base(), &df.enc_norm, total_keep as u64, w, self.hp.rms_eps, df.ctx.base())?;
            let kv_stride = df.kv_share * self.hp.head_dim;
            let kv_stride_u64 = kv_stride as u64;
            for (l, ly) in df.layers.iter().enumerate() {
                let kv_items = [
                    as_linear(&ly.attn_k, df.ctx.base(), df.ctx_k.base()),
                    as_linear(&ly.attn_v, df.ctx.base(), df.ctx_v.base()),
                ];
                let kv_q8 = is_q8_wide_dense(&ly.attn_k) && is_q8_wide_dense(&ly.attn_v);
                if total_keep <= 16 && kv_q8 {
                    shard.gpu.linears(&kv_items, total_keep as u64, w, kv_stride_u64, &shard.work.scratch)?;
                } else if half {
                    shard.gpu.muse_wmma_linears(&kv_items, total_keep as u64, w, kv_stride_u64, &shard.work.scratch)?;
                } else {
                    shard.gpu.linears(&kv_items, total_keep as u64, w, kv_stride_u64, &shard.work.scratch)?;
                }
                let mut k_off = 0usize;
                for &(slot, _, keep_i) in entries {
                    if keep_i == 0 {
                        continue;
                    }
                    let (k_ring, v_ring) = df.slot_rings[slot][l];
                    shard.gpu.muse_dflash_qk_norm_rope_kv(
                        None,
                        df.ctx_k.at(k_off * kv_stride),
                        &ly.attn_k_norm,
                        df.ingest_pos.at(k_off),
                        &df.rope_freqs,
                        keep_i as u64,
                        df.kv_share as u64,
                        head_dim,
                        self.hp.rms_eps,
                        Some((
                            df.ctx_v.at(k_off * kv_stride) as P,
                            k_ring.base(),
                            v_ring.base(),
                            self.hp.sliding_window as u64,
                        )),
                    )?;
                    k_off += keep_i;
                }
            }
        }
        Ok(())
    }

    fn run_ingest_body(&mut self, shards: &mut [Shard], linked: bool, part_linked: bool, skip: usize, keep: usize, half: bool) -> Result<()> {
        let w = self.hp.width as u64;
        let head_dim = self.hp.head_dim as u64;
        let multi = shards.len() > 1;
        let link_cap = 16 * self.hp.width;
        const FC_CHUNK: usize = 256;

        if self.fc_split && multi {
            for off in (0..keep).step_by(FC_CHUNK) {
                let c = (keep - off).min(FC_CHUNK);
                let use_part = part_linked && c <= MAX_VERIFY_ROWS && c * self.hp.width <= link_cap;
                let use_link = !use_part && linked && c <= MAX_VERIFY_ROWS && c * self.hp.width <= link_cap;
                for (shard, df) in shards.iter_mut().zip(&mut self.shards) {
                    let feat_dim = (df.tap_share * self.hp.width) as u64;
                    let tap_ptr = df.tap.at((skip + off) * feat_dim as usize) as P;
                    let fc_q8 = is_q8_wide_dense(&df.fc);
                    if use_part {
                        if c <= 16 && fc_q8 {
                            shard.gpu.linear_send(0, &df.fc.buffer, df.fc.kind, df.fc.rows, df.fc.cols, tap_ptr, c as u64, df.sub_part.base())?;
                        } else if half && (1..=16).contains(&c) {
                            shard.gpu.muse_wmma_linear_send(0, &df.fc.buffer, df.fc.kind, df.fc.rows, df.fc.cols, tap_ptr, c as u64, df.sub_part.base())?;
                        } else {
                            linear_opt(&mut shard.gpu, &df.fc, tap_ptr, feat_dim, c as u64, df.sub_part.base(), w, &shard.work.scratch, half)?;
                            shard.gpu.part_send(0, df.sub_part.base() as P, c as u64, w, 0, w)?;
                        }
                    } else {
                        let part_dst = if use_link {
                            df.sub_part.base()
                        } else {
                            df.ctx_part.as_ref().ok_or("missing DFlash2 fc partial buffer")?.base()
                        };
                        if c <= 16 && fc_q8 {
                            let fc_item = [as_linear(&df.fc, tap_ptr, part_dst)];
                            shard.gpu.linears(&fc_item, c as u64, feat_dim, w, &shard.work.scratch)?;
                        } else if half {
                            let fc_item = [as_linear(&df.fc, tap_ptr, part_dst)];
                            shard.gpu.muse_wmma_linears(&fc_item, c as u64, feat_dim, w, &shard.work.scratch)?;
                        } else {
                            linear_opt(&mut shard.gpu, &df.fc, tap_ptr, feat_dim, c as u64, part_dst, w, &shard.work.scratch, half)?;
                        }
                    }
                }
                let count = (c * self.hp.width) as u64;
                if use_part {
                    for (shard, df) in shards.iter_mut().zip(&mut self.shards) {
                        let ctx_ptr = df.ctx.at(off * self.hp.width);
                        shard.gpu.part_receive(0, df.sub_part.base() as P, count, ctx_ptr)?;
                    }
                } else if use_link {
                    for (shard, df) in shards.iter_mut().zip(&mut self.shards) {
                        let ctx_ptr = df.ctx.at(off * self.hp.width);
                        shard.gpu.link_sum(df.sub_part.base() as P, count, ctx_ptr, false)?;
                    }
                } else {
                    let devs: Vec<&Backend> = shards.iter().map(|s| &s.gpu).collect();
                    let parts: Vec<P> = self
                        .shards
                        .iter()
                        .map(|df| df.ctx_part.as_ref().unwrap().base() as P)
                        .collect();
                    let outs: Vec<*mut c_void> = self.shards.iter().map(|df| df.ctx.at(off * self.hp.width)).collect();
                    crate::ops::sum_devices(&devs, &outs, &parts, count)?;
                }
            }
        } else {
            for (shard, df) in shards.iter_mut().zip(&mut self.shards) {
                let feat_dim = (df.tap_share * self.hp.width) as u64;
                let fc_q8 = is_q8_wide_dense(&df.fc);
                for off in (0..keep).step_by(FC_CHUNK) {
                    let c = (keep - off).min(FC_CHUNK);
                    let tap_ptr = df.tap.at((skip + off) * feat_dim as usize) as P;
                    let ctx_ptr = df.ctx.at(off * self.hp.width);
                    if c <= 16 && fc_q8 {
                        let fc_item = [as_linear(&df.fc, tap_ptr, ctx_ptr)];
                        shard.gpu.linears(&fc_item, c as u64, feat_dim, w, &shard.work.scratch)?;
                    } else if half {
                        let fc_item = [as_linear(&df.fc, tap_ptr, ctx_ptr)];
                        shard.gpu.muse_wmma_linears(&fc_item, c as u64, feat_dim, w, &shard.work.scratch)?;
                    } else {
                        linear_opt(
                            &mut shard.gpu,
                            &df.fc,
                            tap_ptr,
                            feat_dim,
                            c as u64,
                            ctx_ptr,
                            w,
                            &shard.work.scratch,
                            half,
                        )?;
                    }
                }
            }
        }

        for (shard, df) in shards.iter_mut().zip(&mut self.shards) {
            shard.gpu.rms_norm(df.ctx.base(), &df.enc_norm, keep as u64, w, self.hp.rms_eps, df.ctx.base())?;

            let kv_stride = (df.kv_share * self.hp.head_dim) as u64;
            for ly in &df.layers {
                let kv_items = [
                    as_linear(&ly.attn_k, df.ctx.base(), df.ctx_k.base()),
                    as_linear(&ly.attn_v, df.ctx.base(), df.ctx_v.base()),
                ];
                let kv_q8 = is_q8_wide_dense(&ly.attn_k) && is_q8_wide_dense(&ly.attn_v);
                if keep <= 16 && kv_q8 {
                    shard.gpu.linears(&kv_items, keep as u64, w, kv_stride, &shard.work.scratch)?;
                } else if half {
                    shard.gpu.muse_wmma_linears(&kv_items, keep as u64, w, kv_stride, &shard.work.scratch)?;
                } else {
                    shard.gpu.linears(&kv_items, keep as u64, w, kv_stride, &shard.work.scratch)?;
                }
                // Fused K RMSNorm + split-half RoPE + FP16 ring KV append (3 -> 1 launch/layer).
                shard.gpu.muse_dflash_qk_norm_rope_kv(
                    None,
                    df.ctx_k.base(),
                    &ly.attn_k_norm,
                    df.ingest_pos.base(),
                    &df.rope_freqs,
                    keep as u64,
                    df.kv_share as u64,
                    head_dim,
                    self.hp.rms_eps,
                    Some((
                        df.ctx_v.base() as P,
                        ly.k_ring.base(),
                        ly.v_ring.base(),
                        self.hp.sliding_window as u64,
                    )),
                )?;
            }
        }
        Ok(())
    }

    /// Run one 5-layer DFlash2 block-diffusion pass at full trained `block_size` from `anchor`
    /// at `start_pos`, evaluating `lm_head` + GPU top-K only on the leading `emit_drafts` rows.
    #[allow(clippy::too_many_arguments)]
    pub fn draft(
        &mut self,
        shards: &mut [Shard],
        linked: bool,
        part_linked: bool,
        target_hp: &Hparams,
        embeddings: &[f32],
        anchor: u32,
        block_size: usize,
        emit_drafts: usize,
        start_pos: usize,
        half: bool,
    ) -> Result<Vec<u32>> {
        let (tokens, _) = self.draft_with_sampling(
            shards, linked, part_linked, target_hp, embeddings, anchor, block_size, emit_drafts, start_pos, half, None,
        )?;
        Ok(tokens)
    }

    /// Compact the winning tree path `path[0..keep]` (`0 == path[0] < path[1] < ... < tap_cap`)
    /// in-place inside every shard's `df.tap` buffer before calling [`ingest`](Self::ingest).
    pub fn compact_tap(&mut self, shards: &mut [Shard], path: &[usize]) -> Result<()> {
        self.compact_tap_at(shards, 0, self.tap_cap, path)
    }

    /// Compact `path[0..keep]` inside the disjoint sub-slice `df.tap[row_off .. row_off + slot_max_rows]`
    /// using per-shard `feat_dim` and bounded `slot_max_rows` so `op_span` stays strictly in-bounds (P0-1).
    pub fn compact_tap_at(
        &mut self,
        shards: &mut [Shard],
        row_off: usize,
        slot_max_rows: usize,
        path: &[usize],
    ) -> Result<()> {
        if path.len() <= 1 || path.iter().enumerate().all(|(m, &p)| m == p) {
            return Ok(());
        }
        if row_off + slot_max_rows > self.tap_cap {
            return Err(format!(
                "DFlash2 compact_tap_at out of bounds: row_off={row_off}, slot_max_rows={slot_max_rows}, tap_cap={}",
                self.tap_cap
            ));
        }
        let path_u32: Vec<u32> = path.iter().map(|&p| p as u32).collect();
        for (shard, df) in shards.iter_mut().zip(&mut self.shards) {
            let feat_dim = df.tap_share * self.hp.width;
            let ptr = if row_off == 0 {
                df.tap.base()
            } else {
                df.tap.at(row_off * feat_dim)
            };
            shard.gpu.muse_tap_compact(ptr, slot_max_rows as u64, feat_dim as u64, &path_u32)?;
        }
        Ok(())
    }

    /// Run one 5-layer DFlash2 block-diffusion pass and read back sorted top-K logits + `h_proj`.
    #[allow(clippy::too_many_arguments)]
    fn run_draft_readback(
        &mut self,
        shards: &mut [Shard],
        linked: bool,
        part_linked: bool,
        embeddings: &[f32],
        block_size: usize,
        gamma: usize,
        start_pos: usize,
        half: bool,
    ) -> Result<(Vec<Vec<(f32, u32)>>, Vec<f32>)> {
        let eff_end = self.ring_end.min(start_pos);
        let eff_begin = self.ring_begin.min(eff_end);
        let params_host = [start_pos as u64, eff_begin as u64, eff_end as u64];
        let meta = &mut self.draft_meta_host;
        for (i, &val) in params_host.iter().enumerate() {
            meta[DRAFT_PARAMS_WORDS + 2 * i] = val as u32;
            meta[DRAFT_PARAMS_WORDS + 2 * i + 1] = (val >> 32) as u32;
        }
        for i in 0..block_size {
            meta[DRAFT_POS_WORDS + i] = ((start_pos + i) as i32) as u32;
        }
        let scaled_emb;
        let emb_slice = if (self.hp.embedding_scale - 1.0).abs() > 1e-7 {
            scaled_emb = embeddings.iter().map(|&v| v * self.hp.embedding_scale).collect::<Vec<f32>>();
            scaled_emb.as_slice()
        } else {
            embeddings
        };
        let meta_words = DRAFT_POS_WORDS + block_size;
        for (shard, df) in shards.iter_mut().zip(&mut self.shards) {
            shard.gpu.write_buffer(&df.h, 0, emb_slice)?;
            shard.gpu.write_buffer(&df.draft_meta, 0, &self.draft_meta_host[..meta_words])?;
        }

        let top_k = self.hp.selector_top_k.max(1);
        let can_graph = gamma <= MAX_VERIFY_ROWS && (shards.len() == 1 || linked || part_linked);
        if can_graph {
            let key = (self.graph_slot_tag() << 40) | (200u64 + gamma as u64);
            let warm = if self.combined_single {
                self.combined_graph_warm[gamma]
            } else {
                self.graph_warm[gamma]
            };
            if !warm {
                self.run_draft_body(shards, linked, part_linked, block_size, gamma, top_k, half)?;
                if self.combined_single {
                    self.combined_graph_warm[gamma] = true;
                } else {
                    self.graph_warm[gamma] = true;
                }
            } else {
                let mut gpus: Vec<&mut Backend> = shards.iter_mut().map(|s| &mut s.gpu).collect();
                let replayed = Backend::graph_run_all(&mut gpus, key)?;
                if !replayed {
                    let mut begun = 0usize;
                    let mut begin_err = None;
                    for shard in shards.iter_mut() {
                        match shard.gpu.graph_begin() {
                            Ok(()) => begun += 1,
                            Err(err) => {
                                begin_err = Some(err);
                                break;
                            }
                        }
                    }
                    if let Some(err) = begin_err {
                        for shard in shards[..begun].iter_mut() {
                            let _ = shard.gpu.graph_end(key, false);
                        }
                        return Err(err);
                    }
                    let recorded = self.run_draft_body(shards, linked, part_linked, block_size, gamma, top_k, half);
                    let keep = recorded.is_ok();
                    for shard in shards.iter_mut() {
                        shard.gpu.graph_end(key, keep)?;
                    }
                    recorded?;
                    let mut gpus: Vec<&mut Backend> = shards.iter_mut().map(|s| &mut s.gpu).collect();
                    if !Backend::graph_run_all(&mut gpus, key)? {
                        return Err("recorded Muse-Glimmer DFlash2 graph went missing".into());
                    }
                }
            }
        } else {
            self.run_draft_body(shards, linked, part_linked, block_size, gamma, top_k, half)?;
        }

        // Read packed [topk_vals, topk_ids, h_proj(shard 0)] via one parallel page-locked DMA per shard!
        let vals_words = gamma * top_k;
        let ids_off = vals_words;
        let hproj_off = vals_words * 2;
        let hproj_words = gamma * self.hp.selector_rank;
        for (idx, (shard, df)) in shards.iter_mut().zip(&mut self.shards).enumerate() {
            let words = if idx == 0 { hproj_off + hproj_words } else { hproj_off };
            shard.gpu.read_start(&df.out_pack, 0, (words * 4) as u64)?;
        }
        let mut per_row_top: Vec<Vec<(f32, u32)>> = vec![Vec::with_capacity(top_k * shards.len()); gamma];
        let mut h_proj = vec![0.0f32; hproj_words];
        for (idx, (shard, df)) in shards.iter_mut().zip(&mut self.shards).enumerate() {
            let words = if idx == 0 { hproj_off + hproj_words } else { hproj_off };
            let pack = &mut df.out_pack_host[..words];
            shard.gpu.read_finish(pack)?;
            for r in 0..gamma {
                for j in 0..top_k {
                    let id = pack[ids_off + r * top_k + j];
                    if id != u32::MAX {
                        per_row_top[r].push((f32::from_bits(pack[r * top_k + j]), id));
                    }
                }
            }
            if idx == 0 {
                for (dst, &bits) in h_proj.iter_mut().zip(&pack[hproj_off..hproj_off + hproj_words]) {
                    *dst = f32::from_bits(bits);
                }
            }
        }

        let logit_scale = self.hp.logit_scale;
        let softcap = self.hp.final_logit_softcap;
        let apply_logit_transform = (logit_scale - 1.0).abs() > 1e-7 || softcap > 0.0;
        for cands in &mut per_row_top {
            cands.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
            cands.truncate(top_k);
            if apply_logit_transform {
                for (logit, _) in cands.iter_mut() {
                    let mut v = *logit * logit_scale;
                    if softcap > 0.0 {
                        v = softcap * (v / softcap).tanh();
                    }
                    *logit = v;
                }
            }
        }
        Ok((per_row_top, h_proj))
    }

    /// Run one 5-layer DFlash2 block-diffusion pass, optionally drawing each speculative token from
    /// the calibrated sparse candidate distribution (`sample = Some((sampling, seed))`) for exact
    /// Leviathan speculative sampling (`min(1, p/q)` + residual).
    #[allow(clippy::too_many_arguments)]
    pub fn draft_with_sampling(
        &mut self,
        shards: &mut [Shard],
        linked: bool,
        part_linked: bool,
        target_hp: &Hparams,
        embeddings: &[f32],
        anchor: u32,
        block_size: usize,
        emit_drafts: usize,
        start_pos: usize,
        half: bool,
        sample: Option<(&crate::sampling::Sampling, u64)>,
    ) -> Result<(Vec<u32>, Vec<Vec<(u32, f64)>>)> {
        let gamma = emit_drafts.min(block_size.saturating_sub(1));
        if gamma == 0 {
            return Ok((Vec::new(), Vec::new()));
        }

        let (per_row_top, h_proj) =
            self.run_draft_readback(shards, linked, part_linked, embeddings, block_size, gamma, start_pos, half)?;

        let (pred_bytes, succ_bytes) = self.codebooks.slices();
        let selector = CandidateSelector::with_kinds(
            pred_bytes,
            self.pred_kind,
            succ_bytes,
            self.succ_kind,
            target_hp.vocabulary,
            self.hp.selector_rank,
        )?;

        let mut pred = anchor;
        let mut drafted = Vec::with_capacity(gamma);
        let mut sparse = Vec::with_capacity(if sample.is_some() { gamma } else { 0 });
        let mut rng = sample.map(|(_, seed)| crate::model::Rng::new(seed));
        for r in 0..gamma {
            let h_row = &h_proj[r * self.hp.selector_rank..(r + 1) * self.hp.selector_rank];
            let scored = selector.score_candidates(pred, h_row, &per_row_top[r]);
            if let (Some((sampling, _)), Some(rng)) = (sample, rng.as_mut()) {
                if let Some((tok, q_pairs)) = crate::sampling::draw_sparse_proposal(&scored, sampling, rng) {
                    drafted.push(tok);
                    sparse.push(q_pairs);
                    pred = tok;
                } else {
                    break;
                }
            } else if let Some(&(_, tok)) = scored.first() {
                drafted.push(tok);
                pred = tok;
            } else {
                break;
            }
        }
        Ok((drafted, sparse))
    }

    /// Run one 5-layer DFlash2 block-diffusion pass and expand a best-first probability-ranked
    /// speculative draft tree of up to `max_nodes` nodes (`<= MAX_VERIFY_ROWS = 16`) using
    /// `CandidateSelector` on CPU (zero extra GPU drafter passes).
    #[allow(clippy::too_many_arguments)]
    pub fn draft_tree(
        &mut self,
        shards: &mut [Shard],
        linked: bool,
        part_linked: bool,
        target_hp: &Hparams,
        embeddings: &[f32],
        anchor: u32,
        block_size: usize,
        emit_drafts: usize,
        max_nodes: usize,
        max_depth: usize,
        start_pos: usize,
        half: bool,
        temperature: f64,
    ) -> Result<DraftTree> {
        let gamma = emit_drafts.min(block_size.saturating_sub(1));
        let cap_nodes = max_nodes.min(MAX_VERIFY_ROWS).min(gamma + 1);
        let cap_depth = max_depth.min(gamma);
        if gamma == 0 || cap_nodes < 2 || cap_depth == 0 {
            let mut ancestors = vec![0u8; MAX_VERIFY_ROWS];
            ancestors[0] = 0;
            return Ok(DraftTree {
                tokens: vec![anchor],
                parents: vec![-1],
                depths: vec![0],
                ancestors,
                children: vec![Vec::new()],
            });
        }

        // Only compute lm_head + top-K + selector_hidden for the rows actually queried by the tree
        // (`0..cap_depth`), while keeping full `block_size` diffusion context identical.
        let (per_row_top, h_proj) =
            self.run_draft_readback(shards, linked, part_linked, embeddings, block_size, cap_depth, start_pos, half)?;
        self.build_draft_tree_from_readback(
            target_hp,
            anchor,
            cap_nodes,
            cap_depth,
            temperature,
            &per_row_top,
            &h_proj,
        )
    }

    fn slot_ring_bounds(&self, slot: usize) -> (usize, usize) {
        if self.slots.is_empty() || slot == self.active_slot {
            (self.ring_begin, self.ring_end)
        } else if let Some(st) = self.slots.get(slot) {
            (st.ring_begin, st.ring_end)
        } else {
            (0, 0)
        }
    }

    fn build_draft_tree_from_readback(
        &self,
        target_hp: &Hparams,
        anchor: u32,
        cap_nodes: usize,
        cap_depth: usize,
        temperature: f64,
        per_row_top: &[Vec<(f32, u32)>],
        h_proj: &[f32],
    ) -> Result<DraftTree> {
        let (pred_bytes, succ_bytes) = self.codebooks.slices();
        let selector = CandidateSelector::with_kinds(
            pred_bytes,
            self.pred_kind,
            succ_bytes,
            self.succ_kind,
            target_hp.vocabulary,
            self.hp.selector_rank,
        )?;
        Ok(build_draft_tree_with_selector(
            &selector,
            self.hp.selector_rank,
            &DraftTreeJob {
                anchor,
                cap_nodes,
                cap_depth,
                temperature,
                per_row_top,
                h_proj,
            },
        ))
    }

    /// Run one batched 5-layer DFlash2 block-diffusion pass across `reqs` (chunked to at most
    /// `MAX_BATCH_DRAFT_SLOTS` slots and `<= MAX_VERIFY_ROWS` total head rows): shares all 5-layer
    /// GEMM weight reads + TP all-reduces + one shared `lm_head` + one D2H barrier across all slots.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn draft_trees_batch(
        &mut self,
        shards: &mut [Shard],
        linked: bool,
        part_linked: bool,
        part_link_rows: usize,
        target_hp: &Hparams,
        reqs: &[DFlashBatchDraftReq<'_>],
        half: bool,
    ) -> Result<Vec<Option<DraftTree>>> {
        let mut results: Vec<Option<DraftTree>> = (0..reqs.len()).map(|_| None).collect();
        if reqs.is_empty() {
            return Ok(results);
        }
        let block_size = self.hp.block_size;
        let emit_drafts = self.emit_drafts;
        let max_gamma = emit_drafts.min(block_size.saturating_sub(1));
        let max_batch_slots = self
            .shards
            .first()
            .and_then(|s| s.batch_work.as_ref())
            .map_or(0, |bw| bw.max_slots);

        // Collect active requests with valid depth/node caps.
        let mut active: Vec<(usize, usize, usize)> = Vec::with_capacity(reqs.len()); // (req_idx, cap_nodes, cap_depth)
        for (idx, req) in reqs.iter().enumerate() {
            let cap_nodes = req.max_nodes.min(MAX_VERIFY_ROWS).min(max_gamma + 1);
            let cap_depth = req.max_depth.min(max_gamma);
            if max_gamma > 0 && cap_nodes >= 2 && cap_depth >= 1 {
                active.push((idx, cap_nodes, cap_depth));
            }
        }
        if active.is_empty() {
            return Ok(results);
        }

        // Partition `active` into chunks where `k <= max_batch_slots` and `sum(cap_depth) <= min(MAX_VERIFY_ROWS, block_size)`.
        let head_cap = MAX_VERIFY_ROWS.min(block_size);
        let can_multi_tile = cfg!(feature = "hip")
            && half
            && max_batch_slots >= 2
            && !self.shards.iter().any(|df| df.slot_rings.is_empty())
            && shards.iter().all(|s| s.gpu.muse_supports_batched_attn());
        let mut cursor = 0usize;
        while cursor < active.len() {
            let mut end = cursor;
            let mut sum_gamma = 0usize;
            while end < active.len() && (end - cursor) < max_batch_slots {
                let d = active[end].2;
                if sum_gamma + d > head_cap {
                    break;
                }
                sum_gamma += d;
                end += 1;
            }
            if end == cursor {
                end = cursor + 1;
            }
            let chunk = &active[cursor..end];
            cursor = end;

            if chunk.len() < 2 || !can_multi_tile {
                for &(req_idx, cap_nodes, cap_depth) in chunk {
                    let req = &reqs[req_idx];
                    self.select_slot(req.slot);
                    let tree = self.draft_tree(
                        shards,
                        linked,
                        part_linked,
                        target_hp,
                        req.embeddings,
                        req.anchor,
                        block_size,
                        emit_drafts,
                        cap_nodes,
                        cap_depth,
                        req.start_pos,
                        half,
                        req.temperature,
                    )?;
                    results[req_idx] = (tree.tokens.len() >= 2).then_some(tree);
                }
                continue;
            }

            let k = chunk.len();
            let meta_stride = DRAFT_POS_WORDS + block_size;
            let meta_total = k * meta_stride;
            if self.draft_meta_batch_host.len() < meta_total {
                self.draft_meta_batch_host.resize(meta_total, 0);
            }
            let mut slot_specs: Vec<(usize, usize, usize)> = Vec::with_capacity(k); // (slot, gamma_off, cap_depth)
            let mut gamma_off = 0usize;
            for (ci, &(req_idx, _, cap_depth)) in chunk.iter().enumerate() {
                let req = &reqs[req_idx];
                let (rb, re) = self.slot_ring_bounds(req.slot);
                let eff_end = re.min(req.start_pos);
                let eff_begin = rb.min(eff_end);
                let params_host = [req.start_pos as u64, eff_begin as u64, eff_end as u64];
                let base = ci * meta_stride;
                for (pi, &val) in params_host.iter().enumerate() {
                    self.draft_meta_batch_host[base + DRAFT_PARAMS_WORDS + 2 * pi] = val as u32;
                    self.draft_meta_batch_host[base + DRAFT_PARAMS_WORDS + 2 * pi + 1] = (val >> 32) as u32;
                }
                for j in 0..block_size {
                    self.draft_meta_batch_host[base + DRAFT_POS_WORDS + j] = ((req.start_pos + j) as i32) as u32;
                }
                slot_specs.push((req.slot, gamma_off, cap_depth));
                gamma_off += cap_depth;
            }
            let total_gamma = gamma_off;
            let emb_scale = self.hp.embedding_scale;
            let w = self.hp.width;
            for (ci, &(req_idx, _, _)) in chunk.iter().enumerate() {
                let req = &reqs[req_idx];
                let scaled;
                let emb_slice = if (emb_scale - 1.0).abs() > 1e-7 {
                    scaled = req.embeddings.iter().map(|&v| v * emb_scale).collect::<Vec<f32>>();
                    scaled.as_slice()
                } else {
                    req.embeddings
                };
                let byte_off = (ci * block_size * w * 4) as u64;
                for (shard, df) in shards.iter_mut().zip(&mut self.shards) {
                    let bw = df.batch_work.as_ref().ok_or("missing DFlash2 batch_work")?;
                    shard.gpu.write_buffer(&bw.h, byte_off, emb_slice)?;
                }
            }
            for (shard, df) in shards.iter_mut().zip(&mut self.shards) {
                let bw = df.batch_work.as_ref().ok_or("missing DFlash2 batch_work")?;
                shard.gpu.write_buffer(&bw.draft_meta, 0, &self.draft_meta_batch_host[..meta_total])?;
            }

            let top_k = self.hp.selector_top_k.max(1);
            let total_bs = k * block_size;
            let can_graph = k <= 4
                && total_gamma <= head_cap
                && (shards.len() == 1 || (part_linked && total_bs <= part_link_rows));
            if can_graph {
                let mut key = (k as u64) << 56;
                for (ci, &(slot, _, cap_depth)) in slot_specs.iter().enumerate() {
                    let entry = ((slot as u64 & 0x1F) << 4) | (cap_depth as u64 & 0x0F);
                    key |= entry << (ci * 9);
                }
                if let Some(phys_key) = self.e2_draft_graphs.lookup(&key) {
                    let mut gpus: Vec<&mut Backend> = shards.iter_mut().map(|s| &mut s.gpu).collect();
                    let replayed = Backend::graph_run_all(&mut gpus, phys_key)?;
                    if !replayed {
                        self.run_draft_body_batched(shards, part_linked, part_link_rows, &slot_specs, block_size, total_gamma, top_k, half)?;
                        self.e2_draft_graphs.invalidate(&key);
                    }
                } else if self.e2_draft_graphs.should_capture(&key) {
                    let phys_id = self.e2_draft_graphs.reserve_id();
                    let phys_key = self.e2_draft_graphs.phys_key(phys_id);
                    let mut begun = 0usize;
                    let mut begin_err = None;
                    for shard in shards.iter_mut() {
                        match shard.gpu.graph_begin() {
                            Ok(()) => begun += 1,
                            Err(err) => {
                                begin_err = Some(err);
                                break;
                            }
                        }
                    }
                    if begin_err.is_some() {
                        for shard in shards[..begun].iter_mut() {
                            let _ = shard.gpu.graph_end(phys_key, false);
                        }
                        self.e2_draft_graphs.recycle_id(phys_id);
                        self.e2_draft_graphs.disable(key);
                        self.run_draft_body_batched(shards, part_linked, part_link_rows, &slot_specs, block_size, total_gamma, top_k, half)?;
                    } else {
                        let recorded =
                            self.run_draft_body_batched(shards, part_linked, part_link_rows, &slot_specs, block_size, total_gamma, top_k, half);
                        let mut end_ok = recorded.is_ok();
                        for shard in shards.iter_mut() {
                            if shard.gpu.graph_end(phys_key, end_ok).is_err() {
                                end_ok = false;
                            }
                        }
                        if recorded.is_ok() && end_ok {
                            self.e2_draft_graphs.insert(key, phys_id);
                            let mut gpus: Vec<&mut Backend> = shards.iter_mut().map(|s| &mut s.gpu).collect();
                            if !Backend::graph_run_all(&mut gpus, phys_key)? {
                                self.e2_draft_graphs.invalidate(&key);
                                return Err("recorded Muse-Glimmer E2 DFlash2 batch draft graph went missing".into());
                            }
                        } else {
                            // Safely disable graph capture for this shape (e.g. if BLAS cannot capture) and run eagerly.
                            self.e2_draft_graphs.recycle_id(phys_id);
                            self.e2_draft_graphs.disable(key);
                            self.run_draft_body_batched(shards, part_linked, part_link_rows, &slot_specs, block_size, total_gamma, top_k, half)?;
                        }
                    }
                } else {
                    self.run_draft_body_batched(shards, part_linked, part_link_rows, &slot_specs, block_size, total_gamma, top_k, half)?;
                }
            } else {
                self.run_draft_body_batched(shards, part_linked, part_link_rows, &slot_specs, block_size, total_gamma, top_k, half)?;
            }

            // ONE parallel page-locked D2H barrier for ALL `k` slots!
            let vals_words = total_gamma * top_k;
            let ids_off = vals_words;
            let hproj_off = vals_words * 2;
            let hproj_words = total_gamma * self.hp.selector_rank;
            for (idx, (shard, df)) in shards.iter_mut().zip(&mut self.shards).enumerate() {
                let words = if idx == 0 { hproj_off + hproj_words } else { hproj_off };
                shard.gpu.read_start(&df.out_pack, 0, (words * 4) as u64)?;
            }
            let mut per_row_top: Vec<Vec<(f32, u32)>> = vec![Vec::with_capacity(top_k * shards.len()); total_gamma];
            let mut h_proj = vec![0.0f32; hproj_words];
            for (idx, (shard, df)) in shards.iter_mut().zip(&mut self.shards).enumerate() {
                let words = if idx == 0 { hproj_off + hproj_words } else { hproj_off };
                let pack = &mut df.out_pack_host[..words];
                shard.gpu.read_finish(pack)?;
                for r in 0..total_gamma {
                    for j in 0..top_k {
                        let id = pack[ids_off + r * top_k + j];
                        if id != u32::MAX {
                            per_row_top[r].push((f32::from_bits(pack[r * top_k + j]), id));
                        }
                    }
                }
                if idx == 0 {
                    for (dst, &bits) in h_proj.iter_mut().zip(&pack[hproj_off..hproj_off + hproj_words]) {
                        *dst = f32::from_bits(bits);
                    }
                }
            }
            let logit_scale = self.hp.logit_scale;
            let softcap = self.hp.final_logit_softcap;
            let apply_logit_transform = (logit_scale - 1.0).abs() > 1e-7 || softcap > 0.0;
            for cands in &mut per_row_top {
                cands.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
                cands.truncate(top_k);
                if apply_logit_transform {
                    for (logit, _) in cands.iter_mut() {
                        let mut v = *logit * logit_scale;
                        if softcap > 0.0 {
                            v = softcap * (v / softcap).tanh();
                        }
                        *logit = v;
                    }
                }
            }

            let rank = self.hp.selector_rank;
            let (pred_bytes, succ_bytes) = self.codebooks.slices();
            let selector = CandidateSelector::with_kinds(
                pred_bytes,
                self.pred_kind,
                succ_bytes,
                self.succ_kind,
                target_hp.vocabulary,
                rank,
            )?;
            let jobs: Vec<DraftTreeJob<'_>> = chunk
                .iter()
                .zip(&slot_specs)
                .map(|(&(req_idx, cap_nodes, cap_depth), &(_, g_off, _))| {
                    let req = &reqs[req_idx];
                    DraftTreeJob {
                        anchor: req.anchor,
                        cap_nodes,
                        cap_depth,
                        temperature: req.temperature,
                        per_row_top: &per_row_top[g_off..g_off + cap_depth],
                        h_proj: &h_proj[g_off * rank..(g_off + cap_depth) * rank],
                    }
                })
                .collect();
            let trees = select_draft_trees_batch(&selector, rank, &jobs);
            for (&(req_idx, _, _), tree) in chunk.iter().zip(trees) {
                results[req_idx] = tree;
            }
        }
        Ok(results)
    }

    #[allow(clippy::too_many_arguments)]
    fn run_draft_body_batched(
        &mut self,
        shards: &mut [Shard],
        part_linked: bool,
        part_link_rows: usize,
        slot_specs: &[(usize, usize, usize)], // (slot, gamma_off, cap_depth)
        block_size: usize,
        total_gamma: usize,
        top_k: usize,
        half: bool,
    ) -> Result<()> {
        let k = slot_specs.len();
        let total_bs = k * block_size;
        let w = self.hp.width as u64;
        let w_usize = self.hp.width;
        let head_dim = self.hp.head_dim as u64;
        let hd_usize = self.hp.head_dim;
        let conv_dim = self.hp.conv_proj_dim();
        let meta_stride = DRAFT_POS_WORDS + block_size;
        let scale = 1.0f32 / (self.hp.head_dim as f32).sqrt();
        let multi = shards.len() > 1;
        let use_part = multi && part_linked && total_bs <= part_link_rows;
        let mask_bytes = ((block_size - 1) * w_usize * 4) as u64;

        // Fill mask templates for each slot's block rows 1..block_size and run shared layer-0 pre-attn RMSNorm.
        for (shard, df) in shards.iter_mut().zip(&mut self.shards) {
            let bw = df.batch_work.as_ref().ok_or("missing DFlash2 batch_work")?;
            for ci in 0..k {
                shard.gpu.copy(
                    df.h_template.base() as P,
                    bw.h.at((ci * block_size + 1) * w_usize),
                    mask_bytes,
                )?;
            }
            shard.gpu.rms_norm(
                bw.h.base(),
                &df.layers[0].attn_norm,
                total_bs as u64,
                w,
                self.hp.rms_eps,
                bw.normed.base(),
            )?;
        }

        for l in 0..self.hp.layers {
            // 1. Attention block: shared GEMMs over `total_bs` rows, per-slot conv/RoPE/KV-ring attention.
            for (shard, df) in shards.iter_mut().zip(&mut self.shards) {
                let bw = df.batch_work.as_ref().ok_or("missing DFlash2 batch_work")?;
                let ly = &df.layers[l];
                let q_row = df.q_share * hd_usize;
                let kv_row = df.kv_share * hd_usize;
                let conv_item = [as_linear(&ly.attn_conv_proj, bw.normed.base(), bw.dyn_w.base())];
                if half && total_bs <= 64 {
                    shard.gpu.muse_wmma_linears(&conv_item, total_bs as u64, w, ly.attn_conv_proj.rows, &shard.work.scratch)?;
                } else {
                    linear_opt(&mut shard.gpu, &ly.attn_conv_proj, bw.normed.base(), w, total_bs as u64, bw.dyn_w.base(), ly.attn_conv_proj.rows, &shard.work.scratch, half)?;
                }
                for ci in 0..k {
                    shard.gpu.muse_dflash_conv(
                        bw.normed.at(ci * block_size * w_usize),
                        bw.dyn_w.at(ci * block_size * conv_dim),
                        ly.attn_conv_base.base(),
                        block_size as u64,
                        w,
                        self.hp.conv_group as u64,
                        0,
                        false,
                        bw.conv_in.at(ci * block_size * w_usize),
                    )?;
                }
                let qkv_items = [
                    as_linear(&ly.attn_q, bw.conv_in.base(), bw.q.base()),
                    as_linear(&ly.attn_k, bw.conv_in.base(), bw.k.base()),
                    as_linear(&ly.attn_v, bw.conv_in.base(), bw.v.base()),
                ];
                if half && total_bs <= 64 {
                    shard.gpu.muse_wmma_linears(&qkv_items, total_bs as u64, w, 0, &shard.work.scratch)?;
                } else {
                    shard.gpu.linears(&qkv_items, total_bs as u64, w, 0, &shard.work.scratch)?;
                }
                for (ci, &(slot, _, _)) in slot_specs.iter().enumerate() {
                    let (k_ring, v_ring) = df.slot_rings[slot][l];
                    let q_ptr = bw.q.at(ci * block_size * q_row);
                    let k_ptr = bw.k.at(ci * block_size * kv_row);
                    let v_ptr = bw.v.at(ci * block_size * kv_row);
                    let out_ptr = bw.attn_out.at(ci * block_size * q_row);
                    shard.gpu.muse_dflash_qk_norm_rope_kv(
                        Some((q_ptr, &ly.attn_q_norm, df.q_share as u64)),
                        k_ptr,
                        &ly.attn_k_norm,
                        bw.draft_meta.at(ci * meta_stride + DRAFT_POS_WORDS),
                        &df.rope_freqs,
                        block_size as u64,
                        df.kv_share as u64,
                        head_dim,
                        self.hp.rms_eps,
                        None,
                    )?;
                    shard.gpu.muse_dflash_attn(
                        q_ptr,
                        k_ptr,
                        v_ptr,
                        k_ring.base(),
                        v_ring.base(),
                        bw.draft_meta.at(ci * meta_stride + DRAFT_PARAMS_WORDS),
                        self.hp.sliding_window as u64,
                        block_size as u64,
                        df.q_share as u64,
                        df.kv_share as u64,
                        head_dim,
                        scale,
                        self.hp.causal,
                        Some(&shard.work.attn_scratch),
                        out_ptr,
                    )?;
                }
                if use_part
                    && half
                    && total_bs <= 64
                    && cfg!(feature = "hip")
                    && shard.gpu.muse_supports_batched_attn()
                    && dense_q_wmma_supported(&ly.attn_output)
                {
                    shard.gpu.muse_wmma_linear_send(
                        0,
                        &ly.attn_output.buffer,
                        ly.attn_output.kind,
                        ly.attn_output.rows,
                        ly.attn_output.cols,
                        bw.attn_out.base(),
                        total_bs as u64,
                        bw.sub_part.base(),
                    )?;
                } else {
                    let dst = if multi { bw.sub_part.base() } else { bw.sub_out.base() };
                    if half && total_bs <= 64 {
                        let out_item = [as_linear(&ly.attn_output, bw.attn_out.base(), dst)];
                        shard.gpu.muse_wmma_linears(&out_item, total_bs as u64, ly.attn_output.cols, w, &shard.work.scratch)?;
                    } else {
                        linear_opt(
                            &mut shard.gpu,
                            &ly.attn_output,
                            bw.attn_out.base(),
                            ly.attn_output.cols,
                            total_bs as u64,
                            dst,
                            w,
                            &shard.work.scratch,
                            half,
                        )?;
                    }
                    if use_part {
                        shard.gpu.part_send(0, bw.sub_part.base() as P, total_bs as u64, w, 0, w)?;
                    }
                }
            }
            if multi {
                let count = (total_bs * w_usize) as u64;
                if use_part {
                    for (shard, df) in shards.iter_mut().zip(&mut self.shards) {
                        let bw = df.batch_work.as_ref().ok_or("missing DFlash2 batch_work")?;
                        shard.gpu.part_receive(0, bw.sub_part.base() as P, count, bw.sub_out.base())?;
                    }
                } else {
                    let devs: Vec<&Backend> = shards.iter().map(|s| &s.gpu).collect();
                    let parts: Vec<P> = self
                        .shards
                        .iter()
                        .map(|df| df.batch_work.as_ref().unwrap().sub_part.base() as P)
                        .collect();
                    let outs: Vec<*mut c_void> = self
                        .shards
                        .iter()
                        .map(|df| df.batch_work.as_ref().unwrap().sub_out.base())
                        .collect();
                    crate::ops::sum_devices(&devs, &outs, &parts, count)?;
                }
            }
            for (shard, df) in shards.iter_mut().zip(&mut self.shards) {
                let bw = df.batch_work.as_ref().ok_or("missing DFlash2 batch_work")?;
                let ly = &df.layers[l];
                for ci in 0..k {
                    shard.gpu.muse_dflash_conv_norm(
                        bw.sub_out.at(ci * block_size * w_usize),
                        bw.dyn_w.at(ci * block_size * conv_dim),
                        ly.attn_conv_base.base(),
                        block_size as u64,
                        w,
                        self.hp.conv_group as u64,
                        1,
                        true,
                        bw.h.at(ci * block_size * w_usize),
                        &ly.ffn_norm,
                        self.hp.rms_eps,
                        bw.normed.at(ci * block_size * w_usize),
                    )?;
                }
            }

            // 2. FFN block: shared GEMMs + SwiGLU over `total_bs` rows, per-slot conv_norm.
            for (shard, df) in shards.iter_mut().zip(&mut self.shards) {
                let bw = df.batch_work.as_ref().ok_or("missing DFlash2 batch_work")?;
                let ly = &df.layers[l];
                let conv_item = [as_linear(&ly.ffn_conv_proj, bw.normed.base(), bw.dyn_w.base())];
                if half && total_bs <= 64 {
                    shard.gpu.muse_wmma_linears(&conv_item, total_bs as u64, w, ly.ffn_conv_proj.rows, &shard.work.scratch)?;
                } else {
                    linear_opt(&mut shard.gpu, &ly.ffn_conv_proj, bw.normed.base(), w, total_bs as u64, bw.dyn_w.base(), ly.ffn_conv_proj.rows, &shard.work.scratch, half)?;
                }
                for ci in 0..k {
                    shard.gpu.muse_dflash_conv(
                        bw.normed.at(ci * block_size * w_usize),
                        bw.dyn_w.at(ci * block_size * conv_dim),
                        ly.ffn_conv_base.base(),
                        block_size as u64,
                        w,
                        self.hp.conv_group as u64,
                        0,
                        false,
                        bw.conv_in.at(ci * block_size * w_usize),
                    )?;
                }
                let ffn_items = [
                    as_linear(&ly.ffn_gate, bw.conv_in.base(), bw.ffn_gate.base()),
                    as_linear(&ly.ffn_up, bw.conv_in.base(), bw.ffn_up.base()),
                ];
                if half && total_bs <= 64 {
                    shard.gpu.muse_wmma_linears(&ffn_items, total_bs as u64, w, 0, &shard.work.scratch)?;
                } else {
                    shard.gpu.linears(&ffn_items, total_bs as u64, w, 0, &shard.work.scratch)?;
                }
                shard.gpu.swiglu(
                    bw.ffn_gate.base(),
                    bw.ffn_up.base(),
                    total_bs as u64,
                    df.ffn_share as u64,
                    0.0,
                    None,
                    bw.ffn_hidden.base(),
                )?;
                if use_part
                    && half
                    && total_bs <= 64
                    && cfg!(feature = "hip")
                    && shard.gpu.muse_supports_batched_attn()
                    && dense_q_wmma_supported(&ly.ffn_down)
                {
                    shard.gpu.muse_wmma_linear_send(
                        0,
                        &ly.ffn_down.buffer,
                        ly.ffn_down.kind,
                        ly.ffn_down.rows,
                        ly.ffn_down.cols,
                        bw.ffn_hidden.base(),
                        total_bs as u64,
                        bw.sub_part.base(),
                    )?;
                } else {
                    let dst = if multi { bw.sub_part.base() } else { bw.sub_out.base() };
                    if half && total_bs <= 64 {
                        let down_item = [as_linear(&ly.ffn_down, bw.ffn_hidden.base(), dst)];
                        shard.gpu.muse_wmma_linears(&down_item, total_bs as u64, ly.ffn_down.cols, w, &shard.work.scratch)?;
                    } else {
                        linear_opt(
                            &mut shard.gpu,
                            &ly.ffn_down,
                            bw.ffn_hidden.base(),
                            ly.ffn_down.cols,
                            total_bs as u64,
                            dst,
                            w,
                            &shard.work.scratch,
                            half,
                        )?;
                    }
                    if use_part {
                        shard.gpu.part_send(0, bw.sub_part.base() as P, total_bs as u64, w, 0, w)?;
                    }
                }
            }
            if multi {
                let count = (total_bs * w_usize) as u64;
                if use_part {
                    for (shard, df) in shards.iter_mut().zip(&mut self.shards) {
                        let bw = df.batch_work.as_ref().ok_or("missing DFlash2 batch_work")?;
                        shard.gpu.part_receive(0, bw.sub_part.base() as P, count, bw.sub_out.base())?;
                    }
                } else {
                    let devs: Vec<&Backend> = shards.iter().map(|s| &s.gpu).collect();
                    let parts: Vec<P> = self
                        .shards
                        .iter()
                        .map(|df| df.batch_work.as_ref().unwrap().sub_part.base() as P)
                        .collect();
                    let outs: Vec<*mut c_void> = self
                        .shards
                        .iter()
                        .map(|df| df.batch_work.as_ref().unwrap().sub_out.base())
                        .collect();
                    crate::ops::sum_devices(&devs, &outs, &parts, count)?;
                }
            }
            for (shard, df) in shards.iter_mut().zip(&mut self.shards) {
                let bw = df.batch_work.as_ref().ok_or("missing DFlash2 batch_work")?;
                let ly = &df.layers[l];
                let next_norm = if l + 1 < self.hp.layers {
                    &df.layers[l + 1].attn_norm
                } else {
                    &df.output_norm
                };
                for ci in 0..k {
                    shard.gpu.muse_dflash_conv_norm(
                        bw.sub_out.at(ci * block_size * w_usize),
                        bw.dyn_w.at(ci * block_size * conv_dim),
                        ly.ffn_conv_base.base(),
                        block_size as u64,
                        w,
                        self.hp.conv_group as u64,
                        1,
                        true,
                        bw.h.at(ci * block_size * w_usize),
                        next_norm,
                        self.hp.rms_eps,
                        bw.normed.at(ci * block_size * w_usize),
                    )?;
                }
            }
        }

        // 3. Compact each slot's `1..1+cap_depth` normed rows into `df.h[0..total_gamma]` (`<= 16`),
        //    then run ONE shared target `lm_head` + `muse_topk_rows` + `selector_hidden`!
        let vals_words = total_gamma * top_k;
        for (idx, (shard, df)) in shards.iter_mut().zip(&mut self.shards).enumerate() {
            let bw = df.batch_work.as_ref().ok_or("missing DFlash2 batch_work")?;
            for (ci, &(_, gamma_off, cap_depth)) in slot_specs.iter().enumerate() {
                shard.gpu.copy(
                    bw.normed.at((ci * block_size + 1) * w_usize) as P,
                    df.h.at(gamma_off * w_usize),
                    (cap_depth * w_usize * 4) as u64,
                )?;
            }
            let head_in = df.h.base() as P;
            let lm_q8 = is_q8_wide_dense(&shard.output);
            if total_gamma <= 16 && lm_q8 {
                let lm_item = [as_linear(&shard.output, head_in, shard.work.logits.base())];
                shard.gpu.linears(&lm_item, total_gamma as u64, w, shard.output.rows, &shard.work.scratch)?;
            } else if half && (1..=16).contains(&total_gamma) {
                let lm_item = [as_linear(&shard.output, head_in, shard.work.logits.base())];
                shard.gpu.muse_wmma_linears(&lm_item, total_gamma as u64, w, shard.output.rows, &shard.work.scratch)?;
            } else {
                linear_opt(
                    &mut shard.gpu,
                    &shard.output,
                    head_in,
                    w,
                    total_gamma as u64,
                    shard.work.logits.base(),
                    shard.output.rows,
                    &shard.work.scratch,
                    half,
                )?;
            }
            shard.gpu.muse_topk_rows(
                shard.work.logits.base(),
                total_gamma as u64,
                shard.vocab_rows as u64,
                top_k as u64,
                shard.vocab_first as u32,
                &df.topk_scratch,
                df.out_pack.base(),
                df.out_pack.at(vals_words),
            )?;
            if idx == 0 {
                let sel_q8 = is_q8_wide_dense(&df.selector_hidden);
                if total_gamma <= 16 && sel_q8 {
                    let sel_item = [as_linear(&df.selector_hidden, head_in, df.out_pack.at(vals_words * 2))];
                    shard.gpu.linears(&sel_item, total_gamma as u64, w, df.selector_hidden.rows, &shard.work.scratch)?;
                } else if half && total_gamma <= 16 {
                    let sel_item = [as_linear(&df.selector_hidden, head_in, df.out_pack.at(vals_words * 2))];
                    shard.gpu.muse_wmma_linears(&sel_item, total_gamma as u64, w, df.selector_hidden.rows, &shard.work.scratch)?;
                } else {
                    linear_opt(
                        &mut shard.gpu,
                        &df.selector_hidden,
                        head_in,
                        w,
                        total_gamma as u64,
                        df.out_pack.at(vals_words * 2),
                        df.selector_hidden.rows,
                        &shard.work.scratch,
                        half,
                    )?;
                }
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn run_draft_body(
        &mut self,
        shards: &mut [Shard],
        linked: bool,
        part_linked: bool,
        block_size: usize,
        gamma: usize,
        top_k: usize,
        half: bool,
    ) -> Result<()> {
        let w = self.hp.width as u64;
        let head_dim = self.hp.head_dim as u64;
        let scale = 1.0f32 / (self.hp.head_dim as f32).sqrt();
        let multi = shards.len() > 1;
        let link_cap = 16 * self.hp.width;
        let use_part = multi && part_linked && block_size * self.hp.width <= link_cap;

        // Fill rows 1..block_size from VRAM-resident mask_token template inside the captured graph (0.6 us on GPU),
        // and pre-norm layer 0 attention input (subsequent norms are fused into stage-1 conv outputs).
        let mask_bytes = ((block_size - 1) * self.hp.width * 4) as u64;
        for (shard, df) in shards.iter_mut().zip(&mut self.shards) {
            shard.gpu.copy(df.h_template.base() as P, df.h.at(self.hp.width), mask_bytes)?;
            shard.gpu.rms_norm(df.h.base(), &df.layers[0].attn_norm, block_size as u64, w, self.hp.rms_eps, df.normed.base())?;
        }

        for l in 0..self.hp.layers {
            // Attention block (`df.normed` already holds rms_norm(df.h, ly.attn_norm))
            for (shard, df) in shards.iter_mut().zip(&mut self.shards) {
                let ly = &df.layers[l];
                if block_size <= 16 && is_q8_wide_dense(&ly.attn_conv_proj) {
                    let conv_item = [as_linear(&ly.attn_conv_proj, df.normed.base(), df.dyn_w.base())];
                    shard.gpu.linears(&conv_item, block_size as u64, w, ly.attn_conv_proj.rows, &shard.work.scratch)?;
                } else if half && block_size <= 16 {
                    let conv_item = [as_linear(&ly.attn_conv_proj, df.normed.base(), df.dyn_w.base())];
                    shard.gpu.muse_wmma_linears(&conv_item, block_size as u64, w, ly.attn_conv_proj.rows, &shard.work.scratch)?;
                } else {
                    linear_opt(&mut shard.gpu, &ly.attn_conv_proj, df.normed.base(), w, block_size as u64, df.dyn_w.base(), ly.attn_conv_proj.rows, &shard.work.scratch, half)?;
                }
                shard.gpu.muse_dflash_conv(
                    df.normed.base(),
                    df.dyn_w.base(),
                    ly.attn_conv_base.base(),
                    block_size as u64,
                    w,
                    self.hp.conv_group as u64,
                    0,
                    false,
                    df.conv_in.base(),
                )?;
                let qkv_items = [
                    as_linear(&ly.attn_q, df.conv_in.base(), df.q.base()),
                    as_linear(&ly.attn_k, df.conv_in.base(), df.k.base()),
                    as_linear(&ly.attn_v, df.conv_in.base(), df.v.base()),
                ];
                let qkv_q8 = is_q8_wide_dense(&ly.attn_q)
                    && is_q8_wide_dense(&ly.attn_k)
                    && is_q8_wide_dense(&ly.attn_v);
                if block_size <= 16 && qkv_q8 {
                    shard.gpu.linears(&qkv_items, block_size as u64, w, 0, &shard.work.scratch)?;
                } else if half && block_size <= 16 {
                    shard.gpu.muse_wmma_linears(&qkv_items, block_size as u64, w, 0, &shard.work.scratch)?;
                } else {
                    shard.gpu.linears(&qkv_items, block_size as u64, w, 0, &shard.work.scratch)?;
                }
                // Fused Q+K RMSNorm + split-half RoPE (4 -> 1 launch/layer).
                shard.gpu.muse_dflash_qk_norm_rope_kv(
                    Some((df.q.base(), &ly.attn_q_norm, df.q_share as u64)),
                    df.k.base(),
                    &ly.attn_k_norm,
                    df.draft_meta.at(DRAFT_POS_WORDS),
                    &df.rope_freqs,
                    block_size as u64,
                    df.kv_share as u64,
                    head_dim,
                    self.hp.rms_eps,
                    None,
                )?;
                shard.gpu.muse_dflash_attn(
                    df.q.base(),
                    df.k.base(),
                    df.v.base(),
                    ly.k_ring.base(),
                    ly.v_ring.base(),
                    df.draft_meta.at(DRAFT_PARAMS_WORDS),
                    self.hp.sliding_window as u64,
                    block_size as u64,
                    df.q_share as u64,
                    df.kv_share as u64,
                    head_dim,
                    scale,
                    self.hp.causal,
                    Some(&shard.work.attn_scratch),
                    df.attn_out.base(),
                )?;
                let out_q8 = is_q8_wide_dense(&ly.attn_output);
                if use_part && (block_size <= 8 || (block_size <= 16 && out_q8)) {
                    shard.gpu.linear_send(
                        0,
                        &ly.attn_output.buffer,
                        ly.attn_output.kind,
                        ly.attn_output.rows,
                        ly.attn_output.cols,
                        df.attn_out.base(),
                        block_size as u64,
                        df.sub_part.base(),
                    )?;
                } else if use_part && half && block_size <= 16 {
                    shard.gpu.muse_wmma_linear_send(
                        0,
                        &ly.attn_output.buffer,
                        ly.attn_output.kind,
                        ly.attn_output.rows,
                        ly.attn_output.cols,
                        df.attn_out.base(),
                        block_size as u64,
                        df.sub_part.base(),
                    )?;
                } else {
                    let dst = if multi { df.sub_part.base() } else { df.sub_out.base() };
                    if block_size <= 16 && out_q8 {
                        let out_item = [as_linear(&ly.attn_output, df.attn_out.base(), dst)];
                        shard.gpu.linears(&out_item, block_size as u64, ly.attn_output.cols, w, &shard.work.scratch)?;
                    } else if half && block_size <= 16 {
                        let out_item = [as_linear(&ly.attn_output, df.attn_out.base(), dst)];
                        shard.gpu.muse_wmma_linears(&out_item, block_size as u64, ly.attn_output.cols, w, &shard.work.scratch)?;
                    } else {
                        linear_opt(&mut shard.gpu, &ly.attn_output, df.attn_out.base(), ly.attn_output.cols, block_size as u64, dst, w, &shard.work.scratch, half)?;
                    }
                    if use_part {
                        shard.gpu.part_send(0, df.sub_part.base() as P, block_size as u64, w, 0, w)?;
                    }
                }
            }
            if multi && !use_part {
                let count = (block_size * self.hp.width) as u64;
                if linked && count <= link_cap as u64 {
                    for (shard, df) in shards.iter_mut().zip(&mut self.shards) {
                        shard.gpu.link_sum(df.sub_part.base() as P, count, df.sub_out.base(), false)?;
                    }
                } else {
                    let devs: Vec<&Backend> = shards.iter().map(|s| &s.gpu).collect();
                    let parts: Vec<P> = self.shards.iter().map(|df| df.sub_part.base() as P).collect();
                    let outs: Vec<*mut c_void> = self.shards.iter().map(|df| df.sub_out.base()).collect();
                    crate::ops::sum_devices(&devs, &outs, &parts, count)?;
                }
            }
            for (shard, df) in shards.iter_mut().zip(&mut self.shards) {
                let ly = &df.layers[l];
                if use_part {
                    shard.gpu.muse_dflash_conv_part_norm(
                        0,
                        df.sub_part.base(),
                        df.dyn_w.base(),
                        ly.attn_conv_base.base(),
                        block_size as u64,
                        w,
                        self.hp.conv_group as u64,
                        1,
                        true,
                        df.h.base(),
                        &ly.ffn_norm,
                        self.hp.rms_eps,
                        df.normed.base(),
                    )?;
                } else {
                    shard.gpu.muse_dflash_conv_norm(
                        df.sub_out.base(),
                        df.dyn_w.base(),
                        ly.attn_conv_base.base(),
                        block_size as u64,
                        w,
                        self.hp.conv_group as u64,
                        1,
                        true,
                        df.h.base(),
                        &ly.ffn_norm,
                        self.hp.rms_eps,
                        df.normed.base(),
                    )?;
                }
            }

            // FFN block (`df.normed` already holds rms_norm(df.h, ly.ffn_norm))
            for (shard, df) in shards.iter_mut().zip(&mut self.shards) {
                let ly = &df.layers[l];
                if block_size <= 16 && is_q8_wide_dense(&ly.ffn_conv_proj) {
                    let conv_item = [as_linear(&ly.ffn_conv_proj, df.normed.base(), df.dyn_w.base())];
                    shard.gpu.linears(&conv_item, block_size as u64, w, ly.ffn_conv_proj.rows, &shard.work.scratch)?;
                } else if half && block_size <= 16 {
                    let conv_item = [as_linear(&ly.ffn_conv_proj, df.normed.base(), df.dyn_w.base())];
                    shard.gpu.muse_wmma_linears(&conv_item, block_size as u64, w, ly.ffn_conv_proj.rows, &shard.work.scratch)?;
                } else {
                    linear_opt(&mut shard.gpu, &ly.ffn_conv_proj, df.normed.base(), w, block_size as u64, df.dyn_w.base(), ly.ffn_conv_proj.rows, &shard.work.scratch, half)?;
                }
                shard.gpu.muse_dflash_conv(
                    df.normed.base(),
                    df.dyn_w.base(),
                    ly.ffn_conv_base.base(),
                    block_size as u64,
                    w,
                    self.hp.conv_group as u64,
                    0,
                    false,
                    df.conv_in.base(),
                )?;
                let ffn_items = [
                    as_linear(&ly.ffn_gate, df.conv_in.base(), df.ffn_gate.base()),
                    as_linear(&ly.ffn_up, df.conv_in.base(), df.ffn_up.base()),
                ];
                let ffn_q8 = is_q8_wide_dense(&ly.ffn_gate) && is_q8_wide_dense(&ly.ffn_up);
                if block_size <= 16 && ffn_q8 {
                    shard.gpu.linears(&ffn_items, block_size as u64, w, 0, &shard.work.scratch)?;
                } else if half && block_size <= 16 {
                    shard.gpu.muse_wmma_linears(&ffn_items, block_size as u64, w, 0, &shard.work.scratch)?;
                } else {
                    shard.gpu.linears(&ffn_items, block_size as u64, w, 0, &shard.work.scratch)?;
                }
                shard.gpu.swiglu(df.ffn_gate.base(), df.ffn_up.base(), block_size as u64, df.ffn_share as u64, 0.0, None, df.ffn_hidden.base())?;
                let down_q8 = is_q8_wide_dense(&ly.ffn_down);
                if use_part && (block_size <= 8 || (block_size <= 16 && down_q8)) {
                    shard.gpu.linear_send(
                        0,
                        &ly.ffn_down.buffer,
                        ly.ffn_down.kind,
                        ly.ffn_down.rows,
                        ly.ffn_down.cols,
                        df.ffn_hidden.base(),
                        block_size as u64,
                        df.sub_part.base(),
                    )?;
                } else if use_part && half && block_size <= 16 {
                    shard.gpu.muse_wmma_linear_send(
                        0,
                        &ly.ffn_down.buffer,
                        ly.ffn_down.kind,
                        ly.ffn_down.rows,
                        ly.ffn_down.cols,
                        df.ffn_hidden.base(),
                        block_size as u64,
                        df.sub_part.base(),
                    )?;
                } else {
                    let dst = if multi { df.sub_part.base() } else { df.sub_out.base() };
                    if block_size <= 16 && down_q8 {
                        let down_item = [as_linear(&ly.ffn_down, df.ffn_hidden.base(), dst)];
                        shard.gpu.linears(&down_item, block_size as u64, ly.ffn_down.cols, w, &shard.work.scratch)?;
                    } else if half && block_size <= 16 {
                        let down_item = [as_linear(&ly.ffn_down, df.ffn_hidden.base(), dst)];
                        shard.gpu.muse_wmma_linears(&down_item, block_size as u64, ly.ffn_down.cols, w, &shard.work.scratch)?;
                    } else {
                        linear_opt(&mut shard.gpu, &ly.ffn_down, df.ffn_hidden.base(), ly.ffn_down.cols, block_size as u64, dst, w, &shard.work.scratch, half)?;
                    }
                    if use_part {
                        shard.gpu.part_send(0, df.sub_part.base() as P, block_size as u64, w, 0, w)?;
                    }
                }
            }
            if multi && !use_part {
                let count = (block_size * self.hp.width) as u64;
                if linked && count <= link_cap as u64 {
                    for (shard, df) in shards.iter_mut().zip(&mut self.shards) {
                        shard.gpu.link_sum(df.sub_part.base() as P, count, df.sub_out.base(), false)?;
                    }
                } else {
                    let devs: Vec<&Backend> = shards.iter().map(|s| &s.gpu).collect();
                    let parts: Vec<P> = self.shards.iter().map(|df| df.sub_part.base() as P).collect();
                    let outs: Vec<*mut c_void> = self.shards.iter().map(|df| df.sub_out.base()).collect();
                    crate::ops::sum_devices(&devs, &outs, &parts, count)?;
                }
            }
            for (shard, df) in shards.iter_mut().zip(&mut self.shards) {
                let ly = &df.layers[l];
                let next_norm = if l + 1 < self.hp.layers {
                    &df.layers[l + 1].attn_norm
                } else {
                    &df.output_norm
                };
                if use_part {
                    shard.gpu.muse_dflash_conv_part_norm(
                        0,
                        df.sub_part.base(),
                        df.dyn_w.base(),
                        ly.ffn_conv_base.base(),
                        block_size as u64,
                        w,
                        self.hp.conv_group as u64,
                        1,
                        true,
                        df.h.base(),
                        next_norm,
                        self.hp.rms_eps,
                        df.normed.base(),
                    )?;
                } else {
                    shard.gpu.muse_dflash_conv_norm(
                        df.sub_out.base(),
                        df.dyn_w.base(),
                        ly.ffn_conv_base.base(),
                        block_size as u64,
                        w,
                        self.hp.conv_group as u64,
                        1,
                        true,
                        df.h.base(),
                        next_norm,
                        self.hp.rms_eps,
                        df.normed.base(),
                    )?;
                }
            }
        }

        // Final norm was fused into layer `layers - 1`'s FFN conv output (`df.normed` rows 1..block_size).
        // Feed `df.normed.at(width)` directly to shared target lm_head + selector_hidden + GPU top-K.
        let vals_words = gamma * top_k;
        for (idx, (shard, df)) in shards.iter_mut().zip(&mut self.shards).enumerate() {
            let head_in = df.normed.at(self.hp.width) as P;
            let lm_q8 = is_q8_wide_dense(&shard.output);
            if gamma <= 16 && lm_q8 {
                let lm_item = [as_linear(&shard.output, head_in, shard.work.logits.base())];
                shard.gpu.linears(&lm_item, gamma as u64, w, shard.output.rows, &shard.work.scratch)?;
            } else if half && (1..=16).contains(&gamma) {
                let lm_item = [as_linear(&shard.output, head_in, shard.work.logits.base())];
                shard.gpu.muse_wmma_linears(&lm_item, gamma as u64, w, shard.output.rows, &shard.work.scratch)?;
            } else {
                linear_opt(
                    &mut shard.gpu,
                    &shard.output,
                    head_in,
                    w,
                    gamma as u64,
                    shard.work.logits.base(),
                    shard.output.rows,
                    &shard.work.scratch,
                    half,
                )?;
            }
            shard.gpu.muse_topk_rows(
                shard.work.logits.base(),
                gamma as u64,
                shard.vocab_rows as u64,
                top_k as u64,
                shard.vocab_first as u32,
                &df.topk_scratch,
                df.out_pack.base(),
                df.out_pack.at(vals_words),
            )?;
            if idx == 0 {
                let sel_q8 = is_q8_wide_dense(&df.selector_hidden);
                if gamma <= 16 && sel_q8 {
                    let sel_item = [as_linear(&df.selector_hidden, head_in, df.out_pack.at(vals_words * 2))];
                    shard.gpu.linears(&sel_item, gamma as u64, w, df.selector_hidden.rows, &shard.work.scratch)?;
                } else if half && gamma <= 16 {
                    let sel_item = [as_linear(&df.selector_hidden, head_in, df.out_pack.at(vals_words * 2))];
                    shard.gpu.muse_wmma_linears(&sel_item, gamma as u64, w, df.selector_hidden.rows, &shard.work.scratch)?;
                } else {
                    linear_opt(
                        &mut shard.gpu,
                        &df.selector_hidden,
                        head_in,
                        w,
                        gamma as u64,
                        df.out_pack.at(vals_words * 2),
                        df.selector_hidden.rows,
                        &shard.work.scratch,
                        half,
                    )?;
                }
            }
        }
        Ok(())
    }
}

#[derive(Clone)]
struct DraftTreeJob<'a> {
    anchor: u32,
    cap_nodes: usize,
    cap_depth: usize,
    temperature: f64,
    per_row_top: &'a [Vec<(f32, u32)>],
    h_proj: &'a [f32],
}

fn build_draft_tree_with_selector(
    selector: &CandidateSelector<'_>,
    rank: usize,
    job: &DraftTreeJob<'_>,
) -> DraftTree {
    let anchor = job.anchor;
    let cap_nodes = job.cap_nodes;
    let cap_depth = job.cap_depth;
    let temperature = job.temperature;
    let per_row_top = job.per_row_top;
    let h_proj = job.h_proj;
    let tree_temp = if temperature > 0.0 {
        temperature.clamp(0.5, 2.0) as f32
    } else {
        1.0f32
    };

    let mut tokens = Vec::with_capacity(cap_nodes);
    let mut parents = Vec::with_capacity(cap_nodes);
    let mut depths = Vec::with_capacity(cap_nodes);
    let mut ancestors = vec![0u8; cap_nodes * MAX_VERIFY_ROWS];
    let mut children: Vec<Vec<usize>> = Vec::with_capacity(cap_nodes);
    tokens.push(anchor);
    parents.push(-1);
    depths.push(0);
    ancestors[0] = 0;
    children.push(Vec::new());

    // Frontier of candidate edges `(path_prob, parent_idx, token)` ordered deterministically.
    let mut frontier: Vec<(f32, usize, u32)> = Vec::with_capacity(cap_nodes * 6);
    let push_children = |frontier: &mut Vec<(f32, usize, u32)>,
                         parent_idx: usize,
                         parent_tok: u32,
                         parent_depth: usize,
                         parent_prob: f32| {
        if parent_depth >= cap_depth {
            return;
        }
        let r = parent_depth;
        let h_row = &h_proj[r * rank..(r + 1) * rank];
        let scored = selector.score_candidates(parent_tok, h_row, &per_row_top[r]);
        let Some(&(max_s, _)) = scored.first() else {
            return;
        };
        if !max_s.is_finite() {
            return;
        }
        let inv_t = 1.0f32 / tree_temp;
        let mut weights = [0.0f32; 16];
        let count = scored.len().min(weights.len());
        let mut sum = 0.0f32;
        for i in 0..count {
            let w = ((scored[i].0 - max_s) * inv_t).exp();
            weights[i] = w;
            sum += w;
        }
        if !(sum.is_finite() && sum > 0.0) {
            return;
        }
        let inv_sum = 1.0f32 / sum;
        const MAX_BRANCH: usize = 6;
        for i in 0..count.min(MAX_BRANCH) {
            let prob = parent_prob * (weights[i] * inv_sum);
            if prob > 0.0 {
                frontier.push((prob, parent_idx, scored[i].1));
            }
        }
    };

    push_children(&mut frontier, 0, anchor, 0, 1.0);
    while tokens.len() < cap_nodes {
        let best_pos = frontier
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| {
                a.0.total_cmp(&b.0)
                    .then_with(|| b.1.cmp(&a.1))
                    .then_with(|| b.2.cmp(&a.2))
            })
            .map(|(i, _)| i);
        let Some(pos) = best_pos else {
            break;
        };
        let (prob, parent_idx, tok) = frontier.swap_remove(pos);
        if children[parent_idx].iter().any(|&c| tokens[c] == tok) {
            continue;
        }
        let idx = tokens.len();
        let depth = depths[parent_idx] + 1;
        let p_off = parent_idx * MAX_VERIFY_ROWS;
        let c_off = idx * MAX_VERIFY_ROWS;
        for d in 0..depth as usize {
            ancestors[c_off + d] = ancestors[p_off + d];
        }
        ancestors[c_off + depth as usize] = idx as u8;
        tokens.push(tok);
        parents.push(parent_idx as i32);
        depths.push(depth);
        children.push(Vec::new());
        children[parent_idx].push(idx);
        push_children(&mut frontier, idx, tok, depth as usize, prob);
    }
    ancestors.truncate(tokens.len() * MAX_VERIFY_ROWS);

    DraftTree {
        tokens,
        parents,
        depths,
        ancestors,
        children,
    }
}

/// Build draft trees across `jobs` in parallel using the shared [`crate::dflash2::selector_pool`]
/// when `jobs.len() >= 2` (inline otherwise). Unlike Qwen's linear 5-token chain (`>= 3` seats),
/// each Muse-Glimmer tree expands up to 16 nodes (`cap_nodes <= 16`, `MAX_BATCH_DRAFT_SLOTS = 4`),
/// so parallelizing from 2 slots already amortizes thread wakeup cost. Every slot operates on
/// disjoint read-only slices, producing bit-for-bit identical trees to sequential execution.
fn select_draft_trees_batch(
    selector: &CandidateSelector<'_>,
    rank: usize,
    jobs: &[DraftTreeJob<'_>],
) -> Vec<Option<DraftTree>> {
    let run_job = |job: &DraftTreeJob<'_>| {
        let tree = build_draft_tree_with_selector(selector, rank, job);
        (tree.tokens.len() >= 2).then_some(tree)
    };
    if jobs.len() >= 2 {
        if let Some(pool) = crate::dflash2::selector_pool() {
            return pool.install(|| jobs.par_iter().map(run_job).collect());
        }
    }
    jobs.iter().map(run_job).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn f32_to_bf16_le(v: f32) -> [u8; 2] {
        ((v.to_bits() >> 16) as u16).to_le_bytes()
    }

    #[test]
    fn selector_pool_parallel_draft_trees_match_sequential_bit_for_bit() {
        const VOCAB: usize = 64;
        const RANK: usize = 32;
        let mut pred = Vec::with_capacity(VOCAB * RANK * 2);
        let mut succ = Vec::with_capacity(VOCAB * RANK * 2);
        for v in 0..VOCAB {
            for r in 0..RANK {
                let p = (((v * 17 + r * 31) % 97) as f32 - 48.0) * 0.025;
                let s = (((v * 23 + r * 13 + 7) % 89) as f32 - 44.0) * 0.025;
                pred.extend_from_slice(&f32_to_bf16_le(p));
                succ.extend_from_slice(&f32_to_bf16_le(s));
            }
        }
        let selector = CandidateSelector::with_kinds(
            &pred,
            crate::dflash2::GGML_BF16,
            &succ,
            crate::dflash2::GGML_BF16,
            VOCAB,
            RANK,
        )
        .unwrap();

        // Edge case: truncated codebook is rejected cleanly.
        assert!(CandidateSelector::with_kinds(
            &pred[..pred.len() - 2],
            crate::dflash2::GGML_BF16,
            &succ,
            crate::dflash2::GGML_BF16,
            VOCAB,
            RANK,
        )
        .is_err());

        // Edge case: empty batch returns empty Vec.
        assert!(select_draft_trees_batch(&selector, RANK, &[]).is_empty());

        let depths = [4usize, 5, 3, 4];
        let anchors = [3u32, 11, 29, 47];
        let temps = [0.0f64, 0.7, 1.2, 2.5];
        let mut all_top: Vec<Vec<Vec<(f32, u32)>>> = Vec::new();
        let mut all_h: Vec<Vec<f32>> = Vec::new();
        for s in 0..4 {
            let d = depths[s];
            let mut top_rows = Vec::with_capacity(d);
            let mut h_rows = Vec::with_capacity(d * RANK);
            for r in 0..d {
                let mut cands = Vec::with_capacity(12);
                for k in 0..12usize {
                    let tok = ((s * 13 + r * 7 + k * 5) % VOCAB) as u32;
                    // Include intentional near-ties / exact ties to verify deterministic tie-breaking.
                    let logit = 8.0 - (k / 2) as f32 * 0.35;
                    cands.push((logit, tok));
                }
                top_rows.push(cands);
                for j in 0..RANK {
                    h_rows.push((((s * 29 + r * 11 + j * 3) % 41) as f32 - 20.0) * 0.04);
                }
            }
            all_top.push(top_rows);
            all_h.push(h_rows);
        }

        let jobs: Vec<DraftTreeJob<'_>> = (0..4)
            .map(|s| DraftTreeJob {
                anchor: anchors[s],
                cap_nodes: 12,
                cap_depth: depths[s],
                temperature: temps[s],
                per_row_top: &all_top[s],
                h_proj: &all_h[s],
            })
            .collect();

        // Edge case: single job inline path matches sequential.
        let single = select_draft_trees_batch(&selector, RANK, &jobs[..1]);
        assert_eq!(single.len(), 1);
        let single_seq = build_draft_tree_with_selector(&selector, RANK, &jobs[0]);
        assert_eq!(single[0].as_ref().unwrap().tokens, single_seq.tokens);

        // Edge case: empty candidates produce a 1-node tree which maps to `None`.
        let empty_top: Vec<Vec<(f32, u32)>> = vec![Vec::new()];
        let empty_h = vec![0.0f32; RANK];
        let empty_jobs = [
            DraftTreeJob {
                anchor: 1,
                cap_nodes: 8,
                cap_depth: 1,
                temperature: 1.0,
                per_row_top: &empty_top,
                h_proj: &empty_h,
            },
            jobs[0].clone(),
        ];
        let mixed = select_draft_trees_batch(&selector, RANK, &empty_jobs);
        assert!(mixed[0].is_none(), "1-node tree with no candidates must map to None");
        assert!(mixed[1].is_some());

        let parallel = select_draft_trees_batch(&selector, RANK, &jobs);
        assert_eq!(parallel.len(), jobs.len());
        for (i, (par, job)) in parallel.iter().zip(&jobs).enumerate() {
            let seq_tree = build_draft_tree_with_selector(&selector, RANK, job);
            let seq = (seq_tree.tokens.len() >= 2).then_some(seq_tree);
            let (Some(p), Some(q)) = (par.as_ref(), seq.as_ref()) else {
                panic!("slot {i} unexpectedly produced empty draft tree");
            };
            assert_eq!(p.tokens, q.tokens, "slot {i} tokens mismatch");
            assert_eq!(p.parents, q.parents, "slot {i} parents mismatch");
            assert_eq!(p.depths, q.depths, "slot {i} depths mismatch");
            assert_eq!(p.ancestors, q.ancestors, "slot {i} ancestors mismatch");
            assert_eq!(p.children, q.children, "slot {i} children mismatch");
        }
    }
}
