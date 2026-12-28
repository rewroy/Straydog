//! Companion single-layer MTP (Multi-Token Prediction) speculative drafter for NemoChonk-Nano-95B
//! (`nemochonk.nextn_predict_layers = 1`, layer 40: Full MQA + Lightning Indexer + Shortcut Latent MoE,
//! no hyper-connections / single residual stream).
//!
//! Shares the trunk's `token_embd.weight` and sharded `output.weight` (`lm_head`), loading only
//! layer 40 (~1.68 GiB total: ~0.84 GiB/GPU in TP=2 VRAM, or ~120 MiB VRAM + 1.59 GiB mapped
//! pinned host experts on single 16 GiB GPUs).

use std::collections::HashMap;
use std::ffi::c_void;
use std::fs::File;
use std::path::{Path, PathBuf};

use memmap2::Mmap;
use straydog_gguf::{ModelHeader, TensorInfo};

use crate::arch::served::{Draw, Proposal, SlotLayout};
use crate::arch::{Tensor, Tensors};
use crate::gpu::{Backend, Result};
use crate::model::Rng;
use crate::ops::Buffer;
use crate::pinned::Pinned;
use straydog_gpu::ffi::sd_nemo_moe_split;

use super::engine::{
    as_linear, dims_2d, linear_opt, linears_by_kind, row_bytes, sum_shards, upload_dense_cols,
    upload_dense_rows, upload_dense_whole, upload_f32_tensor, Dense, KvStorage, MqaState, Shard,
    DECODE_ROWS,
};
use super::{AttentionKind, FfnKind, Hparams, ARCHITECTURE};

type P = *const c_void;

/// Default maximum speculative drafts per pass for NemoChonk MTP (confidence-gated adaptive 1..3 drafts:
/// stops after 1 draft on uncertain tokens and extends to 2-3 drafts on high-confidence continuations).
pub const DEFAULT_MTP_DRAFTS: usize = 3;

/// Maximum rows held in MTP work buffers (chunked during prefill ingest to save ~144 MiB/GPU VRAM).
const MTP_MAX_CHUNK: usize = 512;

fn floats(gpu: &mut Backend, count: usize) -> Result<Buffer> {
    gpu.buffer((count.max(1) * 4) as u64)
}

fn mtp_layer_index(header: &ModelHeader) -> Option<usize> {
    if header.architecture != ARCHITECTURE {
        return None;
    }
    let keys = crate::arch::Keys::new(header);
    let nextn = keys.count("nextn_predict_layers").ok()?;
    let blocks = keys.count("block_count").ok()?;
    if nextn == 0 || blocks <= nextn {
        return None;
    }
    let layer = blocks - nextn;
    let eh = format!("blk.{layer}.nextn.eh_proj.weight");
    header.tensors.iter().any(|t| t.name == eh).then_some(layer)
}

/// Resolve an explicit `-md` file or directory, or search `root`, `root/mtp*`, `root/../mtp*`, and `root/..`
/// for a NemoChonk MTP GGUF.
pub fn find_mtp_gguf_in(root: &Path, expected_width: Option<usize>) -> Option<PathBuf> {
    crate::arch::common::find_gguf_sidecar_in(root, "mtp", false, |path| {
        let Ok(mut f) = File::open(path) else { return false };
        let Ok(header) = straydog_gguf::inspect(&mut f) else { return false };
        if mtp_layer_index(&header).is_none() {
            return false;
        }
        let keys = crate::arch::Keys::new(&header);
        let Ok(width) = keys.count("embedding_length") else { return false };
        expected_width.is_none_or(|w| width == w)
    })
}

/// Check that an already-parsed MTP GGUF header matches `target`.
pub fn mtp_header_compatible(header: &ModelHeader, target: &Hparams) -> bool {
    if mtp_layer_index(header).is_none() {
        return false;
    }
    let keys = crate::arch::Keys::new(header);
    let Ok(width) = keys.count("embedding_length") else { return false };
    let Ok(experts) = keys.count("expert_count") else { return false };
    let Ok(latent) = keys.count("moe_latent_size") else { return false };
    let Ok(heads) = keys.count("attention.head_count") else { return false };
    width == target.width && experts == target.experts && latent == target.latent_size && heads == target.heads
}

/// Search beside `root` for a NemoChonk MTP GGUF compatible with `target`.
pub fn find_mtp_gguf(root: &Path, target: &Hparams) -> Option<PathBuf> {
    let path = find_mtp_gguf_in(root, Some(target.width))?;
    let mut f = File::open(&path).ok()?;
    let header = straydog_gguf::inspect(&mut f).ok()?;
    mtp_header_compatible(&header, target).then_some(path)
}

/// Estimate per-GPU VRAM bytes required by the NemoChonk MTP layer plus GDP verify backup slots
/// from an already-parsed (and for pinned bundles, authenticated) GGUF header.
pub fn estimate_mtp_vram_bytes_from_header(
    header: &ModelHeader,
    target: &Hparams,
    context: usize,
    batch: usize,
    parts: usize,
    host_kv: bool,
    host_experts: bool,
    draft_override: Option<usize>,
) -> Result<u64> {
    let layer = mtp_layer_index(header).ok_or("not a NemoChonk MTP GGUF (missing nextn layer)")?;
    let prefix = format!("blk.{layer}.");
    let p = parts.max(1) as u64;

    let mut weights = 0u64;
    for t in &header.tensors {
        let Some(rest) = t.name.strip_prefix(&prefix) else { continue };
        let is_exp = rest == "ffn_up_exps.weight" || rest == "ffn_down_exps.weight";
        if is_exp && host_experts {
            continue;
        }
        let divided = is_exp
            || rest == "attn_q.weight"
            || rest == "attn_output.weight"
            || rest == "ffn_up_shexp.weight"
            || rest == "ffn_down_shexp.weight";
        weights += if divided { t.bytes.div_ceil(p) } else { t.bytes };
    }

    let kv_bytes = if host_kv {
        context as u64 * target.index_dim as u64 * 2 // idx_k stays in VRAM
    } else {
        context as u64 * (2 * target.head_dim + target.index_dim) as u64 * 2
    };

    // GDP per-row verify backup buffers on this shard: `max_drafts` slots across all GDP layers.
    let gdp_layers = target
        .layers
        .iter()
        .filter(|l| l.attention == AttentionKind::Gdp)
        .count() as u64;
    let h_share = (target.ssm_groups / parts.max(1)) as u64;
    let ch_share = (target.gdp_channels() / parts.max(1)) as u64;
    let drafts = draft_override
        .unwrap_or_else(configured_max_drafts)
        .clamp(1, DECODE_ROWS - 1) as u64;
    let gdp_backup = gdp_layers
        * drafts
        * (h_share * target.ssm_state_size as u64 * target.ssm_value_dim as u64 * 4 + 3 * ch_share * 4);

    let cap = batch.min(MTP_MAX_CHUNK).max(DECODE_ROWS) as u64;
    let work = cap * (target.width as u64 * 8 + 2) * 4 + (16 << 20);
    Ok(weights + kv_bytes + gdp_backup + work)
}

/// Estimate pinned host RAM bytes required by NemoChonk MTP when its K/V and/or experts live in host memory.
pub fn estimate_mtp_host_bytes_from_header(
    header: &ModelHeader,
    target: &Hparams,
    context: usize,
    host_kv: bool,
    host_experts: bool,
) -> Result<u64> {
    let layer = mtp_layer_index(header).ok_or("not a NemoChonk MTP GGUF (missing nextn layer)")?;
    let prefix = format!("blk.{layer}.");
    let mut host = 0u64;
    if host_experts {
        for t in &header.tensors {
            let Some(rest) = t.name.strip_prefix(&prefix) else { continue };
            if rest == "ffn_up_exps.weight" || rest == "ffn_down_exps.weight" {
                host = host.saturating_add(t.bytes);
            }
        }
    }
    if host_kv {
        host = host.saturating_add(context as u64 * (2 * target.head_dim) as u64 * 2);
    }
    Ok(host)
}

/// Estimate per-GPU VRAM bytes required by an unpinned local NemoChonk MTP GGUF on disk.
pub fn estimate_mtp_vram_bytes(
    path: &Path,
    target: &Hparams,
    context: usize,
    batch: usize,
    parts: usize,
    host_kv: bool,
    host_experts: bool,
    draft_override: Option<usize>,
) -> Result<u64> {
    let mut f = File::open(path).map_err(|e| format!("open NemoChonk MTP GGUF {}: {e}", path.display()))?;
    let header = straydog_gguf::inspect(&mut f).map_err(|e| format!("inspect NemoChonk MTP GGUF: {e}"))?;
    estimate_mtp_vram_bytes_from_header(&header, target, context, batch, parts, host_kv, host_experts, draft_override)
}

/// Estimate pinned host RAM bytes required by an unpinned local NemoChonk MTP GGUF on disk.
pub fn estimate_mtp_host_bytes(
    path: &Path,
    target: &Hparams,
    context: usize,
    host_kv: bool,
    host_experts: bool,
) -> Result<u64> {
    let mut f = File::open(path).map_err(|e| format!("open NemoChonk MTP GGUF {}: {e}", path.display()))?;
    let header = straydog_gguf::inspect(&mut f).map_err(|e| format!("inspect NemoChonk MTP GGUF: {e}"))?;
    estimate_mtp_host_bytes_from_header(&header, target, context, host_kv, host_experts)
}

/// Optional serialized MTP sequence state stored inside a NemoChonk [`Snapshot`].
#[derive(Clone)]
pub struct MtpSnapshot {
    pub mtp_pos: usize,
    pub has_pending_h: bool,
    pub pending_h: Vec<u8>,
    pub k_bytes: Vec<u8>,
    pub v_bytes: Vec<u8>,
    pub idx_k_bytes: Vec<u8>,
}

impl MtpSnapshot {
    pub fn bytes(&self) -> u64 {
        (self.pending_h.len() + self.k_bytes.len() + self.v_bytes.len() + self.idx_k_bytes.len()) as u64
    }
}

pub(super) struct MtpShard {
    // NextN projection & norms
    enorm: Buffer,
    hnorm: Buffer,
    eh_proj_e: Dense, // [width -> width] (cols 0..width of eh_proj)
    eh_proj_h: Dense, // [width -> width] (cols width..2*width of eh_proj)
    shared_head_norm: Buffer,
    // Layer 40 MQA + Indexer
    attn_norm: Buffer,
    attn_q: Dense,
    attn_k: Dense,
    attn_v: Dense,
    attn_output: Dense,
    idx_q_norm: Buffer,
    idx_q_norm_b: Buffer,
    idx_k_norm: Buffer,
    idx_k_norm_b: Buffer,
    idx_attn_q_b: Dense,
    idx_attn_k: Dense,
    idx_proj: Dense,
    // Layer 40 Shortcut Latent MoE
    ffn_norm: Buffer,
    ffn_pre_exp_norm: Option<Buffer>,
    ffn_gate_inp: Dense,
    exp_probs_b: Buffer,
    ffn_latent_down: Dense,
    ffn_routed_norm: Buffer,
    ffn_latent_up: Dense,
    ffn_up_shexp: Dense,
    ffn_down_shexp: Dense,
    expert_kinds: [u32; 2],
    expert_offsets: [u64; 2],
    expert_slot_bytes: u64,
    _expert_slab: Buffer,
    expert_table: Buffer,
    #[allow(dead_code)]
    expert_ptrs: Vec<u64>,
    // Layer 40 MQA KV + Indexer cache
    mqa: MqaState,
    // Cached last trunk post-output_norm hidden state H[trunk_pos - 1]
    pending_h: Buffer,
    /// Canonical per-slot MTP MQA views and `pending_h` buffers when `total_slots > 1`.
    slot_mqa: Vec<MqaState>,
    slot_pending_h: Vec<Buffer>,
    /// Full-context MTP MQA view reserved for `FixedSplit` combined-single mode.
    combined_mqa: Option<MqaState>,
    /// Staged trunk hidden states for deferred fused ingest+draft (`[DECODE_ROWS, width]`).
    pending_h_buf: Buffer,
    slot_pending_h_buf: Vec<Buffer>,
    /// Optional compact Q4_0 SoA shadow copy of trunk `output.weight` for 2x faster MTP drafting.
    q4_head: Option<Buffer>,
    // Work buffers (reused across ingest and draft; sized for cap)
    e_in: Buffer,
    h_in: Buffer,
    e_norm: Buffer,
    h_norm: Buffer,
    x: Buffer,
    residual: Buffer,
    tmp: Buffer,
    h_out: Buffer,
    positions: Buffer,
    visible: Buffer,
}

const COMBINED_GRAPH_TAG: u64 = 0xFFFF;

#[derive(Clone)]
struct MtpSlotState {
    mtp_pos: usize,
    has_pending_h: bool,
    drafted_anchor: Option<(usize, u32)>,
    last_draft_logits: Vec<Vec<f32>>,
    pending_ingest_base: usize,
    pending_ingest_tokens: Vec<u32>,
    draft_dense_warm: [bool; DECODE_ROWS + 1],
    draft_sparse_warm: [bool; DECODE_ROWS + 1],
    draft_sparse_bucket: [Option<usize>; DECODE_ROWS + 1],
    ingest_dense_warm: [bool; DECODE_ROWS + 1],
    ingest_sparse_warm: [bool; DECODE_ROWS + 1],
    ingest_sparse_bucket: [Option<usize>; DECODE_ROWS + 1],
}

impl Default for MtpSlotState {
    fn default() -> Self {
        Self {
            mtp_pos: 0,
            has_pending_h: false,
            drafted_anchor: None,
            last_draft_logits: Vec::new(),
            pending_ingest_base: 0,
            pending_ingest_tokens: Vec::new(),
            draft_dense_warm: [false; DECODE_ROWS + 1],
            draft_sparse_warm: [false; DECODE_ROWS + 1],
            draft_sparse_bucket: [None; DECODE_ROWS + 1],
            ingest_dense_warm: [false; DECODE_ROWS + 1],
            ingest_sparse_warm: [false; DECODE_ROWS + 1],
            ingest_sparse_bucket: [None; DECODE_ROWS + 1],
        }
    }
}

pub(super) struct MtpDrafter {
    pub max_drafts: usize,
    pub host_kv: bool,
    pub host_experts: bool,
    pub shards: Vec<MtpShard>,
    pub mtp_pos: usize,
    pub has_pending_h: bool,
    /// When `draft()` already wrote the exact slot `L - 1` for `(anchor, H[L - 1])`.
    pub drafted_anchor: Option<(usize, u32)>,
    /// Saved draft logits rows for exact `Proposal::drawn` / `drawn_row` rejection sampling.
    pub last_draft_logits: Vec<Vec<f32>>,
    /// Deferred verified tokens to fuse into the next `draft()` Layer 40 pass (eliminates double pass on accept).
    pending_ingest_base: usize,
    pending_ingest_tokens: Vec<u32>,
    /// Reusable per-step logits buffer to avoid 1 MiB heap allocations on every draft step.
    scratch_logits: Vec<f32>,
    cap_n: usize,
    draft_dense_warm: [bool; DECODE_ROWS + 1],
    draft_sparse_warm: [bool; DECODE_ROWS + 1],
    draft_sparse_bucket: [Option<usize>; DECODE_ROWS + 1],
    ingest_dense_warm: [bool; DECODE_ROWS + 1],
    ingest_sparse_warm: [bool; DECODE_ROWS + 1],
    ingest_sparse_bucket: [Option<usize>; DECODE_ROWS + 1],
    /// Multi-slot S1 state when `total_slots > 1`.
    slots: Vec<MtpSlotState>,
    active_slot: usize,
    combined_single: bool,
    combined_draft_dense_warm: [bool; DECODE_ROWS + 1],
    combined_draft_sparse_warm: [bool; DECODE_ROWS + 1],
    combined_draft_sparse_bucket: [Option<usize>; DECODE_ROWS + 1],
    combined_ingest_dense_warm: [bool; DECODE_ROWS + 1],
    combined_ingest_sparse_warm: [bool; DECODE_ROWS + 1],
    combined_ingest_sparse_bucket: [Option<usize>; DECODE_ROWS + 1],
}

fn configured_max_drafts() -> usize {
    std::env::var("STRAYDOG_NEMO_MTP_DRAFTS")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .filter(|&n| (1..DECODE_ROWS).contains(&n))
        .unwrap_or(DEFAULT_MTP_DRAFTS)
}

fn pack_mtp_experts(
    gpu: &mut Backend,
    up_t: &Tensor<'_>,
    dn_t: &Tensor<'_>,
    hp: &Hparams,
    part: usize,
    parts: usize,
    expert_ff: usize,
    host_experts: bool,
) -> Result<(Buffer, Buffer, Vec<u64>, [u32; 2], [u64; 2], u64)> {
    let ff_share = expert_ff / parts;
    let up_rb = row_bytes(up_t.kind, hp.latent_size)?;
    let up_stride = expert_ff * up_rb;
    let up_bytes = ff_share * up_rb;
    let up_col_off = part * ff_share * up_rb;

    let dn_full_rb = row_bytes(dn_t.kind, expert_ff)?;
    let dn_stride = hp.latent_size * dn_full_rb;
    let dn_skip = row_bytes(dn_t.kind, part * ff_share)?;
    let dn_take = row_bytes(dn_t.kind, ff_share)?;
    let dn_kept_bytes = hp.latent_size * dn_take;

    let dn_offset = (up_bytes + 15) & !15;
    let slot_bytes = (dn_offset + dn_kept_bytes + 255) & !255;
    let total_bytes = hp.experts * slot_bytes;

    let mut packed = vec![0u8; total_bytes];
    for e in 0..hp.experts {
        let dst_slot = &mut packed[e * slot_bytes..(e + 1) * slot_bytes];
        // Role 0: up_exps [latent_size, ff_share]
        let up_src = e * up_stride + up_col_off;
        dst_slot[..up_bytes].copy_from_slice(&up_t.data[up_src..up_src + up_bytes]);
        // Role 1: down_exps [ff_share, latent_size]
        let dn_src_e = e * dn_stride;
        if parts == 1 {
            dst_slot[dn_offset..dn_offset + dn_stride].copy_from_slice(&dn_t.data[dn_src_e..dn_src_e + dn_stride]);
        } else {
            for r in 0..hp.latent_size {
                let src = dn_src_e + r * dn_full_rb + dn_skip;
                let dst = dn_offset + r * dn_take;
                dst_slot[dst..dst + dn_take].copy_from_slice(&dn_t.data[src..src + dn_take]);
            }
        }
    }

    let slab = if host_experts {
        let buf = gpu.host_buffer(total_bytes as u64)?;
        gpu.write_buffer(&buf, 0, &packed)?;
        buf
    } else {
        gpu.upload_bytes(&packed)?
    };

    let base_addr = slab.base() as u64;
    let ptrs: Vec<u64> = (0..hp.experts)
        .map(|e| base_addr + (e * slot_bytes) as u64)
        .collect();
    let ptr_bytes: &[u8] = unsafe { std::slice::from_raw_parts(ptrs.as_ptr().cast(), ptrs.len() * 8) };
    let table = gpu.upload_bytes(ptr_bytes)?;

    Ok((
        slab,
        table,
        ptrs,
        [up_t.kind, dn_t.kind],
        [0, dn_offset as u64],
        slot_bytes as u64,
    ))
}

fn sample_draft(logits: &[f32], draw: Option<(f32, &mut Rng)>) -> (u32, Option<f32>) {
    match draw {
        None => {
            let mut best_i = 0usize;
            let mut best_v = f32::NEG_INFINITY;
            for (i, &v) in logits.iter().enumerate() {
                if v > best_v {
                    best_v = v;
                    best_i = i;
                }
            }
            (best_i as u32, None)
        }
        Some((inv_temp, rng)) => {
            let mut max_l = f32::NEG_INFINITY;
            for &l in logits {
                if l > max_l {
                    max_l = l;
                }
            }
            // Any logit more than 25/inv_temp below max_l contributes exp(-25) < 1.4e-11 (< f32 ulp);
            // skipping >99% of the 262K vocabulary avoids 262K CPU exp() calls and a 2 MiB Vec<f64>.
            let cutoff = max_l - 25.0 / inv_temp.max(1e-6);
            let mut active: Vec<(u32, f64)> = Vec::with_capacity(256);
            let mut sum = 0.0f64;
            for (i, &l) in logits.iter().enumerate() {
                if l >= cutoff {
                    let w = (((l - max_l) * inv_temp) as f64).exp();
                    sum += w;
                    active.push((i as u32, w));
                }
            }
            if !sum.is_finite() || sum <= 0.0 || active.is_empty() {
                return sample_draft(logits, None);
            }
            let target = rng.random() * sum;
            let mut acc = 0.0f64;
            let mut chosen = active[active.len() - 1];
            for &(idx, w) in &active {
                acc += w;
                if acc >= target {
                    chosen = (idx, w);
                    break;
                }
            }
            let prob = (chosen.1 / sum) as f32;
            (chosen.0, Some(prob))
        }
    }
}

impl MtpDrafter {
    /// Load an authenticated pinned MTP drafter, verifying every tensor block-by-block against its
    /// fs-verity Merkle tree before uploading to the GPU.
    #[allow(clippy::too_many_arguments)]
    pub fn load_pinned(
        pinned: &Pinned,
        hp: &Hparams,
        shards: &mut [Shard],
        context: usize,
        cap: usize,
        host_kv: bool,
        host_experts: bool,
        draft_max_override: Option<usize>,
    ) -> Result<Self> {
        let drafter = Self::load_with(
            &pinned.header,
            &|name| pinned.tensor(name),
            &|name| pinned.tensor_shape(name).is_ok(),
            hp,
            shards,
            context,
            cap,
            host_kv,
            host_experts,
            draft_max_override,
        )?;
        pinned.check_unchanged()?;
        Ok(drafter)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn load(
        path: &Path,
        hp: &Hparams,
        shards: &mut [Shard],
        context: usize,
        cap: usize,
        host_kv: bool,
        host_experts: bool,
        draft_max_override: Option<usize>,
    ) -> Result<Self> {
        let mut file = File::open(path).map_err(|e| format!("open NemoChonk MTP {}: {e}", path.display()))?;
        let header = straydog_gguf::inspect(&mut file).map_err(|e| format!("inspect NemoChonk MTP: {e}"))?;
        let mmap = unsafe { Mmap::map(&file).map_err(|e| format!("mmap NemoChonk MTP: {e}"))? };
        let by_name: HashMap<&str, &TensorInfo> = header.tensors.iter().map(|t| (t.name.as_str(), t)).collect();
        let get = |name: &str| -> Result<Tensor<'_>> {
            let info = by_name
                .get(name)
                .ok_or_else(|| format!("NemoChonk MTP missing tensor {name}"))?;
            let start = info.offset as usize;
            let end = start + info.bytes as usize;
            let data = mmap
                .get(start..end)
                .ok_or_else(|| format!("NemoChonk MTP tensor {name} out of file bounds"))?;
            Ok(Tensor {
                dims: info.dimensions.iter().map(|&d| d as usize).collect(),
                kind: info.quant_type,
                data,
            })
        };
        Self::load_with(
            &header,
            &get,
            &|name| by_name.contains_key(name),
            hp,
            shards,
            context,
            cap,
            host_kv,
            host_experts,
            draft_max_override,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn load_with<'a>(
        header: &ModelHeader,
        get: &dyn Fn(&str) -> Result<Tensor<'a>>,
        has: &dyn Fn(&str) -> bool,
        hp: &Hparams,
        shards: &mut [Shard],
        context: usize,
        cap: usize,
        host_kv: bool,
        host_experts: bool,
        draft_max_override: Option<usize>,
    ) -> Result<Self> {
        let mtp_layer = mtp_layer_index(header).ok_or("missing NemoChonk MTP layer in GGUF")?;

        let parts = shards.len();
        let w = hp.width;
        let expert_ff = hp
            .layers
            .iter()
            .find_map(|l| match l.ffn {
                FfnKind::Moe { expert_ff } => Some(expert_ff),
                _ => None,
            })
            .ok_or("trunk NemoChonk has no MoE layers")?;
        if expert_ff % parts != 0 || hp.heads % parts != 0 {
            return Err(format!("NemoChonk MTP dims not divisible by {parts} shards"));
        }

        let pfx = format!("blk.{mtp_layer}");
        let eh_t = get(&format!("{pfx}.nextn.eh_proj.weight"))?;
        let (eh_cols, eh_rows) = dims_2d(&eh_t, "nextn.eh_proj.weight")?;
        if eh_cols != 2 * w || eh_rows != w {
            return Err(format!("NemoChonk MTP eh_proj shape [{eh_cols}, {eh_rows}] != [{}, {w}]", 2 * w));
        }

        let mut mtp_shards = Vec::with_capacity(parts);
        for (part, shard) in shards.iter_mut().enumerate() {
            let gpu = &mut shard.gpu;
            let q_share = shard.q_share;
            let q_first = part * q_share;
            let ff_share = expert_ff / parts;
            let ff_first = part * ff_share;

            let enorm = upload_f32_tensor(gpu, &get(&format!("{pfx}.nextn.enorm.weight"))?, "nextn.enorm")?;
            let hnorm = upload_f32_tensor(gpu, &get(&format!("{pfx}.nextn.hnorm.weight"))?, "nextn.hnorm")?;
            let eh_proj_e = upload_dense_cols(gpu, &eh_t, "nextn.eh_proj[e]", 0, w)?;
            let eh_proj_h = upload_dense_cols(gpu, &eh_t, "nextn.eh_proj[h]", w, w)?;
            let shared_head_norm = upload_f32_tensor(gpu, &get(&format!("{pfx}.nextn.shared_head_norm.weight"))?, "nextn.shared_head_norm")?;

            let attn_norm = upload_f32_tensor(gpu, &get(&format!("{pfx}.attn_norm.weight"))?, "attn_norm")?;
            let attn_q = upload_dense_rows(gpu, &get(&format!("{pfx}.attn_q.weight"))?, "attn_q", q_first * hp.head_dim, q_share * hp.head_dim)?;
            let attn_k = upload_dense_whole(gpu, &get(&format!("{pfx}.attn_k.weight"))?, "attn_k")?;
            let attn_v = upload_dense_whole(gpu, &get(&format!("{pfx}.attn_v.weight"))?, "attn_v")?;
            let attn_output = upload_dense_cols(gpu, &get(&format!("{pfx}.attn_output.weight"))?, "attn_output", q_first * hp.head_dim, q_share * hp.head_dim)?;

            let idx_q_norm = upload_f32_tensor(gpu, &get(&format!("{pfx}.indexer.q_norm.weight"))?, "idx_q_norm")?;
            let idx_q_norm_b = upload_f32_tensor(gpu, &get(&format!("{pfx}.indexer.q_norm.bias"))?, "idx_q_norm_b")?;
            let idx_k_norm = upload_f32_tensor(gpu, &get(&format!("{pfx}.indexer.k_norm.weight"))?, "idx_k_norm")?;
            let idx_k_norm_b = upload_f32_tensor(gpu, &get(&format!("{pfx}.indexer.k_norm.bias"))?, "idx_k_norm_b")?;
            let idx_attn_q_b = upload_dense_whole(gpu, &get(&format!("{pfx}.indexer.attn_q_b.weight"))?, "idx_attn_q_b")?;
            let idx_attn_k = upload_dense_whole(gpu, &get(&format!("{pfx}.indexer.attn_k.weight"))?, "idx_attn_k")?;
            let idx_proj = upload_dense_whole(gpu, &get(&format!("{pfx}.indexer.proj.weight"))?, "idx_proj")?;

            let ffn_norm = upload_f32_tensor(gpu, &get(&format!("{pfx}.ffn_norm.weight"))?, "ffn_norm")?;
            let pre_name = format!("{pfx}.ffn_pre_exp_norm.weight");
            let ffn_pre_exp_norm = if has(&pre_name) {
                Some(upload_f32_tensor(gpu, &get(&pre_name)?, "ffn_pre_exp_norm")?)
            } else {
                None
            };
            let gate_inp_t = get(&format!("{pfx}.ffn_gate_inp.weight"))?;
            let ffn_gate_inp = if parts == 2 && hp.experts % 2 == 0 && gate_inp_t.kind == 0 && !hp.router_bias_on_logits {
                let share = hp.experts / 2;
                upload_dense_rows(gpu, &gate_inp_t, "ffn_gate_inp", part * share, share)?
            } else {
                upload_dense_whole(gpu, &gate_inp_t, "ffn_gate_inp")?
            };
            let exp_probs_b = upload_f32_tensor(gpu, &get(&format!("{pfx}.exp_probs_b.bias"))?, "exp_probs_b")?;
            let ffn_latent_down = upload_dense_whole(gpu, &get(&format!("{pfx}.ffn_latent_down.weight"))?, "ffn_latent_down")?;
            let ffn_routed_norm = upload_f32_tensor(gpu, &get(&format!("{pfx}.ffn_routed_norm.weight"))?, "ffn_routed_norm")?;
            let ffn_latent_up = upload_dense_whole(gpu, &get(&format!("{pfx}.ffn_latent_up.weight"))?, "ffn_latent_up")?;
            let ffn_up_shexp = upload_dense_rows(gpu, &get(&format!("{pfx}.ffn_up_shexp.weight"))?, "ffn_up_shexp", ff_first, ff_share)?;
            let ffn_down_shexp = upload_dense_cols(gpu, &get(&format!("{pfx}.ffn_down_shexp.weight"))?, "ffn_down_shexp", ff_first, ff_share)?;

            let up_exps_t = get(&format!("{pfx}.ffn_up_exps.weight"))?;
            let dn_exps_t = get(&format!("{pfx}.ffn_down_exps.weight"))?;
            let (_expert_slab, expert_table, expert_ptrs, expert_kinds, expert_offsets, expert_slot_bytes) =
                pack_mtp_experts(gpu, &up_exps_t, &dn_exps_t, hp, part, parts, expert_ff, host_experts)?;

            let kv_bytes = (context * hp.head_dim * 2) as u64;
            let idx_bytes = (context * hp.index_dim * 2) as u64;
            let mqa = MqaState {
                k_cache: KvStorage::alloc(gpu, gpu.ordinal, kv_bytes, host_kv)?,
                v_cache: KvStorage::alloc(gpu, gpu.ordinal, kv_bytes, host_kv)?,
                // Keep compact BF16 indexer keys in VRAM even when host_kv is enabled!
                idx_k_cache: KvStorage::alloc(gpu, gpu.ordinal, idx_bytes, false)?,
            };

            let pending_h = floats(gpu, w)?;
            let pending_h_buf = floats(gpu, DECODE_ROWS * w)?;
            let q4_head = if cfg!(feature = "hip") {
                if let Some(head) = shard.output.as_ref() {
                    if head.kind == 8 && head.rows % 16 == 0 && head.cols % 64 == 0 {
                        let q4_bytes = (head.rows / 16) * (head.cols / 64) * 576;
                        let (used, budget) = gpu.memory().unwrap_or((0, 0));
                        if budget.saturating_sub(used) >= q4_bytes + (48 << 20) {
                            match gpu.buffer(q4_bytes) {
                                Ok(buf) => {
                                    if gpu.nemo_q8_soa_to_q4_soa(&head.buffer, &buf, head.rows, head.cols).is_ok() {
                                        Some(buf)
                                    } else {
                                        None
                                    }
                                }
                                Err(_) => None,
                            }
                        } else {
                            None
                        }
                    } else {
                        None
                    }
                } else {
                    None
                }
            } else {
                None
            };
            let cap_n = cap.min(MTP_MAX_CHUNK).max(DECODE_ROWS);
            mtp_shards.push(MtpShard {
                enorm,
                hnorm,
                eh_proj_e,
                eh_proj_h,
                shared_head_norm,
                attn_norm,
                attn_q,
                attn_k,
                attn_v,
                attn_output,
                idx_q_norm,
                idx_q_norm_b,
                idx_k_norm,
                idx_k_norm_b,
                idx_attn_q_b,
                idx_attn_k,
                idx_proj,
                ffn_norm,
                ffn_pre_exp_norm,
                ffn_gate_inp,
                exp_probs_b,
                ffn_latent_down,
                ffn_routed_norm,
                ffn_latent_up,
                ffn_up_shexp,
                ffn_down_shexp,
                expert_kinds,
                expert_offsets,
                expert_slot_bytes,
                _expert_slab,
                expert_table,
                expert_ptrs,
                mqa,
                pending_h,
                slot_mqa: Vec::new(),
                slot_pending_h: Vec::new(),
                combined_mqa: None,
                pending_h_buf,
                slot_pending_h_buf: Vec::new(),
                q4_head,
                e_in: floats(gpu, cap_n * w)?,
                h_in: floats(gpu, cap_n * w)?,
                e_norm: floats(gpu, cap_n * w)?,
                h_norm: floats(gpu, cap_n * w)?,
                x: floats(gpu, cap_n * w)?,
                residual: floats(gpu, cap_n * w)?,
                tmp: floats(gpu, cap_n * w)?,
                h_out: floats(gpu, cap_n * w)?,
                positions: floats(gpu, cap_n)?,
                visible: floats(gpu, cap_n)?,
            });
        }

        let max_drafts = draft_max_override
            .map(|n| n.clamp(1, DECODE_ROWS - 1))
            .unwrap_or_else(configured_max_drafts);
        Ok(MtpDrafter {
            max_drafts,
            host_kv,
            host_experts,
            shards: mtp_shards,
            mtp_pos: 0,
            has_pending_h: false,
            drafted_anchor: None,
            last_draft_logits: Vec::new(),
            pending_ingest_base: 0,
            pending_ingest_tokens: Vec::new(),
            scratch_logits: vec![0.0f32; hp.vocabulary],
            cap_n: cap.min(MTP_MAX_CHUNK).max(DECODE_ROWS),
            draft_dense_warm: [false; DECODE_ROWS + 1],
            draft_sparse_warm: [false; DECODE_ROWS + 1],
            draft_sparse_bucket: [None; DECODE_ROWS + 1],
            ingest_dense_warm: [false; DECODE_ROWS + 1],
            ingest_sparse_warm: [false; DECODE_ROWS + 1],
            ingest_sparse_bucket: [None; DECODE_ROWS + 1],
            slots: Vec::new(),
            active_slot: 0,
            combined_single: false,
            combined_draft_dense_warm: [false; DECODE_ROWS + 1],
            combined_draft_sparse_warm: [false; DECODE_ROWS + 1],
            combined_draft_sparse_bucket: [None; DECODE_ROWS + 1],
            combined_ingest_dense_warm: [false; DECODE_ROWS + 1],
            combined_ingest_sparse_warm: [false; DECODE_ROWS + 1],
            combined_ingest_sparse_bucket: [None; DECODE_ROWS + 1],
        })
    }

    /// Per-GPU VRAM bytes needed by one additional full MTP S1 slot.
    pub fn one_slot_vram_bytes(&self) -> u64 {
        let Some(ms0) = self.shards.first() else {
            return 0;
        };
        let kv = if self.host_kv {
            ms0.mqa.idx_k_cache.bytes()
        } else {
            ms0.mqa.k_cache.bytes() + ms0.mqa.v_cache.bytes() + ms0.mqa.idx_k_cache.bytes()
        };
        kv.saturating_add(ms0.pending_h.bytes)
            .saturating_add(ms0.pending_h_buf.bytes)
    }

    /// Per-GPU VRAM bytes needed by one additional `FixedSplit` MTP S1 slot (`pending_h` + `pending_h_buf`).
    pub fn fixed_split_extra_vram_bytes(&self) -> u64 {
        self.shards
            .first()
            .map_or(0, |ms0| ms0.pending_h.bytes.saturating_add(ms0.pending_h_buf.bytes))
    }

    /// Configure `total_slots` S1 slots for the MTP drafter (`IndependentFull` or `FixedSplit`).
    /// Rolls back newly allocated buffers on error so `Single` remains untouched.
    pub fn configure_slots(
        &mut self,
        shards: &mut [Shard],
        hp: &Hparams,
        total_slots: usize,
        layout: SlotLayout,
        slot_rows: usize,
    ) -> Result<()> {
        if total_slots <= 1 || layout == SlotLayout::Single {
            return Ok(());
        }
        let kv_row_b = (hp.head_dim * 2) as u64;
        let ik_row_b = (hp.index_dim * 2) as u64;
        let mut newly_alloc: Vec<Vec<Buffer>> = vec![Vec::new(); shards.len()];
        let mut built_mqa: Vec<Vec<MqaState>> = Vec::with_capacity(shards.len());
        let mut built_ph: Vec<Vec<Buffer>> = Vec::with_capacity(shards.len());
        let mut built_ph_buf: Vec<Vec<Buffer>> = Vec::with_capacity(shards.len());
        let mut built_combined: Vec<Option<MqaState>> = Vec::with_capacity(shards.len());

        let build_res: Result<()> = (|| {
            for ((shard, ms), tracked) in shards.iter_mut().zip(&self.shards).zip(&mut newly_alloc) {
                let mut per_mqa = Vec::with_capacity(total_slots);
                let mut per_ph = Vec::with_capacity(total_slots);
                let mut per_ph_buf = Vec::with_capacity(total_slots);
                per_ph.push(ms.pending_h);
                per_ph_buf.push(ms.pending_h_buf);
                for _ in 1..total_slots {
                    let ph = shard.gpu.buffer(ms.pending_h.bytes)?;
                    tracked.push(ph);
                    per_ph.push(ph);
                    let ph_buf = shard.gpu.buffer(ms.pending_h_buf.bytes)?;
                    tracked.push(ph_buf);
                    per_ph_buf.push(ph_buf);
                }
                match layout {
                    SlotLayout::IndependentFull => {
                        per_mqa.push(ms.mqa);
                        for _ in 1..total_slots {
                            let ord = shard.gpu.ordinal;
                            let k = KvStorage::alloc(&mut shard.gpu, ord, ms.mqa.k_cache.bytes(), self.host_kv)?;
                            tracked.push(k.buffer());
                            let v = KvStorage::alloc(&mut shard.gpu, ord, ms.mqa.v_cache.bytes(), self.host_kv)?;
                            tracked.push(v.buffer());
                            let ik = KvStorage::alloc(&mut shard.gpu, ord, ms.mqa.idx_k_cache.bytes(), false)?;
                            tracked.push(ik.buffer());
                            per_mqa.push(MqaState { k_cache: k, v_cache: v, idx_k_cache: ik });
                        }
                        built_combined.push(None);
                    }
                    SlotLayout::FixedSplit => {
                        let base = ms.mqa;
                        let kv_slice = (slot_rows as u64) * kv_row_b;
                        let ik_slice = (slot_rows as u64) * ik_row_b;
                        for s in 0..total_slots {
                            per_mqa.push(MqaState {
                                k_cache: base.k_cache.slice((s as u64) * kv_slice, kv_slice),
                                v_cache: base.v_cache.slice((s as u64) * kv_slice, kv_slice),
                                idx_k_cache: base.idx_k_cache.slice((s as u64) * ik_slice, ik_slice),
                            });
                        }
                        built_combined.push(Some(base));
                    }
                    _ => return Err(format!("unsupported NemoChonk MTP slot layout {:?}", layout)),
                }
                built_mqa.push(per_mqa);
                built_ph.push(per_ph);
                built_ph_buf.push(per_ph_buf);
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

        for (((ms, mqas), (phs, ph_bufs)), comb) in self
            .shards
            .iter_mut()
            .zip(built_mqa)
            .zip(built_ph.into_iter().zip(built_ph_buf))
            .zip(built_combined)
        {
            ms.mqa = mqas[0];
            ms.pending_h = phs[0];
            ms.pending_h_buf = ph_bufs[0];
            ms.slot_mqa = mqas;
            ms.slot_pending_h = phs;
            ms.slot_pending_h_buf = ph_bufs;
            ms.combined_mqa = comb;
        }
        self.slots = vec![MtpSlotState::default(); total_slots];
        self.active_slot = 0;
        self.combined_single = false;
        self.save_active_slot();
        Ok(())
    }

    fn save_active_slot(&mut self) {
        if let Some(st) = self.slots.get_mut(self.active_slot) {
            st.mtp_pos = self.mtp_pos;
            st.has_pending_h = self.has_pending_h;
            st.drafted_anchor = self.drafted_anchor;
            st.last_draft_logits = self.last_draft_logits.clone();
            st.pending_ingest_base = self.pending_ingest_base;
            st.pending_ingest_tokens = self.pending_ingest_tokens.clone();
            st.draft_dense_warm = self.draft_dense_warm;
            st.draft_sparse_warm = self.draft_sparse_warm;
            st.draft_sparse_bucket = self.draft_sparse_bucket;
            st.ingest_dense_warm = self.ingest_dense_warm;
            st.ingest_sparse_warm = self.ingest_sparse_warm;
            st.ingest_sparse_bucket = self.ingest_sparse_bucket;
        }
    }

    fn load_active_slot(&mut self) {
        if let Some(st) = self.slots.get(self.active_slot) {
            self.mtp_pos = st.mtp_pos;
            self.has_pending_h = st.has_pending_h;
            self.drafted_anchor = st.drafted_anchor;
            self.last_draft_logits = st.last_draft_logits.clone();
            self.pending_ingest_base = st.pending_ingest_base;
            self.pending_ingest_tokens = st.pending_ingest_tokens.clone();
            self.draft_dense_warm = st.draft_dense_warm;
            self.draft_sparse_warm = st.draft_sparse_warm;
            self.draft_sparse_bucket = st.draft_sparse_bucket;
            self.ingest_dense_warm = st.ingest_dense_warm;
            self.ingest_sparse_warm = st.ingest_sparse_warm;
            self.ingest_sparse_bucket = st.ingest_sparse_bucket;
        }
        for ms in &mut self.shards {
            if let Some(&mqa) = ms.slot_mqa.get(self.active_slot) {
                ms.mqa = mqa;
            }
            if let Some(&ph) = ms.slot_pending_h.get(self.active_slot) {
                ms.pending_h = ph;
            }
            if let Some(&ph_buf) = ms.slot_pending_h_buf.get(self.active_slot) {
                ms.pending_h_buf = ph_buf;
            }
        }
    }

    /// Switch active MTP S1 slot in O(1) (each slot owns its own `pending_h_buf`, so deferred
    /// `pending_ingest` stays intact across switches without flushing).
    pub fn select_slot(&mut self, slot: usize) {
        if self.slots.is_empty() || slot == self.active_slot {
            return;
        }
        debug_assert!(slot < self.slots.len());
        self.save_active_slot();
        self.active_slot = slot;
        self.load_active_slot();
    }

    /// Reset only `slot`'s MTP state and KV range without disturbing any other slot.
    pub fn reset_slot(&mut self, shards: &mut [Shard], slot: usize) {
        if self.slots.is_empty() || slot == self.active_slot {
            self.reset(shards);
            self.save_active_slot();
            return;
        }
        if let Some(st) = self.slots.get_mut(slot) {
            st.mtp_pos = 0;
            st.has_pending_h = false;
            st.drafted_anchor = None;
            st.last_draft_logits.clear();
            st.pending_ingest_tokens.clear();
        }
        for (shard, ms) in shards.iter_mut().zip(&self.shards) {
            if let Some(mqa) = ms.slot_mqa.get(slot) {
                let _ = mqa.k_cache.zero(&mut shard.gpu);
                let _ = mqa.v_cache.zero(&mut shard.gpu);
                let _ = mqa.idx_k_cache.zero(&mut shard.gpu);
            }
        }
    }

    /// Toggle combined-single mode for `FixedSplit` MTP KV (swaps between full `combined_mqa` and
    /// slot 0's sliced `mqa`, resets all slots, and uses dedicated Graph keys/buckets).
    pub fn set_combined_single(&mut self, shards: &mut [Shard], combined: bool) {
        if self.slots.is_empty() || self.combined_single == combined {
            return;
        }
        if self.active_slot != 0 {
            self.select_slot(0);
        }
        for s in 0..self.slots.len() {
            self.reset_slot(shards, s);
        }
        for ms in &mut self.shards {
            if combined {
                if let Some(cmqa) = ms.combined_mqa {
                    ms.mqa = cmqa;
                }
            } else if let Some(&s0) = ms.slot_mqa.first() {
                ms.mqa = s0;
            }
        }
        self.combined_single = combined;
    }

    fn graph_slot_tag(&self) -> u64 {
        if self.combined_single {
            COMBINED_GRAPH_TAG
        } else {
            self.active_slot as u64
        }
    }

    pub fn reset(&mut self, shards: &mut [Shard]) {
        self.mtp_pos = 0;
        self.has_pending_h = false;
        self.drafted_anchor = None;
        self.last_draft_logits.clear();
        self.pending_ingest_tokens.clear();
        for (shard, ms) in shards.iter_mut().zip(&self.shards) {
            let _ = ms.mqa.k_cache.zero(&mut shard.gpu);
            let _ = ms.mqa.v_cache.zero(&mut shard.gpu);
            let _ = ms.mqa.idx_k_cache.zero(&mut shard.gpu);
        }
    }

    pub fn drafted_anchor_matches(&self, pos: usize, tok: u32) -> bool {
        self.drafted_anchor == Some((pos, tok))
    }

    pub fn has_pending_ingest(&self) -> bool {
        !self.pending_ingest_tokens.is_empty()
    }

    pub fn pending_ingest_tokens_clone(&self) -> Vec<u32> {
        self.pending_ingest_tokens.clone()
    }

    #[allow(clippy::too_many_arguments)]
    pub fn flush_pending_ingest(
        &mut self,
        shards: &mut [Shard],
        linked: bool,
        part_linked: bool,
        hp: &Hparams,
        context: usize,
        pending_embds: &[f32],
        half: bool,
    ) -> Result<()> {
        let count = self.pending_ingest_tokens.len();
        if count == 0 {
            return Ok(());
        }
        let base = self.pending_ingest_base;
        let row_bytes_w = (hp.width * 4) as u64;
        for (shard, ms) in shards.iter_mut().zip(&self.shards) {
            shard.gpu.write_buffer(&ms.e_in, 0, pending_embds)?;
            shard.gpu.copy(ms.pending_h_buf.base(), ms.h_in.base(), count as u64 * row_bytes_w)?;
        }
        self.pending_ingest_tokens.clear();
        self.step_layer_graphed(shards, linked, part_linked, hp, context, base, count, half)
    }

    pub fn snapshot(&self, shards: &mut [Shard], hp: &Hparams) -> Result<MtpSnapshot> {
        let s0 = &mut shards[0];
        let ms0 = &self.shards[0];
        let mut pending_h = vec![0u8; hp.width * 4];
        if self.has_pending_h {
            s0.gpu.read_buffer(&ms0.pending_h, 0, &mut pending_h)?;
        }
        let kv_bytes = self.mtp_pos * hp.head_dim * 2;
        let ik_bytes = self.mtp_pos * hp.index_dim * 2;
        let k_bytes = ms0.mqa.k_cache.read_prefix(&mut s0.gpu, kv_bytes)?;
        let v_bytes = ms0.mqa.v_cache.read_prefix(&mut s0.gpu, kv_bytes)?;
        let idx_k_bytes = ms0.mqa.idx_k_cache.read_prefix(&mut s0.gpu, ik_bytes)?;
        Ok(MtpSnapshot {
            mtp_pos: self.mtp_pos,
            has_pending_h: self.has_pending_h,
            pending_h,
            k_bytes,
            v_bytes,
            idx_k_bytes,
        })
    }

    pub fn restore(&mut self, shards: &mut [Shard], snap: &MtpSnapshot) -> Result<()> {
        self.mtp_pos = snap.mtp_pos;
        self.has_pending_h = snap.has_pending_h;
        self.drafted_anchor = None;
        self.last_draft_logits.clear();
        self.pending_ingest_tokens.clear();
        for (shard, ms) in shards.iter_mut().zip(&self.shards) {
            if snap.has_pending_h && !snap.pending_h.is_empty() {
                shard.gpu.write_buffer(&ms.pending_h, 0, &snap.pending_h)?;
            }
            ms.mqa.k_cache.write_prefix(&mut shard.gpu, &snap.k_bytes)?;
            ms.mqa.v_cache.write_prefix(&mut shard.gpu, &snap.v_bytes)?;
            ms.mqa.idx_k_cache.write_prefix(&mut shard.gpu, &snap.idx_k_bytes)?;
        }
        Ok(())
    }

    /// Stage `positions` and `visible` onto every shard before calling [`step_layer_staged`].
    fn stage_positions(&self, shards: &mut [Shard], pos0: usize, n: usize) -> Result<()> {
        let positions: Vec<i32> = (0..n).map(|i| (pos0 + i) as i32).collect();
        let visible: Vec<i32> = (0..n).map(|i| (pos0 + i + 1) as i32).collect();
        for (shard, ms) in shards.iter_mut().zip(&self.shards) {
            shard.gpu.write_buffer(&ms.positions, 0, &positions)?;
            shard.gpu.write_buffer(&ms.visible, 0, &visible)?;
        }
        Ok(())
    }

    /// Run layer 40 (`build_mtp`) on `ms.e_in[0..n]` and `ms.h_in[0..n]` at MTP positions `pos0..pos0 + n`.
    /// Writes post-`shared_head_norm` hidden states into `ms.h_out[0..n]` on every shard.
    #[allow(clippy::too_many_arguments)]
    fn step_layer(
        &mut self,
        shards: &mut [Shard],
        linked: bool,
        part_linked: bool,
        hp: &Hparams,
        context: usize,
        pos0: usize,
        n: usize,
        half: bool,
    ) -> Result<()> {
        if n == 0 {
            return Ok(());
        }
        self.stage_positions(shards, pos0, n)?;
        self.step_layer_staged(shards, linked, part_linked, hp, context, pos0 + n, pos0 + n, n, half)
    }

    /// Graph-capturable core of layer 40 (`build_mtp`) assuming `positions`/`visible`/`e_in`/`h_in`
    /// are already staged on every shard.
    #[allow(clippy::too_many_arguments)]
    fn step_layer_staged(
        &mut self,
        shards: &mut [Shard],
        linked: bool,
        part_linked: bool,
        hp: &Hparams,
        context: usize,
        n_kv: usize,
        idx_groups: usize,
        n: usize,
        half: bool,
    ) -> Result<()> {
        let w = hp.width as u64;
        let multi = shards.len() > 1;
        let link_cap = DECODE_ROWS * (hp.width + hp.latent_size);
        let use_indexer = n_kv > hp.index_top_k;
        let attn_scale = 1.0f32 / (hp.head_dim as f32).sqrt();
        let idx_scale = 1.0f32 / ((hp.index_heads * hp.index_dim) as f32).sqrt();
        let use_part = multi && part_linked && n <= DECODE_ROWS;

        // 1. e = RMSNorm(e_in) * enorm; h = RMSNorm(h_in) * hnorm; x = eh_proj_e*e + eh_proj_h*h
        //    attn_in = RMSNorm(x) * attn_norm; shortcut = RMSNorm(x) * ffn_pre_exp_norm (before attention!)
        //    + MQA + Lightning Indexer.
        for (shard, ms) in shards.iter_mut().zip(&self.shards) {
            shard.gpu.rms_norm(ms.e_in.base(), &ms.enorm, n as u64, w, hp.rms_eps, ms.e_norm.base())?;
            shard.gpu.rms_norm(ms.h_in.base(), &ms.hnorm, n as u64, w, hp.rms_eps, ms.h_norm.base())?;
            linear_opt(&mut shard.gpu, &ms.eh_proj_e, ms.e_norm.base(), w, n as u64, ms.x.base(), w, &shard.work.scratch, half)?;
            linear_opt(&mut shard.gpu, &ms.eh_proj_h, ms.h_norm.base(), w, n as u64, ms.tmp.base(), w, &shard.work.scratch, half)?;
            shard.gpu.add(ms.tmp.base(), n as u64 * w, ms.x.base())?;

            shard.gpu.rms_norm(ms.x.base(), &ms.attn_norm, n as u64, w, hp.rms_eps, shard.work.attn_in.base())?;
            if let Some(pre) = &ms.ffn_pre_exp_norm {
                shard.gpu.rms_norm(ms.x.base(), pre, n as u64, w, hp.rms_eps, shard.work.shortcut.base())?;
            }

            // MQA Q, K, V + Indexer K (batched by kind across decode/verify rows to save launches).
            if n <= DECODE_ROWS {
                let items = [
                    as_linear(&ms.attn_q, shard.work.attn_in.base(), shard.work.mqa_q.base()),
                    as_linear(&ms.attn_k, shard.work.attn_in.base(), shard.work.mqa_k.base()),
                    as_linear(&ms.attn_v, shard.work.attn_in.base(), shard.work.mqa_v.base()),
                    as_linear(&ms.idx_attn_k, shard.work.attn_in.base(), shard.work.idx_k.base()),
                ];
                linears_by_kind(&mut shard.gpu, &items, n as u64, w, 0, &shard.work.scratch)?;
            } else {
                linear_opt(&mut shard.gpu, &ms.attn_q, shard.work.attn_in.base(), w, n as u64, shard.work.mqa_q.base(), ms.attn_q.rows, &shard.work.scratch, half)?;
                linear_opt(&mut shard.gpu, &ms.attn_k, shard.work.attn_in.base(), w, n as u64, shard.work.mqa_k.base(), ms.attn_k.rows, &shard.work.scratch, half)?;
                linear_opt(&mut shard.gpu, &ms.attn_v, shard.work.attn_in.base(), w, n as u64, shard.work.mqa_v.base(), ms.attn_v.rows, &shard.work.scratch, half)?;
                linear_opt(&mut shard.gpu, &ms.idx_attn_k, shard.work.attn_in.base(), w, n as u64, shard.work.idx_k.base(), ms.idx_attn_k.rows, &shard.work.scratch, half)?;
            }
            shard.gpu.nemo_layernorm(
                shard.work.idx_k.base(),
                Some(ms.idx_k_norm.base()),
                Some(ms.idx_k_norm_b.base()),
                n as u64,
                hp.index_dim as u64,
                hp.norm_eps,
                shard.work.idx_k.base(),
            )?;

            shard.gpu.nemo_kv_append(
                shard.work.mqa_k.base(),
                shard.work.mqa_v.base(),
                Some(shard.work.idx_k.base()),
                ms.positions.base(),
                n as u64,
                hp.head_dim as u64,
                hp.index_dim as u64,
                ms.mqa.k_cache.base(),
                ms.mqa.v_cache.base(),
                Some(ms.mqa.idx_k_cache.base()),
                context as u64,
            )?;

            let selected = if use_indexer {
                shard.gpu.nemo_layernorm(
                    shard.work.attn_in.base(),
                    Some(ms.idx_q_norm.base()),
                    Some(ms.idx_q_norm_b.base()),
                    n as u64,
                    w,
                    hp.norm_eps,
                    shard.work.idx_q_in.base(),
                )?;
                linear_opt(&mut shard.gpu, &ms.idx_attn_q_b, shard.work.idx_q_in.base(), w, n as u64, shard.work.idx_q.base(), ms.idx_attn_q_b.rows, &shard.work.scratch, half)?;
                linear_opt(&mut shard.gpu, &ms.idx_proj, shard.work.attn_in.base(), w, n as u64, shard.work.idx_w.base(), ms.idx_proj.rows, &shard.work.scratch, half)?;
                let tagged_ik = (ms.mqa.idx_k_cache.base() as usize | 1) as P;
                let step_rows = shard.idx_score_rows;
                for r0 in (0..n).step_by(step_rows) {
                    let rc = (n - r0).min(step_rows);
                    shard.gpu.index_select(
                        shard.work.idx_q.at(r0 * hp.index_heads * hp.index_dim),
                        tagged_ik,
                        shard.work.idx_w.at(r0 * hp.index_heads),
                        ms.visible.at(r0),
                        rc as u64,
                        idx_groups as u64,
                        hp.index_heads as u64,
                        hp.index_dim as u64,
                        idx_scale,
                        (0, &ms.positions, &shard.work.idx_dummy),
                        shard.work.idx_scores.base(),
                        hp.index_top_k as u64,
                        shard.work.idx_selected.at(r0 * hp.index_top_k),
                        None,
                    )?;
                }
                Some((shard.work.idx_selected.base() as P, hp.index_top_k as u64))
            } else {
                None
            };

            let scratch = (n <= DECODE_ROWS).then_some(&shard.work.mqa_scratch);
            shard.gpu.nemo_mqa_attention(
                shard.work.mqa_q.base(),
                ms.mqa.k_cache.base(),
                ms.mqa.v_cache.base(),
                context as u64,
                ms.positions.base(),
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
                    &ms.attn_output.buffer,
                    ms.attn_output.kind,
                    ms.attn_output.rows,
                    ms.attn_output.cols,
                    shard.work.mqa_out.base(),
                    n as u64,
                    shard.work.sub_part.base(),
                )?;
            } else {
                let dst = if multi { shard.work.sub_part.base() } else { shard.work.sub_out.base() };
                linear_opt(&mut shard.gpu, &ms.attn_output, shard.work.mqa_out.base(), ms.attn_output.cols, n as u64, dst, w, &shard.work.scratch, half)?;
            }
        }

        if use_part {
            for shard in shards.iter_mut() {
                shard.gpu.part_receive(0, shard.work.sub_part.base(), n as u64 * w, shard.work.sub_out.base())?;
            }
        } else if multi {
            sum_shards(shards, linked, link_cap, n, hp.width, half, |s| (s.work.sub_part.base() as P, s.work.sub_out.base()))?;
        }

        // 2. residual = x + sub_out; ffn_in = RMSNorm(residual) * ffn_norm;
        //    shared expert + router + latent_down.
        let ar_elems = n * (hp.width + hp.latent_size);
        let combined_ar = multi && !use_part && n <= DECODE_ROWS && linked && ar_elems <= link_cap;
        let sharded_router = shards.len() == 2 && self.shards[0].ffn_gate_inp.rows < hp.experts as u64;
        for (shard, ms) in shards.iter_mut().zip(&self.shards) {
            shard.gpu.copy(ms.x.base(), ms.residual.base(), n as u64 * w * 4)?;
            shard.gpu.add(shard.work.sub_out.base(), n as u64 * w, ms.residual.base())?;

            shard.gpu.rms_norm(ms.residual.base(), &ms.ffn_norm, n as u64, w, hp.rms_eps, shard.work.ffn_in.base())?;
            if ms.ffn_pre_exp_norm.is_none() {
                shard.gpu.copy(shard.work.ffn_in.base(), shard.work.shortcut.base(), n as u64 * w * 4)?;
            }
        }
        let mut deferred_route_part: Option<u64> = None;
        if sharded_router {
            let share = self.shards[0].ffn_gate_inp.rows;
            if use_part {
                for (shard, ms) in shards.iter_mut().zip(&self.shards) {
                    shard.gpu.nemo_router_shard_send(
                        2,
                        &ms.ffn_gate_inp.buffer,
                        share,
                        w,
                        shard.work.shortcut.base(),
                        n as u64,
                        shard.work.router_logits.base(),
                    )?;
                    linear_opt(&mut shard.gpu, &ms.ffn_latent_down, shard.work.shortcut.base(), w, n as u64, shard.work.latent.base(), hp.latent_size as u64, &shard.work.scratch, half)?;
                }
                deferred_route_part = Some(share);
            } else {
                for (idx, (shard, ms)) in shards.iter_mut().zip(&self.shards).enumerate() {
                    linear_opt(
                        &mut shard.gpu,
                        &ms.ffn_gate_inp,
                        shard.work.shortcut.base(),
                        w,
                        n as u64,
                        shard.work.moe_ar_part.at(idx * share as usize),
                        hp.experts as u64,
                        &shard.work.scratch,
                        half,
                    )?;
                    linear_opt(&mut shard.gpu, &ms.ffn_latent_down, shard.work.shortcut.base(), w, n as u64, shard.work.latent.base(), hp.latent_size as u64, &shard.work.scratch, half)?;
                }
                let devs: Vec<&Backend> = shards.iter().map(|s| &s.gpu).collect();
                let outs: Vec<*mut c_void> = shards.iter().map(|s| s.work.router_logits.base()).collect();
                let parts_p: Vec<P> = shards.iter().map(|s| s.work.moe_ar_part.base() as P).collect();
                crate::ops::gather_owned(&devs, &outs, &parts_p, &[0, share], n as u64, share, hp.experts as u64)?;
                for (shard, ms) in shards.iter_mut().zip(&self.shards) {
                    shard.gpu.route(
                        shard.work.router_logits.base(),
                        Some(ms.exp_probs_b.base()),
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
            for (shard, ms) in shards.iter_mut().zip(&self.shards) {
                // Router + latent_down on shortcut
                if hp.router_bias_on_logits {
                    linear_opt(&mut shard.gpu, &ms.ffn_gate_inp, shard.work.shortcut.base(), w, n as u64, shard.work.router_logits.base(), hp.experts as u64, &shard.work.scratch, half)?;
                    for r in 0..n {
                        shard.gpu.add(ms.exp_probs_b.base(), hp.experts as u64, shard.work.router_logits.at(r * hp.experts))?;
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
                } else {
                    shard.gpu.linear_route(
                        &ms.ffn_gate_inp.buffer,
                        ms.ffn_gate_inp.kind,
                        hp.experts as u64,
                        w,
                        shard.work.shortcut.base(),
                        n as u64,
                        shard.work.router_logits.base(),
                        Some(ms.exp_probs_b.base()),
                        hp.experts_used as u64,
                        1,
                        hp.route_normalize,
                        hp.route_scale,
                        shard.work.route_ids.base(),
                        shard.work.route_weights.base(),
                        &shard.work.scratch,
                    )?;
                }
                linear_opt(&mut shard.gpu, &ms.ffn_latent_down, shard.work.shortcut.base(), w, n as u64, shard.work.latent.base(), hp.latent_size as u64, &shard.work.scratch, half)?;
            }
        }
        for (shard, ms) in shards.iter_mut().zip(&self.shards) {
            // Shared expert on ffn_in (overlaps behind Channel 2 router transfer!)
            super::engine::linear_opt_relu2(&mut shard.gpu, &ms.ffn_up_shexp, shard.work.ffn_in.base(), w, n as u64, shard.work.ffn_hidden.base(), ms.ffn_up_shexp.rows, hp.relu_clamp, &shard.work.scratch, half)?;
            if use_part {
                shard.gpu.linear_send(
                    0,
                    &ms.ffn_down_shexp.buffer,
                    ms.ffn_down_shexp.kind,
                    ms.ffn_down_shexp.rows,
                    ms.ffn_down_shexp.cols,
                    shard.work.ffn_hidden.base(),
                    n as u64,
                    shard.work.shared_out.base(),
                )?;
            } else {
                let shared_dst = if combined_ar { shard.work.moe_ar_part.base() } else { shard.work.shared_out.base() };
                linear_opt(&mut shard.gpu, &ms.ffn_down_shexp, shard.work.ffn_hidden.base(), ms.ffn_down_shexp.cols, n as u64, shared_dst, w, &shard.work.scratch, half)?;
            }
        }
        if let Some(share) = deferred_route_part.take() {
            for (idx, (shard, ms)) in shards.iter_mut().zip(&self.shards).enumerate() {
                shard.gpu.nemo_route_part(
                    2,
                    idx as u32,
                    shard.work.router_logits.base(),
                    Some(ms.exp_probs_b.base()),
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

        // 3. Routed experts in 768-dim latent space.
        if use_part {
            for (shard, ms) in shards.iter_mut().zip(&self.shards) {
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
                    Some((ms.expert_table.base(), hp.experts as u64, shard.work.route_ids.base())),
                    ms.expert_slot_bytes,
                    ms.expert_offsets,
                    ms.expert_kinds,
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
            for (shard, ms) in shards.iter_mut().zip(&self.shards) {
                shard.gpu.nemo_rms_norm_part(
                    1,
                    shard.work.routed_part.base(),
                    &ms.ffn_routed_norm,
                    n as u64,
                    hp.latent_size as u64,
                    hp.rms_eps,
                    shard.work.routed_normed.base(),
                )?;
                linear_opt(&mut shard.gpu, &ms.ffn_latent_up, shard.work.routed_normed.base(), hp.latent_size as u64, n as u64, shard.work.routed_up.base(), w, &shard.work.scratch, half)?;
                shard.gpu.part_receive(0, shard.work.shared_out.base(), n as u64 * w, shard.work.sub_out.base())?;
                shard.gpu.add(shard.work.routed_up.base(), n as u64 * w, shard.work.sub_out.base())?;
                shard.gpu.add(shard.work.sub_out.base(), n as u64 * w, ms.residual.base())?;
                shard.gpu.rms_norm(ms.residual.base(), &ms.shared_head_norm, n as u64, w, hp.rms_eps, ms.h_out.base())?;
            }
            return Ok(());
        }
        if n <= DECODE_ROWS {
            for (shard, ms) in shards.iter_mut().zip(&self.shards) {
                let dst = if combined_ar {
                    shard.work.moe_ar_part.at(n * hp.width)
                } else if multi {
                    shard.work.routed_part.base()
                } else {
                    shard.work.routed_sum.base()
                };
                shard.gpu.nemo_experts_2role(
                    None,
                    Some((ms.expert_table.base(), hp.experts as u64, shard.work.route_ids.base())),
                    ms.expert_slot_bytes,
                    ms.expert_offsets,
                    ms.expert_kinds,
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
        } else {
            // Zero-host-roundtrip GPU-grouped MoE (Block=512 WMMA + deterministic slot-order reduce).
            for (shard, ms) in shards.iter_mut().zip(&self.shards) {
                let dst_ptr = if multi { shard.work.routed_part.base() } else { shard.work.routed_sum.base() };
                shard.gpu.nemo_experts_grouped_device(
                    ms.expert_table.base(),
                    hp.experts as u64,
                    ms.expert_slot_bytes,
                    ms.expert_offsets,
                    ms.expert_kinds,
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
                    dst_ptr,
                    hp.latent_size as u64,
                    &shard.work.moe_tables,
                    shard.work.moe_gtok.base(),
                    shard.work.moe_gw.base(),
                )?;
            }
        }

        if combined_ar {
            // Single combined PCIe AllReduce for [shared_out (n*width), routed_part (n*768)]!
            let total_w = hp.width + hp.latent_size;
            sum_shards(shards, linked, link_cap, n, total_w, half, |s| (s.work.moe_ar_part.base() as P, s.work.moe_ar_sum.base()))?;
            for (shard, ms) in shards.iter_mut().zip(&self.shards) {
                shard.gpu.rms_norm(
                    shard.work.moe_ar_sum.at(n * hp.width) as P,
                    &ms.ffn_routed_norm,
                    n as u64,
                    hp.latent_size as u64,
                    hp.rms_eps,
                    shard.work.routed_normed.base(),
                )?;
                linear_opt(&mut shard.gpu, &ms.ffn_latent_up, shard.work.routed_normed.base(), hp.latent_size as u64, n as u64, shard.work.routed_up.base(), w, &shard.work.scratch, half)?;
                shard.gpu.add(shard.work.routed_up.base(), n as u64 * w, shard.work.moe_ar_sum.base())?;
                shard.gpu.add(shard.work.moe_ar_sum.base(), n as u64 * w, ms.residual.base())?;
                shard.gpu.rms_norm(ms.residual.base(), &ms.shared_head_norm, n as u64, w, hp.rms_eps, ms.h_out.base())?;
            }
            return Ok(());
        }

        if multi {
            sum_shards(shards, linked, link_cap, n, hp.latent_size, half, |s| (s.work.routed_part.base() as P, s.work.routed_sum.base()))?;
        }

        // 4. routed_norm -> latent_up + shared_out (on shard 0) -> TP reduce -> residual += moe_out -> shared_head_norm.
        for (idx, (shard, ms)) in shards.iter_mut().zip(&self.shards).enumerate() {
            if !multi || idx == 0 {
                shard.gpu.rms_norm(
                    shard.work.routed_sum.base(),
                    &ms.ffn_routed_norm,
                    n as u64,
                    hp.latent_size as u64,
                    hp.rms_eps,
                    shard.work.routed_normed.base(),
                )?;
                linear_opt(&mut shard.gpu, &ms.ffn_latent_up, shard.work.routed_normed.base(), hp.latent_size as u64, n as u64, shard.work.routed_up.base(), w, &shard.work.scratch, half)?;
                shard.gpu.add(shard.work.routed_up.base(), n as u64 * w, shard.work.shared_out.base())?;
            }
        }
        if multi {
            sum_shards(shards, linked, link_cap, n, hp.width, half, |s| (s.work.shared_out.base() as P, s.work.sub_out.base()))?;
        }

        for (shard, ms) in shards.iter_mut().zip(&self.shards) {
            let moe_src = if multi { shard.work.sub_out.base() } else { shard.work.shared_out.base() };
            shard.gpu.add(moe_src, n as u64 * w, ms.residual.base())?;
            shard.gpu.rms_norm(ms.residual.base(), &ms.shared_head_norm, n as u64, w, hp.rms_eps, ms.h_out.base())?;
        }
        Ok(())
    }

    /// Ingest trunk forward pass (`pos0..pos0 + n`), reading trunk `head_in[0..n]` on every shard.
    /// Maintains the exact invariant `mtp_pos == pos0 + n - 1` and `pending_h == head_in[n - 1]`.
    #[allow(clippy::too_many_arguments)]
    pub fn ingest_trunk_pass(
        &mut self,
        shards: &mut [Shard],
        linked: bool,
        part_linked: bool,
        hp: &Hparams,
        context: usize,
        pos0: usize,
        n: usize,
        decoded_embds: &[f32],
        half: bool,
    ) -> Result<()> {
        let w = hp.width;
        let row_bytes_w = (w * 4) as u64;
        let chunk = self.cap_n;

        if pos0 == 0 {
            let count = n.saturating_sub(1);
            let mut off = 0usize;
            while off < count {
                let c = (count - off).min(chunk);
                let e_slice = &decoded_embds[(off + 1) * w..(off + 1 + c) * w];
                for (shard, ms) in shards.iter_mut().zip(&self.shards) {
                    shard.gpu.write_buffer(&ms.e_in, 0, e_slice)?;
                    shard.gpu.copy(shard.work.head_in.at(off * w), ms.h_in.base(), c as u64 * row_bytes_w)?;
                }
                self.step_layer(shards, linked, part_linked, hp, context, off, c, half)?;
                off += c;
            }
            self.mtp_pos = count;
        } else {
            if !self.has_pending_h || self.mtp_pos != pos0 - 1 {
                // Restored from a legacy snapshot without MTP state: disable MTP for this sequence.
                self.has_pending_h = false;
                self.drafted_anchor = None;
                return Ok(());
            }
            // Pair 0: (tokens[0], pending_h) at pos0 - 1; pairs 1..n: (tokens[1..n], head_in[0..n-1]).
            let count = n;
            let mtp_start = pos0 - 1;
            let mut off = 0usize;
            while off < count {
                let c = (count - off).min(chunk);
                let e_slice = &decoded_embds[off * w..(off + c) * w];
                for (shard, ms) in shards.iter_mut().zip(&self.shards) {
                    shard.gpu.write_buffer(&ms.e_in, 0, e_slice)?;
                    if off == 0 {
                        shard.gpu.copy(ms.pending_h.base(), ms.h_in.base(), row_bytes_w)?;
                        if c > 1 {
                            shard.gpu.copy(
                                shard.work.head_in.base(),
                                ms.h_in.at(w),
                                (c - 1) as u64 * row_bytes_w,
                            )?;
                        }
                    } else {
                        shard.gpu.copy(
                            shard.work.head_in.at((off - 1) * w),
                            ms.h_in.base(),
                            c as u64 * row_bytes_w,
                        )?;
                    }
                }
                self.step_layer(shards, linked, part_linked, hp, context, mtp_start + off, c, half)?;
                off += c;
            }
            self.mtp_pos = mtp_start + count;
        }

        // Save trunk H[pos0 + n - 1] into pending_h on every shard.
        for (shard, ms) in shards.iter_mut().zip(&self.shards) {
            shard.gpu.copy(shard.work.head_in.at((n - 1) * w), ms.pending_h.base(), row_bytes_w)?;
        }
        self.has_pending_h = true;
        self.drafted_anchor = None;
        Ok(())
    }

    /// Graph-captured layer 40 ingest for small verified batches (`1..=DECODE_ROWS`).
    #[allow(clippy::too_many_arguments)]
    fn step_layer_graphed(
        &mut self,
        shards: &mut [Shard],
        linked: bool,
        part_linked: bool,
        hp: &Hparams,
        context: usize,
        pos0: usize,
        n: usize,
        half: bool,
    ) -> Result<()> {
        if n == 0 {
            return Ok(());
        }
        self.stage_positions(shards, pos0, n)?;
        let n_kv = pos0 + n;
        let can_graph = !self.host_experts && n <= DECODE_ROWS && (shards.len() == 1 || linked || part_linked);
        if !can_graph {
            return self.step_layer_staged(shards, linked, part_linked, hp, context, n_kv, n_kv, n, half);
        }
        let use_indexer = n_kv > hp.index_top_k;
        let slot_tag = self.graph_slot_tag() << 40;
        let (key, idx_groups, warm, force_recapture) = if !use_indexer {
            let w = if self.combined_single {
                self.combined_ingest_dense_warm[n]
            } else {
                self.ingest_dense_warm[n]
            };
            (slot_tag | (40u64 + n as u64), n_kv, w, false)
        } else {
            let bucket = n_kv.div_ceil(2048);
            let groups = (bucket * 2048).min(context);
            let (w, cur_bucket) = if self.combined_single {
                (self.combined_ingest_sparse_warm[n], self.combined_ingest_sparse_bucket[n])
            } else {
                (self.ingest_sparse_warm[n], self.ingest_sparse_bucket[n])
            };
            let stale = cur_bucket != Some(bucket);
            (slot_tag | (50u64 + n as u64), groups, w, stale)
        };
        if !warm {
            self.step_layer_staged(shards, linked, part_linked, hp, context, n_kv, idx_groups, n, half)?;
            if use_indexer {
                if self.combined_single {
                    self.combined_ingest_sparse_warm[n] = true;
                } else {
                    self.ingest_sparse_warm[n] = true;
                }
            } else if self.combined_single {
                self.combined_ingest_dense_warm[n] = true;
            } else {
                self.ingest_dense_warm[n] = true;
            }
            return Ok(());
        }
        let mut replayed = false;
        if !force_recapture {
            let mut gpus: Vec<&mut Backend> = shards.iter_mut().map(|s| &mut s.gpu).collect();
            replayed = Backend::graph_run_all(&mut gpus, key)?;
        }
        if !replayed {
            for shard in shards.iter_mut() {
                shard.gpu.graph_begin()?;
            }
            let recorded = self.step_layer_staged(shards, linked, part_linked, hp, context, n_kv, idx_groups, n, half);
            let keep = recorded.is_ok();
            for shard in shards.iter_mut() {
                shard.gpu.graph_end(key, keep)?;
            }
            recorded?;
            if use_indexer {
                if self.combined_single {
                    self.combined_ingest_sparse_bucket[n] = Some(n_kv.div_ceil(2048));
                } else {
                    self.ingest_sparse_bucket[n] = Some(n_kv.div_ceil(2048));
                }
            }
            let mut gpus: Vec<&mut Backend> = shards.iter_mut().map(|s| &mut s.gpu).collect();
            if !Backend::graph_run_all(&mut gpus, key)? {
                return Err("recorded NemoChonk MTP ingest graph went missing".into());
            }
        }
        Ok(())
    }

    /// Rewind/sync MTP state after a verified trunk pass `[base .. base + keep]`, reading trunk
    /// hidden states starting at row `row_off` of `shard.work.head_in`.
    #[allow(clippy::too_many_arguments)]
    pub fn ingest_verified_from(
        &mut self,
        shards: &mut [Shard],
        linked: bool,
        part_linked: bool,
        hp: &Hparams,
        context: usize,
        row_off: usize,
        base: usize,
        kept_tokens: &[u32],
        kept_embds: &[f32],
        half: bool,
    ) -> Result<()> {
        let keep = kept_tokens.len();
        let w = hp.width;
        let row_bytes_w = (w * 4) as u64;
        debug_assert!(keep >= 1 && base >= 1);

        let anchor_already_exact = self.drafted_anchor == Some((base - 1, kept_tokens[0]));
        if anchor_already_exact {
            if keep > 1 && keep <= DECODE_ROWS {
                // Defer the `keep - 1` MTP ingest rows and fuse them with the next `draft()` step
                // into a single Layer 40 pass (saves a full Layer 40 weight read + host sync on every accept!).
                for (shard, ms) in shards.iter_mut().zip(&self.shards) {
                    shard.gpu.copy(
                        shard.work.head_in.at(row_off * w),
                        ms.pending_h_buf.base(),
                        keep as u64 * row_bytes_w,
                    )?;
                    shard.gpu.copy(
                        shard.work.head_in.at((row_off + keep - 1) * w),
                        ms.pending_h.base(),
                        row_bytes_w,
                    )?;
                }
                self.pending_ingest_base = base;
                self.pending_ingest_tokens.clear();
                self.pending_ingest_tokens.extend_from_slice(&kept_tokens[1..keep]);
                self.mtp_pos = base + keep - 1;
                self.drafted_anchor = None;
                self.has_pending_h = true;
                return Ok(());
            } else if keep > 1 {
                let count = keep - 1;
                let e_slice = &kept_embds[w..keep * w];
                for (shard, ms) in shards.iter_mut().zip(&self.shards) {
                    shard.gpu.write_buffer(&ms.e_in, 0, e_slice)?;
                    shard.gpu.copy(
                        shard.work.head_in.at(row_off * w),
                        ms.h_in.base(),
                        count as u64 * row_bytes_w,
                    )?;
                }
                self.step_layer_graphed(shards, linked, part_linked, hp, context, base, count, half)?;
            }
        } else {
            if !self.has_pending_h || self.mtp_pos != base - 1 {
                // Legacy snapshot without MTP state or out-of-sync MTP position: disable MTP cleanly.
                self.has_pending_h = false;
                self.drafted_anchor = None;
                self.pending_ingest_tokens.clear();
                return Ok(());
            }
            // Caller (`rewind_verify` / `commit_batch_slot`) must flush any deferred ingest before a non-MTP verify pass.
            if !self.pending_ingest_tokens.is_empty() {
                return Err("NemoChonk MTP deferred ingest was not flushed before non-MTP verify".into());
            }
            let mtp_start = base - 1;
            for (shard, ms) in shards.iter_mut().zip(&self.shards) {
                shard.gpu.write_buffer(&ms.e_in, 0, kept_embds)?;
                shard.gpu.copy(ms.pending_h.base(), ms.h_in.base(), row_bytes_w)?;
                if keep > 1 {
                    shard.gpu.copy(
                        shard.work.head_in.at(row_off * w),
                        ms.h_in.at(w),
                        (keep - 1) as u64 * row_bytes_w,
                    )?;
                }
            }
            self.step_layer_graphed(shards, linked, part_linked, hp, context, mtp_start, keep, half)?;
        }

        self.mtp_pos = base + keep - 1;
        self.drafted_anchor = None;
        for (shard, ms) in shards.iter_mut().zip(&self.shards) {
            shard.gpu.copy(
                shard.work.head_in.at((row_off + keep - 1) * w),
                ms.pending_h.base(),
                row_bytes_w,
            )?;
        }
        self.has_pending_h = true;
        Ok(())
    }

    /// Rewind/sync MTP state after a verified trunk pass `[base .. base + keep]`.
    #[allow(clippy::too_many_arguments)]
    pub fn ingest_verified(
        &mut self,
        shards: &mut [Shard],
        linked: bool,
        part_linked: bool,
        hp: &Hparams,
        context: usize,
        base: usize,
        kept_tokens: &[u32],
        kept_embds: &[f32],
        half: bool,
    ) -> Result<()> {
        self.ingest_verified_from(shards, linked, part_linked, hp, context, 0, base, kept_tokens, kept_embds, half)
    }

    /// Autoregressively draft up to `max` speculative tokens after `anchor` using layer 40 + trunk `lm_head`.
    #[allow(clippy::too_many_arguments)]
    pub fn draft(
        &mut self,
        shards: &mut [Shard],
        linked: bool,
        part_linked: bool,
        hp: &Hparams,
        context: usize,
        anchor: u32,
        max: usize,
        draw: Option<Draw>,
        half: bool,
        mut decode_one: impl FnMut(u32) -> Result<Vec<f32>>,
    ) -> Result<Proposal> {
        let mut count = max.min(self.max_drafts);
        self.last_draft_logits.clear();
        if count == 0 || !self.has_pending_h || self.mtp_pos + count >= context {
            return Ok(Proposal { tokens: Vec::new(), probabilities: Vec::new() });
        }
        // Keep verification batches from straddling the dense->sparse Lightning Indexer boundary
        // (`index_top_k`) so every verified row uses the exact same attention mode as single-token decode.
        let trunk_pos = self.mtp_pos + 1;
        if trunk_pos < hp.index_top_k {
            count = count.min((hp.index_top_k - trunk_pos).saturating_sub(1));
            if count == 0 {
                return Ok(Proposal { tokens: Vec::new(), probabilities: Vec::new() });
            }
        }

        let w = hp.width;
        let row_bytes_w = (w * 4) as u64;
        let base_pos = self.mtp_pos;
        let mut rng = draw.map(|d| Rng::new(d.seed));
        let inv_temp = draw.map(|d| d.inverse_temperature);

        let mut tokens = Vec::with_capacity(count);
        let mut probabilities = Vec::with_capacity(if draw.is_some() { count } else { 0 });
        let mut cur_tok = anchor;

        let can_graph = !self.host_experts && (shards.len() == 1 || linked || part_linked);
        let check_part = shards.len() >= 2 && part_linked;
        let adaptive = std::env::var("STRAYDOG_NEMO_MTP_ADAPTIVE").map_or(true, |v| v != "0");
        const MARGIN_D2: f32 = 3.5;
        const MARGIN_D3: f32 = 5.2;
        let mut prev_res_row = 0usize;

        for step in 0..count {
            let (step_pos, step_n) = if step == 0 && !self.pending_ingest_tokens.is_empty() {
                let p_cnt = self.pending_ingest_tokens.len();
                let total_n = p_cnt + 1;
                let mut combined = Vec::with_capacity(total_n * w);
                for &ptok in &self.pending_ingest_tokens {
                    combined.extend_from_slice(&decode_one(ptok)?);
                }
                combined.extend_from_slice(&decode_one(cur_tok)?);
                for (shard, ms) in shards.iter_mut().zip(&self.shards) {
                    shard.gpu.write_buffer(&ms.e_in, 0, &combined)?;
                    shard.gpu.copy(ms.pending_h_buf.base(), ms.h_in.base(), total_n as u64 * row_bytes_w)?;
                }
                let p_base = self.pending_ingest_base;
                self.pending_ingest_tokens.clear();
                (p_base, total_n)
            } else {
                let embd = decode_one(cur_tok)?;
                for (shard, ms) in shards.iter_mut().zip(&self.shards) {
                    shard.gpu.write_buffer(&ms.e_in, 0, &embd)?;
                    if step == 0 {
                        shard.gpu.copy(ms.pending_h.base(), ms.h_in.base(), row_bytes_w)?;
                    } else {
                        // Chain MTP's own pre-shared_head_norm residual hidden state into the next draft step.
                        shard.gpu.copy(ms.residual.at(prev_res_row * w), ms.h_in.base(), row_bytes_w)?;
                    }
                }
                (base_pos + step, 1)
            };
            prev_res_row = step_n - 1;

            let n_kv = step_pos + step_n;
            self.stage_positions(shards, step_pos, step_n)?;

            if can_graph {
                let use_indexer = n_kv > hp.index_top_k;
                let slot_tag = self.graph_slot_tag() << 40;
                let (key, idx_groups, warm, force_recapture) = if !use_indexer {
                    let w = if self.combined_single {
                        self.combined_draft_dense_warm[step_n]
                    } else {
                        self.draft_dense_warm[step_n]
                    };
                    (slot_tag | (60u64 + step_n as u64), n_kv, w, false)
                } else {
                    let bucket = n_kv.div_ceil(2048);
                    let groups = (bucket * 2048).min(context);
                    let (w, cur_bucket) = if self.combined_single {
                        (self.combined_draft_sparse_warm[step_n], self.combined_draft_sparse_bucket[step_n])
                    } else {
                        (self.draft_sparse_warm[step_n], self.draft_sparse_bucket[step_n])
                    };
                    let stale = cur_bucket != Some(bucket);
                    (slot_tag | (70u64 + step_n as u64), groups, w, stale)
                };

                if !warm {
                    self.run_draft_step_and_head(shards, linked, part_linked, hp, context, n_kv, idx_groups, step_n, half)?;
                    if use_indexer {
                        if self.combined_single {
                            self.combined_draft_sparse_warm[step_n] = true;
                        } else {
                            self.draft_sparse_warm[step_n] = true;
                        }
                    } else if self.combined_single {
                        self.combined_draft_dense_warm[step_n] = true;
                    } else {
                        self.draft_dense_warm[step_n] = true;
                    }
                } else {
                    let mut replayed = false;
                    if !force_recapture {
                        let mut gpus: Vec<&mut Backend> = shards.iter_mut().map(|s| &mut s.gpu).collect();
                        replayed = Backend::graph_run_all(&mut gpus, key)?;
                    }
                    if !replayed {
                        for shard in shards.iter_mut() {
                            shard.gpu.graph_begin()?;
                        }
                        let recorded = self.run_draft_step_and_head(shards, linked, part_linked, hp, context, n_kv, idx_groups, step_n, half);
                        let keep = recorded.is_ok();
                        for shard in shards.iter_mut() {
                            shard.gpu.graph_end(key, keep)?;
                        }
                        recorded?;
                        if use_indexer {
                            if self.combined_single {
                                self.combined_draft_sparse_bucket[step_n] = Some(n_kv.div_ceil(2048));
                            } else {
                                self.draft_sparse_bucket[step_n] = Some(n_kv.div_ceil(2048));
                            }
                        }
                        let mut gpus: Vec<&mut Backend> = shards.iter_mut().map(|s| &mut s.gpu).collect();
                        if !Backend::graph_run_all(&mut gpus, key)? {
                            return Err("recorded NemoChonk MTP draft graph went missing".into());
                        }
                    }
                }
            } else {
                self.run_draft_step_and_head(shards, linked, part_linked, hp, context, n_kv, n_kv, step_n, half)?;
            }

            let (tok, prob, margin) = if draw.is_none() {
                // Fast GPU-side top-2 (already computed inside the draft graph!): read 16-20 bytes per shard
                // so we get both exact argmax token and top1-top2 logit margin for confidence-gated drafting!
                let read_words = if check_part { 5 } else { 4 };
                for shard in shards.iter_mut() {
                    shard.gpu.read_start(&shard.work.topk_out, 0, (read_words * 4) as u64)?;
                }
                let mut best1_val = f32::NEG_INFINITY;
                let mut best1_id = 0u32;
                let mut best2_val = f32::NEG_INFINITY;
                let mut part_failed = false;
                for shard in shards.iter_mut() {
                    let pack = &mut shard.topk_host[..read_words];
                    shard.gpu.read_finish(pack)?;
                    if check_part && pack[4] != 0 {
                        part_failed = true;
                    }
                    for j in 0..2 {
                        let val = f32::from_bits(pack[j]);
                        let id = pack[2 + j];
                        if id == u32::MAX {
                            continue;
                        }
                        if val > best1_val || (val == best1_val && id < best1_id) {
                            best2_val = best1_val;
                            best1_val = val;
                            best1_id = id;
                        } else if val > best2_val {
                            best2_val = val;
                        }
                    }
                }
                if part_failed {
                    return Err(super::engine::NEMO_VOID_PASS.into());
                }
                let m = if best2_val.is_finite() { best1_val - best2_val } else { f32::INFINITY };
                (best1_id, None, m)
            } else {
                if self.scratch_logits.len() != hp.vocabulary {
                    self.scratch_logits.resize(hp.vocabulary, 0.0f32);
                }
                for shard in shards.iter_mut() {
                    let bytes = (shard.vocab_rows * 4) as u64;
                    shard.gpu.read_start(&shard.work.logits, 0, bytes)?;
                }
                for shard in shards.iter_mut() {
                    let slice = &mut self.scratch_logits[shard.vocab_first..shard.vocab_first + shard.vocab_rows];
                    shard.gpu.read_finish(slice)?;
                }
                if check_part {
                    let mut failed = false;
                    for shard in shards.iter_mut() {
                        if shard.gpu.part_failed()? {
                            failed = true;
                        }
                    }
                    if failed {
                        return Err(super::engine::NEMO_VOID_PASS.into());
                    }
                }
                let draw_pair = inv_temp.zip(rng.as_mut());
                let (t, p) = sample_draft(&self.scratch_logits, draw_pair);
                (t, p, f32::INFINITY)
            };
            tokens.push(tok);
            if let Some(p) = prob {
                probabilities.push(p);
                self.last_draft_logits.push(self.scratch_logits.clone());
            }
            cur_tok = tok;

            if adaptive && step + 1 < count {
                let stop = if let Some(p) = prob {
                    (step == 0 && p < 0.65) || (step >= 1 && p < 0.80)
                } else {
                    (step == 0 && margin < MARGIN_D2) || (step >= 1 && margin < MARGIN_D3)
                };
                if stop {
                    break;
                }
            }
        }

        // Step 0 wrote the exact KV/indexer slot `base_pos` for `(anchor, pending_h)`.
        self.drafted_anchor = Some((base_pos, anchor));
        Ok(Proposal { tokens, probabilities })
    }

    #[allow(clippy::too_many_arguments)]
    fn run_draft_step_and_head(
        &mut self,
        shards: &mut [Shard],
        linked: bool,
        part_linked: bool,
        hp: &Hparams,
        context: usize,
        n_kv: usize,
        idx_groups: usize,
        n: usize,
        half: bool,
    ) -> Result<()> {
        self.step_layer_staged(shards, linked, part_linked, hp, context, n_kv, idx_groups, n, half)?;
        let w = hp.width;
        let check_part = shards.len() >= 2 && part_linked;
        for (shard, ms) in shards.iter_mut().zip(&self.shards) {
            let head = shard.output.as_ref().ok_or("NemoChonk MTP requires trunk output head")?;
            let h_ptr = ms.h_out.at((n - 1) * w) as P;
            if let Some(q4) = ms.q4_head.as_ref() {
                shard.gpu.nemo_q4_soa_gemv1(q4, head.rows, head.cols, h_ptr, shard.work.logits.base())?;
            } else {
                linear_opt(
                    &mut shard.gpu,
                    head,
                    h_ptr,
                    w as u64,
                    1,
                    shard.work.logits.base(),
                    head.rows,
                    &shard.work.scratch,
                    half,
                )?;
            }
            // Fuse GPU top-2 (+ PartLink status word) inside the draft graph so greedy drafting reads 16-20 bytes
            // and gets both exact argmax token and top1-top2 logit margin for confidence-gated drafting.
            shard.gpu.muse_topk_rows(
                shard.work.logits.base(),
                1,
                shard.vocab_rows as u64,
                2,
                shard.vocab_first as u32,
                &shard.work.topk_scratch,
                shard.work.topk_out.base(),
                shard.work.topk_out.at(2),
            )?;
            if check_part {
                shard.gpu.part_status(shard.work.topk_out.at(4))?;
            }
        }
        Ok(())
    }

    pub fn drawn_row(&self, slot: usize, into: &mut Vec<f32>) -> Result<()> {
        let row = self
            .last_draft_logits
            .get(slot)
            .ok_or_else(|| format!("NemoChonk MTP drawn_row slot {slot} out of range"))?;
        into.clear();
        into.extend_from_slice(row);
        Ok(())
    }
}
