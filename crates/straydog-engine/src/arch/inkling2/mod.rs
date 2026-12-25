//! Inkling-2-Mini (GGUF architecture `inkling2_loop`): 24 layers whose middle twelve run three times, relative-position
//! attention over a 1024-position window (and four full-attention layers), short convolutions, attention over the depth's block
//! outputs, and 128 routed experts (NVFP4, Q8_0 or BF16; the smaller quants mix in K-quants, IQ types, Q2_0 and MXFP4) under a
//! sigmoid router. The GPU side is gpu/inkling2.hpp: a pass of token rows, every layer slot in order, the head's logits for the
//! last row; on two devices each holds a tensor-parallel half of every layer slot (heads, experts' rows, vocabulary).

use std::collections::HashMap;
use std::ffi::c_void;
use std::path::Path;
use std::time::Instant;

use serde_json::json;
use straydog_gguf::{Metadata, ModelHeader};
use straydog_gpu::ffi;

use crate::arch::served::{self, Draw, Placed, Proposal, Session, Settings};
use crate::arch::Tensors;
use crate::bundle;
use crate::experts::Contents;
use crate::gpu::{ledger, Backend};
use crate::ops::Buffer;
use crate::pinned::Pinned;

pub mod dspark;

/// The GGUF architecture.
pub const ARCHITECTURE: &str = "inkling2_loop";
/// The token that begins a user message (`<|message_user|>`): the root checkpoint sits just before the first one.
pub const MESSAGE_USER: u32 = 200000;
/// The token that ends a reply (`<|content_model_end_sampling|>`), and the one that ends a message (`<|end_message|>`).
pub const END_SAMPLING: u32 = 200006;
pub const END_MESSAGE: u32 = 200010;
/// Placeholder token (`<|unused_200054|>`) substituted for synthetic image-position ids (`>= IMAGE_TOKEN`) before embedding lookup.
pub const IMAGE_PLACEHOLDER: u32 = 200054;
use crate::arch::checkpoints::{checkpoint_gib_env, CheckpointSlots};
pub use crate::arch::checkpoints::{checkpoint_slots, CHECKPOINTS, CHECKPOINT_BYTES};

/// Host-memory budget for Inkling-2-Mini checkpoints: `STRAYDOG_CHECKPOINT_GIB` if set, else [`CHECKPOINT_BYTES`]
/// capped to a quarter of host RAM (with a 512 MiB floor) so tight-RAM partial placements stay safe.
pub fn checkpoint_budget(host_memory_bytes: u64) -> u64 {
    if let Some(bytes) = checkpoint_gib_env() {
        return bytes;
    }
    if host_memory_bytes == 0 {
        return CHECKPOINT_BYTES;
    }
    CHECKPOINT_BYTES.min((host_memory_bytes / 4).max(512 << 20))
}

/// Serialized whole-sequence state for one checkpoint slot across all GPU parts (and optional DSpark drafter).
struct InkSnapshot {
    position: usize,
    parts: Vec<Vec<u8>>,
    dspark: Option<Vec<u8>>,
}

impl InkSnapshot {
    fn bytes(&self) -> u64 {
        let parts: u64 = self.parts.iter().map(|p| p.len() as u64).sum();
        let ds = self.dspark.as_ref().map_or(0, |d| d.len() as u64);
        parts + ds
    }

    fn encode(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(16 + self.bytes() as usize + 8 * self.parts.len());
        out.extend_from_slice(&(self.parts.len() as u64).to_le_bytes());
        for part in &self.parts {
            out.extend_from_slice(&(part.len() as u64).to_le_bytes());
            out.extend_from_slice(part);
        }
        match &self.dspark {
            Some(ds) => {
                out.push(1);
                out.extend_from_slice(&(ds.len() as u64).to_le_bytes());
                out.extend_from_slice(ds);
            }
            None => out.push(0),
        }
        out
    }

    fn decode<'a>(bytes: &'a [u8], expected_parts: usize, expect_dspark: bool) -> Result<(Vec<&'a [u8]>, Option<&'a [u8]>), String> {
        let cut = || "a kept conversation cut short".to_string();
        let count = u64::from_le_bytes(bytes.get(..8).ok_or_else(cut)?.try_into().unwrap()) as usize;
        if count != expected_parts {
            return Err(format!("a kept conversation of {count} engines, against {expected_parts}"));
        }
        let mut at = 8usize;
        let mut parts = Vec::with_capacity(count);
        for _ in 0..count {
            let len = u64::from_le_bytes(bytes.get(at..at + 8).ok_or_else(cut)?.try_into().unwrap()) as usize;
            let end = (at + 8).checked_add(len).ok_or_else(cut)?;
            parts.push(bytes.get(at + 8..end).ok_or_else(cut)?);
            at = end;
        }
        let has_dspark = *bytes.get(at).ok_or_else(cut)?;
        at += 1;
        if has_dspark > 1 {
            return Err("invalid Inkling kept conversation header".into());
        }
        if (has_dspark == 1) != expect_dspark {
            return Err(format!(
                "a kept conversation with dspark={} against dspark={expect_dspark}",
                has_dspark == 1
            ));
        }
        let dspark = if has_dspark == 1 {
            let len = u64::from_le_bytes(bytes.get(at..at + 8).ok_or_else(cut)?.try_into().unwrap()) as usize;
            let end = (at + 8).checked_add(len).ok_or_else(cut)?;
            let slice = bytes.get(at + 8..end).ok_or_else(cut)?;
            at = end;
            Some(slice)
        } else {
            None
        };
        if at != bytes.len() {
            return Err("a kept conversation with bytes after its end".into());
        }
        Ok((parts, dspark))
    }
}
/// Rows a pass reads at most: 8192 where every device has 8 GiB or more left after the weights (an 8.7K-token read 6% faster on an
/// R9700 than in 2048-row batches, ~4.5 GiB more of pass buffers), else 2048.
pub const BATCH: usize = 8192;
pub const SMALL_BATCH: usize = 2048;
/// Rows a pass reads at most in partial-residency mode: keeps pass buffers + SWA rings compact (~0.68 GiB) so more VRAM goes to
/// resident experts on 12–16 GiB GPUs.
pub const PARTIAL_BATCH: usize = 512;
/// Conservative fixed pass-buffer + SWA-ring + alignment reserve per GPU at `SMALL_BATCH` (full residency).
pub const FULL_BUFFERS: u64 = 185 * (1 << 30) / 100;
/// Conservative fixed pass-buffer + SWA-ring + CPU-exchange + alignment reserve at `PARTIAL_BATCH` (partial residency),
/// excluding per-layer prompt staging (`stage_up + stage_down`) and full-attention K/V.
pub const PARTIAL_BUFFERS: u64 = 960 << 20;
/// Upper bound on K/V context reserved before routed experts in partial-residency mode.
/// Covers long agentic sessions (5K-90K+ tokens) while capping reservation so an explicit 1M context limit does not starve experts.
pub const PARTIAL_CONTEXT_CAP: usize = 131_072;

/// Reserve VRAM for the requested context K/V (up to [`PARTIAL_CONTEXT_CAP`]) before placing routed experts in partial-residency mode.
/// Only shrinks context below the target once zero VRAM experts remain (requiring at least `min_context`).
/// Returns `Some((reserved_context, expert_budget))`, or `None` when even `min_context` with zero VRAM experts does not fit.
pub fn partial_context_and_expert_budget(
    total_budget: u64,
    used_dense: u64,
    max_stage_bytes: u64,
    vision_reserve: u64,
    state_per_pos: u64,
    requested_context: usize,
    min_context: usize,
) -> Option<(usize, u64)> {
    let fixed = used_dense
        .saturating_add(PARTIAL_BUFFERS)
        .saturating_add(max_stage_bytes)
        .saturating_add(vision_reserve);
    if total_budget < fixed {
        return None;
    }
    let avail = total_budget - fixed;
    let target_ctx = requested_context.min(PARTIAL_CONTEXT_CAP);
    let target_kv = state_per_pos.saturating_mul(target_ctx as u64);
    if avail >= target_kv {
        Some((target_ctx, avail - target_kv))
    } else {
        let fit_ctx = if state_per_pos > 0 {
            usize::try_from(avail / state_per_pos).unwrap_or(usize::MAX).min(target_ctx)
        } else {
            target_ctx
        };
        (fit_ctx >= min_context).then_some((fit_ctx, 0))
    }
}

/// The batch for the least VRAM a device has left after its weights.
pub fn batch_for(left: u64) -> usize {
    if left >= 8 << 30 { BATCH } else { SMALL_BATCH }
}

/// Minimum single-GPU VRAM budget (bytes) required to serve Inkling-2-Mini in partial-residency mode with `context` tokens:
/// all dense weights + `PARTIAL_BATCH` buffers + worst-case single-layer prompt staging + full-attention K/V.
pub fn partial_min_vram(dense_bytes: u64, max_layer_routed: u64, state_per_pos: u64, context: u64) -> u64 {
    dense_bytes
        .saturating_add(PARTIAL_BUFFERS)
        .saturating_add(max_layer_routed)
        .saturating_add(state_per_pos.saturating_mul(context))
}

fn is_routed_expert_weight(name: &str) -> bool {
    name.ends_with(".ffn_gate_up_exps.weight") || name.ends_with(".ffn_down_exps.weight")
}

fn layer_index(name: &str) -> Option<usize> {
    name.strip_prefix("blk.")?.split('.').next()?.parse().ok()
}

/// Choose which routed experts stay in VRAM within `budget` bytes:
/// fills looped layers (`loop_start..loop_end`, executed `loop_passes` times/token) whole first so they stay pure-GPU with zero
/// CPU sync, then outer layers smallest-first so as many whole layers as possible avoid partial overhead.
/// Returns `(chosen_per_layer, placed_bytes)`.
pub fn plan_partial_experts(
    layer_routed_bytes: &[u64],
    expert_count: usize,
    loop_start: usize,
    loop_end: usize,
    loop_passes: usize,
    budget: u64,
) -> (Vec<Vec<usize>>, u64) {
    let layer_count = layer_routed_bytes.len();
    let mut chosen: Vec<Vec<usize>> = vec![Vec::new(); layer_count];
    if expert_count == 0 || budget == 0 {
        return (chosen, 0);
    }
    let mut order: Vec<usize> = (0..layer_count).collect();
    order.sort_by_key(|&il| {
        let mult = if (loop_start..loop_end).contains(&il) { loop_passes } else { 1 };
        (std::cmp::Reverse(mult), layer_routed_bytes[il], il)
    });
    let mut placed: u64 = 0;
    for il in order {
        let per_exp = (layer_routed_bytes[il] / expert_count as u64).max(1);
        let rem = budget.saturating_sub(placed);
        let take = ((rem / per_exp) as usize).min(expert_count);
        if take > 0 {
            chosen[il] = (0..take).collect();
            placed += take as u64 * per_exp;
        }
    }
    (chosen, placed)
}

/// Worst-case prompt staging VRAM (`stage_up + stage_down`) allocated by the partial-residency engine for `chosen`.
fn partial_stage_bytes(layer_up_bytes: &[u64], layer_down_bytes: &[u64], expert_count: usize, chosen: &[Vec<usize>]) -> u64 {
    if expert_count == 0 {
        return 0;
    }
    let (mut up_stage, mut down_stage) = (0u64, 0u64);
    for il in 0..chosen.len() {
        let missing = expert_count.saturating_sub(chosen[il].len()) as u64;
        if missing == 0 {
            continue;
        }
        up_stage = up_stage.max(missing * (layer_up_bytes[il] / expert_count as u64));
        down_stage = down_stage.max(missing * (layer_down_bytes[il] / expert_count as u64));
    }
    up_stage + down_stage
}
/// The most context the model is served with: what its GGUF declares (the placement holds it to what the VRAM left takes).
pub const CONTEXT_LIMIT: usize = 1 << 20;

/// A tensor on the device: its pointer, GGML type and extents (innermost first).
pub struct DeviceTensor {
    pub pointer: *const c_void,
    pub kind: u32,
    pub dims: Vec<u64>,
}

/// The engine's description of the model from its GGUF metadata and its tensors on the device: the model, with `layers`
/// (which it points into: keep them alive while the model is used).
pub fn describe(header: &ModelHeader, tensors: &HashMap<String, DeviceTensor>) -> Result<(ffi::sd_ink_model, Vec<ffi::sd_ink_layer>), String> {
    let pointer = |name: &str| -> *const c_void { tensors.get(name).map_or(std::ptr::null(), |tensor| tensor.pointer) };
    let floats = |name: &str| pointer(name) as *const f32;
    let matrix = |name: &str| -> ffi::sd_ink_matrix {
        match tensors.get(name) {
            Some(tensor) => ffi::sd_ink_matrix { data: tensor.pointer, rows: tensor.dims.get(1).copied().unwrap_or(1), cols: tensor.dims[0],
                                                 kind: tensor.kind as i32 },
            None => ffi::sd_ink_matrix { data: std::ptr::null(), rows: 0, cols: 0, kind: 0 },
        }
    };
    let key = |name: &str| -> Result<&Metadata, String> {
        header.metadata.get(&format!("{ARCHITECTURE}.{name}")).ok_or_else(|| format!("the GGUF has no {ARCHITECTURE}.{name}"))
    };
    let integer = |name: &str| -> Result<u64, String> {
        key(name)?.integer().and_then(|value| u64::try_from(value).ok()).ok_or_else(|| format!("{ARCHITECTURE}.{name} is not a count"))
    };
    let first = |name: &str| -> Result<u64, String> {
        match key(name)? {
            Metadata::Array(items) => items.first().and_then(Metadata::integer).and_then(|value| u64::try_from(value).ok())
                .ok_or_else(|| format!("{ARCHITECTURE}.{name} is empty")),
            other => other.integer().and_then(|value| u64::try_from(value).ok()).ok_or_else(|| format!("{ARCHITECTURE}.{name} is not a count")),
        }
    };
    let float = |name: &str| -> Result<f32, String> { key(name)?.float().map(|value| value as f32).ok_or_else(|| format!("{ARCHITECTURE}.{name} is not a number")) };
    let layers = integer("block_count")? as usize;
    let swa: Vec<bool> = key("attention.sliding_window_pattern")?.array().ok_or("no sliding window pattern")?.iter()
        .map(|value| matches!(value, Metadata::Bool(true))).collect();
    if swa.len() != layers {
        return Err(format!("the sliding window pattern has {} layers, the model {layers}", swa.len()));
    }
    let (loop_start, loop_end) = (integer("loop.start")?, integer("loop.end")?);
    let mut plan = Vec::with_capacity(layers);
    for il in 0..layers {
        let t = |suffix: &str| format!("blk.{il}.{suffix}");
        let res_queries = tensors.get(&t("attn_res_query.weight")).map_or(0, |tensor| tensor.dims.get(1).copied().unwrap_or(1));
        // SAFETY: plain data, every field set below or left zero.
        let mut layer: ffi::sd_ink_layer = unsafe { std::mem::zeroed() };
        layer.q = matrix(&t("attn_q.weight"));
        layer.k = matrix(&t("attn_k.weight"));
        layer.v = matrix(&t("attn_v.weight"));
        layer.gate = matrix(&t("attn_gate.weight"));
        layer.out = matrix(&t("attn_output.weight"));
        layer.rel = matrix(&t("attn_rel.weight"));
        layer.sink = matrix(&t("attn_sink_proj.weight"));
        layer.k_dyn = matrix(&t("attn_k_conv_proj.weight"));
        layer.v_dyn = matrix(&t("attn_v_conv_proj.weight"));
        layer.router = matrix(&t("ffn_gate_inp.weight"));
        layer.attn_norm = floats(&t("attn_norm.weight"));
        layer.q_norm = floats(&t("attn_q_inp_norm.weight"));
        layer.k_norm = floats(&t("attn_k_inp_norm.weight"));
        layer.v_norm = floats(&t("attn_v_inp_norm.weight"));
        layer.q_clip = floats(&t("attn_q_clip.weight"));
        layer.rel_clip = floats(&t("attn_rel_clip.weight"));
        layer.rel_bias = floats(&t("attn_rel_bias.weight"));
        layer.k_conv = floats(&t("attn_k_conv.weight"));
        layer.v_conv = floats(&t("attn_v_conv.weight"));
        layer.attn_post_conv = floats(&t("attn_post_conv.weight"));
        layer.ffn_post_conv = floats(&t("ffn_post_conv.weight"));
        layer.attn_res_query = floats(&t("attn_res_query.weight"));
        layer.attn_res_queries = res_queries;
        layer.ffn_res_query = floats(&t("ffn_res_query.weight"));
        layer.ffn_norm = floats(&t("ffn_norm.weight"));
        layer.probs_bias = floats(&t("exp_probs_b.bias"));
        layer.gate_up = pointer(&t("ffn_gate_up_exps.weight"));
        layer.down = pointer(&t("ffn_down_exps.weight"));
        layer.gate_up_scale = floats(&t("ffn_gate_up_exps.scale"));
        layer.down_scale = floats(&t("ffn_down_exps.scale"));
        layer.expert_kind = tensors.get(&t("ffn_gate_up_exps.weight")).map_or(0, |tensor| tensor.kind as i32);
        layer.down_kind = tensors.get(&t("ffn_down_exps.weight")).map_or(0, |tensor| tensor.kind as i32);
        layer.swa = i32::from(swa[il]);
        if (loop_start..loop_end).contains(&(il as u64)) {
            layer.msg_query = floats(&t("loop_msg_query.weight"));
            for (c, role) in ["q", "k", "v", "ffn"].iter().enumerate() {
                layer.ctrl_down[c] = matrix(&t(&format!("loop_{role}_ctrl_down.weight")));
                layer.ctrl_gain[c] = matrix(&t(&format!("loop_{role}_ctrl_gain.weight")));
                layer.ctrl_forget[c] = matrix(&t(&format!("loop_{role}_ctrl_forget.weight")));
            }
        }
        plan.push(layer);
    }
    let vocab = tensors.get("output.weight").ok_or("the GGUF has no output.weight")?.dims.get(1).copied().ok_or("output.weight is not a matrix")?;
    // SAFETY: plain data, every field set below.
    let mut model: ffi::sd_ink_model = unsafe { std::mem::zeroed() };
    model.hidden = integer("embedding_length")?;
    model.heads = first("attention.head_count")?;
    model.kv_heads = first("attention.head_count_kv")?;
    model.head_dim = integer("attention.key_length")?;
    model.rel = integer("attention.relative_length")?;
    model.rel_extent = integer("attention.relative_extent")?;
    model.window = integer("attention.sliding_window")?;
    model.conv = integer("shortconv.l_cache")?;
    model.block = integer("attn_res.block_size")?;
    model.experts = integer("expert_count")?;
    model.used = integer("expert_used_count")?;
    model.ffn = integer("expert_feed_forward_length")?;
    model.vocab = vocab;
    model.vocab_unpadded = integer("vocab_size_unpadded")?;
    model.loop_start = loop_start;
    model.loop_end = loop_end;
    model.passes = integer("loop.count")?;
    model.rank = integer("loop.gate_rank")?;
    model.layers = layers as u64;
    model.log_floor = integer("attention.log_scale_floor")?;
    model.eps = float("attention.layer_norm_rms_epsilon")?;
    model.qk_clip = float("attention.qk_clip")?;
    model.rel_clip = float("attention.relative_clip")?;
    model.log_alpha = float("attention.log_scale_alpha")?;
    model.situ_beta = float("activation.situ_beta")?;
    model.situ_linear_beta = float("activation.situ_linear_beta")?;
    model.expert_scale = float("expert_weights_scale")?;
    model.softcap = float("final_logit_softcapping")?;
    model.embed = matrix("token_embd.weight");
    model.head = matrix("output.weight");
    model.embed_norm = floats("token_embd_norm.weight");
    model.output_norm = floats("output_norm.weight");
    model.output_res_query = floats("output_res_query.weight");
    Ok((model, plan))
}

/// Bytes of state a position takes in the full-attention layer slots (the K and V rows, FP16): what a context costs beside the
/// weights (a sliding-window slot keeps a ring of the window and a batch whatever the context: [`ring_bytes`]).
pub fn position_bytes(model: &ffi::sd_ink_model, layers: &[ffi::sd_ink_layer]) -> u64 {
    let slots: u64 = (0..model.layers as usize).filter(|&il| layers[il].swa == 0)
        .map(|il| if (model.loop_start..model.loop_end).contains(&(il as u64)) { model.passes } else { 1 }).sum();
    slots * 2 * model.kv_heads * model.head_dim * 2
}

/// Bytes of the sliding-window slots' rings (the window and a batch of positions each).
pub fn ring_bytes(model: &ffi::sd_ink_model, layers: &[ffi::sd_ink_layer], batch: usize) -> u64 {
    let slots: u64 = (0..model.layers as usize).filter(|&il| layers[il].swa != 0)
        .map(|il| if (model.loop_start..model.loop_end).contains(&(il as u64)) { model.passes } else { 1 }).sum();
    slots * (model.window + batch as u64) * 2 * model.kv_heads * model.head_dim * 2
}

/// The placed model: on one device, or as tensor-parallel halves on two.
pub struct Engines {
    drafter: Option<dspark::InkDsparkDrafter>,
    /// The vision tower, where its projector lies beside the bundle ([`bundle::mmproj_in`]); it runs on the first GPU.
    vision: Option<crate::inkling_vision::Encoder>,
    gpus: Vec<Backend>,
    engines: Vec<*mut c_void>,
    _weights: Vec<Vec<Buffer>>,
    _layers: Vec<Vec<ffi::sd_ink_layer>>,
    /// A partial placement's host experts and scales, which the engines read (checked copies).
    _host_experts: Vec<Vec<u8>>,
    _host_scales: Vec<Vec<f32>>,
    /// Where the load placed each routed expert, for good: in VRAM, and on the host.
    placed: Contents,
    position: usize,
    vocabulary: usize,
    batch: usize,
    verify_rows: usize,
    last_verify_pos: usize,
    last_verify_len: usize,
    verify_started: Option<Instant>,
    checkpoints: CheckpointSlots<InkSnapshot>,
    hidden: usize,
    images: Vec<(usize, std::sync::Arc<Vec<f32>>)>,
}

/// Inspect a prefill chunk starting at `position` for synthetic image-position tokens (`>= IMAGE_TOKEN`):
/// returns `Ok(None)` on text-only passes (zero allocation), or `Ok(Some((sanitized_tokens, row_indices, flat_rows)))`
/// replacing image token ids with [`IMAGE_PLACEHOLDER`] and gathering the corresponding `hidden`-dim rows from `spans`.
fn gather_pass_images(
    spans: &[(usize, std::sync::Arc<Vec<f32>>)],
    hidden: usize,
    tokens: &[u32],
    position: usize,
) -> Result<Option<(Vec<u32>, Vec<u32>, Vec<f32>)>, String> {
    let image_count = tokens.iter().filter(|&&t| t >= crate::vision::IMAGE_TOKEN).count();
    if image_count == 0 {
        return Ok(None);
    }
    let mut sanitized = tokens.to_vec();
    let mut row_indices = Vec::with_capacity(image_count);
    let mut flat_rows = Vec::with_capacity(image_count * hidden);
    for (row, tok) in sanitized.iter_mut().enumerate() {
        if *tok < crate::vision::IMAGE_TOKEN {
            continue;
        }
        *tok = IMAGE_PLACEHOLDER;
        let abs_pos = position + row;
        let slice = spans
            .iter()
            .find_map(|(first, rows)| {
                if hidden == 0 || rows.len() % hidden != 0 {
                    return None;
                }
                let len = rows.len() / hidden;
                if abs_pos >= *first && abs_pos < first + len {
                    let off = (abs_pos - *first) * hidden;
                    Some(&rows[off..off + hidden])
                } else {
                    None
                }
            })
            .ok_or_else(|| format!("no Inkling image rows for position {abs_pos}"))?;
        row_indices.push(row as u32);
        flat_rows.extend_from_slice(slice);
    }
    Ok(Some((sanitized, row_indices, flat_rows)))
}

impl Engines {
    /// A pass of `tokens` at `position`: the last row's logits into `logits`, or none.
    fn pass(&self, tokens: &[u32], position: usize, logits: *mut f32) -> Result<(), String> {
        // SAFETY: live engines on their devices, the tokens and logits of the sizes given (or no logits).
        let status = unsafe {
            if self.engines.len() == 1 {
                ffi::sd_ink_forward(self.gpus[0].handle(), self.engines[0], tokens.as_ptr(), tokens.len() as u64, position as u64, logits)
            } else {
                ffi::sd_ink_forward_tp(self.gpus[0].handle(), self.engines[0], self.gpus[1].handle(), self.engines[1], tokens.as_ptr(),
                                       tokens.len() as u64, position as u64, logits)
            }
        };
        if status != 0 { return Err(straydog_gpu::last_error().to_string()); }
        Ok(())
    }

    /// A speculative verify pass of `tokens` (1..=8 rows) at `position`: returns `tokens.len() * vocabulary` logits.
    fn pass_verify(&self, tokens: &[u32], position: usize, logits: *mut f32) -> Result<(), String> {
        // SAFETY: live engines on their devices, tokens (<= 8) and logits (tokens.len() * vocabulary).
        let status = unsafe {
            if self.engines.len() == 1 {
                ffi::sd_ink_verify(self.gpus[0].handle(), self.engines[0], tokens.as_ptr(), tokens.len() as u64, position as u64, logits)
            } else {
                ffi::sd_ink_verify_tp(self.gpus[0].handle(), self.engines[0], self.gpus[1].handle(), self.engines[1], tokens.as_ptr(),
                                      tokens.len() as u64, position as u64, logits)
            }
        };
        if status != 0 { return Err(straydog_gpu::last_error().to_string()); }
        Ok(())
    }

    /// Exact total snapshot bytes across all GPU parts (and DSpark drafter if attached) at `position`.
    fn snapshot_bytes_at(&self, position: usize) -> Result<u64, String> {
        let mut total = 0u64;
        for &engine in &self.engines {
            let mut bytes = 0u64;
            // SAFETY: live engine and valid out-parameter.
            if unsafe { ffi::sd_ink_snapshot_bytes(engine, position as u64, &mut bytes) } != 0 {
                return Err(straydog_gpu::last_error().to_string());
            }
            total = total.saturating_add(bytes);
        }
        if let Some(drafter) = self.drafter.as_ref() {
            total = total.saturating_add(drafter.snapshot_bytes(position)?);
        }
        Ok(total)
    }

    /// Stage image row overrides on every GPU part before a prefill pass.
    fn set_pass_image_rows(&self, row_indices: &[u32], flat_rows: &[f32]) -> Result<(), String> {
        for (gpu, &engine) in self.gpus.iter().zip(&self.engines) {
            // SAFETY: live engine on its device; `row_indices` has `count` entries and `flat_rows` has `count * hidden` floats.
            let status = unsafe {
                ffi::sd_ink_set_image_rows(gpu.handle(), engine, row_indices.as_ptr(), flat_rows.as_ptr(), row_indices.len() as u64)
            };
            if status != 0 {
                self.clear_pass_image_rows();
                return Err(straydog_gpu::last_error().to_string());
            }
        }
        Ok(())
    }

    /// Clear any staged image row overrides on every GPU part (error cleanup).
    fn clear_pass_image_rows(&self) {
        for (gpu, &engine) in self.gpus.iter().zip(&self.engines) {
            // SAFETY: live engine on its device; count=0 clears without dereferencing pointers.
            unsafe { ffi::sd_ink_set_image_rows(gpu.handle(), engine, std::ptr::null(), std::ptr::null(), 0) };
        }
    }
}

// SAFETY: the engine and the device are used by the session's one thread at a time.
unsafe impl Send for Engines {}

impl Drop for Engines {
    fn drop(&mut self) {
        // Drop the drafter before destroying target engines and GPU devices.
        self.drafter = None;
        for (gpu, &engine) in self.gpus.iter().zip(&self.engines) {
            // SAFETY: the engine this device made, released once.
            unsafe { ffi::sd_ink_destroy(gpu.handle(), engine) };
        }
    }
}

impl served::Engines for Engines {
    fn vision(&self) -> bool {
        self.vision.is_some()
    }

    fn encode_vision(&mut self, images: &[served::VisionInput<'_>]) -> Result<Vec<Vec<f32>>, String> {
        let encoder = self.vision.as_ref().ok_or("this model reads no images: its vision projector file is not beside it")?;
        let prepared: Vec<&crate::inkling_vision::Prepared> = images
            .iter()
            .map(|img| match img {
                served::VisionInput::Inkling(p) => Ok(*p),
                _ => Err("Inkling-2-Mini vision encoder received incompatible image input".into()),
            })
            .collect::<Result<_, String>>()?;
        encoder.encode_all_on(&mut self.gpus[0], &prepared)
    }

    fn prefix_layout(&self, placement: &serde_json::Value) -> String {
        format!(
            "inkling2_loop checkpoint 1 devices {} tp {} dspark {}",
            placement["devices"], placement["tensor parallel"], placement["dspark"]
        )
    }

    fn forward(&mut self, tokens: &[u32]) -> Result<Vec<f32>, String> {
        let mut logits = vec![0f32; self.vocabulary];
        let chunks = tokens.len().div_ceil(self.batch);
        for (index, chunk) in tokens.chunks(self.batch).enumerate() {
            crate::progress::touch();
            // (the last batch's logits only: the earlier ones go on without waiting for the device)
            let out = if index + 1 == chunks { logits.as_mut_ptr() } else { std::ptr::null_mut() };
            let chunk_pos = self.position;
            let decode1_started = (tokens.len() == 1).then(Instant::now);
            if let Some((sanitized, row_indices, flat_rows)) = gather_pass_images(&self.images, self.hidden, chunk, chunk_pos)? {
                self.set_pass_image_rows(&row_indices, &flat_rows)?;
                if let Err(error) = self.pass(&sanitized, chunk_pos, out) {
                    self.clear_pass_image_rows();
                    return Err(error);
                }
            } else {
                self.pass(chunk, chunk_pos, out)?;
            }
            if let Some(drafter) = self.drafter.as_mut() {
                drafter.inject(self.engines[0], chunk_pos, chunk.len())?;
                if let Some(started) = decode1_started {
                    drafter.record_decode1(1e3 * started.elapsed().as_secs_f64());
                }
            }
            self.position += chunk.len();
        }
        Ok(logits)
    }

    fn reset(&mut self) {
        for (gpu, &engine) in self.gpus.iter().zip(&self.engines) {
            // SAFETY: a live engine on its device.
            unsafe { ffi::sd_ink_reset(gpu.handle(), engine) };
        }
        if let Some(drafter) = self.drafter.as_mut() {
            drafter.reset();
        }
        self.position = 0;
        self.last_verify_pos = 0;
        self.last_verify_len = 0;
        self.verify_started = None;
    }

    fn verify_rows(&self) -> usize {
        self.verify_rows
    }

    fn draft(&mut self, anchor: u32, max: usize, draw: Option<Draw>) -> Result<Option<Proposal>, String> {
        let Some(drafter) = self.drafter.as_mut() else { return Ok(None) };
        let peer = (self.engines.len() > 1).then(|| (self.gpus[1].handle(), self.engines[1]));
        drafter.draft(self.engines[0], peer, anchor, self.position, max, draw)
    }

    fn drawn_row(&mut self, slot: usize, into: &mut Vec<f32>) -> Result<(), String> {
        let drafter = self.drafter.as_ref().ok_or("no Inkling DSpark draft to read")?;
        drafter.drawn_row(slot, into)
    }

    fn verify(&mut self, tokens: &[u32]) -> Result<Vec<f32>, String> {
        if tokens.is_empty() || tokens.len() > self.verify_rows {
            return Err(format!("Inkling verify rows {} out of range (max {})", tokens.len(), self.verify_rows));
        }
        let mut logits = vec![0f32; tokens.len() * self.vocabulary];
        let pos = self.position;
        self.verify_started = Some(Instant::now());
        self.pass_verify(tokens, pos, logits.as_mut_ptr())?;
        self.last_verify_pos = pos;
        self.last_verify_len = tokens.len();
        self.position += tokens.len();
        Ok(logits)
    }

    fn rewind(&mut self, keep: usize) -> Result<(), String> {
        if keep > self.last_verify_len {
            return Err(format!("Inkling rewind keep {keep} exceeds last verify {}", self.last_verify_len));
        }
        for (gpu, &engine) in self.gpus.iter().zip(&self.engines) {
            // SAFETY: live engine on its device.
            let status = unsafe { ffi::sd_ink_rewind(gpu.handle(), engine, keep as u64) };
            if status != 0 { return Err(straydog_gpu::last_error().to_string()); }
        }
        self.position = self.last_verify_pos + keep;
        if let Some(drafter) = self.drafter.as_mut() {
            drafter.inject(self.engines[0], self.last_verify_pos, keep)?;
            let verify_rewind_ms = self.verify_started.take().map_or(0.0, |t| 1e3 * t.elapsed().as_secs_f64());
            drafter.record_verified(keep.saturating_sub(1), verify_rewind_ms);
        } else {
            self.verify_started = None;
        }
        Ok(())
    }

    fn take_draft_stats(&mut self) -> Option<(usize, Vec<usize>, f64)> {
        Some(self.drafter.as_mut()?.take_stats())
    }

    fn counts(&self) -> (u64, u64, u64) {
        (0, 0, 0)
    }

    fn contents(&self) -> Contents {
        (Vec::new(), Vec::new())
    }

    fn shown_experts(&self) -> Contents {
        self.placed.clone()
    }

    fn host_held(&self) -> Vec<(&'static str, u64)> {
        vec![(ledger::EXPERTS, self._host_experts.iter().map(|copy| copy.len() as u64).sum())]
    }

    fn warm(&mut self, _vram: &[(usize, usize)], _host: &[(usize, usize)]) -> Result<(usize, usize, usize), String> {
        Ok((0, 0, 0))
    }

    fn poll(&mut self) -> Result<usize, String> {
        Ok(0)
    }

    fn devices_per_expert(&self) -> usize {
        1
    }

    fn gpus(&self) -> Vec<&Backend> {
        self.gpus.iter().collect()
    }

    fn check_device_health(&mut self) -> Result<(), String> {
        self.gpus.iter_mut().try_for_each(Backend::check_health)
    }

    fn settle(&mut self) -> Result<(), String> {
        Ok(())
    }

    fn is_ram_pressured(&self) -> bool {
        self.checkpoints.in_ram_pressure()
    }

    fn tend_memory(&mut self) -> Result<(), String> {
        let avail = crate::host::effective_available_bytes();
        let _ = self.checkpoints.evict_under_ram_pressure(avail, InkSnapshot::bytes);
        Ok(())
    }

    fn set_images(&mut self, spans: Vec<(usize, std::sync::Arc<Vec<f32>>)>) {
        self.images = spans;
    }

    fn checkpoints(&self) -> usize {
        self.checkpoints.len()
    }

    fn whole_checkpoints(&self) -> bool {
        true
    }

    fn holds(&self, slot: usize) -> bool {
        self.checkpoints.holds(slot)
    }

    fn keep_checkpoint(&mut self, slot: Option<usize>) {
        self.checkpoints.set_kept(slot);
    }

    fn recent_turn_checkpoint(&mut self, slot: Option<usize>) {
        self.checkpoints.set_recent_turn(slot);
    }

    fn pin_checkpoint(&mut self, slot: usize, pinned: bool) {
        if pinned {
            self.checkpoints.pin(slot);
        } else {
            self.checkpoints.unpin(slot);
        }
    }

    fn can_accept_s2(&mut self, required: u64) -> bool {
        self.checkpoints.can_accept_s2(required, crate::host::effective_available_bytes())
    }

    fn checkpoint_bytes(&self, slot: usize) -> u64 {
        self.checkpoints.bytes_at(slot, InkSnapshot::bytes)
    }

    fn state_bytes(&self, tokens: usize) -> u64 {
        self.snapshot_bytes_at(tokens).unwrap_or(0)
    }

    fn checkpoint(&mut self, slot: usize, save: bool) -> Result<(), String> {
        if slot >= self.checkpoints.len() {
            return Err("no such Straydog checkpoint".into());
        }
        if !save {
            let snap = self.checkpoints.get(slot).ok_or("the Straydog checkpoint was given up")?;
            let pos = snap.position;
            if snap.parts.len() != self.engines.len() {
                return Err("Inkling checkpoint engine count mismatch".into());
            }
            for ((gpu, &engine), bytes) in self.gpus.iter().zip(&self.engines).zip(&snap.parts) {
                // SAFETY: live engine on its device and valid snapshot buffer.
                let status = unsafe {
                    ffi::sd_ink_snapshot_restore(gpu.handle(), engine, pos as u64, bytes.as_ptr() as *const c_void, bytes.len() as u64)
                };
                if status != 0 {
                    return Err(straydog_gpu::last_error().to_string());
                }
            }
            if let Some(drafter) = self.drafter.as_mut() {
                if let Some(ds_bytes) = snap.dspark.as_deref() {
                    drafter.snapshot_restore(pos, ds_bytes)?;
                } else {
                    drafter.reset();
                }
            }
            self.position = pos;
            self.last_verify_pos = 0;
            self.last_verify_len = 0;
            self.verify_started = None;
            return Ok(());
        }
        // Save: free the target slot and any evicted older slots before allocating new host buffers.
        self.checkpoints.take(slot);
        let pos = self.position;
        let required = self.snapshot_bytes_at(pos)?;
        let Some(given_up) = self.checkpoints.plan_evictions(slot, required, InkSnapshot::bytes) else {
            return Ok(());
        };
        self.checkpoints.evict(&given_up);
        let mut parts = Vec::with_capacity(self.engines.len());
        for (gpu, &engine) in self.gpus.iter().zip(&self.engines) {
            let mut need = 0u64;
            // SAFETY: live engine and out-parameter.
            if unsafe { ffi::sd_ink_snapshot_bytes(engine, pos as u64, &mut need) } != 0 {
                return Err(straydog_gpu::last_error().to_string());
            }
            let mut buf = vec![0u8; need as usize];
            // SAFETY: live engine on its device and buffer of `need` bytes.
            let status = unsafe {
                ffi::sd_ink_snapshot_save(gpu.handle(), engine, pos as u64, buf.as_mut_ptr() as *mut c_void, need)
            };
            if status != 0 {
                return Err(straydog_gpu::last_error().to_string());
            }
            parts.push(buf);
        }
        let dspark = match self.drafter.as_ref() {
            Some(drafter) => Some(drafter.snapshot_save(pos)?),
            None => None,
        };
        self.checkpoints.insert(slot, InkSnapshot { position: pos, parts, dspark });
        Ok(())
    }

    fn export_checkpoint(&mut self, slot: usize) -> Result<Vec<u8>, String> {
        let snap = self.checkpoints.get(slot).ok_or("the Straydog checkpoint was given up")?;
        Ok(snap.encode())
    }

    fn import_checkpoint(&mut self, slot: usize, bytes: &[u8], tokens: &[u32]) -> Result<usize, String> {
        if slot >= self.checkpoints.len() {
            return Err("no such Straydog checkpoint".into());
        }
        let (part_slices, ds_slice) = InkSnapshot::decode(bytes, self.engines.len(), self.drafter.is_some())?;
        for (&engine, part) in self.engines.iter().zip(&part_slices) {
            let mut pos = 0u64;
            // SAFETY: live engine and readable slice.
            if unsafe { ffi::sd_ink_snapshot_check(engine, part.as_ptr() as *const c_void, part.len() as u64, &mut pos) } != 0 {
                return Err(straydog_gpu::last_error().to_string());
            }
            if pos as usize != tokens.len() {
                return Err("a kept conversation whose state is not of its tokens".into());
            }
        }
        if let (Some(drafter), Some(ds_bytes)) = (self.drafter.as_ref(), ds_slice) {
            let ds_pos = drafter.snapshot_check(ds_bytes)?;
            if ds_pos != tokens.len() {
                return Err("a kept conversation whose drafter state is not of its tokens".into());
            }
        }
        let required: u64 = part_slices.iter().map(|p| p.len() as u64).sum::<u64>()
            + ds_slice.map_or(0, |d| d.len() as u64);
        let given_up = self.checkpoints.plan_evictions(slot, required, InkSnapshot::bytes)
            .ok_or("a kept conversation larger than the checkpoints' budget")?;
        self.checkpoints.take(slot);
        self.checkpoints.evict(&given_up);
        let snapshot = InkSnapshot {
            position: tokens.len(),
            parts: part_slices.into_iter().map(|s| s.to_vec()).collect(),
            dspark: ds_slice.map(|s| s.to_vec()),
        };
        self.checkpoints.insert(slot, snapshot);
        Ok(tokens.len())
    }
}

/// Open the bundle in `root` (trees from `data_dir`) and place it on the devices of `settings`:
/// - When every device's budget holds the full model, runs whole in VRAM on one GPU or as tensor-parallel halves on two.
/// - When a single GPU (or fallback to GPU 0 when multi-GPU budgets cannot hold full copies) cannot fit every routed expert in
///   VRAM, activates partial residency automatically: keeps all dense weights, reserves context K/V (up to [`PARTIAL_CONTEXT_CAP`])
///   before filling remaining VRAM with looped-first routed experts, and evaluates off-device routed experts on the CPU.
pub fn place(root: &Path, id: bundle::Id, data_dir: &Path, settings: &Settings, progress: &(dyn Fn(&str, u64, u64) + Sync))
    -> Result<Session<Engines>, String> {
    // (the vision tower's room on GPU 0 where its projector lies beside the bundle: what the largest image takes while it is encoded)
    let reserve = if bundle::mmproj_in(root, id)?.is_some() { crate::inkling_vision::Encoder::device_bytes()? } else { 0 };
    place_with_vision_reserve(root, id, data_dir, settings, reserve, progress)
}

/// [`place`] while leaving `vision_reserve` bytes unallocated in GPU 0's VRAM budget for the vision encoder.
pub fn place_with_vision_reserve(
    root: &Path,
    id: bundle::Id,
    data_dir: &Path,
    settings: &Settings,
    vision_reserve: u64,
    progress: &(dyn Fn(&str, u64, u64) + Sync),
) -> Result<Session<Engines>, String> {
    let started = Instant::now();
    let pins = bundle::on_demand(id)?;
    // Keep `files` in a Box so its memory-mapped shards stay at fixed addresses for host-side partial-residency pointers;
    // leaked only once `Session` is returned successfully (dropped cleanly on any early error).
    let files = Box::new(Pinned::open(root, data_dir, &pins)?);
    // (the DSpark drafter drafts where its file lies beside the bundle, as DeepSeek-V4.1's, unless the settings say draft_max = 0)
    let (drafts_on, dspark_on) = (settings.drafts, settings.drafts);
    let mut dspark_files = if dspark_on {
        if let Some((source, path)) = bundle::dspark_in(root, id)? {
            let directory = path.parent().ok_or("the Inkling DSpark drafter has no directory")?;
            Some(Pinned::open(directory, data_dir, &source.pins()).map_err(|e| format!("Inkling DSpark drafter: {e}"))?)
        } else {
            None
        }
    } else {
        None
    };
    let dspark_weights_bytes: u64 = dspark_files.as_ref().map_or(0, |f| f.header.tensors.iter().map(|t| t.bytes).sum());
    // (the vision tower where its projector lies beside the bundle: its weights checked copies on the host, about 640 MB)
    let vision = match bundle::mmproj_in(root, id)? {
        Some((source, path)) => {
            let directory = path.parent().ok_or("the Inkling vision projector has no directory")?;
            let file = Pinned::open(directory, data_dir, &source.pins()).map_err(|e| format!("Inkling vision projector: {e}"))?;
            Some(crate::inkling_vision::Encoder::open(&file).map_err(|e| format!("Inkling vision projector: {e}"))?)
        }
        None => None,
    };
    let open_seconds = started.elapsed().as_secs_f64();
    let header = files.header.clone();
    let mut devices: Vec<usize> = if settings.devices.is_empty() { vec![0] } else { settings.devices.iter().copied().take(2).collect() };
    let mut parts = devices.len() as u64;
    let total: u64 = header.tensors.iter().map(|tensor| tensor.bytes).sum();

    // Inspect model layout from GGUF metadata before allocating GPU memory so we know whether full residency fits.
    let meta_int = |name: &str| -> Result<u64, String> {
        let key = format!("{ARCHITECTURE}.{name}");
        match header.metadata.get(&key).ok_or_else(|| format!("the GGUF has no {key}"))? {
            Metadata::Array(items) => items.first().and_then(Metadata::integer).and_then(|v| u64::try_from(v).ok())
                .ok_or_else(|| format!("{key} is empty")),
            other => other.integer().and_then(|v| u64::try_from(v).ok()).ok_or_else(|| format!("{key} is not a count")),
        }
    };
    let meta_layers = meta_int("block_count")? as usize;
    let meta_experts = meta_int("expert_count")? as usize;
    let meta_loop_start = meta_int("loop.start")? as usize;
    let meta_loop_end = meta_int("loop.end")? as usize;
    let meta_passes = meta_int("loop.count")? as usize;
    let meta_kv_heads = meta_int("attention.head_count_kv")?;
    let meta_head_dim = meta_int("attention.key_length")?;
    let meta_swa: Vec<bool> = header.metadata.get(&format!("{ARCHITECTURE}.attention.sliding_window_pattern"))
        .and_then(Metadata::array)
        .ok_or("no sliding window pattern")?
        .iter()
        .map(|v| matches!(v, Metadata::Bool(true)))
        .collect();
    let full_slots: u64 = (0..meta_layers)
        .filter(|&il| !meta_swa.get(il).copied().unwrap_or(false))
        .map(|il| if (meta_loop_start..meta_loop_end).contains(&il) { meta_passes as u64 } else { 1 })
        .sum();
    let header_state_per_pos = full_slots * 2 * meta_kv_heads * meta_head_dim * 2;

    let mut layer_up_bytes = vec![0u64; meta_layers];
    let mut layer_down_bytes = vec![0u64; meta_layers];
    let mut dense_bytes = 0u64;
    let mut routed_bytes = 0u64;
    for tensor in &header.tensors {
        if is_routed_expert_weight(&tensor.name) {
            routed_bytes += tensor.bytes;
            if let Some(il) = layer_index(&tensor.name) {
                if il < meta_layers {
                    if tensor.name.ends_with(".ffn_gate_up_exps.weight") {
                        layer_up_bytes[il] += tensor.bytes;
                    } else {
                        layer_down_bytes[il] += tensor.bytes;
                    }
                }
            }
        } else {
            dense_bytes += tensor.bytes;
        }
    }
    let layer_routed_bytes: Vec<u64> = (0..meta_layers).map(|il| layer_up_bytes[il] + layer_down_bytes[il]).collect();
    let max_stage_bytes = layer_up_bytes.iter().copied().max().unwrap_or(0)
        + layer_down_bytes.iter().copied().max().unwrap_or(0);

    let full_relaid: u64 = if parts > 1 {
        header.tensors.iter()
            .filter(|tensor| tensor.name.ends_with(".attn_output.weight") || tensor.name.ends_with(".ffn_down_exps.weight"))
            .map(|tensor| tensor.bytes).sum::<u64>() / parts
    } else {
        0
    };
    let min_context = settings.context.min(1024) as u64;
    let fits_whole = (0..devices.len()).all(|index| {
        let budget = settings.vram_bytes.get(index).copied().unwrap_or(0);
        let ds_res = if index == 0 && dspark_files.is_some() {
            dspark::dspark_fixed_bytes(dspark_weights_bytes, SMALL_BATCH) + dspark::dspark_position_bytes() * min_context
        } else {
            0
        };
        let vis_res = if index == 0 { vision_reserve } else { 0 };
        let need = total
            .saturating_add(full_relaid)
            .saturating_add(FULL_BUFFERS)
            .saturating_add(ds_res)
            .saturating_add(vis_res)
            .saturating_add((header_state_per_pos / parts) * min_context);
        budget >= need
    });

    let partial_mode = !fits_whole;
    if partial_mode && parts > 1 {
        eprintln!(
            "Straydog Inkling-2-Mini: {} GPUs cannot hold full copies in VRAM; falling back to single-GPU partial residency on GPU {}",
            parts, devices[0]
        );
        devices.truncate(1);
        parts = 1;
    }
    if partial_mode && dspark_files.is_some() {
        // Prioritize VRAM for looped-layer experts and context in partial-residency mode.
        dspark_files = None;
    }

    let placing = Instant::now();
    let (mut gpus, mut weights, mut described, mut done) = (Vec::new(), Vec::new(), Vec::new(), 0u64);
    let mut partial_tables: Vec<Vec<*const c_void>> = Vec::new();
    // (a partial layer's experts and scales as the CPU reads them: copies checked against the files' trees, alive with the engines)
    let (mut host_experts, mut host_scales): (Vec<Vec<u8>>, Vec<Vec<f32>>) = (Vec::new(), Vec::new());
    // (a partial layer's checked copies made where its chosen experts were packed, until the host takes them)
    let mut host_copied: HashMap<String, Vec<u8>> = HashMap::new();
    let mut placed_expert_bytes = routed_bytes;
    let mut partial_full_layers = meta_layers;
    // (each layer's experts in VRAM: all of them, unless the budget holds a part)
    let mut resident_experts: Vec<Vec<usize>> = layer_routed_bytes.iter()
        .map(|&bytes| if bytes > 0 { (0..meta_experts).collect() } else { Vec::new() }).collect();

    if partial_mode {
        let device = devices[0];
        let budget = settings.vram_bytes.first().copied().ok_or("no VRAM budget for a device")?;
        let mut gpu = Backend::new(device, budget)?;
        gpu.configure_gemm(16, false)?;
        gpu.wide_q8_decode()?;
        gpu.charge(ledger::WORK);

        // 1) Upload all dense (non-routed) tensors first and measure exact remaining VRAM.
        let (mut buffers, mut tensors) = (Vec::new(), HashMap::new());
        // Estimate total bytes to upload up front so progress stays monotonic across dense + expert phases.
        let est_expert_room = partial_context_and_expert_budget(
            budget, dense_bytes, max_stage_bytes, vision_reserve, header_state_per_pos, settings.context, min_context as usize,
        ).map_or(0, |(_, exp_budget)| exp_budget).min(routed_bytes);
        let est_upload_total = (dense_bytes + est_expert_room).max(1);
        for tensor in &header.tensors {
            if is_routed_expert_weight(&tensor.name) {
                // (its type and shape only: its bytes are checked once, where they are uploaded or copied for the host)
                let (kind, dims) = files.tensor_shape(&tensor.name)?;
                tensors.insert(tensor.name.clone(), DeviceTensor {
                    pointer: std::ptr::null(),
                    kind,
                    dims: dims.iter().map(|&d| d as u64).collect(),
                });
                continue;
            }
            let data = files.tensor(&tensor.name)?;
            let buffer = gpu.upload_bytes(data.data)?;
            tensors.insert(tensor.name.clone(), DeviceTensor {
                pointer: buffer.base() as *const c_void,
                kind: data.kind,
                dims: data.dims.iter().map(|&d| d as u64).collect(),
            });
            buffers.push(buffer);
            done += tensor.bytes;
            progress("load", done.min(est_upload_total), est_upload_total);
        }

        gpu.charge(ledger::WEIGHTS);
        let (used_dense, total_budget) = gpu.memory()?;
        // Reserve requested context K/V (up to PARTIAL_CONTEXT_CAP) and vision encoder budget before placing routed experts;
        // only shrink context below the target after VRAM experts are reduced to zero.
        let Some((_target_ctx, initial_expert_budget)) = partial_context_and_expert_budget(
            total_budget,
            used_dense,
            max_stage_bytes,
            vision_reserve,
            header_state_per_pos,
            settings.context,
            min_context as usize,
        ) else {
            let min_need = partial_min_vram(used_dense, max_stage_bytes, header_state_per_pos, min_context)
                .saturating_add(vision_reserve);
            let error = format!(
                "Inkling-2-Mini partial residency on GPU {device} needs at least {:.2} GiB VRAM budget, have {:.2} GiB",
                min_need as f64 / f64::from(1u32 << 30),
                total_budget as f64 / f64::from(1u32 << 30),
            );
            eprintln!("Straydog {error}");
            return Err(error);
        };

        let (mut chosen, mut placed_bytes) = plan_partial_experts(
            &layer_routed_bytes, meta_experts, meta_loop_start, meta_loop_end, meta_passes, initial_expert_budget,
        );
        // Refine once if actual worst-case staging is smaller than the conservative upper bound.
        let actual_stage = partial_stage_bytes(&layer_up_bytes, &layer_down_bytes, meta_experts, &chosen);
        if actual_stage < max_stage_bytes {
            let refined_budget = initial_expert_budget.saturating_add(max_stage_bytes - actual_stage);
            let (cand_chosen, cand_placed) = plan_partial_experts(
                &layer_routed_bytes, meta_experts, meta_loop_start, meta_loop_end, meta_passes, refined_budget,
            );
            let cand_stage = partial_stage_bytes(&layer_up_bytes, &layer_down_bytes, meta_experts, &cand_chosen);
            if cand_placed + cand_stage <= initial_expert_budget + max_stage_bytes {
                chosen = cand_chosen;
                placed_bytes = cand_placed;
            }
        }
        placed_expert_bytes = placed_bytes;
        partial_full_layers = chosen.iter().filter(|list| list.len() == meta_experts).count();

        // 2) Upload chosen routed experts (whole tensor for full layers, packed subset for partial layers).
        let upload_total = dense_bytes + placed_bytes;
        for tensor in &header.tensors {
            if !is_routed_expert_weight(&tensor.name) {
                continue;
            }
            let Some(il) = layer_index(&tensor.name) else { continue };
            if chosen[il].is_empty() {
                continue;
            }
            let buffer = if chosen[il].len() == meta_experts {
                gpu.upload_bytes(files.tensor(&tensor.name)?.data)?
            } else {
                // (a partial layer: its checked copy for the host first, the chosen experts packed from it)
                let copy = files.tensor_copy(&tensor.name)?;
                let per_expert = copy.len() / meta_experts;
                let mut packed = Vec::with_capacity(chosen[il].len() * per_expert);
                for &e in &chosen[il] {
                    packed.extend_from_slice(&copy[e * per_expert..(e + 1) * per_expert]);
                }
                host_copied.insert(tensor.name.clone(), copy);
                gpu.upload_bytes(&packed)?
            };
            let uploaded_len = if chosen[il].len() == meta_experts {
                tensor.bytes
            } else {
                (tensor.bytes / meta_experts as u64) * chosen[il].len() as u64
            };
            if let Some(entry) = tensors.get_mut(&tensor.name) {
                entry.pointer = buffer.base() as *const c_void;
            }
            buffers.push(buffer);
            done += uploaded_len;
            progress("load", done.min(upload_total), upload_total.max(1));
        }

        gpu.charge(ledger::EXPERTS);
        let (mut model, mut layers) = describe(&header, &tensors)?;
        for il in 0..meta_layers {
            if chosen[il].len() == meta_experts {
                continue;
            }
            let t = |suffix: &str| format!("blk.{il}.{suffix}");
            let layer = &mut layers[il];
            for (suffix, is_up) in [("ffn_gate_up_exps.weight", true), ("ffn_down_exps.weight", false)] {
                let name = t(suffix);
                let tensor_info = header.tensors.iter().find(|ti| ti.name == name)
                    .ok_or_else(|| format!("missing routed tensor {name}"))?;
                let per_expert = tensor_info.bytes as usize / meta_experts;
                let base = tensors.get(&name).map_or(std::ptr::null(), |dt| dt.pointer) as *const u8;
                let mut table = vec![std::ptr::null::<c_void>(); meta_experts];
                for (slot, &e) in chosen[il].iter().enumerate() {
                    table[e] = base.wrapping_add(slot * per_expert) as *const c_void;
                }
                let copy = match host_copied.remove(&name) {
                    Some(copy) => copy,
                    None => files.tensor_copy(&name)?,
                };
                let host_ptr = copy.as_ptr() as *const c_void;
                host_experts.push(copy);
                partial_tables.push(table);
                let ptr = partial_tables.last().unwrap().as_ptr();
                if is_up {
                    layer.gate_up_host = host_ptr;
                    layer.gate_up_experts = ptr;
                } else {
                    layer.down_host = host_ptr;
                    layer.down_experts = ptr;
                }
            }
            // (a scale tensor, F32, copied into floats: its pointer aligned as the CPU reads it)
            let mut scales = |name: String| -> Result<*const f32, String> {
                if !header.tensors.iter().any(|ti| ti.name == name) {
                    return Ok(std::ptr::null());
                }
                let bytes = files.tensor_copy(&name)?;
                let floats: Vec<f32> = bytes.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect();
                let pointer = floats.as_ptr();
                host_scales.push(floats);
                Ok(pointer)
            };
            layer.gate_up_scale_host = scales(t("ffn_gate_up_exps.scale"))?;
            layer.down_scale_host = scales(t("ffn_down_exps.scale"))?;
        }
        model.layer = layers.as_ptr();
        resident_experts = chosen;
        gpus.push(gpu);
        weights.push(buffers);
        described.push((model, layers));
    } else {
        for (index, &device) in devices.iter().enumerate() {
            let budget = settings.vram_bytes.get(index).copied().ok_or("no VRAM budget for a device")?;
            let mut gpu = Backend::new(device, budget)?;
            // (a batch's dense projections as GEMMs, and decode projections on the wide Q8/DP4A kernels)
            gpu.configure_gemm(16, false)?;
            gpu.wide_q8_decode()?;
            gpu.charge(ledger::WORK);
            let (mut buffers, mut tensors) = (Vec::new(), HashMap::new());
            for tensor in &header.tensors {
                let data = files.tensor(&tensor.name)?;
                let buffer = gpu.upload_bytes(data.data)?;
                gpu.charge(if is_routed_expert_weight(&tensor.name) { ledger::EXPERTS } else { ledger::WEIGHTS });
                tensors.insert(tensor.name.clone(), DeviceTensor { pointer: buffer.base() as *const c_void, kind: data.kind, dims: data.dims.iter().map(|&d| d as u64).collect() });
                buffers.push(buffer);
                done += tensor.bytes;
                progress("load", done, total * parts);
            }
            let (mut model, layers) = describe(&header, &tensors)?;
            model.layer = layers.as_ptr();
            gpus.push(gpu);
            weights.push(buffers);
            described.push((model, layers));
        }
    }
    let place_seconds = placing.elapsed().as_secs_f64();
    let (model, layers) = (&described[0].0, &described[0].1);
    let batch = if partial_mode {
        PARTIAL_BATCH
    } else {
        // (the batch by what each device's budget has left after its weights and, on two, its part's own copies of the output
        // projections and the experts' down laid out again: a part's share of those tensors' bytes)
        let relaid: u64 = if parts > 1 { full_relaid } else { 0 };
        let mut least = u64::MAX;
        for (index, gpu) in gpus.iter().enumerate() {
            let (used, budget) = gpu.memory()?;
            let ds_reserve = if index == 0 && dspark_files.is_some() { dspark::dspark_fixed_bytes(dspark_weights_bytes, BATCH) } else { 0 };
            let vis_res = if index == 0 { vision_reserve } else { 0 };
            least = least.min(budget.saturating_sub(used).saturating_sub(relaid).saturating_sub(ds_reserve).saturating_sub(vis_res));
        }
        batch_for(least)
    };
    // The engines with no context yet: everything else they take (and their link + DSpark fixed buffers) from the budgets first,
    // so what is left is the full-attention slots' K/V rows (plus DSpark layer 1's K/V rows on GPU 0).
    let mut made = Vec::new();
    for (index, gpu) in gpus.iter().enumerate() {
        let mut engine: *mut c_void = std::ptr::null_mut();
        // SAFETY: the model's pointers are this device's uploads (alive with `weights`) and mapped host shards (alive with `files`),
        // and `partial_tables` stays alive through this call while the engine copies the pointer tables.
        if unsafe { ffi::sd_ink_create_tp(gpu.handle(), &described[index].0, 0, batch as u64, 0, u64::MAX, index as u64, parts, &mut engine) } != 0 {
            let error = format!("Inkling-2-Mini's engine on GPU {}: {}", devices[index], straydog_gpu::last_error());
            // (the reason written before anything is released: the server reports the worker's last line)
            eprintln!("Straydog {error}");
            for (gpu, &engine) in gpus.iter().zip(&made) {
                // SAFETY: an engine made above, released once.
                unsafe { ffi::sd_ink_destroy(gpu.handle(), engine) };
            }
            return Err(error);
        }
        made.push(engine);
    }
    drop(partial_tables);
    gpus.iter_mut().for_each(|gpu| gpu.charge(ledger::WORK));
    let vocabulary = model.vocab_unpadded as usize;
    let hidden = model.hidden as usize;
    let (layer_count, expert_count) = (model.layers as usize, model.experts as usize);
    let state_per_position = position_bytes(model, layers);
    let rings = ring_bytes(model, layers, batch);
    let has_dspark = dspark_files.is_some();
    let verify_rows = if drafts_on && !partial_mode { dspark::MAX_VERIFY_ROWS } else { 1 };
    let fail = |error: String| {
        eprintln!("Straydog {error}");
        error
    };
    let drafter = match dspark_files {
        Some(ds_files) => {
            let d = dspark::InkDsparkDrafter::from_pinned(&mut gpus[0], made[0], ds_files, &header, 0)
                .map_err(|e| {
                    for (gpu, &engine) in gpus.iter().zip(&made) {
                        // SAFETY: engines made above, released on error.
                        unsafe { ffi::sd_ink_destroy(gpu.handle(), engine) };
                    }
                    fail(format!("Inkling-2-Mini DSpark: {e}"))
                })?;
            eprintln!("Straydog Inkling-2-Mini: DSpark drafter attached (block {}, max {} draft tokens)", d.max_draft() + 1, d.max_draft());
            Some(d)
        }
        None => None,
    };
    gpus[0].charge(ledger::DRAFTER);
    let mut placed: Contents = Default::default();
    for (layer, resident) in resident_experts.iter().enumerate().filter(|&(layer, _)| layer_routed_bytes[layer] > 0) {
        for expert in 0..meta_experts {
            (if resident.contains(&expert) { &mut placed.0 } else { &mut placed.1 }).push((layer, expert));
        }
    }
    let mut engines = Engines {
        drafter,
        vision,
        gpus,
        engines: made,
        _weights: weights,
        _layers: described.into_iter().map(|(_, layers)| layers).collect(),
        _host_experts: host_experts,
        _host_scales: host_scales,
        placed,
        position: 0,
        vocabulary,
        batch,
        verify_rows,
        last_verify_pos: 0,
        last_verify_len: 0,
        verify_started: None,
        checkpoints: CheckpointSlots::new(checkpoint_slots(), checkpoint_budget(settings.host_memory_bytes)),
        hidden,
        images: Vec::new(),
    };
    if parts > 1 {
        // SAFETY: the two live parts on their devices.
        if unsafe { ffi::sd_ink_link_tp(engines.gpus[0].handle(), engines.engines[0], engines.gpus[1].handle(), engines.engines[1]) } != 0 {
            return Err(fail(format!("Inkling-2-Mini's two parts could not be linked: {}", straydog_gpu::last_error())));
        }
    }
    engines.gpus.iter_mut().for_each(|gpu| gpu.charge(ledger::WORK));
    // The context the budgets have room for: each device's, as its engine counts it (accounting for DSpark layer 1 K/V on GPU 0),
    // the least of them, at most what was asked.
    let target_per_pos = (state_per_position / parts).max(1);
    let mut room = u64::MAX;
    for (index, (gpu, &engine)) in engines.gpus.iter().zip(&engines.engines).enumerate() {
        let mut positions = 0u64;
        // SAFETY: a live engine on its device and an out-parameter.
        if unsafe { ffi::sd_ink_room(gpu.handle(), engine, &mut positions) } != 0 {
            return Err(fail(format!("Inkling-2-Mini's room for context: {}", straydog_gpu::last_error())));
        }
        if index == 0 && (has_dspark || vision_reserve > 0) {
            let ds_pos = if has_dspark { dspark::dspark_position_bytes() } else { 0 };
            let avail_bytes = positions.saturating_mul(target_per_pos).saturating_sub(vision_reserve);
            positions = avail_bytes / (target_per_pos + ds_pos);
        }
        room = room.min(positions);
    }
    let context = settings.context.min(usize::try_from(room).unwrap_or(usize::MAX));
    if context < settings.context {
        eprintln!("Straydog Inkling-2-Mini: context {context} of the {} asked for (the full-attention slots' K/V rows in FP16, what the GPUs' \
                   budgets hold)", settings.context);
    }
    if context < settings.context.min(1024) {
        return Err(fail(format!("Inkling-2-Mini leaves room for {context} positions of context on these GPUs")));
    }
    for (gpu, &engine) in engines.gpus.iter().zip(&engines.engines) {
        // SAFETY: a live engine made with no context.
        if unsafe { ffi::sd_ink_set_context(gpu.handle(), engine, context as u64) } != 0 {
            return Err(fail(format!("Inkling-2-Mini's K/V rows for context {context}: {}", straydog_gpu::last_error())));
        }
    }
    engines.gpus.iter_mut().for_each(|gpu| gpu.charge(ledger::STATE));
    if let Some(ds) = engines.drafter.as_mut() {
        ds.set_context(context).map_err(|e| fail(format!("Inkling-2-Mini DSpark context {context}: {e}")))?;
    }
    engines.gpus[0].charge(ledger::DRAFTER);
    if partial_mode {
        let part_layers = layer_count - partial_full_layers;
        eprintln!(
            "Straydog Inkling-2-Mini: partial residency on GPU {}: {} full + {} partial layers ({:.2} of {:.2} GiB experts in VRAM, batch {}, context {})",
            devices[0],
            partial_full_layers,
            part_layers,
            placed_expert_bytes as f64 / f64::from(1u32 << 30),
            routed_bytes as f64 / f64::from(1u32 << 30),
            batch,
            context,
        );
    }
    let state_bytes = state_per_position * context as u64 + rings
        + if has_dspark { dspark::dspark_position_bytes() * context as u64 } else { 0 };
    // (a pass of a batch, a decode row, and a verify pass before the first request: the kernels loaded and the graphs captured)
    let warm = Instant::now();
    let mut logits = vec![0f32; vocabulary];
    let warm_len = if partial_mode { 16 } else { 64 };
    let rows = vec![END_MESSAGE; warm_len];
    let warm_run = (|| -> Result<(), String> {
        engines.pass(&rows, 0, logits.as_mut_ptr())?;
        if let Some(ds) = engines.drafter.as_mut() {
            ds.inject(engines.engines[0], 0, rows.len())?;
        }
        engines.pass(&rows[..1], rows.len(), logits.as_mut_ptr())?;
        if verify_rows > 1 {
            let mut vlogits = vec![0f32; verify_rows * vocabulary];
            engines.pass_verify(&rows[..verify_rows], rows.len() + 1, vlogits.as_mut_ptr())?;
        }
        Ok(())
    })();
    if let Err(error) = warm_run {
        return Err(fail(format!("Inkling-2-Mini's first pass failed at context {context}: {error}")));
    }
    <Engines as served::Engines>::reset(&mut engines);
    let warm_seconds = warm.elapsed().as_secs_f64();
    // (every weight is on a GPU or in the host's checked copies now: the mapping's pages leave the working set, so under Windows they count
    // as available again instead of sitting beside the copies; elsewhere they are the page cache's)
    let left = crate::host::leave_working_set(&files.tensor_ranges());
    if left > 0 {
        eprintln!("Straydog Inkling-2-Mini: {:.1} GiB of the model's mapped pages left the working set", left as f64 / f64::from(1u32 << 30));
    }
    let files: &'static Pinned = Box::leak(files);
    let mut placement = json!({
        "devices": devices,
        "tensor parallel": parts > 1,
        "context": context,
        "batch": batch,
        "weights": total,
        "dspark": has_dspark,
    });
    if partial_mode {
        if let Some(obj) = placement.as_object_mut() {
            obj.insert("partial".into(), json!(true));
            obj.insert("experts in vram".into(), json!(placed_expert_bytes));
            obj.insert("experts total".into(), json!(routed_bytes));
            obj.insert("full layers".into(), json!(partial_full_layers));
        }
    }
    Ok(Session::new(Placed {
        engines,
        files,
        vocabulary,
        layers: layer_count,
        experts: expert_count,
        context,
        batch,
        end: vec![END_SAMPLING],
        turn_start: Some(END_MESSAGE),
        root_end: vec![MESSAGE_USER],
        card: served::card(&header)?,
        placement,
        state_bytes,
        load_seconds: vec![("open".into(), open_seconds), ("place".into(), place_seconds), ("first pass".into(), warm_seconds)],
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn partial_planner_prioritizes_looped_layers_then_smallest_outer() {
        // 24 layers, looped 6..18 (12 layers x 540 MiB = 6.48 GiB), outer 12 layers (8 x 540 MiB, 4 x 1024 MiB)
        let mut sizes = vec![540u64 << 20; 24];
        for il in [0, 1, 22, 23] {
            sizes[il] = 1024u64 << 20;
        }
        let budget = 5500u64 << 20; // fits 10 whole looped layers + partial 11th
        let (chosen, placed) = plan_partial_experts(&sizes, 128, 6, 18, 3, budget);
        assert!(placed <= budget);
        let full_looped = (6..18).filter(|&il| chosen[il].len() == 128).count();
        assert_eq!(full_looped, 10);
        // No outer layer should get experts while looped layers are still incomplete.
        for il in (0..6).chain(18..24) {
            assert!(chosen[il].is_empty(), "outer layer {il} filled before looped layers");
        }
    }

    #[test]
    fn partial_planner_handles_zero_and_full_budgets() {
        let sizes = vec![512u64 << 20; 4];
        let (empty, bytes) = plan_partial_experts(&sizes, 128, 1, 3, 3, 0);
        assert_eq!(bytes, 0);
        assert!(empty.iter().all(|v| v.is_empty()));

        let (full, bytes) = plan_partial_experts(&sizes, 128, 1, 3, 3, 4 * (512u64 << 20));
        assert_eq!(bytes, 4 * (512u64 << 20));
        assert!(full.iter().all(|v| v.len() == 128));
        assert_eq!(partial_stage_bytes(&sizes, &sizes, 128, &full), 0);
    }

    #[test]
    fn partial_min_vram_fits_16gb_gpu_for_q4_and_q8() {
        let state_per_pos = 32u64 << 10; // 32 KiB/tok
        // UD-Q4_K_XL: dense ~1.69 GiB, max 1 layer ~1.01 GiB, 16K ctx
        let q4_min = partial_min_vram(1730 << 20, 1035 << 20, state_per_pos, 16_384);
        assert!(q4_min < 5 << 30, "q4 partial min {q4_min} should be < 5 GiB");
        // UD-Q8_K_XL: dense ~3.01 GiB, max 1 layer ~1.90 GiB, 16K ctx
        let q8_min = partial_min_vram(3082 << 20, 1946 << 20, state_per_pos, 16_384);
        assert!(q8_min < 7 << 30, "q8 partial min {q8_min} should be < 7 GiB");
    }

    #[test]
    fn snapshot_envelope_roundtrip_and_rejects_corrupt() {
        let snap = InkSnapshot {
            position: 42,
            parts: vec![vec![1, 2, 3, 4], vec![5, 6, 7]],
            dspark: Some(vec![9, 10]),
        };
        let encoded = snap.encode();
        let (parts, ds) = InkSnapshot::decode(&encoded, 2, true).expect("valid decode");
        assert_eq!(parts, vec![&[1u8, 2, 3, 4][..], &[5u8, 6, 7][..]]);
        assert_eq!(ds, Some(&[9u8, 10][..]));
        // Wrong part count, wrong dspark flag, truncated, or trailing byte all rejected.
        assert!(InkSnapshot::decode(&encoded, 1, true).is_err());
        assert!(InkSnapshot::decode(&encoded, 2, false).is_err());
        assert!(InkSnapshot::decode(&encoded[..encoded.len() - 1], 2, true).is_err());
        let mut extra = encoded.clone();
        extra.push(0);
        assert!(InkSnapshot::decode(&extra, 2, true).is_err());
    }

    #[test]
    fn gather_pass_images_fast_paths_text_and_maps_spans_across_chunks() {
        let hidden = 4usize;
        // Text-only chunk returns Ok(None) with no work.
        assert!(gather_pass_images(&[], hidden, &[10, 20, 30], 0).unwrap().is_none());

        let img_tok = crate::vision::IMAGE_TOKEN;
        let span_a = std::sync::Arc::new(vec![
            1.0, 2.0, 3.0, 4.0, // pos 2
            5.0, 6.0, 7.0, 8.0, // pos 3
        ]);
        let span_b = std::sync::Arc::new(vec![
            9.0, 10.0, 11.0, 12.0, // pos 6
        ]);
        let spans = vec![(2usize, span_a), (6usize, span_b)];
        // Chunk covering positions 3..8: contains second row of span_a (at row 0) and span_b (at row 3).
        let chunk = [img_tok + 1, 42, 43, img_tok + 99, 44];
        let (sanitized, rows, vecs) = gather_pass_images(&spans, hidden, &chunk, 3).unwrap().unwrap();
        assert_eq!(sanitized, vec![IMAGE_PLACEHOLDER, 42, 43, IMAGE_PLACEHOLDER, 44]);
        assert_eq!(rows, vec![0, 3]);
        assert_eq!(vecs, vec![5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0]);

        // Missing image span is refused cleanly before GPU launch.
        let err = gather_pass_images(&spans, hidden, &[img_tok], 5).unwrap_err();
        assert!(err.contains("position 5"), "{err}");
    }

    #[test]
    fn partial_context_first_reserves_up_to_131k_and_vision_before_experts() {
        let state_per_pos = 32u64 << 10; // 32 KiB/tok (8 full slots x 8 kv_heads x 128 x FP16 K/V)
        let dense = 1736u64 << 20;       // UD-Q4_K_XL dense (~1.695 GiB)
        let max_stage = 1033u64 << 20;   // UD-Q4_K_XL max layer routed (~1.009 GiB)
        let budget_975 = (975u64 << 30) / 100; // 9.75 GiB (16 GB desktop GPU under auto)

        // 1) Explicit 1M context is capped at 131,072 (4.0 GiB K/V), leaving ~2.1 GiB for experts.
        let (ctx_131k, exp_131k) = partial_context_and_expert_budget(
            budget_975, dense, max_stage, 0, state_per_pos, 1 << 20, 1024,
        ).expect("131K fits on 9.75 GiB");
        assert_eq!(ctx_131k, PARTIAL_CONTEXT_CAP);
        assert!(exp_131k > (2000u64 << 20) && exp_131k < (2300u64 << 20), "exp_131k={exp_131k}");

        // 2) Reserving 350 MiB for the vision encoder deducts exactly 350 MiB from expert budget while keeping 131K context.
        let vis = 350u64 << 20;
        let (ctx_vis, exp_vis) = partial_context_and_expert_budget(
            budget_975, dense, max_stage, vis, state_per_pos, 1 << 20, 1024,
        ).expect("131K + 350 MiB vision fits on 9.75 GiB");
        assert_eq!(ctx_vis, PARTIAL_CONTEXT_CAP);
        assert_eq!(exp_131k - exp_vis, vis);

        // 3) Tight 6.0 GiB budget cannot hold 131K even with 0 experts: drops experts to 0 FIRST, then shrinks context smoothly.
        let budget_6g = 6u64 << 30;
        let (ctx_tight, exp_tight) = partial_context_and_expert_budget(
            budget_6g, dense, max_stage, vis, state_per_pos, 1 << 20, 1024,
        ).expect("tight budget degrades context after 0 experts");
        assert_eq!(exp_tight, 0);
        assert!(ctx_tight >= 60_000 && ctx_tight < PARTIAL_CONTEXT_CAP, "ctx_tight={ctx_tight}");

        // 4) Budget smaller than fixed + min_context is rejected.
        assert!(partial_context_and_expert_budget(3u64 << 30, dense, max_stage, 0, state_per_pos, 1 << 20, 1024).is_none());
    }
}
