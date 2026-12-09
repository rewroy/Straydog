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
use crate::gpu::Backend;
use crate::ops::Buffer;
use crate::pinned::Pinned;

pub mod dspark;

/// The GGUF architecture.
pub const ARCHITECTURE: &str = "inkling2_loop";
/// The token that ends a reply (`<|content_model_end_sampling|>`), and the one that ends a message.
pub const END_SAMPLING: u32 = 200006;
pub const END_MESSAGE: u32 = 200010;
/// Rows a pass reads at most: 8192 where every device has 8 GiB or more left after the weights (an 8.7K-token read 6% faster on an
/// R9700 than in 2048-row batches, ~4.5 GiB more of pass buffers), else 2048.
pub const BATCH: usize = 8192;
pub const SMALL_BATCH: usize = 2048;

/// The batch for the least VRAM a device has left after its weights.
pub fn batch_for(left: u64) -> usize {
    if left >= 8 << 30 { BATCH } else { SMALL_BATCH }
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
    gpus: Vec<Backend>,
    engines: Vec<*mut c_void>,
    _weights: Vec<Vec<Buffer>>,
    _layers: Vec<Vec<ffi::sd_ink_layer>>,
    position: usize,
    vocabulary: usize,
    batch: usize,
    verify_rows: usize,
    last_verify_pos: usize,
    last_verify_len: usize,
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
    fn forward(&mut self, tokens: &[u32]) -> Result<Vec<f32>, String> {
        let mut logits = vec![0f32; self.vocabulary];
        let chunks = tokens.len().div_ceil(self.batch);
        for (index, chunk) in tokens.chunks(self.batch).enumerate() {
            // (the last batch's logits only: the earlier ones go on without waiting for the device)
            let out = if index + 1 == chunks { logits.as_mut_ptr() } else { std::ptr::null_mut() };
            let chunk_pos = self.position;
            self.pass(chunk, chunk_pos, out)?;
            if let Some(drafter) = self.drafter.as_mut() {
                drafter.inject(self.engines[0], chunk_pos, chunk.len())?;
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
            drafter.record_verified(keep.saturating_sub(1));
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

    fn settle(&mut self) -> Result<(), String> {
        Ok(())
    }
}

/// Open the bundle in `root` (trees from `data_dir`) and place it on the devices of `settings`: one, or the first two as
/// tensor-parallel halves of every layer slot (each with every weight; its halves of the output projection and the experts' down
/// laid out on it again).
pub fn place(root: &Path, id: bundle::Id, data_dir: &Path, settings: &Settings, progress: &(dyn Fn(&str, u64, u64) + Sync))
    -> Result<Session<Engines>, String> {
    let started = Instant::now();
    let pins = bundle::on_demand(id)?;
    let files = Pinned::open(root, data_dir, &pins)?;
    let drafts_on = std::env::var_os("INK_DRAFTS").is_none_or(|value| value != "0");
    let dspark_on = drafts_on && std::env::var_os("INK_DSPARK").is_none_or(|value| value != "0");
    let dspark_files = if dspark_on {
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
    let open_seconds = started.elapsed().as_secs_f64();
    let header = files.header.clone();
    let devices: Vec<usize> = if settings.devices.is_empty() { vec![0] } else { settings.devices.iter().copied().take(2).collect() };
    let parts = devices.len() as u64;
    let total: u64 = header.tensors.iter().map(|tensor| tensor.bytes).sum();
    let placing = Instant::now();
    let (mut gpus, mut weights, mut described, mut done) = (Vec::new(), Vec::new(), Vec::new(), 0u64);
    for (index, &device) in devices.iter().enumerate() {
        let budget = settings.vram_bytes.get(index).copied().ok_or("no VRAM budget for a device")?;
        let mut gpu = Backend::new(device, budget)?;
        // (a batch's dense projections as GEMMs, and decode projections on the wide Q8/DP4A kernels)
        gpu.configure_gemm(16, false)?;
        gpu.wide_q8_decode()?;
        let (mut buffers, mut tensors) = (Vec::new(), HashMap::new());
        for tensor in &header.tensors {
            let data = files.tensor(&tensor.name)?;
            let buffer = gpu.upload_bytes(data.data)?;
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
    let place_seconds = placing.elapsed().as_secs_f64();
    let (model, layers) = (&described[0].0, &described[0].1);
    // (the batch by what each device's budget has left after its weights and, on two, its part's own copies of the output
    // projections and the experts' down laid out again: a part's share of those tensors' bytes)
    let relaid: u64 = if parts > 1 {
        header.tensors.iter().filter(|tensor| tensor.name.ends_with(".attn_output.weight") || tensor.name.ends_with(".ffn_down_exps.weight"))
            .map(|tensor| tensor.bytes).sum::<u64>() / parts
    } else {
        0
    };
    let mut least = u64::MAX;
    for (index, gpu) in gpus.iter().enumerate() {
        let (used, budget) = gpu.memory()?;
        let ds_reserve = if index == 0 && dspark_files.is_some() { dspark::dspark_fixed_bytes(dspark_weights_bytes, BATCH) } else { 0 };
        least = least.min(budget.saturating_sub(used).saturating_sub(relaid).saturating_sub(ds_reserve));
    }
    let batch = batch_for(least);
    // The engines with no context yet: everything else they take (and their link + DSpark fixed buffers) from the budgets first,
    // so what is left is the full-attention slots' K/V rows (plus DSpark layer 1's K/V rows on GPU 0).
    let mut made = Vec::new();
    for (index, gpu) in gpus.iter().enumerate() {
        let mut engine: *mut c_void = std::ptr::null_mut();
        // SAFETY: the model's pointers are this device's uploads, alive with `weights`.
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
    let vocabulary = model.vocab_unpadded as usize;
    let (layer_count, expert_count) = (model.layers as usize, model.experts as usize);
    let state_per_position = position_bytes(model, layers);
    let rings = ring_bytes(model, layers, batch);
    let has_dspark = dspark_files.is_some();
    let verify_rows = if drafts_on { dspark::MAX_VERIFY_ROWS } else { 1 };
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
    let mut engines = Engines {
        drafter,
        gpus,
        engines: made,
        _weights: weights,
        _layers: described.into_iter().map(|(_, layers)| layers).collect(),
        position: 0,
        vocabulary,
        batch,
        verify_rows,
        last_verify_pos: 0,
        last_verify_len: 0,
    };
    if parts > 1 {
        // SAFETY: the two live parts on their devices.
        if unsafe { ffi::sd_ink_link_tp(engines.gpus[0].handle(), engines.engines[0], engines.gpus[1].handle(), engines.engines[1]) } != 0 {
            return Err(fail(format!("Inkling-2-Mini's two parts could not be linked: {}", straydog_gpu::last_error())));
        }
    }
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
        if index == 0 && has_dspark {
            let ds_pos = dspark::dspark_position_bytes();
            let avail_bytes = positions.saturating_mul(target_per_pos);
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
        return Err(fail(format!("Inkling-2-Mini leaves room for {context} positions of context on these GPUs: it runs whole in VRAM")));
    }
    for (gpu, &engine) in engines.gpus.iter().zip(&engines.engines) {
        // SAFETY: a live engine made with no context.
        if unsafe { ffi::sd_ink_set_context(gpu.handle(), engine, context as u64) } != 0 {
            return Err(fail(format!("Inkling-2-Mini's K/V rows for context {context}: {}", straydog_gpu::last_error())));
        }
    }
    if let Some(ds) = engines.drafter.as_mut() {
        ds.set_context(context).map_err(|e| fail(format!("Inkling-2-Mini DSpark context {context}: {e}")))?;
    }
    let state_bytes = state_per_position * context as u64 + rings
        + if has_dspark { dspark::dspark_position_bytes() * context as u64 } else { 0 };
    // (a pass of a batch, a decode row, and a verify pass before the first request: the kernels loaded and the graphs captured)
    let warm = Instant::now();
    let mut logits = vec![0f32; vocabulary];
    let rows = [END_MESSAGE; 64];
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
    let files: &'static Pinned = Box::leak(Box::new(files));
    Ok(Session::new(Placed {
        engines,
        files,
        vocabulary,
        layers: layer_count,
        experts: expert_count,
        context,
        batch,
        end: vec![END_SAMPLING],
        turn_start: None,
        root_end: None,
        card: served::card(&header)?,
        placement: json!({"devices": devices, "tensor parallel": parts > 1, "context": context, "batch": batch, "weights": total,
                          "dspark": has_dspark}),
        state_bytes,
        load_seconds: vec![("open".into(), open_seconds), ("place".into(), place_seconds), ("first pass".into(), warm_seconds)],
    }))
}
