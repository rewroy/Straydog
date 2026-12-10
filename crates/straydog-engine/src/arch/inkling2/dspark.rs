//! Inkling-2-Mini DSpark speculative drafter (`dflash` + recurrent Markov head):
//! validates the 58-tensor GGUF layout (`dspark-Inkling-2-Mini-Q8_0.gguf`), uploads weights to GPU 0,
//! captures target hidden states at `target_layers = [5, 23, 41, 48]`, and drafts up to 7 tokens per step.

use std::collections::HashMap;
use std::ffi::c_void;
use std::path::Path;
use std::time::Instant;

use straydog_gguf::{Metadata, ModelHeader};
use straydog_gpu::ffi;

use super::DeviceTensor;
use crate::arch::served::{Draw, Proposal};
use crate::arch::Tensors;
use crate::gpu::Backend;
use crate::ops::Buffer;
use crate::pinned::Pinned;

/// Maximum tokens verified in one Inkling-2-Mini verify pass (1 anchor + up to 7 draft tokens).
pub const MAX_VERIFY_ROWS: usize = 8;
/// Maximum draft tokens proposed per DSpark step (`block_size - 1`).
pub const MAX_DRAFT_TOKENS: usize = 7;

/// Per-position VRAM bytes of the DSpark drafter's full-attention layer (layer 1 K + V in FP16, GPU 0 only).
pub const fn dspark_position_bytes() -> u64 {
    2 * 8 * 128 * 2 // 4096 bytes/position
}

/// Fixed VRAM bytes of the DSpark drafter on GPU 0 (weights + SWA rings + scratch + target taps).
pub fn dspark_fixed_bytes(weights_bytes: u64, batch: usize) -> u64 {
    let taps = 4 * (batch as u64) * 2304 * 2;
    let swa_and_scratch: u64 = 128 << 20;
    weights_bytes + taps + swa_and_scratch
}

/// Validate and describe the DSpark drafter GGUF tensors already uploaded to GPU 0.
pub fn describe(
    header: &ModelHeader,
    target: &ModelHeader,
    tensors: &HashMap<String, DeviceTensor>,
) -> Result<(ffi::sd_ink_dspark_model, Vec<ffi::sd_ink_dspark_layer>), String> {
    if header.architecture != "dflash" {
        return Err(format!("Inkling DSpark expects architecture dflash, found {}", header.architecture));
    }
    let key = |name: &str| -> Result<&Metadata, String> {
        header.metadata.get(&format!("dflash.{name}")).ok_or_else(|| format!("DSpark GGUF missing dflash.{name}"))
    };
    let integer = |name: &str| -> Result<u64, String> {
        key(name)?.integer().and_then(|v| u64::try_from(v).ok()).ok_or_else(|| format!("dflash.{name} is not a count"))
    };
    let float = |name: &str| -> Result<f32, String> {
        key(name)?.float().map(|v| v as f32).ok_or_else(|| format!("dflash.{name} is not a number"))
    };

    let layers = integer("block_count")? as usize;
    let hidden = integer("embedding_length")?;
    let heads = integer("attention.head_count")?;
    let kv_heads = integer("attention.head_count_kv")?;
    let head_dim = integer("attention.key_length")?;
    let ffn = integer("feed_forward_length")?;
    let block_size = integer("block_size")?;
    let swa_window = integer("attention.sliding_window")?;
    let eps = float("attention.layer_norm_rms_epsilon")?;
    let rope_theta = float("rope.freq_base")?;
    let softcap = float("final_logit_softcapping")?;

    let target_vocab = target
        .metadata
        .get("inkling2_loop.vocab_size_unpadded")
        .and_then(Metadata::integer)
        .and_then(|v| u64::try_from(v).ok())
        .ok_or("target GGUF missing inkling2_loop.vocab_size_unpadded")?;
    let draft_vocab = header
        .metadata
        .get("tokenizer.ggml.tokens")
        .and_then(Metadata::array)
        .map(<[_]>::len)
        .ok_or("DSpark GGUF missing tokenizer.ggml.tokens")? as u64;
    if draft_vocab != target_vocab {
        return Err(format!("DSpark vocabulary {draft_vocab} does not match Inkling target {target_vocab}"));
    }

    let has_markov = key("has_markov_context")?.integer().unwrap_or(0) != 0
        || matches!(key("has_markov_context")?, Metadata::Bool(true));
    if !has_markov {
        return Err("Inkling DSpark requires dflash.has_markov_context = true".into());
    }
    let sample_from_anchor = key("sample_from_anchor")?.integer().unwrap_or(0) != 0
        || matches!(key("sample_from_anchor")?, Metadata::Bool(true));
    if sample_from_anchor {
        return Err("Inkling DSpark expects dflash.sample_from_anchor = false".into());
    }

    let swa_pattern: Vec<bool> = key("attention.sliding_window_pattern")?
        .array()
        .ok_or("DSpark missing sliding_window_pattern")?
        .iter()
        .map(|v| matches!(v, Metadata::Bool(true)) || v.integer().unwrap_or(0) != 0)
        .collect();
    if swa_pattern.len() != layers {
        return Err(format!("DSpark sliding_window_pattern length {} != block_count {layers}", swa_pattern.len()));
    }
    let taps_vec: Vec<u64> = key("target_layers")?
        .array()
        .ok_or("DSpark missing target_layers")?
        .iter()
        .map(|v| v.integer().and_then(|x| u64::try_from(x).ok()).ok_or("invalid target_layers entry"))
        .collect::<Result<_, _>>()?;
    if taps_vec.len() != 4 {
        return Err(format!("Inkling DSpark expects 4 target_layers, found {}", taps_vec.len()));
    }
    let mut target_layers = [0u64; 4];
    target_layers.copy_from_slice(&taps_vec);

    let req = |name: &str| -> Result<&DeviceTensor, String> {
        tensors.get(name).ok_or_else(|| format!("DSpark GGUF missing required tensor {name}"))
    };
    let floats = |name: &str| -> Result<*const f32, String> { Ok(req(name)?.pointer as *const f32) };
    let matrix = |name: &str| -> Result<ffi::sd_ink_matrix, String> {
        let t = req(name)?;
        Ok(ffi::sd_ink_matrix {
            data: t.pointer,
            rows: t.dims.get(1).copied().unwrap_or(1),
            cols: t.dims[0],
            kind: t.kind as i32,
        })
    };

    let markov_w1 = matrix("markov_w1.weight")?;
    let markov_rank = markov_w1.cols;

    let mut plan = Vec::with_capacity(layers);
    for il in 0..layers {
        let t = |suffix: &str| format!("blk.{il}.{suffix}");
        plan.push(ffi::sd_ink_dspark_layer {
            ctx_mix: floats(&t("ctx_mix.weight"))?,
            ctx_norm: floats(&t("ctx_norm.weight"))?,
            k_ctx: matrix(&t("attn_k_ctx.weight"))?,
            v_ctx: matrix(&t("attn_v_ctx.weight"))?,
            k_ctx_norm: floats(&t("attn_k_ctx_norm.weight"))?,
            attn_norm: floats(&t("attn_norm.weight"))?,
            q: matrix(&t("attn_q.weight"))?,
            k: matrix(&t("attn_k.weight"))?,
            v: matrix(&t("attn_v.weight"))?,
            out: matrix(&t("attn_output.weight"))?,
            q_norm: floats(&t("attn_q_norm.weight"))?,
            k_norm: floats(&t("attn_k_norm.weight"))?,
            ffn_norm: floats(&t("ffn_norm.weight"))?,
            gate: matrix(&t("ffn_gate.weight"))?,
            up: matrix(&t("ffn_up.weight"))?,
            down: matrix(&t("ffn_down.weight"))?,
            swa: i32::from(swa_pattern[il]),
        });
    }

    let model = ffi::sd_ink_dspark_model {
        layers: layers as u64,
        hidden,
        heads,
        kv_heads,
        head_dim,
        ffn,
        block_size,
        markov_rank,
        vocab_unpadded: target_vocab,
        swa_window,
        target_layers,
        eps,
        rope_theta,
        softcap,
        token_embd_norm: floats("token_embd_norm.weight")?,
        mask_embd: floats("mask_embd.weight")?,
        output_norm: floats("output_norm.weight")?,
        markov_ctx_mix: floats("markov_ctx_mix.weight")?,
        markov_ctx_norm: floats("markov_ctx_norm.weight")?,
        joint_proj: matrix("joint_proj.weight")?,
        joint_proj_bias: floats("joint_proj.bias")?,
        markov_w1,
        markov_w2: matrix("markov_w2.weight")?,
        markov_w2_bias: floats("markov_w2.bias")?,
        layer: plan.as_ptr(),
    };
    Ok((model, plan))
}

/// Live Inkling-2-Mini DSpark drafter placed on GPU 0 alongside the target engine.
pub struct InkDsparkDrafter {
    handle: *mut c_void,
    drafter: *mut c_void,
    _weights: Vec<Buffer>,
    _layers: Vec<ffi::sd_ink_dspark_layer>,
    _pinned: Option<Pinned>,
    vocabulary: usize,
    max_draft: usize,
    runs: usize,
    widths: Vec<usize>,
    draft_ms: f64,
    last_drafted: bool,
    policy: AdaptivePolicy,
}

/// Cost-aware adaptive drafting policy: pauses DSpark when recent acceptance drops below
/// break-even (`~2.15` accepted drafts per 7-token step) and periodically probes with width 3
/// so low-acceptance domains (e.g., Japanese prose) run at near-baseline decode speed while
/// immediately resuming full width on code/English segments.
struct AdaptivePolicy {
    enabled: bool,
    ewma_accept: f32,
    runs_since_resume: u32,
    streak_low: u32,
    pause_left: u32,
    cooldown: u32,
    probing: bool,
}

impl AdaptivePolicy {
    const INITIAL_EWMA: f32 = 2.8;
    const BREAK_EVEN: f32 = 2.15;
    const INITIAL_COOLDOWN: u32 = 32;
    const MAX_COOLDOWN: u32 = 128;
    const PROBE_WIDTH: usize = 3;

    fn new(enabled: bool) -> Self {
        Self {
            enabled,
            ewma_accept: Self::INITIAL_EWMA,
            runs_since_resume: 0,
            streak_low: 0,
            pause_left: 0,
            cooldown: Self::INITIAL_COOLDOWN,
            probing: false,
        }
    }

    fn reset(&mut self) {
        self.ewma_accept = Self::INITIAL_EWMA;
        self.runs_since_resume = 0;
        self.streak_low = 0;
        self.pause_left = 0;
        self.cooldown = Self::INITIAL_COOLDOWN;
        self.probing = false;
    }

    /// Decide draft width for the next step (`0` means skip drafting and let target run 1-token decode / N-gram).
    fn next_width(&mut self, max_allowed: usize) -> usize {
        if !self.enabled {
            return max_allowed;
        }
        if self.pause_left > 0 {
            self.pause_left -= 1;
            if self.pause_left == 0 {
                self.probing = true;
            }
            return 0;
        }
        if self.probing {
            max_allowed.min(Self::PROBE_WIDTH)
        } else {
            max_allowed
        }
    }

    fn observe(&mut self, accepted_drafts: usize) {
        if !self.enabled {
            return;
        }
        if self.probing {
            self.probing = false;
            if accepted_drafts >= 2 {
                self.ewma_accept = Self::INITIAL_EWMA;
                self.runs_since_resume = 1;
                self.streak_low = 0;
                self.cooldown = Self::INITIAL_COOLDOWN;
            } else {
                self.pause_left = self.cooldown;
                self.cooldown = self.cooldown.saturating_mul(2).min(Self::MAX_COOLDOWN);
            }
        } else {
            self.runs_since_resume += 1;
            self.ewma_accept = 0.70 * self.ewma_accept + 0.30 * (accepted_drafts as f32);
            if accepted_drafts <= 1 {
                self.streak_low += 1;
            } else {
                self.streak_low = 0;
            }
            if accepted_drafts >= 3 {
                self.cooldown = Self::INITIAL_COOLDOWN;
            }
            if self.streak_low >= 3 || (self.runs_since_resume >= 4 && self.ewma_accept < Self::BREAK_EVEN) {
                self.pause_left = self.cooldown;
                self.streak_low = 0;
                self.runs_since_resume = 0;
            }
        }
    }
}

// SAFETY: accessed only from the single session thread that owns the parent `Engines`.
unsafe impl Send for InkDsparkDrafter {}

impl InkDsparkDrafter {
    /// Place a DSpark drafter from an authenticated [`Pinned`] file on GPU 0.
    pub fn from_pinned(
        gpu: &mut Backend,
        target_engine: *mut c_void,
        files: Pinned,
        target_header: &ModelHeader,
        context: usize,
    ) -> Result<Self, String> {
        let header = files.header.clone();
        let mut buffers = Vec::with_capacity(header.tensors.len());
        let mut tensors = HashMap::with_capacity(header.tensors.len());
        for tensor in &header.tensors {
            let data = files.tensor(&tensor.name)?;
            let buf = gpu.upload_bytes(data.data)?;
            tensors.insert(
                tensor.name.clone(),
                DeviceTensor {
                    pointer: buf.base() as *const c_void,
                    kind: data.kind,
                    dims: data.dims.iter().map(|&d| d as u64).collect(),
                },
            );
            buffers.push(buf);
        }
        Self::create(gpu, target_engine, &header, target_header, buffers, tensors, Some(files), context)
    }

    /// Place a DSpark drafter directly from a local GGUF file path (for CLI examples / tests).
    pub fn from_file(
        gpu: &mut Backend,
        target_engine: *mut c_void,
        path: &Path,
        target_header: &ModelHeader,
        context: usize,
    ) -> Result<Self, String> {
        let file = std::fs::File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
        let header = straydog_gguf::inspect(&mut std::io::BufReader::new(&file)).map_err(|e| e.to_string())?;
        // SAFETY: read-only mapping of a model file this process does not mutate.
        let map = unsafe { memmap2::Mmap::map(&file) }.map_err(|e| e.to_string())?;
        let mut buffers = Vec::with_capacity(header.tensors.len());
        let mut tensors = HashMap::with_capacity(header.tensors.len());
        for tensor in &header.tensors {
            let bytes = &map[tensor.offset as usize..(tensor.offset + tensor.bytes) as usize];
            let buf = gpu.upload_bytes(bytes)?;
            tensors.insert(
                tensor.name.clone(),
                DeviceTensor {
                    pointer: buf.base() as *const c_void,
                    kind: tensor.quant_type,
                    dims: tensor.dimensions.clone(),
                },
            );
            buffers.push(buf);
        }
        Self::create(gpu, target_engine, &header, target_header, buffers, tensors, None, context)
    }

    #[allow(clippy::too_many_arguments)]
    fn create(
        gpu: &Backend,
        target_engine: *mut c_void,
        header: &ModelHeader,
        target_header: &ModelHeader,
        buffers: Vec<Buffer>,
        tensors: HashMap<String, DeviceTensor>,
        pinned: Option<Pinned>,
        context: usize,
    ) -> Result<Self, String> {
        let (mut model, layers) = describe(header, target_header, &tensors)?;
        model.layer = layers.as_ptr();
        let max_draft = (model.block_size as usize).saturating_sub(1);
        let vocabulary = model.vocab_unpadded as usize;
        let mut drafter: *mut c_void = std::ptr::null_mut();
        // SAFETY: `model` and `layers` are valid for the duration of `sd_ink_dspark_create`, and `_weights` stays alive in `Self`.
        let status = unsafe {
            ffi::sd_ink_dspark_create(gpu.handle(), target_engine, &model, context as u64, &mut drafter)
        };
        if status != 0 {
            return Err(straydog_gpu::last_error().to_string());
        }
        Ok(Self {
            handle: gpu.handle(),
            drafter,
            _weights: buffers,
            _layers: layers,
            _pinned: pinned,
            vocabulary,
            max_draft,
            runs: 0,
            widths: vec![0; max_draft + 1],
            draft_ms: 0.0,
            last_drafted: false,
            policy: AdaptivePolicy::new(std::env::var_os("INK_DSPARK_FIXED").is_none()),
        })
    }

    /// Allocate full-attention layer K/V cache for `context` positions when created with `context == 0`.
    pub fn set_context(&mut self, context: usize) -> Result<(), String> {
        // SAFETY: live handle & drafter made with context == 0.
        let status = unsafe { ffi::sd_ink_dspark_set_context(self.handle, self.drafter, context as u64) };
        if status != 0 {
            return Err(straydog_gpu::last_error().to_string());
        }
        Ok(())
    }

    /// Maximum draft tokens this drafter produces per step.
    pub fn max_draft(&self) -> usize {
        self.max_draft
    }

    /// Forget drafter context history on sequence reset.
    pub fn reset(&mut self) {
        // SAFETY: live handle & drafter.
        unsafe { ffi::sd_ink_dspark_reset(self.handle, self.drafter) };
        self.last_drafted = false;
        self.policy.reset();
    }

    /// Ingest `rows` committed tokens starting at `position` from `target_engine`'s captured taps.
    pub fn inject(&mut self, target_engine: *mut c_void, position: usize, rows: usize) -> Result<(), String> {
        if rows == 0 {
            return Ok(());
        }
        // SAFETY: live handle, drafter, and target engine on GPU 0.
        let status = unsafe {
            ffi::sd_ink_dspark_inject(self.handle, self.drafter, target_engine, position as u64, rows as u64)
        };
        if status != 0 {
            return Err(straydog_gpu::last_error().to_string());
        }
        Ok(())
    }

    /// Propose up to `max` tokens after `anchor` at `anchor_pos` (greedy when `draw` is `None`, else drawn from softmax).
    #[allow(clippy::too_many_arguments)]
    pub fn draft(
        &mut self,
        target_engine: *mut c_void,
        peer: Option<(*mut c_void, *mut c_void)>,
        anchor: u32,
        anchor_pos: usize,
        max: usize,
        draw: Option<Draw>,
    ) -> Result<Option<Proposal>, String> {
        let want = self.policy.next_width(max.min(self.max_draft));
        if want == 0 || anchor_pos == 0 {
            return Ok(None);
        }
        let (peer_handle, peer_engine) = peer.unwrap_or((std::ptr::null_mut(), std::ptr::null_mut()));
        let (inv_temp, seed) = draw.map_or((0.0f32, 0u64), |d| (d.inverse_temperature, d.seed));
        let mut raw_tokens = [0i32; MAX_DRAFT_TOKENS];
        let mut raw_probs = [0f32; MAX_DRAFT_TOKENS];
        let mut count = 0u64;
        let started = Instant::now();
        // SAFETY: live engines and output buffers of length >= `want`.
        let status = unsafe {
            ffi::sd_ink_dspark_draft(
                self.handle,
                self.drafter,
                target_engine,
                peer_handle,
                peer_engine,
                anchor,
                anchor_pos as u64,
                want as u64,
                inv_temp,
                seed,
                raw_tokens.as_mut_ptr(),
                if draw.is_some() { raw_probs.as_mut_ptr() } else { std::ptr::null_mut() },
                &mut count,
            )
        };
        if status != 0 {
            return Err(straydog_gpu::last_error().to_string());
        }
        self.draft_ms += 1e3 * started.elapsed().as_secs_f64();
        let n = (count as usize).min(want);
        if n == 0 {
            return Ok(None);
        }
        let mut tokens = Vec::with_capacity(n);
        for &tok in &raw_tokens[..n] {
            if tok < 0 || (tok as usize) >= self.vocabulary {
                break;
            }
            tokens.push(tok as u32);
        }
        if tokens.is_empty() {
            return Ok(None);
        }
        let probabilities = if draw.is_some() { raw_probs[..tokens.len()].to_vec() } else { Vec::new() };
        self.runs += 1;
        self.last_drafted = true;
        Ok(Some(Proposal { tokens, probabilities }))
    }

    /// Record how many drafted tokens were accepted after `verify` + `rewind`.
    pub fn record_verified(&mut self, accepted_drafts: usize) {
        if std::mem::take(&mut self.last_drafted) {
            let bucket = accepted_drafts.min(self.max_draft);
            self.widths[bucket] += 1;
            self.policy.observe(accepted_drafts);
        }
    }

    /// Read back the softcapped logits row of a rejected drawn draft token.
    pub fn drawn_row(&self, slot: usize, into: &mut Vec<f32>) -> Result<(), String> {
        into.resize(self.vocabulary, 0.0);
        // SAFETY: live handle & drafter; `into` holds `vocabulary` floats.
        let status = unsafe { ffi::sd_ink_dspark_drawn_row(self.handle, self.drafter, slot as u64, into.as_mut_ptr()) };
        if status != 0 {
            return Err(straydog_gpu::last_error().to_string());
        }
        Ok(())
    }

    /// Take and reset draft statistics `(runs, accepted_histogram, draft_ms)` for session metrics.
    pub fn take_stats(&mut self) -> (usize, Vec<usize>, f64) {
        let runs = std::mem::take(&mut self.runs);
        let widths = std::mem::replace(&mut self.widths, vec![0; self.max_draft + 1]);
        let ms = std::mem::take(&mut self.draft_ms);
        (runs, widths, ms)
    }

    /// Exact byte length of a drafter sequence-state snapshot at `position`.
    pub fn snapshot_bytes(&self, position: usize) -> Result<u64, String> {
        let mut bytes = 0u64;
        // SAFETY: live drafter and valid out-parameter.
        let status = unsafe { ffi::sd_ink_dspark_snapshot_bytes(self.drafter, position as u64, &mut bytes) };
        if status != 0 {
            return Err(straydog_gpu::last_error().to_string());
        }
        Ok(bytes)
    }

    /// Copy the drafter's sequence state at `position` (`frnn` ring + SWA/full K/V caches) into host bytes.
    pub fn snapshot_save(&self, position: usize) -> Result<Vec<u8>, String> {
        let need = self.snapshot_bytes(position)? as usize;
        let mut out = vec![0u8; need];
        // SAFETY: live handle & drafter, `out` has length `need`.
        let status = unsafe {
            ffi::sd_ink_dspark_snapshot_save(self.handle, self.drafter, position as u64, out.as_mut_ptr() as *mut c_void, need as u64)
        };
        if status != 0 {
            return Err(straydog_gpu::last_error().to_string());
        }
        Ok(out)
    }

    /// Validate a serialized drafter snapshot against this drafter without mutating device state; returns its position.
    pub fn snapshot_check(&self, bytes: &[u8]) -> Result<usize, String> {
        let mut pos = 0u64;
        // SAFETY: live drafter and readable `bytes` slice.
        let status = unsafe {
            ffi::sd_ink_dspark_snapshot_check(self.drafter, bytes.as_ptr() as *const c_void, bytes.len() as u64, &mut pos)
        };
        if status != 0 {
            return Err(straydog_gpu::last_error().to_string());
        }
        usize::try_from(pos).map_err(|_| "Inkling DSpark snapshot position overflow".into())
    }

    /// Restore the drafter's sequence state at `position` from a previously saved snapshot.
    pub fn snapshot_restore(&mut self, position: usize, bytes: &[u8]) -> Result<(), String> {
        // SAFETY: live handle & drafter and readable `bytes` slice.
        let status = unsafe {
            ffi::sd_ink_dspark_snapshot_restore(
                self.handle,
                self.drafter,
                position as u64,
                bytes.as_ptr() as *const c_void,
                bytes.len() as u64,
            )
        };
        if status != 0 {
            return Err(straydog_gpu::last_error().to_string());
        }
        self.last_drafted = false;
        self.policy.reset();
        Ok(())
    }
}

impl Drop for InkDsparkDrafter {
    fn drop(&mut self) {
        if !self.drafter.is_null() {
            // SAFETY: destroyed once while device handle is still live (drop field order in `Engines`).
            unsafe { ffi::sd_ink_dspark_destroy(self.handle, self.drafter) };
            self.drafter = std::ptr::null_mut();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::AdaptivePolicy;

    #[test]
    fn high_acceptance_never_pauses() {
        let mut p = AdaptivePolicy::new(true);
        for &acc in &[5, 4, 6, 2, 7, 3, 5, 1, 6, 4, 7, 3] {
            assert_eq!(p.next_width(7), 7);
            p.observe(acc);
        }
    }

    #[test]
    fn unprofitable_acceptance_pauses_and_backs_off() {
        let mut p = AdaptivePolicy::new(true);
        // Mixed low acceptance below break-even (0, 2, 1, 1): triggers pause after 4 runs
        for &acc in &[0, 2, 1, 1] {
            assert_eq!(p.next_width(7), 7);
            p.observe(acc);
        }
        for _ in 0..32 {
            assert_eq!(p.next_width(7), 0);
        }
        // Probe with narrow width 3; failing probe doubles cooldown to 64 (after 32 pause)
        assert_eq!(p.next_width(7), 3);
        p.observe(1);
        for _ in 0..32 {
            assert_eq!(p.next_width(7), 0);
        }
        assert_eq!(p.next_width(7), 3);
        p.observe(0);
        for _ in 0..64 {
            assert_eq!(p.next_width(7), 0);
        }
    }

    #[test]
    fn successful_probe_resumes_full_width() {
        let mut p = AdaptivePolicy::new(true);
        for _ in 0..3 {
            assert_eq!(p.next_width(7), 7);
            p.observe(0);
        }
        for _ in 0..32 {
            assert_eq!(p.next_width(7), 0);
        }
        assert_eq!(p.next_width(7), 3);
        p.observe(2);
        assert_eq!(p.next_width(7), 7);
    }
}
