use super::*;
use crate::dflash2::{
    self, CandidateSelector, StepStopper, TensorRole, MASK_TOKEN_ID, SLIDING_WINDOW,
};
use crate::gpu::DFLASH2_GPU_OPERANDS;
use rayon::prelude::*;

/// Resident thread pool for parallel multi-seat DFlash2 `CandidateSelector` scoring (capped at 8 seats).
fn dflash2_selector_pool() -> Option<&'static rayon::ThreadPool> {
    static POOL: std::sync::OnceLock<Option<rayon::ThreadPool>> = std::sync::OnceLock::new();
    POOL.get_or_init(|| {
        let count = std::thread::available_parallelism()
            .map_or(1, usize::from)
            .min(8);
        if count < 2 {
            return None;
        }
        rayon::ThreadPoolBuilder::new()
            .num_threads(count)
            .thread_name(|i| format!("dflash2-sel-{i}"))
            .build()
            .ok()
    })
    .as_ref()
}

/// Per-seat input bundle for batched parallel breadth-first DFlash2 draft selection.
pub(super) struct E2DFlash2SelectSeat<'a> {
    pub anchor: u32,
    pub h_proj: &'a [f32],
    pub top_k: &'a [Vec<(f32, u32)>],
    pub sampling: &'a Sampling,
    pub rng: &'a mut Rng,
    pub generated: &'a Generated,
    pub seed: u64,
    pub position: u64,
    pub suppression: Option<Suppression>,
}

/// Extra VRAM bytes beyond the 79 DFlash2 GPU weights: 40 MiB FP16 KV ring + 6.4 MiB scratch
/// + 0.4 MiB verify tap + up to 50 MiB FP16 prefill tap (~97 MiB).
pub(super) const DFLASH2_STATE_OVERHEAD: u64 = 104 << 20;

impl Model {
    /// Whether the pinned MTP layer-48 drafter is active for this model.
    #[inline]
    pub(super) fn mtp_active(&self) -> bool {
        self.speculative > 0 && self.weights.drafter
    }

    /// Whether the DFlash2 block-diffusion drafter is active for this model.
    #[inline]
    pub(super) fn dflash2_active(&self) -> bool {
        self.speculative > 0 && self.weights.dflash2
    }

    /// This model's DFlash2 drafter (Qwen3.8-Flash-Next's or Qwen4-35B-A3B's).
    pub(super) fn dflash2_drafter(&self) -> Result<&'static dflash2::Drafter> {
        dflash2::for_model(self.weights.shape.model).ok_or_else(|| format!("{} has no DFlash2 drafter", self.weights.shape.model))
    }

    /// Build the 79 GPU-resident DFlash2 operands in `Backend::dflash2_create` order.
    pub(super) fn dflash2_operands(&self) -> Result<Vec<Operand<'_>>> {
        let specs = dflash2::tensor_specs(self.dflash2_drafter()?);
        let mut operands = Vec::with_capacity(DFLASH2_GPU_OPERANDS);
        for spec in &specs {
            if spec.role == TensorRole::CodebookBf16 {
                continue;
            }
            let tensor = self.weights.tensor(&spec.gguf_name)?;
            let (raw, kind) = self.weights.raw(&spec.gguf_name, 0, None)?;
            let (rows, cols) = match tensor.dims.as_slice() {
                [c] => (1, *c),
                [c, r] => (*r, *c),
                [c, k, s] => (1, c * k * s),
                other => return Err(format!("unexpected DFlash2 tensor dims for {}: {other:?}", spec.gguf_name)),
            };
            operands.push(Operand::bytes(spec.gguf_name.clone(), raw, kind, rows, cols));
        }
        if operands.len() != DFLASH2_GPU_OPERANDS {
            return Err("DFlash2 GPU operand count mismatch".into());
        }
        Ok(operands)
    }

    /// Build the 79 GPU-resident DFlash2 operands for one TP=2 part (`part` in `0..2`): half the attention heads a GPU
    /// (Qwen3.8's 16 Q / 4 KV, Qwen4's 8 / 1), the MLP intermediate split so every split dimension is a multiple of 512 for
    /// 1088B warp-tiled SoA Q8_0 (Qwen3.8's 7680 as 4096 / 3584, Qwen4's 6144 as 3072 / 3072; the GPU library's
    /// DFlash2Shape::tp_inter0).
    pub(super) fn dflash2_part_operands(&self, part: usize) -> Result<Vec<Operand<'_>>> {
        let drafter = self.dflash2_drafter()?;
        let p = part as u64;
        let (hidden, inter) = (drafter.hidden as u64, drafter.intermediate as u64);
        let (q_half, kv_half) = (drafter.q_dim() as u64 / 2, drafter.kv_dim() as u64 / 2);
        let first_share = if drafter.intermediate == 7680 { 4096u64 } else { inter / 2 };
        let (mlp_first, mlp_width) = if part == 0 { (0u64, first_share) } else { (first_share, inter - first_share) };
        let specs = dflash2::tensor_specs(drafter);
        let mut operands = Vec::with_capacity(DFLASH2_GPU_OPERANDS);
        for spec in &specs {
            if spec.role == TensorRole::CodebookBf16 {
                continue;
            }
            let name = &spec.gguf_name;
            let op = if name.ends_with(".attn_q.weight") {
                self.part_rows(name, part, &[(q_half * p, q_half)], q_half, hidden)?
            } else if name.ends_with(".attn_k.weight") || name.ends_with(".attn_v.weight") {
                self.part_rows(name, part, &[(kv_half * p, kv_half)], kv_half, hidden)?
            } else if name.ends_with(".attn_output.weight") {
                self.part_columns(name, part, &[(q_half * p, q_half)], hidden, 2 * q_half)?
            } else if name.ends_with(".ffn_gate.weight") || name.ends_with(".ffn_up.weight") {
                self.part_rows(name, part, &[(mlp_first, mlp_width)], mlp_width, hidden)?
            } else if name.ends_with(".ffn_down.weight") {
                self.part_columns(name, part, &[(mlp_first, mlp_width)], hidden, inter)?
            } else {
                let tensor = self.weights.tensor(name)?;
                let (raw, kind) = self.weights.raw(name, 0, None)?;
                let (rows, cols) = match tensor.dims.as_slice() {
                    [c] => (1, *c),
                    [c, r] => (*r, *c),
                    [c, k, s] => (1, c * k * s),
                    other => return Err(format!("unexpected DFlash2 tensor dims for {name}: {other:?}")),
                };
                Operand::bytes(name.clone(), raw, kind, rows, cols)
            };
            operands.push(op);
        }
        if operands.len() != DFLASH2_GPU_OPERANDS {
            return Err("DFlash2 GPU part operand count mismatch".into());
        }
        Ok(operands)
    }

    /// Pin all 79 DFlash2 GPU operands on the head device (or split TP=2 across both GPUs).
    pub(super) fn pin_dflash2(&mut self) -> Result<()> {
        if self.group.dflash2_parts() {
            for part in 0..2 {
                // SAFETY: operands point into `self.weights` which outlives the call and is not mutated here.
                let operands: Vec<Operand<'static>> = unsafe { std::mem::transmute(self.dflash2_part_operands(part)?) };
                self.group.dflash2_pin_part(part, &operands)?;
            }
            return Ok(());
        }
        // SAFETY: operands point into `self.weights` which outlives the call and is not mutated here.
        let operands: Vec<Operand<'static>> = unsafe { std::mem::transmute(self.dflash2_operands()?) };
        self.group.dflash2_pin(&operands)
    }

    /// Allocate DFlash2 target-layer taps and initialize the GPU KV ring + scratch (TP=1 or TP=2).
    pub(super) fn init_dflash2(&mut self) -> Result<()> {
        let prefill_rows = self.context.min(SLIDING_WINDOW);
        self.group.dflash2_enable_taps(prefill_rows)?;
        if self.group.dflash2_parts() {
            for part in 0..2 {
                // SAFETY: operands point into `self.weights` which outlives the call and is not mutated here.
                let operands: Vec<Operand<'static>> = unsafe { std::mem::transmute(self.dflash2_part_operands(part)?) };
                self.group.dflash2_create_part(part, &operands)?;
            }
            return Ok(());
        }
        // SAFETY: operands point into `self.weights` which outlives the call and is not mutated here.
        let operands: Vec<Operand<'static>> = unsafe { std::mem::transmute(self.dflash2_operands()?) };
        self.group.dflash2_create(&operands)?;
        Ok(())
    }

    /// Reset DFlash2's sliding KV ring when the live sequence is cleared or restored to `floor_pos`.
    pub(super) fn reset_dflash2(&self, floor_pos: usize) -> Result<()> {
        if self.weights.dflash2 {
            self.group.dflash2_reset(floor_pos as u64)?;
        }
        Ok(())
    }

    /// Rewind DFlash2's sliding KV ring along the same live sequence prefix to `pos`, preserving
    /// any already-ingested `[ring_begin, pos)` context across turns.
    pub(super) fn rewind_dflash2(&self, pos: usize) -> Result<()> {
        if self.weights.dflash2 {
            self.group.dflash2_rewind(pos as u64)?;
        }
        Ok(())
    }

    /// Propose up to `limit` (`<= 7`) draft tokens in one block-diffusion pass from `anchor` at
    /// `position`, using the GPU 5-layer denoiser, shared target `lm_head` (top-16), and host
    /// CPU `CandidateSelector` (zero VRAM for the 254 MB BF16 codebooks).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn draft_dflash2(
        &mut self,
        anchor: u32,
        limit: usize,
        sampling: &Sampling,
        rng: &mut Rng,
        generated: &Generated,
        position: u64,
        suppression: Option<Suppression>,
    ) -> Result<(Vec<u32>, Vec<Vec<(f32, u32)>>)> {
        let (drafts, proposed, _) = self.draft_dflash2_inner(
            anchor,
            limit,
            sampling,
            rng,
            generated,
            position,
            suppression,
            false,
            None,
        )?;
        Ok((drafts, proposed))
    }

    /// Read-only policy variant of [`Model::draft_dflash2`] for E2 batched rounds so
    /// `self.dflash2_policy` is never mutated by batched passes.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn draft_dflash2_readonly(
        &mut self,
        anchor: u32,
        limit: usize,
        sampling: &Sampling,
        rng: &mut Rng,
        generated: &Generated,
        position: u64,
        suppression: Option<Suppression>,
        e2_stopper: Option<StepStopper>,
    ) -> Result<(Vec<u32>, Vec<Vec<(f32, u32)>>, Vec<f32>)> {
        self.draft_dflash2_inner(
            anchor,
            limit,
            sampling,
            rng,
            generated,
            position,
            suppression,
            true,
            e2_stopper,
        )
    }

    /// Lazily cached token embedding row for `MASK_TOKEN_ID` (constant for the model's lifetime).
    pub(super) fn dflash2_mask_embedding(&mut self) -> Result<&[f32]> {
        if self.dflash2_mask_emb.is_none() {
            let emb = self.token_embeddings(&[MASK_TOKEN_ID])?;
            self.dflash2_mask_emb = Some(emb);
        }
        Ok(self.dflash2_mask_emb.as_deref().unwrap())
    }

    #[allow(clippy::too_many_arguments)]
    fn draft_dflash2_inner(
        &mut self,
        anchor: u32,
        limit: usize,
        sampling: &Sampling,
        rng: &mut Rng,
        generated: &Generated,
        position: u64,
        suppression: Option<Suppression>,
        readonly_policy: bool,
        custom_stopper: Option<StepStopper>,
    ) -> Result<(Vec<u32>, Vec<Vec<(f32, u32)>>, Vec<f32>)> {
        if limit == 0 {
            return Ok((Vec::new(), Vec::new(), Vec::new()));
        }
        let mut clock = Instant::now();
        self.draft_vocabulary_update()?;
        let block_size = (limit + 1).min(dflash2::BLOCK_SIZE);
        let hidden_dim = self.weights.shape.hidden;
        let anchor_emb = self.token_embeddings(&[anchor])?;
        let mask_emb = self.dflash2_mask_embedding()?;
        let mut noise = Vec::with_capacity(block_size * hidden_dim);
        noise.extend_from_slice(&anchor_emb);
        for _ in 1..block_size {
            noise.extend_from_slice(mask_emb);
        }
        self.ensure_kv(self.history.len() + block_size)?;
        self.protect(self.history.len(), self.history.len() + block_size)?;
        // Run the 5-layer denoiser + shared target lm_head back-to-back with a single GPU-to-host sync.
        // SAFETY: `head` borrows `self.weights` which is untouched by `self.group.dflash2_draft_and_head`.
        let head: Operand<'static> = unsafe { std::mem::transmute(self.projection("output.weight")?) };
        let top_count = dflash2::selector_top_k();
        let (h_proj, top_k) = self.group.dflash2_draft_and_head(position, block_size, &noise, &head, top_count)?;
        self.phase("draft: dflash2", &mut clock);

        let result = self.select_dflash2_drafts(
            anchor,
            &h_proj,
            &top_k,
            sampling,
            rng,
            generated,
            position,
            suppression,
            readonly_policy,
            custom_stopper,
        )?;
        self.phase("draft: selector", &mut clock);
        Ok(result)
    }

    /// Run one multi-slot E2 batched DFlash2 GPU denoiser + shared target `lm_head` pass,
    /// returning packed `(h_proj, top_k)` across all slots.
    pub(super) fn draft_dflash2_batch_gpu(
        &mut self,
        slots: &[crate::gpu::DFlash2BatchSlot],
        noise_embeddings: &[f32],
    ) -> Result<(Vec<f32>, Vec<Vec<(f32, u32)>>)> {
        self.draft_vocabulary_update()?;
        // SAFETY: `head` borrows `self.weights` which is untouched by `self.group.dflash2_draft_and_head_batch`.
        let head: Operand<'static> = unsafe { std::mem::transmute(self.projection("output.weight")?) };
        let top_count = dflash2::selector_top_k();
        self.group
            .dflash2_draft_and_head_batch(slots, noise_embeddings, &head, top_count)
    }

    /// Host-side DFlash2 `CandidateSelector` + sampling/suppression/policy path selection for one slot.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn select_dflash2_drafts(
        &mut self,
        anchor: u32,
        h_proj: &[f32],
        top_k: &[Vec<(f32, u32)>],
        sampling: &Sampling,
        rng: &mut Rng,
        generated: &Generated,
        position: u64,
        suppression: Option<Suppression>,
        readonly_policy: bool,
        custom_stopper: Option<StepStopper>,
    ) -> Result<(Vec<u32>, Vec<Vec<(f32, u32)>>, Vec<f32>)> {
        let gamma = top_k.len();
        let (pred_bytes, _) = self.weights.raw("dflash.selector.predecessor_codebook", 0, None)?;
        let (succ_bytes, _) = self.weights.raw("dflash.selector.successor_codebook", 0, None)?;
        let selector = CandidateSelector::new(pred_bytes, succ_bytes)?;

        let mut suppression = suppression;
        let drawn = sampling.needs_logits() && sampling.presence_penalty == 0.0 && !self.frozen_now();
        let keyed = sampling.needs_logits() && !drawn;
        let mut seen = keyed.then(|| generated.clone());
        let mut pred = anchor;
        let mut drafts = Vec::with_capacity(gamma);
        let mut step_probs = Vec::with_capacity(gamma);
        let mut proposed = if drawn { Vec::with_capacity(gamma) } else { Vec::new() };
        let mut chain = 1.0f32;

        let mut stopper = if self.partial {
            None
        } else if let Some(st) = custom_stopper {
            Some(st)
        } else {
            Some(self.dflash2_policy.step_stopper_for_drafted_pass())
        };
        for (pos, candidates) in top_k.iter().enumerate() {
            let h_row = &h_proj[pos * dflash2::SELECTOR_RANK..(pos + 1) * dflash2::SELECTOR_RANK];
            let mut scored = selector.score_candidates(pred, h_row, candidates);
            let raw_floor = if candidates.len() >= dflash2::selector_top_k() {
                scored.last().map(|&(s, _)| s)
            } else {
                None
            };
            if let Some(sup) = &suppression {
                scored.retain(|&(_, token)| sup.allows(token));
            }
            if scored.is_empty() {
                break;
            }
            // Lossless pre-draw sequential stopping: compute pre-draw confidence strictly BEFORE
            // drawing token `pos` so keeping drafts `0..pos` never depends on the drawn token.
            let pre_prob = dflash2::pre_draw_confidence(&scored, raw_floor, drawn, sampling);
            if let Some(st) = stopper.as_mut() {
                if !st.should_continue(pre_prob) {
                    break;
                }
            }
            let (chosen, draw_prob) = if !sampling.needs_logits() {
                let p = if self.partial { dflash2::top1_prob(&scored) } else { pre_prob };
                (scored[0].1, p)
            } else if drawn {
                let (token, p) = sampling::draw_top(&scored, sampling, rng);
                proposed.push(scored);
                (token, p)
            } else {
                let seen_ref = seen.as_mut().unwrap();
                let mut key_rng = Rng::keyed(self.sample_seed, position + pos as u64);
                let Some((token, p)) = sampling::guess_keyed(&scored, sampling, seen_ref, &mut key_rng) else {
                    break;
                };
                seen_ref.insert(token);
                (token, p)
            };
            if let Some(sup) = &mut suppression {
                if !sup.allows(chosen) {
                    break;
                }
                sup.advance(chosen);
            }
            if self.partial {
                chain *= draw_prob;
                let cut = self.draft_cut(drawn, pos + 1);
                if chain < cut
                    || (pos == 0 && self.passes_with_draft >= PASSES_BETWEEN_LONE_ROWS && !self.pipeline.no_copy())
                {
                    break;
                }
            }
            pred = chosen;
            drafts.push(chosen);
            // Record strictly the pre-draw confidence `pre_prob` so Wald calibration matches StepStopper.
            step_probs.push(pre_prob);
        }
        if !self.partial && !readonly_policy {
            self.dflash2_policy.record_kept_probs(&step_probs);
        }
        proposed.truncate(drafts.len());
        Ok((drafts, proposed, step_probs))
    }

    /// Single-wakeup parallel host-side DFlash2 `CandidateSelector` + fair per-seat lossless
    /// pre-draw `StepStopper` across `2..=8` E2 seats.
    ///
    /// Loads the predecessor/successor codebooks ONCE per batch and executes every seat's full
    /// `0..gamma` selection loop independently in a single `dflash2_selector_pool()` dispatch
    /// (when `seats.len() >= 3`; inline for `<= 2` seats to avoid thread-wake overhead).
    pub(super) fn select_dflash2_drafts_batch(
        &self,
        seats: &mut [E2DFlash2SelectSeat<'_>],
        seat_stopper_template: Option<StepStopper>,
    ) -> Result<Vec<(Vec<u32>, Vec<Vec<(f32, u32)>>, Vec<f32>)>> {
        let n = seats.len();
        if n == 0 {
            return Ok(Vec::new());
        }
        let (pred_bytes, _) = self.weights.raw("dflash.selector.predecessor_codebook", 0, None)?;
        let (succ_bytes, _) = self.weights.raw("dflash.selector.successor_codebook", 0, None)?;
        let selector = CandidateSelector::new(pred_bytes, succ_bytes)?;
        let frozen = self.frozen_now();
        let top_k_limit = dflash2::selector_top_k();
        let partial = self.partial;
        let passes_with_draft = self.passes_with_draft;
        let no_copy = self.pipeline.no_copy();
        let partial_cuts = partial.then(|| {
            let mut undrawn = [0.0f32; dflash2::BLOCK_SIZE];
            let mut drawn_arr = [0.0f32; dflash2::BLOCK_SIZE];
            for pos in 0..dflash2::BLOCK_SIZE {
                undrawn[pos] = self.draft_cut(false, pos + 1);
                drawn_arr[pos] = self.draft_cut(true, pos + 1);
            }
            (undrawn, drawn_arr)
        });

        let run_seat = |seat: &mut E2DFlash2SelectSeat<'_>| -> (Vec<u32>, Vec<Vec<(f32, u32)>>, Vec<f32>) {
            let gamma = seat.top_k.len();
            let drawn = seat.sampling.needs_logits() && seat.sampling.presence_penalty == 0.0 && !frozen;
            let keyed = seat.sampling.needs_logits() && !drawn;
            let mut seen = keyed.then(|| seat.generated.clone());
            let mut pred = seat.anchor;
            let mut drafts = Vec::with_capacity(gamma);
            let mut step_probs = Vec::with_capacity(gamma);
            let mut proposed = if drawn { Vec::with_capacity(gamma) } else { Vec::new() };
            let mut chain = 1.0f32;
            let mut stopper = if partial { None } else { seat_stopper_template.clone() };

            for (pos, candidates) in seat.top_k.iter().enumerate() {
                let h_row = &seat.h_proj[pos * dflash2::SELECTOR_RANK..(pos + 1) * dflash2::SELECTOR_RANK];
                let mut scored = selector.score_candidates(pred, h_row, candidates);
                let raw_floor = if candidates.len() >= top_k_limit {
                    scored.last().map(|&(sc, _)| sc)
                } else {
                    None
                };
                if let Some(sup) = &seat.suppression {
                    scored.retain(|&(_, token)| sup.allows(token));
                }
                if scored.is_empty() {
                    break;
                }
                let pre_prob = dflash2::pre_draw_confidence(&scored, raw_floor, drawn, seat.sampling);
                if let Some(st) = stopper.as_mut() {
                    if !st.should_continue(pre_prob) {
                        break;
                    }
                }
                let (chosen, draw_prob) = if !seat.sampling.needs_logits() {
                    let p = if partial { dflash2::top1_prob(&scored) } else { pre_prob };
                    (scored[0].1, p)
                } else if drawn {
                    let (token, p) = sampling::draw_top(&scored, seat.sampling, seat.rng);
                    proposed.push(scored);
                    (token, p)
                } else {
                    let seen_ref = seen.as_mut().unwrap();
                    let mut key_rng = Rng::keyed(seat.seed, seat.position + pos as u64);
                    let Some((token, p)) = sampling::guess_keyed(&scored, seat.sampling, seen_ref, &mut key_rng) else {
                        break;
                    };
                    seen_ref.insert(token);
                    (token, p)
                };
                if let Some(sup) = &mut seat.suppression {
                    if !sup.allows(chosen) {
                        break;
                    }
                    sup.advance(chosen);
                }
                if let Some((undrawn_cuts, drawn_cuts)) = &partial_cuts {
                    chain *= draw_prob;
                    let cuts = if drawn { drawn_cuts } else { undrawn_cuts };
                    let cut = cuts[pos.min(dflash2::BLOCK_SIZE - 1)];
                    if chain < cut
                        || (pos == 0 && passes_with_draft >= PASSES_BETWEEN_LONE_ROWS && !no_copy)
                    {
                        break;
                    }
                }
                pred = chosen;
                drafts.push(chosen);
                step_probs.push(pre_prob);
            }
            proposed.truncate(drafts.len());
            (drafts, proposed, step_probs)
        };

        let out = if n >= 3 {
            if let Some(pool) = dflash2_selector_pool() {
                pool.install(|| seats.par_iter_mut().map(run_seat).collect())
            } else {
                seats.iter_mut().map(run_seat).collect()
            }
        } else {
            seats.iter_mut().map(run_seat).collect()
        };
        Ok(out)
    }

    /// Record a completed DFlash2 verify pass for the online full-residency width policy.
    pub(super) fn dflash2_record(
        &mut self,
        drafts: usize,
        accepted: usize,
        pass_seconds: f64,
        draft_seconds: f64,
        ple_wait_seconds: f64,
    ) {
        if self.dflash2_active() && !self.partial {
            self.dflash2_policy
                .record_pass_ex(drafts, accepted, pass_seconds, draft_seconds, ple_wait_seconds);
        }
    }

    /// Arm DFlash2 prefill tapping for positions `[start .. end)` (clamped to the trailing
    /// `SLIDING_WINDOW` positions), returning `(tap_begin, tap_count)`.
    pub(super) fn arm_dflash2_prefill(&self, start: usize, end: usize) -> Result<(usize, usize)> {
        if !self.dflash2_active() || end <= start {
            return Ok((start, 0));
        }
        let tap_begin = end.saturating_sub(SLIDING_WINDOW).max(start);
        let tap_count = end - tap_begin;
        self.group.dflash2_arm_prefill(tap_begin as u64, tap_count as u64)?;
        Ok((tap_begin, tap_count))
    }

    /// Disarm DFlash2 prefill tapping and ingest the captured FP16 target features into the KV ring.
    pub(super) fn finish_dflash2_prefill(&self, tap_begin: usize, tap_count: usize) -> Result<()> {
        if !self.dflash2_active() || tap_count == 0 {
            return Ok(());
        }
        self.group.dflash2_arm_prefill(0, 0)?;
        self.group.dflash2_ingest_prefill(tap_begin as u64, tap_count)?;
        Ok(())
    }
}
