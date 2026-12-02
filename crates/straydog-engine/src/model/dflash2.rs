use super::*;
use crate::dflash2::{
    self, CandidateSelector, TensorRole, MASK_TOKEN_ID, SELECTOR_TOP_K, SLIDING_WINDOW,
};
use crate::gpu::DFLASH2_GPU_OPERANDS;

/// Extra VRAM bytes beyond the 79 DFlash2 GPU weights: 40 MiB FP16 KV ring + 6.4 MiB scratch
/// + 0.4 MiB verify tap + up to 50 MiB FP16 prefill tap (~97 MiB).
pub(super) const DFLASH2_STATE_OVERHEAD: u64 = 104 << 20;

impl Model {
    /// Whether the pinned MTP layer-48 drafter is active for this model.
    #[inline]
    pub(super) fn mtp_active(&self) -> bool {
        self.speculative > 0 && self.weights.drafter
    }

    /// Whether the Qwen3.8 DFlash2 block-diffusion drafter is active for this model.
    #[inline]
    pub(super) fn dflash2_active(&self) -> bool {
        self.speculative > 0 && self.weights.dflash2
    }

    /// Build the 79 GPU-resident DFlash2 operands in `Backend::dflash2_create` order.
    pub(super) fn dflash2_operands(&self) -> Result<Vec<Operand<'_>>> {
        let specs = dflash2::tensor_specs();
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

    /// Pin all 79 DFlash2 GPU operands on the head device (called during deferred upload placement).
    pub(super) fn pin_dflash2(&mut self) -> Result<()> {
        // SAFETY: operands point into `self.weights` which outlives the call and is not mutated here.
        let operands: Vec<Operand<'static>> = unsafe { std::mem::transmute(self.dflash2_operands()?) };
        self.group.dflash2_pin(&operands)
    }

    /// Allocate DFlash2 target-layer taps and initialize the GPU KV ring + scratch on the head device.
    pub(super) fn init_dflash2(&mut self) -> Result<()> {
        let prefill_rows = self.context.min(SLIDING_WINDOW);
        self.group.dflash2_enable_taps(prefill_rows)?;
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
        if limit == 0 {
            return Ok((Vec::new(), Vec::new()));
        }
        let mut clock = Instant::now();
        self.draft_vocabulary_update()?;
        let block_size = (limit + 1).min(dflash2::BLOCK_SIZE);
        let gamma = block_size - 1;
        let mut block_ids = Vec::with_capacity(block_size);
        block_ids.push(anchor);
        block_ids.resize(block_size, MASK_TOKEN_ID);
        let noise = self.token_embeddings(&block_ids)?;
        self.ensure_kv(self.history.len() + block_size)?;
        self.protect(self.history.len(), self.history.len() + block_size)?;
        let h_proj = self.group.dflash2_draft(position, block_size, &noise)?;
        self.phase("draft: dflash2", &mut clock);

        // Shared target lm_head projection directly on the trailing `gamma` 2560-dim rows.
        // SAFETY: `head` borrows `self.weights` which is untouched by `self.group.dflash2_head`.
        let head: Operand<'static> = unsafe { std::mem::transmute(self.projection("output.weight")?) };
        let mut top_k = self.group.dflash2_head(&head, gamma, SELECTOR_TOP_K)?;
        self.phase("draft: head", &mut clock);

        if let Some(suppression) = suppression.as_ref() {
            for row in &mut top_k {
                for entry in row.iter_mut() {
                    if !suppression.allows(entry.1) {
                        entry.0 = f32::NEG_INFINITY;
                    }
                }
                row.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
            }
        }

        let (pred_bytes, _) = self.weights.raw("dflash.selector.predecessor_codebook", 0, None)?;
        let (succ_bytes, _) = self.weights.raw("dflash.selector.successor_codebook", 0, None)?;
        let selector = CandidateSelector::new(pred_bytes, succ_bytes)?;

        let result = if !sampling.needs_logits() {
            let drafts = selector.select_greedy(anchor, &h_proj, &top_k)?;
            (drafts, Vec::new())
        } else if sampling.presence_penalty == 0.0 && !self.frozen_now() {
            selector.select_sampling(anchor, &h_proj, &top_k, sampling, rng)?
        } else {
            let drafts = selector.select_keyed(
                anchor,
                &h_proj,
                &top_k,
                sampling,
                generated,
                self.sample_seed,
                position,
            )?;
            (drafts, Vec::new())
        };
        self.phase("draft: selector", &mut clock);
        Ok(result)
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
