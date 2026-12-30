use std::ffi::{c_int, c_void};

use straydog_gpu::ffi;

use crate::dflash2::{LAYERS, SELECTOR_RANK, SLIDING_WINDOW};

use super::{check, top_pairs, Backend, Operand, Result, QWEN_VERIFY_MAX, VERIFY_MAX, VOCABULARY};

pub use straydog_gpu::ffi::sd_dflash2_batch_slot as DFlash2BatchSlot;
pub use straydog_gpu::ffi::sd_dflash2_ingest_slot as DFlash2IngestSlot;

/// Maximum participating slots in one batched DFlash2 draft pass (E2 `QWEN_VERIFY_MAX = 64`).
pub const DFLASH2_BATCH_MAX_SLOTS: usize = 8;
/// Maximum attention row-pairs across participating slots (`sum ceil(b_i / 2) <= 36` for <= 8 slots, `sum b_i <= 64`).
pub const DFLASH2_BATCH_MAX_PAIRS: usize = 36;

/// Active DFlash2 sliding KV ring snapshot saved across S1 slot switches.
pub struct DFlash2RingSnapshot {
    pub ring_begin: u64,
    pub ring_end: u64,
    pub data: Vec<u8>,
}

/// All 79 GPU-resident operands of a DFlash2 drafter (4 global + 5 * 15 per layer).
/// Ordered to match `dflash2_create`:
/// `[0..4]`: `fc`, `hidden_norm`, `norm`, `hidden_proj`
/// For each layer `l in 0..5`, at `4 + l * 15`:
///   `0: attn_norm, 1: attn_base, 2: attn_kproj, 3: q_proj, 4: k_proj, 5: v_proj, 6: o_proj,`
///   `7: q_norm, 8: k_norm, 9: ffn_norm, 10: ffn_base, 11: ffn_kproj, 12: gate_proj, 13: up_proj, 14: down_proj`
pub const DFLASH2_GPU_OPERANDS: usize = 4 + LAYERS * 15;

/// Copy tapped target-layer features between two GPUs (`prefill = false`: F32 verify tap;
/// `prefill = true`: FP16 prefill tap). `slot_mask` is a 5-bit mask over the drafter's five target layers.
pub fn dflash2_copy_tap(
    dst: &Backend,
    src: &Backend,
    prefill: bool,
    dst_row: usize,
    src_row: usize,
    rows: usize,
    slot_mask: u32,
) -> Result<()> {
    // SAFETY: two live device handles; bounds checked in native code.
    check(unsafe {
        ffi::sd_dflash2_copy_tap(
            dst.handle,
            src.handle,
            c_int::from(prefill),
            dst_row as u64,
            src_row as u64,
            rows as u64,
            slot_mask,
        )
    })?;
    Ok(())
}

impl Backend {
    /// Allocate target-layer 4-stream mean tap buffers on this GPU.
    /// `prefill_rows` is `0..=2048` (0 skips the prefill tap allocation).
    pub fn dflash2_enable_tap(&self, prefill_rows: usize) -> Result<()> {
        if prefill_rows > SLIDING_WINDOW {
            return Err("invalid Straydog DFlash2 prefill tap rows".into());
        }
        // SAFETY: live device handle.
        check(unsafe { ffi::sd_dflash2_enable_tap(self.handle, prefill_rows as u64) })?;
        Ok(())
    }

    /// Arm (or disarm with `tap_count == 0`) prefill target-layer tapping for token positions
    /// `[tap_begin, tap_begin + tap_count)`.
    pub fn dflash2_arm_prefill(&self, tap_begin: u64, tap_count: u64) -> Result<()> {
        // SAFETY: live device handle.
        check(unsafe { ffi::sd_dflash2_arm_prefill(self.handle, tap_begin, tap_count) })?;
        Ok(())
    }

    /// Register all 79 GPU operands of the DFlash2 drafter and allocate its 2048-position FP16
    /// sliding KV ring + scratch on this GPU.
    pub fn dflash2_create(&mut self, operands: &[Operand]) -> Result<()> {
        self.dflash2_create_part(operands, 1, 0)
    }

    /// Register all 79 GPU operands of one tensor-parallel part (`part` of `parts`, 1 or 2) of
    /// the DFlash2 drafter and allocate its sliding KV ring + scratch on this GPU.
    pub fn dflash2_create_part(&mut self, operands: &[Operand], parts: usize, part: usize) -> Result<()> {
        if operands.len() != DFLASH2_GPU_OPERANDS {
            return Err(format!(
                "invalid Straydog DFlash2 operand count: got {}, expected {DFLASH2_GPU_OPERANDS}",
                operands.len()
            ));
        }
        let (ptrs, kinds) = self.operands(operands)?;
        // (`fc` maps the target features to the drafter's hidden width: its rows and columns give both)
        let dims = (operands[0].rows as usize, operands[0].cols as usize);
        let mut layers = [ffi::sd_dflash2_layer {
            attn_norm: std::ptr::null(),
            attn_base: std::ptr::null(),
            attn_kproj: std::ptr::null(),
            attn_kproj_kind: 0,
            q_proj: std::ptr::null(),
            q_proj_kind: 0,
            k_proj: std::ptr::null(),
            k_proj_kind: 0,
            v_proj: std::ptr::null(),
            v_proj_kind: 0,
            o_proj: std::ptr::null(),
            o_proj_kind: 0,
            q_norm: std::ptr::null(),
            k_norm: std::ptr::null(),
            ffn_norm: std::ptr::null(),
            ffn_base: std::ptr::null(),
            ffn_kproj: std::ptr::null(),
            ffn_kproj_kind: 0,
            gate_proj: std::ptr::null(),
            gate_proj_kind: 0,
            up_proj: std::ptr::null(),
            up_proj_kind: 0,
            down_proj: std::ptr::null(),
            down_proj_kind: 0,
        }; LAYERS];
        for (l, slot) in layers.iter_mut().enumerate() {
            let b = 4 + l * 15;
            *slot = ffi::sd_dflash2_layer {
                attn_norm: ptrs[b],
                attn_base: ptrs[b + 1],
                attn_kproj: ptrs[b + 2],
                attn_kproj_kind: kinds[b + 2],
                q_proj: ptrs[b + 3],
                q_proj_kind: kinds[b + 3],
                k_proj: ptrs[b + 4],
                k_proj_kind: kinds[b + 4],
                v_proj: ptrs[b + 5],
                v_proj_kind: kinds[b + 5],
                o_proj: ptrs[b + 6],
                o_proj_kind: kinds[b + 6],
                q_norm: ptrs[b + 7],
                k_norm: ptrs[b + 8],
                ffn_norm: ptrs[b + 9],
                ffn_base: ptrs[b + 10],
                ffn_kproj: ptrs[b + 11],
                ffn_kproj_kind: kinds[b + 11],
                gate_proj: ptrs[b + 12],
                gate_proj_kind: kinds[b + 12],
                up_proj: ptrs[b + 13],
                up_proj_kind: kinds[b + 13],
                down_proj: ptrs[b + 14],
                down_proj_kind: kinds[b + 14],
            };
        }
        let weights = ffi::sd_dflash2_weights {
            fc: ptrs[0],
            fc_kind: kinds[0],
            hidden_norm: ptrs[1],
            norm: ptrs[2],
            hidden_proj: ptrs[3],
            hidden_proj_kind: kinds[3],
            layers,
        };
        let before = self.memory()?.0;
        // SAFETY: all pointers are pinned on `self` and validated by native code.
        if parts == 1 {
            check(unsafe { ffi::sd_dflash2_create(self.handle, &weights) })?;
        } else {
            check(unsafe { ffi::sd_dflash2_create_part(self.handle, &weights, parts as u64, part as u64) })?;
        }
        // (its K/V ring and work buffers; its weights are in the table of tensors)
        self.charge_bytes(super::ledger::DRAFTER, self.memory()?.0.saturating_sub(before));
        // E2: per-slot DFlash2 K or V ring bytes on this GPU (FP16 = 2 bytes, 5 layers * 2048 positions * kv_width).
        // `operands[4 + 4]` is layer 0 `k_proj` (rows = kv_heads_per_gpu * head_dim).
        self.dflash2_ring_bytes = (LAYERS as u64) * (SLIDING_WINDOW as u64) * operands[4 + 4].rows * 2;
        self.dflash2_dims = Some(dims);
        Ok(())
    }

    /// The created drafter's hidden width and target feature width.
    fn dflash2_dims(&self) -> Result<(usize, usize)> {
        self.dflash2_dims.ok_or_else(|| "Straydog DFlash2 is not created on this GPU".into())
    }

    /// Reset the DFlash2 sliding KV ring to empty starting at `floor_pos`.
    pub fn dflash2_reset(&self, floor_pos: u64) -> Result<()> {
        // SAFETY: live device handle.
        check(unsafe { ffi::sd_dflash2_reset(self.handle, floor_pos) })?;
        Ok(())
    }

    /// Rewind the DFlash2 sliding KV ring along the same sequence prefix to `pos`, preserving any
    /// already-cached `[ring_begin, pos)` ring entries when `pos` falls inside `[ring_begin, ring_end]`.
    pub fn dflash2_rewind(&self, pos: u64) -> Result<()> {
        // SAFETY: live device handle; top bit signals same-sequence prefix rewind.
        check(unsafe { ffi::sd_dflash2_reset(self.handle, pos | (1u64 << 63)) })?;
        Ok(())
    }

    /// Save the active portion `[ring_begin, ring_end)` of this GPU's DFlash2 KV ring to host memory.
    pub fn dflash2_save_ring(&self) -> Result<DFlash2RingSnapshot> {
        let (mut begin, mut end, mut bytes) = (0u64, 0u64, 0u64);
        // SAFETY: live device handle and three out-parameters.
        check(unsafe { ffi::sd_dflash2_ring_info(self.handle, &mut begin, &mut end, &mut bytes) })?;
        let mut data = Vec::new();
        if bytes > 0 {
            data.try_reserve_exact(bytes as usize)
                .map_err(|_| crate::gpu::HOST_NO_MEMORY.to_string())?;
            data.resize(bytes as usize, 0);
        }
        let ptr = if data.is_empty() { std::ptr::null_mut() } else { data.as_mut_ptr().cast() };
        // SAFETY: `data` has exact `bytes` capacity matching `sd_dflash2_ring_info`.
        check(unsafe { ffi::sd_dflash2_save_ring(self.handle, ptr, bytes, &mut begin, &mut end) })?;
        Ok(DFlash2RingSnapshot { ring_begin: begin, ring_end: end, data })
    }

    /// Restore a previously saved DFlash2 KV ring snapshot onto this GPU.
    pub fn dflash2_restore_ring(&self, snapshot: &DFlash2RingSnapshot) -> Result<()> {
        let ptr = if snapshot.data.is_empty() { std::ptr::null() } else { snapshot.data.as_ptr().cast() };
        // SAFETY: `snapshot.data` holds `snapshot.data.len()` bytes matching `(ring_begin, ring_end)`.
        check(unsafe {
            ffi::sd_dflash2_restore_ring(self.handle, ptr, snapshot.data.len() as u64, snapshot.ring_begin, snapshot.ring_end)
        })?;
        Ok(())
    }

    fn dflash2_block_limit(&self) -> usize {
        if self.shape.model == crate::bundle::QWEN4 { QWEN_VERIFY_MAX } else { VERIFY_MAX }
    }

    /// Ingest `rows` (`1..=16`) committed verify-pass target features directly from this GPU's
    /// verify tap into the DFlash2 sliding KV ring at `[base_pos, base_pos + rows)`.
    pub fn dflash2_ingest_verify(&self, base_pos: u64, rows: usize) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        if rows > self.dflash2_block_limit() {
            return Err("invalid Straydog DFlash2 verify ingest rows".into());
        }
        // SAFETY: live device handle; `source_kind = 0` reads device-resident verify tap.
        check(unsafe { ffi::sd_dflash2_ingest(self.handle, 0, std::ptr::null(), base_pos, rows as u64) })?;
        Ok(())
    }

    /// E2: ingest `rows` committed verify-pass target features starting at `row_off` in the shared
    /// verify tap directly into `slot`'s DFlash2 sliding KV ring at `[base_pos, base_pos + rows)`.
    pub fn dflash2_ingest_verify_slot(&self, slot: usize, row_off: usize, base_pos: u64, rows: usize) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        if row_off + rows > self.dflash2_block_limit() {
            return Err("invalid Straydog DFlash2 verify slot ingest rows".into());
        }
        // SAFETY: live device handle; slot and row range validated by native code.
        check(unsafe {
            ffi::sd_dflash2_ingest_verify_slot(self.handle, slot as u64, row_off as u64, base_pos, rows as u64)
        })?;
        Ok(())
    }

    /// E2: single batched verify-tap ingest across `1..=8` committed slots (reads `fc` and 5x `k/v` weights once).
    pub fn dflash2_ingest_verify_batch(&self, slots: &[DFlash2IngestSlot]) -> Result<()> {
        if slots.is_empty() {
            return Ok(());
        }
        let limit = self.dflash2_block_limit();
        let mut total_rows = 0usize;
        for s in slots {
            let row_off = s.row_off as usize;
            let rows = s.rows as usize;
            if row_off.saturating_add(rows) > limit {
                return Err("invalid Straydog DFlash2 batch verify ingest row range".into());
            }
            total_rows = total_rows.saturating_add(rows);
        }
        if total_rows == 0 {
            return Ok(());
        }
        if slots.len() > DFLASH2_BATCH_MAX_SLOTS || total_rows > limit {
            return Err("invalid Straydog DFlash2 batch verify ingest".into());
        }
        // SAFETY: live device handle and valid `DFlash2IngestSlot` slice; validated on native side.
        check(unsafe {
            ffi::sd_dflash2_ingest_verify_batch(self.handle, slots.as_ptr(), slots.len() as u64)
        })?;
        Ok(())
    }

    /// Ingest `rows` prefill target features from `dflash_prefill_tap + tap_off * feat` into
    /// VRAM slot `slot`'s DFlash2 sliding KV ring at `[base_pos, base_pos + rows)`.
    pub fn dflash2_ingest_prefill_slot(&self, slot: usize, tap_off: usize, base_pos: u64, rows: usize) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        if tap_off + rows > SLIDING_WINDOW {
            return Err("invalid Straydog DFlash2 prefill slot ingest rows".into());
        }
        // SAFETY: live device handle; slot and tap range validated by native code.
        check(unsafe {
            ffi::sd_dflash2_ingest_prefill_slot(self.handle, slot as u64, tap_off as u64, base_pos, rows as u64)
        })?;
        Ok(())
    }

    /// Ingest `rows` (`1..=2048`) prefill target features directly from this GPU's FP16 prefill
    /// tap into the DFlash2 sliding KV ring at `[base_pos, base_pos + rows)`.
    pub fn dflash2_ingest_prefill(&self, base_pos: u64, rows: usize) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        if rows > SLIDING_WINDOW {
            return Err("invalid Straydog DFlash2 prefill ingest rows".into());
        }
        // SAFETY: live device handle; `source_kind = 1` reads device-resident FP16 prefill tap.
        check(unsafe { ffi::sd_dflash2_ingest(self.handle, 1, std::ptr::null(), base_pos, rows as u64) })?;
        Ok(())
    }

    /// Ingest `rows` (`1..=2048`) target features from host F32 memory (`rows` times the feature width).
    pub fn dflash2_ingest_host(&self, tap: &[f32], base_pos: u64, rows: usize) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        let (_, features) = self.dflash2_dims()?;
        if rows > SLIDING_WINDOW || tap.len() != rows * features {
            return Err("invalid Straydog DFlash2 host tap ingest".into());
        }
        // SAFETY: live device handle; `tap` holds `rows * features` finite f32 values.
        check(unsafe {
            ffi::sd_dflash2_ingest(self.handle, 2, tap.as_ptr().cast(), base_pos, rows as u64)
        })?;
        Ok(())
    }

    /// Run one DFlash2 block-diffusion draft pass over `noise_embeddings` (`block_size` times the hidden width, F32)
    /// at `start_pos`. Returns `(hidden_proj [(block_size - 1) * 256], optional_normed_hidden [(block_size - 1) * hidden])`
    /// and retains the trailing `block_size - 1` normalized hidden vectors on device for [`Backend::dflash2_head`].
    pub fn dflash2_draft(
        &self,
        start_pos: u64,
        block_size: usize,
        noise_embeddings: &[f32],
        return_hidden: bool,
    ) -> Result<(Vec<f32>, Option<Vec<f32>>)> {
        let (hidden_width, _) = self.dflash2_dims()?;
        if !(2..=self.dflash2_block_limit()).contains(&block_size) || noise_embeddings.len() != block_size * hidden_width {
            return Err("invalid Straydog DFlash2 draft inputs".into());
        }
        let gamma = block_size - 1;
        let mut h_proj = vec![0.0f32; gamma * SELECTOR_RANK];
        let mut hidden = return_hidden.then(|| vec![0.0f32; gamma * hidden_width]);
        let hidden_ptr = hidden.as_mut().map_or(std::ptr::null_mut(), Vec::as_mut_ptr);
        // SAFETY: sized output buffers and live device handle.
        check(unsafe {
            ffi::sd_dflash2_draft(
                self.handle,
                start_pos,
                block_size as u64,
                noise_embeddings.as_ptr(),
                h_proj.as_mut_ptr(),
                hidden_ptr,
            )
        })?;
        Ok((h_proj, hidden))
    }

    /// Validate single-request DFlash2 draft shape and initialization state without launching GPU
    /// work (matching `sd_dflash2_draft`'s host preconditions before TP=2 `on_both` dispatch).
    pub fn dflash2_validate_draft(&self, block_size: usize, noise_embeddings: &[f32]) -> Result<()> {
        let (hidden_width, _) = self.dflash2_dims()?;
        if !(2..=self.dflash2_block_limit()).contains(&block_size) || noise_embeddings.len() != block_size * hidden_width {
            return Err("invalid Straydog DFlash2 draft inputs".into());
        }
        Ok(())
    }

    /// Queue one DFlash2 block-diffusion draft pass without synchronizing or downloading `h_proj`.
    /// Call [`Backend::dflash2_head_with_proj`] immediately after to retrieve both `top_k` and `h_proj`
    /// in a single GPU-to-host synchronization.
    pub fn dflash2_draft_async(
        &self,
        start_pos: u64,
        block_size: usize,
        noise_embeddings: &[f32],
    ) -> Result<()> {
        let (hidden_width, _) = self.dflash2_dims()?;
        if !(2..=self.dflash2_block_limit()).contains(&block_size) || noise_embeddings.len() != block_size * hidden_width {
            return Err("invalid Straydog DFlash2 draft inputs".into());
        }
        // SAFETY: live device handle; null outputs skip host download and retain h_proj on device.
        check(unsafe {
            ffi::sd_dflash2_draft(
                self.handle,
                start_pos,
                block_size as u64,
                noise_embeddings.as_ptr(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
            )
        })?;
        Ok(())
    }

    fn validate_dflash2_batch_inputs(
        &self,
        slots: &[DFlash2BatchSlot],
        noise_embeddings: Option<&[f32]>,
    ) -> Result<(usize, usize, usize)> {
        let (hidden_width, _) = self.dflash2_dims()?;
        let limit = self.dflash2_block_limit();
        if !(2..=DFLASH2_BATCH_MAX_SLOTS).contains(&slots.len()) {
            return Err("invalid Straydog DFlash2 batch slot count".into());
        }
        let mut total_rows = 0usize;
        let mut total_pairs = 0usize;
        for s in slots {
            let bs = s.block_size as usize;
            if !(2..=limit).contains(&bs) {
                return Err("invalid Straydog DFlash2 batch block_size".into());
            }
            total_rows += bs;
            total_pairs += bs.div_ceil(2);
        }
        if total_rows > limit || total_pairs > DFLASH2_BATCH_MAX_PAIRS {
            return Err("invalid Straydog DFlash2 batch total rows/pairs".into());
        }
        let total_gamma = total_rows - slots.len();
        if total_gamma == 0 || total_gamma >= limit {
            return Err("invalid Straydog DFlash2 batch gamma count".into());
        }
        if let Some(noise) = noise_embeddings {
            if noise.len() != total_rows * hidden_width {
                return Err("invalid Straydog DFlash2 batch noise embedding length".into());
            }
        }
        Ok((hidden_width, total_rows, total_gamma))
    }

    /// Pre-validate a batched DFlash2 draft descriptor against this GPU's VRAM slots and SumLink
    /// capacity without launching any kernels (called on both devices before TP=2 launch).
    pub fn dflash2_validate_batch(&self, slots: &[DFlash2BatchSlot]) -> Result<()> {
        self.validate_dflash2_batch_inputs(slots, None)?;
        // SAFETY: live device handle and valid slice of `sd_dflash2_batch_slot`.
        check(unsafe {
            ffi::sd_dflash2_validate_batch(self.handle, slots.as_ptr(), slots.len() as u64)
        })?;
        Ok(())
    }

    /// Pre-validate both batch slot descriptors and `noise_embeddings` length before TP=2 launch.
    pub fn dflash2_validate_batch_with_noise(
        &self,
        slots: &[DFlash2BatchSlot],
        noise_embeddings: &[f32],
    ) -> Result<()> {
        self.validate_dflash2_batch_inputs(slots, Some(noise_embeddings))?;
        // SAFETY: live device handle and valid slice of `sd_dflash2_batch_slot`.
        check(unsafe {
            ffi::sd_dflash2_validate_batch(self.handle, slots.as_ptr(), slots.len() as u64)
        })?;
        Ok(())
    }

    /// Run one multi-slot E2 batched DFlash2 draft pass (`2..=4` slots, `total_rows <= 8`) with
    /// zero extra VRAM, returning packed `(hidden_proj [total_gamma * 256], optional_normed_hidden)`
    /// and leaving packed normalized hidden vectors active on device for [`Backend::dflash2_head`].
    pub fn dflash2_draft_batch(
        &self,
        slots: &[DFlash2BatchSlot],
        noise_embeddings: &[f32],
        return_hidden: bool,
    ) -> Result<(Vec<f32>, Option<Vec<f32>>)> {
        let (hidden_width, _total_rows, total_gamma) =
            self.validate_dflash2_batch_inputs(slots, Some(noise_embeddings))?;
        let mut h_proj = vec![0.0f32; total_gamma * SELECTOR_RANK];
        let mut hidden = return_hidden.then(|| vec![0.0f32; total_gamma * hidden_width]);
        let hidden_ptr = hidden.as_mut().map_or(std::ptr::null_mut(), Vec::as_mut_ptr);
        // SAFETY: sized buffers, validated batch slots, and live device handle.
        check(unsafe {
            ffi::sd_dflash2_draft_batch(
                self.handle,
                slots.as_ptr(),
                slots.len() as u64,
                noise_embeddings.as_ptr(),
                h_proj.as_mut_ptr(),
                hidden_ptr,
            )
        })?;
        Ok((h_proj, hidden))
    }

    /// Queue one multi-slot E2 batched DFlash2 draft pass without synchronizing or downloading `h_proj`.
    /// Call [`Backend::dflash2_head_with_proj`] immediately after with `rows = total_gamma`.
    pub fn dflash2_draft_batch_async(
        &self,
        slots: &[DFlash2BatchSlot],
        noise_embeddings: &[f32],
    ) -> Result<()> {
        self.validate_dflash2_batch_inputs(slots, Some(noise_embeddings))?;
        // SAFETY: validated batch slots and live device handle; null outputs retain results on device.
        check(unsafe {
            ffi::sd_dflash2_draft_batch(
                self.handle,
                slots.as_ptr(),
                slots.len() as u64,
                noise_embeddings.as_ptr(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
            )
        })?;
        Ok(())
    }

    /// Project the trailing `rows` (`1..=7`) normalized hidden vectors left on device by
    /// [`Backend::dflash2_draft`] through the shared target `lm_head` (`head_operand`), returning
    /// each row's `top` greatest `(logit, token_id)` pairs.
    pub fn dflash2_head(
        &mut self,
        head_operand: &Operand,
        rows: usize,
        top: usize,
        split: Option<(u64, *mut c_void)>,
    ) -> Result<Vec<Vec<(f32, u32)>>> {
        let (top_k, _) = self.dflash2_head_inner(head_operand, rows, top, split, false)?;
        Ok(top_k)
    }

    /// Project the trailing `rows` normalized hidden vectors through `lm_head` and download both
    /// `top_k` and `h_proj` (`rows * 256` F32) in a single host synchronization.
    pub fn dflash2_head_with_proj(
        &mut self,
        head_operand: &Operand,
        rows: usize,
        top: usize,
        split: Option<(u64, *mut c_void)>,
    ) -> Result<(Vec<Vec<(f32, u32)>>, Vec<f32>)> {
        let (top_k, h_proj) = self.dflash2_head_inner(head_operand, rows, top, split, true)?;
        Ok((top_k, h_proj.unwrap_or_default()))
    }

    fn dflash2_head_inner(
        &mut self,
        head_operand: &Operand,
        rows: usize,
        top: usize,
        split: Option<(u64, *mut c_void)>,
        fetch_h_proj: bool,
    ) -> Result<(Vec<Vec<(f32, u32)>>, Option<Vec<f32>>)> {
        let (hidden_width, _) = self.dflash2_dims()?;
        let limit = self.dflash2_block_limit();
        if !(1..limit).contains(&rows) || !(1..=64).contains(&top) || head_operand.cols != hidden_width as u64 {
            return Err("invalid Straydog DFlash2 head request".into());
        }
        let vocabulary = head_operand.rows;
        if !(1..=VOCABULARY).contains(&vocabulary)
            || split.is_some_and(|(s, _)| s == 0 || s >= vocabulary)
        {
            return Err("invalid Straydog DFlash2 head vocabulary".into());
        }
        let (ptrs, kinds) = self.operands(std::slice::from_ref(head_operand))?;
        let mut best = vec![0.0f32; rows * 2 * top];
        let mut h_proj = fetch_h_proj.then(|| vec![0.0f32; rows * SELECTOR_RANK]);
        let h_proj_ptr = h_proj.as_mut().map_or(std::ptr::null_mut(), Vec::as_mut_ptr);
        let (split_at, peer) = split.unwrap_or((0, std::ptr::null_mut()));
        // SAFETY: pinned head weight, sized buffers, and valid peer head when split > 0.
        check(unsafe {
            ffi::sd_dflash2_head(
                self.handle,
                ptrs[0],
                kinds[0],
                vocabulary,
                split_at,
                peer,
                rows as u64,
                top as u32,
                best.as_mut_ptr(),
                h_proj_ptr,
            )
        })?;
        let top_k = best.chunks_exact(2 * top).map(|row| top_pairs(row, top)).collect();
        Ok((top_k, h_proj))
    }
}
