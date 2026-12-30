//! Layer registration, decode/prefill execution, verification windows, and draft/output heads.

use std::ffi::{c_int, c_void};
use straydog_gpu::ffi;
use super::*;

impl Backend {
    pub(super) fn moe_workspace(&mut self, helper: bool) -> Result<(Entry, u64)> {
        if helper && self.expert_parallel {
            let workspace = self.state_entry("@moe:helper")?;
            return Ok((workspace, (workspace.rows - 65536) / MOE_ROW));
        }
        let workspace = match self.states.get("@moe:workspace") {
            Some(entry) => *entry,
            None => self.state("@moe:workspace", 1024 * MOE_ROW + 65536, 1, false)?,
        };
        // (the experts' chunk of a batch wider than that: its workspace holds the other stages' rows too)
        Ok((workspace, self.prefill_capacity.min(MOE_CHUNK_ROWS)))
    }

    /// Pin three packed expert banks (or, under expert parallelism, experts [first, first +
    /// count) of them) with the router and shared expert, and create the layer's native plan.
    /// `helper` registers the part this device evaluates for a layer its peer owns: without
    /// the shared expert, whose three matrices are only described.
    #[allow(clippy::too_many_arguments)]
    pub fn register_resident_moe(&mut self, prefix: &str, operands: &[Operand], experts: u64, first: u64, count: u64,
                                 shared: bool, helper: bool) -> Result<()> {
        let (width, hidden) = (self.shape.expert_width as u64, self.shape.hidden as u64);
        let shapes = [(count * width, hidden), (count * width, hidden), (count * hidden, width), (width, hidden), (width, hidden),
                      (hidden, width), (experts, hidden), (1, hidden)];
        let plans = if helper { &self.helper_plans } else { &self.plans };
        // (a layer part's experts have no helper: every other one holds the shared expert)
        if !(10..=512).contains(&experts) || operands.len() != 8 || plans.contains_key(prefix)
            || count == 0 || first + count > experts || (helper == shared && (helper || self.parts == 1))
            || operands.iter().zip(shapes).any(|(operand, shape)| (operand.rows, operand.cols) != shape)
        {
            return Err("invalid Straydog resident MoE geometry".into());
        }
        let (workspace, capacity) = self.moe_workspace(helper)?;
        let mut pointers = Vec::with_capacity(8);
        let mut kinds = Vec::with_capacity(8);
        for (index, operand) in operands.iter().enumerate() {
            if !shared && (3..6).contains(&index) {
                pointers.push(std::ptr::null_mut());
                kinds.push(operand.kind as c_int);
            } else {
                let entry = self.prepare(operand)?;
                self.resident.insert(operand.key.clone());
                pointers.push(entry.pointer);
                kinds.push(entry.kind);
            }
        }
        // SAFETY: eight operand pointers and kinds on this device; the workspace is this device's.
        let plan = pointer(unsafe {
            if first == 0 && count == experts && shared {
                ffi::sd_resident_moe_create(self.handle, pointers.as_ptr(), kinds.as_ptr(), experts,
                                            workspace.pointer, capacity)
            } else {
                ffi::sd_resident_moe_part(self.handle, pointers.as_ptr(), kinds.as_ptr(), experts, first, count,
                                          c_int::from(shared), workspace.pointer, capacity)
            }
        })?;
        if helper {
            let layer: u64 = prefix.split('.').nth(1).and_then(|layer| layer.parse().ok()).ok_or("invalid prefix")?;
            // SAFETY: the plan was created on this device.
            check(unsafe { ffi::sd_helper_moe(self.handle, layer, plan) })?;
            self.helper_plans.insert(prefix.to_string(), plan);
        } else {
            self.plans.insert(prefix.to_string(), plan);
        }
        Ok(())
    }

    /// A layer part's experts on both GPUs (Group::set_experts_both): `operands` the banks of every routed expert, the shared expert's
    /// matrices (described, not pinned: its half comes with attach_shared_half), the router and its mix; `own` (first, count) the experts
    /// the part's plan reads, as a half's, for every path. The banks also serve the layer's rows plan (register_moe_rows).
    pub fn register_resident_moe_both(&mut self, prefix: &str, operands: &[Operand], experts: u64, own: (u64, u64)) -> Result<()> {
        let (width, hidden) = (self.shape.expert_width as u64, self.shape.hidden as u64);
        let shapes = [(experts * width, hidden), (experts * width, hidden), (experts * hidden, width), (width, hidden), (width, hidden),
                      (hidden, width), (experts, hidden), (1, hidden)];
        if !(10..=512).contains(&experts) || operands.len() != 8 || self.plans.contains_key(prefix) || self.parts != 2
            || own.1 == 0 || own.0 + own.1 > experts || own.1 == experts
            || operands.iter().zip(shapes).any(|(operand, shape)| (operand.rows, operand.cols) != shape)
        {
            return Err("invalid Straydog resident MoE geometry".into());
        }
        let (workspace, capacity) = self.moe_workspace(false)?;
        let mut pointers = Vec::with_capacity(8);
        let mut kinds = Vec::with_capacity(8);
        for (index, operand) in operands.iter().enumerate() {
            if (3..6).contains(&index) {
                pointers.push(std::ptr::null_mut());
                kinds.push(operand.kind as c_int);
            } else {
                let entry = self.prepare(operand)?;
                self.resident.insert(operand.key.clone());
                pointers.push(entry.pointer);
                kinds.push(entry.kind);
            }
        }
        // SAFETY: eight operand pointers and kinds on this device; the workspace is this device's.
        let plan = pointer(unsafe {
            ffi::sd_resident_moe_both(self.handle, pointers.as_ptr(), kinds.as_ptr(), experts, own.0, own.1, workspace.pointer, capacity)
        })?;
        self.plans.insert(prefix.to_string(), plan);
        Ok(())
    }

    /// A layer part's rows plan (experts on both GPUs): a whole layer's plan over the banks of every routed expert
    /// (register_resident_moe_both's), the whole shared expert, the router and its mix, which a prompt batch's own rows go through.
    pub fn register_moe_rows(&mut self, prefix: &str, operands: &[Operand], experts: u64) -> Result<()> {
        let (width, hidden) = (self.shape.expert_width as u64, self.shape.hidden as u64);
        let shapes = [(experts * width, hidden), (experts * width, hidden), (experts * hidden, width), (width, hidden), (width, hidden),
                      (hidden, width), (experts, hidden), (1, hidden)];
        if operands.len() != 8 || self.rows_plans.contains_key(prefix) || !self.plans.contains_key(prefix)
            || operands.iter().zip(shapes).any(|(operand, shape)| (operand.rows, operand.cols) != shape)
        {
            return Err("invalid Straydog rows MoE geometry".into());
        }
        let (workspace, capacity) = self.moe_workspace(false)?;
        let mut pointers = Vec::with_capacity(8);
        let mut kinds = Vec::with_capacity(8);
        for operand in operands {
            let entry = self.prepare(operand)?;
            self.resident.insert(operand.key.clone());
            pointers.push(entry.pointer);
            kinds.push(entry.kind);
        }
        // SAFETY: eight operand pointers and kinds on this device; the workspace is this device's.
        let plan = pointer(unsafe {
            ffi::sd_resident_moe_create(self.handle, pointers.as_ptr(), kinds.as_ptr(), experts, workspace.pointer, capacity)
        })?;
        self.rows_plans.insert(prefix.to_string(), plan);
        Ok(())
    }

    /// A layer part's half of its shared expert's width (gate, up, down: Group::shared_half) beside its routed experts' plan.
    pub fn attach_shared_half(&mut self, prefix: &str, operands: &[Operand]) -> Result<()> {
        let plan = *self.plans.get(prefix).ok_or("Straydog shared expert half without its MoE plan")?;
        let (pointers, kinds) = self.operands(operands)?;
        // SAFETY: a plan and three operands of this device.
        check(unsafe { ffi::sd_moe_shared_half(self.handle, plan, pointers.as_ptr(), kinds.as_ptr()) }).map(drop)
    }

    /// Link this device and `peer` for expert parallelism; whether they write each other's VRAM.
    pub fn link_peer(&mut self, peer: &mut Backend, rows: u64) -> Result<bool> {
        // SAFETY: two live handles of distinct devices.
        check(unsafe { ffi::sd_peer_attach(self.handle, peer.handle, rows) })?;
        // SAFETY: a live handle.
        Ok(check(unsafe { ffi::sd_peer_direct(self.handle) })? == 1)
    }

    /// Pin the fixed operands of a decoder layer for GPU-only decode and prefill spans.
    pub fn register_decoder_layer(&mut self, layer: usize, operands: &[Operand], context: u64) -> Result<()> {
        let mtp = self.shape.mtp_layer();
        let linear = !self.shape.is_attention(layer);   // (the MTP draft layer is full attention)
        if layer > mtp || self.decoder_layers.contains(&layer) || operands.len() != if linear { 17 } else { 18 } {
            return Err("invalid Straydog decoder layer".into());
        }
        let prefix = format!("blk.{layer}.");
        let plan = *self.plans.get(&prefix).ok_or("Straydog decoder layer without its MoE plan")?;
        let workspace = self.state("@scratch:decoder", decoder_workspace_bytes(self.prefill_capacity) / 4, 1, false)?;
        let states = if linear {
            [self.state_entry(&format!("@conv:{prefix}"))?.pointer, self.state_entry(&format!("@delta:{prefix}"))?.pointer,
             std::ptr::null_mut()]
        } else {
            [self.state_entry(&format!("@qsa:{prefix}"))?.pointer, self.state_entry(&format!("@indexer:{prefix}"))?.pointer,
             self.state_entry("@scratch:qsa")?.pointer]
        };
        let (pointers, kinds) = self.operands(operands)?;
        // SAFETY: operands, states and workspace all belong to this device.
        check(unsafe {
            if self.parts == 2 && (layer < mtp || self.mtp_parts) {
                ffi::sd_decoder_part(self.handle, layer as u64, context, pointers.as_ptr(), kinds.as_ptr(), pointers.len() as u64,
                                     states.as_ptr(), workspace.pointer, plan, self.part)
            } else {
                ffi::sd_decoder_layer(self.handle, layer as u64, context, pointers.as_ptr(), kinds.as_ptr(),
                                      pointers.len() as u64, states.as_ptr(), workspace.pointer, plan)
            }
        })?;
        // (experts on both GPUs: the rows plan beside the part's)
        if let Some(rows) = self.rows_plans.get(&prefix) {
            // SAFETY: a plan of this device, the layer just registered.
            check(unsafe { ffi::sd_decoder_moe_rows(self.handle, layer as u64, *rows) })?;
        }
        self.decoder_layers.insert(layer);
        Ok(())
    }

    pub(super) fn finite(values: &[f32], what: &str) -> Result<()> {
        if values.iter().all(|value| value.is_finite()) {
            Ok(())
        } else {
            Err(format!("Straydog GPU produced non-finite {what}"))
        }
    }

    /// One token through resident layers [begin, end).
    pub fn decode_span(&mut self, begin: usize, end: usize, values: &[f32], position: u64) -> Result<Vec<f32>> {
        if values.len() != self.width() || begin >= end || end > self.shape.mtp_layer() + 1 || position >= self.shape.context as u64 {
            return Err("invalid Straydog decoder span".into());
        }
        let mut output = vec![0f32; self.width()];
        // SAFETY: one row in and out.
        check(unsafe {
            ffi::sd_decode_span(self.handle, begin as u64, end as u64, position, values.as_ptr(), output.as_mut_ptr())
        })?;
        Self::finite(&output, "decoder state")?;
        Ok(output)
    }

    /// One token through layers [begin, end), leaving its row in the workspace with nothing read back;
    /// `values == None` continues from the row already in the workspace.
    pub fn decode_span_queue(&mut self, begin: usize, end: usize, values: Option<&[f32]>, position: u64) -> Result<()> {
        if begin >= end || end > self.shape.mtp_layer() + 1 || position >= self.shape.context as u64
            || values.is_some_and(|values| values.len() != self.width())
        {
            return Err("invalid Straydog decoder span".into());
        }
        let input = values.map_or(std::ptr::null(), <[f32]>::as_ptr);
        // SAFETY: one row in (or workspace in-place), no host output.
        check(unsafe {
            ffi::sd_decode_span(self.handle, begin as u64, end as u64, position, input, std::ptr::null_mut())
        }).map(drop)
    }

    /// Advance resident prefill rows through [begin, end) (at most four layers). `values`
    /// uploads new rows; `None` continues from this GPU's previous span. The last
    /// `output_rows` rows come back.
    /// Start a prompt in `layer`'s workspace from its embeddings (2560 per row), tiled on the GPU.
    pub fn prefill_embed(&mut self, layer: usize, embeddings: &[f32]) -> Result<()> {
        let steps = embeddings.len() / self.hidden();
        if embeddings.len() != steps * self.hidden() || !(2..=self.prefill_capacity as usize).contains(&steps)
            || !embeddings.iter().all(|value| value.is_finite())
        {
            return Err("invalid Straydog prefill embeddings".into());
        }
        // SAFETY: steps rows of 2560 floats; the native side checks the workspace.
        check(unsafe { ffi::sd_prefill_embed(self.handle, layer as u64, embeddings.as_ptr(), steps as u64) })?;
        Ok(())
    }

    /// Keep a deferred batch's last-layer rows for the MTP layer after the row before them:
    /// row `previous` of the last batch kept, or `host` (0 and None: no row before).
    pub fn mtp_keep(&mut self, steps: u64, previous: u64, host: Option<&[f32]>) -> Result<()> {
        let rows = self.state_entry("@mtp:rows")?;
        if host.is_some_and(|row| row.len() != self.width()) || steps + 1 > rows.rows || previous > rows.rows {
            return Err("invalid Straydog MTP rows".into());
        }
        let host = host.map_or(std::ptr::null(), <[f32]>::as_ptr);
        // SAFETY: the kept-rows state of this device; one host row or none.
        check(unsafe { ffi::sd_mtp_keep(self.handle, self.shape.layers as u64 - 1, steps, rows.pointer, previous, host) }).map(drop)
    }

    /// Kept row `index` (the last batch's last is `steps`), read back to the host.
    pub fn mtp_kept_row(&mut self, index: u64) -> Result<Vec<f32>> {
        let rows = self.state_entry("@mtp:rows")?;
        if index >= rows.rows {
            return Err("invalid Straydog MTP row".into());
        }
        let width = self.width() as u64;
        let mut part = StatePart { key: "@mtp:rows".into(), offset: index * width, pitch: width, width, height: 1, first: 0,
                                   data: vec![0f32; self.width()], device: None };
        self.state_copy(&mut part, true)?;
        Ok(part.data)
    }

    /// The embeddings the kept rows pair with, staged without waiting for the device.
    pub fn mtp_embed(&mut self, embeddings: &[f32]) -> Result<()> {
        let target = self.state_entry("@mtp:embeddings")?;
        let count = embeddings.len() / self.hidden();
        if count == 0 || embeddings.len() != count * self.hidden() || count as u64 > target.rows {
            return Err("invalid Straydog MTP embeddings".into());
        }
        // SAFETY: count rows of 2560 floats; the embeddings state holds them.
        check(unsafe { ffi::sd_mtp_embed(self.handle, embeddings.as_ptr(), count as u64, target.pointer) }).map(drop)
    }

    /// [`Backend::mtp_embed`] from the token table's rows as the file holds them, expanded on the device.
    pub fn mtp_embed_table(&mut self, rows: &crate::weights::TableRows) -> Result<()> {
        let target = self.state_entry("@mtp:embeddings")?;
        let count = rows.bytes.len() / rows.row_bytes.max(1);
        if count == 0 || rows.width != self.hidden() || count * rows.row_bytes != rows.bytes.len() || count as u64 > target.rows {
            return Err("invalid Straydog MTP embeddings".into());
        }
        // SAFETY: count rows of row_bytes; the embeddings state holds their F32 rows, the native side checks the format.
        check(unsafe { ffi::sd_mtp_embed_table(self.handle, rows.bytes.as_ptr(), rows.row_bytes as u64, rows.kind, count as u64, target.pointer) })
            .map(drop)
    }

    /// `count` MTP pairs from kept row `row` and embedding row `offset`, at `position`.
    pub fn mtp_prompt_kept(&mut self, operands: &[Operand], row: u64, offset: u64, count: u64, position: u64)
                           -> Result<()> {
        let (rows, embeddings) = (self.state_entry("@mtp:rows")?, self.state_entry("@mtp:embeddings")?);
        if count == 0 || row + count > rows.rows || offset + count > embeddings.rows {
            return Err("invalid Straydog MTP prompt rows".into());
        }
        let (pointers, kinds) = self.operands(operands)?;
        // SAFETY: four operands; the kept states hold the rows (checked above and natively).
        check(unsafe {
            ffi::sd_mtp_prompt_kept(self.handle, pointers.as_ptr(), kinds.as_ptr(), rows.pointer, row, embeddings.pointer,
                                    offset, count, position, self.shape.mtp_layer() as u64)
        })
        .map(drop)
    }

    /// A sequence with images: what a decode or verification row's position less its rope position is (0 otherwise).
    pub fn rope_delta(&mut self, delta: u32) -> Result<()> {
        // SAFETY: a live handle.
        check(unsafe { ffi::sd_rope_delta(self.handle, delta) }).map(drop)
    }

    /// A sequence with images: the rope positions (t, h, w each) of the next prefill spans from position `first`;
    /// none: their rows' own positions.
    pub fn rope_rows(&mut self, first: u64, axes: &[u32]) -> Result<()> {
        // SAFETY: a live handle, and axes.len() / 3 rows of three, copied before the call returns.
        check(unsafe { ffi::sd_rope_rows(self.handle, first, axes.len() as u64 / 3, axes.as_ptr()) }).map(drop)
    }

    /// While on, prefill spans that return no rows end without waiting for the device.
    pub fn prefill_defer(&mut self, on: bool) -> Result<()> {
        // SAFETY: a live handle.
        check(unsafe { ffi::sd_prefill_defer(self.handle, c_int::from(on)) }).map(drop)
    }

    /// Wait for deferred spans, end deferral, and fail if one produced non-finite rows.
    pub fn prefill_settle(&mut self) -> Result<()> {
        // SAFETY: a live handle.
        check(unsafe { ffi::sd_prefill_settle(self.handle) }).map(drop)
    }

    pub fn prefill_layers(&mut self, begin: usize, end: usize, values: Option<&[f32]>, position: u64, steps: u64,
                          output_rows: u64) -> Result<Vec<f32>> {
        if begin >= end || end > self.shape.mtp_layer() + 1 || end - begin > 4 || !(2..=self.prefill_capacity).contains(&steps)
            || position > self.shape.context as u64 - steps || output_rows > steps
        {
            return Err("invalid Straydog resident prefill span".into());
        }
        if let Some(values) = values {
            if values.len() as u64 != steps * self.width() as u64 || !values.iter().all(|value| value.is_finite()) {
                return Err("invalid Straydog resident prefill input".into());
            }
        }
        let mut output = vec![0f32; output_rows as usize * self.width()];
        self.prefill_span_into(begin, end, values, position, steps, output_rows, &mut output)?;
        Ok(output)
    }

    /// Multi-request batched prefill span across 2..=8 VRAM-resident slots (Phase 4C).
    pub fn prefill_layers_multi(
        &mut self,
        begin: usize,
        end: usize,
        slots: &[PrefillSlot],
        values: Option<&[f32]>,
        output_rows: u64,
    ) -> Result<Vec<f32>> {
        let total_steps: u64 = slots.iter().map(|s| u64::from(s.rows)).sum();
        if begin >= end
            || end > self.shape.layers
            || end - begin > 4
            || !(2..=8).contains(&slots.len())
            || !(2..=self.prefill_capacity).contains(&total_steps)
        {
            return Err("invalid Straydog multi-slot prefill span".into());
        }
        if let Some(values) = values {
            if values.len() as u64 != total_steps * self.width() as u64 || !values.iter().all(|v| v.is_finite()) {
                return Err("invalid Straydog multi-slot prefill input".into());
            }
        }
        let mut output = vec![0f32; output_rows as usize * self.width()];
        let target = if output_rows > 0 { output.as_mut_ptr() } else { std::ptr::null_mut() };
        // SAFETY: validated slots, optional values, and output buffer.
        check(unsafe {
            ffi::sd_prefill_span_multi(
                self.handle,
                begin as u64,
                end as u64,
                slots.as_ptr(),
                slots.len() as u64,
                values.map_or(std::ptr::null(), <[f32]>::as_ptr),
                target,
                output_rows,
            )
        })?;
        Ok(output)
    }

    /// Multi-request batched prefill PLE in place on `layer`'s decoder workspace (Phase 4C).
    pub fn prefill_ple_multi(
        &mut self,
        prefix: &str,
        slots: &[PrefillSlot],
        embeddings: &[f32],
        operands: &[Operand],
        layer: u64,
    ) -> Result<()> {
        let total_steps: usize = slots.iter().map(|s| s.rows as usize).sum();
        if slots.len() < 2
            || !(2..=self.prefill_capacity as usize).contains(&total_steps)
            || embeddings.len() != total_steps * self.hidden()
        {
            return Err("invalid Straydog multi-slot prefill PLE".into());
        }
        let (pointers, kinds, _state) = self.ple_operands(prefix, operands)?;
        // SAFETY: operands, slots, and embeddings validated above.
        check(unsafe {
            ffi::sd_prefill_ple_multi(
                self.handle,
                pointers.as_ptr(),
                kinds.as_ptr(),
                slots.as_ptr(),
                slots.len() as u64,
                embeddings.as_ptr(),
                layer,
            )
        })?;
        Ok(())
    }

    /// [`Backend::prefill_layers`] with all `steps` rows written into `output` (`steps` rows of [`WIDTH`]) instead of a new vector: the
    /// layer-ordered prefill writes each layer's rows back where they were read from, and a fresh vector a chunk is every row's pages
    /// zeroed and faulted in again for each layer (32K rows: 1.2 GiB a layer, 16 million faults a prefill on Windows).
    pub fn prefill_layers_into(&mut self, begin: usize, end: usize, values: Option<&[f32]>, position: u64, steps: u64,
                               output: &mut [f32]) -> Result<()> {
        if begin >= end || end > self.shape.mtp_layer() + 1 || end - begin > 4 || !(2..=self.prefill_capacity).contains(&steps)
            || position > self.shape.context as u64 - steps || output.len() as u64 != steps * self.width() as u64
        {
            return Err("invalid Straydog resident prefill span".into());
        }
        if let Some(values) = values {
            if values.len() as u64 != steps * self.width() as u64 || !values.iter().all(|value| value.is_finite()) {
                return Err("invalid Straydog resident prefill input".into());
            }
        }
        self.prefill_span_into(begin, end, values, position, steps, steps, output)
    }

    /// The span's work, its `output_rows` rows written into `output` (sized by the callers).
    pub(super) fn prefill_span_into(&mut self, begin: usize, end: usize, values: Option<&[f32]>, position: u64, steps: u64, output_rows: u64,
                         output: &mut [f32]) -> Result<()> {
        let target = if output_rows > 0 { output.as_mut_ptr() } else { std::ptr::null_mut() };
        let mut phase_seconds = [0.0f64; 4];
        let observed = cfg!(feature = "prefill-observer");
        // SAFETY: input rows (or none) checked by the callers; `output` holds `output_rows` rows (prefill_layers sizes it,
        // prefill_layers_into checks it).
        check(unsafe {
            ffi::sd_prefill_span(self.handle, begin as u64, end as u64, position, steps,
                                 values.map_or(std::ptr::null(), <[f32]>::as_ptr), target, output_rows,
                                 if observed { phase_seconds.as_mut_ptr() } else { std::ptr::null_mut() })
        })?;
        if observed {
            eprintln!("Straydog layer trace: {}", serde_json::json!({"source":"gpu", "phase":"compute",
                "layer":begin,"layer_end":end,"position":position,"steps":steps,
                "hc_seconds":phase_seconds[0],"gdn_seconds":phase_seconds[1],
                "qsa_seconds":phase_seconds[2],"moe_seconds":phase_seconds[3]}));
        }
        Ok(())
    }

    pub(super) fn ple_operands(&mut self, prefix: &str, operands: &[Operand]) -> Result<(Vec<*mut c_void>, Vec<c_int>, Entry)> {
        let (width, hidden) = (self.width() as u64, self.hidden() as u64);
        if operands.len() != 6 || (operands[0].rows, operands[0].cols) != (width, hidden)
            || (operands[1].rows, operands[1].cols) != (hidden, hidden)
        {
            return Err("invalid Straydog PLE geometry".into());
        }
        let state = self.state(&format!("@ple:{prefix}"), 10, self.width() as u64, false)?;
        let (pointers, kinds) = self.operands(operands)?;
        Ok((pointers, kinds, state))
    }

    /// PLE in place on the rows resident in `layer`'s decoder workspace.
    /// [`Backend::prefill_embed`] from the token table's rows as the file holds them ([`crate::weights::TableRows`]), expanded on the
    /// device to the same F32 rows.
    pub fn prefill_embed_table(&mut self, layer: usize, rows: &crate::weights::TableRows) -> Result<()> {
        let steps = rows.bytes.len() / rows.row_bytes.max(1);
        if rows.width != self.hidden() || steps * rows.row_bytes != rows.bytes.len() || !(2..=self.prefill_capacity as usize).contains(&steps) {
            return Err("invalid Straydog prefill embeddings".into());
        }
        // SAFETY: steps rows of row_bytes; the native side checks the format and the workspace.
        check(unsafe {
            ffi::sd_prefill_embed_table(self.handle, layer as u64, rows.bytes.as_ptr(), rows.row_bytes as u64, rows.kind, steps as u64)
        })?;
        Ok(())
    }

    /// [`Backend::prefill_ple`] from the PLE table's rows as the file holds them (sixteen a token), expanded on the device.
    pub fn prefill_ple_table(&mut self, prefix: &str, rows: &crate::weights::TableRows, operands: &[Operand], layer: u64) -> Result<()> {
        let count = rows.bytes.len() / rows.row_bytes.max(1);
        let steps = count * rows.width / self.hidden();
        if count * rows.row_bytes != rows.bytes.len() || steps * self.hidden() != count * rows.width
            || !(2..=PREFILL_ROWS_MAX as usize).contains(&steps)
        {
            return Err("invalid Straydog PLE geometry".into());
        }
        let (pointers, kinds, state) = self.ple_operands(prefix, operands)?;
        // SAFETY: operands and state on this device; the rows sized above, their format checked by the native side.
        check(unsafe {
            ffi::sd_prefill_ple_rows(self.handle, pointers.as_ptr(), kinds.as_ptr(), state.pointer, steps as u64, std::ptr::null(),
                                     rows.bytes.as_ptr(), rows.row_bytes as u64, rows.kind, layer)
        })
        .map(drop)
    }

    pub fn prefill_ple(&mut self, prefix: &str, embeddings: &[f32], operands: &[Operand], layer: u64) -> Result<()> {
        let steps = embeddings.len() / self.hidden();
        if !embeddings.len().is_multiple_of(self.hidden()) || !(2..=PREFILL_ROWS_MAX as usize).contains(&steps) {
            return Err("invalid Straydog PLE geometry".into());
        }
        let (pointers, kinds, state) = self.ple_operands(prefix, operands)?;
        // SAFETY: operands and state on this device; embeddings sized above.
        check(unsafe {
            ffi::sd_prefill_ple(self.handle, pointers.as_ptr(), kinds.as_ptr(), state.pointer, steps as u64,
                                embeddings.as_ptr(), layer)
        })
        .map(drop)
    }

    /// PLE of `values` (rows of 10240) with their n-gram `embeddings`, on this layer's GPU.
    pub fn ple(&mut self, prefix: &str, values: &[f32], embeddings: &[f32], operands: &[Operand]) -> Result<Vec<f32>> {
        let steps = values.len() / self.width();
        if !values.len().is_multiple_of(self.width()) || !(1..=4096).contains(&steps) || embeddings.len() != steps * self.hidden() {
            return Err("invalid Straydog PLE geometry".into());
        }
        let (pointers, kinds, state) = self.ple_operands(prefix, operands)?;
        let mut output = vec![0f32; values.len()];
        for first in (0..steps).step_by(256) {
            let count = (steps - first).min(256);
            // SAFETY: rows [first, first + count) of the three arrays.
            check(unsafe {
                ffi::sd_ple(self.handle, pointers.as_ptr(), kinds.as_ptr(), state.pointer, count as u64,
                            embeddings[first * self.hidden()..].as_ptr(), values[first * self.width()..].as_ptr(),
                            output[first * self.width()..].as_mut_ptr())
            })?;
        }
        Self::finite(&output, "PLE state")?;
        Ok(output)
    }

    /// Normalization, the mixing projections and residual weights of a HyperConnection
    /// (the head's: no injection) for rows of 10240; returns the mixed rows of 2560.
    pub fn hyperconnection(&mut self, prefix: &str, values: &[f32], norm: Operand, matrices: &[Operand])
                           -> Result<Vec<f32>> {
        let steps = values.len() / self.width();
        if !values.len().is_multiple_of(self.width()) || !(1..=4096).contains(&steps) || matrices.len() != 2
            || (norm.rows, norm.cols) != (1, self.width() as u64) || !values.iter().all(|value| value.is_finite())
        {
            return Err("invalid Straydog HyperConnection geometry".into());
        }
        let physical = if self.logical_capacity == 4096 { 1024 } else { 256 };
        let norm = Operand { key: format!("@norm:{prefix}"), ..norm };
        let (mut pointers, mut kinds) = self.operands(&[&[norm], matrices].concat())?;
        pointers.push(std::ptr::null_mut());
        kinds.push(0);
        let mut output = Vec::with_capacity(steps * self.hidden());
        for first in (0..steps).step_by(physical) {
            let count = (steps - first).min(physical);
            let mut part = vec![0f32; count * self.hidden()];
            // SAFETY: four operand slots (the injection null), rows [first, first + count).
            check(unsafe {
                ffi::sd_hyperconnection(self.handle, pointers.as_ptr(), kinds.as_ptr(), count as u64, 0,
                                        values[first * self.width()..].as_ptr(), part.as_mut_ptr())
            })?;
            output.extend(part);
        }
        Self::finite(&output, "HyperConnection values")?;
        Ok(output)
    }

    /// A decode step's head in one wait: the HyperConnection mix of the row `values` (the head's norm, down and up, then the
    /// vocabulary matrix) and the projection of the mixed row, as [`Backend::hyperconnection`] and [`Backend::project_many`]
    /// give them, with no host round trip for the mixed row, the logits checked on the device. The logits replace `logits`'
    /// contents (its allocation is kept).
    pub fn decode_head(&mut self, operands: &[Operand], values: &[f32], logits: &mut Vec<f32>) -> Result<()> {
        let vocabulary = operands.get(3).map_or(0, |operand| operand.rows);
        if operands.len() != 4 || values.len() != self.width() || (operands[0].rows, operands[0].cols) != (1, self.width() as u64)
            || operands[3].cols != self.hidden() as u64 || !(1..=VOCABULARY).contains(&vocabulary)
            || vocabulary + DECODE_HEAD_FLAGS > self.output_capacity || !values.iter().all(|value| value.is_finite())
        {
            return Err("invalid Straydog decode head".into());
        }
        let norm = Operand { key: "@norm:output_hc".into(), ..operands[0].clone() };
        let (pointers, kinds) = self.operands(&[norm, operands[1].clone(), operands[2].clone(), operands[3].clone()])?;
        logits.clear();
        logits.reserve((vocabulary + DECODE_HEAD_FLAGS) as usize);
        // SAFETY: four operands on this device, a row of WIDTH in, room for the logits and the device's flags out (the logits
        // are the vocabulary's first values, which are set once written).
        check(unsafe {
            ffi::sd_decode_head(self.handle, pointers.as_ptr(), kinds.as_ptr(), vocabulary, values.as_ptr(), logits.as_mut_ptr())
        })?;
        // SAFETY: the call wrote `vocabulary` values, and found them finite.
        unsafe { logits.set_len(vocabulary as usize) };
        Ok(())
    }

    /// Matrix-vector products in one launch: each operand times its input vector.
    pub fn project_many(&mut self, requests: &[(Operand, &[f32])]) -> Result<Vec<Vec<f32>>> {
        let rows_total: u64 = requests.iter().map(|(operand, _)| operand.rows).sum();
        if requests.is_empty() || requests.len() > self.batch_capacity || rows_total > self.output_capacity {
            return Err("Straydog matrix batch exceeds workspace limits".into());
        }
        let mut inputs = Vec::new();
        for (operand, vector) in requests {
            if operand.rows == 0 || operand.rows > 262144 || operand.cols == 0 || operand.cols > 16384
                || vector.len() as u64 != operand.cols || !vector.iter().all(|value| value.is_finite())
            {
                return Err("invalid Straydog input vector".into());
            }
            inputs.extend_from_slice(vector);
        }
        let mut entries = Vec::with_capacity(requests.len());
        for (operand, _) in requests {
            entries.push(self.prepare(operand)?);
        }
        let pointers: Vec<*mut c_void> = entries.iter().map(|entry| entry.pointer).collect();
        let kinds: Vec<c_int> = entries.iter().map(|entry| entry.kind).collect();
        let rows: Vec<u64> = entries.iter().map(|entry| entry.rows).collect();
        let cols: Vec<u64> = entries.iter().map(|entry| entry.cols).collect();
        let mut output = vec![0f32; rows_total as usize];
        // SAFETY: descriptors of `count` entries; inputs and outputs sized from them.
        check(unsafe {
            ffi::sd_matvec_batch(self.handle, pointers.as_ptr().cast(), kinds.as_ptr(), rows.as_ptr(), cols.as_ptr(),
                                 entries.len() as u64, inputs.as_ptr(), inputs.len() as u64, output.as_mut_ptr(),
                                 output.len() as u64)
        })?;
        Self::finite(&output, "values")?;
        let mut results = Vec::with_capacity(entries.len());
        let mut offset = 0;
        for rows in rows {
            results.push(output[offset..offset + rows as usize].to_vec());
            offset += rows as usize;
        }
        Ok(results)
    }

    pub(super) fn verify_max(&self) -> usize {
        if self.shape.model == crate::bundle::QWEN4 { QWEN_VERIFY_MAX } else { VERIFY_MAX }
    }

    pub(super) fn rows_for(values: &[f32], width: usize, max_rows: usize) -> Result<usize> {
        let count = values.len() / width;
        if !values.len().is_multiple_of(width) || !(1..=max_rows).contains(&count) || !values.iter().all(|value| value.is_finite()) {
            return Err("invalid Straydog speculative rows".into());
        }
        Ok(count)
    }

    pub(super) fn rows(values: &[f32], width: usize) -> Result<usize> {
        Self::rows_for(values, width, VERIFY_MAX)
    }

    /// Up to `self.verify_max()` consecutive tokens through resident layers [begin, end).
    pub fn verify_span(&mut self, begin: usize, end: usize, values: &[f32], position: u64) -> Result<Vec<f32>> {
        let steps = Self::rows_for(values, self.width(), self.verify_max())?;
        if begin >= end || end > self.shape.mtp_layer() + 1 || position > self.shape.context as u64 - steps as u64 {
            return Err("invalid Straydog verification span".into());
        }
        let mut output = vec![0f32; values.len()];
        // SAFETY: `steps` rows in and out.
        check(unsafe {
            ffi::sd_verify_span(self.handle, begin as u64, end as u64, position, steps as u64, values.as_ptr(),
                                output.as_mut_ptr())
        })?;
        Self::finite(&output, "decoder state")?;
        Ok(output)
    }

    /// [`Backend::verify_span`] with its rows left in the workspace, nothing read back (the head reads them there, [`Rows::Layer`]).
    pub fn verify_span_kept(&mut self, begin: usize, end: usize, values: &[f32], position: u64) -> Result<()> {
        let steps = Self::rows_for(values, self.width(), self.verify_max())?;
        if begin >= end || end > self.shape.mtp_layer() + 1 || position > self.shape.context as u64 - steps as u64 {
            return Err("invalid Straydog verification span".into());
        }
        // SAFETY: `steps` rows in; no rows out.
        check(unsafe { ffi::sd_verify_span(self.handle, begin as u64, end as u64, position, steps as u64, values.as_ptr(), std::ptr::null_mut()) }).map(drop)
    }

    /// [`Backend::verify_span`] over the rows the layers before it left in its workspace (a first layer and a PLE layer queued on this
    /// device: nothing uploaded), its rows read back.
    pub fn verify_span_in_place(&mut self, begin: usize, end: usize, steps: usize, position: u64) -> Result<Vec<f32>> {
        let vmax = self.verify_max();
        if begin >= end || end > self.shape.mtp_layer() + 1 || !(1..=vmax).contains(&steps) || position > self.shape.context as u64 - steps as u64 {
            return Err("invalid Straydog verification span".into());
        }
        let mut output = vec![0f32; steps * self.width()];
        // SAFETY: `steps` rows out; no rows in (the span's workspace holds them).
        check(unsafe {
            ffi::sd_verify_span(self.handle, begin as u64, end as u64, position, steps as u64, std::ptr::null(), output.as_mut_ptr())
        })?;
        Self::finite(&output, "decoder state")?;
        Ok(output)
    }

    /// The verification buffers, ahead of what the expert slots and the K/V stage take of the VRAM left.
    pub fn verify_reserve(&mut self) -> Result<()> {
        // SAFETY: a live handle.
        check(unsafe { ffi::sd_verify_reserve(self.handle) }).map(drop)
    }

    /// Up to `self.verify_max()` tokens through resident layers [begin, end) with nothing waited for or read back: their rows stay in the
    /// workspace for [`Backend::ple_front`] to continue from.
    pub fn verify_queue(&mut self, begin: usize, end: usize, values: &[f32], position: u64) -> Result<()> {
        let steps = Self::rows_for(values, self.width(), self.verify_max())?;
        self.verify_queue_rows(begin, end, Some(values), steps, position)
    }

    /// [`Backend::verify_queue`] of `steps` rows, from `values` or (None) from the span's workspace, where the layers
    /// before it or a handoff ([`prefill_handoff`]) left them.
    pub fn verify_queue_rows(&mut self, begin: usize, end: usize, values: Option<&[f32]>, steps: usize, position: u64) -> Result<()> {
        let vmax = self.verify_max();
        if begin >= end || end > self.shape.mtp_layer() + 1 || !(1..=vmax).contains(&steps) || position > self.shape.context as u64 - steps as u64
            || values.is_some_and(|values| values.len() != steps * self.width())
        {
            return Err("invalid Straydog verification span".into());
        }
        let input = values.map_or(std::ptr::null(), <[f32]>::as_ptr);
        // SAFETY: `steps` rows in, or none.
        check(unsafe { ffi::sd_verify_queue(self.handle, begin as u64, end as u64, position, steps as u64, input) }).map(drop)
    }

    /// The PLE layer over the rows [`Backend::verify_queue`] left in `layer`'s workspace, in one wait: the PLE state is
    /// snapshotted first (for [`Backend::ple_replay`]); returns the first layer's rows (kept on the device too) and the
    /// PLE layer's.
    pub fn ple_front(&mut self, prefix: &str, layer: usize, embeddings: &[f32], operands: &[Operand])
                     -> Result<(Vec<f32>, Vec<f32>)> {
        let vmax = self.verify_max();
        let steps = Self::rows_for(embeddings, self.hidden(), vmax)?;
        let state = self.state(&format!("@ple:{prefix}"), 10, self.width() as u64, false)?;
        let snapshot = self.state(&format!("@ple-snapshot:{prefix}"), 10, self.width() as u64, false)?;
        let kept = self.state(&format!("@ple-rows:{prefix}"), vmax as u64, self.width() as u64, false)?;
        let (pointers, kinds) = self.operands(operands)?;
        let (mut first, mut hidden) = (vec![0f32; steps * self.width()], vec![0f32; steps * self.width()]);
        // SAFETY: `steps` rows of each array; the states are this device's.
        check(unsafe {
            ffi::sd_ple_front(self.handle, pointers.as_ptr(), kinds.as_ptr(), state.pointer, snapshot.pointer, kept.pointer,
                              layer as u64, steps as u64, embeddings.as_ptr(), first.as_mut_ptr(), hidden.as_mut_ptr())
        })?;
        Self::finite(&hidden, "decoder state")?;
        Ok((first, hidden))
    }

    /// [`Backend::ple_front`] with nothing read back or waited for: the layers after it continue from the workspace.
    pub fn ple_front_queue(&mut self, prefix: &str, layer: usize, embeddings: &[f32], operands: &[Operand]) -> Result<()> {
        let vmax = self.verify_max();
        let steps = Self::rows_for(embeddings, self.hidden(), vmax)?;
        let state = self.state(&format!("@ple:{prefix}"), 10, self.width() as u64, false)?;
        let snapshot = self.state(&format!("@ple-snapshot:{prefix}"), 10, self.width() as u64, false)?;
        let kept = self.state(&format!("@ple-rows:{prefix}"), vmax as u64, self.width() as u64, false)?;
        let (pointers, kinds) = self.operands(operands)?;
        // SAFETY: `steps` rows of embeddings; the states are this device's; no rows out.
        check(unsafe {
            ffi::sd_ple_front(self.handle, pointers.as_ptr(), kinds.as_ptr(), state.pointer, snapshot.pointer, kept.pointer,
                              layer as u64, steps as u64, embeddings.as_ptr(), std::ptr::null_mut(), std::ptr::null_mut())
        })
        .map(drop)
    }

    /// Plain-decode PLE over the row [`Backend::decode_span_queue`] left in `layer`'s workspace (no snapshot, no wait).
    pub fn ple_decode_queue(&mut self, prefix: &str, layer: usize, embeddings: &[f32], operands: &[Operand]) -> Result<()> {
        let steps = Self::rows_for(embeddings, self.hidden(), self.verify_max())?;
        let state = self.state(&format!("@ple:{prefix}"), 10, self.width() as u64, false)?;
        let (pointers, kinds) = self.operands(operands)?;
        // SAFETY: `steps` rows of embeddings; state is this device's; null snapshot/kept skips rollback copies.
        check(unsafe {
            ffi::sd_ple_front(self.handle, pointers.as_ptr(), kinds.as_ptr(), state.pointer, std::ptr::null_mut(), std::ptr::null_mut(),
                              layer as u64, steps as u64, embeddings.as_ptr(), std::ptr::null_mut(), std::ptr::null_mut())
        })
        .map(drop)
    }

    /// After a partial acceptance: the PLE state back as [`Backend::ple_front`] snapshotted it, then the layer over the
    /// first rows' first `kept` rows (queued, not waited for).
    pub fn ple_replay(&mut self, prefix: &str, embeddings: &[f32], operands: &[Operand]) -> Result<()> {
        let steps = Self::rows_for(embeddings, self.hidden(), self.verify_max())?;
        let state = self.state_entry(&format!("@ple:{prefix}"))?;
        let snapshot = self.state_entry(&format!("@ple-snapshot:{prefix}"))?;
        let kept = self.state_entry(&format!("@ple-rows:{prefix}"))?;
        let (pointers, kinds) = self.operands(operands)?;
        // SAFETY: `steps` rows of the embeddings; the states are this device's.
        check(unsafe {
            ffi::sd_ple_replay(self.handle, pointers.as_ptr(), kinds.as_ptr(), state.pointer, snapshot.pointer, kept.pointer,
                               steps as u64, embeddings.as_ptr())
        })
        .map(drop)
    }

    /// Keep the first `kept` tokens of the last verification of this span.
    pub fn verify_commit(&mut self, begin: usize, end: usize, kept: u64) -> Result<()> {
        // SAFETY: a live handle.
        check(unsafe { ffi::sd_verify_commit(self.handle, begin as u64, end as u64, kept) }).map(drop)
    }

    /// Ensure slot 0 PLE buffers (`@ple:`, `@ple-snapshot:`, `@ple-rows:`) exist before configuring VRAM slots.
    pub fn ensure_ple_slot0_buffers(&mut self, prefix: &str) -> Result<()> {
        let vmax = self.verify_max();
        let _ = self.state(&format!("@ple:{prefix}"), 10, self.width() as u64, false)?;
        let _ = self.state(&format!("@ple-snapshot:{prefix}"), 10, self.width() as u64, false)?;
        let _ = self.state(&format!("@ple-rows:{prefix}"), vmax as u64, self.width() as u64, false)?;
        Ok(())
    }

    /// E2 continuous-batched verification span queue across 2+ ascending VRAM slots.
    pub fn verify_batch_queue(
        &mut self,
        begin: usize,
        end: usize,
        slots: &[BatchSlot],
        values: Option<&[f32]>,
    ) -> Result<()> {
        let vmax = self.verify_max();
        let total_steps: usize = slots.iter().map(|s| s.rows as usize).sum();
        if begin >= end
            || end > self.shape.layers
            || slots.len() < 2
            || !(2..=vmax).contains(&total_steps)
            || values.is_some_and(|v| v.len() != total_steps * self.width())
        {
            return Err("invalid Straydog E2 batch verification span".into());
        }
        let input = values.map_or(std::ptr::null(), <[f32]>::as_ptr);
        // SAFETY: `slots` and optional `values` match `total_steps`; validated on native side.
        check(unsafe {
            ffi::sd_verify_batch_queue(
                self.handle,
                begin as u64,
                end as u64,
                slots.as_ptr(),
                slots.len() as u64,
                input,
            )
        })
        .map(drop)
    }

    /// E2 continuous-batched PLE front over layer 0's workspace (`@ple-rows:{prefix}` holds pre-PLE rows).
    pub fn ple_front_batch(
        &mut self,
        prefix: &str,
        layer: usize,
        slots: &[BatchSlot],
        embeddings: &[f32],
        operands: &[Operand],
    ) -> Result<()> {
        let total_steps: usize = slots.iter().map(|s| s.rows as usize).sum();
        if slots.len() < 2 || embeddings.len() != total_steps * self.hidden() {
            return Err("invalid Straydog E2 batch PLE rows".into());
        }
        let kept = self.state_entry(&format!("@ple-rows:{prefix}"))?;
        let (pointers, kinds) = self.operands(operands)?;
        // SAFETY: operands, slots, kept buffer, and embeddings all validated.
        check(unsafe {
            ffi::sd_ple_front_batch(
                self.handle,
                pointers.as_ptr(),
                kinds.as_ptr(),
                slots.as_ptr(),
                slots.len() as u64,
                kept.pointer,
                layer as u64,
                embeddings.as_ptr(),
            )
        })
        .map(drop)
    }

    /// Offset-aware E2 partial-accept PLE replay for one slot from `@ple-rows:{prefix} + row_off * S`.
    pub fn ple_replay_batch(
        &mut self,
        prefix: &str,
        slot: usize,
        row_off: usize,
        kept_rows: usize,
        embeddings: &[f32],
        operands: &[Operand],
    ) -> Result<()> {
        if kept_rows == 0 || embeddings.len() != kept_rows * self.hidden() {
            return Err("invalid Straydog E2 batch PLE replay".into());
        }
        let kept = self.state_entry(&format!("@ple-rows:{prefix}"))?;
        let (pointers, kinds) = self.operands(operands)?;
        // SAFETY: operands, kept buffer, and embeddings validated.
        check(unsafe {
            ffi::sd_ple_replay_batch(
                self.handle,
                pointers.as_ptr(),
                kinds.as_ptr(),
                slot as u64,
                row_off as u64,
                kept_rows as u64,
                kept.pointer,
                embeddings.as_ptr(),
            )
        })
        .map(drop)
    }

    /// Commit one participating slot across the full `(0..L)` layer range after an E2 batch pass.
    pub fn verify_batch_commit(
        &mut self,
        begin: usize,
        end: usize,
        slot: usize,
        row_off: usize,
        rows_fed: usize,
        kept: usize,
    ) -> Result<()> {
        // SAFETY: live device handle; validated on native side.
        check(unsafe {
            ffi::sd_verify_batch_commit(
                self.handle,
                begin as u64,
                end as u64,
                slot as u64,
                row_off as u64,
                rows_fed as u64,
                kept as u64,
            )
        })
        .map(drop)
    }

    /// Commit multiple participating E2 slots across `(begin..end)` in a single batched DeltaNet replay kernel.
    pub fn verify_batch_commit_many(
        &mut self,
        begin: usize,
        end: usize,
        slots: &[VerifyCommitSlot],
    ) -> Result<()> {
        if slots.is_empty() {
            return Ok(());
        }
        // SAFETY: live device handle and valid `VerifyCommitSlot` slice; validated on native side.
        check(unsafe {
            ffi::sd_verify_batch_commit_many(
                self.handle,
                begin as u64,
                end as u64,
                slots.as_ptr(),
                slots.len() as u64,
            )
        })
        .map(drop)
    }

    /// Abort one participating slot from the pending E2 batch mask (non-fatal per-slot or full-batch failure).
    pub fn verify_batch_abort(&mut self, begin: usize, end: usize, slot: usize) -> Result<()> {
        // SAFETY: live device handle.
        check(unsafe {
            ffi::sd_verify_batch_abort(self.handle, begin as u64, end as u64, slot as u64)
        })
        .map(drop)
    }

    /// [`Backend::verify_commit`] that puts the states back to the first `kept` tokens even where every one was kept: a pass
    /// behind this one ran on them and is given up (pipelined verification, [`Backend::set_window`] first).
    pub fn verify_commit_forced(&mut self, begin: usize, end: usize, kept: u64) -> Result<()> {
        // SAFETY: a live handle.
        check(unsafe { ffi::sd_verify_commit_forced(self.handle, begin as u64, end as u64, kept) }).map(drop)
    }

    /// Pipelined verification on this device (CUDA's partially resident layers; before [`Backend::verify_reserve`]): `windows` a
    /// second window of DeltaNet snapshots for the pass behind one in flight, `freeze` the expert slots kept as they are.
    pub fn pipeline_setup(&mut self, windows: bool, freeze: bool, chain_vocabulary: bool) -> Result<()> {
        // SAFETY: a live handle.
        check(unsafe { ffi::sd_pipeline_setup(self.handle, u64::from(windows) | u64::from(freeze) << 1 | u64::from(chain_vocabulary) << 2) }).map(drop)
    }

    /// The expert slots held as they are, or let swap again (see [`Group::hold_slots`]).
    pub fn hold_slots(&mut self, held: bool) -> Result<()> {
        // SAFETY: a live handle.
        check(unsafe { ffi::sd_freeze_slots(self.handle, u64::from(held)) }).map(drop)
    }

    /// The window (0 or 1) of the pass this device runs or commits next (see [`Backend::pipeline_setup`]).
    pub fn set_window(&mut self, window: usize) -> Result<()> {
        // SAFETY: a live handle.
        check(unsafe { ffi::sd_set_window(self.handle, window as u64) }).map(drop)
    }

    /// Begin a front with fresh snapshot provenance for this window and sequence position.
    pub(crate) fn begin_verify_window(&mut self, window: usize, position: usize, rows: usize) -> Result<u64> {
        let mut epoch = 0;
        // SAFETY: a live handle and an output integer, owned by the front worker.
        check(unsafe { ffi::sd_verify_window_begin(self.handle, window as u64, position as u64, rows as u64, &mut epoch) })?;
        Ok(epoch)
    }

    /// End front tracking after the worker has joined, before ordinary model work resumes.
    pub(crate) fn end_verify_window(&mut self) -> Result<()> {
        let mut epoch = 0;
        // SAFETY: a live handle, with no worker accessing it. Zero rows closes the tracking session.
        check(unsafe { ffi::sd_verify_window_begin(self.handle, 0, 0, 0, &mut epoch) }).map(drop)
    }

    /// Recover the layers reached by this front once it has drained. None selects the replay fallback.
    pub(crate) fn restore_verify_window(&mut self, end: usize, epoch: u64, position: usize, rows: usize) -> Result<Option<u64>> {
        let mut touched = 0;
        // SAFETY: a live handle and output integer. The native side validates provenance before changing state.
        let result = check(unsafe { ffi::sd_verify_window_restore(self.handle, 0, end as u64, epoch, position as u64, rows as u64, &mut touched) })?;
        Ok((result == 0).then_some(touched))
    }

    /// Note what this device's layers' routes have observed (their scores and counts, before a speculative pass); [`Backend::usage_restore`]
    /// puts it back when the pass is given up.
    pub fn usage_mark(&mut self) -> Result<()> {
        // SAFETY: a live handle.
        check(unsafe { ffi::sd_hybrid_usage(self.handle, 0) }).map(drop)
    }

    /// What [`Backend::usage_mark`] noted, put back.
    pub fn usage_restore(&mut self) -> Result<()> {
        // SAFETY: a live handle.
        check(unsafe { ffi::sd_hybrid_usage(self.handle, 1) }).map(drop)
    }

    /// What tells a span running on this device to stop, from another thread ([`SpanAbort::raise`]): honoured by [`Backend::verify_span`] alone (a
    /// span run by any other call ignores it).
    pub fn span_abort(&self) -> SpanAbort {
        // SAFETY: a live handle; the flag comes back with a reference of its own, which the handle gives back when it is dropped.
        SpanAbort(std::ptr::NonNull::new(unsafe { ffi::sd_abort_flag(self.handle) }).expect("a device has a stop flag"))
    }

    /// The head's mixing and vocabulary rows: each row's first maximum, and when asked its
    /// logits (`top` 0) or its `top` greatest (at most 64), and its probability.
    /// When `inv_temp` is `Some(1.0 / T)` with `top > 0` (and `confidence == false`), also computes
    /// exact GPU softmax partition sums `Z` per row (`Scores::TopZ`) for zero-copy `top_p`/`min_p`.
    #[allow(clippy::too_many_arguments)]
    pub fn output_head(&mut self, operands: &[Operand], values: &[f32], logits: bool, top: usize, confidence: bool,
                       split: Option<(u64, *mut c_void)>, inv_temp: Option<f32>) -> Result<Head> {
        let steps = Self::rows_for(values, self.width(), self.verify_max())?;
        self.output_head_rows(operands, Rows::Host(values), steps, logits, top, confidence, split, None, inv_temp).map(|(head, _)| head)
    }

    /// [`Backend::output_head`] of `steps` rows from the host or from a layer's workspace ([`Rows::Layer`]: the last span of a
    /// chained verification), those rows handed back with the head's, in its one wait.
    /// `peer_hc`: the head's three HyperConnection operands on the other device, the rows a layer's in parts (both hold them): the other
    /// mixes them itself for its half of a split head instead of waiting for this device's (see
    /// [`Group::output_head_chained`](crate::group::Group::output_head_chained)).
    #[allow(clippy::too_many_arguments)]
    pub fn output_head_rows(&mut self, operands: &[Operand], rows: Rows, steps: usize, logits: bool, top: usize, confidence: bool,
                            split: Option<(u64, *mut c_void)>, peer_hc: Option<[*mut c_void; 3]>,
                            inv_temp: Option<f32>) -> Result<(Head, Vec<f32>)> {
        let vmax = self.verify_max();
        if !(1..=vmax).contains(&steps) || matches!(rows, Rows::Host(values) if values.len() != steps * self.width()) {
            return Err("invalid Straydog output head rows".into());
        }
        let vocabulary = operands.get(3).map_or(0, |operand| operand.rows);
        if operands.len() != 4 || operands[3].cols != self.hidden() as u64 || !(1..=VOCABULARY).contains(&vocabulary)
            || split.is_some_and(|(split, _)| split == 0 || split >= vocabulary)
        {
            return Err("invalid Straydog output head operands".into());
        }
        let (pointers, kinds) = self.operands(operands)?;
        if top > 64 {
            return Err("invalid Straydog output head operands".into());
        }
        let mut tokens = vec![0i32; steps];
        let top = if logits { top } else { 0 };
        if let Some(t) = inv_temp {
            if top == 0 || confidence || !(t > 0.0 && t.is_finite()) {
                return Err("invalid Straydog output head inv_temp".into());
            }
        }
        let mut scores = (logits && top == 0).then(|| vec![0f32; steps * vocabulary as usize]);
        let target = scores.as_mut().map_or(std::ptr::null_mut(), |scores| scores.as_mut_ptr());
        let mut best = vec![0f32; steps * 2 * top];
        let mut z_out = inv_temp.map(|_| vec![0f32; steps]);
        let mut chosen = confidence.then(|| vec![0f32; steps]);
        let probabilities = chosen.as_mut().map_or(std::ptr::null_mut(), |chosen| chosen.as_mut_ptr());
        let (input, layer) = match rows {
            Rows::Host(values) => (values.as_ptr(), 0),
            Rows::Layer(layer) => (std::ptr::null(), layer as u64),
        };
        let mut hidden = if matches!(rows, Rows::Layer(_)) { vec![0f32; steps * self.width()] } else { Vec::new() };
        // SAFETY: four operands; `steps` rows in; tokens and optional logits, z_out and probabilities sized above.
        check(unsafe {
            match (split, inv_temp) {
                (None, Some(it)) => ffi::sd_output_head_z(self.handle, pointers.as_ptr(), kinds.as_ptr(), steps as u64, vocabulary,
                                                          input, tokens.as_mut_ptr(), top as u64, best.as_mut_ptr(),
                                                          it, z_out.as_mut().unwrap().as_mut_ptr(), layer, hidden.as_mut_ptr()),
                (Some((split, peer)), Some(it)) => ffi::sd_output_head_split_z(self.handle, pointers.as_ptr(), kinds.as_ptr(),
                                                                               steps as u64, vocabulary, split, peer,
                                                                               input, tokens.as_mut_ptr(), top as u64, best.as_mut_ptr(),
                                                                               it, z_out.as_mut().unwrap().as_mut_ptr(), layer,
                                                                               hidden.as_mut_ptr(),
                                                                               peer_hc.as_ref().map_or(std::ptr::null(), |hc| hc.as_ptr())),
                (None, None) => ffi::sd_output_head(self.handle, pointers.as_ptr(), kinds.as_ptr(), steps as u64, vocabulary,
                                                    input, tokens.as_mut_ptr(), target, probabilities, top as u64,
                                                    best.as_mut_ptr(), layer, hidden.as_mut_ptr()),
                (Some((split, peer)), None) => ffi::sd_output_head_split(self.handle, pointers.as_ptr(), kinds.as_ptr(),
                                                                         steps as u64, vocabulary, split, peer,
                                                                         input, tokens.as_mut_ptr(), target,
                                                                         probabilities, top as u64, best.as_mut_ptr(), layer,
                                                                         hidden.as_mut_ptr(),
                                                                         peer_hc.as_ref().map_or(std::ptr::null(), |hc| hc.as_ptr())),
            }
        })?;
        let scores = if let Some(z) = z_out {
            let rows = best.chunks_exact(2 * top).map(|row| top_pairs(row, top)).collect();
            let totals = z.into_iter().map(f64::from).collect();
            Some(Scores::TopZ { rows, totals })
        } else if top > 0 {
            Some(Scores::Top(best.chunks_exact(2 * top).map(|row| top_pairs(row, top)).collect()))
        } else {
            scores.map(Scores::Logits)
        };
        if !hidden.is_empty() {
            Self::finite(&hidden, "decoder state")?;
        }
        Ok(((tokens, scores, chosen), hidden))
    }

    /// MTP layer inputs from token embeddings (rows of 2560) and backbone hidden rows.
    pub fn mtp_prologue(&mut self, operands: &[Operand], embeddings: &[f32], hidden: &[f32]) -> Result<Vec<f32>> {
        let steps = hidden.len() / self.width();
        if !hidden.len().is_multiple_of(self.width()) || !(1..=512).contains(&steps) || embeddings.len() != steps * self.hidden()
            || operands.len() != 4
        {
            return Err("invalid Straydog MTP prologue".into());
        }
        let (pointers, kinds) = self.operands(operands)?;
        let mut output = vec![0f32; hidden.len()];
        // SAFETY: `steps` rows of each array.
        check(unsafe {
            ffi::sd_mtp_prologue(self.handle, pointers.as_ptr(), kinds.as_ptr(), steps as u64, embeddings.as_ptr(),
                                 hidden.as_ptr(), output.as_mut_ptr())
        })?;
        Ok(output)
    }

    /// [`Backend::mtp_prologue`] and then the MTP layer `layer` on its rows, which stay on the device: no copy of them to the host and back.
    /// `steps` of 2 to 512.
    pub fn mtp_prologue_span(&mut self, operands: &[Operand], embeddings: &[f32], hidden: &[f32], layer: usize, position: u64) -> Result<()> {
        let steps = hidden.len() / self.width();
        if !hidden.len().is_multiple_of(self.width()) || !(2..=512).contains(&steps) || steps as u64 > self.prefill_capacity
            || embeddings.len() != steps * self.hidden() || operands.len() != 4 || layer > self.shape.mtp_layer() || position > self.shape.context as u64 - steps as u64
            || !hidden.iter().all(|value| value.is_finite())
        {
            return Err("invalid Straydog MTP prologue span".into());
        }
        let (pointers, kinds) = self.operands(operands)?;
        // SAFETY: `steps` rows of each array; the layer and its capacity checked natively.
        check(unsafe {
            ffi::sd_mtp_prologue_span(self.handle, pointers.as_ptr(), kinds.as_ptr(), steps as u64, embeddings.as_ptr(), hidden.as_ptr(),
                                      layer as u64, position)
        }).map(drop)
    }

    /// One drafting step on this device: the MTP layer's prologue over `embeddings` and the hidden rows, the layer, and
    /// (with the head's four operands after the prologue's four) the vocabulary head on the layer's last row, in one
    /// call with no wait on the host between them. The hidden rows are `hidden`, or (`None`) the last of the
    /// `previous` rows the layer's last step left in its workspace. The head's token and its probability come back.
    #[allow(clippy::too_many_arguments)]
    pub fn draft_step(&mut self, operands: &[Operand], layer: usize, position: u64, embeddings: &[f32], hidden: Option<&[f32]>,
                      previous: u64, split: Option<(u64, *mut c_void)>, top: usize) -> Result<Option<Draft>> {
        let steps = hidden.map_or(1, |hidden| hidden.len() / self.width());
        let head = operands.len() == 8;
        let vocabulary = operands.get(7).map_or(0, |operand| operand.rows);
        if (operands.len() != 4 && !head) || hidden.is_some_and(|hidden| !hidden.len().is_multiple_of(self.width()))
            || !(1..=VERIFY_MAX).contains(&steps) || embeddings.len() != steps * self.hidden()
            || position > self.shape.context as u64 - steps as u64 || hidden.is_none() && !(1..=VERIFY_MAX as u64).contains(&previous)
            || hidden.is_some_and(|hidden| !hidden.iter().all(|value| value.is_finite()))
            || head && (operands[7].cols != self.hidden() as u64 || !(1..=VOCABULARY).contains(&vocabulary)
                        || split.is_some_and(|(split, _)| split == 0 || split >= vocabulary))
        {
            return Err("invalid Straydog drafting step".into());
        }
        let (pointers, kinds) = self.operands(operands)?;
        let (mut token, mut confidence) = (0i32, 0f32);
        let (split, peer) = split.map_or((0, std::ptr::null_mut()), |(split, peer)| (split, peer));
        let top = if head { top } else { 0 };
        let mut best = vec![0f32; 2 * top];
        // SAFETY: four operands of the prologue and, with a head, four of the head; `steps` rows of each array; `top` pairs.
        check(unsafe {
            ffi::sd_draft_step(self.handle, pointers.as_ptr(), kinds.as_ptr(), layer as u64, position, steps as u64,
                               embeddings.as_ptr(), hidden.map_or(std::ptr::null(), <[f32]>::as_ptr), previous,
                               if head { pointers[4..].as_ptr() } else { std::ptr::null() },
                               if head { kinds[4..].as_ptr() } else { std::ptr::null() }, vocabulary, split, peer,
                               &mut token, &mut confidence, top as u64, best.as_mut_ptr())
        })?;
        if !head {
            return Ok(None);
        }
        Self::finite(&[confidence], "draft probability")?;
        Ok(Some(Draft { token, confidence, top: top_pairs(&best, top) }))
    }

    /// Rows `first..first + count` of the rows `layer`'s last drafting step left in its workspace: the drafter's own hidden states.
    pub fn draft_rows(&mut self, layer: usize, first: usize, count: usize) -> Result<Vec<f32>> {
        if count == 0 || first.checked_add(count).is_none_or(|end| end > VERIFY_MAX) {
            return Err("invalid Straydog drafting rows".into());
        }
        let mut rows = vec![0f32; count * self.width()];
        // SAFETY: a live handle; `count` rows of WIDTH floats are written.
        check(unsafe { ffi::sd_draft_rows(self.handle, layer as u64, first as u64, count as u64, rows.as_mut_ptr()) })?;
        Self::finite(&rows, "draft rows")?;
        Ok(rows)
    }

    /// [`Backend::draft_step`]'s prologue and MTP layer (`operands`: the prologue's four) queued with nothing waited for, on a
    /// layer in parts: the group queues both devices' before [`Backend::draft_head`].
    pub fn draft_queue(&mut self, operands: &[Operand], layer: usize, position: u64, embeddings: &[f32], hidden: Option<&[f32]>,
                       previous: u64) -> Result<()> {
        let steps = hidden.map_or(1, |hidden| hidden.len() / self.width());
        if operands.len() != 4 || hidden.is_some_and(|hidden| !hidden.len().is_multiple_of(self.width()))
            || !(1..=VERIFY_MAX).contains(&steps) || embeddings.len() != steps * self.hidden()
            || position > self.shape.context as u64 - steps as u64 || hidden.is_none() && !(1..=VERIFY_MAX as u64).contains(&previous)
            || hidden.is_some_and(|hidden| !hidden.iter().all(|value| value.is_finite()))
        {
            return Err("invalid Straydog drafting step".into());
        }
        let (pointers, kinds) = self.operands(operands)?;
        // SAFETY: the prologue's four operands; `steps` rows of each array.
        check(unsafe {
            ffi::sd_draft_queue(self.handle, pointers.as_ptr(), kinds.as_ptr(), layer as u64, position, steps as u64,
                                embeddings.as_ptr(), hidden.map_or(std::ptr::null(), <[f32]>::as_ptr), previous)
        })
        .map(drop)
    }

    /// The head (`operands`: its four) on row `row` of the rows [`Backend::draft_queue`] left in `layer`'s workspace: the
    /// draft's token and its probability. A split call requires exclusive ownership of the actual peer Backend too;
    /// the native operation mutates its scratch, staging and link state.
    /// `peer_hc`: the head's three HyperConnection operands on the other device, a layer in parts (both hold the rows the head reads):
    /// the other mixes them itself instead of waiting for this device's (see [`Group::draft_step`](crate::group::Group::draft_step)).
    pub fn draft_head(&mut self, operands: &[Operand], layer: usize, row: u64, split: Option<(u64, *mut c_void)>, top: usize,
                      peer_hc: Option<[*mut c_void; 3]>) -> Result<Draft> {
        let vocabulary = operands.get(3).map_or(0, |operand| operand.rows);
        if operands.len() != 4 || operands[3].cols != self.hidden() as u64 || !(1..=VOCABULARY).contains(&vocabulary)
            || row >= VERIFY_MAX as u64 || split.is_some_and(|(split, _)| split == 0 || split >= vocabulary)
        {
            return Err("invalid Straydog drafting head".into());
        }
        let (pointers, kinds) = self.operands(operands)?;
        let (mut token, mut confidence) = (0i32, 0f32);
        let (split, peer) = split.map_or((0, std::ptr::null_mut()), |(split, peer)| (split, peer));
        let peer_hc = peer_hc.filter(|_| split != 0);
        let mut best = vec![0f32; 2 * top];
        // SAFETY: the head's four operands; one token and probability out, `top` pairs.
        check(unsafe {
            ffi::sd_draft_head(self.handle, pointers.as_ptr(), kinds.as_ptr(), layer as u64, row, vocabulary, split, peer,
                               &mut token, &mut confidence, top as u64, best.as_mut_ptr(),
                               peer_hc.as_ref().map_or(std::ptr::null(), |hc| hc.as_ptr()))
        })?;
        Self::finite(&[confidence], "draft probability")?;
        Ok(Draft { token, confidence, top: top_pairs(&best, top) })
    }

    /// Drain queued drafting work when the request fails before its head runs.
    pub(crate) fn draft_drain(&mut self) -> Result<()> {
        // SAFETY: this Backend exclusively owns its live device and every stream being drained.
        check(unsafe { ffi::sd_draft_drain(self.handle) }).map(drop)
    }

    pub(crate) fn draft_vocabulary_info(&self, vocabulary: u64, top: u64) -> Result<(u64, u64, u64)> {
        let (mut rows, mut extras, mut read_rows) = (0, 0, 0);
        // SAFETY: a live device and three output counters; the query reads native metadata only.
        check(unsafe { ffi::sd_draft_vocabulary_info(self.handle, vocabulary, top, &mut rows, &mut extras, &mut read_rows) })?;
        Ok((rows, extras, read_rows))
    }

    pub(crate) fn head_timing_enable(&mut self, enabled: bool) -> Result<()> {
        // SAFETY: this Backend exclusively owns its device; native timing requires explicit profiling outside capture.
        check(unsafe { ffi::sd_head_timing_enable(self.handle, c_int::from(enabled)) }).map(drop)
    }

    pub(crate) fn head_timing(&self) -> Result<([u64; 2], [f64; 6])> {
        let (mut calls, mut milliseconds) = ([0; 2], [0.0; 6]);
        // SAFETY: two call counters and the six timing accumulators defined in the native header.
        check(unsafe { ffi::sd_head_timing_read(self.handle, calls.as_mut_ptr(), milliseconds.as_mut_ptr()) })?;
        Ok((calls, milliseconds))
    }

    /// A draft's vocabulary when the head is split (see `sd_draft_vocabulary`): `head`'s rows [0, rows) and the rows of `tokens`
    /// (each at least `rows`), after the ones given before unless `reset`.
    pub fn draft_vocabulary(&mut self, head: &Operand, rows: u64, tokens: &[u32], reset: bool) -> Result<()> {
        let entry = self.prepare(head)?;
        let tokens: Vec<i32> = tokens.iter().map(|token| *token as i32).collect();
        // SAFETY: `tokens` holds `count` ids; the native side checks the head allocation and every id.
        check(unsafe {
            ffi::sd_draft_vocabulary(self.handle, entry.pointer, entry.kind, head.rows, rows, tokens.as_ptr(), tokens.len() as u64,
                                     c_int::from(reset))
        })
        .map(drop)
    }

    /// Feed the MTP layer one batch of prompt pairs, the hidden rows coming from `stash`'s
    /// decoder workspace (see `sd_mtp_prompt_rows`).
    #[allow(clippy::too_many_arguments)]
    pub fn mtp_prompt_rows(&mut self, stash: &Backend, operands: &[Operand], stash_layer: usize, first: usize,
                           count: usize, previous: Option<&[f32]>, embeddings: &[f32], position: u64, layer: usize)
                           -> Result<()> {
        if count == 0 || count > 512 || embeddings.len() != count * self.hidden() || operands.len() != 4
            || previous.is_some_and(|row| row.len() != self.width())
        {
            return Err("invalid Straydog MTP prompt rows".into());
        }
        let (pointers, kinds) = self.operands(operands)?;
        // SAFETY: `count` embedding rows, one previous row or none; the native side checks both
        // workspaces and the operands.
        check(unsafe {
            ffi::sd_mtp_prompt_rows(self.handle, pointers.as_ptr(), kinds.as_ptr(), stash.handle, stash_layer as u64,
                                    first as u64, count as u64, previous.map_or(std::ptr::null(), <[f32]>::as_ptr),
                                    embeddings.as_ptr(), position, layer as u64)
        })?;
        Ok(())
    }

    /// PLE for up to four rows with the one-row arithmetic (speculative verification).
    pub fn ple_rows(&mut self, prefix: &str, values: &[f32], embeddings: &[f32], operands: &[Operand]) -> Result<Vec<f32>> {
        let steps = Self::rows(values, self.width())?;
        if Self::rows(embeddings, self.hidden())? != steps {
            return Err("invalid Straydog speculative rows".into());
        }
        let state = self.state_entry(&format!("@ple:{prefix}"))?;
        let (pointers, kinds) = self.operands(operands)?;
        let mut output = vec![0f32; values.len()];
        // SAFETY: `steps` rows of each array; the state is this device's.
        check(unsafe {
            ffi::sd_ple_rows(self.handle, pointers.as_ptr(), kinds.as_ptr(), state.pointer, steps as u64,
                             embeddings.as_ptr(), values.as_ptr(), output.as_mut_ptr())
        })?;
        Ok(output)
    }
}
