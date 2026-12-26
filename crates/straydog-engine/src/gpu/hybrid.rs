//! Partial-residency hybrid MoE registration, expert slots, rebalancing, and diagnostics.

use std::ffi::{c_int, c_void};
use straydog_gpu::ffi;
use super::*;

impl Backend {
    // ---- partial residency ----

    /// Pin a layer's shared expert and router and bind its authenticated host expert banks.
    pub fn register_hybrid_moe(&mut self, prefix: &str, operands: &[Operand], banks: [&[u8]; 3], experts: u64,
                               kinds: [u32; 3]) -> Result<()> {
        let (width, hidden) = (self.shape.expert_width, self.shape.hidden);
        let shapes = [(width as u64, hidden as u64), (width as u64, hidden as u64), (hidden as u64, width as u64), (experts, hidden as u64),
                      (1, hidden as u64)];
        let sizes = [formats::matrix_bytes(kinds[0], width, hidden), formats::matrix_bytes(kinds[1], width, hidden),
                     formats::matrix_bytes(kinds[2], hidden, width)];
        if kinds.iter().any(|kind| !formats::CPU_EXPERT_KINDS.contains(kind)) {
            return Err("unsupported Straydog hybrid expert format".into());
        }
        if !(10..=512).contains(&experts) || operands.len() != 5 || self.plans.contains_key(prefix)
            || operands.iter().zip(shapes).any(|(operand, shape)| (operand.rows, operand.cols) != shape)
            || banks.iter().zip(sizes).any(|(bank, size)| size.is_none_or(|size| bank.len() as u64 != experts * size as u64))
        {
            return Err("invalid Straydog hybrid MoE geometry".into());
        }
        let workspace = self.state_entry("@moe:workspace")?;
        let capacity = (workspace.rows - 65536) / MOE_ROW;
        let (pointers, dense_kinds) = self.operands(operands)?;
        let host: Vec<*const u8> = banks.iter().map(|bank| bank.as_ptr()).collect();
        let routed: Vec<c_int> = kinds.iter().map(|kind| *kind as c_int).collect();
        // SAFETY: the banks stay mapped while this device lives (the model drops it first).
        let plan = pointer(unsafe {
            ffi::sd_hybrid_moe_create(self.handle, pointers.as_ptr(), dense_kinds.as_ptr(), routed.as_ptr(), experts,
                                      host.as_ptr(), workspace.pointer, capacity)
        })?;
        self.plans.insert(prefix.to_string(), plan);
        self.slot_bytes = self.slot_bytes.max(expert_bytes(kinds, self.shape));
        Ok(())
    }

    /// Attach (or overwrite) a per-expert F32 selection-only router bias on every resident/hybrid/rows/helper MoE plan registered under `prefix`.
    /// Returns the number of plans updated on this backend.
    pub fn set_moe_router_bias(&mut self, prefix: &str, bias: &[f32]) -> Result<usize> {
        let mut targets = Vec::new();
        if let Some(&plan) = self.plans.get(prefix) {
            targets.push(plan);
        }
        if let Some(&plan) = self.rows_plans.get(prefix) {
            targets.push(plan);
        }
        if let Some(&plan) = self.helper_plans.get(prefix) {
            targets.push(plan);
        }
        if targets.is_empty() {
            return Ok(0);
        }
        if bias.len() != self.shape.experts {
            return Err(format!(
                "invalid Straydog MoE router bias length {} (expected {})",
                bias.len(),
                self.shape.experts,
            ));
        }
        let key = format!("{prefix}router_bias");
        let bytes = bytemuck_bytes(bias);
        let entry = if let Some(&existing) = self.cache.get(&key) {
            if (existing.rows, existing.cols) != (1, bias.len() as u64) {
                return Err("cached Straydog router bias shape mismatch".into());
            }
            // SAFETY: live device handle, existing allocation of exact byte length `bytes.len()`.
            check(unsafe { ffi::sd_write(self.handle, existing.pointer, bytes.as_ptr().cast(), bytes.len() as u64) })?;
            existing
        } else {
            let operand = Operand::bytes(&key, bytes, 0, 1, bias.len() as u64);
            let entry = self.prepare(&operand)?;
            self.resident.insert(key);
            entry
        };
        for &plan in &targets {
            // SAFETY: live device handle, registered MoE plan, and resident device allocation of `bias.len()` floats.
            check(unsafe { ffi::sd_moe_router_bias(self.handle, plan, entry.pointer.cast_const(), bias.len() as u64) })?;
        }
        Ok(targets.len())
    }

    /// Attach (or overwrite) a per-expert uint8 hard-exclusion active mask (1 = active, 0 = pruned) on every MoE plan under `prefix`.
    /// Returns the number of plans updated on this backend.
    pub fn set_moe_active_mask(&mut self, prefix: &str, mask: &[u8]) -> Result<usize> {
        let mut targets = Vec::new();
        if let Some(&plan) = self.plans.get(prefix) {
            targets.push(plan);
        }
        if let Some(&plan) = self.rows_plans.get(prefix) {
            targets.push(plan);
        }
        if let Some(&plan) = self.helper_plans.get(prefix) {
            targets.push(plan);
        }
        if targets.is_empty() {
            return Ok(0);
        }
        if mask.len() != self.shape.experts {
            return Err(format!(
                "invalid Straydog MoE active mask length {} (expected {})",
                mask.len(),
                self.shape.experts,
            ));
        }
        let active_count = mask.iter().filter(|&&b| b != 0).count();
        if active_count < self.shape.routes {
            return Err(format!(
                "Straydog MoE active mask keeps {active_count} experts (minimum {})",
                self.shape.routes,
            ));
        }
        let cols = mask.len().div_ceil(4);
        let mut padded = vec![0u8; cols * 4];
        padded[..mask.len()].copy_from_slice(mask);
        let key = format!("{prefix}active_mask");
        let entry = if let Some(&existing) = self.cache.get(&key) {
            if (existing.rows, existing.cols) != (1, cols as u64) {
                return Err("cached Straydog active mask shape mismatch".into());
            }
            // SAFETY: live device handle, existing allocation of exact byte length `padded.len()`.
            check(unsafe { ffi::sd_write(self.handle, existing.pointer, padded.as_ptr().cast(), padded.len() as u64) })?;
            existing
        } else {
            let operand = Operand::bytes(&key, &padded, 0, 1, cols as u64);
            let entry = self.prepare(&operand)?;
            self.resident.insert(key);
            entry
        };
        for &plan in &targets {
            // SAFETY: live device handle, registered MoE plan, and resident device + host buffers of `mask.len()` bytes.
            check(unsafe {
                ffi::sd_moe_active_mask(self.handle, plan, entry.pointer.cast_const(), mask.as_ptr(), mask.len() as u64)
            })?;
        }
        Ok(targets.len())
    }

    /// The routed experts a layer of this device's `layers` has beyond the slots, on average, with `stage` staging slots: what a wide read's layer
    /// has to bring over the bus, to size the staging slots for it ([`Group::create_expert_slots`]).
    /// The bytes of one expert slot as [`Backend::create_expert_slots`] makes them: the largest expert of the device's partially resident
    /// layers, at 256 bytes; 0 for a device with none.
    pub fn slot_bytes(&self) -> u64 {
        self.slot_bytes.div_ceil(256) * 256
    }

    pub fn experts_beyond_slots(&self, layers: u64, stage: u64, margin: u64) -> Result<u64> {
        let slot = (if self.slot_bytes > 0 { self.slot_bytes } else { expert_bytes([42, 42, 42], self.shape) }).div_ceil(256) * 256;
        let cache = self.slots_that_fit(stage, margin, slot)?;
        Ok((layers * self.shape.experts as u64).saturating_sub(cache) / layers.max(1))
    }

    /// Give the remaining budget to expert cache slots; the cache slot count.
    ///
    /// A device allocation that answers code 2 is rolled back in the library, then tried again here: the staging count
    /// halves from `stage` down to 2, and only then the cache halves down to 0. The cache is never shrunk inside the
    /// library. When the only refusal left at stage 2 is the page-locked staging mirror, the pool starts without that
    /// mirror ([`Self::expert_slot_mirror`]).
    pub fn create_expert_slots(&mut self, stage: u64, margin: u64) -> Result<u64> {
        let slot = (if self.slot_bytes > 0 { self.slot_bytes } else { expert_bytes([42, 42, 42], self.shape) }).div_ceil(256) * 256;
        let mut stage = stage.max(2);
        let mut cache = self.slots_that_fit(stage, margin, slot)?;
        let mut mirror = true;
        loop {
            // SAFETY: a live handle. A code 2 refusal rolls the partial pool back before it returns.
            match check(unsafe { ffi::sd_expert_slots(self.handle, cache, stage, slot, c_int::from(mirror)) }) {
                Ok(_) => {
                    (self.slot_stage, self.slot_margin, self.slot_size, self.slot_mirror) = (stage, margin, slot, mirror);
                    let accepted = if kv_cache_retention_requested() {
                        let nominal = self.memory_accounting()?.pool_requested;
                        let stage_bytes = stage.checked_mul(slot).ok_or("Straydog stage size overflow")?;
                        let arena = nominal.checked_sub(stage_bytes).ok_or("Straydog expert pool smaller than stage")?;
                        if arena % slot != 0 { return Err("Straydog expert pool size is not an integer cache".into()); }
                        arena / slot
                    } else { cache };
                    return Ok(accepted);
                }
                Err(error) => {
                    let Some(next) = next_slot_attempt(stage, cache, mirror, &error) else { return Err(error) };
                    let cache_next = if next.refit { self.slots_that_fit(next.stage, margin, slot)? } else { next.cache };
                    eprintln!("Straydog expert slots: stage {stage} cache {cache} mirror {mirror} was refused; trying stage {} cache {cache_next} mirror {}", next.stage, next.mirror);
                    stage = next.stage;
                    cache = cache_next;
                    mirror = next.mirror;
                }
            }
        }
    }

    /// The staging slots were given a page-locked host mirror.
    pub fn expert_slot_mirror(&self) -> bool {
        self.slot_mirror
    }

    pub(super) fn slots_that_fit(&self, stage: u64, margin: u64, slot: u64) -> Result<u64> {
        if kv_cache_retention_requested() {
            let cap = 65536u64.checked_sub(stage).ok_or("Straydog expert stage exceeds slot limit")?;
            let (mut cache, mut nominal, mut reserve) = (0, 0, 0);
            // SAFETY: a live handle and out-parameters. Native predicts a replacement pool without GPU operations.
            // It includes a not-yet-created CPU-partial buffer; extra=0 requests no other workspace.
            let planned = check(unsafe { ffi::sd_expert_slots_plan(self.handle, cap, stage, slot, margin, 0,
                                                                  &mut cache, &mut nominal, &mut reserve) });
            return slot_plan_estimate(planned.map(|_| cache));
        }
        let (used, budget) = self.memory()?;
        let free = i128::from(budget) - i128::from(used) - i128::from(margin) - i128::from(stage * slot) - 8192 * 4;
        Ok((free.max(0) as u64) / slot)
    }

    /// Delegate absent routed experts to `engine`, which must outlive this device.
    pub fn attach_cpu(&mut self, engine: &CpuExperts) -> Result<()> {
        // SAFETY: a live CPU expert engine; the model drops its devices first.
        check(unsafe { ffi::sd_hybrid_attach_cpu(self.handle, engine.handle()) }).map(drop)
    }

    /// Development (tests/router_gpu.rs): a partially resident layer's router, `experts` rows of 2560 values of GGML kind 30 (BF16) or 0 (F32), and
    /// its shared expert's one-row gate, run on `input` (rows of 2560) by the separate kernels and by the one kernel that replaces them; with `assist`
    /// more than 0 the GPU assists that many absent routes of a row, as the export marks them.
    pub fn route_check(&mut self, router: (&[u8], u32), gate: (&[u8], u32), experts: u64, input: &[f32], repeats: u32, assist: u32) -> Result<RouteCheck> {
        self.route_check_with_bias(router, gate, experts, input, None, repeats, assist)
    }

    /// Like [`Backend::route_check`], with an optional per-expert F32 selection-only `router_bias`.
    #[allow(clippy::too_many_arguments)]
    pub fn route_check_with_bias(&mut self, router: (&[u8], u32), gate: (&[u8], u32), experts: u64, input: &[f32],
                                 router_bias: Option<&[f32]>, repeats: u32, assist: u32) -> Result<RouteCheck> {
        self.route_check_with_mask(router, gate, experts, input, router_bias, None, repeats, assist)
    }

    /// Like [`Backend::route_check`], with optional per-expert `router_bias` and uint8 `active_mask` (1 = active, 0 = pruned).
    #[allow(clippy::too_many_arguments)]
    pub fn route_check_with_mask(&mut self, router: (&[u8], u32), gate: (&[u8], u32), experts: u64, input: &[f32],
                                 router_bias: Option<&[f32]>, active_mask: Option<&[u8]>, repeats: u32, assist: u32) -> Result<RouteCheck> {
        let hidden = self.hidden();
        if input.is_empty() || input.len() % hidden != 0 {
            return Err(format!("a router check takes whole rows of {hidden} values"));
        }
        if let Some(bias) = router_bias {
            if bias.len() as u64 != experts {
                return Err(format!("router bias length {} does not match {experts} experts", bias.len()));
            }
        }
        if let Some(mask) = active_mask {
            if mask.len() as u64 != experts {
                return Err(format!("active mask length {} does not match {experts} experts", mask.len()));
            }
            let active_count = mask.iter().filter(|&&b| b != 0).count();
            if active_count < self.shape.routes {
                return Err(format!("active mask keeps {active_count} experts (minimum {})", self.shape.routes));
            }
        }
        let rows = input.len() / hidden;
        let experts_usize = experts as usize;
        let mut fused: c_int = 0;
        let mut out = RouteCheck {
            fused: false,
            scores: vec![0.0; 2 * rows * (experts_usize + 1)],
            selected: vec![0; 2 * rows * 10],
            probabilities: vec![0.0; 2 * rows * 11],
            exported: vec![0.0; 2 * rows * ROUTE_ROW_FLOATS],
        };
        let bias_ptr = router_bias.map_or(std::ptr::null(), |b| b.as_ptr());
        let mask_ptr = active_mask.map_or(std::ptr::null(), |m| m.as_ptr());
        // SAFETY: a live handle; the buffers hold the sizes sd_hybrid_route_check_mask documents for these rows and experts.
        check(unsafe {
            ffi::sd_hybrid_route_check_mask(self.handle, router.0.as_ptr().cast(), router.1 as c_int, gate.0.as_ptr().cast(), gate.1 as c_int, experts,
                                            rows as u64, input.as_ptr(), repeats, assist, bias_ptr, mask_ptr, &mut fused, out.scores.as_mut_ptr(),
                                            out.selected.as_mut_ptr(), out.probabilities.as_mut_ptr(), out.exported.as_mut_ptr())
        })?;
        out.fused = fused != 0;
        Ok(out)
    }

    /// Speed first: a route the CPU would run, of a router weight below `floor`, is left out of its token (0: none).
    pub fn route_floor(&mut self, floor: f32) -> Result<()> {
        // SAFETY: a live handle and a plain value.
        check(unsafe { ffi::sd_hybrid_route_floor(self.handle, floor) }).map(drop)
    }

    /// Whether a prompt batch's experts beyond the slots with the fewest rows go to the CPU instead of over the bus (on unless turned off).
    pub fn prompt_share(&mut self, on: bool) -> Result<()> {
        // SAFETY: a live handle and a plain value.
        check(unsafe { ffi::sd_hybrid_prompt_share(self.handle, i32::from(on)) }).map(drop)
    }

    /// Finish the expert-slot copies already in flight before issuing another refresh.
    pub(crate) fn drain_slot_copies(&mut self) -> Result<()> {
        // SAFETY: a live handle whose copy stream and background copier belong to this backend.
        check(unsafe { ffi::sd_hybrid_drain(self.handle) }).map(drop)
    }

    /// Cache the highest-scoring experts by recent routing; 0 refreshes everything and waits.
    pub fn rebalance(&mut self, max_swaps: u64) -> Result<()> {
        // SAFETY: a live handle.
        check(unsafe { ffi::sd_hybrid_rebalance(self.handle, max_swaps) }).map(drop)
    }

    /// The layer a partially resident plan is of, from its prefix ("blk.12.").
    pub(super) fn routed_layer(prefix: &str) -> Option<usize> {
        prefix.strip_prefix("blk.")?.strip_suffix('.')?.parse().ok()
    }

    /// The decode and verification rows each partially resident layer routed to each of its experts since the last clear (`clear` zeroes the counts
    /// as they are read): (layer, routes to each expert on the device, routes to each on the host).
    pub fn route_counts(&self, clear: bool) -> Result<Vec<(usize, Vec<u32>, Vec<u32>)>> {
        let mut counted = Vec::new();
        for (prefix, &plan) in &self.plans {
            let Some(layer) = Self::routed_layer(prefix) else { continue };
            let mut out = vec![0u32; 2 * 512];
            // SAFETY: a live handle and plan, and room for the counts of 512 experts on each side (a plan has no more).
            let experts = check(unsafe { ffi::sd_hybrid_routes(self.handle, plan, out.as_mut_ptr(), out.len() as u64, c_int::from(clear)) })? as usize;
            if experts > 0 {
                counted.push((layer, out[..experts].to_vec(), out[experts..2 * experts].to_vec()));
            }
        }
        Ok(counted)
    }

    /// Where each partially resident layer's experts are now: (layer, 1 for an expert in a slot, 2 for one on its way into one, 0 for one on the
    /// host alone). The GPU is not waited for.
    pub fn expert_places(&self) -> Result<Vec<(usize, Vec<u8>)>> {
        let mut placed = Vec::new();
        for (prefix, &plan) in &self.plans {
            let Some(layer) = Self::routed_layer(prefix) else { continue };
            let mut out = vec![0u8; 512];
            // SAFETY: a live handle and plan, and room for the places of 512 experts (a plan has no more).
            let experts = check(unsafe { ffi::sd_hybrid_places(self.handle, plan, out.as_mut_ptr(), out.len() as u64) })? as usize;
            if experts > 0 {
                out.truncate(experts);
                placed.push((layer, out));
            }
        }
        Ok(placed)
    }

    /// Set the scores a partially resident layer's experts are ranked by from `rates`, the routes a token to each (the moving average they come to
    /// at that rate); whether this device has the layer.
    pub fn seed_scores(&mut self, layer: usize, rates: &[f64]) -> Result<bool> {
        let Some(&plan) = self.plans.get(&format!("blk.{layer}.")) else { return Ok(false) };
        // SAFETY: a live handle and plan, and a rate for each of its experts (checked there).
        check(unsafe { ffi::sd_hybrid_seed(self.handle, plan, rates.as_ptr(), rates.len() as u64) })?;
        Ok(true)
    }

    /// One bounded refresh of the expert slots by their experts' scores, never waiting for its copies: the swaps still on their way after it (0: none
    /// wanted), the pool's size and what it holds.
    pub fn refresh_slots(&mut self, max_swaps: u64) -> Result<(u64, u64, u64)> {
        let (mut pending, mut slots, mut held) = (0, 0, 0);
        // SAFETY: a live handle and out-parameters.
        check(unsafe { ffi::sd_hybrid_refresh(self.handle, max_swaps, &mut pending, &mut slots, &mut held) })?;
        Ok((pending, slots, held))
    }

    /// The expert pool's size and what it holds.
    pub fn slots(&self) -> Result<(u64, u64)> {
        let (mut slots, mut held) = (0, 0);
        // SAFETY: a live handle and out-parameters.
        check(unsafe { ffi::sd_hybrid_slots(self.handle, &mut slots, &mut held) })?;
        Ok((slots, held))
    }

    /// Native counters for the optional expert-cache retention path; reading them does not synchronize the GPU.
    pub fn kv_cache_retain_stats(&self) -> Result<[u64; 16]> {
        let mut values = [0; 16];
        // SAFETY: a live handle and storage for the documented sixteen counters.
        check(unsafe { ffi::sd_expert_slots_retain_stats(self.handle, values.as_mut_ptr(), values.len() as u64) })?;
        Ok(values)
    }

    /// A synchronized diagnostic snapshot of occupied cache slots: layer, expert, group, slot, address, payload bytes, layout mask, byte hash.
    /// Hashes cover the complete expert image as it is stored, including packed gate/up matrices, and exclude unused slot padding.
    pub fn expert_cache_residency(&mut self) -> Result<Vec<[u64; 8]>> {
        let mut rows = 0;
        // SAFETY: a live exclusive handle and a valid row-count output; a null buffer requests the required size.
        check(unsafe { ffi::sd_expert_slots_residency(self.handle, std::ptr::null_mut(), 0, &mut rows) })?;
        let count = usize::try_from(rows).map_err(|_| "expert cache residency size overflow")?;
        let mut values = vec![[0; 8]; count];
        // SAFETY: eight u64 words per row, exactly the capacity queried above; the handle remains exclusive between calls.
        check(unsafe { ffi::sd_expert_slots_residency(self.handle, values.as_mut_ptr().cast(), rows, &mut rows) })?;
        if usize::try_from(rows).ok() != Some(count) { return Err("expert cache residency changed during snapshot".into()); }
        Ok(values)
    }

    pub fn enable_assist(&mut self, routes: u32) -> Result<u64> {
        let mut mapped = 0;
        // SAFETY: a live handle and an out-parameter.
        check(unsafe { ffi::sd_hybrid_assist(self.handle, routes, &mut mapped) })?;
        Ok(mapped)
    }

    /// The most absent routes a layer's GPU takes that this build tries (CUDA 2, staged; HIP 4).
    pub fn assist_cap() -> u32 {
        // SAFETY: a constant of the library.
        unsafe { ffi::sd_hybrid_assist_cap() }
    }

    /// The pinned tier of the partially resident layer whose gate bank starts at `from_gate`: per expert, its gate, up and down bytes in
    /// page-locked memory of the engine's (null: read from its bank), or `None` to clear it. Ok(false) where no layer has that bank.
    /// Readers in flight are waited for; the memory must stay page-locked and unchanged until the tier is cleared or replaced.
    pub fn set_tier(&mut self, from_gate: *const u8, tier: Option<&[[*const u8; 3]]>) -> Result<bool> {
        let mut found = 0u64;
        let status = match tier {
            Some(experts) => {
                let roles: [Vec<*const u8>; 3] = std::array::from_fn(|role| experts.iter().map(|expert| expert[role]).collect());
                // SAFETY: a live handle; three arrays of experts.len() addresses that live through the call (the library copies them).
                unsafe {
                    ffi::sd_hybrid_tier(self.handle, from_gate.cast(), experts.len() as u64, roles[0].as_ptr(), roles[1].as_ptr(), roles[2].as_ptr(),
                                        &mut found)
                }
            }
            // SAFETY: a live handle; null arrays clear the tier.
            None => unsafe { ffi::sd_hybrid_tier(self.handle, from_gate.cast(), 0, std::ptr::null(), std::ptr::null(), std::ptr::null(), &mut found) },
        };
        check(status)?;
        Ok(found == 1)
    }

    /// Change the assist level alone, once [`Backend::enable_assist`] has mapped the banks. The layers' captured graphs, which
    /// carry the level, are dropped when it changes: the next pass captures them again.
    pub fn set_assist_level(&mut self, level: u32) -> Result<()> {
        // SAFETY: a live handle and a plain value.
        check(unsafe { ffi::sd_hybrid_assist_level(self.handle, level) }).map(drop)
    }

    /// Whether this device's verifications through partially resident layers run their rows as two interleaved groups
    /// (STRAYDOG_INTERLEAVE=1 or 0 holds it whatever this says).
    pub fn set_interleave(&mut self, on: bool) -> Result<()> {
        // SAFETY: a live handle and a plain value.
        check(unsafe { ffi::sd_hybrid_interleave(self.handle, i32::from(on)) }).map(drop)
    }

    /// Take the page lock of a mapped range, made by [`lock_host_range`] (on any thread), as this device's: it is released when this drops,
    /// before the range is unmapped.
    pub fn adopt_host(&mut self, range: &[u8]) {
        self.registered.push(range.as_ptr().cast_mut().cast());
    }

    /// Stop this device's assist reading the layer whose gate bank is `gate` in place (the copies of its experts that were in flight and the graphs
    /// that hold the view are waited for, the graphs dropped): whether this device holds the layer. Its banks are then read as any layer's that is
    /// not page-locked; [`Backend::release_host`] gives the locks up.
    pub fn unmap_banks(&mut self, gate: &[u8]) -> Result<bool> {
        let mut found = 0;
        // SAFETY: a live handle, an address that is only compared, and an out-parameter.
        check(unsafe { ffi::sd_hybrid_unmap(self.handle, gate.as_ptr().cast(), &mut found) })?;
        Ok(found != 0)
    }

    /// Point the plan on this device whose gate bank is at `from_gate` at the same banks in `to` (gate, up, down): the engine's page-locked copies
    /// (`copy`), or the model's mapping again before the copies are freed. Nothing on the device reads the old memory when it returns (the in-flight
    /// copies, the kernels and graphs that read the banks in place, and the CPU's workers are waited for); the assist's view of the layer is dropped, and
    /// [`Backend::enable_assist`] maps the new memory. Whether this device holds the layer.
    pub fn repoint_banks(&mut self, from_gate: *const u8, to: crate::banks::Banks, copy: bool) -> Result<bool> {
        let mut found = 0;
        // SAFETY: a live handle, an address that is only compared, six addresses the caller keeps alive (the allocations' starts are read only for copies)
        // and an out-parameter.
        check(unsafe {
            ffi::sd_hybrid_repoint(self.handle, from_gate.cast(), to.start.as_ptr(), to.base.as_ptr(), c_int::from(copy), &mut found)
        })?;
        Ok(found != 0)
    }

    /// Give up the page lock of a range this device adopted ([`Backend::adopt_host`]), after [`Backend::unmap_banks`]: the pages are the system's
    /// to page again and the commit they held is given back. A range that was not adopted is left alone.
    pub fn release_host(&mut self, range: &[u8]) -> Result<()> {
        let start: *mut c_void = range.as_ptr().cast_mut().cast();
        let Some(at) = self.registered.iter().position(|&held| held == start) else { return Ok(()) };
        // SAFETY: registered by `lock_host_range` and adopted; the mapping is alive (the caller holds the weights).
        check(unsafe { ffi::sd_host_unregister(start) })?;
        self.registered.swap_remove(at);
        Ok(())
    }

    pub fn hybrid_counts(&self) -> Result<[u64; 11]> {
        let mut values = [0u64; 11];
        let [a, b, c, d, e, f, g, h, i, j, k] = &mut values;
        // SAFETY: four out-parameters each, then one, then two.
        check(unsafe { ffi::sd_hybrid_counts(self.handle, a, b, c, d) })?;
        check(unsafe { ffi::sd_hybrid_timing(self.handle, e, f, g, h) })?;
        check(unsafe { ffi::sd_hybrid_prompt_cpu(self.handle, i) })?;
        check(unsafe { ffi::sd_hybrid_gpu_timing(self.handle, j, k) })?;
        Ok(values)
    }

    /// Telemetry: the device, its memory, GEMM and graph counters, partial-residency counters.
    pub fn info(&self) -> Result<serde_json::Value> {
        let (name, free, total) = straydog_gpu::device_info(self.ordinal).map_err(|error| error.to_string())?;
        let pci = straydog_gpu::pci_address(self.ordinal).map_err(|error| error.to_string())?;
        let (used, budget) = self.memory()?;
        let (mut gemms, mut vectors, mut graphs, mut replays, mut plans) = (0, 0, 0, 0, 0);
        // SAFETY: out-parameters.
        check(unsafe { ffi::sd_gemm_counts(self.handle, &mut gemms, &mut vectors) })?;
        check(unsafe { ffi::sd_execution_counts(self.handle, &mut graphs, &mut replays, &mut plans) })?;
        let hybrid = self.hybrid_counts()?;
        let mut info = serde_json::json!({
            "name": name, "pci": pci, "free_bytes": free, "total_bytes": total, "allocated_bytes": used, "budget_bytes": budget,
            "device": self.ordinal, "gemm_calls": gemms, "gemm_vectors": vectors, "cached_graphs": graphs,
            "graph_replays": replays, "resident_moe_plans": plans, "decoder_layers": self.decoder_layers.len(),
        });
        for (key, value) in HYBRID_COUNTERS.iter().zip(hybrid) {
            info[*key] = value.into();
        }
        Ok(info)
    }
}
