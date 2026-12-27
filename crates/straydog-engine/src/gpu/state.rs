//! Sequence state checkpoints, position save/restore, digests, and prefix export/import.

use std::ffi::c_void;
use straydog_gpu::ffi;
use super::*;

impl Backend {
    /// Copy one state allocation onto another of the same geometry (made on first use).
    pub fn copy_state(&mut self, target: &str, source: &str) -> Result<()> {
        let source = self.state_entry(source)?;
        let target = self.state(target, source.rows, source.cols, false)?;
        // SAFETY: two allocations of this device with the same size.
        check(unsafe { ffi::sd_copy_allocation(self.handle, target.pointer, source.pointer) }).map(drop)
    }

    /// Start a new sequence: zero the recurrent state. K/V and the indexer are read only at
    /// positions already written in the sequence (as a checkpoint restore relies on), so their
    /// gigabytes stay as they are.
    pub fn reset_state(&mut self) -> Result<()> {
        for (key, entry) in &self.states {
            if RECURRENT.iter().any(|prefix| key.starts_with(prefix)) {
                // SAFETY: an allocation of this device.
                check(unsafe { ffi::sd_zero(self.handle, entry.pointer) })?;
            }
        }
        Ok(())
    }

    /// Exact per-GPU VRAM bytes needed to allocate one additional full-context `IndependentFull`
    /// VRAM slot on this device (live states + DeltaNet snapshots + PLE + optional DFlash2 rings).
    pub fn one_vram_slot_bytes(&self) -> u64 {
        const PER_SLOT_PREFIXES: [&str; 6] = [
            "@conv:", "@delta:", "@qsa:", "@indexer:", "@ple:", "@ple-snapshot:",
        ];
        let mut total = 0u64;
        for (key, entry) in &self.states {
            if PER_SLOT_PREFIXES.iter().any(|p| key.starts_with(p)) {
                let bytes = entry.rows.saturating_mul(entry.cols).saturating_mul(4);
                total = total.saturating_add(bytes).saturating_add(ALLOCATION_TAIL);
            }
        }
        // Linear decoder layers also need one DeltaNet snapshot buffer (`conv + delta`) per extra slot.
        for &layer in &self.decoder_layers {
            if !self.shape.is_attention(layer) {
                let pfx = format!("blk.{layer}.");
                let conv_b = self
                    .states
                    .get(&format!("@conv:{pfx}"))
                    .map_or(0, |e| e.rows * e.cols * 4);
                let delta_b = self
                    .states
                    .get(&format!("@delta:{pfx}"))
                    .map_or(0, |e| e.rows * e.cols * 4);
                let snap_b = conv_b.saturating_add(delta_b);
                if snap_b > 0 {
                    total = total.saturating_add(snap_b).saturating_add(ALLOCATION_TAIL);
                }
            }
        }
        if self.dflash2_dims.is_some() && self.dflash2_ring_bytes > 0 {
            total = total
                .saturating_add(self.dflash2_ring_bytes.saturating_mul(2))
                .saturating_add(ALLOCATION_TAIL.saturating_mul(2));
        }
        total
    }

    /// Allocate `total_slots` (`>= 2`) independent VRAM slots on this GPU.
    /// Precondition: slot 0 has already run `verify_reserve()` and allocated `@ple:blk.1.`,
    /// `@ple-snapshot:blk.1.`, and `@ple-rows:blk.1.` (when PLE lives on this GPU).
    /// Rolls back all newly allocated buffers on error so slot 0 stays completely untouched.
    pub fn configure_vram_slots(&mut self, total_slots: usize) -> Result<()> {
        if total_slots <= 1 {
            return Ok(());
        }
        if !self.vram_slots.is_empty() {
            return Err("Straydog VRAM slots are already configured".into());
        }
        const PER_SLOT_PREFIXES: [&str; 6] = [
            "@conv:", "@delta:", "@qsa:", "@indexer:", "@ple:", "@ple-snapshot:",
        ];
        // Snapshot slot 0's per-slot entries from `self.states`.
        let mut slot0_map: HashMap<String, Entry> = HashMap::new();
        for (key, &entry) in &self.states {
            if PER_SLOT_PREFIXES.iter().any(|p| key.starts_with(p)) {
                slot0_map.insert(key.clone(), entry);
            }
        }
        let has_ple = slot0_map.contains_key("@ple:blk.1.") && slot0_map.contains_key("@ple-snapshot:blk.1.");
        let mut decoder_layers: Vec<usize> = self.decoder_layers.iter().copied().collect();
        decoder_layers.sort_unstable();

        let mut newly_alloc: Vec<*mut c_void> = Vec::new();
        let mut built: Vec<BackendSlotState> = Vec::with_capacity(total_slots);
        built.push(BackendSlotState {
            states: slot0_map.clone(),
            snapshots: HashMap::new(),
            dflash2_rings: None,
        });

        let build_res: Result<()> = (|| {
            if has_ple {
                let h0 = slot0_map["@ple:blk.1."].pointer;
                let s0 = slot0_map["@ple-snapshot:blk.1."].pointer;
                // SAFETY: live device handle and slot 0 PLE buffers.
                check(unsafe { ffi::sd_qwen_register_ple_slot(self.handle, 0, h0, s0) })?;
            }
            for slot in 1..total_slots {
                let mut map: HashMap<String, Entry> = HashMap::with_capacity(slot0_map.len());
                for (key, &base) in &slot0_map {
                    let bytes = base.rows.saturating_mul(base.cols).saturating_mul(4);
                    // SAFETY: live device handle.
                    let ptr = pointer(unsafe { ffi::sd_allocate(self.handle, bytes) })?;
                    newly_alloc.push(ptr);
                    if RECURRENT.iter().any(|p| key.starts_with(p)) || key.starts_with("@ple-snapshot:") {
                        // SAFETY: newly allocated device buffer.
                        check(unsafe { ffi::sd_zero(self.handle, ptr) })?;
                    }
                    map.insert(
                        key.clone(),
                        Entry { pointer: ptr, kind: base.kind, rows: base.rows, cols: base.cols },
                    );
                }
                let mut snaps: HashMap<usize, *mut c_void> = HashMap::new();
                for &layer in &decoder_layers {
                    let pfx = format!("blk.{layer}.");
                    if !self.shape.is_attention(layer) {
                        let conv = map
                            .get(&format!("@conv:{pfx}"))
                            .ok_or_else(|| format!("missing @conv:{pfx} for VRAM slot {slot}"))?;
                        let delta = map
                            .get(&format!("@delta:{pfx}"))
                            .ok_or_else(|| format!("missing @delta:{pfx} for VRAM slot {slot}"))?;
                        let snap_bytes = (conv.rows * conv.cols + delta.rows * delta.cols) * 4;
                        // SAFETY: live device handle.
                        let snap_ptr = pointer(unsafe { ffi::sd_allocate(self.handle, snap_bytes) })?;
                        newly_alloc.push(snap_ptr);
                        snaps.insert(layer, snap_ptr);
                        // SAFETY: all pointers belong to this device.
                        check(unsafe {
                            ffi::sd_qwen_register_slot(
                                self.handle,
                                slot as u64,
                                layer as u64,
                                conv.pointer,
                                delta.pointer,
                                std::ptr::null_mut(),
                                snap_ptr,
                            )
                        })?;
                    } else {
                        let qsa = map
                            .get(&format!("@qsa:{pfx}"))
                            .ok_or_else(|| format!("missing @qsa:{pfx} for VRAM slot {slot}"))?;
                        let idx = map
                            .get(&format!("@indexer:{pfx}"))
                            .ok_or_else(|| format!("missing @indexer:{pfx} for VRAM slot {slot}"))?;
                        let scratch = self.state_entry("@scratch:qsa")?.pointer;
                        // SAFETY: all pointers belong to this device.
                        check(unsafe {
                            ffi::sd_qwen_register_slot(
                                self.handle,
                                slot as u64,
                                layer as u64,
                                qsa.pointer,
                                idx.pointer,
                                scratch,
                                std::ptr::null_mut(),
                            )
                        })?;
                    }
                }
                if has_ple {
                    let h = map["@ple:blk.1."].pointer;
                    let s = map["@ple-snapshot:blk.1."].pointer;
                    // SAFETY: live device handle and newly allocated PLE slot buffers.
                    check(unsafe { ffi::sd_qwen_register_ple_slot(self.handle, slot as u64, h, s) })?;
                }
                let dflash2_rings = if self.dflash2_dims.is_some() && self.dflash2_ring_bytes > 0 {
                    // SAFETY: live device handle.
                    let k_ring = pointer(unsafe { ffi::sd_allocate(self.handle, self.dflash2_ring_bytes) })?;
                    newly_alloc.push(k_ring);
                    let v_ring = pointer(unsafe { ffi::sd_allocate(self.handle, self.dflash2_ring_bytes) })?;
                    newly_alloc.push(v_ring);
                    // SAFETY: live device handle and newly allocated DFlash2 rings.
                    check(unsafe { ffi::sd_qwen_register_dflash2_slot(self.handle, slot as u64, k_ring, v_ring) })?;
                    Some((k_ring, v_ring))
                } else {
                    None
                };
                built.push(BackendSlotState { states: map, snapshots: snaps, dflash2_rings });
            }
            Ok(())
        })();

        if let Err(err) = build_res {
            // SAFETY: clear C++ slot references before releasing newly allocated buffers.
            unsafe {
                let _ = ffi::sd_qwen_clear_vram_slots(self.handle);
                for ptr in newly_alloc {
                    let _ = ffi::sd_release(self.handle, ptr);
                }
            }
            return Err(err);
        }

        self.vram_slots = built;
        self.vram_slot_allocs = newly_alloc;
        self.active_vram_slot = 0;
        self.charge(ledger::STATE);
        Ok(())
    }

    /// Roll back VRAM slots on this GPU (called by `Group::configure_vram_slots` if a peer GPU fails).
    pub fn rollback_vram_slots(&mut self) {
        if self.vram_slots.is_empty() && self.vram_slot_allocs.is_empty() {
            return;
        }
        if self.active_vram_slot != 0 {
            let _ = self.select_vram_slot(0);
        }
        unsafe {
            let _ = ffi::sd_qwen_clear_vram_slots(self.handle);
            for ptr in self.vram_slot_allocs.drain(..) {
                let _ = ffi::sd_release(self.handle, ptr);
            }
        }
        self.vram_slots.clear();
        self.active_vram_slot = 0;
        self.charge(ledger::STATE);
    }

    /// O(1) switch of both Rust `Backend` state views (`states`, `checkpoint_states`) and C++
    /// `DecoderLayer` / `DFlash2` slot pointers to VRAM slot `slot`.
    pub fn select_vram_slot(&mut self, slot: usize) -> Result<()> {
        if self.vram_slots.is_empty() || slot == self.active_vram_slot {
            return Ok(());
        }
        if slot >= self.vram_slots.len() {
            return Err(format!(
                "invalid Straydog VRAM slot {slot} (total {})",
                self.vram_slots.len()
            ));
        }
        // SAFETY: live handle and registered slot.
        check(unsafe { ffi::sd_qwen_select_slot(self.handle, slot as u64) })?;
        for (key, &entry) in &self.vram_slots[slot].states {
            if let Some(live) = self.states.get_mut(key) {
                *live = entry;
            }
        }
        if !self.checkpoint_states.is_empty() {
            self.checkpoint_states = self
                .states
                .iter()
                .filter(|(k, _)| RECURRENT.iter().any(|p| k.starts_with(p)))
                .map(|(_, e)| e.pointer)
                .collect();
        }
        self.active_vram_slot = slot;
        Ok(())
    }

    /// Reset ONLY VRAM slot `slot`'s recurrent states (DeltaNet conv/recurrent, PLE history) and
    /// DFlash2 ring cursors without disturbing any other slot or zeroing QSA KV.
    pub fn reset_vram_slot(&mut self, slot: usize) -> Result<()> {
        if self.vram_slots.is_empty() {
            return if slot == 0 { self.reset_state() } else { Ok(()) };
        }
        let st = self
            .vram_slots
            .get(slot)
            .ok_or_else(|| format!("invalid Straydog VRAM slot {slot}"))?;
        for (key, entry) in &st.states {
            if RECURRENT.iter().any(|p| key.starts_with(p)) {
                // SAFETY: an allocation belonging to this device and slot.
                check(unsafe { ffi::sd_zero(self.handle, entry.pointer) })?;
            }
        }
        // SAFETY: live device handle.
        check(unsafe { ffi::sd_qwen_reset_dflash2_slot(self.handle, slot as u64) })?;
        Ok(())
    }

    /// `count` page-locked host copies of the recurrent state (DeltaNet, its convolution, PLE
    /// history); their bytes. K/V and the indexer are indexed by position and need none.
    pub fn reserve_checkpoints(&mut self, count: usize) -> Result<u64> {
        let keys: Vec<&String> =
            self.states.keys().filter(|key| RECURRENT.iter().any(|prefix| key.starts_with(prefix))).collect();
        self.checkpoint_states = keys.iter().map(|key| self.states[*key].pointer).collect();
        let size: u64 = keys.iter().map(|key| self.states[*key].rows * self.states[*key].cols * 4).sum();
        self.checkpoints.clear();
        self.captures.clear();
        self.checkpoint_bytes = size;
        if !self.checkpoint_states.is_empty() {
            // (and one more, the spare a prompt batch's capture fills)
            for _ in 0..=count {
                // SAFETY: a live handle.
                self.checkpoints.push(pointer(unsafe { ffi::sd_checkpoint_buffer(self.handle, size) })?);
            }
            if let Some(spare) = self.checkpoints.pop() {
                self.captures.push(spare);
            }
        }
        Ok(size * (self.checkpoints.len() + self.captures.len()) as u64)
    }

    /// The next prompt batch also leaves its recurrent states after its row `row` (0 < row < the batch's rows) in the spare checkpoint buffer,
    /// as [`Backend::checkpoint`] would after a batch that ended there (sd_capture_at); 0 takes it back. Nothing on a device with no recurrent
    /// state.
    pub fn capture_at(&mut self, row: u64) -> Result<()> {
        let Some(&buffer) = self.captures.first() else { return Ok(()) };
        let (states, count, buffer) = if row == 0 { (std::ptr::null(), 0, std::ptr::null_mut()) }
                                      else { (self.checkpoint_states.as_ptr(), self.checkpoint_states.len() as u64, buffer) };
        // SAFETY: the states and the buffer were reserved together on this device (or none, to take it back).
        check(unsafe { ffi::sd_capture_at(self.handle, row, states, count, buffer) })?;
        Ok(())
    }

    /// Ensure at least `count` spare checkpoint buffers exist for multi-checkpoint layer-order captures.
    /// Allocates additional buffers on demand; returns `false` if allocation is refused so the caller can fall back.
    pub fn ensure_captures(&mut self, count: usize) -> bool {
        if self.checkpoint_states.is_empty() || self.captures.len() >= count {
            return true;
        }
        if self.captures.is_empty() || self.checkpoint_bytes == 0 {
            return false;
        }
        while self.captures.len() < count {
            // SAFETY: a live handle and valid checkpoint buffer size.
            match pointer(unsafe { ffi::sd_checkpoint_buffer(self.handle, self.checkpoint_bytes) }) {
                Ok(buffer) => self.captures.push(buffer),
                Err(_) => return false,
            }
        }
        true
    }

    /// A layer-order pass's capture (set by [`Backend::capture_at`] with a row no batch reaches): `layer`'s recurrent states now, its chunk
    /// having ended at the captured position, into spare capture buffer `capture_slot`. Returns the count of states copied.
    pub fn capture_layer_into(&mut self, capture_slot: usize, layer: usize) -> Result<usize> {
        if self.checkpoint_states.is_empty() { return Ok(0); }
        let &buffer = self.captures.get(capture_slot).ok_or("missing Straydog capture buffer")?;
        // (its DeltaNet and convolution states, and the PLE history where the layer has it: every recurrent state a checkpoint takes)
        let states: Vec<*mut c_void> = RECURRENT.iter().filter_map(|kind| self.states.get(&format!("{kind}blk.{layer}.")))
            .map(|entry| entry.pointer).collect();
        if states.is_empty() { return Ok(0); }
        // SAFETY: a live handle; the states and buffer belong to this device and match the layout armed by capture_at.
        let copied = check(unsafe { ffi::sd_capture_states_into(self.handle, buffer, states.as_ptr(), states.len() as u64) })?;
        Ok(copied as usize)
    }

    /// Number of recurrent states a complete checkpoint capture copies on this device.
    pub fn capture_state_count(&self) -> usize {
        self.checkpoint_states.len()
    }

    /// Whether the capture set by [`Backend::capture_at`] has copied every state it was to (a batch read another way copies none).
    pub fn capture_complete(&self) -> bool {
        // SAFETY: a live handle.
        self.captures.is_empty() || unsafe { ffi::sd_capture_done(self.handle) } == self.checkpoint_states.len() as u64
    }

    /// Whether a prompt batch can take a checkpoint inside itself here: a spare buffer, or no recurrent state to take.
    pub fn can_capture(&self) -> bool {
        !self.captures.is_empty() || self.checkpoint_states.is_empty()
    }

    /// What capture buffer `capture_slot` filled becomes checkpoint `slot`: the spare buffer and the slot's trade places (the copies into it
    /// are on the stream before anything that reads the slot).
    pub fn adopt_capture(&mut self, capture_slot: usize, slot: usize) -> Result<()> {
        if let (Some(capture), Some(held)) = (self.captures.get_mut(capture_slot), self.checkpoints.get_mut(slot)) {
            std::mem::swap(capture, held);
        }
        Ok(())
    }

    /// Checkpoint `to` holds what checkpoint `from` holds (on the host, once the stream's copies into `from` are done).
    pub fn clone_checkpoint(&mut self, from: usize, to: usize) -> Result<()> {
        if let (Some(&from), Some(&to)) = (self.checkpoints.get(from), self.checkpoints.get(to)) {
            // SAFETY: two checkpoint buffers of this device.
            check(unsafe { ffi::sd_checkpoint_clone(self.handle, from, to) })?;
        }
        Ok(())
    }

    /// Bytes [`save_positions`](Self::save_positions) copies per position.
    pub fn position_bytes(&self) -> u64 {
        self.states.keys().map(|key| {
            if key.starts_with("@qsa:") { self.kv_planes(key) * kv_row_floats() * 4 } else if key.starts_with("@indexer:") { 128 } else { 0 }
        }).sum()
    }

    /// The planes of a layer's K/V (each K/V head's keys, then each one's values): a part's two, a whole layer's four.
    pub(super) fn kv_planes(&self, key: &str) -> u64 {
        if (key.ends_with(&format!(":blk.{}.", self.shape.mtp_layer())) && !self.mtp_parts) || self.parts == 1 { 4 } else { 4 / self.parts }
    }

    /// This device's part of every Qwen3.8 layer (the MTP layer too with `mtp_parts`), of `parts` (sd_qwen_parts): before any
    /// of its layer states are planned.
    pub fn set_parts(&mut self, parts: u64, part: u64) -> Result<()> {
        if !self.states.is_empty() || !(1..=2).contains(&parts) || part >= parts {
            return Err("invalid Straydog layer parts".into());
        }
        // SAFETY: a live handle.
        check(unsafe { ffi::sd_qwen_parts(self.handle, parts) })?;
        (self.parts, self.part) = (parts, part);
        Ok(())
    }

    /// What a later sequence overwrites from position `from` up to `to`, copied out: each
    /// attention layer's K/V rows (of its four planes), and its indexer's pooled blocks (from the block holding `from`)
    /// with, if `history`, its rolling history. [`restore_positions`](Self::restore_positions)
    /// puts them back.
    pub fn save_positions(&mut self, from: u64, to: u64, history: bool) -> Result<Vec<StatePart>> {
        let parts = self.position_parts(from, to, history);
        self.copy_out(parts)
    }

    /// The parts [`save_positions`](Self::save_positions) copies, before any is: where each is and how big, in the states' order.
    pub(super) fn position_parts(&self, from: u64, to: u64, history: bool) -> Vec<StatePart> {
        if from >= to {
            return Vec::new();
        }
        let mut parts = Vec::new();
        for (key, entry) in &self.states {
            let floats = entry.rows * entry.cols;
            if key.starts_with("@qsa:") {
                // Four planes (each head's keys, then each head's values; a part's two), a position's kv_row_floats() a row.
                let planes = self.kv_planes(key);
                let context = entry.rows / planes;
                parts.push(StatePart { key: key.clone(), offset: from * kv_row_floats(), pitch: context * kv_row_floats(),
                                       width: (to - from) * kv_row_floats(),
                                       height: planes, first: from, data: Vec::new(), device: None });
            } else if key.starts_with("@indexer:") {
                let pool = (floats - INDEX_HISTORY) / 128;
                let (first, last) = (from / 4, to.div_ceil(4));
                parts.push(StatePart { key: key.clone(), offset: first, pitch: pool, width: last - first, height: 128, first: from,
                                       data: Vec::new(), device: None });
                if history {
                    parts.push(StatePart { key: key.clone(), offset: 128 * pool, pitch: INDEX_HISTORY, width: INDEX_HISTORY, height: 1, first: from,
                                           data: Vec::new(), device: None });
                }
            }
        }
        parts
    }

    /// A saved history's place after the K/V grew to `capacity` positions: the indexer keeps it after its blocks.
    pub fn move_history(parts: &mut [StatePart], capacity: u64) {
        for part in parts {
            part.offset = 128 * (capacity / 4 + 1);
        }
    }

    /// The indexers' rolling pooling history alone, copied out as
    /// [`save_positions`](Self::save_positions) copies a range's with `history` and restored the
    /// same way: a parked sequence's, taken when it departs, before a later prompt's prefill
    /// changes it.
    /// `layer` ("blk.48.") keeps one layer's alone.
    pub fn save_history(&mut self, layer: Option<&str>) -> Result<Vec<StatePart>> {
        let parts = self.history_parts(layer);
        self.copy_out(parts)
    }

    /// The parts [`save_history`](Self::save_history) copies, before any is.
    pub(super) fn history_parts(&self, layer: Option<&str>) -> Vec<StatePart> {
        let mut parts = Vec::new();
        for (key, entry) in &self.states {
            if key.starts_with("@indexer:") && layer.is_none_or(|layer| key.ends_with(layer)) {
                let pool = (entry.rows * entry.cols - INDEX_HISTORY) / 128;
                parts.push(StatePart { key: key.clone(), offset: 128 * pool, pitch: INDEX_HISTORY, width: INDEX_HISTORY, height: 1, first: 0,
                                       data: Vec::new(), device: None });
            }
        }
        parts
    }

    /// Copy `parts` out of their states: into VRAM when the budget has room, else host memory.
    pub(super) fn copy_out(&mut self, mut parts: Vec<StatePart>) -> Result<Vec<StatePart>> {
        if parts.is_empty() {
            return Ok(parts);
        }
        // In VRAM when the budget has room: a copy on the device. The host copy of a 20K-token
        // Qwen3.8 conversation (~0.5 GB a device, into pageable memory, device after device) held
        // the next prompt's first token back by ~0.12 s.
        // A few kilobytes (rolling histories) go to host memory: a VRAM allocation and its
        // release cost more than their copy.
        let floats: u64 = parts.iter().map(|part| part.width * part.height).sum();
        let (used, budget) = self.budget_memory()?;
        let in_vram = floats * 4 > HOST_COPY_BYTES && used + floats * 4 + PARK_MARGIN <= budget;
        let copied = (|| {
            for part in &mut parts {
                let count = part.width * part.height;
                if in_vram {
                    part.device = Some(self.buffer_unset(count * 4)?);
                    self.state_copy(part, true)?;
                } else {
                    // (a run of a parked sequence's positions is hundreds of MB: a machine short of memory refuses it, which the request survives)
                    part.data = (!copy_refused(count * 4)).then(|| zeroed_floats(count as usize)).flatten().ok_or(HOST_NO_MEMORY)?;
                    // (the driver stages a copy into pageable memory through buffers of its own, which it may fail to get as well)
                    self.state_copy(part, true).map_err(|error| if error.contains("out of memory") { HOST_NO_MEMORY.to_string() } else { error })?;
                }
            }
            Ok(())
        })();
        match copied {
            Ok(()) => Ok(parts),
            Err(error) => {
                // (the error is the copy's: a failed release behind it is not reported)
                let _ = self.release_positions(parts);
                Err(error)
            }
        }
    }

    /// Diagnostics: digests of the sequence state that is valid below position `to`, one line a
    /// part ("<state> <part> <sha256>"): each attention layer's K/V rows below it (of its four
    /// planes) in runs of 256 positions and its last 8 rows one by one, each indexer's complete
    /// pooled blocks below it (runs, then its last 4 blocks) and the inputs of its rolling
    /// history from the last block boundary, and each recurrent state. Never the rows above, the
    /// scratch states or the parked copies, nor two kinds of bytes a sequence leaves that
    /// nothing reads before rewriting them:
    /// - the MTP layer's (layer 48's) row `to - 1`: its rows are pairs, a position's hidden
    ///   state with the token after it, and that token is not in the sequence yet. The next
    ///   prompt writes its pairs from the row before it (`first = start - 1` in model.rs
    ///   mtp_prompt :1196, mtp_prompt_resident :1145, mtp_prompt_kept :1171; a one-token
    ///   prompt through them too, :998-1002; inside a pipelined prompt from the row kept on
    ///   the MTP layer's device, kept_hidden), and a decode's first draft catches up from there
    ///   (mtp_position, model.rs:1389), before attending.
    /// - the rolling history's inputs below the last block boundary (another block's, perhaps
    ///   another sequence's): pooling reads it only for positions from the boundary of the
    ///   block being completed up to where the batch starts (qsa_pool, gpu/sparse_attention.hpp
    ///   :53-60; qsa_pool_one, gpu/qsa_decode.hpp:3-9, the block's earlier inputs).
    pub fn state_digest(&mut self, to: u64) -> Result<Vec<String>> {
        use sha2::Digest;
        // (K/V rows and pooled blocks in runs of this many positions, to tell where they differ)
        const RUN: u64 = 256;
        let mut parts = Vec::new();
        for (key, entry) in &self.states {
            let floats = entry.rows * entry.cols;
            let to = if key.ends_with(&format!(":blk.{}.", self.shape.mtp_layer())) { to.saturating_sub(1) } else { to };
            let part = |offset, pitch, width, height| StatePart { key: key.clone(), offset, pitch, width, height, first: 0,
                                                               data: Vec::new(), device: None };
            if key.starts_with("@qsa:") {
                let planes = self.kv_planes(key);
                for low in (0..to).step_by(RUN as usize) {
                    let high = (low + RUN).min(to);
                    parts.push((format!("{key} rows {low}..{high}"),
                                part(low * kv_row_floats(), entry.rows / planes * kv_row_floats(), (high - low) * kv_row_floats(), planes)));
                }
                // (and the last few one by one: where a sequence's writes end)
                for row in to.saturating_sub(8)..to {
                    parts.push((format!("{key} row {row}"), part(row * kv_row_floats(), entry.rows / planes * kv_row_floats(), kv_row_floats(), planes)));
                }
            } else if key.starts_with("@indexer:") {
                let pool = (floats - INDEX_HISTORY) / 128;
                for low in (0..to / 4).step_by((RUN / 4) as usize) {
                    let high = (low + RUN / 4).min(to / 4);
                    parts.push((format!("{key} blocks {low}..{high}"), part(low, pool, high - low, 128)));
                }
                for block in (to / 4).saturating_sub(4)..to / 4 {
                    parts.push((format!("{key} block {block}"), part(block, pool, 1, 128)));
                }
                for position in to / 4 * 4..to {
                    parts.push((format!("{key} history {position}"), part(128 * pool + position % INDEX_HISTORY_ROWS * 128, 128, 128, 1)));
                }
            } else if RECURRENT.iter().any(|prefix| key.starts_with(prefix)) {
                parts.push((key.clone(), part(0, floats, floats, 1)));
            }
        }
        let mut digests = Vec::with_capacity(parts.len());
        for (label, mut part) in parts {
            part.data = vec![0f32; (part.width * part.height) as usize];
            self.state_copy(&mut part, true)?;
            digests.push(format!("{label} {:x}", sha2::Sha256::digest(bytemuck_bytes(&part.data))));
        }
        Ok(digests)
    }

    /// Put parts [`save_positions`](Self::save_positions) copied out back where they were,
    /// relocating K/V plane pitches and indexer offsets against live state allocations in case
    /// `kv_capacity` grew or migrated between save and restore (Phase 2/3 qwen4exp S1 slots).
    pub fn restore_positions(&mut self, parts: &mut [StatePart]) -> Result<()> {
        for part in parts.iter_mut() {
            if let Some(entry) = self.states.get(&part.key) {
                if part.key.starts_with("@qsa:") {
                    let planes = self.kv_planes(&part.key);
                    part.pitch = (entry.rows / planes) * kv_row_floats();
                } else if part.key.starts_with("@indexer:") {
                    let floats = entry.rows * entry.cols;
                    let pool = (floats - INDEX_HISTORY) / 128;
                    if part.height == 1 {
                        part.offset = 128 * pool;
                    } else {
                        part.pitch = pool;
                    }
                }
            }
            self.state_copy(part, false)?;
        }
        Ok(())
    }

    /// Free the VRAM of parts [`save_positions`](Self::save_positions) copied out (host parts
    /// free themselves).
    pub fn release_positions(&mut self, parts: Vec<StatePart>) -> Result<()> {
        // Every part, a failed one too (the first error returned).
        let mut result = Ok(());
        for buffer in parts.into_iter().filter_map(|part| part.device) {
            let released = self.release_buffer(buffer);
            if result.is_ok() {
                result = released;
            }
        }
        result
    }

    pub(super) fn state_copy(&mut self, part: &mut StatePart, save: bool) -> Result<()> {
        let entry = self.states.get(&part.key).ok_or("no such Straydog state")?;
        let count = part.width * part.height;
        let copy: *mut f32 = match &part.device {
            Some(buffer) if buffer.bytes == count * 4 => buffer.base().cast(),
            None if part.data.len() as u64 == count => part.data.as_mut_ptr(),
            _ => return Err("a Straydog state part of the wrong size".into()),
        };
        // SAFETY: an allocation of this device and a device or host buffer of width × height
        // floats (the native side checks the runs against the allocation).
        check(unsafe {
            ffi::sd_state_copy(self.handle, entry.pointer, part.offset, part.pitch, part.width, part.height, copy,
                               part.first, c_int::from(save))
        }).map(drop)
    }

    pub fn checkpoint(&mut self, slot: usize, save: bool) -> Result<()> {
        if let Some(buffer) = self.checkpoints.get(slot) {
            // SAFETY: the states and buffer were reserved together on this device.
            check(unsafe {
                ffi::sd_checkpoint_copy(self.handle, c_int::from(save), self.checkpoint_states.as_ptr(),
                                        self.checkpoint_states.len() as u64, *buffer)
            })?;
        }
        Ok(())
    }

    // ---- a prefix's state, to bytes and back (see `Model::export_prefix`) ----

    /// The bytes of a recurrent checkpoint: none on a device with no recurrent state.
    pub(super) fn recurrent_bytes(&self) -> u64 {
        if self.checkpoints.is_empty() { 0 } else { self.checkpoint_bytes }
    }

    /// Which recurrent states, of which device, a checkpoint's bytes are of.
    pub(super) fn recurrent_tag(&self, device: usize) -> u64 {
        let states: Vec<String> = self.states.iter().filter(|(key, _)| RECURRENT.iter().any(|prefix| key.starts_with(prefix)))
            .map(|(key, entry)| format!("{key}={}", entry.rows * entry.cols * 4)).collect();
        section_tag(&format!("{device}|recurrent|{}", states.join(",")))
    }

    /// What a part of a prefix is of: a layer's K/V, its indexer's pooled blocks or its indexer's history, on this device.
    pub(super) fn part_tag(device: usize, part: &StatePart) -> u64 {
        let kind = if part.key.starts_with("@qsa:") { "kv" } else if part.height == 1 { "history" } else { "pool" };
        section_tag(&format!("{device}|{}|{kind}", part.key))
    }

    /// This device's sections of a prefix of `tokens` positions (`device` is its place in the group), each as (a tag for what it is, its bytes): the
    /// recurrent state of a checkpoint, then the K/V and the indexer's blocks of positions `0..tokens`, then, with `history`, the MTP layer's
    /// indexer's rolling history.
    pub fn prefix_sections(&self, device: usize, tokens: u64, history: bool) -> Vec<(u64, u64)> {
        let mut sections = vec![(self.recurrent_tag(device), self.recurrent_bytes())];
        let kept = if history { self.history_parts(Some(&format!("blk.{}.", self.shape.mtp_layer()))) } else { Vec::new() };
        sections.extend(self.position_parts(0, tokens, false).iter().chain(&kept)
            .map(|part| (Self::part_tag(device, part), part.width * part.height * 4)));
        sections
    }

    /// Append this device's sections of a prefix to `out`, in the order of [`prefix_sections`](Self::prefix_sections): the recurrent state
    /// that checkpoint `slot` holds, the positions `0..tokens` as the device holds them now (a part at a time: the copy is never held
    /// twice), and the indexer's history a checkpoint kept (`kept`, in host memory: the few kilobytes `copy_out` leaves there).
    pub fn export_prefix(&mut self, slot: usize, tokens: u64, kept: &[StatePart], out: &mut Vec<u8>) -> Result<()> {
        if !self.checkpoints.is_empty() {
            let buffer = *self.checkpoints.get(slot).ok_or("no such Straydog checkpoint slot")?;
            // SAFETY: a page-locked buffer of `checkpoint_bytes` bytes, reserved with the device; the copy that filled it was synchronized.
            out.extend_from_slice(unsafe { std::slice::from_raw_parts(buffer.cast::<u8>(), self.checkpoint_bytes as usize) });
        }
        for mut part in self.position_parts(0, tokens, false) {
            part.data = vec![0f32; (part.width * part.height) as usize];
            self.state_copy(&mut part, true)?;
            out.extend_from_slice(bytemuck_bytes(&part.data));
        }
        for part in kept {
            if part.device.is_some() {
                return Err("a Straydog checkpoint's history is not in host memory".into());
            }
            out.extend_from_slice(bytemuck_bytes(&part.data));
        }
        Ok(())
    }

    /// This device's parts of a prefix of `tokens` positions with no data yet, to be filled by [`fill_parts`](Self::fill_parts): the K/V's and
    /// the indexer's blocks of positions `0..tokens`, and, with `history`, the MTP layer's indexer history.
    pub fn prefix_templates(&self, tokens: u64, history: bool) -> (Vec<StatePart>, Vec<StatePart>) {
        (self.position_parts(0, tokens, false), if history { self.history_parts(Some(&format!("blk.{}.", self.shape.mtp_layer()))) } else { Vec::new() })
    }

    /// The bytes of this device's recurrent state in a prefix (none on a device that has none).
    pub fn recurrent_section(&self) -> u64 {
        self.recurrent_bytes()
    }

    /// Give each of `parts` the data of its place in `input`, which holds their sections one after the other, and leave `input` at what follows.
    pub fn fill_parts(parts: &mut [StatePart], input: &mut &[u8]) -> Result<()> {
        for part in parts {
            let bytes = usize::try_from(part.width * part.height * 4).map_err(|_| "a Straydog prefix section is too long")?;
            if input.len() < bytes {
                return Err("a Straydog prefix state is short".into());
            }
            let (head, rest) = input.split_at(bytes);
            part.data = floats_of(head);
            *input = rest;
        }
        Ok(())
    }

    /// Put `bytes` (this device's recurrent state of a prefix) into checkpoint `slot`'s buffer: the next restore of the slot brings it back.
    pub fn write_recurrent(&mut self, slot: usize, bytes: &[u8]) -> Result<()> {
        if bytes.len() as u64 != self.recurrent_bytes() {
            return Err("a Straydog prefix state's recurrent section is not this device's".into());
        }
        if bytes.is_empty() {
            return Ok(());
        }
        let buffer = *self.checkpoints.get(slot).ok_or("no such Straydog checkpoint slot")?;
        // SAFETY: a page-locked buffer of `checkpoint_bytes` bytes, which `bytes` fills exactly; no copy into or out of it is in flight (every
        // checkpoint copy is synchronized before it returns).
        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), buffer.cast::<u8>(), bytes.len()) };
        Ok(())
    }
}
