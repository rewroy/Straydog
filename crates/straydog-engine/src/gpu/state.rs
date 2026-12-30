//! Sequence state checkpoints, position save/restore, digests, and prefix export/import.

use std::ffi::c_void;
use straydog_gpu::ffi;
use super::*;

/// Per-GPU metadata recorded when parking a `SharedPaged` VRAM slot into a Host Park slab.
#[derive(Clone, Debug)]
pub struct BackendParkedSlotMeta {
    pub used_words: usize,
    pub num_pages: usize,
    pub dflash2_ring: Option<(u64, u64, usize)>,
}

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

    /// Exact per-GPU VRAM bytes that `sd_verify_reserve` will allocate for slot 0's DeltaNet layers
    /// (snapshots + 64-row verify projection buffers on Qwen4), used when measuring post-slot0-fixed
    /// free VRAM before creating the `SharedPaged` KV pool.
    pub fn slot0_verify_reserve_bytes(&self, layers: &[usize]) -> u64 {
        let denom = self.parts.max(1);
        let proj_floats = (self.shape.delta_channels() as u64
            + self.shape.delta_value_heads as u64 * (crate::shape::DELTA_HEAD as u64 + 2))
            / denom;
        // Reserve full 64-row DeltaNet projection capacity on Qwen4 (TP=2: 45.23 MiB, TP=1: 90.47 MiB).
        let vmax = if self.shape.model == crate::bundle::QWEN4 {
            QWEN_VERIFY_MAX.max(64)
        } else {
            VERIFY_MAX
        };
        let proj_bytes = (vmax as u64)
            .saturating_mul(proj_floats)
            .saturating_mul(4);
        let mut total = 0u64;
        for &layer in layers {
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
                total = total
                    .saturating_add(conv_b + delta_b + ALLOCATION_TAIL)
                    .saturating_add(proj_bytes + ALLOCATION_TAIL);
            }
        }
        total
    }

    /// Create the shared 256-token Paged KV pool (`SlotLayout::SharedPaged`) on this GPU and bind
    /// all attention layers' `@qsa:` and `@indexer:` state entries to the shared pool pointers.
    pub fn create_paged_kv(
        &mut self,
        context: u64,
        layers: &[usize],
        total_pages: u32,
        max_slots: u32,
    ) -> Result<()> {
        if self.paged_kv.is_some() {
            return Err("Straydog Paged KV pool is already created on this device".into());
        }
        let attn_layers: Vec<usize> = layers
            .iter()
            .copied()
            .filter(|&l| self.shape.is_attention(l))
            .collect();
        let qsa_layers = attn_layers.len() as u32;
        if qsa_layers == 0 {
            return Err("Straydog Paged KV requires at least one attention layer".into());
        }
        let kv_planes = if self.parts == 2 { 2u32 } else { 4u32 };
        let max_pages_per_slot = context.div_ceil(crate::paged_kv::PAGE_TOKENS as u64) as u32;
        let (mut kv_pool, mut index_pool) = (std::ptr::null_mut(), std::ptr::null_mut());
        // SAFETY: live device handle and valid output pointers.
        check(unsafe {
            ffi::sd_paged_kv_create(
                self.handle,
                qsa_layers,
                total_pages,
                max_slots,
                max_pages_per_slot,
                kv_planes,
                &mut kv_pool,
                &mut index_pool,
            )
        })?;
        for &layer in &attn_layers {
            let parts = if layer < self.shape.mtp_layer() || self.mtp_parts { self.parts } else { 1 };
            self.states.insert(
                format!("@qsa:blk.{layer}."),
                Entry {
                    pointer: kv_pool,
                    kind: 0,
                    rows: context * 4 / parts,
                    cols: kv_row_floats(),
                },
            );
            self.states.insert(
                format!("@indexer:blk.{layer}."),
                Entry {
                    pointer: index_pool,
                    kind: 0,
                    rows: (context / 4 + 1) * 128 + INDEX_HISTORY,
                    cols: 1,
                },
            );
        }
        self.paged_kv = Some(PagedKvInfo {
            qsa_layers,
            total_pages,
            max_slots,
            max_pages_per_slot,
            kv_planes,
            kv_pool,
            index_pool,
        });
        self.paged_slot_tables = vec![
            vec![crate::paged_kv::UNALLOCATED_PAGE; max_pages_per_slot as usize];
            max_slots as usize
        ];
        self.charge(ledger::STATE);
        Ok(())
    }

    /// Destroy the shared Paged KV pool on this GPU (used on startup rollback or teardown).
    pub fn destroy_paged_kv(&mut self) -> Result<()> {
        if self.paged_kv.is_none() {
            return Ok(());
        }
        // SAFETY: live device handle.
        check(unsafe { ffi::sd_paged_kv_destroy(self.handle) })?;
        self.paged_kv = None;
        self.paged_slot_tables.clear();
        self.decoder_layers.clear();
        self.states
            .retain(|k, _| !k.starts_with("@qsa:") && !k.starts_with("@indexer:"));
        self.charge(ledger::STATE);
        Ok(())
    }

    /// Stream-ordered H2D patch of `page_table_dev[slot][first_page..first_page + phys_pages.len()]`.
    pub fn paged_kv_set_table(&mut self, slot: usize, first_page: usize, phys_pages: &[i32]) -> Result<()> {
        if self.paged_kv.is_none() {
            return Err("Straydog Paged KV pool is not active".into());
        }
        if phys_pages.is_empty() {
            return Ok(());
        }
        // SAFETY: live device handle and valid host slice; native upload stages into pinned arena.
        check(unsafe {
            ffi::sd_paged_kv_set_table(
                self.handle,
                slot as u64,
                first_page as u64,
                phys_pages.len() as u64,
                phys_pages.as_ptr(),
            )
        })?;
        if let Some(table) = self.paged_slot_tables.get_mut(slot) {
            if first_page + phys_pages.len() <= table.len() {
                table[first_page..first_page + phys_pages.len()].copy_from_slice(phys_pages);
            }
        }
        Ok(())
    }

    /// Stream-ordered D2D Copy-on-Write of prefix `[0..prefix_tokens)` from `src_phys` to `dst_phys`
    /// across all QSA layers on this GPU.
    pub fn paged_kv_cow_copy(&self, src_phys: u32, dst_phys: u32, prefix_tokens: u32) -> Result<()> {
        if self.paged_kv.is_none() {
            return Err("Straydog Paged KV pool is not active".into());
        }
        // SAFETY: live device handle; native side validates page bounds and token range.
        check(unsafe { ffi::sd_paged_kv_cow_copy(self.handle, src_phys, dst_phys, prefix_tokens) })?;
        Ok(())
    }

    /// Copy physical pages' K/V and/or Indexer blocks between device pool and host buffers.
    pub fn paged_kv_copy_pages(
        &self,
        qsa_layer_idx: u32,
        phys_pages: &[i32],
        host_kv: Option<&mut [u8]>,
        host_idx: Option<&mut [f32]>,
        to_device: bool,
    ) -> Result<()> {
        let info = self
            .paged_kv
            .as_ref()
            .ok_or("Straydog Paged KV pool is not active")?;
        if phys_pages.is_empty() {
            return Ok(());
        }
        let kv_page_bytes = (info.kv_planes as usize)
            * crate::paged_kv::PAGE_TOKENS
            * (kv_row_floats() as usize * 4);
        let idx_page_floats = 128 * crate::paged_kv::INDEX_PER_PAGE;
        let kv_ptr = match host_kv {
            Some(buf) => {
                if buf.len() < phys_pages.len() * kv_page_bytes {
                    return Err("Straydog Paged KV host_kv buffer too small".into());
                }
                buf.as_mut_ptr().cast::<c_void>()
            }
            None => std::ptr::null_mut(),
        };
        let idx_ptr = match host_idx {
            Some(buf) => {
                if buf.len() < phys_pages.len() * idx_page_floats {
                    return Err("Straydog Paged KV host_idx buffer too small".into());
                }
                buf.as_mut_ptr()
            }
            None => std::ptr::null_mut(),
        };
        // SAFETY: live device handle; buffer lengths validated above and native side synchronizes stream.
        check(unsafe {
            ffi::sd_paged_kv_copy_pages(
                self.handle,
                qsa_layer_idx,
                phys_pages.as_ptr(),
                phys_pages.len() as u64,
                kv_ptr,
                idx_ptr,
                c_int::from(to_device),
            )
        })?;
        Ok(())
    }

    /// Copy one slot's 16×128 rolling Indexer history between device `history_dev` and host buffer.
    pub fn paged_kv_copy_history(
        &self,
        slot: usize,
        qsa_layer_idx: u32,
        host_hist: &mut [f32],
        to_device: bool,
    ) -> Result<()> {
        if self.paged_kv.is_none() {
            return Err("Straydog Paged KV pool is not active".into());
        }
        if host_hist.len() < INDEX_HISTORY as usize {
            return Err("Straydog Paged KV history buffer too small".into());
        }
        // SAFETY: live device handle and validated host buffer; native side synchronizes stream.
        check(unsafe {
            ffi::sd_paged_kv_copy_history(
                self.handle,
                slot as u64,
                qsa_layer_idx,
                host_hist.as_mut_ptr(),
                c_int::from(to_device),
            )
        })?;
        Ok(())
    }

    /// Read back the latched GPU Paged KV out-of-bounds sentinel flag (`0` = clean, `1` = OOB hit).
    pub fn paged_kv_oob_check(&self) -> Result<u32> {
        if self.paged_kv.is_none() {
            return Ok(0);
        }
        let mut flag = 0u32;
        // SAFETY: live device handle and valid out-pointer.
        check(unsafe { ffi::sd_paged_kv_oob_check(self.handle, &mut flag) })?;
        Ok(flag)
    }

    /// Copy an entire active `SharedPaged` VRAM slot (all physical KV & Indexer pages, QSA rolling
    /// history, DeltaNet conv+recurrent, PLE history, and optional DFlash2 sliding KV ring) D2H
    /// into a caller-owned, 4-byte-aligned Host Park slab (`dst_words`) with zero heap allocation.
    pub fn paged_kv_park_slot(
        &mut self,
        slot: usize,
        phys_pages: &[i32],
        dst_words: &mut [u32],
    ) -> Result<BackendParkedSlotMeta> {
        let info = self
            .paged_kv
            .clone()
            .ok_or("Straydog Paged KV pool is not active")?;
        let slot_entries = self
            .vram_slots
            .get(slot)
            .ok_or_else(|| format!("invalid Straydog VRAM slot {slot} for Host Park"))?
            .states
            .clone();
        let mut cursor = 0usize;

        // 1. QSA KV + Indexer physical pages across all QSA layers on this GPU.
        if !phys_pages.is_empty() {
            let kv_words = phys_pages.len()
                * (info.kv_planes as usize)
                * crate::paged_kv::PAGE_TOKENS
                * (kv_row_floats() as usize);
            let idx_words = phys_pages.len() * 128 * crate::paged_kv::INDEX_PER_PAGE;
            for qsa_layer_idx in 0..info.qsa_layers {
                let end = cursor
                    .checked_add(kv_words)
                    .and_then(|v| v.checked_add(idx_words))
                    .ok_or("Straydog Host Park slab size overflow")?;
                if end > dst_words.len() {
                    return Err(format!(
                        "Straydog Host Park slab too small for KV/Indexer pages ({end} > {} words)",
                        dst_words.len()
                    ));
                }
                let (kv_slice, idx_slice) = dst_words[cursor..end].split_at_mut(kv_words);
                // SAFETY: `kv_slice` is aligned `u32` words; `u8` has alignment 1 and all bit patterns are valid.
                let kv_bytes = unsafe {
                    std::slice::from_raw_parts_mut(kv_slice.as_mut_ptr().cast::<u8>(), kv_words * 4)
                };
                // SAFETY: `idx_slice` is 4-byte-aligned `u32` words; same size/alignment as `f32`.
                let idx_floats = unsafe {
                    std::slice::from_raw_parts_mut(idx_slice.as_mut_ptr().cast::<f32>(), idx_words)
                };
                self.paged_kv_copy_pages(qsa_layer_idx, phys_pages, Some(kv_bytes), Some(idx_floats), false)?;
                cursor = end;
            }
        }

        // 2. QSA rolling 16x128 history for `slot`.
        let hist_words = INDEX_HISTORY as usize;
        for qsa_layer_idx in 0..info.qsa_layers {
            let end = cursor
                .checked_add(hist_words)
                .ok_or("Straydog Host Park slab size overflow")?;
            if end > dst_words.len() {
                return Err("Straydog Host Park slab too small for QSA history".into());
            }
            // SAFETY: 4-byte-aligned `u32` slice cast to `f32` of identical length.
            let hist_floats = unsafe {
                std::slice::from_raw_parts_mut(dst_words[cursor..end].as_mut_ptr().cast::<f32>(), hist_words)
            };
            self.paged_kv_copy_history(slot, qsa_layer_idx, hist_floats, false)?;
            cursor = end;
        }

        // 3. Fixed recurrent states (`@conv:*`, `@delta:*`, `@ple:*`) in deterministic sorted key order.
        let mut recurrent_keys: Vec<&String> = slot_entries
            .keys()
            .filter(|k| RECURRENT.iter().any(|p| k.starts_with(p)))
            .collect();
        recurrent_keys.sort();
        for key in recurrent_keys {
            let entry = slot_entries[key];
            let words = usize::try_from(entry.rows.saturating_mul(entry.cols))
                .map_err(|_| "Straydog recurrent state size overflow")?;
            let bytes = (words as u64).saturating_mul(4);
            let end = cursor
                .checked_add(words)
                .ok_or("Straydog Host Park slab size overflow")?;
            if end > dst_words.len() {
                return Err(format!("Straydog Host Park slab too small for recurrent state {key}"));
            }
            // SAFETY: live handle, valid allocation of `bytes`, and bounds-checked host destination.
            check(unsafe {
                ffi::sd_download(self.handle, entry.pointer, dst_words[cursor..end].as_mut_ptr().cast(), bytes)
            })?;
            cursor = end;
        }

        // 4. Optional DFlash2 sliding KV ring for `slot` (temporarily selects `slot` and restores).
        let dflash2_ring = if self.dflash2_dims.is_some() {
            let prev_slot = self.active_vram_slot;
            self.select_vram_slot(slot)?;
            let res: Result<(u64, u64, usize)> = (|| {
                let (mut begin, mut end_pos, mut ring_bytes) = (0u64, 0u64, 0u64);
                // SAFETY: live handle and out-pointers.
                check(unsafe {
                    ffi::sd_dflash2_ring_info(self.handle, &mut begin, &mut end_pos, &mut ring_bytes)
                })?;
                let ring_words = usize::try_from(ring_bytes.div_ceil(4))
                    .map_err(|_| "Straydog DFlash2 ring size overflow")?;
                let end = cursor
                    .checked_add(ring_words)
                    .ok_or("Straydog Host Park slab size overflow")?;
                if end > dst_words.len() {
                    return Err("Straydog Host Park slab too small for DFlash2 ring".into());
                }
                if ring_bytes > 0 {
                    // SAFETY: `dst_words[cursor..end]` holds at least `ring_bytes` bytes.
                    check(unsafe {
                        ffi::sd_dflash2_save_ring(
                            self.handle,
                            dst_words[cursor..end].as_mut_ptr().cast(),
                            ring_bytes,
                            &mut begin,
                            &mut end_pos,
                        )
                    })?;
                }
                cursor = end;
                Ok((begin, end_pos, ring_bytes as usize))
            })();
            let _ = self.select_vram_slot(prev_slot);
            Some(res?)
        } else {
            None
        };

        Ok(BackendParkedSlotMeta {
            used_words: cursor,
            num_pages: phys_pages.len(),
            dflash2_ring,
        })
    }

    /// Restore a previously Host-Parked slot image from `src_words` H2D onto `slot` using its newly
    /// allocated `phys_pages` (which may differ from the original slot and physical pages).
    pub fn paged_kv_unpark_slot(
        &mut self,
        slot: usize,
        phys_pages: &[i32],
        meta: &BackendParkedSlotMeta,
        src_words: &mut [u32],
    ) -> Result<()> {
        let info = self
            .paged_kv
            .clone()
            .ok_or("Straydog Paged KV pool is not active")?;
        if phys_pages.len() != meta.num_pages {
            return Err(format!(
                "Straydog Host Park restore page count mismatch (got {}, expected {})",
                phys_pages.len(),
                meta.num_pages
            ));
        }
        if src_words.len() < meta.used_words {
            return Err("Straydog Host Park slab shorter than recorded metadata".into());
        }
        let slot_entries = self
            .vram_slots
            .get(slot)
            .ok_or_else(|| format!("invalid Straydog VRAM slot {slot} for Host Unpark"))?
            .states
            .clone();
        let mut cursor = 0usize;

        // 1. QSA KV + Indexer pages H2D into newly allocated `phys_pages`.
        if !phys_pages.is_empty() {
            let kv_words = phys_pages.len()
                * (info.kv_planes as usize)
                * crate::paged_kv::PAGE_TOKENS
                * (kv_row_floats() as usize);
            let idx_words = phys_pages.len() * 128 * crate::paged_kv::INDEX_PER_PAGE;
            for qsa_layer_idx in 0..info.qsa_layers {
                let end = cursor + kv_words + idx_words;
                let (kv_slice, idx_slice) = src_words[cursor..end].split_at_mut(kv_words);
                // SAFETY: `kv_slice` is 4-byte aligned; `paged_kv_copy_pages(..., true)` only reads host buffers.
                let kv_bytes = unsafe {
                    std::slice::from_raw_parts_mut(kv_slice.as_mut_ptr().cast::<u8>(), kv_words * 4)
                };
                // SAFETY: `idx_slice` is 4-byte aligned `u32` words; same size/alignment as `f32`.
                let idx_floats = unsafe {
                    std::slice::from_raw_parts_mut(idx_slice.as_mut_ptr().cast::<f32>(), idx_words)
                };
                self.paged_kv_copy_pages(qsa_layer_idx, phys_pages, Some(kv_bytes), Some(idx_floats), true)?;
                cursor = end;
            }
        }

        // 2. QSA rolling 16x128 history H2D into `slot`.
        let hist_words = INDEX_HISTORY as usize;
        for qsa_layer_idx in 0..info.qsa_layers {
            let end = cursor + hist_words;
            // SAFETY: 4-byte-aligned `u32` slice cast to `f32` of identical length.
            let hist_floats = unsafe {
                std::slice::from_raw_parts_mut(src_words[cursor..end].as_mut_ptr().cast::<f32>(), hist_words)
            };
            self.paged_kv_copy_history(slot, qsa_layer_idx, hist_floats, true)?;
            cursor = end;
        }

        // 3. Fixed recurrent states (`@conv:*`, `@delta:*`, `@ple:*`) H2D in identical sorted key order.
        let mut recurrent_keys: Vec<&String> = slot_entries
            .keys()
            .filter(|k| RECURRENT.iter().any(|p| k.starts_with(p)))
            .collect();
        recurrent_keys.sort();
        for key in recurrent_keys {
            let entry = slot_entries[key];
            let words = usize::try_from(entry.rows.saturating_mul(entry.cols))
                .map_err(|_| "Straydog recurrent state size overflow")?;
            let bytes = (words as u64).saturating_mul(4);
            let end = cursor + words;
            // SAFETY: live handle, valid device allocation of `bytes`, and bounds-checked host source.
            check(unsafe {
                ffi::sd_write(self.handle, entry.pointer, src_words[cursor..end].as_ptr().cast(), bytes)
            })?;
            cursor = end;
        }

        // 4. Optional DFlash2 sliding KV ring H2D into `slot`.
        if self.dflash2_dims.is_some() {
            let (begin, end_pos, ring_bytes) = meta
                .dflash2_ring
                .ok_or("missing DFlash2 ring metadata in Host Park image")?;
            let ring_words = ring_bytes.div_ceil(4);
            let end = cursor + ring_words;
            let prev_slot = self.active_vram_slot;
            self.select_vram_slot(slot)?;
            let res: Result<()> = (|| {
                let ptr = if ring_bytes == 0 {
                    std::ptr::null()
                } else {
                    src_words[cursor..end].as_ptr().cast()
                };
                // SAFETY: `src_words[cursor..end]` holds `ring_bytes` bytes matching `(begin, end_pos)`.
                check(unsafe {
                    ffi::sd_dflash2_restore_ring(self.handle, ptr, ring_bytes as u64, begin, end_pos)
                })?;
                Ok(())
            })();
            let _ = self.select_vram_slot(prev_slot);
            res?;
            cursor = end;
        }

        if cursor != meta.used_words {
            return Err(format!(
                "Straydog Host Park restore consumed {cursor} words, expected {}",
                meta.used_words
            ));
        }
        Ok(())
    }

    /// Configure `total_slots` (`>= 2`) fixed non-KV VRAM slots (`DeltaNet`, `PLE`, `DFlash2`)
    /// sharing the single `PagedKvPool` (`kv_pool`, `index_pool`) on this GPU.
    /// Rolls back all newly allocated buffers on error so slot 0 remains untouched.
    pub fn configure_paged_vram_slots(&mut self, total_slots: usize) -> Result<()> {
        if total_slots <= 1 {
            return Ok(());
        }
        if !self.vram_slots.is_empty() {
            return Err("Straydog VRAM slots are already configured".into());
        }
        let paged = self
            .paged_kv
            .clone()
            .ok_or("configure_paged_vram_slots requires an active Paged KV pool")?;
        if total_slots > paged.max_slots as usize {
            return Err(format!(
                "requested {total_slots} paged slots exceeds Paged KV max_slots {}",
                paged.max_slots
            ));
        }
        const FIXED_SLOT_PREFIXES: [&str; 4] = ["@conv:", "@delta:", "@ple:", "@ple-snapshot:"];
        let mut slot0_map: HashMap<String, Entry> = HashMap::new();
        for (key, &entry) in &self.states {
            if FIXED_SLOT_PREFIXES.iter().any(|p| key.starts_with(p)) {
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
                            .ok_or_else(|| format!("missing @conv:{pfx} for paged VRAM slot {slot}"))?;
                        let delta = map
                            .get(&format!("@delta:{pfx}"))
                            .ok_or_else(|| format!("missing @delta:{pfx} for paged VRAM slot {slot}"))?;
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
                        let scratch = self.state_entry("@scratch:qsa")?.pointer;
                        // SAFETY: shared Paged KV pool pointers belong to this device; native
                        // `sd_qwen_register_slot` records `st.paged_slot = slot`.
                        check(unsafe {
                            ffi::sd_qwen_register_slot(
                                self.handle,
                                slot as u64,
                                layer as u64,
                                paged.kv_pool,
                                paged.index_pool,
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
        let in_vram = self.paged_kv.is_none()
            && floats * 4 > HOST_COPY_BYTES
            && used + floats * 4 + PARK_MARGIN <= budget;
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
        if self.paged_kv.is_some()
            && (part.key.starts_with("@qsa:") || part.key.starts_with("@indexer:"))
        {
            return self.paged_state_copy(part, save);
        }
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

    /// Translate logical `@qsa:` / `@indexer:` `StatePart` reads/writes through the active slot's
    /// physical page table (`sd_paged_kv_copy_pages` / `sd_paged_kv_copy_history`), preserving
    /// bit-for-bit compatibility with continuous `state_digest`, `save_positions`, `restore_positions`,
    /// `export_prefix`, and `import_prefix`.
    fn paged_state_copy(&mut self, part: &mut StatePart, save: bool) -> Result<()> {
        if part.device.is_some() {
            return Err("Paged KV state_copy only supports host buffers".into());
        }
        let count = (part.width * part.height) as usize;
        if part.data.len() != count {
            return Err("a Straydog paged state part of the wrong size".into());
        }
        if count == 0 {
            return Ok(());
        }
        let info = self
            .paged_kv
            .clone()
            .ok_or("Straydog Paged KV pool is not active")?;
        let slot = self.active_vram_slot;
        let table = self
            .paged_slot_tables
            .get(slot)
            .ok_or("missing Straydog Paged KV host table for active slot")?
            .clone();

        if let Some(rest) = part.key.strip_prefix("@qsa:blk.") {
            let layer: usize = rest
                .strip_suffix('.')
                .and_then(|s| s.parse().ok())
                .ok_or("invalid @qsa layer key")?;
            let qsa_layer_idx = (layer / 4) as u32;
            let row_floats = kv_row_floats() as usize;
            let row_bytes = row_floats * 4;
            let planes = part.height as usize;
            if planes != info.kv_planes as usize || part.offset as usize % row_floats != 0 || part.width as usize % row_floats != 0 {
                return Err("invalid Straydog paged @qsa StatePart geometry".into());
            }
            let from_pos = (part.offset as usize) / row_floats;
            let num_pos = (part.width as usize) / row_floats;
            let to_pos = from_pos + num_pos;
            let lp_start = from_pos / crate::paged_kv::PAGE_TOKENS;
            let lp_end = (to_pos - 1) / crate::paged_kv::PAGE_TOKENS;
            let page_bytes = planes * crate::paged_kv::PAGE_TOKENS * row_bytes;
            let mut page_buf = vec![0u8; page_bytes];
            let part_bytes: &mut [u8] = unsafe {
                std::slice::from_raw_parts_mut(part.data.as_mut_ptr().cast::<u8>(), part.data.len() * 4)
            };
            for lp in lp_start..=lp_end {
                let phys = *table.get(lp).ok_or("Straydog Paged KV logical page out of range")?;
                if phys < 0 {
                    return Err(format!("Straydog Paged KV logical page {lp} is unallocated for slot {slot}"));
                }
                let page_lo = lp * crate::paged_kv::PAGE_TOKENS;
                let lo = from_pos.max(page_lo) - page_lo;
                let hi = to_pos.min(page_lo + crate::paged_kv::PAGE_TOKENS) - page_lo;
                let dst_pos_off = page_lo + lo - from_pos;
                let span_bytes = (hi - lo) * row_bytes;
                if save {
                    self.paged_kv_copy_pages(qsa_layer_idx, &[phys], Some(&mut page_buf), None, false)?;
                    for plane in 0..planes {
                        let src_off = (plane * crate::paged_kv::PAGE_TOKENS + lo) * row_bytes;
                        let dst_off = (plane * num_pos + dst_pos_off) * row_bytes;
                        part_bytes[dst_off..dst_off + span_bytes]
                            .copy_from_slice(&page_buf[src_off..src_off + span_bytes]);
                    }
                } else {
                    if lo > 0 || hi < crate::paged_kv::PAGE_TOKENS {
                        self.paged_kv_copy_pages(qsa_layer_idx, &[phys], Some(&mut page_buf), None, false)?;
                    }
                    for plane in 0..planes {
                        let dst_off = (plane * crate::paged_kv::PAGE_TOKENS + lo) * row_bytes;
                        let src_off = (plane * num_pos + dst_pos_off) * row_bytes;
                        page_buf[dst_off..dst_off + span_bytes]
                            .copy_from_slice(&part_bytes[src_off..src_off + span_bytes]);
                    }
                    self.paged_kv_copy_pages(qsa_layer_idx, &[phys], Some(&mut page_buf), None, true)?;
                }
            }
            return Ok(());
        }

        if let Some(rest) = part.key.strip_prefix("@indexer:blk.") {
            let layer: usize = rest
                .strip_suffix('.')
                .and_then(|s| s.parse().ok())
                .ok_or("invalid @indexer layer key")?;
            let qsa_layer_idx = (layer / 4) as u32;
            if part.height == 1 {
                let entry = self.states.get(&part.key).ok_or("no such Straydog indexer state")?;
                let pool = (entry.rows * entry.cols - INDEX_HISTORY) / 128;
                let hist_base = 128 * pool;
                if part.offset < hist_base {
                    return Err("invalid Straydog paged indexer history offset".into());
                }
                let sub_off = (part.offset - hist_base) as usize;
                let sub_len = part.width as usize;
                if sub_off + sub_len > INDEX_HISTORY as usize {
                    return Err("Straydog paged indexer history range out of bounds".into());
                }
                let mut full_hist = vec![0f32; INDEX_HISTORY as usize];
                if save {
                    self.paged_kv_copy_history(slot, qsa_layer_idx, &mut full_hist, false)?;
                    part.data.copy_from_slice(&full_hist[sub_off..sub_off + sub_len]);
                } else {
                    if sub_off > 0 || sub_len < INDEX_HISTORY as usize {
                        self.paged_kv_copy_history(slot, qsa_layer_idx, &mut full_hist, false)?;
                    }
                    full_hist[sub_off..sub_off + sub_len].copy_from_slice(&part.data);
                    self.paged_kv_copy_history(slot, qsa_layer_idx, &mut full_hist, true)?;
                }
                return Ok(());
            }
            if part.height != 128 {
                return Err("invalid Straydog paged @indexer StatePart height".into());
            }
            let first_blk = part.offset as usize;
            let num_blks = part.width as usize;
            let last_blk = first_blk + num_blks;
            let lp_start = first_blk / crate::paged_kv::INDEX_PER_PAGE;
            let lp_end = (last_blk - 1) / crate::paged_kv::INDEX_PER_PAGE;
            let mut page_idx = vec![0f32; 128 * crate::paged_kv::INDEX_PER_PAGE];
            for lp in lp_start..=lp_end {
                let phys = *table.get(lp).ok_or("Straydog Paged KV logical page out of range")?;
                if phys < 0 {
                    return Err(format!("Straydog Paged KV logical page {lp} is unallocated for slot {slot}"));
                }
                let page_blk_lo = lp * crate::paged_kv::INDEX_PER_PAGE;
                let lo = first_blk.max(page_blk_lo) - page_blk_lo;
                let hi = last_blk.min(page_blk_lo + crate::paged_kv::INDEX_PER_PAGE) - page_blk_lo;
                let dst_blk_off = page_blk_lo + lo - first_blk;
                let span = hi - lo;
                if save {
                    self.paged_kv_copy_pages(qsa_layer_idx, &[phys], None, Some(&mut page_idx), false)?;
                    for col in 0..128 {
                        let src = col * crate::paged_kv::INDEX_PER_PAGE + lo;
                        let dst = col * num_blks + dst_blk_off;
                        part.data[dst..dst + span].copy_from_slice(&page_idx[src..src + span]);
                    }
                } else {
                    if lo > 0 || hi < crate::paged_kv::INDEX_PER_PAGE {
                        self.paged_kv_copy_pages(qsa_layer_idx, &[phys], None, Some(&mut page_idx), false)?;
                    }
                    for col in 0..128 {
                        let dst = col * crate::paged_kv::INDEX_PER_PAGE + lo;
                        let src = col * num_blks + dst_blk_off;
                        page_idx[dst..dst + span].copy_from_slice(&part.data[src..src + span]);
                    }
                    self.paged_kv_copy_pages(qsa_layer_idx, &[phys], None, Some(&mut page_idx), true)?;
                }
            }
            return Ok(());
        }
        Err("unexpected key in paged_state_copy".into())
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
