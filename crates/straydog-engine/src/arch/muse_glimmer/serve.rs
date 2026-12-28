//! Served Muse-Glimmer placement, TP=2 / single-GPU / 16GB host-spill orchestration, and checkpoints.

use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use serde_json::json;

use super::dflash::{
    estimate_dflash_vram_bytes, estimate_dflash_vram_bytes_from_header, find_dflash_gguf, find_dflash_gguf_in,
};
use super::lora;
use super::engine::{
    estimate_vram_bytes, kv_int8_enabled, tree_enabled, Engine, Settings as EngineSettings, Snapshot,
    DEFAULT_SCRATCH_BYTES, KV_Q8_HEAD_BYTES,
};
use super::{Hparams, EOS, EOT, START};
use crate::arch::checkpoints::{checkpoint_gib_env, checkpoint_slots, CheckpointSlots};
pub use crate::arch::checkpoints::{CHECKPOINTS, CHECKPOINT_BYTES};
use crate::arch::served::{
    self, DraftTree, Draw, ParallelMode, Placed, Proposal, Session, Settings, SlotLayout,
    MAX_AUTO_PARALLEL, RESERVE,
};
use crate::bundle;
use crate::experts::{Contents, Counts};
use crate::gpu::{ledger, Backend};
use crate::muse_vision;
use crate::pinned::Pinned;

/// Served Muse-Glimmer session.
pub type Model = Session<Engines>;

fn snapshot_bytes_at(
    hp: &Hparams,
    _batch: usize,
    pos: usize,
    kv_q8: bool,
    dflash_shape: Option<(usize, usize, usize, usize)>,
) -> u64 {
    let swa_active = pos.min(hp.sliding_window) as u64;
    let swa = hp.swa_layers() as u64 * 2 * swa_active * hp.kv_heads as u64 * hp.head_dim as u64 * 2;
    let full_head_bytes = if kv_q8 { KV_Q8_HEAD_BYTES as u64 } else { hp.head_dim as u64 * 2 };
    let full = hp.full_layers() as u64 * 2 * pos as u64 * hp.kv_heads as u64 * full_head_bytes;
    let dflash = dflash_shape.map_or(0u64, |(layers, win, kv_heads, head_dim)| {
        let active = pos.min(win) as u64;
        layers as u64 * 2 * active * kv_heads as u64 * head_dim as u64 * 2
    });
    swa + full + dflash
}

fn checkpoint_budget(
    hp: &Hparams,
    batch: usize,
    context: usize,
    host_memory_bytes: u64,
    kv_q8: bool,
    dflash_shape: Option<(usize, usize, usize, usize)>,
) -> u64 {
    if let Some(bytes) = checkpoint_gib_env() {
        return bytes;
    }
    let full = snapshot_bytes_at(hp, batch, context, kv_q8, dflash_shape);
    let cap = if host_memory_bytes > 0 {
        (host_memory_bytes / 4).max(512 << 20)
    } else {
        CHECKPOINT_BYTES
    };
    CHECKPOINT_BYTES.max(full).min(cap)
}

pub struct Engines {
    engine: Engine<'static, Pinned>,
    vision: Option<muse_vision::Encoder>,
    hp: Hparams,
    batch: usize,
    kv_q8: bool,
    half_gemm: bool,
    checkpoints: CheckpointSlots<Snapshot>,
    captured_pos: Option<usize>,
}

impl Engines {
    /// Save a checkpoint at `pos` into `slot`, reusing pages from existing snapshots (including
    /// the previous occupant of `slot` and any slots scheduled for eviction) before evicting.
    /// Non-fatal on host budget skip (`CheckpointSaved::SkippedBudget`), restoring any prior
    /// occupant intact so `Session::save_checkpoint_of` never binds new tokens to the old snapshot.
    fn save_at(&mut self, slot: usize, pos: usize) -> Result<served::CheckpointSaved, String> {
        if slot >= self.checkpoints.len() {
            return Err("no such Straydog checkpoint".into());
        }
        // Take the existing slot snapshot (instead of dropping immediately) so an in-place
        // conversation extension can incrementally reuse its Arc pages & SWA window rows,
        // and restore it if budget refuses or snapshot fails (Invariant C).
        let prev_slot = self.checkpoints.take(slot);
        let required = snapshot_bytes_at(&self.hp, self.batch, pos, self.kv_q8, self.engine.dflash_snapshot_shape());
        let Some(given_up) = self.checkpoints.plan_evictions(slot, required, Snapshot::bytes) else {
            if let Some(prev) = prev_slot {
                self.checkpoints.insert(slot, prev);
            }
            return Ok(served::CheckpointSaved::SkippedBudget);
        };
        let lineage = self.engine.lineage();
        let target = self.engine.history().get(..pos);
        let base_snap = target.and_then(|hist| {
            self.checkpoints
                .iter()
                .chain(prev_slot.iter())
                .filter(|s| s.lineage() == lineage && s.position() <= pos && hist.starts_with(s.history()))
                .max_by_key(|s| s.position())
        });
        let snap = match self.engine.snapshot_at_with_base(pos, base_snap) {
            Ok(s) => s,
            Err(err) => {
                if let Some(prev) = prev_slot {
                    self.checkpoints.insert(slot, prev);
                }
                return Err(err);
            }
        };
        drop(prev_slot);
        self.checkpoints.evict(&given_up);
        self.checkpoints.insert(slot, snap);
        Ok(served::CheckpointSaved::Saved)
    }

    /// Dedicated non-destructive SharedPaged preemption eviction API (Invariant C):
    /// checks host memory admission & checkpoint budget first, saves `slot`'s full state into
    /// `ckpt_slot`, and ONLY releases `slot`'s GPU pages after the host snapshot succeeds.
    fn evict_slot_to_host_impl(&mut self, slot: usize, ckpt_slot: usize) -> Result<bool, String> {
        if slot >= self.engine.total_slots() || ckpt_slot >= self.checkpoints.len() {
            return Ok(false);
        }
        let saved_active = self.engine.active_slot();
        if saved_active != slot {
            self.engine.select_slot(slot)?;
        }
        let pos = self.engine.position();
        if pos == 0 {
            self.engine.release_slot(slot);
            if saved_active != slot {
                let _ = self.engine.select_slot(saved_active);
            }
            return Ok(true);
        }
        let required = snapshot_bytes_at(&self.hp, self.batch, pos, self.kv_q8, self.engine.dflash_snapshot_shape());
        if !<Self as served::Engines>::can_accept_s2(self, required) {
            if saved_active != slot {
                let _ = self.engine.select_slot(saved_active);
            }
            return Ok(false);
        }
        let prev_ckpt = self.checkpoints.take(ckpt_slot);
        let Some(given_up) = self.checkpoints.plan_evictions(ckpt_slot, required, Snapshot::bytes) else {
            if let Some(prev) = prev_ckpt {
                self.checkpoints.insert(ckpt_slot, prev);
            }
            if saved_active != slot {
                let _ = self.engine.select_slot(saved_active);
            }
            return Ok(false);
        };
        let lineage = self.engine.lineage();
        let target = self.engine.history().get(..pos);
        let base_snap = target.and_then(|hist| {
            self.checkpoints
                .iter()
                .chain(prev_ckpt.iter())
                .filter(|s| s.lineage() == lineage && s.position() <= pos && hist.starts_with(s.history()))
                .max_by_key(|s| s.position())
        });
        let snap = match self.engine.snapshot_at_with_base(pos, base_snap) {
            Ok(s) => s,
            Err(err) => {
                if let Some(prev) = prev_ckpt {
                    self.checkpoints.insert(ckpt_slot, prev);
                }
                if saved_active != slot {
                    let _ = self.engine.select_slot(saved_active);
                }
                return Err(err);
            }
        };
        drop(prev_ckpt);
        self.checkpoints.evict(&given_up);
        self.checkpoints.insert(ckpt_slot, snap);
        // Host snapshot is now safely stored: release `slot`'s GPU pages and reservation,
        // and restore previous active slot.
        self.engine.release_slot(slot);
        if saved_active != slot {
            self.engine.select_slot(saved_active)?;
        }
        Ok(true)
    }
}

impl served::Engines for Engines {
    fn forward(&mut self, tokens: &[u32]) -> Result<Vec<f32>, String> {
        self.engine.forward(tokens)
    }

    fn forward_top(&mut self, tokens: &[u32], top_k: usize) -> Result<Option<Vec<(f32, u32)>>, String> {
        if top_k == 0 || top_k > 64 {
            return Ok(None);
        }
        self.engine.forward_top(tokens, top_k).map(Some)
    }

    fn forward_top_p(
        &mut self,
        tokens: &[u32],
        top_k: usize,
        temperature: f64,
    ) -> Result<Option<(Vec<(f32, u32)>, f64)>, String> {
        if top_k == 0 || top_k > 64 || !(temperature.is_finite() && temperature > 0.0) {
            return Ok(None);
        }
        self.engine.forward_top_p(tokens, top_k, temperature).map(Some)
    }

    fn reset(&mut self) {
        self.captured_pos = None;
        self.engine.reset();
    }

    fn total_slots(&self) -> usize {
        self.engine.total_slots()
    }

    fn slot_layout(&self) -> SlotLayout {
        self.engine.slot_layout()
    }

    fn slot_context(&self) -> usize {
        self.engine.slot_context()
    }

    fn select_slot(&mut self, slot: usize) -> Result<(), String> {
        self.engine.select_slot(slot)
    }

    fn reset_slot(&mut self, slot: usize) {
        self.captured_pos = None;
        self.engine.reset_slot(slot);
    }

    fn invalidate_rings_for_void(&mut self, slot: usize, valid_len: usize) -> bool {
        self.captured_pos = None;
        self.engine.invalidate_rings_for_void(slot, valid_len)
    }

    fn can_admit_paged_pages(&self, required_tokens: usize, active_slots: &[usize]) -> bool {
        self.engine.can_admit_paged_pages(required_tokens, active_slots)
    }

    fn slot_checkpoint_intact(&self, slot: usize, ckpt_slot: usize) -> bool {
        let Some(snap) = self.checkpoints.get(ckpt_slot) else {
            return false;
        };
        self.engine.slot_prefix_intact_at(slot, snap)
    }

    fn can_admit_paged_pages_keeping(
        &self,
        slot: usize,
        required_tokens: usize,
        active_slots: &[usize],
        keep_intact_pages: usize,
    ) -> bool {
        self.engine
            .can_admit_paged_pages_keeping(slot, required_tokens, active_slots, keep_intact_pages)
    }

    fn plan_prefix_share(
        &self,
        dst_slot: usize,
        ckpt_slot: usize,
        active_slots: &[usize],
    ) -> Option<(usize, usize)> {
        let snap = self.checkpoints.get(ckpt_slot)?;
        self.engine.plan_prefix_share(dst_slot, snap, active_slots)
    }

    fn can_admit_paged_pages_sharing(
        &self,
        required_tokens: usize,
        active_slots: &[usize],
        src_slot: usize,
        shared_full_pages: usize,
    ) -> bool {
        self.engine
            .can_admit_paged_pages_sharing(required_tokens, active_slots, src_slot, shared_full_pages)
    }

    fn reserve_slot_pages(
        &mut self,
        slot: usize,
        required_tokens: usize,
        bounded: bool,
        fresh_admit: bool,
    ) -> Result<bool, String> {
        self.engine.reserve_slot_pages(slot, required_tokens, bounded, fresh_admit)
    }

    fn reserve_slot_pages_keeping(
        &mut self,
        slot: usize,
        required_tokens: usize,
        keep_intact_pages: usize,
        bounded: bool,
        fresh_admit: bool,
    ) -> Result<bool, String> {
        self.engine
            .reserve_slot_pages_keeping(slot, required_tokens, keep_intact_pages, bounded, fresh_admit)
    }

    fn reserve_slot_pages_for_share(
        &mut self,
        slot: usize,
        required_tokens: usize,
        src_slot: usize,
        shared_full_pages: usize,
        bounded: bool,
        fresh_admit: bool,
    ) -> Result<bool, String> {
        self.engine
            .reserve_slot_pages_for_share(slot, required_tokens, src_slot, shared_full_pages, bounded, fresh_admit)
    }

    fn restore_checkpoint_with_shared_prefix(
        &mut self,
        ckpt_slot: usize,
        src_slot: usize,
        shared_full_pages: usize,
    ) -> Result<(), String> {
        if ckpt_slot >= self.checkpoints.len() {
            return Err("no such Straydog checkpoint".into());
        }
        let snap = self
            .checkpoints
            .get(ckpt_slot)
            .ok_or("the Straydog checkpoint was given up")?;
        self.engine
            .restore_ring_and_tail_with_shared_full(snap, src_slot, shared_full_pages)
    }

    fn release_slot_reservation(&mut self, slot: usize) {
        self.engine.release_slot_reservation(slot);
    }

    fn shrink_slot_reservation(&mut self, slot: usize) {
        self.engine.shrink_slot_reservation(slot);
    }

    fn select_preemption_victim(&self, requester_slot: usize, active_slots: &[usize]) -> Option<usize> {
        self.engine.select_preemption_victim(requester_slot, active_slots)
    }

    fn evict_slot_to_host(&mut self, slot: usize, ckpt_slot: usize) -> Result<bool, String> {
        self.evict_slot_to_host_impl(slot, ckpt_slot)
    }

    fn release_slot(&mut self, slot: usize) -> Result<(), String> {
        self.captured_pos = None;
        self.engine.release_slot(slot);
        Ok(())
    }

    fn set_combined_single(&mut self, combined: bool) -> Result<(), String> {
        self.captured_pos = None;
        self.engine.set_combined_single(combined)
    }

    fn verify_rows(&self) -> usize {
        self.engine.verify_rows()
    }

    fn take_draft_stats(&mut self) -> Option<(usize, Vec<usize>, f64)> {
        self.engine.take_draft_stats()
    }

    fn drafter_name(&self) -> &'static str {
        "DFlash2"
    }

    fn draft(&mut self, anchor: u32, max: usize, _draw: Option<Draw>) -> Result<Option<Proposal>, String> {
        if !self.engine.has_dflash() {
            return Ok(None);
        }
        let tokens = self.engine.draft(anchor, max)?;
        Ok(Some(Proposal { tokens, probabilities: Vec::new() }))
    }

    fn draft_sparse(
        &mut self,
        _anchor: u32,
        _max: usize,
        _sampling: &crate::sampling::Sampling,
        _seed: u64,
    ) -> Result<Option<(Vec<u32>, Vec<Vec<(u32, f64)>>)>, String> {
        Ok(None)
    }

    fn verify(&mut self, tokens: &[u32]) -> Result<Vec<f32>, String> {
        self.engine.forward_verify_flat(tokens)
    }

    fn verify_into(&mut self, tokens: &[u32], into: &mut Vec<f32>) -> Result<(), String> {
        self.engine.forward_verify_into(tokens, into)
    }

    fn verify_top(&mut self, tokens: &[u32], top_k: usize) -> Result<Option<Vec<Vec<(f32, u32)>>>, String> {
        if top_k == 0 || top_k > 64 {
            return Ok(None);
        }
        self.engine.forward_verify_top(tokens, top_k).map(Some)
    }

    fn verify_top_p(
        &mut self,
        tokens: &[u32],
        top_k: usize,
        temperature: f64,
    ) -> Result<Option<(Vec<Vec<(f32, u32)>>, Vec<f64>)>, String> {
        if top_k == 0 || top_k > 64 || !(temperature.is_finite() && temperature > 0.0) {
            return Ok(None);
        }
        self.engine.forward_verify_top_z(tokens, top_k, temperature).map(Some)
    }

    fn last_verify_logits(&mut self) -> Result<Vec<f32>, String> {
        self.engine.read_last_logits()
    }

    fn rewind(&mut self, keep: usize) -> Result<(), String> {
        self.engine.rewind_verify(keep)
    }

    fn draft_tree(
        &mut self,
        anchor: u32,
        max_nodes: usize,
        max_depth: usize,
        sampling: &crate::sampling::Sampling,
    ) -> Result<Option<DraftTree>, String> {
        if !tree_enabled() || !self.engine.has_dflash() {
            return Ok(None);
        }
        self.engine.draft_tree(anchor, max_nodes, max_depth, sampling.temperature)
    }

    fn verify_tree_into(&mut self, tree: &DraftTree, into: &mut Vec<f32>) -> Result<(), String> {
        self.engine.forward_verify_tree_into(tree, into)
    }

    fn verify_tree_top(&mut self, tree: &DraftTree, top_k: usize) -> Result<Option<Vec<Vec<(f32, u32)>>>, String> {
        if top_k == 0 || top_k > 64 {
            return Ok(None);
        }
        self.engine.forward_verify_tree_top(tree, top_k).map(Some)
    }

    fn verify_tree_top_p(
        &mut self,
        tree: &DraftTree,
        top_k: usize,
        temperature: f64,
    ) -> Result<Option<(Vec<Vec<(f32, u32)>>, Vec<f64>)>, String> {
        if top_k == 0 || top_k > 64 || !(temperature.is_finite() && temperature > 0.0) {
            return Ok(None);
        }
        self.engine.forward_verify_tree_top_z(tree, top_k, temperature).map(Some)
    }

    fn rewind_tree(&mut self, path: &[usize]) -> Result<(), String> {
        self.engine.rewind_verify_tree(path)
    }

    fn supports_batch_decode(&self) -> bool {
        self.engine.supports_e2_batch()
    }

    fn batch_max_total_rows(&self) -> usize {
        self.engine.e2_max_total_rows()
    }

    fn draft_trees_batch(
        &mut self,
        requests: &[served::BatchDraftSlot],
    ) -> Result<Option<Vec<Option<DraftTree>>>, String> {
        if !tree_enabled() || !self.engine.has_dflash() {
            return Ok(None);
        }
        self.engine.draft_trees_batch(requests)
    }

    fn forward_batch(
        &mut self,
        inputs: &[served::BatchForwardSlot<'_>],
    ) -> Result<Vec<served::BatchForwardOutput>, String> {
        let mapped: Vec<super::engine::BatchSlotInput<'_>> = inputs
            .iter()
            .map(|inp| super::engine::BatchSlotInput {
                slot: inp.slot,
                tokens: inp.tokens,
                tree: inp.tree,
                top_k: inp.top_k,
            })
            .collect();
        let outs = self.engine.forward_batch(&mapped)?;
        Ok(outs
            .into_iter()
            .map(|o| served::BatchForwardOutput {
                slot: o.slot,
                row_off: o.row_off,
                rows: o.rows,
                pos0: o.pos0,
                read: match o.read {
                    super::engine::BatchSlotRead::TopK { rows, totals } => {
                        served::BatchReadPayload::TopK { rows, totals }
                    }
                    super::engine::BatchSlotRead::FullLogits(v) => served::BatchReadPayload::FullLogits(v),
                },
            })
            .collect())
    }

    fn read_batch_logits_slice(&mut self, row_off: usize, rows: usize) -> Result<Vec<f32>, String> {
        self.engine.read_batch_logits_slice(row_off, rows)
    }

    fn commit_batch_slot(
        &mut self,
        slot: usize,
        row_off: usize,
        rows_fed: usize,
        pos0: usize,
        path: &[usize],
        accepted_tokens: &[u32],
    ) -> Result<(), String> {
        self.engine
            .commit_batch_slot(slot, row_off, rows_fed, pos0, path, accepted_tokens)
    }

    fn commit_batch_slots(&mut self, items: &[served::BatchCommitSlot<'_>]) -> Vec<Result<(), String>> {
        self.engine.commit_batch_slots(items)
    }

    fn sync_batch_slot(&mut self) {
        self.engine.sync_dflash_slot();
    }

    fn counts(&self) -> (u64, u64, u64) {
        (0, 0, 0)
    }

    fn store_counts(&self) -> Option<Counts> {
        None
    }

    fn contents(&self) -> Contents {
        (Vec::new(), Vec::new())
    }

    fn warm(&mut self, vram: &[(usize, usize)], host: &[(usize, usize)]) -> Result<(usize, usize, usize), String> {
        Ok((0, vram.len(), host.len()))
    }

    fn poll(&mut self) -> Result<usize, String> {
        Ok(0)
    }

    fn devices_per_expert(&self) -> usize {
        1
    }

    fn gpus(&self) -> Vec<&Backend> {
        self.engine.gpus().collect()
    }

    fn check_device_health(&mut self) -> Result<(), String> {
        self.engine.check_device_health()
    }

    fn settle(&mut self) -> Result<(), String> {
        Ok(())
    }

    fn make_room(&mut self) -> Result<bool, String> {
        Ok(true)
    }

    fn is_ram_pressured(&self) -> bool {
        self.checkpoints.in_ram_pressure()
    }

    fn tend_memory(&mut self) -> Result<(), String> {
        let avail = crate::host::effective_available_bytes();
        let _ = self.checkpoints.evict_under_ram_pressure(avail, Snapshot::bytes);
        Ok(())
    }

    fn vision(&self) -> bool {
        self.vision.is_some()
    }

    fn shown_layers(&self) -> serde_json::Value {
        self.engine.shown_layers()
    }

    fn encode_vision(&mut self, images: &[served::VisionInput<'_>]) -> Result<Vec<Vec<f32>>, String> {
        let encoder = self.vision.as_ref().ok_or("Muse-Glimmer vision encoder (mmproj) is not loaded")?;
        let prepared: Vec<&muse_vision::Prepared> = images
            .iter()
            .map(|img| match img {
                served::VisionInput::Muse(p) => Ok(*p),
                _ => Err("Muse-Glimmer vision encoder received incompatible image input".into()),
            })
            .collect::<Result<_, String>>()?;
        encoder.encode_all_on(self.engine.gpu0_mut(), &prepared, self.half_gemm)
    }

    fn prefix_layout(&self, placement: &serde_json::Value) -> String {
        let lora_key = placement["lora"]
            .as_array()
            .map(|items| {
                items
                    .iter()
                    .map(|item| {
                        format!(
                            "{}@{}",
                            item["sha256"].as_str().unwrap_or(""),
                            item["strength"].as_f64().map(|s| s.to_bits()).unwrap_or(0)
                        )
                    })
                    .collect::<Vec<_>>()
                    .join(",")
            })
            .unwrap_or_default();
        let dflash_key = placement["dflash2"]["id"].as_str().unwrap_or("");
        format!(
            "muse-glimmer checkpoint 3 mode {} devices {} kv_q8 {} dflash [{}] lora [{}]",
            placement["mode"], placement["devices"], placement["kv_q8"], dflash_key, lora_key
        )
    }

    fn set_images(&mut self, spans: Vec<(usize, Arc<Vec<f32>>)>) {
        self.engine.set_images(spans);
    }

    fn checkpoints(&self) -> usize {
        self.checkpoints.len()
    }

    fn whole_checkpoints(&self) -> bool {
        true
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

    fn holds(&self, slot: usize) -> bool {
        self.checkpoints.holds(slot)
    }

    fn state_bytes(&self, tokens: usize) -> u64 {
        snapshot_bytes_at(&self.hp, self.batch, tokens, self.kv_q8, self.engine.dflash_snapshot_shape())
    }

    fn checkpoint_bytes(&self, slot: usize) -> u64 {
        self.checkpoints.bytes_at(slot, Snapshot::bytes)
    }

    fn capture_at(&mut self, position: Option<usize>) -> bool {
        if let Some(pos) = position {
            self.captured_pos = Some(pos);
        }
        true
    }

    fn checkpoint_captured(&mut self, slot: usize) -> Result<(), String> {
        self.checkpoint_captured_save(slot).map(|_| ())
    }

    fn checkpoint_captured_save(&mut self, slot: usize) -> Result<served::CheckpointSaved, String> {
        let pos = self.captured_pos.take().ok_or("no captured Muse-Glimmer checkpoint position")?;
        self.save_at(slot, pos)
    }

    fn checkpoint(&mut self, slot: usize, save: bool) -> Result<(), String> {
        if !save {
            if slot >= self.checkpoints.len() {
                return Err("no such Straydog checkpoint".into());
            }
            let snap = self.checkpoints.get(slot).ok_or("the Straydog checkpoint was given up")?;
            return self.engine.restore(snap);
        }
        self.checkpoint_save(slot).map(|_| ())
    }

    fn checkpoint_save(&mut self, slot: usize) -> Result<served::CheckpointSaved, String> {
        let pos = self.engine.position();
        self.save_at(slot, pos)
    }

    fn export_checkpoint(&mut self, slot: usize) -> Result<Vec<u8>, String> {
        let snap = self.checkpoints.get(slot).ok_or("the Straydog checkpoint was given up")?;
        snap.to_bytes()
    }

    fn import_checkpoint(&mut self, slot: usize, bytes: &[u8], tokens: &[u32]) -> Result<usize, String> {
        if slot >= self.checkpoints.len() {
            return Err("no such Straydog checkpoint".into());
        }
        let snap = Snapshot::from_bytes(bytes)?;
        let pos = snap.position();
        if snap.history() != tokens {
            return Err("a kept conversation whose state does not match its tokens".into());
        }
        let required = snap.bytes();
        let given_up = self.checkpoints.plan_evictions(slot, required, Snapshot::bytes)
            .ok_or("a kept conversation larger than the checkpoints' budget")?;
        self.checkpoints.take(slot);
        self.checkpoints.evict(&given_up);
        self.checkpoints.insert(slot, snap);
        Ok(pos)
    }
}

/// Pure Muse-Glimmer S1/S4 slot planner (Design §3.2, §3.3 (B), & Stage S4):
/// - `Auto` ONLY permits Tier H1 (`IndependentFull`) up to `MAX_AUTO_PARALLEL` and NEVER selects
///   `FixedSplit` (preserving full per-slot context).
/// - Explicit `--parallel N` prefers H1 (`IndependentFull`), falling back to **`SharedPaged`**
///   (full `context` per slot up to 1M tokens via a dynamically sized 256-tok page pool!) when H1
///   does not fit all `N` slots and per-slot SWA/DFlash/page-table overhead fits in `spare_vram`.
/// - All host-KV or host-FFN-spill configurations stay `Single`.
pub(crate) fn plan_muse_parallel(
    mode: ParallelMode,
    context: usize,
    is_resident: bool,
    host_kv: bool,
    spare_vram: u64,
    one_slot_vram: u64,
    split_extra_vram: u64,
) -> (usize, SlotLayout, usize) {
    if !is_resident || host_kv {
        return (1, SlotLayout::Single, context);
    }
    let cap = match mode {
        ParallelMode::Single => return (1, SlotLayout::Single, context),
        ParallelMode::Auto => MAX_AUTO_PARALLEL,
        ParallelMode::Fixed(n) if n <= 1 => return (1, SlotLayout::Single, context),
        ParallelMode::Fixed(n) => n,
    };
    let mut full_best: Option<(usize, SlotLayout, usize)> = None;
    if one_slot_vram > 0 && spare_vram >= one_slot_vram {
        let extra = (spare_vram / one_slot_vram) as usize;
        let n = 1usize.saturating_add(extra).min(cap);
        if n >= 2 {
            if matches!(mode, ParallelMode::Auto) || n == cap {
                return (n, SlotLayout::IndependentFull, context);
            }
            full_best = Some((n, SlotLayout::IndependentFull, context));
        }
    }
    // `Auto` MUST NEVER choose `FixedSplit` (Design §3.2 P0-1).
    if matches!(mode, ParallelMode::Auto) {
        return (1, SlotLayout::Single, context);
    }
    let max_by_vram = if split_extra_vram > 0 {
        1usize.saturating_add((spare_vram / split_extra_vram) as usize)
    } else {
        cap
    };
    let n = cap.min(max_by_vram);
    if n >= 2 && full_best.is_none_or(|(nf, _, _)| n > nf) {
        // S4 SharedPaged: keeps FULL `context` (up to 1M!) across all `n` slots using a dynamic
        // physical 256-token page pool (base `context.div_ceil(256)` pages + extra spare VRAM pages).
        return (n, SlotLayout::SharedPaged, context);
    }
    if let Some(best) = full_best {
        return best;
    }
    (1, SlotLayout::Single, context)
}

/// Additional per-GPU VRAM headroom to preserve before allocating the optional FP16 prefill
/// expansion cache so explicit `--parallel N` (`ParallelMode::Fixed(n)`, `n >= 2`) receives all
/// `n` requested slots. `Single` and `Auto` always return 0 so `N=1` residency is untouched.
pub(crate) fn expansion_cache_parallel_reserve(
    mode: ParallelMode,
    _context: usize,
    is_resident: bool,
    host_kv: bool,
    min_free: u64,
    one_slot_vram: u64,
    split_extra_vram: u64,
) -> u64 {
    if !is_resident || host_kv {
        return 0;
    }
    let ParallelMode::Fixed(n) = mode else {
        return 0;
    };
    if n <= 1 {
        return 0;
    }
    let extra = (n - 1) as u64;
    let full_reserve = extra.saturating_mul(one_slot_vram).saturating_add(640 << 20);
    // Prefer full-context `IndependentFull` slots whenever at least 4 GiB still remains for the
    // expansion cache; otherwise reserve `SharedPaged` per-slot SWA/DFlash + page-table headroom.
    if min_free >= full_reserve.saturating_add(4 << 30) {
        return full_reserve;
    }
    extra.saturating_mul(split_extra_vram).saturating_add(640 << 20)
}

fn pick_batch(settings: &Settings, min_budget: u64, context: usize) -> usize {
    let default_for_vram = if min_budget >= (28 << 30) {
        4096
    } else if min_budget >= (8 << 30) {
        1024
    } else {
        256
    };
    let cap = context.clamp(16, 16384);
    if settings.batch > 0 {
        settings.batch.clamp(16, cap)
    } else {
        default_for_vram.min(cap)
    }
}

fn scratch_bytes_for(hp: &Hparams, parts: usize, batch: usize, min_vram: u64, half_gemm: bool) -> u64 {
    let ffn_share = (hp.ffn / parts.max(1)) as u64;
    let max_cols = ffn_share
        .max(hp.width as u64)
        .max(((hp.heads / parts.max(1)) * hp.head_dim) as u64);
    let elem_bytes = if half_gemm { 2u64 } else { 4u64 };
    let in_bytes = batch as u64 * max_cols * elem_bytes;
    if min_vram < (24 << 30) {
        // Ensure staged input + GEMM weight tiles always fit even with an explicit `--batch-size`.
        let min_need = in_bytes.saturating_add(16 << 20);
        let aligned = (min_need + (16 << 20) - 1) & !((16u64 << 20) - 1);
        return aligned.max(DEFAULT_SCRATCH_BYTES);
    }
    // Keep the largest FFN matrix (`width x ffn_share`) + staged input (`batch x ffn_share`)
    // fitting in ONE single aligned BLAS GEMM tile without splitting.
    let mat_bytes = hp.width as u64 * ffn_share * elem_bytes;
    let need = mat_bytes.saturating_add(in_bytes).saturating_add(16 << 20);
    let aligned = (need + (16 << 20) - 1) & !((16u64 << 20) - 1);
    aligned.max(176 << 20)
}

/// Open the Muse-Glimmer GGUF in `root` and place it across the selected GPUs.
pub fn place(
    root: &Path,
    id: bundle::Id,
    data_dir: &Path,
    settings: &Settings,
    progress: &(dyn Fn(&str, u64, u64) + Sync),
) -> Result<Model, String> {
    let started = Instant::now();
    let pins = bundle::on_demand(id)?;
    let files = Pinned::open(root, data_dir, &pins)?;
    let open_seconds = started.elapsed().as_secs_f64();

    let hp = Hparams::from_header(&files.header)?;
    if !(1..=hp.context_length).contains(&settings.context) {
        return Err(format!(
            "Straydog context {} must be between 1 and {} tokens for Muse-Glimmer",
            settings.context, hp.context_length
        ));
    }
    if settings.devices.is_empty() || settings.devices.len() != settings.vram_bytes.len() {
        return Err("Muse-Glimmer placement requires matching devices and VRAM budgets".into());
    }

    let min_vram = settings.vram_bytes.iter().copied().min().unwrap_or(0);
    let requested_batch = pick_batch(settings, min_vram, settings.context);
    let mut batch = requested_batch;
    let parts = settings.devices.len();
    enum DflashOpened {
        Pinned { pinned: Pinned, name: String, sha256: String },
        Local(std::path::PathBuf),
    }
    let dflash_opened = if !settings.drafts {
        None
    } else if let Some(explicit) = settings.drafter.as_deref() {
        let found = find_dflash_gguf_in(explicit, Some(hp.width)).ok_or_else(|| {
            format!("no compatible Muse-Glimmer DFlash2 GGUF found at {}", explicit.display())
        })?;
        Some(DflashOpened::Local(found))
    } else if !id.is_local() {
        match bundle::dflash_gguf_in(root, id)? {
            Some((source, path)) => {
                let dir = path.parent().ok_or("Muse-Glimmer DFlash2 drafter has no directory")?;
                let pinned = Pinned::open(dir, data_dir, &source.pins())
                    .map_err(|e| format!("Muse-Glimmer DFlash2 drafter: {e}"))?;
                Some(DflashOpened::Pinned { pinned, name: source.asset.name, sha256: source.asset.sha256 })
            }
            None => None,
        }
    } else {
        find_dflash_gguf(root, &hp).map(DflashOpened::Local)
    };
    // (LoRA adapters are read whole here, once: the bytes their SHA-256 is of are the bytes attached)
    let adapters = settings
        .lora
        .iter()
        .map(|(path, strength)| lora::read(path, super::ARCHITECTURE, *strength))
        .collect::<Result<Vec<_>, String>>()?;
    let lora_vram: u64 = adapters.iter().map(|adapter| lora::device_bytes(adapter, parts)).sum();
    let usable_for = |b: usize| -> u64 {
        let tap_cap = super::dflash::tap_cap_for_batch(b);
        let dflash_vram = match &dflash_opened {
            Some(DflashOpened::Pinned { pinned, .. }) => {
                estimate_dflash_vram_bytes_from_header(&pinned.header, parts, tap_cap).unwrap_or(0)
            }
            Some(DflashOpened::Local(p)) => estimate_dflash_vram_bytes(p, parts, tap_cap).unwrap_or(0),
            None => 0,
        };
        min_vram.saturating_sub(RESERVE).saturating_sub(dflash_vram).saturating_sub(lora_vram)
    };
    let mut usable_min = usable_for(batch);

    // 1. Check full-VRAM residency first.
    let scratch_bytes = scratch_bytes_for(&hp, parts, batch, min_vram, settings.half_gemm);
    let kv_q8 = kv_int8_enabled();
    let mut eng_settings = EngineSettings {
        context: settings.context,
        batch,
        host_kv: false,
        kv_q8,
        host_ffn_layers: 0,
        scratch_bytes,
        expansion_bytes: 0,
        half_gemm: settings.half_gemm,
    };
    let (need_full, _) = estimate_vram_bytes(&hp, &files, &eng_settings, parts);
    if need_full > usable_min {
        // 1b. If a large prefill batch pushed a resident model over VRAM, try stepping down the
        //     prefill batch to preserve full-VRAM residency. If full-VRAM still does not fit,
        //     keep the original batch (capped at 2048 below before spilling) so host-staged
        //     prefill neither wastes VRAM at 4096+ nor pays 4x extra PCIe passes at 256.
        let mut trial = eng_settings.clone();
        for smaller in [8192usize, 4096, 2048, 1024, 512, 256] {
            if trial.batch <= smaller {
                continue;
            }
            trial.batch = smaller;
            trial.scratch_bytes = scratch_bytes_for(&hp, parts, smaller, min_vram, settings.half_gemm);
            let trial_usable = usable_for(smaller);
            if estimate_vram_bytes(&hp, &files, &trial, parts).0 <= trial_usable {
                eng_settings = trial;
                usable_min = trial_usable;
                batch = smaller;
                break;
            }
        }
    }
    let (need_full, _) = estimate_vram_bytes(&hp, &files, &eng_settings, parts);
    if need_full > usable_min {
        // 1c. Before spilling KV/FFN layers to host memory, cap batches above 2048 to 2048 so
        //     28+ GiB GPUs do not trade ~1 GiB of extra scratch/ring VRAM for extra host-staged
        //     FFN layers streamed on every decode step.
        if eng_settings.batch > 2048 {
            eng_settings.batch = 2048;
            eng_settings.scratch_bytes = scratch_bytes_for(&hp, parts, 2048, min_vram, settings.half_gemm);
            usable_min = usable_for(2048);
        }
        // 2. Spill Full-attention KV cache to mapped pinned host memory first.
        eng_settings.host_kv = true;
        // 3. Spill trailing layers' dense FFN matrices into contiguous pinned host packs streamed via
        //    double-buffered async PCIe DMA into two VRAM staging slots (exact fit including staging).
        while eng_settings.host_ffn_layers < hp.layers
            && estimate_vram_bytes(&hp, &files, &eng_settings, parts).0 > usable_min
        {
            eng_settings.host_ffn_layers += 1;
        }
        // 4. If all FFN layers are host-staged and VRAM is still tight, step down the prefill batch
        //    (updating both engine settings and outer `batch` used by Session / checkpoints / placement).
        for smaller in [2048usize, 1024, 512, 256, 128] {
            if eng_settings.batch <= smaller {
                continue;
            }
            if estimate_vram_bytes(&hp, &files, &eng_settings, parts).0 <= usable_min {
                break;
            }
            eng_settings.batch = smaller;
            eng_settings.scratch_bytes = scratch_bytes_for(&hp, parts, smaller, min_vram, settings.half_gemm);
            usable_min = usable_for(smaller);
        }
        batch = eng_settings.batch;
    }
    if settings.batch > 0 && batch != requested_batch {
        eprintln!(
            "WARN Straydog Muse-Glimmer: clamped requested --batch-size {requested_batch} to {batch} to fit VRAM budget"
        );
    }

    let files: &'static Pinned = Box::leak(Box::new(files));
    let devs: Vec<(usize, u64)> = settings
        .devices
        .iter()
        .zip(&settings.vram_bytes)
        .map(|(&d, &b)| (d, b))
        .collect();

    let load_started = Instant::now();
    let mut engine = Engine::new(hp.clone(), files, &devs, eng_settings.clone(), progress)?;
    let mut lora_info = Vec::new();
    for adapter in &adapters {
        let attached = engine.attach_adapter(adapter)?;
        eprintln!(
            "Straydog Muse-Glimmer: LoRA adapter {} attached at strength {} (rank {}, {} weights, SHA-256 {})",
            attached.name, attached.strength, attached.rank, attached.sites, attached.sha256
        );
        lora_info.push(json!({
            "file": attached.name,
            "sha256": attached.sha256,
            "strength": attached.strength,
            "rank": attached.rank,
            "weights": attached.sites,
        }));
    }
    engine.charge(ledger::WEIGHTS);
    let emit_override = (settings.draft_max > 0).then_some(settings.draft_max);
    let dflash_info = if let Some(opened) = &dflash_opened {
        let (label, id_prefix, attach_res) = match opened {
            DflashOpened::Pinned { pinned, name, sha256 } => (
                name.as_str(),
                if sha256.is_empty() {
                    format!("{name}:{}", pinned.header.file_bytes)
                } else {
                    format!("{name}:{sha256}")
                },
                engine.attach_dflash_pinned_with(pinned, emit_override),
            ),
            DflashOpened::Local(path) => {
                let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("dflash.gguf");
                let fp = local_file_fingerprint(path);
                (
                    name,
                    format!("{name}:{fp}"),
                    engine.attach_dflash_with(path, emit_override),
                )
            }
        };
        match attach_res {
            Ok((bs, max_drafts)) => {
                eprintln!(
                    "Straydog Muse-Glimmer: DFlash2 drafter attached from {} (block {}, max {} draft tokens)",
                    label, bs, max_drafts
                );
                let shape_tag = engine
                    .dflash_snapshot_shape()
                    .map(|(l, w, kv, hd)| format!("{l}L-{kv}kv-{hd}d-{w}w"))
                    .unwrap_or_default();
                Some((bs, max_drafts, format!("{id_prefix}:{shape_tag}")))
            }
            Err(e) => {
                if settings.drafter.is_some() || matches!(opened, DflashOpened::Pinned { .. }) {
                    return Err(format!("failed to attach DFlash2 drafter: {e}"));
                }
                eprintln!("WARN Straydog Muse-Glimmer: skipping DFlash2 drafter ({e})");
                None
            }
        }
    } else {
        None
    };
    let load_seconds = load_started.elapsed().as_secs_f64();

    let vision_res: Option<(String, Result<muse_vision::Encoder, String>, bool)> = if let Some(explicit) = settings.mmproj.as_deref() {
        let path = muse_vision::find_mmproj_in(explicit).ok_or_else(|| {
            format!("no compatible Muse-Glimmer vision projector (mmproj) found at {}", explicit.display())
        })?;
        let label = path.file_name().and_then(|n| n.to_str()).unwrap_or("mmproj.gguf").to_string();
        Some((label, muse_vision::Encoder::open(&path), true))
    } else if !id.is_local() {
        match bundle::mmproj_in(root, id)? {
            Some((source, path)) => {
                let dir = path.parent().ok_or("Muse-Glimmer vision projector has no directory")?;
                let pinned = Pinned::open(dir, data_dir, &source.pins())
                    .map_err(|e| format!("Muse-Glimmer vision projector: {e}"))?;
                Some((source.asset.name, muse_vision::Encoder::open_pinned(pinned), true))
            }
            None => None,
        }
    } else {
        muse_vision::find_mmproj(root).map(|path| {
            let label = path.file_name().and_then(|n| n.to_str()).unwrap_or("mmproj.gguf").to_string();
            (label, muse_vision::Encoder::open(&path), false)
        })
    };
    let vision = match vision_res {
        Some((label, Ok(mut enc), _)) => {
            let free0 = engine
                .gpu0_mut()
                .memory()
                .map(|(used, budget)| budget.saturating_sub(used))
                .unwrap_or(0);
            let wbytes = enc.weight_bytes();
            let resident_ok = free0 >= wbytes.saturating_add(4 << 30)
                && enc.preload_on(engine.gpu0_mut()).is_ok();
            engine.charge(ledger::WEIGHTS);
            eprintln!(
                "Straydog Muse-Glimmer: vision projector attached from {} ({})",
                label,
                if resident_ok {
                    format!("{:.2} GiB VRAM resident", wbytes as f64 / (1u64 << 30) as f64)
                } else {
                    "0 permanent VRAM, layer-streamed".to_string()
                }
            );
            Some(enc)
        }
        Some((_, Err(e), strict)) => {
            if strict {
                return Err(e);
            }
            eprintln!("WARN Straydog Muse-Glimmer: skipping vision projector ({e})");
            None
        }
        None => None,
    };

    let expansion_cache_bytes = if eng_settings.host_ffn_layers == 0 && settings.half_gemm {
        let min_free = engine
            .gpus()
            .filter_map(|gpu| gpu.memory().ok().map(|(used, budget)| budget.saturating_sub(used)))
            .min()
            .unwrap_or(0);
        let base_margin = if vision.is_some() { 3u64 << 30 } else { 2u64 << 30 };
        let vision_extra = if vision.is_some() { 1u64 << 30 } else { 0 };
        let parallel_reserve = expansion_cache_parallel_reserve(
            settings.parallel,
            settings.context,
            eng_settings.host_ffn_layers == 0,
            eng_settings.host_kv,
            min_free,
            engine.one_slot_vram_bytes(),
            engine.fixed_split_extra_vram_bytes(),
        );
        let margin = base_margin.max(parallel_reserve.saturating_add(vision_extra));
        let cap = engine.full_fp16_expansion_bytes().saturating_add(64 << 20);
        let avail = min_free.saturating_sub(margin).min(cap) & !((256u64 << 20) - 1);
        if avail >= (512 << 20) {
            match engine.enable_expansion_cache(avail) {
                Ok(()) => {
                    eprintln!(
                        "Straydog Muse-Glimmer: pinned FP16 prefill expansion cache {:.2} GiB/GPU (full model {:.2} GiB/GPU)",
                        avail as f64 / (1u64 << 30) as f64,
                        engine.full_fp16_expansion_bytes() as f64 / (1u64 << 30) as f64,
                    );
                    avail
                }
                Err(e) => {
                    eprintln!("WARN Straydog Muse-Glimmer: skipping FP16 expansion cache ({e})");
                    0
                }
            }
        } else {
            0
        }
    } else {
        0
    };

    let is_resident = eng_settings.host_ffn_layers == 0;
    // Plan multi-slot S1 VRAM placement AFTER vision resident and FP16 expansion cache are already
    // allocated so `N=1` residency is never degraded by even a single byte (Design §3.2).
    if settings.parallel != ParallelMode::Single && is_resident && !eng_settings.host_kv {
        let min_free = engine
            .gpus()
            .filter_map(|gpu| gpu.memory().ok().map(|(used, budget)| budget.saturating_sub(used)))
            .min()
            .unwrap_or(0);
        // Reserve 512 MiB headroom on every GPU for driver/runtime scratch and graph instantiations.
        let spare_vram = min_free.saturating_sub(512 << 20);
        let one_slot_vram = engine.one_slot_vram_bytes();
        let split_extra_vram = engine.fixed_split_extra_vram_bytes();
        let (planned_slots, planned_layout, planned_slot_rows) = plan_muse_parallel(
            settings.parallel,
            settings.context,
            is_resident,
            eng_settings.host_kv,
            spare_vram,
            one_slot_vram,
            split_extra_vram,
        );
        if planned_slots >= 2 {
            let base_pages = settings.context.div_ceil(super::paged_kv::MUSE_KV_PAGE_SIZE).max(1);
            let config_rows = if planned_layout == SlotLayout::SharedPaged {
                // Compute dynamic physical page pool size accounting for transition peak VRAM
                // (expanding past `base_pages` allocates the new `(base + extra)` pool BEFORE
                // freeing the superseded `base_pages` Full-KV buffers, P1-2).
                let swa_need = (planned_slots.saturating_sub(1) as u64).saturating_mul(split_extra_vram);
                let page_bytes = engine.paged_pool_page_bundle_bytes().max(1);
                let base_full_bytes = (base_pages as u64).saturating_mul(page_bytes);
                let transition_headroom = spare_vram.saturating_sub(swa_need.saturating_add(base_full_bytes));
                let extra_pages = (transition_headroom / page_bytes) as usize;
                base_pages.saturating_add(extra_pages).min(planned_slots.saturating_mul(base_pages))
            } else {
                planned_slot_rows
            };
            let cfg_res = match engine.configure_slots(planned_slots, planned_layout, config_rows) {
                Ok(()) => Ok(()),
                Err(first_err) if planned_layout == SlotLayout::SharedPaged && config_rows > base_pages => {
                    eprintln!(
                        "WARN Straydog Muse-Glimmer: expanded SharedPaged pool ({config_rows} pages) failed ({first_err}); retrying in-place with base {base_pages} pages"
                    );
                    engine.configure_slots(planned_slots, planned_layout, base_pages)
                }
                Err(err) => Err(err),
            };
            match cfg_res {
                Ok(()) => {
                    if let Some((tot_p, _, _, _)) = engine.paged_pool_stats() {
                        eprintln!(
                            "Straydog Muse-Glimmer: S4 parallel {} slots ({}, slot_ctx={}, pool_pages={} [{} tok])",
                            engine.total_slots(),
                            engine.slot_layout().as_str(),
                            engine.slot_context(),
                            tot_p,
                            tot_p * super::paged_kv::MUSE_KV_PAGE_SIZE,
                        );
                    } else {
                        eprintln!(
                            "Straydog Muse-Glimmer: S1 parallel {} slots ({}, slot_ctx={})",
                            engine.total_slots(),
                            engine.slot_layout().as_str(),
                            engine.slot_context(),
                        );
                    }
                }
                Err(err) => {
                    eprintln!(
                        "WARN Straydog Muse-Glimmer: falling back to Single S1 slot ({err})"
                    );
                }
            }
        }
    }
    let mode_label = match (parts > 1, is_resident, eng_settings.host_kv) {
        (true, true, false) => "tp-resident",
        (true, true, true) => "tp-resident-host-kv",
        (true, false, _) => "tp-host-spill",
        (false, true, false) => "single-resident",
        (false, true, true) => "single-resident-host-kv",
        (false, false, _) => "single-host-spill",
    };

    let slots = checkpoint_slots();
    let dflash_shape = engine.dflash_snapshot_shape();
    let ckpt_budget = checkpoint_budget(&hp, batch, settings.context, settings.host_memory_bytes, kv_q8, dflash_shape);
    let state_bytes = snapshot_bytes_at(&hp, batch, settings.context, kv_q8, dflash_shape);
    let card = served::card(&files.header)?;

    let mut placement = json!({
        "architecture": super::ARCHITECTURE,
        "mode": mode_label,
        "resident": is_resident,
        "partial": !is_resident,
        "host_kv": eng_settings.host_kv,
        "kv_q8": eng_settings.kv_q8,
        "host_ffn_layers": eng_settings.host_ffn_layers,
        "prefill_batch_size": batch,
        "devices": settings.devices,
        "context": settings.context,
        "batch": batch,
        "layers": hp.layers,
        "swa_layers": hp.swa_layers(),
        "full_layers": hp.full_layers(),
        "total_slots": engine.total_slots(),
        "slot_layout": engine.slot_layout().as_str(),
        "slot_context": engine.slot_context(),
    });
    if let Some((bs, max_drafts, df_id)) = dflash_info {
        placement["dflash2"] = json!({"block_size": bs, "max_drafts": max_drafts, "id": df_id});
    }
    if vision.is_some() {
        placement["vision"] = json!(true);
    }
    if !lora_info.is_empty() {
        placement["lora"] = json!(lora_info);
    }
    if expansion_cache_bytes > 0 {
        placement["expansion_cache_mib"] = json!(expansion_cache_bytes >> 20);
    }

    let placed = Placed {
        engines: Engines {
            engine,
            vision,
            hp: hp.clone(),
            batch,
            kv_q8,
            half_gemm: settings.half_gemm,
            checkpoints: CheckpointSlots::new(slots, ckpt_budget),
            captured_pos: None,
        },
        files,
        vocabulary: hp.vocabulary,
        layers: hp.layers,
        experts: 0,
        context: settings.context,
        batch,
        end: vec![EOS, EOT],
        turn_start: Some(START),
        root_end: muse_root_end(&files.header),
        card,
        placement,
        state_bytes,
        load_seconds: vec![
            ("open".into(), open_seconds),
            ("load".into(), load_seconds),
        ],
    };
    Ok(Session::new(placed))
}

/// Fast content fingerprint for local (unpinned) DFlash2 GGUFs: hashes file length plus up to
/// three 64 KiB windows (head, middle, tail) with SHA-256 so retrained weights of equal size
/// produce distinct checkpoint layout keys without adding startup I/O latency.
fn local_file_fingerprint(path: &Path) -> String {
    use sha2::Digest;
    use std::io::{Read, Seek, SeekFrom};
    let Ok(mut f) = std::fs::File::open(path) else {
        return "0".to_string();
    };
    let size = f.metadata().map(|m| m.len()).unwrap_or(0);
    let mut hasher = sha2::Sha256::new();
    hasher.update(size.to_le_bytes());
    let mut buf = vec![0u8; 64 << 10];
    let offsets = [0u64, size / 2, size.saturating_sub(buf.len() as u64)];
    for off in offsets {
        if f.seek(SeekFrom::Start(off)).is_ok() {
            if let Ok(n) = f.read(&mut buf) {
                hasher.update(&buf[..n]);
            }
        }
    }
    let hex: String = hasher.finalize().iter().map(|b| format!("{b:02x}")).collect();
    format!("{size}:{}", &hex[..16])
}

/// Token sequence that opens the first user message in Muse-Glimmer's chat template
/// (`<|start|>user<|message|>`), marking the end of the system/developer/tools prefix.
fn muse_root_end(header: &straydog_gguf::ModelHeader) -> Vec<u32> {
    let token_id = |text: &str| {
        header
            .metadata
            .get("tokenizer.ggml.tokens")
            .and_then(|tokens| tokens.array())
            .and_then(|tokens| tokens.iter().position(|token| token.text() == Some(text)))
            .map(|id| id as u32)
    };
    match (token_id("<|start|>"), token_id("user"), token_id("<|message|>")) {
        (Some(start), Some(user), Some(message)) => vec![start, user, message],
        _ => Vec::new(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_hp() -> Hparams {
        Hparams {
            vocabulary: 131_072,
            width: 3584,
            layers: 52,
            ffn: 19_968,
            heads: 32,
            kv_heads: 4,
            head_dim: 256,
            context_length: 262_144,
            sliding_window: 2048,
            rope_base: 1_000_000.0,
            rms_eps: 1e-6,
            post_norm_eps: 1e-6,
            logit_scale: 1.0,
            final_logit_softcap: 0.0,
            swa: (0..52).map(|l| (l + 1) % 4 != 0).collect(),
        }
    }

    #[test]
    fn scratch_bytes_scales_with_explicit_batch_on_small_vram() {
        let hp = sample_hp();
        // Default 1024 on 16 GiB keeps DEFAULT_SCRATCH_BYTES (64 MiB).
        assert_eq!(scratch_bytes_for(&hp, 1, 1024, 16 << 30, true), DEFAULT_SCRATCH_BYTES);
        // Explicit 2048 or 4096 on 16 GiB must hold staged FP16 input (`batch * ffn * 2`) + GEMM tiles.
        let s2048 = scratch_bytes_for(&hp, 1, 2048, 16 << 30, true);
        assert!(s2048 >= 2048u64 * hp.ffn as u64 * 2 + (16 << 20), "s2048={s2048}");
        let s4096 = scratch_bytes_for(&hp, 1, 4096, 16 << 30, true);
        assert!(s4096 >= 4096u64 * hp.ffn as u64 * 2 + (16 << 20), "s4096={s4096}");
        // FP32 GEMM scales input bytes to 4 B/elem.
        let s2048_f32 = scratch_bytes_for(&hp, 1, 2048, 16 << 30, false);
        assert!(s2048_f32 >= 2048u64 * hp.ffn as u64 * 4 + (16 << 20), "s2048_f32={s2048_f32}");
        // 32 GiB keeps full single-tile GEMM budget unchanged.
        let s32 = scratch_bytes_for(&hp, 2, 4096, 32 << 30, true);
        assert!(s32 >= 176 << 20);
    }

    #[test]
    fn muse_root_end_resolves_user_opening_sequence_from_vocab() {
        use std::collections::BTreeMap;
        use straydog_gguf::{Metadata, ModelHeader};

        let mut metadata = BTreeMap::new();
        metadata.insert(
            "tokenizer.ggml.tokens".into(),
            Metadata::Array(vec![
                Metadata::Text("<|bos|>".into()),
                Metadata::Text("user".into()),
                Metadata::Text("<|start|>".into()),
                Metadata::Text("<|message|>".into()),
            ]),
        );
        let header = ModelHeader {
            architecture: "muse-glimmer".into(),
            declared_context: None,
            alignment: 32,
            data_offset: 0,
            file_bytes: 0,
            shard_index: 0,
            shard_count: 1,
            tensors: Vec::new(),
            integer_arrays: BTreeMap::new(),
            metadata,
        };
        assert_eq!(muse_root_end(&header), vec![2, 1, 3]);

        // Missing token cleanly disables root checkpointing instead of guessing IDs.
        let empty = ModelHeader { metadata: BTreeMap::new(), ..header };
        assert!(muse_root_end(&empty).is_empty());
    }

    #[test]
    fn plan_muse_parallel_respects_auto_no_fixed_split_and_vram_budget() {
        let ctx = 262_144;
        let one_slot = 2u64 << 30;
        let split_extra = 256u64 << 20;

        // Single mode stays Single regardless of abundant VRAM.
        assert_eq!(
            plan_muse_parallel(ParallelMode::Single, ctx, true, false, 16 << 30, one_slot, split_extra),
            (1, SlotLayout::Single, ctx)
        );
        // Host-KV or host-FFN spill always stays Single.
        assert_eq!(
            plan_muse_parallel(ParallelMode::Auto, ctx, true, true, 16 << 30, one_slot, split_extra),
            (1, SlotLayout::Single, ctx)
        );
        assert_eq!(
            plan_muse_parallel(ParallelMode::Fixed(2), ctx, false, false, 16 << 30, one_slot, split_extra),
            (1, SlotLayout::Single, ctx)
        );
        // Auto selects H1 IndependentFull capped at MAX_AUTO_PARALLEL when full slot fits.
        assert_eq!(
            plan_muse_parallel(ParallelMode::Auto, ctx, true, false, 10 << 30, one_slot, split_extra),
            (MAX_AUTO_PARALLEL, SlotLayout::IndependentFull, ctx)
        );
        // Auto MUST NEVER choose FixedSplit when spare VRAM is below one full slot (e.g. after
        // vision resident + FP16 expansion cache leave 1 GiB spare).
        assert_eq!(
            plan_muse_parallel(ParallelMode::Auto, ctx, true, false, 1 << 30, one_slot, split_extra),
            (1, SlotLayout::Single, ctx)
        );
        // Explicit --parallel 2 chooses SharedPaged (preserving full context!) when H1 doesn't fit.
        assert_eq!(
            plan_muse_parallel(ParallelMode::Fixed(2), ctx, true, false, 1 << 30, one_slot, split_extra),
            (2, SlotLayout::SharedPaged, ctx)
        );
        // Explicit --parallel 4 with 65,536 context keeps all 4 slots at FULL 65,536 context via SharedPaged!
        assert_eq!(
            plan_muse_parallel(ParallelMode::Fixed(4), 65_536, true, false, 1 << 30, one_slot, split_extra),
            (4, SlotLayout::SharedPaged, 65_536)
        );
        // Explicit --parallel 2 with 32,768 context keeps FULL 32,768 context via SharedPaged!
        assert_eq!(
            plan_muse_parallel(ParallelMode::Fixed(2), 32_768, true, false, 1 << 30, one_slot, split_extra),
            (2, SlotLayout::SharedPaged, 32_768)
        );
        // Explicit --parallel 4 with 1M context preserves 1M per-slot context via SharedPaged!
        assert_eq!(
            plan_muse_parallel(ParallelMode::Fixed(4), 1_048_576, true, false, 1 << 30, 5 << 30, split_extra),
            (4, SlotLayout::SharedPaged, 1_048_576)
        );
        // Explicit --parallel 4 when IndependentFull only fits 3 prefers SharedPaged 4 to honor `--parallel 4`.
        assert_eq!(
            plan_muse_parallel(ParallelMode::Fixed(4), ctx, true, false, 4 << 30, one_slot, split_extra),
            (4, SlotLayout::SharedPaged, ctx)
        );
        // Expansion-cache parallel reserve is 0 for Single/Auto and reserves H1 when >= 4 GiB remains, else SharedPaged.
        assert_eq!(expansion_cache_parallel_reserve(ParallelMode::Single, ctx, true, false, 18 << 30, one_slot, split_extra), 0);
        assert_eq!(expansion_cache_parallel_reserve(ParallelMode::Auto, ctx, true, false, 18 << 30, one_slot, split_extra), 0);
        assert_eq!(
            expansion_cache_parallel_reserve(ParallelMode::Fixed(4), ctx, true, false, 18 << 30, one_slot, split_extra),
            3 * one_slot + (640 << 20)
        );
        assert_eq!(
            expansion_cache_parallel_reserve(ParallelMode::Fixed(4), ctx, true, false, 6 << 30, one_slot, split_extra),
            3 * split_extra + (640 << 20)
        );
        assert_eq!(
            expansion_cache_parallel_reserve(ParallelMode::Fixed(2), 32_768, true, false, 6 << 30, one_slot, split_extra),
            split_extra + (640 << 20)
        );
    }

    #[test]
    fn tap_cap_and_snapshot_bytes_account_for_dflash_window() {
        assert_eq!(super::super::dflash::tap_cap_for_batch(4096), 2048);
        assert_eq!(super::super::dflash::tap_cap_for_batch(1024), 1024);
        assert_eq!(super::super::dflash::tap_cap_for_batch(8), super::super::engine::MAX_VERIFY_ROWS);

        let hp = Hparams {
            layers: 4,
            width: 6656,
            ffn: 19968,
            heads: 32,
            kv_heads: 2,
            head_dim: 128,
            vocabulary: 202048,
            context_length: 262144,
            sliding_window: 2048,
            swa: vec![true, true, true, false],
            rope_base: 500000.0,
            rms_eps: 1e-5,
            post_norm_eps: 1e-8,
            logit_scale: 0.196,
            final_logit_softcap: 20.0,
        };
        let without_df = snapshot_bytes_at(&hp, 4096, 4096, true, None);
        let with_df = snapshot_bytes_at(&hp, 4096, 4096, true, Some((5, 2048, 8, 128)));
        // 5 layers * 2 (K,V) * 2048 rows * 8 kv_heads * 128 head_dim * 2 bytes = 41,943,040 B (40 MiB).
        assert_eq!(with_df - without_df, 5 * 2 * 2048 * 8 * 128 * 2);
        // Below window: scales linearly with pos.
        let with_df_short = snapshot_bytes_at(&hp, 4096, 512, true, Some((5, 2048, 8, 128)));
        let without_df_short = snapshot_bytes_at(&hp, 4096, 512, true, None);
        assert_eq!(with_df_short - without_df_short, 5 * 2 * 512 * 8 * 128 * 2);
    }
}
