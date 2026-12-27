//! Served NemoChonk placement, multi-GPU / single-GPU orchestration, and checkpoints.

use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use serde_json::json;

use super::engine::{
    expert_layout, fixed_vram_bytes, snapshot_bytes_at, BatchSlotInput, BatchSlotRead, Engine,
    Settings as EngineSettings, Snapshot, DEFAULT_SCRATCH_BYTES,
};
use super::mtp::{
    estimate_mtp_host_bytes, estimate_mtp_host_bytes_from_header, estimate_mtp_vram_bytes,
    estimate_mtp_vram_bytes_from_header, find_mtp_gguf, find_mtp_gguf_in, mtp_header_compatible,
};
use super::{FfnKind, Hparams, EOS, INST_OPEN};
use crate::arch::checkpoints::{checkpoint_gib_env, checkpoint_slots, CheckpointSlots};
pub use crate::arch::checkpoints::{CHECKPOINTS, CHECKPOINT_BYTES};
use crate::arch::served::{
    self, Draw, ParallelMode, Placed, Proposal, Session, Settings, SlotLayout,
    MAX_AUTO_PARALLEL, MIN_SPLIT_CTX, RESERVE,
};
use crate::bundle;
use crate::experts::{Contents, Counts, Reader};
use crate::gpu::{ledger, Backend};
use crate::group::SplitMode;
use crate::nemo_vision;
use crate::pinned::Pinned;

/// Served NemoChonk session.
pub type Model = Session<Engines>;

fn mtp_snapshot_bytes_at(hp: &Hparams, tokens: usize) -> u64 {
    tokens as u64 * (2 * hp.head_dim + hp.index_dim) as u64 * 2 + (hp.width as u64 * 4)
}

fn checkpoint_budget(hp: &Hparams, context: usize, has_mtp: bool, host_memory_bytes: u64) -> u64 {
    if let Some(bytes) = checkpoint_gib_env() {
        return bytes;
    }
    let full = snapshot_bytes_at(hp, 0..hp.layers.len(), context)
        + if has_mtp { mtp_snapshot_bytes_at(hp, context) } else { 0 };
    let cap = if host_memory_bytes > 0 {
        (host_memory_bytes / 4).max(512 << 20)
    } else {
        CHECKPOINT_BYTES
    };
    CHECKPOINT_BYTES.max(full).min(cap)
}

fn snapshots_bytes(snaps: &Vec<Snapshot>) -> u64 {
    snaps.iter().map(Snapshot::bytes).sum()
}

/// One (TP or single-GPU) or several (layer-split PP) NemoChonk engines.
pub struct Engines {
    engines: Vec<Engine<'static, Pinned>>,
    vision: Option<nemo_vision::Encoder>,
    hp: Hparams,
    devices_per_expert: usize,
    half_gemm: bool,
    e2_warm_failed: bool,
    checkpoints: CheckpointSlots<Vec<Snapshot>>,
}

impl Engines {
    /// Test hook: force the next `count` E2 batch passes to trigger a PartLink void pass.
    pub fn void_next_passes(&mut self, count: usize) {
        if let Some(eng) = self.engines.first_mut() {
            eng.void_next_passes(count);
        }
    }

    /// Test hook: force the next cached E2 graph replay to simulate a partial replay miss.
    pub fn inject_e2_graph_miss_once(&mut self) {
        if let Some(eng) = self.engines.first_mut() {
            eng.inject_e2_graph_miss_once();
        }
    }
}

impl served::Engines for Engines {
    fn forward(&mut self, tokens: &[u32]) -> Result<Vec<f32>, String> {
        if self.engines.len() == 1 {
            return self.engines[0].forward(tokens);
        }
        let n = tokens.len();
        let mut streams: Option<Vec<f32>> = None;
        let last_idx = self.engines.len() - 1;
        for (i, engine) in self.engines.iter_mut().enumerate() {
            let res = engine.pass(tokens, streams.as_deref())?;
            if i == last_idx {
                return res.ok_or_else(|| "last NemoChonk engine produced no logits".into());
            }
            streams = Some(engine.read_streams(n)?);
        }
        Err("no NemoChonk engines placed".into())
    }

    fn forward_top(&mut self, tokens: &[u32], top_k: usize) -> Result<Option<Vec<(f32, u32)>>, String> {
        if self.engines.len() != 1 || top_k == 0 || top_k > 64 {
            return Ok(None);
        }
        self.engines[0].forward_top(tokens, top_k).map(Some)
    }

    fn forward_top_p(
        &mut self,
        tokens: &[u32],
        top_k: usize,
        temperature: f64,
    ) -> Result<Option<(Vec<(f32, u32)>, f64)>, String> {
        if self.engines.len() != 1 || top_k == 0 || top_k > 64 || !(temperature.is_finite() && temperature > 0.0) {
            return Ok(None);
        }
        self.engines[0].forward_top_p(tokens, top_k, temperature).map(Some)
    }

    fn last_verify_logits(&mut self) -> Result<Vec<f32>, String> {
        let last = self
            .engines
            .last_mut()
            .ok_or_else(|| "no NemoChonk engines placed".to_string())?;
        last.last_verify_logits()
    }

    fn reset(&mut self) {
        for engine in &mut self.engines {
            engine.reset();
        }
    }

    fn total_slots(&self) -> usize {
        if self.engines.len() == 1 {
            self.engines[0].total_slots()
        } else {
            1
        }
    }

    fn slot_layout(&self) -> SlotLayout {
        if self.engines.len() == 1 {
            self.engines[0].slot_layout()
        } else {
            SlotLayout::Single
        }
    }

    fn slot_context(&self) -> usize {
        if self.engines.len() == 1 {
            self.engines[0].slot_context()
        } else {
            0
        }
    }

    fn select_slot(&mut self, slot: usize) -> Result<(), String> {
        if self.engines.len() == 1 {
            self.engines[0].select_slot(slot)
        } else {
            Ok(())
        }
    }

    fn reset_slot(&mut self, slot: usize) {
        if self.engines.len() == 1 {
            self.engines[0].reset_slot(slot);
        } else if slot == 0 {
            self.reset();
        }
    }

    fn release_slot(&mut self, slot: usize) -> Result<(), String> {
        self.reset_slot(slot);
        Ok(())
    }

    fn set_combined_single(&mut self, combined: bool) -> Result<(), String> {
        if self.engines.len() == 1 {
            self.engines[0].set_combined_single(combined)
        } else {
            Ok(())
        }
    }

    fn supports_batch_decode(&self) -> bool {
        self.batch_max_total_rows() >= 2
    }

    fn batch_max_total_rows(&self) -> usize {
        if self.engines.len() == 1 && !self.e2_warm_failed {
            self.engines[0].e2_max_total_rows()
        } else {
            0
        }
    }

    fn forward_batch(
        &mut self,
        inputs: &[served::BatchForwardSlot<'_>],
    ) -> Result<Vec<served::BatchForwardOutput>, String> {
        if self.engines.len() != 1 {
            return Err("layer-split NemoChonk does not support E2 batched decode".into());
        }
        let mapped: Vec<BatchSlotInput<'_>> = inputs
            .iter()
            .map(|inp| BatchSlotInput {
                slot: inp.slot,
                tokens: inp.tokens,
                top_k: inp.top_k,
            })
            .collect();
        let outs = self.engines[0].forward_batch(&mapped)?;
        Ok(outs
            .into_iter()
            .map(|o| served::BatchForwardOutput {
                slot: o.slot,
                row_off: o.row_off,
                rows: o.rows,
                pos0: o.pos0,
                read: match o.read {
                    BatchSlotRead::TopK { rows, totals } => served::BatchReadPayload::TopK { rows, totals },
                    BatchSlotRead::FullLogits(v) => served::BatchReadPayload::FullLogits(v),
                },
            })
            .collect())
    }

    fn read_batch_logits_slice(&mut self, row_off: usize, rows: usize) -> Result<Vec<f32>, String> {
        if self.engines.len() != 1 {
            return Err("layer-split NemoChonk does not support E2 batched decode".into());
        }
        self.engines[0].read_batch_logits_slice(row_off, rows)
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
        if self.engines.len() != 1 {
            return Err("layer-split NemoChonk does not support E2 batched decode".into());
        }
        self.engines[0].commit_batch_slot(slot, row_off, rows_fed, pos0, path, accepted_tokens)
    }

    fn sync_batch_slot(&mut self) {
        if self.engines.len() == 1 {
            self.engines[0].sync_batch_slot();
        }
    }

    fn warm_all_slots(&mut self, prompt: &[u32]) -> Result<(), String> {
        if self.engines.len() != 1
            || !self.supports_batch_decode()
            || self.engines[0].total_slots() < 2
            || prompt.is_empty()
        {
            return Ok(());
        }
        let has_mtp = self.engines[0].has_mtp();
        let e2_res: Result<(), String> = (|| {
            if has_mtp {
                // MTP-attached E2 requires prefilled slots (pos0 >= 1).
                self.engines[0].select_slot(0)?;
                let _ = self.engines[0].forward(&prompt[..1])?;
                self.engines[0].select_slot(1)?;
                let _ = self.engines[0].forward(&prompt[..1])?;
            }
            let batch_probe = [
                BatchSlotInput { slot: 0, tokens: &prompt[..1], top_k: Some((1, None)) },
                BatchSlotInput { slot: 1, tokens: &prompt[..1], top_k: Some((1, None)) },
            ];
            let _ = self.engines[0].forward_batch(&batch_probe)?;
            Ok(())
        })();
        // Always reset both warmed slots and restore active_slot = 0 even on error so Session and Engine stay aligned.
        self.engines[0].reset_slot(1);
        self.engines[0].reset_slot(0);
        let _ = self.engines[0].select_slot(0);
        if let Err(err) = e2_res {
            self.e2_warm_failed = true;
            eprintln!("WARN Straydog NemoChonk: disabling E2 batch decode after warmup failure ({err})");
        }
        Ok(())
    }

    fn verify_rows(&self) -> usize {
        if self.engines.len() == 1 {
            self.engines[0].verify_rows()
        } else {
            1
        }
    }

    fn take_draft_stats(&mut self) -> Option<(usize, Vec<usize>, f64)> {
        if self.engines.len() == 1 {
            self.engines[0].take_draft_stats()
        } else {
            None
        }
    }

    fn draft(&mut self, anchor: u32, max: usize, draw: Option<Draw>) -> Result<Option<Proposal>, String> {
        if self.engines.len() == 1 {
            self.engines[0].draft(anchor, max, draw)
        } else {
            Ok(None)
        }
    }

    fn drawn_row(&mut self, slot: usize, into: &mut Vec<f32>) -> Result<(), String> {
        if self.engines.len() == 1 {
            self.engines[0].drawn_row(slot, into)
        } else {
            Err("layer-split NemoChonk has no MTP drafter".into())
        }
    }

    fn verify_top(&mut self, tokens: &[u32], top_k: usize) -> Result<Option<Vec<Vec<(f32, u32)>>>, String> {
        if self.engines.len() != 1 || top_k == 0 || top_k > 64 {
            return Ok(None);
        }
        self.engines[0].forward_verify_top(tokens, top_k).map(Some)
    }

    fn verify_top_p(
        &mut self,
        tokens: &[u32],
        top_k: usize,
        temperature: f64,
    ) -> Result<Option<(Vec<Vec<(f32, u32)>>, Vec<f64>)>, String> {
        if self.engines.len() != 1 || top_k == 0 || top_k > 64 || !(temperature.is_finite() && temperature > 0.0) {
            return Ok(None);
        }
        self.engines[0].forward_verify_top_z(tokens, top_k, temperature).map(Some)
    }

    fn drafter_name(&self) -> &'static str {
        "MTP"
    }

    fn verify(&mut self, tokens: &[u32]) -> Result<Vec<f32>, String> {
        if self.engines.len() != 1 {
            return Err("layer-split NemoChonk cannot verify speculative drafts".into());
        }
        self.engines[0].forward_verify_flat(tokens)
    }

    fn rewind(&mut self, keep: usize) -> Result<(), String> {
        if self.engines.len() != 1 {
            return Err("layer-split NemoChonk cannot rewind speculative drafts".into());
        }
        self.engines[0].rewind_verify(keep)
    }

    fn counts(&self) -> (u64, u64, u64) {
        self.engines
            .iter()
            .map(Engine::counts)
            .fold((0, 0, 0), |a, b| (a.0 + b.0, a.1 + b.1, a.2 + b.2))
    }

    fn store_counts(&self) -> Option<Counts> {
        self.engines.iter().filter_map(Engine::store_counts).reduce(|a, b| a + b)
    }

    fn shown_uses(&self) -> Vec<(usize, usize, u32)> {
        self.engines.iter().flat_map(Engine::expert_uses).collect()
    }

    fn host_held(&self) -> Vec<(&'static str, u64)> {
        vec![(ledger::EXPERTS, self.engines.iter().map(Engine::expert_host_bytes).sum())]
    }

    fn contents(&self) -> Contents {
        let mut vram = Vec::new();
        let mut host = Vec::new();
        for engine in &self.engines {
            let (v, h) = engine.contents();
            vram.extend(v);
            host.extend(h);
        }
        (vram, host)
    }

    fn warm(&mut self, vram: &[(usize, usize)], host: &[(usize, usize)]) -> Result<(usize, usize, usize), String> {
        if self.engines.len() == 1 {
            return self.engines[0].warm(vram, host);
        }
        let mut inflight = 0usize;
        for engine in &mut self.engines {
            let (f, _, _) = engine.warm(vram, host)?;
            inflight += f;
        }
        Ok((inflight, vram.len(), host.len()))
    }

    fn poll(&mut self) -> Result<usize, String> {
        let mut inflight = 0usize;
        for engine in &mut self.engines {
            inflight += engine.poll()?;
        }
        Ok(inflight)
    }

    fn devices_per_expert(&self) -> usize {
        self.devices_per_expert
    }

    fn gpus(&self) -> Vec<&Backend> {
        self.engines.iter().flat_map(Engine::gpus).collect()
    }

    fn check_device_health(&mut self) -> Result<(), String> {
        self.engines.iter_mut().try_for_each(Engine::check_device_health)
    }

    fn settle(&mut self) -> Result<(), String> {
        for engine in &mut self.engines {
            engine.settle()?;
        }
        Ok(())
    }

    fn make_room(&mut self) -> Result<bool, String> {
        let mut ready = true;
        for engine in &mut self.engines {
            ready &= engine.make_room()?;
        }
        Ok(ready)
    }

    fn is_ram_pressured(&self) -> bool {
        self.checkpoints.in_ram_pressure()
    }

    fn tend_memory(&mut self) -> Result<(), String> {
        let avail = crate::host::effective_available_bytes();
        let _ = self.checkpoints.evict_under_ram_pressure(avail, snapshots_bytes);
        for engine in &mut self.engines {
            engine.tend_memory()?;
        }
        Ok(())
    }

    fn vision(&self) -> bool {
        self.vision.is_some()
    }

    fn encode_vision(&mut self, images: &[served::VisionInput<'_>]) -> Result<Vec<Vec<f32>>, String> {
        let encoder = self
            .vision
            .as_ref()
            .ok_or("NemoChonk vision encoder (mmproj) is not loaded")?;
        let prepared: Vec<&nemo_vision::Prepared> = images
            .iter()
            .map(|img| match img {
                served::VisionInput::Nemo(p) => Ok(*p),
                _ => Err("NemoChonk vision encoder received incompatible image input".into()),
            })
            .collect::<Result<_, String>>()?;
        let (gpu, scratch) = self.engines[0].gpu0_and_vision_scratch();
        encoder.encode_all_on(gpu, scratch, &prepared, self.half_gemm)
    }

    fn prefix_layout(&self, placement: &serde_json::Value) -> String {
        format!(
            "nemochonk checkpoint 2 mode {} devices {} mtp {}",
            placement["mode"], placement["devices"], placement["mtp"]["drafts"]
        )
    }

    fn set_images(&mut self, spans: Vec<(usize, Arc<Vec<f32>>)>) {
        if let Some(first) = self.engines.first_mut() {
            first.set_images(spans);
        }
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
        let base = snapshot_bytes_at(&self.hp, 0..self.hp.layers.len(), tokens);
        let mtp = if self.engines.first().is_some_and(Engine::has_mtp) {
            mtp_snapshot_bytes_at(&self.hp, tokens)
        } else {
            0
        };
        base + mtp
    }

    fn checkpoint_bytes(&self, slot: usize) -> u64 {
        self.checkpoints.bytes_at(slot, snapshots_bytes)
    }

    fn checkpoint(&mut self, slot: usize, save: bool) -> Result<(), String> {
        if slot >= self.checkpoints.len() {
            return Err("no such Straydog checkpoint".into());
        }
        if !save {
            let snaps = self.checkpoints.get(slot).ok_or("the Straydog checkpoint was given up")?;
            for (engine, snap) in self.engines.iter_mut().zip(snaps) {
                engine.restore(snap)?;
            }
            return Ok(());
        }
        let prev_slot = self.checkpoints.take(slot);
        let pos = self.engines[0].position();
        let required = self.state_bytes(pos);
        let Some(given_up) = self.checkpoints.plan_evictions(slot, required, snapshots_bytes) else {
            return Ok(());
        };
        let mut snaps = Vec::with_capacity(self.engines.len());
        for (ei, engine) in self.engines.iter_mut().enumerate() {
            let lin = engine.lineage();
            let hist = engine.history();
            let base = self
                .checkpoints
                .iter()
                .chain(prev_slot.iter())
                .filter_map(|v| v.get(ei))
                .filter(|s| s.lineage() == lin && s.position() <= pos && hist.starts_with(s.history()))
                .max_by_key(|s| s.position());
            snaps.push(engine.snapshot_with_base(base)?);
        }
        drop(prev_slot);
        self.checkpoints.evict(&given_up);
        self.checkpoints.insert(slot, snaps);
        Ok(())
    }

    fn export_checkpoint(&mut self, slot: usize) -> Result<Vec<u8>, String> {
        let snaps = self.checkpoints.get(slot).ok_or("the Straydog checkpoint was given up")?;
        let mut out = (snaps.len() as u64).to_le_bytes().to_vec();
        for snap in snaps {
            let bytes = snap.to_bytes()?;
            out.extend_from_slice(&(bytes.len() as u64).to_le_bytes());
            out.extend_from_slice(&bytes);
        }
        Ok(out)
    }

    fn import_checkpoint(&mut self, slot: usize, bytes: &[u8], tokens: &[u32]) -> Result<usize, String> {
        if slot >= self.checkpoints.len() {
            return Err("no such Straydog checkpoint".into());
        }
        let cut = || "a kept conversation cut short".to_string();
        let count = u64::from_le_bytes(bytes.get(..8).ok_or_else(cut)?.try_into().unwrap()) as usize;
        if count != self.engines.len() {
            return Err(format!("a kept conversation of {count} engines, against {}", self.engines.len()));
        }
        let mut at = 8usize;
        let mut snaps = Vec::with_capacity(count);
        for _ in 0..count {
            let len = u64::from_le_bytes(bytes.get(at..at + 8).ok_or_else(cut)?.try_into().unwrap()) as usize;
            let end = (at + 8).checked_add(len).ok_or_else(cut)?;
            let snap = Snapshot::from_bytes(bytes.get(at + 8..end).ok_or_else(cut)?)?;
            snaps.push(snap);
            at = end;
        }
        if at != bytes.len() {
            return Err("a kept conversation with trailing bytes".into());
        }
        let pos = snaps[0].position();
        if snaps.iter().any(|s| s.position() != pos || s.history() != tokens) {
            return Err("a kept conversation whose state does not match its tokens".into());
        }
        let required = snapshots_bytes(&snaps);
        let given_up = self.checkpoints.plan_evictions(slot, required, snapshots_bytes)
            .ok_or("a kept conversation larger than the checkpoints' budget")?;
        self.checkpoints.take(slot);
        self.checkpoints.evict(&given_up);
        self.checkpoints.insert(slot, snaps);
        Ok(pos)
    }
}

/// Pure NemoChonk S1 slot planner (Design §3.2 & §3.3 (B)):
/// - Restricted to full-expert-resident single-engine placements (`single_engine && is_resident && !uses_host_kv`).
///   Streaming, layer-split, and host-KV placements ALWAYS stay `Single`.
/// - `Auto` ONLY permits Tier H1 (`IndependentFull`) up to `MAX_AUTO_PARALLEL` and NEVER selects `FixedSplit`.
/// - Explicit `--parallel N` prefers H1 (`IndependentFull`), falling back to `FixedSplit` only when
///   H1 does not fit, `slot_rows >= MIN_SPLIT_CTX`, and GDP/backup/MTP/Graph headroom fits in `spare_vram`.
pub(crate) fn plan_nemo_parallel(
    mode: ParallelMode,
    context: usize,
    single_engine: bool,
    is_resident: bool,
    uses_host_kv: bool,
    spare_vram: u64,
    one_slot_vram: u64,
    split_extra_vram: u64,
) -> (usize, SlotLayout, usize) {
    if !single_engine || !is_resident || uses_host_kv {
        return (1, SlotLayout::Single, context);
    }
    let cap = match mode {
        ParallelMode::Single => return (1, SlotLayout::Single, context),
        ParallelMode::Auto => MAX_AUTO_PARALLEL,
        ParallelMode::Fixed(n) if n <= 1 => return (1, SlotLayout::Single, context),
        ParallelMode::Fixed(n) => n,
    };
    if one_slot_vram > 0 && spare_vram >= one_slot_vram {
        let extra = (spare_vram / one_slot_vram) as usize;
        let n = 1usize.saturating_add(extra).min(cap);
        if n >= 2 {
            return (n, SlotLayout::IndependentFull, context);
        }
    }
    // `Auto` MUST NEVER choose `FixedSplit` (Design §3.2 P0-1).
    if matches!(mode, ParallelMode::Auto) {
        return (1, SlotLayout::Single, context);
    }
    let max_by_ctx = context / MIN_SPLIT_CTX;
    let max_by_vram = if split_extra_vram > 0 {
        1usize.saturating_add((spare_vram / split_extra_vram) as usize)
    } else {
        cap
    };
    let n = cap.min(max_by_ctx).min(max_by_vram);
    if n >= 2 {
        let slot_rows = (context / n) & !31;
        if slot_rows >= MIN_SPLIT_CTX {
            return (n, SlotLayout::FixedSplit, slot_rows);
        }
    }
    (1, SlotLayout::Single, context)
}

fn pick_batch(settings: &Settings, min_budget: u64, context: usize) -> usize {
    let default_for_vram = if min_budget >= (28 << 30) {
        3072
    } else if min_budget >= (24 << 30) {
        1024
    } else if min_budget >= (12 << 30) {
        512
    } else {
        256
    };
    let cap = context.clamp(16, 4096);
    if settings.batch > 0 {
        settings.batch.clamp(16, cap)
    } else {
        default_for_vram.min(cap)
    }
}

fn scratch_bytes_for(hp: &Hparams, parts: usize, batch: usize, half_gemm: bool) -> u64 {
    let p = parts.max(1);
    let mut max_cols = hp
        .width
        .max(hp.ssm_inner_size / p)
        .max((hp.heads / p) * hp.head_dim);
    for l in &hp.layers {
        match l.ffn {
            FfnKind::Dense { ff } => max_cols = max_cols.max(ff / p),
            FfnKind::Moe { expert_ff } => max_cols = max_cols.max(expert_ff / p),
            FfnKind::None => {}
        }
    }
    let elem_bytes = if half_gemm { 2u64 } else { 4u64 };
    let in_bytes = batch as u64 * max_cols as u64 * elem_bytes;
    let min_need = in_bytes.saturating_add(16 << 20);
    let aligned = (min_need + (16 << 20) - 1) & !((16u64 << 20) - 1);
    aligned.max(DEFAULT_SCRATCH_BYTES)
}

/// Open the NemoChonk GGUF shards in `root` and place the model across the selected GPUs.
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
            "Straydog context {} must be between 1 and {} tokens for NemoChonk",
            settings.context, hp.context_length
        ));
    }
    if settings.devices.is_empty() || settings.devices.len() != settings.vram_bytes.len() {
        return Err("NemoChonk placement requires matching devices and VRAM budgets".into());
    }

    let min_vram = settings.vram_bytes.iter().copied().min().unwrap_or(0);
    let requested_batch = pick_batch(settings, min_vram, settings.context);
    let mut batch = requested_batch;
    let layers = hp.layers.len();
    let parts = settings.devices.len();

    // Check if full-VRAM resident TP across all selected devices fits!
    let tp_divisible = hp.ssm_groups % parts == 0
        && hp.heads % parts == 0
        && hp.layers.iter().all(|l| match l.ffn {
            FfnKind::Dense { ff } => ff % parts == 0 && (ff / parts) % 32 == 0,
            FfnKind::Moe { expert_ff } => expert_ff % parts == 0 && (expert_ff / parts) % 32 == 0,
            FfnKind::None => true,
        });

    let mut probe_settings = EngineSettings {
        context: settings.context,
        batch,
        layers: 0..layers,
        resident_experts: true,
        expert_slots: 0,
        host_expert_bytes: 0,
        host_kv: false,
        scratch_bytes: scratch_bytes_for(&hp, parts, batch, settings.half_gemm),
        half_gemm: settings.half_gemm,
        mtp_reserve_bytes: 0,
    };

    // Discover companion MTP drafter beside the model unless --no-drafts is set.
    // Explicit `--model-draft` opens that path; pinned bundles open only the pinned MTP file via
    // `Pinned::open`; unpinned local bundles fall back to header discovery.
    enum MtpOpened {
        Pinned { pinned: Pinned, name: String },
        Local(std::path::PathBuf),
    }
    let draft_override = (settings.draft_max > 0).then_some(settings.draft_max);
    let mtp_opened = if !settings.drafts {
        None
    } else if let Some(explicit) = settings.drafter.as_deref() {
        let found = find_mtp_gguf_in(explicit, Some(hp.width)).ok_or_else(|| {
            format!("no compatible NemoChonk MTP GGUF found at {}", explicit.display())
        })?;
        Some(MtpOpened::Local(found))
    } else if !id.is_local() {
        match bundle::mtp_gguf_in(root, id)? {
            Some((source, path)) => {
                let dir = path.parent().ok_or("NemoChonk MTP drafter has no directory")?;
                let pinned = Pinned::open(dir, data_dir, &source.pins())
                    .map_err(|e| format!("NemoChonk MTP drafter: {e}"))?;
                if !mtp_header_compatible(&pinned.header, &hp) {
                    return Err(format!("NemoChonk MTP drafter {} does not match trunk dimensions", source.asset.name));
                }
                Some(MtpOpened::Pinned { pinned, name: source.asset.name })
            }
            None => None,
        }
    } else {
        find_mtp_gguf(root, &hp).map(MtpOpened::Local)
    };
    let estimate_mtp = |b: usize, n_parts: usize, host_kv: bool, host_exp: bool| -> u64 {
        match &mtp_opened {
            Some(MtpOpened::Pinned { pinned, .. }) => {
                estimate_mtp_vram_bytes_from_header(&pinned.header, &hp, settings.context, b, n_parts, host_kv, host_exp, draft_override).unwrap_or(0)
            }
            Some(MtpOpened::Local(p)) => {
                estimate_mtp_vram_bytes(p, &hp, settings.context, b, n_parts, host_kv, host_exp, draft_override).unwrap_or(0)
            }
            None => 0,
        }
    };
    let estimate_mtp_host = |host_kv: bool, host_exp: bool| -> u64 {
        match &mtp_opened {
            Some(MtpOpened::Pinned { pinned, .. }) => {
                estimate_mtp_host_bytes_from_header(&pinned.header, &hp, settings.context, host_kv, host_exp).unwrap_or(0)
            }
            Some(MtpOpened::Local(p)) => {
                estimate_mtp_host_bytes(p, &hp, settings.context, host_kv, host_exp).unwrap_or(0)
            }
            None => 0,
        }
    };

    // `(trunk_host_kv, attach_mtp, mtp_host_kv, mtp_host_experts)` for TP-resident mode.
    // Never spill the trunk's K/V cache to host memory solely to attach MTP.
    // Keep MTP's 512 routed experts in VRAM (which also enables MTP draft graph capture!) even if
    // layer 40's single K/V cache needs pinned host memory before ever falling back to host experts.
    let (tp_resident_plan, slot_bytes_single) = {
        let (lay1, _) = expert_layout(&hp, &files, 0..layers, 0, 1, false)?;
        let sb1 = lay1.slot_bytes().max(1);
        let plan = if tp_divisible {
            let (lay_tp, _) = expert_layout(&hp, &files, 0..layers, 0, parts, true)?;
            let res_exp_bytes = lay_tp.slot_bytes() * (hp.moe_layers() * hp.experts) as u64;
            // All TP-resident allocations are static (zero dynamic expert slot growth), so 512 MiB
            // on top of the driver headroom already subtracted from `vram_bytes` is ample for MTP fit.
            const TP_RESIDENT_RESERVE: u64 = 512 << 20;
            let try_fit = |b: usize, kv_in_vram: bool, extra: u64, reserve: u64| -> bool {
                let mut ps = probe_settings.clone();
                ps.batch = b;
                ps.scratch_bytes = scratch_bytes_for(&hp, parts, b, settings.half_gemm);
                let fixed = fixed_vram_bytes(&hp, &files, &ps, parts, kv_in_vram);
                settings
                    .vram_bytes
                    .iter()
                    .all(|&v| v.saturating_sub(reserve) >= fixed.saturating_add(res_exp_bytes).saturating_add(extra))
            };
            let mtp_extra = |b: usize, host_kv: bool, host_exp: bool| -> u64 {
                estimate_mtp(b, parts, host_kv, host_exp)
            };
            let mut candidates = vec![batch];
            if batch > 1024 {
                for smaller in [2048usize, 1024] {
                    if batch > smaller {
                        candidates.push(smaller);
                    }
                }
            }
            let mut picked = None;
            // Priority 1: Trunk VRAM KV + MTP VRAM KV + MTP VRAM experts
            if mtp_opened.is_some() {
                for &b in &candidates {
                    if try_fit(b, true, mtp_extra(b, false, false), TP_RESIDENT_RESERVE) {
                        batch = b;
                        picked = Some((false, true, false, false));
                        break;
                    }
                }
            }
            // Priority 2: Trunk VRAM KV + MTP host KV + MTP VRAM experts (preserves MTP draft graphs!)
            if picked.is_none() && mtp_opened.is_some() {
                for &b in &candidates {
                    if try_fit(b, true, mtp_extra(b, true, false), TP_RESIDENT_RESERVE) {
                        batch = b;
                        picked = Some((false, true, true, false));
                        break;
                    }
                }
            }
            // Priority 3: Trunk VRAM KV + MTP host KV + MTP host experts
            if picked.is_none() && mtp_opened.is_some() {
                for &b in &candidates {
                    if try_fit(b, true, mtp_extra(b, true, true), RESERVE) {
                        batch = b;
                        picked = Some((false, true, true, true));
                        break;
                    }
                }
            }
            // Priority 4: Trunk VRAM KV without MTP
            if picked.is_none() {
                for &b in &candidates {
                    if try_fit(b, true, 0, RESERVE) {
                        batch = b;
                        picked = Some((false, false, false, false));
                        break;
                    }
                }
            }
            // Priority 5: Trunk Host KV + MTP (VRAM experts -> host experts -> none)
            if picked.is_none() && mtp_opened.is_some() {
                for &b in &candidates {
                    if try_fit(b, false, mtp_extra(b, true, false), TP_RESIDENT_RESERVE) {
                        batch = b;
                        picked = Some((true, true, true, false));
                        break;
                    }
                }
            }
            if picked.is_none() && mtp_opened.is_some() {
                for &b in &candidates {
                    if try_fit(b, false, mtp_extra(b, true, true), RESERVE) {
                        batch = b;
                        picked = Some((true, true, true, true));
                        break;
                    }
                }
            }
            if picked.is_none() {
                for &b in &candidates {
                    if try_fit(b, false, 0, RESERVE) {
                        batch = b;
                        picked = Some((true, false, false, false));
                        break;
                    }
                }
            }
            picked
        } else {
            None
        };
        (plan, sb1)
    };
    probe_settings.batch = batch;
    probe_settings.scratch_bytes = scratch_bytes_for(&hp, parts, batch, settings.half_gemm);
    if settings.batch > 0 && batch != requested_batch {
        eprintln!(
            "WARN Straydog NemoChonk: clamped requested --batch-size {requested_batch} to {batch} to fit resident VRAM"
        );
    }

    let files: &'static Pinned = Box::leak(Box::new(files));
    let reader = Arc::new(Reader::new(8));
    let load_started = Instant::now();

    let (mut engines, devices_per_expert, mode_label, is_resident, uses_host_kv, want_mtp) =
        if let Some((host_kv, use_mtp, mtp_host_kv, mtp_host_exp)) = tp_resident_plan
            .filter(|_| parts == 1 || settings.split_mode == SplitMode::Experts)
        {
            let devs: Vec<(usize, u64)> = settings
                .devices
                .iter()
                .zip(&settings.vram_bytes)
                .map(|(&d, &b)| (d, b))
                .collect();
            let mut res_settings = probe_settings;
            res_settings.host_kv = host_kv;
            let eng = Engine::new(hp.clone(), files, &devs, res_settings, reader, progress)?;
            let label = match (parts > 1, host_kv) {
                (true, false) => "tp-resident",
                (true, true) => "tp-resident-host-kv",
                (false, false) => "single-resident",
                (false, true) => "single-resident-host-kv",
            };
            (vec![eng], parts, label, true, host_kv, use_mtp.then_some((mtp_host_kv, mtp_host_exp)))
        } else if parts == 1 {
            let raw_budget = settings.vram_bytes[0];
            let usable = raw_budget.saturating_sub(RESERVE);
            let min_slots_bytes = slot_bytes_single * 64;
            // If an explicit large `--batch-size` leaves too little room for expert slots, step down.
            let mut single_probe = probe_settings.clone();
            single_probe.scratch_bytes = scratch_bytes_for(&hp, 1, single_probe.batch, settings.half_gemm);
            let mut fixed_host_kv = fixed_vram_bytes(&hp, files, &single_probe, 1, false);
            if fixed_host_kv.saturating_add(min_slots_bytes) > usable {
                for smaller in [2048usize, 1024, 512, 256] {
                    if single_probe.batch <= smaller {
                        continue;
                    }
                    single_probe.batch = smaller;
                    single_probe.scratch_bytes = scratch_bytes_for(&hp, 1, smaller, settings.half_gemm);
                    fixed_host_kv = fixed_vram_bytes(&hp, files, &single_probe, 1, false);
                    if fixed_host_kv.saturating_add(min_slots_bytes) <= usable {
                        break;
                    }
                }
                batch = single_probe.batch;
                if settings.batch > 0 && batch != requested_batch {
                    eprintln!(
                        "WARN Straydog NemoChonk: clamped requested --batch-size {requested_batch} to {batch} to fit streaming VRAM"
                    );
                }
            }
            let mtp_single_reserve = estimate_mtp(batch, 1, true, true);
            let fixed_vram_kv = fixed_vram_bytes(&hp, files, &single_probe, 1, true);
            let host_kv = fixed_vram_kv.saturating_add(min_slots_bytes).saturating_add(mtp_single_reserve) > usable;
            let fixed = if host_kv { fixed_host_kv } else { fixed_vram_kv };
            let can_mtp_single = mtp_opened.is_some()
                && fixed.saturating_add(min_slots_bytes).saturating_add(mtp_single_reserve) <= usable;
            let free_for_experts = usable
                .saturating_sub(fixed)
                .saturating_sub(if can_mtp_single { mtp_single_reserve } else { 0 });
            let expert_slots = (free_for_experts / slot_bytes_single) as usize;
            let total_experts = hp.moe_layers() * hp.experts;
            let beyond_vram = total_experts.saturating_sub(expert_slots) as u64 * slot_bytes_single;
            let host_kv_bytes = if host_kv {
                hp.kv_bytes_per_token() * settings.context as u64
            } else {
                0
            };
            let mtp_host_ram = if can_mtp_single { estimate_mtp_host(true, true) } else { 0 };
            let host_expert_bytes = served::host_tier(settings, beyond_vram)
                .saturating_sub(host_kv_bytes)
                .saturating_sub(mtp_host_ram);
            let eng_settings = EngineSettings {
                context: settings.context,
                batch,
                layers: 0..layers,
                resident_experts: false,
                expert_slots: 0, // let Engine::new fill exact remaining VRAM after dense weights + work
                host_expert_bytes,
                host_kv,
                scratch_bytes: single_probe.scratch_bytes,
                half_gemm: settings.half_gemm,
                mtp_reserve_bytes: if can_mtp_single { mtp_single_reserve } else { 0 },
            };
            let eng = Engine::new(hp.clone(), files, &[(settings.devices[0], raw_budget)], eng_settings, reader, progress)?;
            (vec![eng], 1, if host_kv { "single-streaming-host-kv" } else { "single-streaming" }, false, host_kv, can_mtp_single.then_some((true, true)))
        } else {
        // Multi-GPU layer split (when experts exceed VRAM or SplitMode::Layer is requested).
        let cuts: Vec<usize> = (1..layers).collect();
        let load = |range: std::ops::Range<usize>| {
            let mut weight = 0u64;
            for l in range {
                weight += match hp.layers[l].ffn {
                    FfnKind::Moe { .. } => 10,
                    FfnKind::Dense { .. } => 2,
                    FfnKind::None => 1,
                };
            }
            weight.max(1)
        };
        let ranges = served::split_layers(layers, &cuts, &load, &settings.vram_bytes)
            .ok_or_else(|| format!("NemoChonk cannot split layers across {parts} GPUs"))?;
        // Ensure `batch` fits across every layer-split device (keeping room for at least 64 expert slots where MoE layers live).
        let split_fits = |b: usize| -> bool {
            let sb = scratch_bytes_for(&hp, 1, b, settings.half_gemm);
            settings
                .vram_bytes
                .iter()
                .zip(&ranges)
                .all(|(&raw_budget, range)| {
                    let usable = raw_budget.saturating_sub(RESERVE);
                    let sub_moe = range.clone().filter(|&l| matches!(hp.layers[l].ffn, FfnKind::Moe { .. })).count();
                    let min_exp = if sub_moe > 0 { slot_bytes_single * 64 } else { 0 };
                    let sub_probe = EngineSettings {
                        context: settings.context,
                        batch: b,
                        layers: range.clone(),
                        resident_experts: false,
                        expert_slots: 0,
                        host_expert_bytes: 0,
                        host_kv: true,
                        scratch_bytes: sb,
                        half_gemm: settings.half_gemm,
                        mtp_reserve_bytes: 0,
                    };
                    fixed_vram_bytes(&hp, files, &sub_probe, 1, false).saturating_add(min_exp) <= usable
                })
        };
        if !split_fits(batch) {
            for smaller in [2048usize, 1024, 512, 256] {
                if batch <= smaller {
                    continue;
                }
                batch = smaller;
                if split_fits(smaller) {
                    break;
                }
            }
            if settings.batch > 0 && batch != requested_batch {
                eprintln!(
                    "WARN Straydog NemoChonk: clamped requested --batch-size {requested_batch} to {batch} to fit layer-split VRAM"
                );
            }
        }
        let split_scratch = scratch_bytes_for(&hp, 1, batch, settings.half_gemm);
        let mut sub_plans = Vec::with_capacity(parts);
        let mut host_kv_total = 0u64;
        let mut streaming_gpus = 0usize;
        for (&raw_budget, range) in settings.vram_bytes.iter().zip(&ranges) {
            let usable = raw_budget.saturating_sub(RESERVE);
            let sub_moe = range.clone().filter(|&l| matches!(hp.layers[l].ffn, FfnKind::Moe { .. })).count();
            let sub_mqa = range.clone().filter(|&l| hp.layers[l].attention == super::AttentionKind::Mqa).count();
            let sub_probe = EngineSettings {
                context: settings.context,
                batch,
                layers: range.clone(),
                resident_experts: true,
                expert_slots: 0,
                host_expert_bytes: 0,
                host_kv: false,
                scratch_bytes: split_scratch,
                half_gemm: settings.half_gemm,
                mtp_reserve_bytes: 0,
            };
            let res_bytes = if sub_moe == 0 {
                0
            } else {
                (sub_moe * hp.experts + 32) as u64 * slot_bytes_single
            };
            let fixed_vram_kv = fixed_vram_bytes(&hp, files, &sub_probe, 1, true);
            let fixed_host_kv = fixed_vram_bytes(&hp, files, &sub_probe, 1, false);
            let (resident, host_kv) = if sub_moe == 0 {
                (true, fixed_vram_kv > usable)
            } else if fixed_vram_kv.saturating_add(res_bytes) <= usable {
                (true, false)
            } else if fixed_host_kv.saturating_add(res_bytes) <= usable {
                (true, true)
            } else {
                (false, fixed_vram_kv.saturating_add(slot_bytes_single * 64) > usable)
            };
            if host_kv {
                host_kv_total = host_kv_total.saturating_add(
                    sub_mqa as u64 * settings.context as u64 * (2 * hp.head_dim + hp.index_dim) as u64 * 2,
                );
            }
            if !resident {
                streaming_gpus += 1;
            }
            sub_plans.push((resident, host_kv));
        }
        let total_beyond: u64 = hp.moe_layers() as u64 * hp.experts as u64 * slot_bytes_single;
        let host_total = served::host_tier(settings, total_beyond).saturating_sub(host_kv_total);
        let mut list = Vec::with_capacity(parts);
        let mut all_resident = true;
        let mut any_host_kv = false;
        for (i, ((&dev, (&raw_budget, range)), (resident, host_kv))) in settings
            .devices
            .iter()
            .zip(settings.vram_bytes.iter().zip(ranges))
            .zip(sub_plans)
            .enumerate()
        {
            all_resident &= resident;
            any_host_kv |= host_kv;
            let sub_host = if resident || streaming_gpus == 0 { 0 } else { host_total / streaming_gpus as u64 };
            let eng_settings = EngineSettings {
                context: settings.context,
                batch,
                layers: range,
                resident_experts: resident,
                expert_slots: 0,
                host_expert_bytes: sub_host,
                host_kv,
                scratch_bytes: split_scratch,
                half_gemm: settings.half_gemm,
                mtp_reserve_bytes: 0,
            };
            let eng = Engine::new(
                hp.clone(),
                files,
                &[(dev, raw_budget)],
                eng_settings,
                reader.clone(),
                if i == 0 { progress } else { &|_, _, _| {} },
            )?;
            list.push(eng);
        }
        (list, 1, "layer-split", all_resident, any_host_kv, None)
    };

    let mtp_info = if let (Some(opened), Some((mtp_host_kv, host_exp))) = (&mtp_opened, want_mtp) {
        if engines.len() == 1 {
            let (label, attach_res) = match opened {
                MtpOpened::Pinned { pinned, name } => (
                    name.as_str(),
                    engines[0].attach_mtp_pinned(pinned, mtp_host_kv, host_exp, draft_override),
                ),
                MtpOpened::Local(path) => (
                    path.file_name().and_then(|n| n.to_str()).unwrap_or("mtp.gguf"),
                    engines[0].attach_mtp(path, mtp_host_kv, host_exp, draft_override),
                ),
            };
            match attach_res {
                Ok((max_drafts, host_experts)) => {
                    eprintln!(
                        "Straydog NemoChonk: MTP drafter attached from {} (max {} draft tokens, K/V in {}, experts in {})",
                        label,
                        max_drafts,
                        if mtp_host_kv { "host memory" } else { "VRAM" },
                        if host_experts { "host memory" } else { "VRAM" }
                    );
                    Some((max_drafts, host_experts))
                }
                Err(e) => {
                    if matches!(opened, MtpOpened::Pinned { .. }) {
                        return Err(format!("NemoChonk MTP drafter: {e}"));
                    }
                    eprintln!("WARN Straydog NemoChonk: skipping MTP drafter ({e})");
                    None
                }
            }
        } else {
            None
        }
    } else {
        None
    };

    let vision_res: Option<(String, Result<nemo_vision::Encoder, String>, bool)> = if let Some(explicit) = settings.mmproj.as_deref() {
        let path = nemo_vision::find_mmproj_in(explicit).ok_or_else(|| {
            format!("no compatible NemoChonk vision projector (mmproj) found at {}", explicit.display())
        })?;
        let label = path.file_name().and_then(|n| n.to_str()).unwrap_or("mmproj.gguf").to_string();
        Some((label, nemo_vision::Encoder::open(&path), true))
    } else if !id.is_local() {
        match bundle::mmproj_in(root, id)? {
            Some((source, path)) => {
                let dir = path.parent().ok_or("NemoChonk vision projector has no directory")?;
                let pinned = Pinned::open(dir, data_dir, &source.pins())
                    .map_err(|e| format!("NemoChonk vision projector: {e}"))?;
                Some((source.asset.name, nemo_vision::Encoder::open_pinned(pinned), true))
            }
            None => None,
        }
    } else {
        nemo_vision::find_mmproj(root).map(|path| {
            let label = path.file_name().and_then(|n| n.to_str()).unwrap_or("mmproj.gguf").to_string();
            (label, nemo_vision::Encoder::open(&path), false)
        })
    };
    let vision = match vision_res {
        Some((label, Ok(enc), _)) => {
            eprintln!(
                "Straydog NemoChonk: vision encoder ready from {} (0 permanent VRAM, streamed on GPU 0)",
                label,
            );
            Some(enc)
        }
        Some((_, Err(e), strict)) => {
            if strict {
                return Err(e);
            }
            eprintln!("WARN Straydog NemoChonk: skipping vision projector ({e})");
            None
        }
        None => None,
    };

    // Plan multi-slot S1 VRAM placement AFTER weights, resident experts, and MTP drafter are placed
    // so `N=1` placement is never degraded by even a single byte (Design §3.2).
    if settings.parallel != ParallelMode::Single
        && engines.len() == 1
        && is_resident
        && !uses_host_kv
    {
        let min_free = engines[0]
            .gpus()
            .filter_map(|gpu| gpu.memory().ok().map(|(used, budget)| budget.saturating_sub(used)))
            .min()
            .unwrap_or(0);
        let spare_vram = min_free
            .saturating_sub(512 << 20)
            .saturating_sub(engines[0].slot0_pre_backup_vram_bytes());
        let one_slot_vram = engines[0].one_slot_vram_bytes();
        let split_extra_vram = engines[0].fixed_split_extra_vram_bytes();
        let (planned_slots, planned_layout, planned_slot_rows) = plan_nemo_parallel(
            settings.parallel,
            settings.context,
            engines.len() == 1,
            is_resident,
            uses_host_kv,
            spare_vram,
            one_slot_vram,
            split_extra_vram,
        );
        if planned_slots >= 2 {
            match engines[0].configure_slots(planned_slots, planned_layout, planned_slot_rows) {
                Ok(()) => {
                    eprintln!(
                        "Straydog NemoChonk: S1 parallel {} slots ({}, slot_ctx={})",
                        engines[0].total_slots(),
                        engines[0].slot_layout().as_str(),
                        engines[0].slot_context(),
                    );
                }
                Err(err) => {
                    eprintln!(
                        "WARN Straydog NemoChonk: falling back to Single S1 slot ({err})"
                    );
                }
            }
        }
    }

    let load_seconds = load_started.elapsed().as_secs_f64();
    let slots = checkpoint_slots();
    let has_mtp = mtp_info.is_some();
    let ckpt_budget = checkpoint_budget(&hp, settings.context, has_mtp, settings.host_memory_bytes);
    let state_bytes = snapshot_bytes_at(&hp, 0..layers, settings.context)
        + if has_mtp { mtp_snapshot_bytes_at(&hp, settings.context) } else { 0 };
    let card = served::card(&files.header)?;

    let mut placement = json!({
        "architecture": super::ARCHITECTURE,
        "mode": mode_label,
        "resident": is_resident,
        "host_kv": uses_host_kv,
        "prefill_batch_size": batch,
        "devices": settings.devices,
        "context": settings.context,
        "batch": batch,
        "layers": layers,
        "gdp_layers": hp.gdp_layers(),
        "mqa_layers": hp.mqa_layers(),
        "moe_layers": hp.moe_layers(),
        "experts": hp.experts,
        "experts_used": hp.experts_used,
        "total_slots": if engines.len() == 1 { engines[0].total_slots() } else { 1 },
        "slot_layout": if engines.len() == 1 { engines[0].slot_layout().as_str() } else { SlotLayout::Single.as_str() },
        "slot_context": if engines.len() == 1 { engines[0].slot_context() } else { settings.context },
    });
    if let Some((drafts, host_experts)) = mtp_info {
        placement["mtp"] = json!({"drafts": drafts, "host_experts": host_experts});
    }
    if vision.is_some() {
        placement["vision"] = json!(true);
    }

    let placed = Placed {
        engines: Engines {
            engines,
            vision,
            hp: hp.clone(),
            devices_per_expert,
            half_gemm: settings.half_gemm,
            e2_warm_failed: false,
            checkpoints: CheckpointSlots::new(slots, ckpt_budget),
        },
        files,
        vocabulary: hp.vocabulary,
        layers,
        experts: hp.experts,
        context: settings.context,
        batch,
        end: vec![EOS],
        turn_start: Some(INST_OPEN),
        root_end: vec![INST_OPEN],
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::arch::nemochonk::{AttentionKind, Layer};

    #[test]
    fn scratch_bytes_scales_with_explicit_batch() {
        let hp = Hparams {
            vocabulary: 131_072,
            width: 3072,
            context_length: 262_144,
            streams: 3,
            rms_eps: 1e-5,
            norm_eps: 1e-5,
            heads: 32,
            head_dim: 256,
            index_heads: 4,
            index_dim: 128,
            index_top_k: 2048,
            ssm_conv_kernel: 4,
            ssm_groups: 32,
            ssm_state_size: 128,
            ssm_inner_size: 8192,
            ssm_value_dim: 64,
            ssm_householder: 3,
            ssm_decay_min: 0.0,
            experts: 512,
            experts_used: 8,
            shared_experts: 1,
            latent_size: 768,
            route_scale: 1.0,
            route_normalize: true,
            router_bias_on_logits: false,
            relu_clamp: 7.0,
            layers: vec![Layer {
                attention: AttentionKind::Gdp,
                ffn: FfnKind::Dense { ff: 16_384 },
            }],
        };
        assert_eq!(scratch_bytes_for(&hp, 1, 1024, true), DEFAULT_SCRATCH_BYTES);
        let s4096 = scratch_bytes_for(&hp, 1, 4096, true);
        assert!(s4096 >= 4096u64 * 16_384 * 2 + (16 << 20), "s4096={s4096}");
        let s4096_f32 = scratch_bytes_for(&hp, 1, 4096, false);
        assert!(s4096_f32 >= 4096u64 * 16_384 * 4 + (16 << 20), "s4096_f32={s4096_f32}");
    }

    #[test]
    fn plan_nemo_parallel_guards_streaming_layersplit_and_auto_no_split() {
        let ctx = 262_144;
        let one_slot = 3u64 << 30;
        let split_extra = 512u64 << 20;

        // Streaming, layer-split, or host-KV ALWAYS stay Single (even under explicit --parallel).
        assert_eq!(
            plan_nemo_parallel(ParallelMode::Fixed(2), ctx, true, false, false, 20 << 30, one_slot, split_extra),
            (1, SlotLayout::Single, ctx)
        );
        assert_eq!(
            plan_nemo_parallel(ParallelMode::Fixed(2), ctx, false, true, false, 20 << 30, one_slot, split_extra),
            (1, SlotLayout::Single, ctx)
        );
        assert_eq!(
            plan_nemo_parallel(ParallelMode::Fixed(2), ctx, true, true, true, 20 << 30, one_slot, split_extra),
            (1, SlotLayout::Single, ctx)
        );
        // Auto selects H1 IndependentFull capped at MAX_AUTO_PARALLEL when full slot fits.
        assert_eq!(
            plan_nemo_parallel(ParallelMode::Auto, ctx, true, true, false, 12 << 30, one_slot, split_extra),
            (MAX_AUTO_PARALLEL, SlotLayout::IndependentFull, ctx)
        );
        // Auto NEVER chooses FixedSplit when spare VRAM is below one full slot.
        assert_eq!(
            plan_nemo_parallel(ParallelMode::Auto, ctx, true, true, false, 2 << 30, one_slot, split_extra),
            (1, SlotLayout::Single, ctx)
        );
        // Explicit --parallel 2 chooses FixedSplit when H1 doesn't fit and split_extra + MIN_SPLIT_CTX fit.
        assert_eq!(
            plan_nemo_parallel(ParallelMode::Fixed(2), ctx, true, true, false, 2 << 30, one_slot, split_extra),
            (2, SlotLayout::FixedSplit, 131_072)
        );
        // Explicit --parallel 2 with insufficient split_extra headroom falls back to Single.
        assert_eq!(
            plan_nemo_parallel(ParallelMode::Fixed(2), ctx, true, true, false, 128 << 20, one_slot, split_extra),
            (1, SlotLayout::Single, ctx)
        );
    }
}
