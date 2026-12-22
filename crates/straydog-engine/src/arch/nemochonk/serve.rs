//! Served NemoChonk placement, multi-GPU / single-GPU orchestration, and checkpoints.

use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use serde_json::json;

use super::engine::{
    expert_layout, fixed_vram_bytes, snapshot_bytes_at, Engine, Settings as EngineSettings, Snapshot,
    DEFAULT_SCRATCH_BYTES,
};
use super::{FfnKind, Hparams, EOS, INST_OPEN};
use crate::arch::served::{self, Placed, Session, Settings, RESERVE};
use crate::bundle;
use crate::experts::{Contents, Counts, Reader};
use crate::gpu::Backend;
use crate::group::SplitMode;
use crate::pinned::Pinned;

/// Served NemoChonk session.
pub type Model = Session<Engines>;

/// Default checkpoint slots kept in host memory.
pub const CHECKPOINTS: usize = 4;
/// Default host-memory budget across kept checkpoints (2 GiB; grows if context needs more).
pub const CHECKPOINT_BYTES: u64 = 2 << 30;

fn checkpoint_slots() -> usize {
    std::env::var("STRAYDOG_CHECKPOINTS")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .filter(|s| (2..=32).contains(s))
        .unwrap_or(CHECKPOINTS)
}

fn checkpoint_budget(hp: &Hparams, context: usize, host_memory_bytes: u64) -> u64 {
    if let Some(gib) = std::env::var("STRAYDOG_CHECKPOINT_GIB")
        .ok()
        .and_then(|v| v.trim().parse::<u64>().ok())
        .filter(|g| (1..=64).contains(g))
    {
        return gib << 30;
    }
    let full = snapshot_bytes_at(hp, 0..hp.layers.len(), context);
    let cap = if host_memory_bytes > 0 {
        (host_memory_bytes / 4).max(512 << 20)
    } else {
        CHECKPOINT_BYTES
    };
    CHECKPOINT_BYTES.max(full).min(cap)
}

fn evictions(held: &[(usize, u64)], required: u64, cap: u64) -> Option<Vec<usize>> {
    if required > cap {
        return None;
    }
    let mut total = required + held.iter().map(|(_, b)| *b).sum::<u64>();
    let mut out = Vec::new();
    for &(slot, bytes) in held {
        if total <= cap {
            break;
        }
        total -= bytes;
        out.push(slot);
    }
    Some(out)
}

/// One (TP or single-GPU) or several (layer-split PP) NemoChonk engines.
pub struct Engines {
    engines: Vec<Engine<'static, Pinned>>,
    hp: Hparams,
    devices_per_expert: usize,
    saved: Vec<Option<Vec<Snapshot>>>,
    order: Vec<usize>,
    kept: Option<usize>,
    budget: u64,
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

    fn counts(&self) -> (u64, u64, u64) {
        self.engines
            .iter()
            .map(Engine::counts)
            .fold((0, 0, 0), |a, b| (a.0 + b.0, a.1 + b.1, a.2 + b.2))
    }

    fn store_counts(&self) -> Option<Counts> {
        self.engines.iter().filter_map(Engine::store_counts).reduce(|a, b| a + b)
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

    fn tend_memory(&mut self) -> Result<(), String> {
        for engine in &mut self.engines {
            engine.tend_memory()?;
        }
        Ok(())
    }

    fn checkpoints(&self) -> usize {
        self.saved.len()
    }

    fn whole_checkpoints(&self) -> bool {
        true
    }

    fn keep_checkpoint(&mut self, slot: Option<usize>) {
        self.kept = slot;
    }

    fn holds(&self, slot: usize) -> bool {
        self.saved.get(slot).is_some_and(Option::is_some)
    }

    fn state_bytes(&self, tokens: usize) -> u64 {
        snapshot_bytes_at(&self.hp, 0..self.hp.layers.len(), tokens)
    }

    fn checkpoint_bytes(&self, slot: usize) -> u64 {
        self.saved
            .get(slot)
            .into_iter()
            .flatten()
            .flatten()
            .map(Snapshot::bytes)
            .sum()
    }

    fn checkpoint(&mut self, slot: usize, save: bool) -> Result<(), String> {
        if slot >= self.saved.len() {
            return Err("no such Straydog checkpoint".into());
        }
        if !save {
            let snaps = self.saved[slot].as_ref().ok_or("the Straydog checkpoint was given up")?;
            for (engine, snap) in self.engines.iter_mut().zip(snaps) {
                engine.restore(snap)?;
            }
            return Ok(());
        }
        let prev_slot = self.saved[slot].take();
        self.order.retain(|&h| h != slot);
        let pos = self.engines[0].position();
        let required = snapshot_bytes_at(&self.hp, 0..self.hp.layers.len(), pos);
        let kept = self.kept.filter(|&k| k != slot);
        let held: Vec<(usize, u64)> = self
            .order
            .iter()
            .filter(|&&h| h != slot && Some(h) != kept)
            .chain(kept.iter().filter(|k| self.order.contains(k)))
            .map(|&h| (h, self.checkpoint_bytes(h)))
            .collect();
        let Some(given_up) = evictions(&held, required, self.budget) else {
            return Ok(());
        };
        let mut snaps = Vec::with_capacity(self.engines.len());
        for (ei, engine) in self.engines.iter_mut().enumerate() {
            let lin = engine.lineage();
            let hist = engine.history();
            let base = self
                .saved
                .iter()
                .flatten()
                .chain(prev_slot.iter())
                .filter_map(|v| v.get(ei))
                .filter(|s| s.lineage() == lin && s.position() <= pos && hist.starts_with(s.history()))
                .max_by_key(|s| s.position());
            snaps.push(engine.snapshot_with_base(base)?);
        }
        drop(prev_slot);
        for old in given_up {
            self.saved[old] = None;
            self.order.retain(|&h| h != old);
        }
        self.saved[slot] = Some(snaps);
        self.order.push(slot);
        Ok(())
    }

    fn export_checkpoint(&mut self, slot: usize) -> Result<Vec<u8>, String> {
        let snaps = self.saved.get(slot).and_then(Option::as_ref).ok_or("the Straydog checkpoint was given up")?;
        let mut out = (snaps.len() as u64).to_le_bytes().to_vec();
        for snap in snaps {
            let bytes = snap.to_bytes()?;
            out.extend_from_slice(&(bytes.len() as u64).to_le_bytes());
            out.extend_from_slice(&bytes);
        }
        Ok(out)
    }

    fn import_checkpoint(&mut self, slot: usize, bytes: &[u8], tokens: &[u32]) -> Result<usize, String> {
        if slot >= self.saved.len() {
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
        let required: u64 = snaps.iter().map(Snapshot::bytes).sum();
        let kept = self.kept.filter(|&k| k != slot);
        let held: Vec<(usize, u64)> = self
            .order
            .iter()
            .filter(|&&h| h != slot && Some(h) != kept)
            .chain(kept.iter().filter(|k| self.order.contains(k)))
            .map(|&h| (h, self.checkpoint_bytes(h)))
            .collect();
        let given_up = evictions(&held, required, self.budget)
            .ok_or("a kept conversation larger than the checkpoints' budget")?;
        self.saved[slot] = None;
        self.order.retain(|&h| h != slot);
        for old in given_up {
            self.saved[old] = None;
            self.order.retain(|&h| h != old);
        }
        self.saved[slot] = Some(snaps);
        self.order.push(slot);
        Ok(pos)
    }
}

fn pick_batch(settings: &Settings, min_budget: u64, context: usize) -> usize {
    let default_for_vram = if min_budget >= (28 << 30) {
        2048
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

fn scratch_bytes_for(hp: &Hparams, parts: usize, batch: usize) -> u64 {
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
    let in_fp16 = batch as u64 * max_cols as u64 * 2;
    let min_need = in_fp16.saturating_add(16 << 20);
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
        scratch_bytes: scratch_bytes_for(&hp, parts, batch),
        half_gemm: settings.half_gemm,
    };

    let (tp_resident_kv_mode, slot_bytes_single) = {
        let (lay1, _) = expert_layout(&hp, &files, 0..layers, 0, 1, false)?;
        let sb1 = lay1.slot_bytes().max(1);
        let mode = if tp_divisible {
            let (lay_tp, _) = expert_layout(&hp, &files, 0..layers, 0, parts, true)?;
            let res_exp_bytes = lay_tp.slot_bytes() * (hp.moe_layers() * hp.experts + 32) as u64;
            let try_fit = |b: usize, kv_in_vram: bool| -> bool {
                let mut ps = probe_settings.clone();
                ps.batch = b;
                ps.scratch_bytes = scratch_bytes_for(&hp, parts, b);
                let fixed = fixed_vram_bytes(&hp, &files, &ps, parts, kv_in_vram);
                settings
                    .vram_bytes
                    .iter()
                    .all(|&v| v.saturating_sub(RESERVE) >= fixed.saturating_add(res_exp_bytes))
            };
            // If an explicit large `--batch-size` (> 1024) overflows resident VRAM, step down before spilling KV.
            let mut picked_mode = None;
            if try_fit(batch, true) {
                picked_mode = Some(false);
            } else if batch > 1024 {
                for smaller in [2048usize, 1024] {
                    if batch > smaller && try_fit(smaller, true) {
                        batch = smaller;
                        picked_mode = Some(false);
                        break;
                    }
                }
            }
            if picked_mode.is_none() {
                if try_fit(batch, false) {
                    picked_mode = Some(true);
                } else if batch > 1024 {
                    for smaller in [2048usize, 1024] {
                        if batch > smaller && try_fit(smaller, false) {
                            batch = smaller;
                            picked_mode = Some(true);
                            break;
                        }
                    }
                }
            }
            picked_mode
        } else {
            None
        };
        (mode, sb1)
    };
    probe_settings.batch = batch;
    probe_settings.scratch_bytes = scratch_bytes_for(&hp, parts, batch);
    if settings.batch > 0 && batch != requested_batch {
        eprintln!(
            "WARN Straydog NemoChonk: clamped requested --batch-size {requested_batch} to {batch} to fit resident VRAM"
        );
    }

    let files: &'static Pinned = Box::leak(Box::new(files));
    let reader = Arc::new(Reader::new(8));
    let load_started = Instant::now();

    let (engines, devices_per_expert, mode_label, is_resident, uses_host_kv) = if let Some(host_kv) = tp_resident_kv_mode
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
        (vec![eng], parts, label, true, host_kv)
    } else if parts == 1 {
        let raw_budget = settings.vram_bytes[0];
        let usable = raw_budget.saturating_sub(RESERVE);
        let min_slots_bytes = slot_bytes_single * 64;
        // If an explicit large `--batch-size` leaves too little room for expert slots, step down.
        let mut single_probe = probe_settings.clone();
        single_probe.scratch_bytes = scratch_bytes_for(&hp, 1, single_probe.batch);
        let mut fixed_host_kv = fixed_vram_bytes(&hp, files, &single_probe, 1, false);
        if fixed_host_kv.saturating_add(min_slots_bytes) > usable {
            for smaller in [2048usize, 1024, 512, 256] {
                if single_probe.batch <= smaller {
                    continue;
                }
                single_probe.batch = smaller;
                single_probe.scratch_bytes = scratch_bytes_for(&hp, 1, smaller);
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
        let fixed_vram_kv = fixed_vram_bytes(&hp, files, &single_probe, 1, true);
        let host_kv = fixed_vram_kv.saturating_add(min_slots_bytes) > usable;
        let fixed = if host_kv { fixed_host_kv } else { fixed_vram_kv };
        let free_for_experts = usable.saturating_sub(fixed);
        let expert_slots = (free_for_experts / slot_bytes_single) as usize;
        let total_experts = hp.moe_layers() * hp.experts;
        let beyond_vram = total_experts.saturating_sub(expert_slots) as u64 * slot_bytes_single;
        let host_kv_bytes = if host_kv {
            hp.kv_bytes_per_token() * settings.context as u64
        } else {
            0
        };
        let host_expert_bytes = served::host_tier(settings, beyond_vram).saturating_sub(host_kv_bytes);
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
        };
        let eng = Engine::new(hp.clone(), files, &[(settings.devices[0], raw_budget)], eng_settings, reader, progress)?;
        (vec![eng], 1, if host_kv { "single-streaming-host-kv" } else { "single-streaming" }, false, host_kv)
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
            let sb = scratch_bytes_for(&hp, 1, b);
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
        let split_scratch = scratch_bytes_for(&hp, 1, batch);
        let total_beyond: u64 = hp.moe_layers() as u64 * hp.experts as u64 * slot_bytes_single;
        let host_total = served::host_tier(settings, total_beyond);
        let mut list = Vec::with_capacity(parts);
        let mut all_resident = true;
        let mut any_host_kv = false;
        for (i, (&dev, (&raw_budget, range))) in settings
            .devices
            .iter()
            .zip(settings.vram_bytes.iter().zip(ranges))
            .enumerate()
        {
            let usable = raw_budget.saturating_sub(RESERVE);
            let sub_moe = range.clone().filter(|&l| matches!(hp.layers[l].ffn, FfnKind::Moe { .. })).count();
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
            };
            let res_bytes = (sub_moe * hp.experts + 32) as u64 * slot_bytes_single;
            let fixed_vram_kv = fixed_vram_bytes(&hp, files, &sub_probe, 1, true);
            let fixed_host_kv = fixed_vram_bytes(&hp, files, &sub_probe, 1, false);
            let (resident, host_kv) = if sub_moe == 0 || fixed_vram_kv.saturating_add(res_bytes) <= usable {
                (true, false)
            } else if fixed_host_kv.saturating_add(res_bytes) <= usable {
                (true, true)
            } else {
                (false, fixed_vram_kv.saturating_add(slot_bytes_single * 64) > usable)
            };
            all_resident &= resident;
            any_host_kv |= host_kv;
            let sub_host = if resident { 0 } else { host_total / parts as u64 };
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
        (list, 1, "layer-split", all_resident, any_host_kv)
    };

    let load_seconds = load_started.elapsed().as_secs_f64();
    let slots = checkpoint_slots();
    let ckpt_budget = checkpoint_budget(&hp, settings.context, settings.host_memory_bytes);
    let state_bytes = snapshot_bytes_at(&hp, 0..layers, settings.context);
    let card = served::card(&files.header)?;

    let placement = json!({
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
    });

    let placed = Placed {
        engines: Engines {
            engines,
            hp: hp.clone(),
            devices_per_expert,
            saved: (0..slots).map(|_| None).collect(),
            order: Vec::new(),
            kept: None,
            budget: ckpt_budget,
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
        assert_eq!(scratch_bytes_for(&hp, 1, 1024), DEFAULT_SCRATCH_BYTES);
        let s4096 = scratch_bytes_for(&hp, 1, 4096);
        assert!(s4096 >= 4096u64 * 16_384 * 2 + (16 << 20), "s4096={s4096}");
    }
}
