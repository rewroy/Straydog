//! DeepSeek-V4.1 served (docs/DESIGN.md §10): the authenticated shards ([`Pinned`]), placed on the
//! GPUs either with every layer split across them (one engine, experts divided by rows) or with
//! the layers split where no layer reads another part's compressed rows (one engine per GPU);
//! each GPU's VRAM left after its dense weights and state given to expert slots and the host
//! memory planned for the experts' host tier, then prompts continued from the sequence the engines
//! hold or from a checkpoint (the whole sequence state, in host memory, where a reply's generation
//! prompt began: a conversation switched away from comes back from there), sampling and the
//! request's metrics. The engines are driven only through their public passes.

use std::path::Path;
use std::time::Instant;

use serde_json::json;

use super::drafter::{self, Drafter, Policy, Rings, MAX_SLOTS};
use super::dspark::Dspark;
use super::engine::{divided, forward_split, full_snapshot_bytes, pass_row_bytes, score_bytes, verify_split, work_fixed_bytes, Engine, Settings as EngineSettings, Snapshot,
                    ATTENTION_ROWS, EXPANSIONS, OWN_ROWS, TAP_LAYERS, TAP_ROWS};
use super::Hparams;
use crate::arch::served::{self, Draw, Placed, Proposal, Session, Settings};
use crate::bundle;
use crate::experts::Contents;
use crate::gpu::Backend;
use crate::group::SplitMode;
use crate::pinned::Pinned;

use served::{RESERVE, SCRATCH};


/// DeepSeek-V4.1 served: its placed engines in a session.
pub type Model = Session<Engines>;

/// Checkpoints kept, each the whole sequence state where a reply's generation prompt began (a
/// conversation switched away from comes back from there), one where the last long system prompt
/// ended (a new conversation with it starts from there).
pub const CHECKPOINTS: usize = 4;

/// The checkpoints a server keeps ([`CHECKPOINTS`]), or `STRAYDOG_CHECKPOINTS` (2 to 32) for a measurement: a client that runs helpers side
/// by side (three or more conversations of 50K-130K tokens at once) pushed the others' checkpoints out at four and 2 GiB, and each came
/// back to the root and read its conversation again (11-26: 44 requests read 1,690,269 new tokens).
pub fn checkpoint_slots() -> usize {
    std::env::var("STRAYDOG_CHECKPOINTS").ok().and_then(|value| value.trim().parse::<usize>().ok()).filter(|slots| (2..=32).contains(slots))
        .unwrap_or(CHECKPOINTS)
}
/// Host memory the checkpoints take at most, together and at any moment, up to a context of 262144
/// tokens (a 20K-token conversation's ~140 MB): the oldest give theirs up before a new one is taken,
/// and one alone over it is not taken. Enough for one at the full 262144-token context (~0.85 GB: the
/// compressed rows and index keys are BF16): at 1 GiB a conversation past ~160K tokens kept none, and
/// each new turn there (the template drops the last reply's reasoning) read the conversation again from
/// an older checkpoint, 43K tokens in 48 s. A longer context takes more: [`checkpoint_budget`].
pub const CHECKPOINT_BYTES: u64 = 2 << 30;

/// Host memory the checkpoints of a server with `context` tokens take at most: [`CHECKPOINT_BYTES`], or
/// when more, room for two at the full context, so that the checkpoint a conversation comes back to is
/// still held while its next turn's is taken (the oldest give theirs up before a new one is taken). A
/// checkpoint grows with the context: ~0.85 GB at 262144 tokens, ~3.4 GB at 1048576, where 2 GiB
/// held none past ~660K tokens and each new turn there read the conversation again from an older
/// checkpoint. At 262144 tokens and below this is [`CHECKPOINT_BYTES`]. The expert host tier gives up
/// what this takes.
pub fn checkpoint_budget(hp: &Hparams, context: usize) -> u64 {
    // (STRAYDOG_CHECKPOINT_GIB: a larger budget for a measurement, taken from the expert host tier as the default is)
    let asked = std::env::var("STRAYDOG_CHECKPOINT_GIB").ok().and_then(|value| value.trim().parse::<u64>().ok()).filter(|gib| (1..=64).contains(gib));
    asked.map_or(CHECKPOINT_BYTES, |gib| gib << 30).max(2 * full_snapshot_bytes(hp, context))
}

/// VRAM left free on each card, as the runtime reports it, when the spare is lent to the expert
/// stores ([`Engines::lend_spare`], after the first passes). The least margin an automatic budget
/// leaves is 512 MiB; the driver counts 204 MiB of a card's memory used that the runtime's free
/// does not show (both R9700s, 31.9 GiB each); and everything a session can first use (a 144K-token
/// prompt, an image, a JSON schema, a required tool call, thinking, sampling, every verify width)
/// took a further 25 MiB of the card's used memory (46 MiB of the runtime's free) after the first
/// passes. 768 MiB keeps 564 MiB of the card free past all of that; the budget caps what is lent.
const SPARE_KEEP: u64 = 768 << 20;
/// Write-backs a device queues a step of making room between requests ([`Engines::make_room`]):
/// ~20 MB, about what its downloads move in the worker's 1 ms between steps.
const ROOM_STEP: usize = 4;
/// Floats of the checkpoints' compressed rows and index keys a step between requests copies
/// ([`Engines::make_room`]): 32 MB, ~6 ms (~0.15 s when the host has to find the pages).
const CHECKPOINT_STEP: usize = 8 << 20;
/// The machine's available memory below which the expert stores give host tier arenas back between requests, and the margin above it
/// they give back to ([`Engines::tend_memory`]): the tier is sized from the whole memory (served::HOST_SHARE), and what the other
/// programs then take beyond the rest is the page cache's, then the swap's (a served machine, 2026-11-23: 143 MB available, the box's own pages
/// read again and again, and a request's first token 393-469 s away).
const HOST_FLOOR: u64 = 3 << 30;
const HOST_MARGIN: u64 = 4 << 30;

fn host_floor() -> u64 {
    HOST_FLOOR
}

/// The engines of consecutive layer ranges (one, or one per device).
pub struct Engines {
    engines: Vec<Engine<'static, Pinned>>,
    /// The devices of the first engine (each reads its rows of an expert).
    devices_per_expert: usize,
    /// The most tokens a verify pass takes (DS41_DRAFTS=0: 1, no drafts).
    verify_rows: usize,
    /// Per checkpoint slot: each engine's snapshot, if held.
    saved: Vec<Option<Vec<Snapshot>>>,
    /// The slots holding one, oldest first.
    order: Vec<usize>,
    /// The slot given up last ([`served::Engines::keep_checkpoint`]).
    kept: Option<usize>,
    /// Host bytes they may take ([`checkpoint_budget`]).
    budget: u64,
    /// The marks of the reply being written ([`served::Engines::mark`]), oldest first, each every engine's: beside the budget,
    /// which they are far below (the window's rows and the tails).
    marked: Vec<Vec<Snapshot>>,
    /// Floats a step between requests copies of their pending rows ([`CHECKPOINT_STEP`]).
    step: usize,
    /// The model's files (the drafter reads the token embeddings from them).
    files: &'static Pinned,
    /// DSpark, when the model's drafter is pinned and there.
    drafting: Option<Drafting>,
    /// Whether the vision encoder's weights were read ahead of the warm-up's reads ([`Engine::read_vision`]), once.
    vision_read: bool,
}

/// DSpark beside the engine that runs the layers it reads ([`TAP_LAYERS`]): the drafter, the policy
/// that picks how many of a draft's tokens a round verifies, and what keeps both true to the
/// sequence the engines hold. The drafter's rings hold the target's features of the last
/// [`drafter::RING`] positions: every pass puts its rows in (what its tap kept) and a rewind only
/// the rows it keeps, a reset forgets them and a checkpoint keeps them with the sequence state, so
/// a draft never reads the features of a sequence that is not the held one.
struct Drafting {
    drafter: Drafter,
    policy: Policy,
    /// The engine it sits beside.
    engine: usize,
    /// The routed experts it keeps in each stage.
    resident: [usize; 3],
    /// Whether it drafts and keeps its features (off only in tests: [`Engines::draft_with_dspark`]).
    on: bool,
    /// Whether the pass to come is a decode pass (a draft was asked for before it): the policy learns
    /// its time.
    deciding: bool,
    /// Whether the verify pass to come checks DSpark's draft: the policy learns how much of it was kept.
    drafted: bool,
    /// Trailing rows currently sitting in the target engine's tap waiting to be injected into DSpark's
    /// rings. Deferred across long prefill chunks so intermediate chunks whose 128-row window is fully
    /// overwritten by the next chunk pay zero injection work.
    pending_inject: usize,
    /// Tests only: verify this many of every draft, whatever the policy (which times the passes) would.
    fixed_width: Option<usize>,
    /// Per checkpoint slot, the rings of the sequence it holds.
    rings: Vec<Option<Rings>>,
    /// The drafter's file, kept mapped.
    _files: Pinned,
}

impl Drafting {
    /// A new sequence: no history, no pause.
    fn forget(&mut self) {
        self.drafter.forget_from(0);
        self.policy.reset();
        (self.deciding, self.drafted, self.pending_inject) = (false, false, 0);
    }
}

fn read_vision_once(vision_read: &mut bool, engine: &Engine<'static, Pinned>) {
    if !*vision_read {
        *vision_read = true;
        let started = std::time::Instant::now();
        match engine.read_vision() {
            Ok(0) => {}
            Ok(bytes) => eprintln!("Straydog vision encoder read ahead of the warm-up: {:.2} GB in {:.2} s", bytes as f64 / 1e9, started.elapsed().as_secs_f64()),
            Err(error) => eprintln!("Straydog vision encoder not read ahead: {error}"),
        }
    }
}

impl served::Engines for Engines {
    fn forward(&mut self, tokens: &[u32]) -> Result<Vec<f32>, String> {
        let started = Instant::now();
        self.finish_checkpoints_below(tokens.len())?;
        // A forward pass that was preceded by a truncated draft does not verify it.
        if let Some(drafting) = self.drafting.as_mut() {
            drafting.drafted = false;
        }
        // Flush deferred rows before a short pass overwrites the tap; a full-ring (>= TAP_ROWS)
        // pass overwrites every row of the ring anyway, so previous deferred rows are discarded.
        if tokens.len() < TAP_ROWS {
            self.flush_inject()?;
        } else if let Some(drafting) = self.drafting.as_mut() {
            drafting.pending_inject = 0;
        }
        let logits = forward_split(&mut self.engines, tokens)?;
        self.passed(tokens.len(), started);
        if let Some(drafting) = self.drafting.as_mut().filter(|d| d.on) {
            drafting.pending_inject = tokens.len().min(TAP_ROWS);
        }
        Ok(logits)
    }

    fn reset(&mut self) {
        // The checkpoints' copies still to be made are not waited for: the new sequence's passes make those of the rows they
        // write over first (Engines::finish_checkpoints_below), the rows past them stay out of the expert stores, and the
        // rest is copied in steps between requests. After a 21K-token conversation a new one waited 0.05 to 2.1 s for them.
        self.engines.iter_mut().for_each(Engine::reset);
        self.hold_pending();
        if let Some(drafting) = self.drafting.as_mut() {
            drafting.forget();
        }
    }

    fn counts(&self) -> (u64, u64, u64) {
        self.engines.iter().map(Engine::cache_counts)
            .fold((0, 0, 0), |sum, counts| (sum.0 + counts.hits, sum.1 + counts.host_hits, sum.2 + counts.drive_reads))
    }

    fn drive_bytes(&self) -> u64 {
        self.engines.iter().map(|engine| engine.cache_counts().drive_bytes).sum()
    }

    fn store_counts(&self) -> Option<crate::experts::Counts> {
        self.engines.iter().map(Engine::cache_counts).reduce(|sum, counts| sum + counts)
    }

    fn take_draft_stats(&mut self) -> Option<(usize, Vec<usize>, f64)> {
        let policy = &mut self.drafting.as_mut()?.policy;
        if let Some(line) = policy.calibration_line() {
            eprintln!("{line}");
        }
        let stats = policy.take_stats();
        Some((stats.runs, stats.widths.to_vec(), stats.draft_ms))
    }

    fn take_profile(&mut self) -> Vec<(&'static str, f64)> {
        // (each engine is a layer group; their phases add up over the pass)
        let mut phases: std::collections::BTreeMap<&'static str, f64> = std::collections::BTreeMap::new();
        for engine in &mut self.engines {
            for (phase, seconds) in engine.take_profile() {
                *phases.entry(phase).or_default() += seconds;
            }
        }
        phases.into_iter().collect()
    }

    fn contents(&self) -> Contents {
        let (mut vram, mut host) = (Vec::new(), Vec::new());
        for engine in &self.engines {
            let (in_vram, in_host) = engine.expert_contents();
            vram.extend(in_vram);
            host.extend(in_host);
        }
        (vram, host)
    }

    fn warm(&mut self, vram: &[(usize, usize)], host: &[(usize, usize)]) -> Result<(usize, usize, usize), String> {
        // (the vision encoder first, while the drive has nothing else to read: see Engine::read_vision)
        read_vision_once(&mut self.vision_read, &self.engines[0]);
        let (mut reading, mut placed, mut hosted) = (0, vram.len(), host.len());
        for engine in &mut self.engines {
            let (read, engine_placed, engine_hosted) = engine.warm_experts(vram, host)?;
            (reading, placed, hosted) = (reading + read, placed.min(engine_placed), hosted.min(engine_hosted));
        }
        Ok((reading, placed, hosted))
    }

    fn rank_warm(&mut self, ranks: &[((usize, usize), u64)]) {
        for engine in &mut self.engines {
            engine.rank_experts(ranks);
        }
    }

    fn uses(&self) -> Vec<(usize, usize, u32)> {
        self.engines.iter().flat_map(|engine| engine.expert_uses()).collect()
    }

    fn clear_uses(&mut self) {
        for engine in &mut self.engines {
            engine.clear_expert_uses();
        }
    }

    fn fill_plan(&self, window: &[(usize, usize)]) -> crate::experts::Contents {
        // each engine its layers' (the stores' free slots as they are now), in the window's order
        let (mut in_vram, mut in_host) = (std::collections::HashSet::new(), std::collections::HashSet::new());
        for engine in &self.engines {
            let (vram, host) = engine.fill_experts(window);
            in_vram.extend(vram);
            in_host.extend(host);
        }
        (window.iter().filter(|key| in_vram.contains(key)).copied().collect(), window.iter().filter(|key| in_host.contains(key)).copied().collect())
    }

    fn fit_warm(&self, vram: Vec<(usize, usize)>, host: Vec<(usize, usize)>) -> crate::experts::Contents {
        // each engine its layers' (the stores' layers as placed now, whatever they were)
        let (mut kept_vram, mut kept_host) = (std::collections::HashSet::new(), std::collections::HashSet::new());
        for engine in &self.engines {
            let (vram, host) = engine.fit_warm(&vram, &host);
            kept_vram.extend(vram);
            kept_host.extend(host);
        }
        let host_out: Vec<(usize, usize)> = host.iter().chain(vram.iter().filter(|&key| !kept_vram.contains(key)))
            .filter(|&key| kept_host.contains(key)).copied().collect();
        (vram.into_iter().filter(|key| kept_vram.contains(key)).collect(), host_out)
    }

    fn poll(&mut self) -> Result<usize, String> {
        let mut reading = 0;
        for engine in &mut self.engines {
            reading += engine.poll_experts()?;
        }
        Ok(reading)
    }

    fn devices_per_expert(&self) -> usize {
        self.devices_per_expert
    }

    fn vision(&self) -> bool {
        self.engines[0].vision()
    }

    fn encode_images(&mut self, images: &[crate::vision::Patches]) -> Result<Vec<Vec<f32>>, String> {
        self.engines[0].encode_images(images)
    }

    fn set_images(&mut self, spans: Vec<(usize, std::sync::Arc<Vec<f32>>)>) {
        // (the first engine embeds the tokens; the others see image positions by their ids)
        self.engines[0].set_images(spans);
    }

    fn gpus(&self) -> Vec<&Backend> {
        self.engines.iter().flat_map(Engine::gpus).collect()
    }

    fn settle(&mut self) -> Result<(), String> {
        self.engines.iter_mut().try_for_each(Engine::settle)
    }

    /// Each engine's devices lend their stores what their cards have free beyond [`SPARE_KEEP`]
    /// (DS41_LEND_SPARE=0: nothing); a failure to is reported, and the placement stands.
    fn lend_spare(&mut self) -> Result<Vec<usize>, String> {
        if off("DS41_LEND_SPARE") {
            return Ok(Vec::new());
        }
        for engine in &mut self.engines {
            let before = engine.expert_capacity().0;
            match engine.lend_spare(SPARE_KEEP) {
                Ok((bytes, slots)) => eprintln!("Straydog spare VRAM: {:.0} MiB a GPU lent as {slots} expert slots ({before} before)",
                                                bytes as f64 / (1u64 << 20) as f64),
                Err(error) => eprintln!("Straydog could not lend its spare VRAM: {error}"),
            }
        }
        if self.verify_rows > 1 {
            self.verify_rows = self.engines.iter().map(Engine::verify_rows).min().unwrap_or(1);
        }
        Ok(self.engines.iter().map(|engine| engine.expert_capacity().0).collect())
    }

    fn expert_cold_capacity(&self) -> Option<(usize, usize)> {
        let (decode, base) = self.engines.iter().map(Engine::expert_cold_capacity)
            .fold((0, 0), |sum, value| (sum.0 + value.0, sum.1 + value.1));
        (decode > 0 || base > 0).then_some((decode, base))
    }

    fn reset_cold_capacity_min(&mut self) {
        for engine in &mut self.engines {
            engine.reset_cold_capacity_min();
        }
    }

    fn expert_cold_capacity_min(&self) -> Option<usize> {
        let min_cap: usize = self.engines.iter().map(Engine::expert_cold_capacity_min).sum();
        let (decode, _) = self.expert_cold_capacity()?;
        Some(min_cap.min(decode))
    }

    /// The checkpoints' copies a step at a time, then each store's room.
    fn make_room(&mut self) -> Result<bool, String> {
        let copied = self.finish_checkpoints(self.step);
        self.hold_pending();
        if !copied? {
            return Ok(false);
        }
        let mut done = true;
        for engine in &mut self.engines {
            done &= engine.make_room(ROOM_STEP)?;
        }
        Ok(done)
    }

    fn tend_memory(&mut self) -> Result<(), String> {
        // On a cold start with no saved warm-up JSON, `warm()` is never called; read vision weights on the first idle tick.
        read_vision_once(&mut self.vision_read, &self.engines[0]);
        let available = crate::host::available_bytes();
        let floor = host_floor();
        if available == 0 || available >= floor {
            return Ok(());
        }
        let want = (floor + HOST_MARGIN - available).div_ceil(self.engines.len().max(1) as u64);
        let (mut freed, mut left) = (0, 0);
        for engine in &mut self.engines {
            let (given, kept) = engine.give_back_host(want)?;
            freed += given;
            left += kept;
        }
        if freed > 0 {
            let gib = |bytes: u64| bytes as f64 / (1u64 << 30) as f64;
            eprintln!("Straydog host tier: gave {:.1} GiB back to the machine, which had {:.1} GiB available; it holds {:.1} GiB now",
                      gib(freed), gib(available), gib(left));
        }
        Ok(())
    }

    fn prefetch_ahead(&mut self, tokens: &[u32], now: usize) -> Result<(), String> {
        self.engines.iter().try_for_each(|engine| engine.prefetch_ahead(tokens, now))
    }

    fn verify_rows(&self) -> usize {
        self.verify_rows
    }

    /// DSpark's draft of up to `max` tokens after `anchor`, as many as its policy finds worth a
    /// verify pass (by the drafter's confidences and what the passes of this run cost); None when
    /// there is no drafter, it is paused, finds none worth it, or lacks the history (the lookup
    /// of the sequence's own text then drafts).
    fn draft(&mut self, anchor: u32, max: usize, draw: Option<Draw>) -> Result<Option<Proposal>, String> {
        self.flush_inject()?;
        let Some(drafting) = self.drafting.as_mut().filter(|drafting| drafting.on) else { return Ok(None) };
        drafting.deciding = true;
        let engine = &mut self.engines[drafting.engine];
        let position = engine.position();
        let max_slots = max.min(MAX_SLOTS - 1);
        let slots = match drafting.fixed_width {
            Some(width) => width.min(max_slots),
            None => drafting.policy.draft_slots(max_slots),
        };
        if slots == 0 || (drafting.fixed_width.is_none() && !drafting.policy.drafting()) || !drafting.drafter.has_history(position) {
            return Ok(None);
        }
        let started = Instant::now();
        let draft = drafting.drafter.draft_drawn(&mut engine.beside()?, self.files, anchor, position, slots, draw)?;
        drafting.policy.drafted(1e3 * started.elapsed().as_secs_f64());
        let width = match drafting.fixed_width {
            Some(width) => width.min(slots),
            None => drafting.policy.width(&draft.confidences, slots),
        }
        .min(draft.tokens.len());
        drafting.drafted = width > 0;
        if width == 0 {
            return Ok(None);
        }
        // (the logits row of a draft the target rejects stays on the device until then: `drawn_row`)
        let probabilities = if draw.is_some() { draft.probabilities[..width].to_vec() } else { Vec::new() };
        Ok(Some(Proposal { tokens: draft.tokens[..width].to_vec(), probabilities }))
    }

    fn drawn_row(&mut self, slot: usize, into: &mut Vec<f32>) -> Result<(), String> {
        let drafting = self.drafting.as_mut().filter(|drafting| drafting.on).ok_or("no DSpark draft to read")?;
        drafting.drafter.drawn_row(&mut self.engines[drafting.engine].beside()?, slot, into)
    }

    fn verify(&mut self, tokens: &[u32]) -> Result<Vec<f32>, String> {
        let started = Instant::now();
        self.finish_checkpoints_below(tokens.len())?;
        self.flush_inject()?;
        let logits = verify_split(&mut self.engines, tokens)?;
        self.passed(tokens.len(), started);
        Ok(logits)
    }

    /// Take back a verify pass but its first `keep` rows; DSpark's history gets those rows.
    fn rewind(&mut self, keep: usize) -> Result<(), String> {
        self.engines.iter_mut().try_for_each(|engine| engine.rewind(keep))?;
        if let Some(drafting) = self.drafting.as_mut().filter(|drafting| drafting.on) {
            if std::mem::take(&mut drafting.drafted) {
                drafting.policy.verified(keep.saturating_sub(1));
            }
            drafting.pending_inject = keep.min(TAP_ROWS);
        }
        Ok(())
    }

    fn checkpoints(&self) -> usize {
        self.saved.len()
    }

    /// A snapshot of every engine's state into host memory, or every engine's back from it.
    fn checkpoint(&mut self, slot: usize, save: bool) -> Result<(), String> {
        if slot >= self.saved.len() {
            return Err("no such Straydog checkpoint".into());
        }
        if !save {
            let snapshots = self.saved[slot].as_ref().ok_or("the Straydog checkpoint was given up")?;
            let held = self.engines.iter().zip(snapshots).all(|(engine, snapshot)| engine.extends(snapshot));
            let position = snapshots.first().map_or(0, Snapshot::position);
            if held {
                // Where the held sequence still is: back to it in place (Engine::rewind_to). The copies of the checkpoints
                // above it are made first (the sequence goes below them); its own and those below may go on later.
                self.finish_checkpoints_above(position)?;
                let snapshots = self.saved[slot].as_ref().ok_or("the Straydog checkpoint was given up")?;
                self.engines.iter_mut().zip(snapshots).try_for_each(|(engine, snapshot)| engine.rewind_to(snapshot))?;
            } else {
                // (the restore takes the devices' buffers from under the copies still to be made)
                self.finish_checkpoints(usize::MAX)?;
                self.hold_pending();
                let snapshots = self.saved[slot].as_ref().ok_or("the Straydog checkpoint was given up")?;
                self.engines.iter_mut().zip(snapshots).try_for_each(|(engine, snapshot)| engine.restore(snapshot))?;
            }
            // (the history of the sequence restored, else none: it refills as the sequence goes on)
            if let Some(drafting) = self.drafting.as_mut() {
                drafting.forget();
                if let (true, Some(rings)) = (drafting.on, drafting.rings[slot].as_ref()) {
                    drafting.drafter.restore_rings(&mut self.engines[drafting.engine].beside()?, rings)?;
                }
            }
            return Ok(());
        }
        self.save_snapshots(slot, false)
    }

    fn capture_at(&mut self, position: Option<usize>) -> bool {
        self.engines.iter_mut().for_each(|engine| engine.capture_at(position));
        true
    }

    fn checkpoint_captured(&mut self, slot: usize) -> Result<(), String> {
        if slot >= self.saved.len() {
            return Err("no such Straydog checkpoint".into());
        }
        self.save_snapshots(slot, true)
    }

    fn keep_checkpoint(&mut self, slot: Option<usize>) {
        self.kept = slot;
    }

    /// A mark of every engine's state ([`Engine::mark_into`]) in the place of the oldest of [`served::MARKS`], or every
    /// engine back to the mark taken at `back_to` tokens where the held sequence still extends it. Marks it has left are dropped.
    fn mark(&mut self, back_to: Option<usize>) -> Result<bool, String> {
        let engines = &self.engines;
        let held = |marks: &Vec<Snapshot>| engines.iter().zip(marks).all(|(engine, mark)| engine.extends(mark));
        let Some(position) = back_to else {
            self.marked.retain(held);
            // (the oldest's buffers are taken again)
            let mut marks = if self.marked.len() >= served::MARKS { self.marked.remove(0) } else { Vec::new() };
            marks.resize_with(self.engines.len(), Snapshot::default);
            for (engine, mark) in self.engines.iter_mut().zip(&mut marks) {
                engine.mark_into(mark)?;
            }
            self.marked.push(marks);
            return Ok(true);
        };
        let Some(index) = self.marked.iter().position(|marks| marks.first().is_some_and(|mark| mark.position() == position) && held(marks)) else {
            return Ok(false);
        };
        // (as a checkpoint the held sequence extends: the copies of the checkpoints above it are made first)
        self.finish_checkpoints_above(position)?;
        self.engines.iter_mut().zip(&self.marked[index]).try_for_each(|(engine, mark)| engine.rewind_to(mark))?;
        // (those taken after it are of what the sequence has left)
        self.marked.truncate(index + 1);
        // (the drafter's history refills as the sequence goes on)
        if let Some(drafting) = self.drafting.as_mut() {
            drafting.forget();
        }
        Ok(true)
    }

    fn whole_checkpoints(&self) -> bool {
        true
    }

    fn holds(&self, slot: usize) -> bool {
        self.saved.get(slot).is_some_and(Option::is_some)
    }

    fn state_bytes(&self, tokens: usize) -> u64 {
        self.engines.iter().map(|engine| engine.snapshot_bytes_at(tokens)).sum()
    }

    fn checkpoint_bytes(&self, slot: usize) -> u64 {
        self.saved.get(slot).into_iter().flatten().flatten().map(Snapshot::bytes).sum()
    }

    /// Every engine's snapshot in checkpoint `slot` (its copy finished first), as [the engines' count, then each one's bytes' length and bytes].
    fn export_checkpoint(&mut self, slot: usize) -> Result<Vec<u8>, String> {
        if !self.holds(slot) {
            return Err("the Straydog checkpoint was given up".into());
        }
        self.finish_checkpoints(usize::MAX)?;
        let snapshots = self.saved[slot].as_ref().ok_or("the Straydog checkpoint was given up")?;
        let mut out = (snapshots.len() as u64).to_le_bytes().to_vec();
        for snapshot in snapshots {
            let bytes = snapshot.to_bytes()?;
            out.extend_from_slice(&(bytes.len() as u64).to_le_bytes());
            out.extend_from_slice(&bytes);
        }
        Ok(out)
    }

    /// Another start's [`export_checkpoint`](Self::export_checkpoint) into checkpoint `slot`: each engine's snapshot checked against it
    /// (Engine::check_snapshot), the budget making room as a save does. Without its drafter's rings: drafting starts cold.
    fn import_checkpoint(&mut self, slot: usize, bytes: &[u8], tokens: &[u32]) -> Result<usize, String> {
        if slot >= self.saved.len() {
            return Err("no such Straydog checkpoint".into());
        }
        let cut = || "a kept conversation cut short".to_string();
        let count = u64::from_le_bytes(bytes.get(..8).ok_or_else(cut)?.try_into().unwrap()) as usize;
        if count != self.engines.len() {
            return Err(format!("a kept conversation of {count} engines, against {}", self.engines.len()));
        }
        let (mut at, mut snapshots) = (8, Vec::with_capacity(count));
        for engine in &self.engines {
            let len = u64::from_le_bytes(bytes.get(at..at + 8).ok_or_else(cut)?.try_into().unwrap()) as usize;
            let part = bytes.get(at + 8..(at + 8).checked_add(len).ok_or_else(cut)?).ok_or_else(cut)?;
            let snapshot = Snapshot::from_bytes(part)?;
            engine.check_snapshot(&snapshot)?;
            snapshots.push(snapshot);
            at += 8 + len;
        }
        if at != bytes.len() {
            return Err("a kept conversation with bytes after its end".into());
        }
        let position = snapshots[0].position();
        if snapshots.iter().any(|snapshot| snapshot.position() != position || snapshot.history() != tokens) {
            return Err("a kept conversation whose state is not of its tokens".into());
        }
        // (room as a save makes it, the slot's own state given up with it: the oldest give theirs up, the kept slot last; nothing
        // changes until it is known to fit)
        let required: u64 = snapshots.iter().map(Snapshot::bytes).sum();
        let kept = self.kept.filter(|&kept| kept != slot);
        let held: Vec<(usize, u64)> = self.order.iter().filter(|&&held| held != slot && Some(held) != kept)
            .chain(kept.iter().filter(|kept| self.order.contains(kept)))
            .map(|&held| (held, self.saved[held].iter().flatten().map(Snapshot::bytes).sum())).collect();
        let given_up = evictions(&held, required, self.budget).ok_or("a kept conversation larger than the checkpoints' budget")?;
        self.saved[slot] = None;
        self.order.retain(|&held| held != slot);
        for oldest in given_up {
            self.saved[oldest] = None;
            self.order.retain(|&held| held != oldest);
            if let Some(drafting) = self.drafting.as_mut() {
                drafting.rings[oldest] = None;
            }
        }
        if let Some(drafting) = self.drafting.as_mut() {
            drafting.rings[slot] = None;
        }
        self.saved[slot] = Some(snapshots);
        self.order.push(slot);
        Ok(position)
    }
}

/// The checkpoints (slots with their bytes, oldest first) that give theirs up so one of `required`
/// bytes fits within `cap` with the rest; None when it alone does not (it is not kept).
fn evictions(held: &[(usize, u64)], required: u64, cap: u64) -> Option<Vec<usize>> {
    if required > cap {
        return None;
    }
    let mut total = required + held.iter().map(|(_, bytes)| bytes).sum::<u64>();
    let mut given_up = Vec::new();
    for &(slot, bytes) in held {
        if total <= cap {
            break;
        }
        total -= bytes;
        given_up.push(slot);
    }
    Some(given_up)
}

impl Engines {
    /// A pass of `rows` rows that began at `started`: if it follows a draft (a decode pass), the
    /// width policy learns its time.
    fn passed(&mut self, rows: usize, started: Instant) {
        if let Some(drafting) = self.drafting.as_mut().filter(|drafting| drafting.on) {
            if std::mem::take(&mut drafting.deciding) {
                drafting.policy.passed(rows, 1e3 * started.elapsed().as_secs_f64());
            }
        }
    }

    /// Flush any deferred trailing tap rows into DSpark's rings.
    fn flush_inject(&mut self) -> Result<(), String> {
        let kept = match self.drafting.as_mut().filter(|drafting| drafting.on) {
            Some(drafting) => std::mem::take(&mut drafting.pending_inject),
            None => 0,
        };
        if kept > 0 {
            self.inject(kept)?;
        }
        Ok(())
    }

    /// DSpark's history after a pass (or a rewind of one): the first `kept` rows of what the last
    /// pass's tap kept, at the positions up to the engine's.
    fn inject(&mut self, kept: usize) -> Result<(), String> {
        let Some(drafting) = self.drafting.as_mut().filter(|drafting| drafting.on) else { return Ok(()) };
        let engine = &mut self.engines[drafting.engine];
        let end = engine.position();
        let kept = kept.min(TAP_ROWS).min(end);
        if kept == 0 {
            return Ok(());
        }
        let positions: Vec<i32> = (end - kept..end).map(|at| at as i32).collect();
        drafting.drafter.inject(&mut engine.beside()?, &positions)
    }

    /// Tests only: draft with DSpark (when it is loaded), or not: the same engines then decode
    /// without drafts of its. Whether it is loaded.
    #[doc(hidden)]
    pub fn draft_with_dspark(&mut self, on: bool) -> bool {
        let Some(drafting) = self.drafting.as_mut() else { return false };
        // (its history is kept only while it is on: turned on, it has none)
        if drafting.on != on {
            drafting.forget();
            drafting.on = on;
        }
        true
    }

    /// Tests only: verify `width` tokens of every DSpark draft (None: as its policy, which times the passes, picks). A sampled
    /// reply is then the same one twice for a seed; with the policy's widths it is not, as they follow the passes' timing.
    #[doc(hidden)]
    pub fn draft_width(&mut self, width: Option<usize>) {
        if let Some(drafting) = self.drafting.as_mut() {
            drafting.fixed_width = width;
        }
    }

    /// Tests only: whether a draft at the position the engines hold would find DSpark's history in its
    /// rings (None: no drafter).
    #[doc(hidden)]
    pub fn dspark_history(&self) -> Option<bool> {
        let drafting = self.drafting.as_ref()?;
        let position = self.engines[drafting.engine].position();
        Some(drafting.drafter.has_history_with(position, drafting.pending_inject))
    }

    /// Tests only: DSpark's draft of `slots` tokens after `anchor` at the held position and its
    /// confidences, whatever its policy (None: no drafter).
    #[doc(hidden)]
    pub fn dspark_probe(&mut self, anchor: u32, slots: usize) -> Result<Option<drafter::Draft>, String> {
        self.flush_inject()?;
        let Some(drafting) = self.drafting.as_mut() else { return Ok(None) };
        let engine = &mut self.engines[drafting.engine];
        let position = engine.position();
        Ok(Some(drafting.drafter.draft(&mut engine.beside()?, self.files, anchor, position, slots)?))
    }

    /// Copy up to `most` floats of the checkpoints' pending rows ([`Engine::snapshot_into`]);
    /// whether none is left. One whose copy fails is given up (the error returned).
    fn finish_checkpoints(&mut self, most: usize) -> Result<bool, String> {
        let mut left = most;
        for slot in 0..self.saved.len() {
            let Some(snapshots) = self.saved[slot].as_mut() else { continue };
            let copied = self.engines.iter_mut().zip(snapshots.iter_mut())
                .try_fold(0, |copied, (engine, snapshot)| Ok::<_, String>(copied + engine.finish_snapshot(snapshot, left - copied)?));
            match copied {
                Ok(copied) => left -= copied,
                Err(error) => {
                    self.saved[slot] = None;
                    self.order.retain(|&held| held != slot);
                    if let Some(drafting) = self.drafting.as_mut() {
                        drafting.rings[slot] = None;
                    }
                    return Err(error);
                }
            }
            if left == 0 {
                break;
            }
        }
        Ok(!self.saved.iter().flatten().flatten().any(Snapshot::pending))
    }

    /// Save every engine's state, the held one's or ([`served::Engines::checkpoint_captured`]) the one the last pass kept at the
    /// captured position, to checkpoint `slot`: room first, the copy after (the budget bounds the host memory at its peak too;
    /// the kept slot, the conversation root's, gives its up last).
    fn save_snapshots(&mut self, slot: usize, captured: bool) -> Result<(), String> {
        // Always clear the target slot (and its DSpark rings) even if the new snapshot exceeds the
        // budget so `Engines::holds(slot)` never reports a stale snapshot from an earlier conversation
        // under the new slot metadata, while leaving all other slots intact when returning early.
        let mut reuse = self.saved[slot].take();
        self.order.retain(|&held| held != slot);
        if let Some(drafting) = self.drafting.as_mut() {
            drafting.rings[slot] = None;
        }
        let required: u64 = self.engines.iter().map(Engine::snapshot_bytes).sum();
        let kept = self.kept.filter(|&kept| kept != slot);
        let held: Vec<(usize, u64)> = self.order.iter().filter(|&&held| Some(held) != kept)
            .chain(kept.iter().filter(|kept| self.order.contains(kept)))
            .map(|&held| (held, self.saved[held].iter().flatten().map(Snapshot::bytes).sum())).collect();
        let Some(given_up) = evictions(&held, required, self.budget) else { return Ok(()) };
        for oldest in given_up {
            let freed = self.saved[oldest].take();
            reuse = reuse.or(freed);
            self.order.retain(|&held| held != oldest);
            if let Some(drafting) = self.drafting.as_mut() {
                drafting.rings[oldest] = None;
            }
        }
        let mut snapshots = reuse.unwrap_or_default();
        snapshots.resize_with(self.engines.len(), Snapshot::default);
        for (engine, snapshot) in self.engines.iter_mut().zip(&mut snapshots) {
            if captured { engine.snapshot_captured_into(snapshot)? } else { engine.snapshot_into(snapshot)? }
        }
        self.flush_inject()?;
        if let Some(drafting) = self.drafting.as_mut() {
            drafting.rings[slot] = None;
            if drafting.on {
                // (a captured state's: the rings as they are, the positions past it forgotten)
                let at = if captured { self.engines[drafting.engine].captured_position() } else { None };
                let mut devices = self.engines[drafting.engine].beside()?;
                drafting.rings[slot] = Some(match at {
                    Some(at) => drafting.drafter.save_rings_before(&mut devices, at)?,
                    None => drafting.drafter.save_rings(&mut devices)?,
                });
            }
        }
        self.saved[slot] = Some(snapshots);
        self.order.push(slot);
        Ok(())
    }

    /// Before a pass of `tokens` more: the pending copies of the checkpoints' rows that the sequence
    /// reaching that far writes over ([`Engine::finish_snapshot_below`]), as after a reset. One whose
    /// copy fails is given up.
    fn finish_checkpoints_below(&mut self, tokens: usize) -> Result<(), String> {
        for slot in 0..self.saved.len() {
            let Some(snapshots) = self.saved[slot].as_mut() else { continue };
            if !snapshots.iter().any(Snapshot::pending) {
                continue;
            }
            let copied = self.engines.iter_mut().zip(snapshots.iter_mut())
                .try_for_each(|(engine, snapshot)| engine.finish_snapshot_below(snapshot, engine.position() + tokens));
            if let Err(error) = copied {
                self.saved[slot] = None;
                self.order.retain(|&held| held != slot);
                if let Some(drafting) = self.drafting.as_mut() {
                    drafting.rings[slot] = None;
                }
                self.hold_pending();
                return Err(error);
            }
        }
        Ok(())
    }

    /// Each engine's kv source rows held out of its expert store as far as the checkpoints still
    /// being copied reach ([`Engine::hold_state`]).
    fn hold_pending(&mut self) {
        for (index, engine) in self.engines.iter_mut().enumerate() {
            let reach = self.saved.iter().flatten().filter_map(|snapshots| snapshots.get(index))
                .filter(|snapshot| snapshot.pending()).map(Snapshot::position).max().unwrap_or(0);
            engine.hold_state(reach);
        }
    }

    /// [`Engines::finish_checkpoints`] of the checkpoints taken above `position` alone: those a sequence
    /// going back to it leaves (the others' rows stay on the devices). One whose copy fails is given up.
    fn finish_checkpoints_above(&mut self, position: usize) -> Result<(), String> {
        for slot in 0..self.saved.len() {
            let Some(snapshots) = self.saved[slot].as_mut() else { continue };
            if snapshots.first().is_none_or(|snapshot| snapshot.position() <= position) {
                continue;
            }
            let copied = self.engines.iter_mut().zip(snapshots.iter_mut())
                .try_for_each(|(engine, snapshot)| engine.finish_snapshot(snapshot, usize::MAX).map(drop));
            if let Err(error) = copied {
                self.saved[slot] = None;
                self.order.retain(|&held| held != slot);
                if let Some(drafting) = self.drafting.as_mut() {
                    drafting.rings[slot] = None;
                }
                return Err(error);
            }
        }
        Ok(())
    }

    /// Tests only: the pass `passes` passes from now that reads logits ends void ([`Engine::void_pass_in`]).
    #[doc(hidden)]
    pub fn void_pass_in(&mut self, passes: usize) {
        if let Some(last) = self.engines.last_mut() {
            last.void_pass_in(passes);
        }
    }

    /// Tests only: copy at most `floats` of the checkpoints' pending rows a step between requests.
    #[doc(hidden)]
    pub fn limit_checkpoint_steps(&mut self, floats: usize) {
        self.step = floats;
    }

    /// Tests only: let the checkpoints take at most `bytes` (a budget too low for one).
    #[doc(hidden)]
    pub fn limit_checkpoints(&mut self, bytes: u64) {
        self.budget = bytes;
    }

    /// Diagnostics: every engine's sequence state ([`Engine::state_on`]) on each of its devices,
    /// engine after engine.
    #[doc(hidden)]
    pub fn state(&mut self) -> Result<Vec<(String, Vec<f32>)>, String> {
        let mut state = Vec::new();
        for (index, engine) in self.engines.iter_mut().enumerate() {
            for device in 0..engine.gpus().count() {
                state.extend(engine.state_on(device)?.into_iter().map(|(name, values)| (format!("engine {index} device {device} {name}"), values)));
            }
        }
        Ok(state)
    }
}

/// What placement settles about DSpark: the engine it sits beside and the experts it keeps.
struct DsparkPlan {
    engine: usize,
    resident: [usize; 3],
}

/// Whether an environment variable turns something off (set to 0).
fn off(name: &str) -> bool {
    std::env::var_os(name).is_some_and(|value| value == "0")
}

/// DS41_DSPARK_WIDTH=N (1 to 3): every DSpark draft verifies N of its tokens, not as many as its policy picks, and
/// drafts on through what would be the policy's pauses (to measure the policy against a fixed width on a served model).
fn fixed_width() -> Option<usize> {
    std::env::var("DS41_DSPARK_WIDTH").ok().and_then(|value| value.trim().parse().ok()).filter(|width| (1..MAX_SLOTS).contains(width))
}

/// DSpark's file, opened and authenticated, when the model's drafter is pinned, lies in its directory
/// ([`bundle::dspark_in`]) and can sit beside an engine: DS41_DSPARK=0 leaves it out, and so does
/// DS41_DRAFTS=0 (no verify passes to draft for). Its layout is checked against the model's.
fn open_dspark(root: &Path, id: bundle::Id, data_dir: &Path, target: &Pinned, groups: &[(Vec<usize>, std::ops::Range<usize>)], vram: &dyn Fn(usize) -> u64)
               -> Result<Option<(Pinned, DsparkPlan)>, String> {
    if off("DS41_DSPARK") || off("DS41_DRAFTS") {
        return Ok(None);
    }
    let Some((source, path)) = bundle::dspark_in(root, id)? else { return Ok(None) };
    let (first, last) = (TAP_LAYERS[0], TAP_LAYERS[TAP_LAYERS.len() - 1]);
    let Some(engine) = groups.iter().position(|(_, range)| range.start <= first && range.end > last) else {
        eprintln!("Straydog DSpark: layers {first}-{last} are split between engines: no drafter");
        return Ok(None);
    };
    if !drafter::splits(groups[engine].0.len()) {
        eprintln!("Straydog DSpark: it does not split among {} GPUs: no drafter", groups[engine].0.len());
        return Ok(None);
    }
    let directory = path.parent().ok_or("the DSpark drafter has no directory")?;
    let files = Pinned::open(directory, data_dir, &source.pins()).map_err(|error| format!("DSpark drafter: {error}"))?;
    Dspark::from_headers(&files.header, &target.header).map_err(|error| format!("DSpark drafter: {error}"))?;
    let resident = drafter::resident_counts(groups[engine].0.iter().map(|&device| vram(device)).sum())?;
    Ok(Some((files, DsparkPlan { engine, resident })))
}

/// DSpark onto its engine's devices (the engine's feature tap on, before its first pass), its
/// VRAM held to what placement counted ([`drafter::footprint`]).
fn load_dspark(draft: &Pinned, plan: &DsparkPlan, engine: &mut Engine<'static, Pinned>, target: &Pinned, vocabulary: usize)
               -> Result<Drafter, String> {
    let allocated = |engine: &Engine<'static, Pinned>| -> Result<Vec<u64>, String> {
        engine.gpus().map(|gpu| Ok(gpu.info()?["allocated_bytes"].as_u64().unwrap_or(0))).collect()
    };
    let started = Instant::now();
    let before = allocated(engine)?;
    engine.enable_tap()?;
    let drafter = Drafter::load(&mut engine.beside()?, draft, target, vocabulary, plan.resident, drafter::ranking_for(&draft.header))?;
    let used: Vec<u64> = allocated(engine)?.iter().zip(&before).map(|(after, before)| after - before).collect();
    let planned: Vec<u64> = (0..used.len()).map(|index| drafter::footprint(index, used.len(), vocabulary, plan.resident)).collect();
    let mib = |bytes: u64| bytes as f64 / (1u64 << 20) as f64;
    eprintln!("Straydog DSpark: {:?} experts a stage, {:?} MiB a GPU (planned {:?}), loaded in {:.1} s",
              plan.resident, used.iter().map(|&bytes| mib(bytes).round()).collect::<Vec<_>>(),
              planned.iter().map(|&bytes| mib(bytes).round()).collect::<Vec<_>>(), started.elapsed().as_secs_f64());
    // (what it took within a few MiB of what was counted, alignment aside; more is the runtime's reserve's)
    if used.iter().zip(&planned).any(|(used, planned)| *used > planned + (8 << 20)) {
        eprintln!("Straydog DSpark took more VRAM than placement counted: the runtime's reserve holds the difference");
    }
    Ok(drafter)
}

/// Layer ranges, one per device, splitting where no layer reads an earlier part's compressed rows
/// and balancing the dense bytes (the head with the last part) in proportion to the budgets.
fn split(hp: &Hparams, dense: &[u64], head: u64, budgets: &[u64]) -> Result<Vec<std::ops::Range<usize>>, String> {
    let layers = hp.layers.len();
    let valid = |at: usize| {
        hp.layers[at..].iter().all(|plan| plan.compressed.is_none_or(|c| c.kv_source >= at && c.index_source >= at))
    };
    let cuts: Vec<usize> = (1..layers).filter(|&at| valid(at)).collect();
    let load = |range: std::ops::Range<usize>| dense[range.clone()].iter().sum::<u64>() + if range.end == layers { head } else { 0 };
    served::split_layers(layers, &cuts, &load, budgets).ok_or_else(|| format!("DeepSeek-V4.1 cannot be split across {} GPUs", budgets.len()))
}

/// The prefill batches placement chooses among when none is asked for, largest first.
const AUTO_BATCHES: [usize; 6] = [8192, 4096, 2048, 1024, 512, 256];
/// Wider batches for a card of at least [`WIDE_BUDGET`]. A batch streams nearly every expert over the bus whatever its rows, so a long
/// prompt takes fewer of those trips, and between long passes its buffers are lent to the expert store, so decode keeps its slots: two
/// R9700s, which take 16384: 6064 -> 6059 slots; a 45K prompt's first token 30.8 -> 27.5 s, a 20K one's 14.6 -> 11.9 s, the same replies.
const WIDE_BATCHES: [usize; 2] = [32768, 16384];
const WIDE_BUDGET: u64 = 24 << 30;
/// From this budget, the widest batch may take half of it: two R9700s (30.5 GiB a GPU), whose buffers of 32768 rows outgrow a third,
/// read a cold 94,851-token document in 58.3 s against 60.6 s in passes of 16384 and a 79,160-token one in 44.7 against 52.3 s
/// (expert reads from VRAM and the host tier halved: 125K against 249K and 125K against 209K), with 5076 slots between passes
/// against 5106 (2026-11-21).
const WIDEST_BUDGET: u64 = 28 << 30;

/// The largest batch whose pass buffers (`per_row` bytes a row, and a few rows of a pass's own) take no more than a third of a GPU's
/// `budget` ([`WIDE_BATCHES`]; the widest half of it from [`WIDEST_BUDGET`]) or an eighth of it ([`AUTO_BATCHES`]); the least when
/// none does.
fn auto_batch(budget: u64, per_row: u64) -> usize {
    let bytes = |batch: usize| (batch + OWN_ROWS.min(batch)) as u64 * per_row.max(1);
    if budget >= WIDEST_BUDGET && bytes(WIDE_BATCHES[0]) <= budget / 2 {
        return WIDE_BATCHES[0];
    }
    if budget >= WIDE_BUDGET {
        if let Some(batch) = WIDE_BATCHES.into_iter().find(|&batch| bytes(batch) <= budget / 3) {
            return batch;
        }
    }
    AUTO_BATCHES.into_iter().find(|&batch| bytes(batch) <= budget / 8).unwrap_or(AUTO_BATCHES[AUTO_BATCHES.len() - 1])
}

/// A context the model is served with: within [`super::CONTEXT_LIMIT`], and no more than the first
/// shard's header declares (`deepseek41.context_length`) when it declares one, the context its
/// rope scaling was made for.
fn check_context(context: usize, declared: Option<u64>) -> Result<(), String> {
    if !(1..=super::CONTEXT_LIMIT).contains(&context) {
        return Err(format!("Straydog context {context} must be between 1 and {} tokens for DeepSeek-V4.1", super::CONTEXT_LIMIT));
    }
    match declared {
        Some(declared) if context as u64 > declared => {
            Err(format!("Straydog context {context} is above the {declared} tokens this DeepSeek-V4.1 bundle declares"))
        }
        _ => Ok(()),
    }
}

fn layer_of(name: &str) -> Option<usize> {
    name.strip_prefix("blk.")?.split('.').next()?.parse().ok()
}

/// Open and authenticate the pinned bundle in `root` (trees from `data_dir`) and place it.
/// `progress` gets (stage, done, total).
pub fn place(root: &Path, id: bundle::Id, data_dir: &Path, settings: &Settings,
             progress: &(dyn Fn(&str, u64, u64) + Sync)) -> Result<Model, String> {
    let started = Instant::now();
    let mut pins = bundle::on_demand(id)?;
    // The vision encoder, when its file is there (the model reads no images without it).
    if let Some(vision) = bundle::vision_source(id)?.filter(|vision| root.join(&vision.asset.name).is_file()) {
        pins.sidecars.push(bundle::Sidecar { asset: vision.asset, verity: vision.verity, architecture: bundle::VISION_ARCHITECTURE.into() });
    }
    let mut files = Pinned::open(root, data_dir, &pins)?;
    check_context(settings.context, files.header.declared_context)?;
    // A row read may otherwise fetch a cold 4 KiB proof for its 4 KiB data. Keep the leaves
    // before expert arenas are pinned, bounded by both the host plan and current headroom.
    // An explicitly sized expert tier is left as given; a mapping-only row table stays as given.
    let proof_budget = if settings.host_expert_bytes.is_none() && settings.row_cache_bytes > 0 {
        (settings.host_memory_bytes / 64).min(1 << 30).min(crate::host::prefetch_available_bytes() / 8)
    } else { 0 };
    let saving = Instant::now();
    let row_proofs = files.preload_row_proofs(proof_budget)?;
    if row_proofs > 0 {
        eprintln!("Straydog row proofs: {} MiB checked and kept in host memory in {:.2} s", row_proofs >> 20, saving.elapsed().as_secs_f64());
    }
    files.cache_tables(settings.row_cache_bytes)?;
    let open_seconds = started.elapsed().as_secs_f64();
    let expert_keep = match super::ranking_1214::expert_keep_env()? {
        Some(count) => {
            if !super::ranking_1214::is_1214_header(&files.header) {
                return Err("STRAYDOG_EXPERT_KEEP is supported only on DeepSeek-V4.1-Flash-1214".into());
            }
            let table = super::ranking_1214::ExpertKeep::new(count)?
                .with_penalty(super::ranking_1214::expert_keep_penalty_env()?)?;
            Some(std::sync::Arc::new(table))
        }
        None => None,
    };
    let hp = Hparams::from_model(&files.header, &files)?;
    let active_experts = expert_keep.as_ref().map_or(hp.experts, |keep| keep.keep());
    let checkpoints = checkpoint_budget(&hp, settings.context);
    let layers = hp.layers.len();
    // Per layer: the routed experts' bytes, and the resident bytes kept whole on every device
    // and divided among an engine's devices; the same for the head.
    let (mut expert_bytes, mut whole, mut parted) = (vec![0u64; layers], vec![0u64; layers], vec![0u64; layers]);
    let (mut head_whole, mut head_parted) = (0u64, 0u64);
    for (name, bytes) in files.tensor_bytes() {
        match layer_of(name) {
            // (Engram's tables are read a row at a time, never resident; the image routing biases are read with the first image)
            _ if crate::pinned::gathered(name) || name.ends_with(".exp_probs_b_vl.bias") => {}
            Some(layer) if layer < layers && name.ends_with("_exps.weight") => expert_bytes[layer] += bytes,
            Some(layer) if layer < layers && divided(name) => parted[layer] += bytes,
            Some(layer) if layer < layers => whole[layer] += bytes,
            _ if name.starts_with("output") && divided(name) => head_parted += bytes,
            _ if name.starts_with("output") => head_whole += bytes,
            _ => {}
        }
    }
    // The engines: their devices and layers.
    let groups: Vec<(Vec<usize>, std::ops::Range<usize>)> = match settings.split_mode {
        SplitMode::Experts => vec![(settings.devices.clone(), 0..layers)],
        SplitMode::Layer => {
            let dense: Vec<u64> = whole.iter().zip(&parted).map(|(a, b)| a + b).collect();
            let ranges = split(&hp, &dense, head_whole + head_parted, &settings.vram_bytes)?;
            settings.devices.iter().zip(ranges).map(|(&device, range)| (vec![device], range)).collect()
        }
    };
    // The prefill batch: as asked, or (0) the largest of AUTO_BATCHES whose pass buffers take no
    // more than an eighth of the least GPU budget. A pass reads the experts the VRAM does not hold
    // from the host tier whatever its rows: a layer's experts over 4096 rows computed in ~16 ms
    // against ~40 ms of copies, over 8192 in ~30 ms. A cold 70K-token prompt on two R9700s took
    // 62-89 s in passes of 4096, 48-57 s in 8192 and 88 s in 16384 (whose Engram rows outgrew the
    // row cache, and whose host buffers the free memory).
    let batch = if settings.batch > 0 {
        settings.batch
    } else {
        let budget = settings.vram_bytes.iter().copied().min().unwrap_or(0);
        let per_row = groups.iter().map(|(devices, range)| pass_row_bytes(&hp, devices.len(), range.clone())).max().unwrap_or(1);
        auto_batch(budget, per_row)
    };
    // DSpark, when its file is there and the settings do not say draft_max = 0: opened (and its layout
    // checked against the model's), and the VRAM it takes counted with the engine it sits beside.
    let device_vram = |device: usize| settings.devices.iter().position(|&other| other == device).map_or(0, |at| settings.vram_bytes[at]);
    let dspark = if settings.drafts { open_dspark(root, id, data_dir, &files, &groups, &device_vram)? } else { None };
    let (mut dspark_files, mut dspark_plan) = match dspark {
        Some((files, plan)) => (Some(files), Some(plan)),
        None => (None, None),
    };
    // The largest of the engine's layers' experts, each device holding its rows of it (whole
    // 256-byte units, as the store lays them out): the store takes VRAM as so many of these.
    let slot_bytes = |(devices, range): &(Vec<usize>, std::ops::Range<usize>)| {
        let largest = range.clone().map(|layer| expert_bytes[layer] / hp.experts as u64).max().unwrap_or(1).max(1);
        (largest / devices.len() as u64).next_multiple_of(256) * devices.len() as u64
    };
    // The sequence state of an engine's layers, on each of its devices: window rings (F32), each
    // kv source's compressed rows and keys (BF16), and a batch's new ones in F32 before rounding.
    let state = |range: &std::ops::Range<usize>| -> u64 {
        let ring = (hp.window + batch.min(ATTENTION_ROWS)) * hp.head_dim * 4 * range.len();
        let sources: Vec<usize> = hp.layers.iter().enumerate().filter(|(layer, _)| range.contains(layer))
            .filter_map(|(layer, plan)| plan.compressed.filter(|c| c.kv_source == layer))
            .map(|c| (settings.context / c.ratio + 1) * (hp.head_dim + hp.index_dim) * 2).collect();
        let staging = if sources.is_empty() { 0 } else { (batch.min(ATTENTION_ROWS) + 2) * (hp.head_dim + hp.index_dim) * 4 };
        (ring + sources.iter().sum::<usize>() + staging) as u64
    };
    // Capacity-planning bytes per layer: keep `slot_bytes` (per-expert size) divided by full `hp.experts`,
    // while scaling total/group budgets and VRAM caps by `active_experts`.
    let active_expert_bytes: Vec<u64> = expert_bytes.iter()
        .map(|&bytes| (bytes as u128 * active_experts as u128 / hp.experts.max(1) as u128) as u64)
        .collect();
    let total_experts: u64 = active_expert_bytes.iter().sum();
    // Per engine: the experts its devices hold in VRAM together (each device its rows of every
    // one), from what each device has left after its resident share, state and work buffers.
    // An engine's budget: the least of its devices' (its devices hold equal shares).
    let budget = |devices: &[usize]| devices.iter()
        .map(|device| settings.vram_bytes[settings.devices.iter().position(|other| other == device).unwrap()]).min().unwrap_or(0);
    let mut slots = Vec::new();
    for (index, group) in groups.iter().enumerate() {
        let (devices, range) = group;
        let vram = budget(devices);
        let parts = devices.len() as u64;
        let head = if range.end == layers { head_whole + head_parted.div_ceil(parts) } else { 0 };
        let resident: u64 = range.clone().map(|layer| whole[layer] + parted[layer].div_ceil(parts)).sum::<u64>() + head;
        // a pass of up to the batch's rows, layer by layer: its buffers of every row (in the arena
        // lent to the expert store between long passes), and a few rows' own
        let has_vision = index == 0 && files.tensor_shape("vision.patch_embed.proj.weight").is_ok();
        let arena_min = if has_vision { super::engine::VISION_ARENA_MIN } else { 0 };
        let rows = ((batch + OWN_ROWS.min(batch)) as u64 * pass_row_bytes(&hp, devices.len(), range.clone())).max(arena_min);
        // Reserved on each device, so it comes out of that device's expert slots.
        let expansions = if settings.half_gemm { EXPANSIONS } else { 0 };
        // (and the index scores of a pass's rows over the whole context: lent to the store past what a pass
        // reaches, as the pass buffers are, but taken from the card like them)
        let scores = score_bytes(batch.min(ATTENTION_ROWS), settings.context);
        let work_fixed = work_fixed_bytes(&hp, batch.min(ATTENTION_ROWS), devices.len(), range.end == layers);
        let fixed_base = resident + state(range) + rows + work_fixed + scores + SCRATCH + expansions + RESERVE;
        let dspark_cost = if let Some(plan) = dspark_plan.as_mut().filter(|plan| plan.engine == index) {
            let cost = drafter::footprint(0, devices.len(), hp.vocabulary, plan.resident);
            if fixed_base.saturating_add(cost) <= vram {
                cost
            } else {
                let min_cost = drafter::footprint(0, devices.len(), hp.vocabulary, [0, 0, 0]);
                if fixed_base.saturating_add(min_cost) <= vram {
                    eprintln!("Straydog DSpark: reduced resident experts from {:?} to [0, 0, 0] to fit {:.1} GiB VRAM on GPU {devices:?}",
                              plan.resident, vram as f64 / (1u64 << 30) as f64);
                    plan.resident = [0, 0, 0];
                    min_cost
                } else {
                    eprintln!("Straydog DSpark: left out to fit within {:.1} GiB VRAM on GPU {devices:?}",
                              vram as f64 / (1u64 << 30) as f64);
                    dspark_plan = None;
                    dspark_files = None;
                    0
                }
            }
        } else {
            0
        };
        let fixed = fixed_base + dspark_cost;
        let free = vram.checked_sub(fixed)
            .ok_or_else(|| format!("DeepSeek-V4.1 layers {range:?} need more than {:.1} GiB of VRAM on GPU {devices:?}", vram as f64 / (1u64 << 30) as f64))?;
        // Each device's share of an expert is 1/parts of a slot: free / share experts.
        let held = (free / (slot_bytes(group) / parts)) as usize;
        slots.push(held.min(range.len() * active_experts) / devices.len() * devices.len());
    }
    let in_vram: u64 = groups.iter().zip(&slots).map(|(group, &slots)| slots as u64 * slot_bytes(group)).sum();
    // (planned, the tier leaves the checkpoints their host memory; it may hold more than the
    // experts VRAM lacks: a long pass takes the slots lent to the store back and streams its
    // experts through VRAM while the tier keeps theirs, and a tier of just the rest dropped ~1300
    // experts an agent's turn, to read them from the drive the next)
    let host = match settings.host_expert_bytes {
        Some(_) => served::host_tier(settings, total_experts.saturating_sub(in_vram)),
        None => served::host_tier(settings, u64::MAX).saturating_sub(checkpoints + row_proofs).min(total_experts),
    };
    // (the vision encoder's tensors are read with the first image, not at the start)
    let whole_bytes = files.whole_bytes(|name| !["vision.", "aligner.", "image_", "layers."].iter().any(|prefix| name.starts_with(prefix))
                                               && !name.ends_with(".exp_probs_b_vl.bias"))
        + dspark_files.as_ref().map_or(0, |files| files.whole_bytes(|_| true));
    let files: &'static Pinned = Box::leak(Box::new(files));
    let placed = Instant::now();
    let state_bytes = groups.iter().map(|(devices, range)| state(range) * devices.len() as u64).sum();
    // The page-locked host tier is shared out by the engines' expert bytes, then among an
    // engine's devices (each keeps its rows).
    let group_experts: Vec<u64> = groups.iter().map(|(_, range)| active_expert_bytes[range.clone()].iter().sum()).collect();
    let loading = std::sync::atomic::AtomicBool::new(true);
    eprintln!("Straydog DeepSeek prompt-pass products: {}; passes below 8 rows F32, up to four rows GEMV",
              if settings.half_gemm { "FP16 inputs/weights, F32 sums/output" } else { "FP32" });
    if let Some(keep) = &expert_keep {
        let mode = match keep.penalty() {
            Some(delta) => format!(", soft penalty -{delta}"),
            None => ", hard mask".to_string(),
        };
        eprintln!("Straydog DeepSeek expert keep: {}/{} per layer (ranking {}{mode})", keep.keep(), hp.experts, keep.table_id());
    }
    let (engines, drafter) = std::thread::scope(|scope| {
        // The dense weights verify as the engines take them: their bytes are the progress.
        scope.spawn(|| {
            while loading.load(std::sync::atomic::Ordering::Relaxed) {
                progress("load", files.verified_bytes() + dspark_files.as_ref().map_or(0, Pinned::verified_bytes), whole_bytes);
                std::thread::sleep(std::time::Duration::from_millis(250));
            }
        });
        let mut engines = Vec::new();
        // (the host tiers fill once the dense weights are in: see experts::hold_host_pinning)
        let hold = crate::experts::hold_host_pinning();
        let result = (|| {
            for ((devices, range), (&slots, &experts)) in groups.iter().zip(slots.iter().zip(&group_experts)) {
                let share = (host as u128 * experts as u128 / total_experts.max(1) as u128 / devices.len() as u128) as u64;
                if host > 0 && share == 0 {
                    return Err("expert host budget is too small for every layer group".to_string());
                }
                let engine_settings = EngineSettings {
                    context: settings.context,
                    rows: batch,
                    batch: batch.min(ATTENTION_ROWS),
                    expert_slots: slots / devices.len(),
                    host_expert_bytes: share,
                    scratch_bytes: SCRATCH,
                    half_gemm: settings.half_gemm,
                    layers: range.clone(),
                    expert_keep: expert_keep.clone(),
                };
                engines.push(Engine::new(hp.clone(), files, devices, budget(devices), engine_settings)?);
            }
            // DSpark beside its engine (its tensors verify as it takes them)
            let drafter = match (&dspark_files, &dspark_plan) {
                (Some(draft), Some(plan)) => Some(load_dspark(draft, plan, &mut engines[plan.engine], files, hp.vocabulary)?),
                _ => None,
            };
            Ok::<_, String>(drafter)
        })();
        drop(hold);
        loading.store(false, std::sync::atomic::Ordering::Relaxed);
        result.map(|drafter| (engines, drafter))
    })?;
    let drafting = match (dspark_files, dspark_plan, drafter) {
        (Some(files), Some(plan), Some(drafter)) => Some(Drafting {
            drafter, policy: Policy::default(), engine: plan.engine, resident: plan.resident, on: true, deciding: false, drafted: false,
            pending_inject: 0, fixed_width: fixed_width(), rings: (0..checkpoint_slots()).map(|_| None).collect(),
            _files: files,
        }),
        _ => None,
    };
    let place_seconds = placed.elapsed().as_secs_f64();
    let (planned, staging, pinned) = engines.iter().map(Engine::expert_host_memory)
        .fold((0, 0, 0), |sum, value| (sum.0 + value.0, sum.1 + value.1, sum.2 + value.2));
    if host > 0 && planned > host {
        return Err(format!("expert host pin plan {planned} exceeds budget {host}"));
    }
    let gib = (1u64 << 30) as f64;
    eprintln!("host tier: budget {:.3} GiB; planned limit {:.3} GiB (minimum staging {:.3} GiB included); pinned at placement {:.3} GiB",
              host as f64 / gib, planned as f64 / gib, staging as f64 / gib, pinned as f64 / gib);
    // (place's steps, each engine's: the wait before a server starts)
    let startup: Vec<(String, f64)> = engines.iter().flat_map(|engine| engine.startup.iter().cloned()).collect();
    let card = served::card(&files.header)?;
    let end = files.header.metadata.get("tokenizer.ggml.eos_token_id").and_then(|value| value.integer())
        .and_then(|id| u32::try_from(id).ok()).ok_or("GGUF tokenizer.ggml.eos_token_id is missing")?;
    let placement = json!({
        "split_mode": match settings.split_mode { SplitMode::Experts => "experts", SplitMode::Layer => "layer" },
        "layers": groups.iter().map(|(_, range)| [range.start, range.end]).collect::<Vec<_>>(),
        "devices": groups.iter().map(|(devices, _)| devices.clone()).collect::<Vec<_>>(),
        "expert_slots": engines.iter().map(|engine| engine.expert_capacity().0).collect::<Vec<_>>(),
        "host_expert_slots": engines.iter().map(|engine| engine.expert_capacity().1).collect::<Vec<_>>(),
        "expert_vram_bytes": groups.iter().zip(&slots).map(|(group, &slots)| slots as u64 * slot_bytes(group)).collect::<Vec<_>>(),
        "host_expert_bytes": host,
        "expert_bytes": total_experts,
        "prefill_batch_size": batch,
        "dspark": drafting.as_ref().map(|drafting| json!({"engine": drafting.engine, "resident": drafting.resident})),
        "expert_keep": expert_keep.as_ref().map(|keep| {
            let (cold_pool, cold_pool_floor) = engines.iter().map(Engine::expert_cold_capacity)
                .fold((0, 0), |sum, value| (sum.0 + value.0, sum.1 + value.1));
            json!({
                "keep": keep.keep(),
                "table": keep.table_id(),
                "cold_pool": cold_pool,
                "cold_pool_floor": cold_pool_floor,
            })
        }),
    });
    // (where a reply's generation prompt begins, and a user message: the states before them, and
    // before a prompt's first user message, are checkpointed)
    let special = |text: &str| files.header.metadata.get("tokenizer.ggml.tokens").and_then(|tokens| tokens.array())
        .and_then(|tokens| tokens.iter().position(|token| token.text() == Some(text)))
        .map(|id| id as u32);
    let (turn_start, root_end) = (special("<｜Assistant｜>"), special("<｜User｜>"));
    let drafts = std::env::var_os("DS41_DRAFTS").is_none_or(|value| value != "0");
    let verify_rows = if drafts { engines.iter().map(Engine::verify_rows).min().unwrap_or(1) } else { 1 };
    Ok(Session::new(Placed {
        engines: Engines { engines, devices_per_expert: groups[0].0.len(), verify_rows,
                           saved: (0..checkpoint_slots()).map(|_| None).collect(), order: Vec::new(), kept: None,
                           budget: checkpoints, marked: Vec::new(), step: CHECKPOINT_STEP, files, drafting, vision_read: false },
        files, vocabulary: hp.vocabulary, layers, experts: hp.experts, context: settings.context, batch,
        end: vec![end], turn_start, root_end, card, placement, state_bytes,
        load_seconds: [("open".to_string(), open_seconds), ("read and place".to_string(), place_seconds)].into_iter().chain(startup).collect(),
    }))
}

#[cfg(test)]
mod tests {
    use super::super::engine::snapshot_bytes;
    use super::super::{Compressed, Gating, Layer, Rope};
    use super::*;

    /// DeepSeek-V4.1's 40 layers as the checkpoints see them: a window of 128, rows of 512 and index keys of 128, the first two layers
    /// of the window alone, and the kv sources 2, 8 and 14 at ratio 2 and 20 at ratio 1 (the layers after each reading its rows).
    fn hparams() -> Hparams {
        let layers = (0..40).map(|layer| {
            let source = [2, 8, 14, 20].into_iter().rev().find(|&source| layer >= source);
            let compressed = source.map(|kv_source| Compressed { ratio: if kv_source == 20 { 1 } else { 2 }, kv_source, index_source: kv_source });
            Layer { compressed, engram: None, clamp_routed: 0.0, clamp_shared: 0.0 }
        }).collect();
        let rope = Rope { base: 10000.0, yarn: None };
        Hparams {
            vocabulary: 1, width: 1, heads: 1, head_dim: 512, rope_dims: 64, q_rank: 1, out_groups: 1, out_rank: 1, window: 128, norm_eps: 1e-6,
            experts: 1, experts_used: 1, expert_ff: 1, shared_experts: 0, gating: Gating::Softmax, route_scale: 1.0, route_normalize: false,
            index_heads: 64, index_dim: 128, index_top_k: 512, candidates: None, hc: 1, sinkhorn_iterations: 1, hc_eps: 1e-6,
            compressed_rope: rope.clone(), rope, engram: None, layers,
        }
    }

    /// A checkpoint at the full 262144-token context (DeepSeek-V4.1's 40 layers, sources 2, 8, 14
    /// at ratio 2 and 20 at ratio 1) fits the budget: the oldest give theirs up for it, no more.
    /// One over the budget alone is not taken, and none given up for it.
    #[test]
    fn a_full_context_checkpoint_fits_and_one_over_the_budget_is_not_taken() {
        let position = 262_144;
        let groups = [position / 2, position / 2, position / 2, position];
        let full = snapshot_bytes(position, 128, 40, 512, 128, &groups, position);
        // (the compressed rows and index keys BF16: 0.85 GB)
        assert!(full > 768 << 20 && full < 1 << 30, "{full}");
        let held = [(0, 700 << 20), (1, 300 << 20), (2, 300 << 20)];
        assert_eq!(evictions(&held, full, CHECKPOINT_BYTES), Some(vec![0]));
        let small = snapshot_bytes(4096, 128, 40, 512, 128, &[2048, 2048, 2048, 4096], 4096);
        assert!(small < 64 << 20, "{small}");
        assert_eq!(evictions(&held, small, CHECKPOINT_BYTES), Some(vec![]));
        assert_eq!(evictions(&held, 1400 << 20, CHECKPOINT_BYTES), Some(vec![0]));
        assert_eq!(evictions(&held, CHECKPOINT_BYTES, CHECKPOINT_BYTES), Some(vec![0, 1, 2]));
        assert_eq!(evictions(&held, CHECKPOINT_BYTES + 1, CHECKPOINT_BYTES), None);
    }

    /// The checkpoints' budget is 2 GiB up to a context of 262144 tokens, so that today's servers are as they were, and grows with the
    /// context beyond: room for two full-context checkpoints, ~3.4 GB each at 1048576 tokens, which 2 GiB would not hold past ~660K.
    #[test]
    fn the_checkpoint_budget_follows_the_context() {
        let hp = hparams();
        // (the same count as the full-context checkpoint above, from the layers)
        let position = 262_144;
        let groups = [position / 2, position / 2, position / 2, position];
        assert_eq!(full_snapshot_bytes(&hp, position), snapshot_bytes(position, 128, 40, 512, 128, &groups, position));
        for context in [1, 4096, 32_768, 131_072, 262_144] {
            assert_eq!(checkpoint_budget(&hp, context), 2 << 30, "{context}");
        }
        let full = full_snapshot_bytes(&hp, 1_048_576);
        assert!(full > 3_300_000_000 && full < 3_450_000_000, "{full}");
        let budget = checkpoint_budget(&hp, 1_048_576);
        assert_eq!(budget, 2 * full);
        assert!(budget > 6 << 30 && budget < 7 << 30, "{budget}");
        // (more context, never less budget; 2 GiB held one checkpoint alone up to ~660K)
        let contexts = [262_144, 300_000, 400_000, 524_288, 786_432, 1_048_576];
        assert!(contexts.windows(2).all(|pair| checkpoint_budget(&hp, pair[0]) <= checkpoint_budget(&hp, pair[1])));
        assert!(full_snapshot_bytes(&hp, 660_000) < CHECKPOINT_BYTES && full_snapshot_bytes(&hp, 680_000) > CHECKPOINT_BYTES);
        assert!(contexts.iter().all(|&context| full_snapshot_bytes(&hp, context) < checkpoint_budget(&hp, context)));
    }

    /// At 1048576 tokens a full checkpoint is taken: with the oldest given up when room is needed, as at 262144, and where 2 GiB took none.
    #[test]
    fn a_full_checkpoint_at_a_million_tokens_fits_its_budget() {
        let hp = hparams();
        let full = full_snapshot_bytes(&hp, 1_048_576);
        let budget = checkpoint_budget(&hp, 1_048_576);
        assert_eq!(evictions(&[], full, CHECKPOINT_BYTES), None, "2 GiB held none");
        assert_eq!(evictions(&[], full, budget), Some(vec![]));
        // the previous turn's, as large, stays while this turn's is taken; a small one beside them makes the oldest give up
        let held = [(0, full), (1, 300 << 20)];
        assert_eq!(evictions(&held[..1], full, budget), Some(vec![]));
        assert_eq!(evictions(&held, full, budget), Some(vec![0]));
        assert_eq!(evictions(&[(0, 300 << 20), (1, full), (2, 300 << 20)], full, budget), Some(vec![0, 1]));
        assert_eq!(evictions(&held, budget, budget), Some(vec![0, 1]));
        assert_eq!(evictions(&held, budget + 1, budget), None);
    }

    /// The index scores of a pass's rows span the whole context, so placement counts them with the rest a device holds:
    /// 256 MiB a device at 262144 tokens, 1 GiB at 1048576 (a gigabyte the expert slots had counted as theirs).
    #[test]
    fn the_index_scores_grow_with_the_context() {
        assert_eq!(score_bytes(ATTENTION_ROWS, 262_144), (256 << 20) + 1024);
        assert_eq!(score_bytes(ATTENTION_ROWS, 1_048_576), (1 << 30) + 1024);
        assert_eq!(score_bytes(ATTENTION_ROWS.min(64), 4096), 64 * 4097 * 4);
    }

    /// A context up to the model's 1048576 is served when the bundle declares as much (or does not say); one above the
    /// bundle's declaration, above the model's, or of nothing is refused.
    #[test]
    fn a_context_above_what_the_bundle_declares_is_refused() {
        const DECLARED: Option<u64> = Some(1_048_576);
        assert_eq!(check_context(262_144, DECLARED), Ok(()));
        assert_eq!(check_context(1_048_576, DECLARED), Ok(()));
        assert_eq!(check_context(1_048_576, None), Ok(()));
        assert!(check_context(1_048_577, DECLARED).unwrap_err().contains("must be between 1 and 1048576"));
        assert!(check_context(1_048_577, None).is_err() && check_context(0, DECLARED).is_err());
        // (a bundle that declares less holds the context to that)
        assert_eq!(check_context(131_072, Some(131_072)), Ok(()));
        let error = check_context(131_073, Some(131_072)).unwrap_err();
        assert!(error.contains("131073") && error.contains("above the 131072 tokens"), "{error}");
    }

    /// With 0.32 MB a row, 32768 rows are chosen for a 31 GiB budget, 16384 for 24 GiB, 8192 below that,
    /// fewer on a 16 GiB card, and the least where nothing fits; with 0.4 MB a row, 32768 for an R9700's 30.5 GiB (half of
    /// it) but not for 27 GiB (a third).
    #[test]
    fn the_prefill_batch_is_the_largest_whose_buffers_fit_their_share_of_the_budget() {
        const GIB: u64 = 1 << 30;
        assert_eq!(auto_batch(61 * GIB / 2, 400_000), 32768);
        assert_eq!(auto_batch(27 * GIB, 400_000), 16384);
        let per_row = 320_000;
        assert_eq!(auto_batch(31 * GIB, per_row), 32768);
        assert_eq!(auto_batch(24 * GIB, per_row), 16384);
        assert_eq!(auto_batch(22 * GIB, per_row), 8192);
        assert_eq!(auto_batch(16 * GIB, per_row), 4096);
        assert_eq!(auto_batch(8 * GIB, per_row), 2048);
        assert_eq!(auto_batch(GIB, per_row), 256);
    }

    #[test]
    fn work_fixed_bytes_counts_shard_batch_buffers() {
        let mut hp = hparams();
        hp.width = 5120;
        hp.heads = 64;
        hp.q_rank = 1536;
        hp.out_groups = 16;
        hp.out_rank = 256;
        hp.experts = 256;
        hp.experts_used = 8;
        hp.expert_ff = 2048;
        hp.hc = 4;
        hp.vocabulary = 129_280;
        let bytes = work_fixed_bytes(&hp, ATTENTION_ROWS, 1, true);
        // Attention Q/O (64 MiB) + Engram/HC/experts/head (~60+ MiB) should be in the 100..200 MiB band.
        assert!(bytes > (100 << 20) && bytes < (200 << 20), "bytes={bytes}");
    }
}
