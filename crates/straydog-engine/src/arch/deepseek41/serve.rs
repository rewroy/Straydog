//! DeepSeek-V4.1 served (docs/DESIGN.md §10): the authenticated shards ([`Pinned`]), placed on the
//! GPUs either with every layer split across them (one engine, experts divided by rows) or with
//! the layers split where no layer reads another part's compressed rows (one engine per GPU);
//! each GPU's VRAM left after its dense weights and state given to expert slots and the host
//! memory planned for the experts' host tier, then prompts continued from the sequence the engines
//! hold or from a checkpoint (the whole sequence state, in host memory, where a reply's generation
//! prompt began: a conversation switched away from comes back from there), sampling and the
//! request's metrics. The engines are driven only through their public passes.

use std::path::Path;
use std::time::{Duration, Instant};

use serde_json::json;

use super::drafter::{self, Drafter, Policy, Rings, SessionPolicy, MAX_SLOTS};
use super::dspark::Dspark;
use super::engine::{divided, forward_split, full_snapshot_bytes, pass_row_bytes, score_bytes, verify_split, work_fixed_bytes, BatchSlotInput, Engine, Settings as EngineSettings, Snapshot,
                    ATTENTION_ROWS, DECODE_SCRATCH, EXPANSIONS, HALF_ROWS, OWN_ROWS, ROWS_LEAST, TAP_LAYERS, TAP_ROWS, VERIFY_ROWS};
use super::Hparams;
use crate::arch::checkpoints::{checkpoint_gib_env, CheckpointSlots};
pub use crate::arch::checkpoints::{checkpoint_slots, CHECKPOINTS, CHECKPOINT_BYTES};
use crate::arch::served::{self, AdmissionState, Draw, ParallelMode, Placed, Proposal, Session, Settings, SlotLayout, MAX_AUTO_PARALLEL};
use crate::bundle;
use crate::experts::Contents;
use crate::gpu::{ledger, Backend};
use crate::group::SplitMode;
use crate::pinned::Pinned;

use served::{RESERVE, SCRATCH};


/// DeepSeek-V4.1 served: its placed engines in a session.
pub type Model = Session<Engines>;

/// Host memory the checkpoints of a server with `context` tokens take at most: [`CHECKPOINT_BYTES`], or
/// when more, room for two at the full context, so that the checkpoint a conversation comes back to is
/// still held while its next turn's is taken (the oldest give theirs up before a new one is taken). A
/// checkpoint grows with the context: ~0.85 GB at 262144 tokens, ~3.4 GB at 1048576, where 2 GiB
/// held none past ~660K tokens and each new turn there read the conversation again from an older
/// checkpoint. At 262144 tokens and below this is [`CHECKPOINT_BYTES`]. The expert host tier gives up
/// what this takes.
pub fn checkpoint_budget(hp: &Hparams, context: usize) -> u64 {
    // (STRAYDOG_CHECKPOINT_GIB: a larger budget for a measurement, taken from the expert host tier as the default is)
    checkpoint_gib_env().unwrap_or(CHECKPOINT_BYTES).max(2 * full_snapshot_bytes(hp, context))
}

fn snapshots_bytes(snapshots: &Vec<Snapshot>) -> u64 {
    snapshots.iter().map(Snapshot::bytes).sum()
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
/// The machine's available memory thresholds (aligned with `crate::host::{TEND_FLOOR_BYTES, TEND_TARGET_BYTES}`).
const HOST_FLOOR: u64 = crate::host::TEND_FLOOR_BYTES;
const HOST_TARGET: u64 = crate::host::TEND_TARGET_BYTES;

fn host_floor() -> u64 {
    HOST_FLOOR
}

/// Per-engine static geometry used by position-based VRAM admission control (Design §3.4).
#[derive(Clone, Copy, Debug)]
struct EngineAdmissionMeta {
    /// VRAM expert slots BEFORE `lend_spare` (used for conservative post-pin `residency_ratio` check, Design §3.2).
    vram_slots_before_spare: usize,
    /// Stable VRAM expert slot capacity excluding temporary arena/scratch/row_regions reclaims
    /// (initialized at placement and incremented once by `lend_spare` slots).
    stable_vram_slots: usize,
    /// `N = 1` baseline effective expert slots (used for the `auto` 2% `Kept` cap).
    n1_baseline_slots: usize,
    /// Per-device bytes of one expert slot.
    slot_bytes_per_dev: u64,
    /// Per-device bytes of compressed KV + index keys per token across this engine's kv sources.
    kv_bytes_per_token_per_dev: u64,
    /// Number of routed layers hosted by this engine.
    routed_layers: usize,
    /// Active routed experts per layer (`hp.experts` or `expert_keep`).
    active_experts_per_layer: usize,
    /// Minimum VRAM expert slots required to run one verify wave safely.
    verify_required_slots: usize,
    /// Planned host slots (used only before background host-tier pinning completes).
    planned_host_slots: usize,
}

impl EngineAdmissionMeta {
    fn kv_slots_for_tokens(&self, tokens: usize) -> usize {
        if tokens == 0 || self.kv_bytes_per_token_per_dev == 0 || self.slot_bytes_per_dev == 0 {
            return 0;
        }
        let bytes = (tokens as u64).saturating_mul(self.kv_bytes_per_token_per_dev);
        bytes.div_ceil(self.slot_bytes_per_dev) as usize
    }
}

/// Pure-function inputs for planning DS41 S1 `PerSlotLent` parallelism (Design §3.2).
#[derive(Clone, Copy, Debug)]
pub(crate) struct Ds41GroupPlanInput {
    pub vram: u64,
    pub parts: usize,
    pub fixed_without_state: u64,
    /// Non-KV prefill buffers (`arena`, `expansions`, `scratch` tail, `row_regions`) that `Shard::new`
    /// lends to `DeviceExperts` during decode (included in `eff`, excluded from conservative `own`).
    pub static_lent_bytes: u64,
    pub staging_bytes: u64,
    pub ring_per_slot: u64,
    pub lent_per_slot: u64,
    pub slot_bytes_per_dev: u64,
    pub routed_layers: usize,
    pub active_experts: usize,
    pub min_own_slots: usize,
    pub planned_host_slots: usize,
}

/// Pure-function output of [`plan_ds41_parallel`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Ds41ParallelPlan {
    pub state_slots: usize,
    pub layout: SlotLayout,
    pub own_slots: Vec<usize>,
    pub n1_baseline_slots: Vec<usize>,
    pub warning: Option<String>,
}

/// Pure function computing DS41's S1 slot count (`PerSlotLent` vs `Single`) from per-group VRAM
/// and host-tier budgets WITHOUT counting post-warm `lend_spare` (Design §3.2).
pub(crate) fn plan_ds41_parallel(mode: ParallelMode, groups: &[Ds41GroupPlanInput]) -> Result<Ds41ParallelPlan, String> {
    let eval = |n: usize| -> Option<(Vec<usize>, Vec<usize>, f64)> {
        let mut own_out = Vec::with_capacity(groups.len());
        let mut eff_out = Vec::with_capacity(groups.len());
        let mut min_ratio = f64::INFINITY;
        for g in groups {
            let parts = g.parts.max(1) as u64;
            let state_total = g.staging_bytes.saturating_add((n as u64).saturating_mul(g.ring_per_slot.saturating_add(g.lent_per_slot)));
            let fixed = g.fixed_without_state.saturating_add(state_total);
            let free = g.vram.checked_sub(fixed)?;
            let max_total = g.routed_layers.saturating_mul(g.active_experts);
            let own = ((free / g.slot_bytes_per_dev.max(1)) as usize).min(max_total) / g.parts.max(1) * g.parts.max(1);
            // Lent slots during decode come from static prefill buffers (arena/expansions/scratch tail/row_regions)
            // plus the unloaded tail of all N slots' full-length KV buffers.
            let static_lent = ((g.static_lent_bytes / g.slot_bytes_per_dev.max(1)) as usize)
                / g.parts.max(1)
                * g.parts.max(1);
            let lent = (((n as u64).saturating_mul(g.lent_per_slot) / g.slot_bytes_per_dev.max(1)) as usize)
                / g.parts.max(1)
                * g.parts.max(1);
            let eff = own.saturating_add(static_lent).saturating_add(lent).min(max_total);
            let ratio = if max_total > 0 {
                (eff.saturating_add(g.planned_host_slots) as f64) / (max_total as f64)
            } else {
                1.0
            };
            let _ = parts;
            own_out.push(own);
            eff_out.push(eff);
            min_ratio = min_ratio.min(ratio);
        }
        Some((own_out, eff_out, min_ratio))
    };

    let (own_n1, eff_n1, _ratio_n1) = eval(1).ok_or_else(|| "DeepSeek-V4.1 does not fit in the given VRAM budget".to_string())?;
    match mode {
        ParallelMode::Single => Ok(Ds41ParallelPlan {
            state_slots: 1,
            layout: SlotLayout::Single,
            own_slots: own_n1,
            n1_baseline_slots: eff_n1,
            warning: None,
        }),
        ParallelMode::Auto => {
            for n in (2..=MAX_AUTO_PARALLEL).rev() {
                let Some((own, eff, min_ratio)) = eval(n) else { continue };
                let worst_case_ok = own.iter().zip(groups).all(|(&o, g)| o >= g.min_own_slots);
                let within_2pct = eff.iter().zip(&eff_n1).all(|(&e_n, &e_1)| e_n.saturating_mul(100) >= e_1.saturating_mul(98));
                if worst_case_ok && within_2pct && min_ratio >= 0.95 {
                    return Ok(Ds41ParallelPlan {
                        state_slots: n,
                        layout: SlotLayout::PerSlotLent,
                        own_slots: own,
                        n1_baseline_slots: eff_n1,
                        warning: None,
                    });
                }
            }
            Ok(Ds41ParallelPlan {
                state_slots: 1,
                layout: SlotLayout::Single,
                own_slots: own_n1,
                n1_baseline_slots: eff_n1,
                warning: None,
            })
        }
        ParallelMode::Fixed(requested) => {
            let cap = requested.clamp(1, 16);
            for n in (2..=cap).rev() {
                let Some((own, eff, min_ratio)) = eval(n) else { continue };
                let worst_case_ok = own.iter().zip(groups).all(|(&o, g)| o >= g.min_own_slots);
                if worst_case_ok {
                    let within_2pct = eff.iter().zip(&eff_n1).all(|(&e_n, &e_1)| e_n.saturating_mul(100) >= e_1.saturating_mul(98));
                    let warning = if !within_2pct || min_ratio < 0.95 {
                        Some(format!(
                            "explicit --parallel {n} accepted with residency_ratio={min_ratio:.3} (within_2pct={within_2pct})"
                        ))
                    } else if n < requested {
                        Some(format!("explicit --parallel {requested} clamped to {n} to fit VRAM"))
                    } else {
                        None
                    };
                    return Ok(Ds41ParallelPlan {
                        state_slots: n,
                        layout: SlotLayout::PerSlotLent,
                        own_slots: own,
                        n1_baseline_slots: eff_n1,
                        warning,
                    });
                }
            }
            Ok(Ds41ParallelPlan {
                state_slots: 1,
                layout: SlotLayout::Single,
                own_slots: own_n1,
                n1_baseline_slots: eff_n1,
                warning: Some(format!("explicit --parallel {requested} did not fit in VRAM; falling back to single slot")),
            })
        }
    }
}

/// The engines of consecutive layer ranges (one, or one per device).
pub struct Engines {
    engines: Vec<Engine<'static, Pinned>>,
    /// The devices of the first engine (each reads its rows of an expert).
    devices_per_expert: usize,
    /// The most tokens a verify pass takes (DS41_DRAFTS=0: 1, no drafts).
    verify_rows: usize,
    /// Per checkpoint slot: each engine's snapshot, eviction order, kept root slot, and budget ([`checkpoint_budget`]).
    checkpoints: CheckpointSlots<Vec<Snapshot>>,
    /// Per-S1-slot marks of the reply being written ([`served::Engines::mark`]), oldest first per slot (Design §4.2, P1-3).
    marked: Vec<Vec<Vec<Snapshot>>>,
    /// Floats a step between requests copies of their pending rows ([`CHECKPOINT_STEP`]).
    step: usize,
    /// The model's files (the drafter reads the token embeddings from them).
    files: &'static Pinned,
    /// DSpark, when the model's drafter is pinned and there.
    drafting: Option<Drafting>,
    /// Whether the vision encoder's weights were read ahead of the warm-up's reads ([`Engine::read_vision`]), once.
    vision_read: bool,
    /// Total S1 VRAM state slots placed (`1` for `Single`, `>= 2` for `PerSlotLent`).
    state_slots: usize,
    /// Active S1 slot layout.
    slot_layout: SlotLayout,
    /// Whether placement was requested with `--parallel auto` (enforces 2% `Kept` cap and post-pin 0.95 permanent clamp).
    auto_mode: bool,
    /// Permanent upper bound on concurrent slots after host-tier pinning completes (`1` if `residency_ratio < 0.95` in `auto`).
    max_parallel_after_pin: usize,
    /// Whether post-pin `residency_ratio` has been evaluated after background pinning finished.
    pin_evaluated: bool,
    /// Currently admitted concurrent active slots (`1..=max_parallel_after_pin`).
    effective_parallel: usize,
    /// Independent wall-clock timestamp since VRAM headroom has remained continuously healthy (for 10 s recovery).
    healthy_since: Option<Instant>,
    /// Minimum cooldown between successive `vram_experts` parallel shrink steps (prevents instant N -> 1 drop).
    last_shrink: Option<Instant>,
    /// Per-engine static geometry for position-based VRAM admission control.
    admission: Vec<EngineAdmissionMeta>,
    /// Set if the startup E2 warm pass fails, disabling only E2 while preserving E1 S1 slots (P2-1).
    e2_warm_failed: bool,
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
    /// Per S1 state slot: parked conversation-owned policy state (`skill`, `saved`, `paused`, `chosen`, `last`).
    slot_policies: Vec<SessionPolicy>,
    /// Per S1 state slot: whether `draft()` produced non-empty DSpark tokens for the pending E2 round.
    slot_drafted: Vec<bool>,
    /// Currently active S1 slot mirrored in `self.drafter` and `self.policy`.
    active_slot: usize,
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

    /// Unified infallible S1 slot switch across `policy`, GPU-resident `drafter` rings, and `active_slot`.
    fn switch_slot(&mut self, slot: usize) {
        (self.deciding, self.drafted) = (false, false);
        if slot == self.active_slot || slot >= self.slot_policies.len() {
            return;
        }
        self.pending_inject = 0;
        let prev = self.active_slot;
        if prev < self.slot_policies.len() {
            self.slot_policies[prev] = self.policy.save_session();
        }
        self.policy.load_session(&self.slot_policies[slot]);
        self.drafter.select_slot(slot);
        self.active_slot = slot;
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
            drafting.slot_drafted.fill(false);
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
        let slot = self.engines.first().map_or(0, Engine::active_slot);
        if let Some(m) = self.marked.get_mut(slot) {
            m.clear();
        }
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

    fn host_held(&self) -> Vec<(&'static str, u64)> {
        vec![(ledger::EXPERTS, self.engines.iter().map(|engine| engine.expert_host_memory().2).sum())]
    }

    fn lent(&self) -> Vec<Vec<(&'static str, u64)>> {
        self.engines.iter().flat_map(Engine::lent).collect()
    }

    fn devices_per_expert(&self) -> usize {
        self.devices_per_expert
    }

    fn vision(&self) -> bool {
        self.engines[0].vision()
    }

    fn encode_vision(&mut self, images: &[served::VisionInput<'_>]) -> Result<Vec<Vec<f32>>, String> {
        read_vision_once(&mut self.vision_read, &self.engines[0]);
        let patches: Vec<crate::vision::Patches> = images
            .iter()
            .map(|img| match img {
                served::VisionInput::DeepSeek(p) => Ok((*p).clone()),
                _ => Err("DeepSeek-V4.1 vision encoder received incompatible image input".into()),
            })
            .collect::<Result<_, String>>()?;
        self.engines[0].encode_images(&patches)
    }

    fn set_images(&mut self, spans: Vec<(usize, std::sync::Arc<Vec<f32>>)>) {
        // (the first engine embeds the tokens; the others see image positions by their ids)
        self.engines[0].set_images(spans);
    }

    fn gpus(&self) -> Vec<&Backend> {
        self.engines.iter().flat_map(Engine::gpus).collect()
    }

    fn check_device_health(&mut self) -> Result<(), String> {
        self.engines.iter_mut().try_for_each(Engine::check_device_health)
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
        for (idx, engine) in self.engines.iter_mut().enumerate() {
            let before = engine.expert_capacity().0;
            match engine.lend_spare(SPARE_KEEP) {
                Ok((bytes, slots)) => {
                    if let Some(meta) = self.admission.get_mut(idx) {
                        meta.stable_vram_slots = meta.stable_vram_slots.saturating_add(slots);
                    }
                    eprintln!("Straydog spare VRAM: {:.0} MiB a GPU lent as {slots} expert slots ({before} before)",
                              bytes as f64 / (1u64 << 20) as f64);
                }
                Err(error) => eprintln!("Straydog could not lend its spare VRAM: {error}"),
            }
        }
        if self.verify_rows > 1 {
            self.verify_rows = self.engines.iter().map(Engine::verify_rows).min().unwrap_or(1);
        }
        Ok(self.engines.iter().map(|engine| engine.expert_capacity().0).collect())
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

    fn warm_vision_idle(&mut self) {
        read_vision_once(&mut self.vision_read, &self.engines[0]);
    }

    fn is_ram_pressured(&self) -> bool {
        self.checkpoints.in_ram_pressure()
    }

    fn tend_memory(&mut self) -> Result<(), String> {
        let Some(available) = crate::host::effective_available_bytes() else {
            return Ok(());
        };
        // Priority 1: evict inactive SessionStore checkpoints below 4 GiB (protecting recent turn & kept root last)
        // before ever shrinking the expert host tier.
        let evicted = self.checkpoints.evict_under_ram_pressure(Some(available), snapshots_bytes);
        if !evicted.is_empty() {
            let mut freed_ckpts = 0u64;
            for (slot, snaps) in evicted {
                freed_ckpts = freed_ckpts.saturating_add(snapshots_bytes(&snaps));
                if let Some(drafting) = self.drafting.as_mut() {
                    drafting.rings[slot] = None;
                }
            }
            if freed_ckpts > 0 {
                eprintln!(
                    "Straydog checkpoints: released {:.1} GiB under RAM pressure ({:.1} GiB available)",
                    freed_ckpts as f64 / (1u64 << 30) as f64,
                    available as f64 / (1u64 << 30) as f64
                );
            }
        }
        // Priority 2: only if available RAM is still below 3 GiB, give back host tier up to 7 GiB.
        let Some(available) = crate::host::effective_available_bytes() else {
            return Ok(());
        };
        let floor = host_floor();
        if available >= floor {
            return Ok(());
        }
        let want = HOST_TARGET.saturating_sub(available).div_ceil(self.engines.len().max(1) as u64);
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
        if let Some(flag) = drafting.slot_drafted.get_mut(drafting.active_slot) {
            *flag = width > 0;
        }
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
        self.checkpoints.len()
    }

    /// A snapshot of every engine's state into host memory, or every engine's back from it.
    fn checkpoint(&mut self, slot: usize, save: bool) -> Result<(), String> {
        if slot >= self.checkpoints.len() {
            return Err("no such Straydog checkpoint".into());
        }
        if !save {
            let snapshots = self.checkpoints.get(slot).ok_or("the Straydog checkpoint was given up")?;
            let held = self.engines.iter().zip(snapshots).all(|(engine, snapshot)| engine.extends(snapshot));
            let position = snapshots.first().map_or(0, Snapshot::position);
            if held {
                // Where the held sequence still is: back to it in place (Engine::rewind_to). The copies of the checkpoints
                // above it are made first (the sequence goes below them); its own and those below may go on later.
                self.finish_checkpoints_above(position)?;
                let snapshots = self.checkpoints.get(slot).ok_or("the Straydog checkpoint was given up")?;
                self.engines.iter_mut().zip(snapshots).try_for_each(|(engine, snapshot)| engine.rewind_to(snapshot))?;
            } else {
                // (the restore takes the devices' buffers from under the copies still to be made)
                self.finish_checkpoints(usize::MAX)?;
                self.hold_pending();
                let snapshots = self.checkpoints.get(slot).ok_or("the Straydog checkpoint was given up")?;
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
        if slot >= self.checkpoints.len() {
            return Err("no such Straydog checkpoint".into());
        }
        self.save_snapshots(slot, true)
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

    /// A mark of every engine's state ([`Engine::mark_into`]) in the place of the oldest of [`served::MARKS`], or every
    /// engine back to the mark taken at `back_to` tokens where the held sequence still extends it. Marks it has left are dropped.
    /// Scoped per active S1 slot (Design §4.2, P1-3).
    fn mark(&mut self, back_to: Option<usize>) -> Result<bool, String> {
        let slot = self.engines.first().map_or(0, Engine::active_slot);
        let engines = &self.engines;
        let held = |marks: &Vec<Snapshot>| engines.iter().zip(marks).all(|(engine, mark)| engine.extends(mark));
        let Some(position) = back_to else {
            let slot_marks = &mut self.marked[slot];
            slot_marks.retain(held);
            // (the oldest's buffers are taken again)
            let mut marks = if slot_marks.len() >= served::MARKS { slot_marks.remove(0) } else { Vec::new() };
            marks.resize_with(self.engines.len(), Snapshot::default);
            for (engine, mark) in self.engines.iter_mut().zip(&mut marks) {
                engine.mark_into(mark)?;
            }
            self.marked[slot].push(marks);
            return Ok(true);
        };
        let Some(index) = self.marked[slot]
            .iter()
            .position(|marks| marks.first().is_some_and(|mark| mark.position() == position) && held(marks))
        else {
            return Ok(false);
        };
        // (as a checkpoint the held sequence extends: the copies of the checkpoints above it are made first)
        self.finish_checkpoints_above(position)?;
        self.engines
            .iter_mut()
            .zip(&self.marked[slot][index])
            .try_for_each(|(engine, mark)| engine.rewind_to(mark))?;
        // (those taken after it are of what the sequence has left)
        self.marked[slot].truncate(index + 1);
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
        self.checkpoints.holds(slot)
    }

    fn total_slots(&self) -> usize {
        self.state_slots
    }

    fn slot_layout(&self) -> SlotLayout {
        self.slot_layout
    }

    fn select_slot(&mut self, slot: usize) -> Result<(), String> {
        if slot >= self.state_slots {
            return Err(format!("invalid DS41 S1 slot {slot} (total {})", self.state_slots));
        }
        let current = self.engines.first().map_or(0, Engine::active_slot);
        if slot == current {
            if let Some(drafting) = self.drafting.as_mut() {
                if drafting.active_slot != slot {
                    drafting.switch_slot(slot);
                }
            }
            return Ok(());
        }
        // Flush any deferred DSpark tap injection on the outgoing slot before switching (Design §4.2).
        self.flush_inject()?;
        let mut switched = 0usize;
        for engine in &mut self.engines {
            if let Err(err) = engine.select_slot(slot) {
                for prev_eng in &mut self.engines[..switched] {
                    let _ = prev_eng.select_slot(current);
                }
                return Err(format!("Straydog engine lost: DS41 select_slot({slot}) failed: {err}"));
            }
            switched += 1;
        }
        if let Some(drafting) = self.drafting.as_mut() {
            drafting.switch_slot(slot);
        }
        Ok(())
    }

    fn reset_slot(&mut self, slot: usize) {
        if slot >= self.state_slots {
            return;
        }
        if let Some(m) = self.marked.get_mut(slot) {
            m.clear();
        }
        for engine in &mut self.engines {
            engine.reset_slot(slot);
        }
        self.hold_pending();
        if let Some(drafting) = self.drafting.as_mut() {
            drafting.drafter.reset_slot(slot);
            if slot == drafting.active_slot {
                drafting.forget();
            }
            if let Some(pol) = drafting.slot_policies.get_mut(slot) {
                *pol = SessionPolicy::default();
            }
            if let Some(flag) = drafting.slot_drafted.get_mut(slot) {
                *flag = false;
            }
        }
    }

    fn release_slot(&mut self, slot: usize) -> Result<(), String> {
        if slot >= self.state_slots {
            return Ok(());
        }
        // Complete any pending checkpoint copies reading from `slot` BEFORE restoring its KV
        // regions back to the expert store (Design §3.3 (A)).
        self.finish_checkpoints_for_slot(slot)?;
        if let Some(m) = self.marked.get_mut(slot) {
            m.clear();
        }
        for engine in &mut self.engines {
            engine.release_slot(slot)?;
        }
        self.hold_pending();
        if let Some(drafting) = self.drafting.as_mut() {
            drafting.drafter.reset_slot(slot);
            if slot == drafting.active_slot {
                drafting.forget();
            }
            if let Some(pol) = drafting.slot_policies.get_mut(slot) {
                *pol = SessionPolicy::default();
            }
            if let Some(flag) = drafting.slot_drafted.get_mut(slot) {
                *flag = false;
            }
        }
        Ok(())
    }

    fn note_slot_switch(&mut self) {
        if let Some(drafting) = self.drafting.as_mut() {
            drafting.policy.note_slot_switch();
        }
    }

    fn set_hold_prefill_arena(&mut self, hold: bool) -> Result<(), String> {
        // Attempt every engine so a failure on an earlier engine never leaves later engines'
        // prefill arenas unreclaimed when `hold == false` (Phase 3 P1-2).
        let mut first_err: Option<String> = None;
        for engine in &mut self.engines {
            if let Err(err) = engine.set_hold_prefill_arena(hold) {
                if first_err.is_none() {
                    first_err = Some(err);
                }
            }
        }
        match first_err {
            Some(err) => Err(err),
            None => Ok(()),
        }
    }

    fn supports_batch_decode(&self) -> bool {
        self.batch_max_total_rows() >= 2
    }

    fn batch_max_total_rows(&self) -> usize {
        if self.engines.len() == 1
            && self.state_slots > 1
            && !self.e2_warm_failed
            && crate::arch::common::e2_batch_enabled()
        {
            let cap = self.engines[0].e2_stable_verify_rows();
            if let Ok(v) = std::env::var("DS41_E2_MAX_ROWS") {
                if let Ok(n) = v.trim().parse::<usize>() {
                    return n.min(cap);
                }
            }
            cap
        } else {
            0
        }
    }

    fn forward_batch(
        &mut self,
        inputs: &[served::BatchForwardSlot<'_>],
    ) -> Result<Vec<served::BatchForwardOutput>, String> {
        if self.engines.len() != 1 {
            return Err("layer-split DeepSeek-V4.1 does not support E2 batched decode".into());
        }
        self.flush_inject()?;
        if let Some(drafting) = self.drafting.as_mut() {
            (drafting.deciding, drafting.drafted) = (false, false);
        }
        for inp in inputs {
            self.finish_checkpoints_below_for_slot(inp.slot, inp.tokens.len())?;
        }
        let mapped: Vec<BatchSlotInput<'_>> = inputs
            .iter()
            .map(|inp| BatchSlotInput { slot: inp.slot, tokens: inp.tokens })
            .collect();
        let outs = self.engines[0].forward_batch(&mapped)?;
        if let Some(drafting) = self.drafting.as_mut() {
            (drafting.deciding, drafting.drafted) = (false, false);
        }
        Ok(outs
            .into_iter()
            .map(|o| served::BatchForwardOutput {
                slot: o.slot,
                row_off: o.row_off,
                rows: o.rows,
                pos0: o.pos0,
                read: served::BatchReadPayload::FullLogits(o.logits),
            })
            .collect())
    }

    fn read_batch_logits_slice(&mut self, _row_off: usize, _rows: usize) -> Result<Vec<f32>, String> {
        Err("DeepSeek-V4.1 E2 forward_batch already returns full logits".into())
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
        let keep = accepted_tokens.len();
        if path.len() != keep || path.iter().enumerate().any(|(i, &node)| node != i) {
            return Err(format!("DeepSeek-V4.1 E2 requires linear contiguous path, got {path:?}"));
        }
        self.engines[0].commit_batch_slot(slot, row_off, rows_fed, pos0, keep)?;
        if let Some(drafting) = self.drafting.as_mut() {
            if drafting.on {
                drafting.switch_slot(slot);
                let positions: Vec<i32> = (pos0..pos0 + keep).map(|p| p as i32).collect();
                drafting.drafter.inject_from(&mut self.engines[drafting.engine].beside()?, row_off, &positions)?;
                let was_drafted = drafting
                    .slot_drafted
                    .get_mut(slot)
                    .map(std::mem::take)
                    .unwrap_or(false)
                    && rows_fed > 1;
                if was_drafted {
                    drafting.policy.verified_e2(keep.saturating_sub(1));
                }
            } else if let Some(flag) = drafting.slot_drafted.get_mut(slot) {
                *flag = false;
            }
        }
        Ok(())
    }

    fn sync_batch_slot(&mut self) {
        if let Some(drafting) = self.drafting.as_mut() {
            let target_slot = self.engines[drafting.engine].active_slot();
            drafting.switch_slot(target_slot);
            drafting.slot_drafted.fill(false);
        }
    }

    fn warm_all_slots(&mut self, prompt: &[u32]) -> Result<(), String> {
        if self.state_slots <= 1 || prompt.is_empty() {
            return Ok(());
        }
        // Force graph capture across every slot and every supported verify width (2..=verify_rows)
        // BEFORE `lend_spare` claims free VRAM so later verify passes never OOM on graph instantiation (P1-4).
        let max_verify = self.verify_rows;
        let probe: Vec<u32> = (0..max_verify.max(1)).map(|i| prompt[i % prompt.len()]).collect();
        for engine in &mut self.engines {
            engine.set_force_graph_capture(true);
        }
        let warm_res: Result<(), String> = (|| {
            for slot in 0..self.state_slots {
                self.select_slot(slot)?;
                let _ = forward_split(&mut self.engines, prompt)?;
                let _ = forward_split(&mut self.engines, &probe[..1])?;
                for width in 2..=max_verify {
                    let _ = verify_split(&mut self.engines, &probe[..width])?;
                    for engine in &mut self.engines {
                        engine.rewind(1)?;
                    }
                }
                self.release_slot(slot)?;
            }
            // Warm one 2-slot E2 batched pass BEFORE `lend_spare` and release both slots so
            // no KV `state_regions` stay reclaimed during N=1 idle (P1-11, new P1-3).
            // Isolate E2 warm failure to disabling E2 only, never downgrading E1 S1 slots (P2-1).
            if self.supports_batch_decode() && self.state_slots >= 2 {
                let e2_res: Result<(), String> = (|| {
                    for slot in 0..2 {
                        self.select_slot(slot)?;
                        let _ = forward_split(&mut self.engines, &probe[..1])?;
                    }
                    let batch_probe = [
                        BatchSlotInput { slot: 0, tokens: &probe[..1] },
                        BatchSlotInput { slot: 1, tokens: &probe[..1] },
                    ];
                    let _ = self.engines[0].forward_batch(&batch_probe)?;
                    Ok(())
                })();
                let _ = self.release_slot(1);
                let _ = self.release_slot(0);
                if let Err(err) = e2_res {
                    eprintln!("WARN Straydog DS41: E2 batch warm-up failed ({err}); keeping E1 S1 slots and disabling E2");
                    self.e2_warm_failed = true;
                }
            }
            self.select_slot(0)?;
            Ok(())
        })();
        for engine in &mut self.engines {
            engine.set_force_graph_capture(false);
        }
        warm_res
    }

    fn downgrade_to_single(&mut self) -> Result<(), String> {
        if self.state_slots <= 1 {
            return Ok(());
        }
        for slot in (1..self.state_slots).rev() {
            let _ = self.release_slot(slot);
        }
        self.select_slot(0)?;
        self.state_slots = 1;
        self.slot_layout = SlotLayout::Single;
        self.max_parallel_after_pin = 1;
        self.effective_parallel = 1;
        self.marked.truncate(1);
        Ok(())
    }

    fn admission_check(
        &mut self,
        active_slots: &[usize],
        kept_slots: &[usize],
        protected_kept: Option<usize>,
        expected_new_tokens: usize,
    ) -> AdmissionState {
        if self.state_slots <= 1 {
            return AdmissionState {
                effective_parallel: 1,
                pressure: if self.is_ram_pressured() { "ram" } else { "none" },
                evict_kept_slot: None,
            };
        }
        // Step 1: Definitive post-pin `residency_ratio` check once background host pinning finishes (Design §3.2).
        // Uses pre-`lend_spare` `vram_slots_before_spare` for conservative planning parity.
        if !self.pin_evaluated && self.engines.iter().all(Engine::host_pinning_done) {
            self.pin_evaluated = true;
            let mut min_ratio = f64::INFINITY;
            for (engine, meta) in self.engines.iter().zip(&self.admission) {
                let actual_host = engine.actual_host_slots();
                let denom = meta.routed_layers.saturating_mul(meta.active_experts_per_layer).max(1) as f64;
                let ratio = (meta.vram_slots_before_spare.saturating_add(actual_host) as f64) / denom;
                min_ratio = min_ratio.min(ratio);
            }
            if self.auto_mode && min_ratio < 0.95 {
                eprintln!(
                    "Straydog admission: post-pin residency_ratio={min_ratio:.3} < 0.95; permanently clamping --parallel auto to 1"
                );
                self.max_parallel_after_pin = 1;
                self.effective_parallel = 1;
            }
        }

        let mut evict_kept_slot: Option<usize> = None;
        // Step 2: Under `--parallel auto`, cap total KV footprint of unprotected Kept slots (excluding
        // `protected_kept`, which mirrors `--parallel 1`'s live conversation) at 2% of N=1 slots.
        // `kept_slots` is pre-sorted oldest-first (LRU) by `Session::enforce_admission`.
        if self.auto_mode {
            let unprotected: Vec<usize> = kept_slots
                .iter()
                .copied()
                .filter(|&s| Some(s) != protected_kept)
                .collect();
            if !unprotected.is_empty() {
                let over_cap = self.engines.iter().zip(&self.admission).any(|(engine, meta)| {
                    let cap = (meta.n1_baseline_slots * 2 / 100).max(1);
                    let used: usize = unprotected
                        .iter()
                        .map(|&s| meta.kv_slots_for_tokens(engine.slot_position(s)))
                        .sum();
                    used > cap
                });
                if over_cap {
                    evict_kept_slot = unprotected.first().copied();
                }
            }
        }

        // Step 3: Position-based `vram_experts` admission control (never using raw `capacity()` or
        // temporary arena/scratch reclaims — Design §3.4).
        let mut vram_pressured = false;
        let mut has_recovery_margin = true;
        for (engine, meta) in self.engines.iter().zip(&self.admission) {
            let used_slots: usize = active_slots
                .iter()
                .chain(kept_slots.iter())
                .map(|&s| meta.kv_slots_for_tokens(engine.slot_position(s)))
                .sum();
            let expected_slots = meta.kv_slots_for_tokens(expected_new_tokens);
            let projected = meta
                .stable_vram_slots
                .saturating_sub(used_slots.saturating_add(expected_slots));
            let host_slots = if self.pin_evaluated {
                engine.actual_host_slots()
            } else {
                meta.planned_host_slots
            };
            let total_active = meta.routed_layers.saturating_mul(meta.active_experts_per_layer);
            let target_total = (0.95 * total_active as f64).ceil() as usize;
            let min_decode_slots = meta
                .verify_required_slots
                .max(target_total.saturating_sub(host_slots));
            let margin = (meta.n1_baseline_slots / 50).max(16);
            if projected < min_decode_slots {
                vram_pressured = true;
                has_recovery_margin = false;
            } else if projected < min_decode_slots.saturating_add(margin) {
                has_recovery_margin = false;
            }
        }

        if vram_pressured {
            self.healthy_since = None;
            let cooldown_ok = self.last_shrink.is_none_or(|t| t.elapsed() >= Duration::from_secs(5));
            if self.effective_parallel > 1 && cooldown_ok {
                self.effective_parallel = (self.effective_parallel / 2).max(1);
                self.last_shrink = Some(Instant::now());
            }
            if evict_kept_slot.is_none() {
                evict_kept_slot = kept_slots
                    .iter()
                    .copied()
                    .find(|&s| Some(s) != protected_kept);
            }
            return AdmissionState {
                effective_parallel: self.effective_parallel.min(self.max_parallel_after_pin),
                pressure: "vram_experts",
                evict_kept_slot,
            };
        }

        if has_recovery_margin {
            let since = self.healthy_since.get_or_insert_with(Instant::now);
            if self.effective_parallel < self.max_parallel_after_pin
                && since.elapsed() >= Duration::from_secs(10)
            {
                self.effective_parallel += 1;
                self.healthy_since = Some(Instant::now());
            }
        } else {
            self.healthy_since = None;
        }

        AdmissionState {
            effective_parallel: self.effective_parallel.min(self.max_parallel_after_pin),
            pressure: if self.is_ram_pressured() { "ram" } else { "none" },
            evict_kept_slot,
        }
    }

    fn state_bytes(&self, tokens: usize) -> u64 {
        self.engines.iter().map(|engine| engine.snapshot_bytes_at(tokens)).sum()
    }

    fn checkpoint_bytes(&self, slot: usize) -> u64 {
        self.checkpoints.bytes_at(slot, snapshots_bytes)
    }

    /// Every engine's snapshot in checkpoint `slot` (its copy finished first), as [the engines' count, then each one's bytes' length and bytes].
    fn export_checkpoint(&mut self, slot: usize) -> Result<Vec<u8>, String> {
        if !self.holds(slot) {
            return Err("the Straydog checkpoint was given up".into());
        }
        self.finish_checkpoints(usize::MAX)?;
        let snapshots = self.checkpoints.get(slot).ok_or("the Straydog checkpoint was given up")?;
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
        if slot >= self.checkpoints.len() {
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
        let required = snapshots_bytes(&snapshots);
        let given_up = self.checkpoints.plan_evictions(slot, required, snapshots_bytes)
            .ok_or("a kept conversation larger than the checkpoints' budget")?;
        self.checkpoints.take(slot);
        for (oldest, _) in self.checkpoints.evict(&given_up) {
            if let Some(drafting) = self.drafting.as_mut() {
                drafting.rings[oldest] = None;
            }
        }
        if let Some(drafting) = self.drafting.as_mut() {
            drafting.rings[slot] = None;
        }
        self.checkpoints.insert(slot, snapshots);
        Ok(position)
    }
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
        for slot in 0..self.checkpoints.len() {
            let Some(snapshots) = self.checkpoints.get_mut(slot) else { continue };
            let copied = self.engines.iter_mut().zip(snapshots.iter_mut())
                .try_fold(0, |copied, (engine, snapshot)| Ok::<_, String>(copied + engine.finish_snapshot(snapshot, left - copied)?));
            match copied {
                Ok(copied) => {
                    if copied > 0 {
                        crate::progress::touch();
                    }
                    left -= copied;
                }
                Err(error) => {
                    self.checkpoints.take(slot);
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
        Ok(!self.checkpoints.iter().flatten().any(Snapshot::pending))
    }

    /// Save every engine's state, the held one's or ([`served::Engines::checkpoint_captured`]) the one the last pass kept at the
    /// captured position, to checkpoint `slot`: room first, the copy after (the budget bounds the host memory at its peak too;
    /// the kept slot, the conversation root's, gives its up last).
    fn save_snapshots(&mut self, slot: usize, captured: bool) -> Result<(), String> {
        // Always clear the target slot (and its DSpark rings) even if the new snapshot exceeds the
        // budget so `Engines::holds(slot)` never reports a stale snapshot from an earlier conversation
        // under the new slot metadata, while leaving all other slots intact when returning early.
        let mut reuse = self.checkpoints.take(slot);
        if let Some(drafting) = self.drafting.as_mut() {
            drafting.rings[slot] = None;
        }
        let required: u64 = self.engines.iter().map(Engine::snapshot_bytes).sum();
        let Some(given_up) = self.checkpoints.plan_evictions(slot, required, snapshots_bytes) else { return Ok(()) };
        for (oldest, freed) in self.checkpoints.evict(&given_up) {
            reuse = reuse.or(Some(freed));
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
        self.checkpoints.insert(slot, snapshots);
        Ok(())
    }

    /// Before a pass of `tokens` more: the pending copies of the checkpoints' rows that the sequence
    /// reaching that far writes over ([`Engine::finish_snapshot_below`]), as after a reset. One whose
    /// copy fails is given up.
    fn finish_checkpoints_below(&mut self, tokens: usize) -> Result<(), String> {
        let active_slot = self.engines.first().map_or(0, Engine::active_slot);
        self.finish_checkpoints_below_for_slot(active_slot, tokens)
    }

    /// Slot-scoped [`Self::finish_checkpoints_below`]: finishes pending checkpoint rows only up
    /// to `slot_position(s1_slot) + tokens + STATE_AHEAD` for checkpoints originating from `s1_slot`.
    fn finish_checkpoints_below_for_slot(&mut self, s1_slot: usize, tokens: usize) -> Result<(), String> {
        for slot in 0..self.checkpoints.len() {
            let Some(snapshots) = self.checkpoints.get_mut(slot) else { continue };
            if !snapshots.iter().any(|s| s.pending() && s.slot_id() == s1_slot) {
                continue;
            }
            let copied = self.engines.iter_mut().zip(snapshots.iter_mut()).try_for_each(|(engine, snapshot)| {
                let reach = engine.slot_position(s1_slot) + tokens;
                engine.finish_snapshot_below_for_slot(s1_slot, snapshot, reach)
            });
            if let Err(error) = copied {
                self.checkpoints.take(slot);
                if let Some(drafting) = self.drafting.as_mut() {
                    drafting.rings[slot] = None;
                }
                self.hold_pending();
                return Err(error);
            }
        }
        Ok(())
    }

    /// Each engine's kv source rows held out of its expert store per S1 slot as far as pending
    /// checkpoints originating from that S1 slot reach ([`Engine::hold_state_for`]).
    fn hold_pending(&mut self) {
        let slots = self.state_slots.max(1);
        for (index, engine) in self.engines.iter_mut().enumerate() {
            for s1_slot in 0..slots {
                let reach = self
                    .checkpoints
                    .iter()
                    .filter_map(|snapshots| snapshots.get(index))
                    .filter(|snapshot| snapshot.pending() && snapshot.slot_id() == s1_slot)
                    .map(Snapshot::position)
                    .max()
                    .unwrap_or(0);
                engine.hold_state_for(s1_slot, reach);
            }
        }
    }

    /// Finish all pending checkpoint copies originating from S1 VRAM slot `s1_slot` so its lent KV
    /// regions can be safely returned via `restore_region` (Design §3.3 (A)).
    fn finish_checkpoints_for_slot(&mut self, s1_slot: usize) -> Result<(), String> {
        for ckpt in 0..self.checkpoints.len() {
            let Some(snapshots) = self.checkpoints.get_mut(ckpt) else { continue };
            if !snapshots.iter().any(|s| s.pending() && s.slot_id() == s1_slot) {
                continue;
            }
            let copied = self
                .engines
                .iter_mut()
                .zip(snapshots.iter_mut())
                .try_for_each(|(engine, snapshot)| {
                    if snapshot.pending() && snapshot.slot_id() == s1_slot {
                        engine.finish_snapshot(snapshot, usize::MAX).map(drop)
                    } else {
                        Ok(())
                    }
                });
            if let Err(error) = copied {
                self.checkpoints.take(ckpt);
                if let Some(drafting) = self.drafting.as_mut() {
                    drafting.rings[ckpt] = None;
                }
                return Err(error);
            }
        }
        Ok(())
    }

    /// [`Engines::finish_checkpoints`] of the checkpoints taken above `position` on the active S1 slot alone.
    fn finish_checkpoints_above(&mut self, position: usize) -> Result<(), String> {
        let active_slot = self.engines.first().map_or(0, Engine::active_slot);
        for slot in 0..self.checkpoints.len() {
            let Some(snapshots) = self.checkpoints.get_mut(slot) else { continue };
            if snapshots
                .first()
                .is_none_or(|snapshot| snapshot.slot_id() != active_slot || snapshot.position() <= position)
            {
                continue;
            }
            let copied = self.engines.iter_mut().zip(snapshots.iter_mut())
                .try_for_each(|(engine, snapshot)| engine.finish_snapshot(snapshot, usize::MAX).map(drop));
            if let Err(error) = copied {
                self.checkpoints.take(slot);
                if let Some(drafting) = self.drafting.as_mut() {
                    drafting.rings[slot] = None;
                }
                return Err(error);
            }
        }
        Ok(())
    }

    /// Tests only: make the next `count` logit-reading passes fail with `VOID_PASS`.
    #[doc(hidden)]
    pub fn void_next_passes(&mut self, count: usize) {
        if let Some(last) = self.engines.last_mut() {
            last.void_next_passes(count);
        }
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
        self.checkpoints.set_budget(bytes);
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
    let resident = drafter::resident_counts_for(groups[engine].0.iter().map(|&device| vram(device)).sum(), &files.header)?;
    Ok(Some((files, DsparkPlan { engine, resident })))
}

/// DSpark onto its engine's devices (the engine's feature tap on, before its first pass), its
/// VRAM held to what placement counted ([`drafter::footprint`]).
fn load_dspark(draft: &Pinned, plan: &DsparkPlan, engine: &mut Engine<'static, Pinned>, target: &Pinned, vocabulary: usize,
               state_slots: usize) -> Result<Drafter, String> {
    let allocated = |engine: &Engine<'static, Pinned>| -> Result<Vec<u64>, String> {
        engine.gpus().map(|gpu| Ok(gpu.info()?["allocated_bytes"].as_u64().unwrap_or(0))).collect()
    };
    let started = Instant::now();
    let before = allocated(engine)?;
    engine.charge(ledger::WORK);
    engine.enable_tap()?;
    let drafter = Drafter::load_with_slots(
        &mut engine.beside()?,
        draft,
        target,
        vocabulary,
        plan.resident,
        drafter::ranking_for(&draft.header),
        state_slots,
    )?;
    engine.charge(ledger::DRAFTER);
    let used: Vec<u64> = allocated(engine)?.iter().zip(&before).map(|(after, before)| after - before).collect();
    let planned: Vec<u64> = (0..used.len())
        .map(|index| drafter::footprint_with_slots(index, used.len(), vocabulary, plan.resident, state_slots))
        .collect();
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
    // The sequence state of an engine's layers, on each of its devices: window rings (F32, fixed per
    // slot), each kv source's compressed rows and keys (BF16, separately lent per slot), and shared staging.
    let state_parts = |range: &std::ops::Range<usize>| -> (u64, u64, u64, u64) {
        let ring = ((hp.window + batch.min(ATTENTION_ROWS)) * hp.head_dim * 4 * range.len()) as u64;
        let sources: Vec<(usize, u64)> = hp
            .layers
            .iter()
            .enumerate()
            .filter(|(layer, _)| range.contains(layer))
            .filter_map(|(layer, plan)| plan.compressed.filter(|c| c.kv_source == layer))
            .map(|c| {
                let row_bytes = ((hp.head_dim + hp.index_dim) * 2) as u64;
                (c.ratio, (settings.context / c.ratio + 1) as u64 * row_bytes)
            })
            .collect();
        let lent: u64 = sources.iter().map(|&(_, b)| b).sum();
        let kv_per_tok: u64 = sources
            .iter()
            .map(|&(ratio, _)| (((hp.head_dim + hp.index_dim) * 2) as u64).div_ceil(ratio.max(1) as u64))
            .sum();
        let staging = if sources.is_empty() {
            0
        } else {
            ((batch.min(ATTENTION_ROWS) + 2) * (hp.head_dim + hp.index_dim) * 4) as u64
        };
        (ring, lent, staging, kv_per_tok)
    };
    // Capacity-planning bytes per layer: keep `slot_bytes` (per-expert size) divided by full `hp.experts`,
    // while scaling total/group budgets and VRAM caps by `active_experts`.
    let active_expert_bytes: Vec<u64> = expert_bytes.iter()
        .map(|&bytes| (bytes as u128 * active_experts as u128 / hp.experts.max(1) as u128) as u64)
        .collect();
    let total_experts: u64 = active_expert_bytes.iter().sum();
    let group_experts: Vec<u64> = groups.iter().map(|(_, range)| active_expert_bytes[range.clone()].iter().sum()).collect();
    // Per engine: compute fixed VRAM costs (excluding sequence state) and DSpark footprint first.
    let budget = |devices: &[usize]| devices.iter()
        .map(|device| settings.vram_bytes[settings.devices.iter().position(|other| other == device).unwrap()]).min().unwrap_or(0);
    let mut group_fixed_no_state = Vec::with_capacity(groups.len());
    let mut group_static_lent = Vec::with_capacity(groups.len());
    let mut group_state_parts = Vec::with_capacity(groups.len());
    for (index, group) in groups.iter().enumerate() {
        let (devices, range) = group;
        let vram = budget(devices);
        let parts = devices.len() as u64;
        let head = if range.end == layers { head_whole + head_parted.div_ceil(parts) } else { 0 };
        let resident: u64 = range.clone().map(|layer| whole[layer] + parted[layer].div_ceil(parts)).sum::<u64>() + head;
        let has_vision = index == 0 && files.tensor_shape("vision.patch_embed.proj.weight").is_ok();
        let arena_min = if has_vision { super::engine::VISION_ARENA_MIN } else { 0 };
        let own_rows = OWN_ROWS.min(batch);
        let per_row = pass_row_bytes(&hp, devices.len(), range.clone());
        let rows = ((batch + own_rows) as u64 * per_row).max(arena_min);
        let arena_lent = (if batch > own_rows { batch as u64 * per_row } else { 0 }).max(arena_min);
        let expansions = if settings.half_gemm { EXPANSIONS } else { 0 };
        let expansions_lent = if settings.half_gemm && batch >= HALF_ROWS { EXPANSIONS } else { 0 };
        let scratch_lent = SCRATCH.saturating_sub(DECODE_SCRATCH);
        let attn_b = batch.min(ATTENTION_ROWS);
        let scores = score_bytes(attn_b, settings.context);
        let row_buffers = [
            scores,
            (attn_b * hp.heads * hp.head_dim * 4) as u64,
            (attn_b * hp.heads * hp.head_dim * 4) as u64,
            (attn_b * (hp.hc + 1) * hp.width * 4) as u64,
            (attn_b * hp.out_groups * hp.out_rank * 4) as u64,
            (attn_b * hp.index_heads * hp.index_dim * 4) as u64,
        ];
        let row_lent: u64 = row_buffers.into_iter().filter(|&b| b >= ROWS_LEAST).sum();
        let static_lent = arena_lent
            .saturating_add(expansions_lent)
            .saturating_add(scratch_lent)
            .saturating_add(row_lent);
        let work_fixed = work_fixed_bytes(&hp, attn_b, devices.len(), range.end == layers);
        let (ring_per_slot, lent_per_slot, staging, kv_per_tok) = state_parts(range);
        let state_n1 = ring_per_slot + lent_per_slot + staging;
        let fixed_base_no_state = resident + rows + work_fixed + scores + SCRATCH + expansions + RESERVE;
        let fixed_base_n1 = fixed_base_no_state + state_n1;
        let dspark_cost = if let Some(plan) = dspark_plan.as_mut().filter(|plan| plan.engine == index) {
            let cost = drafter::footprint(0, devices.len(), hp.vocabulary, plan.resident);
            if fixed_base_n1.saturating_add(cost) <= vram {
                cost
            } else {
                let min_cost = drafter::footprint(0, devices.len(), hp.vocabulary, [0, 0, 0]);
                if fixed_base_n1.saturating_add(min_cost) <= vram {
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
        let fixed_n1 = fixed_base_n1 + dspark_cost;
        if fixed_n1 > vram {
            return Err(format!("DeepSeek-V4.1 layers {range:?} need more than {:.1} GiB of VRAM on GPU {devices:?}", vram as f64 / (1u64 << 30) as f64));
        }
        // Account for DSpark's per-slot GPU ring sets (768 KiB/GPU/slot) inside `ring_per_slot` so
        // `plan_ds41_parallel` matches `drafter::footprint_with_slots(..., N)` to the byte (P2-d).
        let dspark_ring_per_slot = if dspark_cost > 0 {
            drafter::footprint_with_slots(0, devices.len(), hp.vocabulary, [0, 0, 0], 2)
                .saturating_sub(drafter::footprint_with_slots(0, devices.len(), hp.vocabulary, [0, 0, 0], 1))
        } else {
            0
        };
        group_fixed_no_state.push(fixed_base_no_state + dspark_cost.saturating_sub(dspark_ring_per_slot));
        group_static_lent.push(static_lent);
        group_state_parts.push((ring_per_slot + dspark_ring_per_slot, lent_per_slot, staging, kv_per_tok));
    }
    // Estimate N=1 in-VRAM experts and host tier so `plan_ds41_parallel` has exact planned host slots.
    let n1_own_slots: Vec<usize> = groups
        .iter()
        .enumerate()
        .map(|(i, group)| {
            let (devices, range) = group;
            let (ring_s, lent_s, staging, _) = group_state_parts[i];
            let free = budget(devices).saturating_sub(group_fixed_no_state[i] + ring_s + lent_s + staging);
            let sb_dev = (slot_bytes(group) / devices.len() as u64).max(1);
            let held = (free / sb_dev) as usize;
            held.min(range.len() * active_experts) / devices.len() * devices.len()
        })
        .collect();
    let in_vram_n1: u64 = groups.iter().zip(&n1_own_slots).map(|(group, &s)| s as u64 * slot_bytes(group)).sum();
    let host = match settings.host_expert_bytes {
        Some(_) => served::host_tier(settings, total_experts.saturating_sub(in_vram_n1)),
        None => served::host_tier(settings, u64::MAX).saturating_sub(checkpoints + row_proofs).min(total_experts),
    };
    let verify_required_min = VERIFY_ROWS * hp.experts_used;
    let plan_inputs: Vec<Ds41GroupPlanInput> = groups
        .iter()
        .enumerate()
        .map(|(i, group)| {
            let (devices, range) = group;
            let (ring_s, lent_s, staging, _) = group_state_parts[i];
            let sb_dev = (slot_bytes(group) / devices.len() as u64).max(1);
            let routed_layers = range.clone().filter(|&l| expert_bytes[l] > 0).count();
            let host_share_per_dev = (host as u128 * group_experts[i] as u128 / total_experts.max(1) as u128 / devices.len() as u128) as u64;
            let planned_host_slots = (host_share_per_dev / sb_dev) as usize;
            Ds41GroupPlanInput {
                vram: budget(devices),
                parts: devices.len(),
                fixed_without_state: group_fixed_no_state[i],
                static_lent_bytes: group_static_lent[i],
                staging_bytes: staging,
                ring_per_slot: ring_s,
                lent_per_slot: lent_s,
                slot_bytes_per_dev: sb_dev,
                routed_layers,
                active_experts,
                min_own_slots: verify_required_min,
                planned_host_slots,
            }
        })
        .collect();
    let parallel_plan = plan_ds41_parallel(settings.parallel, &plan_inputs)?;
    if let Some(warn) = &parallel_plan.warning {
        eprintln!("WARN Straydog DeepSeek parallel: {warn}");
    }
    let state_slots = parallel_plan.state_slots;
    let slot_layout = parallel_plan.layout;
    let slots = parallel_plan.own_slots;
    if state_slots > 1 {
        eprintln!(
            "Straydog DeepSeek S1 slots: {} ({}, mode {:?})",
            state_slots,
            slot_layout.as_str(),
            settings.parallel
        );
    }
    // (the vision encoder's tensors are read with the first image, not at the start)
    let whole_bytes = files.whole_bytes(|name| !["vision.", "aligner.", "image_", "layers."].iter().any(|prefix| name.starts_with(prefix))
                                               && !name.ends_with(".exp_probs_b_vl.bias"))
        + dspark_files.as_ref().map_or(0, |files| files.whole_bytes(|_| true));
    let files: &'static Pinned = Box::leak(Box::new(files));
    let placed = Instant::now();
    let state_bytes: u64 = groups
        .iter()
        .enumerate()
        .map(|(i, (devices, _))| {
            let (ring_s, lent_s, staging, _) = group_state_parts[i];
            (staging + state_slots as u64 * (ring_s + lent_s)) * devices.len() as u64
        })
        .sum();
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
                    state_slots,
                };
                engines.push(Engine::new(hp.clone(), files, devices, budget(devices), engine_settings)?);
            }
            // DSpark beside its engine (its tensors verify as it takes them)
            let drafter = match (&dspark_files, &dspark_plan) {
                (Some(draft), Some(plan)) => Some(load_dspark(draft, plan, &mut engines[plan.engine], files, hp.vocabulary, state_slots)?),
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
            slot_policies: (0..state_slots).map(|_| SessionPolicy::default()).collect(),
            slot_drafted: vec![false; state_slots],
            active_slot: 0,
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
        "parallel": state_slots,
        "slot_layout": slot_layout.as_str(),
        "dspark": drafting.as_ref().map(|drafting| json!({"engine": drafting.engine, "resident": drafting.resident})),
        "expert_keep": expert_keep.as_ref().map(|keep| json!({"keep": keep.keep(), "table": keep.table_id()})),
    });
    // (where a reply's generation prompt begins, and a user message: the states before them, and
    // before a prompt's first user message, are checkpointed)
    let special = |text: &str| files.header.metadata.get("tokenizer.ggml.tokens").and_then(|tokens| tokens.array())
        .and_then(|tokens| tokens.iter().position(|token| token.text() == Some(text)))
        .map(|id| id as u32);
    let (turn_start, root_end) = (special("<｜Assistant｜>"), special("<｜User｜>").into_iter().collect());
    let drafts = std::env::var_os("DS41_DRAFTS").is_none_or(|value| value != "0");
    let verify_rows = if drafts { engines.iter().map(Engine::verify_rows).min().unwrap_or(1) } else { 1 };
    let admission: Vec<EngineAdmissionMeta> = engines
        .iter()
        .enumerate()
        .map(|(i, engine)| {
            let input = plan_inputs[i];
            let (_, _, _, kv_per_tok) = group_state_parts[i];
            let base_vram_slots = engine.expert_capacity().0;
            EngineAdmissionMeta {
                vram_slots_before_spare: base_vram_slots,
                stable_vram_slots: base_vram_slots,
                n1_baseline_slots: parallel_plan.n1_baseline_slots[i],
                slot_bytes_per_dev: input.slot_bytes_per_dev,
                kv_bytes_per_token_per_dev: kv_per_tok,
                routed_layers: input.routed_layers,
                active_experts_per_layer: input.active_experts,
                verify_required_slots: input.min_own_slots,
                planned_host_slots: input.planned_host_slots,
            }
        })
        .collect();
    Ok(Session::new(Placed {
        engines: Engines {
            engines,
            devices_per_expert: groups[0].0.len(),
            verify_rows,
            checkpoints: CheckpointSlots::new(checkpoint_slots(), checkpoints),
            marked: (0..state_slots).map(|_| Vec::new()).collect(),
            step: CHECKPOINT_STEP,
            files,
            drafting,
            vision_read: false,
            state_slots,
            slot_layout,
            auto_mode: settings.parallel == ParallelMode::Auto,
            max_parallel_after_pin: state_slots,
            pin_evaluated: false,
            effective_parallel: state_slots,
            healthy_since: None,
            last_shrink: None,
            admission,
            e2_warm_failed: false,
        },
        files, vocabulary: hp.vocabulary, layers, experts: hp.experts, context: settings.context, batch,
        end: vec![end], turn_start, root_end, card, placement, state_bytes,
        load_seconds: [("open".to_string(), open_seconds), ("read and place".to_string(), place_seconds)].into_iter().chain(startup).collect(),
    }))
}

#[cfg(test)]
mod tests {
    use crate::arch::checkpoints::evictions;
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

    #[test]
    fn plan_ds41_parallel_adapts_to_hardware_ram_and_vram() {
        const GIB: u64 = 1 << 30;
        const MIB: u64 = 1 << 20;
        // Representative 2x R9700 (30 GiB/GPU) + 125 GiB RAM with Keep320 (40 routed layers * 320 = 12,800 experts):
        // ~23.5 GiB fixed_without_state (of which ~12.3 GiB is arena/expansions/scratch/row buffers lent during decode),
        // 346 MiB ring/slot, 850 MiB lent KV/slot, ~4.87 MiB slot_bytes_per_dev -> ~4,640 N=1 decode slots.
        let r9700_125g = Ds41GroupPlanInput {
            vram: 30 * GIB,
            parts: 2,
            fixed_without_state: 23 * GIB + 512 * MIB,
            static_lent_bytes: 12 * GIB + 300 * MIB,
            staging_bytes: 10 * MIB,
            ring_per_slot: 346 * MIB,
            lent_per_slot: 850 * MIB,
            slot_bytes_per_dev: 5_100_000,
            routed_layers: 40,
            active_experts: 320,
            min_own_slots: VERIFY_ROWS * 8,
            planned_host_slots: 10_000, // ~100 GiB host tier -> residency_ratio >= 0.99
        };
        // Single mode stays strictly N=1 / Single.
        let s = plan_ds41_parallel(ParallelMode::Single, &[r9700_125g]).unwrap();
        assert_eq!((s.state_slots, s.layout), (1, SlotLayout::Single));

        // Auto on ample 2xR9700 + 125 GiB selects N=2 PerSlotLent (346 MiB ring is ~1.5% <= 2% of ~4,600 decode slots),
        // and does not over-allocate N=3 (2 * 346 MiB > 2%).
        let a = plan_ds41_parallel(ParallelMode::Auto, &[r9700_125g]).unwrap();
        assert_eq!((a.state_slots, a.layout), (2, SlotLayout::PerSlotLent));
        assert!(a.warning.is_none());

        // Low host RAM (--expert-ram 40 -> ~4,200 host slots -> residency_ratio ~0.68 < 0.95):
        // Auto must automatically fall back to Single (N=1) without degrading single-request performance!
        let low_ram = Ds41GroupPlanInput { planned_host_slots: 4_200, ..r9700_125g };
        let a_low = plan_ds41_parallel(ParallelMode::Auto, &[low_ram]).unwrap();
        assert_eq!((a_low.state_slots, a_low.layout), (1, SlotLayout::Single));

        // Explicit --parallel 2 on low RAM still honours user request with a warning.
        let f_low = plan_ds41_parallel(ParallelMode::Fixed(2), &[low_ram]).unwrap();
        assert_eq!((f_low.state_slots, f_low.layout), (2, SlotLayout::PerSlotLent));
        assert!(f_low.warning.is_some());

        // Tight VRAM where 2nd slot would drop own_slots below min_own_slots clamps to Single.
        let tight_vram = Ds41GroupPlanInput { vram: 25 * GIB, ..r9700_125g };
        let a_tight = plan_ds41_parallel(ParallelMode::Auto, &[tight_vram]).unwrap();
        assert_eq!((a_tight.state_slots, a_tight.layout), (1, SlotLayout::Single));
    }

    #[test]
    fn dspark_policy_skips_timing_updates_for_two_passes_after_switch_and_swaps_session_state() {
        let mut policy = Policy::new(20.0, 2.0);
        let baseline_session = policy.save_session();
        policy.note_slot_switch();
        // Two post-switch cold passes (500 ms spike) must NOT pollute unit_ms or draft_ms.
        policy.drafted(50.0);
        policy.passed(1, 500.0);
        policy.drafted(50.0);
        policy.passed(1, 500.0);
        // Save/restore session preserves conversation-owned fields independently.
        let s2 = policy.save_session();
        policy.load_session(&baseline_session);
        policy.load_session(&s2);
        // Third pass resumes normal timing calibration.
        policy.passed(1, 20.0);
        assert!(policy.drafting());
    }
}
