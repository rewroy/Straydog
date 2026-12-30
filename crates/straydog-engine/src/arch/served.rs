//! What a served model of any architecture does with its placed engines (docs/DESIGN.md §10.1,
//! layer 3): continue the sequence they hold when a prompt extends it (or, with engines that keep
//! checkpoints, from where an earlier prompt's reply began), sample, report a request's metrics,
//! and warm the expert stores up with an earlier run's contents. An architecture places its
//! engines (its `serve` module) and drives them through [`Engines`].

use std::time::Instant;

use serde_json::{json, Map, Value};

use crate::constraint::{pick, Constraint};
use crate::drafts::{Ngrams, Policy, LONG_MATCH};
use crate::experts::Contents;
use crate::gpu::{ledger, Backend};
use crate::group::SplitMode;
use crate::model::Rng;
use crate::overview;
use crate::pinned::Pinned;
use crate::sampling::{self, Generated, Sampling};

pub use super::warm::{Warm, Warmed};

/// Suffix of any recoverable two-GPU PartLink timeout error (matches both DeepSeek and NemoChonk void passes).
pub const PART_LINK_VOID_SUFFIX: &str = "part link's wait gave up: the pass is void";

/// Initial automatic parallelism ceiling (Design §3.2).
pub const MAX_AUTO_PARALLEL: usize = 2;

/// Minimum per-slot context when explicitly requesting `--parallel N` `FixedSplit` (Design §3.2).
pub const MIN_SPLIT_CTX: usize = 32_768;

/// Default decode timeslice quantum in emitted tokens when multiple S1 sessions run concurrently.
pub const DEFAULT_DECODE_QUANTUM: usize = 48;

/// Number of target passes after an S1 slot switch excluded from engine timing calibration (Design §2.4).
pub const WARMUP_PASSES_AFTER_SWITCH: usize = 2;

/// Requested concurrency policy (`--parallel <1|N|auto>`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ParallelMode {
    /// Strict single-request serial execution (`N = 1`, byte-for-byte identical placement).
    #[default]
    Single,
    /// Dynamic hardware fitting: selects `IndependentFull` (H1) or `PerSlotLent` (H2-DS41) up to
    /// [`MAX_AUTO_PARALLEL`] only when all zero-regression conditions hold; never chooses `FixedSplit`.
    Auto,
    /// Explicit user-requested parallel slot ceiling (`N >= 2`; allows `FixedSplit` when H1 doesn't fit).
    Fixed(usize),
}

impl ParallelMode {
    pub fn parse(text: &str) -> Result<Self, String> {
        let trimmed = text.trim();
        if trimmed.eq_ignore_ascii_case("auto") {
            return Ok(Self::Auto);
        }
        let n: usize = trimmed
            .parse()
            .map_err(|_| format!("invalid --parallel value {text:?}: expected 1, an integer >= 2, or auto"))?;
        match n {
            0 => Err("invalid --parallel value 0: expected >= 1 or auto".into()),
            1 => Ok(Self::Single),
            n if n <= 16 => Ok(Self::Fixed(n)),
            _ => Err(format!("invalid --parallel value {n}: at most 16 slots are supported")),
        }
    }

    pub fn as_arg(self) -> String {
        match self {
            Self::Single => "1".into(),
            Self::Auto => "auto".into(),
            Self::Fixed(n) => n.to_string(),
        }
    }
}

/// Physical KV/state slot layout chosen by placement (Design §3.2).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SlotLayout {
    #[default]
    Single,
    IndependentFull,
    PerSlotLent,
    FixedSplit,
    SharedPaged,
}

impl SlotLayout {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Single => "single",
            Self::IndependentFull => "independent_full",
            Self::PerSlotLent => "per_slot_lent",
            Self::FixedSplit => "fixed_split",
            Self::SharedPaged => "shared_paged",
        }
    }
}

/// Runtime admission & pressure report returned by [`Engines::admission_check`] (Design §3.4).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AdmissionState {
    /// Currently admitted concurrent active slots (`1..=total_slots`).
    pub effective_parallel: usize,
    /// Pressure label reported in `/props` and `/slots` (`"none"`, `"ram"`, or `"vram_experts"`).
    pub pressure: &'static str,
    /// Optional unprotected `Kept` slot that should be released (`release_slot`) to satisfy VRAM /
    /// 2% `auto` expert-slot caps.
    pub evict_kept_slot: Option<usize>,
}

/// Lifecycle state of an S1 VRAM slot managed by [`Session`] (Design §3.4).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SlotStatus {
    Free,
    Active,
    Kept,
}

/// Outcome of saving a checkpoint slot ([`Engines::checkpoint_save`], [`Engines::checkpoint_captured_save`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CheckpointSaved {
    /// New snapshot was committed into the requested checkpoint slot.
    Saved,
    /// Save was skipped due to host checkpoint budget; any prior snapshot in that slot remains intact.
    SkippedBudget,
}

/// How a drafter chooses its tokens for a request that samples plainly ([`Sampling::plain`]): it draws each from the
/// softmax of its own logits times `inverse_temperature` (the request's), the draw seeded by `seed`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Draw {
    pub inverse_temperature: f32,
    pub seed: u64,
}

/// What an engine proposes after a token: the tokens and, when it drew them ([`Draw`]), each one's probability under the
/// softmax it was drawn from ([`Engines::drawn_row`] has the logits of that softmax); a token without a probability is a
/// point proposal.
#[derive(Clone, Debug, PartialEq)]
pub struct Proposal {
    pub tokens: Vec<u32>,
    pub probabilities: Vec<f32>,
}

/// A deterministic speculative draft tree rooted at `anchor` (`tokens[0]`), ordered topologically
/// (`0 <= parents[i] < i` for `i >= 1`, `len <= 16`). Verified in one single-pass GPU forward call
/// using `depths` for RoPE/logical causal bounds and `ancestors` (`len * 16`, row-major depth -> node index)
/// so each branch attends in the exact logical tile & lane order of sequential decode.
#[derive(Clone, Debug, PartialEq)]
pub struct DraftTree {
    pub tokens: Vec<u32>,
    pub parents: Vec<i32>,
    pub depths: Vec<u32>,
    pub ancestors: Vec<u8>,
    pub children: Vec<Vec<usize>>,
}

/// An engine's drawn drafts as [`sampling::accept_drawn`] asks about them: their probabilities came with the proposal, and the
/// logits row of a rejected one is read from the engine then, for that one alone.
struct Drawn<'a, E: Engines> {
    engines: &'a mut E,
    probabilities: &'a [f32],
    /// Where a row is read to (kept by the reply, so that it is allocated once).
    row: &'a mut Vec<f32>,
    failure: Option<String>,
}

impl<E: Engines> sampling::Proposals for Drawn<'_, E> {
    fn probability(&mut self, slot: usize, _token: u32) -> Option<f64> {
        self.probabilities.get(slot).map(|&probability| f64::from(probability))
    }

    fn row(&mut self, slot: usize) -> &[f32] {
        match self.engines.drawn_row(slot, self.row) {
            Ok(()) => self.row,
            Err(error) => {
                self.failure = Some(error);
                &[]
            }
        }
    }
}

/// Architecture-specific prepared image payload passed to [`Engines::encode_vision`].
pub enum VisionInput<'a> {
    DeepSeek(&'a crate::vision::Patches),
    Inkling(&'a crate::inkling_vision::Prepared),
    Muse(&'a crate::muse_vision::Prepared),
    Nemo(&'a crate::nemo_vision::Prepared),
}

/// An architecture's placed engines, as a session drives them.
pub trait Engines {
    /// One pass over `tokens` (at most a batch) continuing the held sequence: the logits after
    /// the last.
    fn forward(&mut self, tokens: &[u32]) -> Result<Vec<f32>, String>;
    /// Forget the sequence (warm experts stay).
    fn reset(&mut self);
    /// The expert stores' (VRAM hits, host-tier hits, drive reads) so far.
    fn counts(&self) -> (u64, u64, u64);
    /// Routes the host CPU ran so far (experts computed where the host tier holds them).
    fn cpu_routes(&self) -> u64 {
        0
    }
    /// The bytes the expert stores read from the drive so far (every device's share).
    fn drive_bytes(&self) -> u64 {
        0
    }
    /// The expert stores' counters so far (every device's), when the engines stream experts.
    fn store_counts(&self) -> Option<crate::experts::Counts> {
        None
    }
    /// How often the engines' own drafter was asked for a draft since the last call, and how many
    /// tokens each verified (index 0: none, the draft thrown away), when there is one.
    fn take_draft_stats(&mut self) -> Option<(usize, Vec<usize>, f64)> {
        None
    }
    /// Seconds per phase of the passes since the last call, when the engines profile them
    /// (DS41_PROFILE), else nothing; the count restarts.
    fn take_profile(&mut self) -> Vec<(&'static str, f64)> {
        Vec::new()
    }
    /// The experts the stores hold, least recently used first: in VRAM, and only in the host tier.
    fn contents(&self) -> Contents;
    /// Start warming the stores up with these experts, least recently used first: the reads in
    /// flight, and how far into `vram` and `host` it went (the rest waits for room).
    fn warm(&mut self, vram: &[(usize, usize)], host: &[(usize, usize)]) -> Result<(usize, usize, usize), String>;
    /// Of a warm-up's lists (least recently used first), what the stores' slots hold, each
    /// expert's layer to whichever store holds that layer now: the most recent of each.
    fn fit_warm(&self, vram: Vec<(usize, usize)>, host: Vec<(usize, usize)>) -> Contents {
        (vram, host)
    }
    /// Tell the stores the recency rank (a higher one is more recent) that a coming [`warm`](Self::warm)
    /// gives these experts when it places them, so that an earlier run's order holds whatever order
    /// they are read in. Each rank is older than anything a request touches afterwards.
    fn rank_warm(&mut self, _ranks: &[((usize, usize), u64)]) {}
    /// How many passes used each expert since the start (or [`clear_uses`](Self::clear_uses)), as
    /// (layer, expert, passes): only decode and verify passes, which take the experts a model
    /// favors (a long prompt's take nearly every one).
    fn uses(&self) -> Vec<(usize, usize, u32)> {
        Vec::new()
    }
    /// Forget the passes counted so far.
    fn clear_uses(&mut self) {}
    /// Of `window` (the experts likeliest to be used first), those the stores' free slots take now,
    /// into VRAM and into the host tier, each in the window's order; none when the stores have no
    /// room to spare. Experts a store holds are not planned again.
    fn fill_plan(&self, _window: &[(usize, usize)]) -> Contents {
        (Vec::new(), Vec::new())
    }
    /// Take the landed reads, without waiting; the reads still in flight.
    fn poll(&mut self) -> Result<usize, String>;
    /// Where the routed experts are, for the dashboard: in VRAM, and in host memory alone. The stores' contents, unless the engines place
    /// their experts without a store.
    fn shown_experts(&self) -> Contents {
        self.contents()
    }
    /// How often each expert was used, for the dashboard, as [`uses`](Self::uses) lists them.
    fn shown_uses(&self) -> Vec<(usize, usize, u32)> {
        self.uses()
    }
    /// Host memory the engines hold beside what their devices count ([`Backend::held`]), as (part, bytes).
    fn host_held(&self) -> Vec<(&'static str, u64)> {
        Vec::new()
    }
    /// Each device's bytes of other parts that its expert store has as slots now, as (part, bytes), in the order of [`gpus`](Self::gpus);
    /// empty where nothing is lent.
    fn lent(&self) -> Vec<Vec<(&'static str, u64)>> {
        Vec::new()
    }
    /// Each layer's K/V bytes and whether that and its feed-forward weights lie in host memory (`kv_bytes`, `kv_host`, `ffn_host`), for the
    /// dashboard, where the engines place layer by layer.
    fn shown_layers(&self) -> Value {
        Value::Null
    }
    /// The devices that each read part of an expert.
    fn devices_per_expert(&self) -> usize;
    fn gpus(&self) -> Vec<&Backend>;
    /// Lightweight GPU health probe (`mark(Stream::Compute)` + `mark_done(mark, true)` across all devices)
    /// used to distinguish a request-level vision failure (`Rejected`) from a dead device (`EngineLost`).
    fn check_device_health(&mut self) -> Result<(), String> {
        Ok(())
    }
    /// Wait for the stores' reads and copies (before the process ends).
    fn settle(&mut self) -> Result<(), String>;
    /// After the first passes (the runtime has taken what it keeps beside the counted buffers): lend
    /// the expert stores the VRAM the cards still have spare. Each engine's expert slots then; none:
    /// nothing is lent.
    fn lend_spare(&mut self) -> Result<Vec<usize>, String> {
        Ok(Vec::new())
    }
    /// Between requests: a few of the stores' write-backs that make room for the next prefill's
    /// experts; whether the room is made.
    fn make_room(&mut self) -> Result<bool, String> {
        Ok(true)
    }
    /// Between requests, and every few seconds while none comes: where the machine's available memory has run short beside the
    /// expert stores' host tier, give some of the tier back.
    fn tend_memory(&mut self) -> Result<(), String> {
        Ok(())
    }
    /// Perform idle-only vision weight warmup (decoupled from `tend_memory` so active generation
    /// Quantum boundaries never stall on initial vision encoder reads).
    fn warm_vision_idle(&mut self) {}
    /// Whether the engine's `SessionStore` is currently under RAM pressure (< 4 GiB available).
    fn is_ram_pressured(&self) -> bool {
        false
    }
    /// Start reading what passes over `tokens` (continuing the held sequence) will read from the
    /// drive (DeepSeek-V4.1's Engram rows), behind the pass before them; a pass reads them itself
    /// otherwise.
    fn prefetch_ahead(&mut self, _tokens: &[u32], _now: usize) -> Result<(), String> {
        Ok(())
    }
    /// Whether the engines read images (DeepSeek-V4.1 beside its vision encoder).
    fn vision(&self) -> bool {
        false
    }
    /// Encode prepared image payloads into the model's embedding space (one `Vec<f32>` per image).
    fn encode_vision(&mut self, _images: &[VisionInput<'_>]) -> Result<Vec<Vec<f32>>, String> {
        Err("this model reads no images".into())
    }
    /// Checkpoint / conversation wire-format layout key for the ready frame (`prefix.layout`).
    /// Must change whenever the architecture's checkpoint serialization or active weights layout changes.
    fn prefix_layout(&self, placement: &Value) -> String {
        format!("deepseek41 checkpoint 1 layers {}", placement["layers"])
    }
    /// The rows the next passes embed at image positions: each span's first position and its rows.
    fn set_images(&mut self, _spans: Vec<(usize, std::sync::Arc<Vec<f32>>)>) {}
    /// Copies of the sequence state the engines keep ([`Engines::checkpoint`]); none: a session
    /// continues only a sequence the prompt extends.
    fn checkpoints(&self) -> usize {
        0
    }
    /// Save the sequence state (its position too) to checkpoint `slot`, or restore it from there.
    /// A restore keeps the K/V below the checkpoint's position, which must be its sequence's,
    /// unless the checkpoints are whole ([`Engines::whole_checkpoints`]).
    fn checkpoint(&mut self, _slot: usize, _save: bool) -> Result<(), String> {
        Err("these engines keep no checkpoints".into())
    }
    /// Save the current sequence state into checkpoint `slot`, explicitly reporting whether the
    /// snapshot was stored (`Saved`) or skipped due to host budget (`SkippedBudget`, leaving any
    /// prior occupant intact).
    fn checkpoint_save(&mut self, slot: usize) -> Result<CheckpointSaved, String> {
        self.checkpoint(slot, true)?;
        Ok(CheckpointSaved::Saved)
    }
    /// Keep, from the next pass over `position` (past its first token, before its last), the sequence state there, for
    /// [`Engines::checkpoint_captured`]; None: no longer. Whether these engines can (else a checkpoint there takes a pass).
    fn capture_at(&mut self, _position: Option<usize>) -> bool {
        false
    }
    /// Save the state the last pass kept at the captured position to checkpoint `slot`, as [`Engines::checkpoint`] saves the
    /// held one.
    fn checkpoint_captured(&mut self, _slot: usize) -> Result<(), String> {
        Err("these engines keep no state partway into a pass".into())
    }
    /// Save the captured sequence state into checkpoint `slot`, distinguishing `Saved` vs `SkippedBudget`.
    fn checkpoint_captured_save(&mut self, slot: usize) -> Result<CheckpointSaved, String> {
        self.checkpoint_captured(slot)?;
        Ok(CheckpointSaved::Saved)
    }
    /// The checkpoint slot a budget gives up last (the conversation root's), if any.
    fn keep_checkpoint(&mut self, _slot: Option<usize>) {}
    /// The most recent conversation turn's checkpoint slot (evicted second-to-last under RAM
    /// pressure, just before the kept root, to protect single-user resumption).
    fn recent_turn_checkpoint(&mut self, _slot: Option<usize>) {}
    /// Pin/unpin a checkpoint slot against budget and RAM-pressure eviction (e.g. a newly created
    /// root awaiting deferred `prefix_state` export).
    fn pin_checkpoint(&mut self, _slot: usize, _pinned: bool) {}
    /// Pre-allocation guard for S2 checkpoint offloads and temporary export buffers (refuses when
    /// available RAM is under 4 GiB or would drop below 4 GiB).
    fn can_accept_s2(&mut self, _required: u64) -> bool {
        true
    }
    /// Whether a checkpoint holds the whole sequence state, positional too: restored after any
    /// other sequence (a conversation come back to after another), not only below a common prefix.
    fn whole_checkpoints(&self) -> bool {
        false
    }
    /// About the bytes [`Engines::export_checkpoint`] gives for `slot` (what its copies hold in host memory).
    fn checkpoint_bytes(&self, _slot: usize) -> u64 {
        0
    }
    /// About the host bytes a checkpoint of a sequence of `tokens` takes (0: not known).
    fn state_bytes(&self, _tokens: usize) -> u64 {
        0
    }
    /// Checkpoint `slot`'s state as bytes, for a later start ([`Engines::import_checkpoint`]): the kept conversation.
    fn export_checkpoint(&mut self, _slot: usize) -> Result<Vec<u8>, String> {
        Err("these engines keep no conversation".into())
    }
    /// Take [`Engines::export_checkpoint`]'s bytes (another start's) into checkpoint `slot`, checked to the byte against these engines:
    /// the tokens its sequence holds. Refused with nothing changed if they differ.
    fn import_checkpoint(&mut self, _slot: usize, _bytes: &[u8], _tokens: &[u32]) -> Result<usize, String> {
        Err("these engines keep no conversation".into())
    }
    /// Save a mark of the sequence state where it is, in the place of the oldest of the [`MARKS`] kept (None), or go back to
    /// the mark taken when the sequence was this long: whether one is now held, or the sequence is back at it. A mark is
    /// light (no copy of what a longer sequence only adds to) and is good only while the held sequence extends it; engines
    /// that keep none say so.
    fn mark(&mut self, _back_to: Option<usize>) -> Result<bool, String> {
        Ok(false)
    }
    /// Whether checkpoint `slot` still holds its state (whole checkpoints may give theirs up to
    /// a budget).
    fn holds(&self, _slot: usize) -> bool {
        true
    }
    /// The most tokens [`Engines::verify`] takes in a pass (1: the engines verify no drafts).
    fn verify_rows(&self) -> usize {
        1
    }
    /// Propose tokens after `anchor` (chosen but not fed yet), without advancing target state.
    /// None uses prompt lookup; Some(empty) declines this round without that fallback.
    /// Candidates are capped at `max` and the request's remaining output. After verification,
    /// [`Engines::rewind`] must also restore any drafter state to the retained prefix.
    ///
    /// With `draw` (the request samples plainly: [`Sampling::plain`]) a drafter that can may draw its tokens
    /// from the softmax of its own logits at the request's temperature and give those logits with them
    /// ([`Proposal::drawn`]): speculative sampling keeps a drawn token with the overlap of the two
    /// distributions' probability, more than a token it did not draw.
    fn draft(&mut self, _anchor: u32, _max: usize, _draw: Option<Draw>) -> Result<Option<Proposal>, String> {
        Ok(None)
    }
    /// Optional sparse-distribution drafter for any non-greedy `Sampling` (including `top_p`, `top_k`,
    /// `min_p`): returns `(tokens, sparse_distributions)` where each `sparse_distributions[i]` is the
    /// normalized small support `Vec<(u32, f64)>` (`sum == 1.0`) from which `tokens[i]` was drawn.
    /// Returning `Ok(None)` delegates to [`Engines::draft`].
    fn draft_sparse(&mut self, _anchor: u32, _max: usize, _sampling: &Sampling, _seed: u64) -> Result<Option<(Vec<u32>, Vec<Vec<(u32, f64)>>)>, String> {
        Ok(None)
    }
    /// Read into `into` the logits row (the vocabulary wide) that the draft in `slot` of the last [`Engines::draft`] was drawn from
    /// the softmax of ([`Proposal::probabilities`]); asked for only when the target rejects that draft, before the next draft.
    fn drawn_row(&mut self, _slot: usize, _into: &mut Vec<f32>) -> Result<(), String> {
        Err("this engine's drafts are not drawn".into())
    }
    /// One pass over `tokens` (at most [`Engines::verify_rows`]) continuing the held sequence: the
    /// logits after each, `tokens.len()` rows of the vocabulary. Each row is what feeding the
    /// tokens one at a time gives.
    fn verify(&mut self, _tokens: &[u32]) -> Result<Vec<f32>, String> {
        Err("these engines verify no drafts".into())
    }
    /// Like [`Engines::verify`], writing flat `[tokens.len() * vocab]` logits into a reusable
    /// buffer `into` to avoid per-pass multi-megabyte allocation and zero-fill.
    fn verify_into(&mut self, tokens: &[u32], into: &mut Vec<f32>) -> Result<(), String> {
        *into = self.verify(tokens)?;
        Ok(())
    }
    /// Optional fast-path single-step decode returning sorted top-`top_k` `(logit, token_id)` for
    /// the last token computed on GPU (avoiding full-vocabulary D2H transfer). Full logits remain
    /// readable via [`Engines::last_verify_logits`] on fallback.
    fn forward_top(&mut self, _tokens: &[u32], _top_k: usize) -> Result<Option<Vec<(f32, u32)>>, String> {
        Ok(None)
    }
    /// Optional fast-path single-step decode returning sorted top-`top_k` `(logit, token_id)` and
    /// exact softmax partition sum `Z` for the last token computed on GPU.
    fn forward_top_p(
        &mut self,
        _tokens: &[u32],
        _top_k: usize,
        _temperature: f64,
    ) -> Result<Option<(Vec<(f32, u32)>, f64)>, String> {
        Ok(None)
    }
    /// Optional fast-path verify returning sorted raw top-`top_k` `(logit, token_id)` per row
    /// computed on GPU (avoiding full-vocabulary D2H readback). Returning `Ok(None)` falls back
    /// to [`Engines::verify_into`]. When `Some` is returned, full logits remain readable via
    /// [`Engines::last_verify_logits`] if a presence-penalty proof requires fallback.
    fn verify_top(&mut self, _tokens: &[u32], _top_k: usize) -> Result<Option<Vec<Vec<(f32, u32)>>>, String> {
        Ok(None)
    }
    /// Optional fast-path verify returning sorted raw top-`top_k` `(logit, token_id)` per row
    /// together with each row's exact softmax partition sum `Z = sum_j exp((l_j - max) / temperature)`
    /// computed on GPU for zero-copy `top_p` / `min_p` acceptance ([`sampling::try_accept_top_p`]).
    /// Returning `Ok(None)` falls back to [`Engines::verify_into`].
    fn verify_top_p(
        &mut self,
        _tokens: &[u32],
        _top_k: usize,
        _temperature: f64,
    ) -> Result<Option<(Vec<Vec<(f32, u32)>>, Vec<f64>)>, String> {
        Ok(None)
    }
    /// Name of the engine's speculative drafter for logs and telemetry (`"DSpark"` by default).
    fn drafter_name(&self) -> &'static str {
        "DSpark"
    }
    /// Read the full flat logits retained from the last [`Engines::verify_top`] call.
    fn last_verify_logits(&mut self) -> Result<Vec<f32>, String> {
        Err("these engines do not retain last verify logits".into())
    }
    /// After a verify: keep the first `keep` of its tokens, the state as though only they had been
    /// fed.
    fn rewind(&mut self, _keep: usize) -> Result<(), String> {
        Err("these engines verify no drafts".into())
    }
    /// Optional deterministic speculative draft tree rooted at `anchor` (up to `max_nodes` nodes,
    /// max depth `max_depth`). Returning `Ok(None)` uses linear drafting.
    fn draft_tree(
        &mut self,
        _anchor: u32,
        _max_nodes: usize,
        _max_depth: usize,
        _sampling: &Sampling,
    ) -> Result<Option<DraftTree>, String> {
        Ok(None)
    }
    /// Verify a [`DraftTree`] writing flat `[tree.tokens.len() * vocab]` logits into `into`.
    fn verify_tree_into(&mut self, _tree: &DraftTree, _into: &mut Vec<f32>) -> Result<(), String> {
        Err("these engines verify no draft trees".into())
    }
    /// Optional GPU top-K fast path for [`DraftTree`] verification.
    fn verify_tree_top(&mut self, _tree: &DraftTree, _top_k: usize) -> Result<Option<Vec<Vec<(f32, u32)>>>, String> {
        Ok(None)
    }
    /// Optional GPU top-K + softmax partition sum fast path for [`DraftTree`] verification.
    fn verify_tree_top_p(
        &mut self,
        _tree: &DraftTree,
        _top_k: usize,
        _temperature: f64,
    ) -> Result<Option<(Vec<Vec<(f32, u32)>>, Vec<f64>)>, String> {
        Ok(None)
    }
    /// Compact and rewind state after verifying a [`DraftTree`], keeping the winning node path
    /// `path` (`path[0] == 0`, strictly increasing) as contiguous positions `[pos0..pos0 + path.len())`.
    fn rewind_tree(&mut self, _path: &[usize]) -> Result<(), String> {
        Err("these engines verify no draft trees".into())
    }
    /// Number of S1 VRAM state slots placed on this engine (`1` for serial/single-slot mode).
    fn total_slots(&self) -> usize {
        1
    }
    /// Physical KV/state slot layout placed on this engine.
    fn slot_layout(&self) -> SlotLayout {
        SlotLayout::Single
    }
    /// Maximum context length usable by a single S1 slot (`0` means full `Session::context`).
    fn slot_context(&self) -> usize {
        0
    }
    /// Activate S1 VRAM slot `slot`, flushing any deferred drafter state on the previous slot
    /// before switching. No-op when `total_slots() == 1`.
    fn select_slot(&mut self, _slot: usize) -> Result<(), String> {
        Ok(())
    }
    /// Reset only S1 slot `slot` without disturbing any other live or kept slot.
    fn reset_slot(&mut self, slot: usize) {
        if slot == 0 {
            self.reset();
        }
    }
    /// Invalidate only volatile rings (SWA / DFlash2) on `slot` after a recoverable PartLink void
    /// pass, rewinding engine `position`/`history`/pages back to `valid_len` while preserving
    /// Full-KV pages `[0..valid_len)`, lineage, and `admitted_seq`. Returns `true` if handled
    /// in-place, or `false` to fall back to a full `reset_slot`.
    fn invalidate_rings_for_void(&mut self, _slot: usize, _valid_len: usize) -> bool {
        false
    }
    /// Release S1 slot `slot` back to `Free`: completes any pending checkpoint copies reading
    /// from `slot` and restores its lent KV regions to the expert store.
    fn release_slot(&mut self, slot: usize) -> Result<(), String> {
        self.reset_slot(slot);
        Ok(())
    }
    /// Non-destructive check whether `required_tokens` can fit in the `SharedPaged` pool alongside
    /// `active_slots` (assuming any `Kept` slots can be freed if needed).
    fn can_admit_paged_pages(&self, _required_tokens: usize, _active_slots: &[usize]) -> bool {
        true
    }
    /// True if `slot`'s GPU Full-KV prefix is already intact at checkpoint `ckpt_slot` (same
    /// lineage and `position >= ckpt.position`), so restoring `ckpt_slot` keeps `slot`'s shared
    /// pages in-place without clearing or CoW copying them.
    fn slot_checkpoint_intact(&self, _slot: usize, _ckpt_slot: usize) -> bool {
        false
    }
    /// Non-destructive check whether `required_tokens` can fit on `slot` while keeping
    /// `keep_intact_pages` of `slot`'s own already-materialized prefix pages intact in-place
    /// (live continuation or active-slot loop/void retry with shared pages).
    fn can_admit_paged_pages_keeping(
        &self,
        _slot: usize,
        required_tokens: usize,
        active_slots: &[usize],
        _keep_intact_pages: usize,
    ) -> bool {
        self.can_admit_paged_pages(required_tokens, active_slots)
    }
    /// Plan Snapshot-based CoW Prefix Sharing (`M3b`): find a live/kept source slot whose Full-KV
    /// pages `[0..floor(P/256))` match `ckpt_slot` bit-for-bit. Returns `Some((src_slot, shared_full_pages))`.
    fn plan_prefix_share(
        &self,
        _dst_slot: usize,
        _ckpt_slot: usize,
        _active_slots: &[usize],
    ) -> Option<(usize, usize)> {
        None
    }
    /// Non-destructive check whether `required_tokens` can fit while pinning `src_slot` and
    /// zero-copy sharing `shared_full_pages` from `src_slot` (unique physical-page delta accounting).
    fn can_admit_paged_pages_sharing(
        &self,
        _required_tokens: usize,
        _active_slots: &[usize],
        _src_slot: usize,
        _shared_full_pages: usize,
    ) -> bool {
        false
    }
    /// Reserve logical KV pages for `slot` on `SlotLayout::SharedPaged` at request admission
    /// (`Ok(true)` if reserved, `Ok(false)` if the shared pool lacks headroom). When `fresh_admit`
    /// is true, stamps a fresh admission sequence number for oldest-slot deadlock protection.
    fn reserve_slot_pages(
        &mut self,
        _slot: usize,
        _required_tokens: usize,
        _bounded: bool,
        _fresh_admit: bool,
    ) -> Result<bool, String> {
        Ok(true)
    }
    /// Reserve logical KV pages for `slot` while keeping `keep_intact_pages` of `slot`'s own
    /// already-materialized prefix pages intact in-place (preserving shared-page discounts).
    fn reserve_slot_pages_keeping(
        &mut self,
        slot: usize,
        required_tokens: usize,
        _keep_intact_pages: usize,
        bounded: bool,
        fresh_admit: bool,
    ) -> Result<bool, String> {
        self.reserve_slot_pages(slot, required_tokens, bounded, fresh_admit)
    }
    /// Reserve only the physical-page delta (`req_pages - shared_full_pages`) for `slot` prior to
    /// zero-copy prefix sharing from `src_slot`.
    fn reserve_slot_pages_for_share(
        &mut self,
        _slot: usize,
        _required_tokens: usize,
        _src_slot: usize,
        _shared_full_pages: usize,
        _bounded: bool,
        _fresh_admit: bool,
    ) -> Result<bool, String> {
        Ok(false)
    }
    /// Restore `ckpt_slot` into the active slot by zero-copy sharing `shared_full_pages` from
    /// `src_slot` and H2D-restoring only the fractional tail + ring layers (`M3b`).
    fn restore_checkpoint_with_shared_prefix(
        &mut self,
        _ckpt_slot: usize,
        _src_slot: usize,
        _shared_full_pages: usize,
    ) -> Result<(), String> {
        Err("Straydog prefix sharing is not supported by this architecture".into())
    }
    /// Release `slot`'s logical page reservation & admission sequence (used on rollback or release).
    fn release_slot_reservation(&mut self, _slot: usize) {}
    /// Release unused future-output page reservation on `slot` when transitioning to `Kept`.
    fn shrink_slot_reservation(&mut self, _slot: usize) {}
    /// Select a preemptible active victim slot for `SharedPaged` memory pressure, strictly
    /// protecting the oldest active slot (`min admitted_seq`) to prevent deadlocks.
    fn select_preemption_victim(&self, _requester_slot: usize, _active_slots: &[usize]) -> Option<usize> {
        None
    }
    /// Dedicated non-destructive preemption eviction API (Invariant C): saves `slot`'s state to
    /// host checkpoint slot `ckpt_slot` (checking host memory budget first) and ONLY releases
    /// `slot`'s GPU pages after the host save succeeds. Returns `Ok(true)` if evicted, `Ok(false)`
    /// if host budget refused (leaving `slot` and its GPU pages completely intact).
    fn evict_slot_to_host(&mut self, _slot: usize, _ckpt_slot: usize) -> Result<bool, String> {
        Ok(false)
    }
    /// Notify engine timing calibration (e.g. DSpark `Policy`) that an S1 slot switch occurred so
    /// the next [`WARMUP_PASSES_AFTER_SWITCH`] passes are excluded from timing updates.
    fn note_slot_switch(&mut self) {}
    /// Toggle combined single-request full-context mode on `FixedSplit` layouts (called only when
    /// all slots have been reset and no concurrent session is active).
    fn set_combined_single(&mut self, _combined: bool) -> Result<(), String> {
        Ok(())
    }
    /// Warm all placed S1 slots and verify widths before [`Engines::lend_spare`] runs so later
    /// slots do not OOM during first Graph capture (Design §3.2).
    fn warm_all_slots(&mut self, _prompt: &[u32]) -> Result<(), String> {
        Ok(())
    }
    /// Downgrade multi-slot S1 placement back to `Single` if startup slot warmup fails (P1-5).
    fn downgrade_to_single(&mut self) -> Result<(), String> {
        Ok(())
    }
    /// Evaluate dynamic admission control (`vram_experts` pressure, post-pin `residency_ratio`
    /// clamping, 10 s wall-clock recovery, and `auto` 2% `Kept` cap excluding `protected_kept`).
    fn admission_check(
        &mut self,
        _active_slots: &[usize],
        _kept_slots: &[usize],
        _protected_kept: Option<usize>,
        _expected_new_tokens: usize,
    ) -> AdmissionState {
        AdmissionState {
            effective_parallel: self.total_slots().max(1),
            pressure: if self.is_ram_pressured() { "ram" } else { "none" },
            evict_kept_slot: None,
        }
    }
    /// Hint to streaming-expert engines (DS41) whether a concurrent multi-pass prefill is active
    /// alongside other tasks so the large prefill arena can be held across interleaved decode
    /// quantums instead of thrashing `restore_region`/`reclaim_region` every pass (Design §7.2).
    fn set_hold_prefill_arena(&mut self, _hold: bool) -> Result<(), String> {
        Ok(())
    }
    /// Whether this engine supports E2 continuous slot batching (shared GEMM/Head + per-slot KV/Attn).
    fn supports_batch_decode(&self) -> bool {
        false
    }
    /// Maximum combined rows across all slots in a single E2 batched forward pass.
    fn batch_max_total_rows(&self) -> usize {
        0
    }
    /// Optionally draft speculative trees for 2+ E2 slots in one batched GPU pass (S2-3).
    /// Returns `Ok(Some(trees))` aligned 1:1 with `requests`, or `Ok(None)` when unsupported.
    fn draft_trees_batch(
        &mut self,
        _requests: &[BatchDraftSlot],
    ) -> Result<Option<Vec<Option<DraftTree>>>, String> {
        Ok(None)
    }
    /// Execute one E2 batched forward pass across 2+ distinct S1 slots.
    fn forward_batch(&mut self, _inputs: &[BatchForwardSlot<'_>]) -> Result<Vec<BatchForwardOutput>, String> {
        Err("these engines do not support E2 batched decode".into())
    }
    /// Read full `[rows * vocab]` logits for one slot's slice from the last [`Engines::forward_batch`].
    fn read_batch_logits_slice(&mut self, _row_off: usize, _rows: usize) -> Result<Vec<f32>, String> {
        Err("these engines do not support E2 batched decode".into())
    }
    /// Commit one slot's accepted tokens, KV/tap compaction, and drafter ingest after [`Engines::forward_batch`].
    #[allow(clippy::too_many_arguments)]
    fn commit_batch_slot(
        &mut self,
        _slot: usize,
        _row_off: usize,
        _rows_fed: usize,
        _pos0: usize,
        _path: &[usize],
        _accepted_tokens: &[u32],
    ) -> Result<(), String> {
        Err("these engines do not support E2 batched decode".into())
    }
    /// Commit 2+ E2 slots in one batched call with per-slot error isolation (S2-4: allows packing
    /// accepted taps and running one shared drafter ingest pass across valid slots). Defaults to
    /// isolated sequential `commit_batch_slot` so one failing slot never aborts healthy peers.
    fn commit_batch_slots(&mut self, items: &[BatchCommitSlot<'_>]) -> Vec<Result<(), String>> {
        items
            .iter()
            .map(|it| {
                self.commit_batch_slot(
                    it.slot,
                    it.row_off,
                    it.rows_fed,
                    it.pos0,
                    it.path,
                    it.accepted_tokens,
                )
            })
            .collect()
    }
    /// Synchronize internal drafter active-slot cursor back to `Engine.active_slot` after an E2 round.
    fn sync_batch_slot(&mut self) {}
}

/// Per-slot input to [`Engines::draft_trees_batch`].
pub struct BatchDraftSlot {
    pub slot: usize,
    pub anchor: u32,
    pub max_nodes: usize,
    pub max_depth: usize,
    pub temperature: f64,
}

/// Per-slot input to [`Engines::commit_batch_slots`].
pub struct BatchCommitSlot<'a> {
    pub slot: usize,
    pub row_off: usize,
    pub rows_fed: usize,
    pub pos0: usize,
    pub path: &'a [usize],
    pub accepted_tokens: &'a [u32],
}

/// Per-slot input to [`Engines::forward_batch`].
pub struct BatchForwardSlot<'a> {
    pub slot: usize,
    pub tokens: &'a [u32],
    pub tree: Option<(&'a [u32], &'a [u8])>,
    pub top_k: Option<(usize, Option<f64>)>,
}

/// Per-slot readback payload returned by [`Engines::forward_batch`].
pub enum BatchReadPayload {
    TopK {
        rows: Vec<Vec<(f32, u32)>>,
        totals: Option<Vec<f64>>,
    },
    FullLogits(Vec<f32>),
}

/// Per-slot output returned by [`Engines::forward_batch`].
pub struct BatchForwardOutput {
    pub slot: usize,
    pub row_off: usize,
    pub rows: usize,
    pub pos0: usize,
    pub read: BatchReadPayload,
}

/// One decode-ready task participating in [`Session::step_batch_decode_round`].
pub struct BatchDecodeEntry<'a> {
    pub task: &'a mut SessionTask,
    pub cancelled: &'a dyn Fn() -> bool,
    pub emit: &'a mut dyn FnMut(u32),
    pub constraint: Option<&'a mut Constraint>,
}

/// Per-task outcome of [`Session::step_batch_decode_round`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BatchTaskOutcome {
    Continue,
    Done,
    Failed(String),
}

/// Per GPU: VRAM kept beside what a placement counts (dense weights, sequence state, a pass's rows,
/// the scratch and the expert slots) for the runtime's own memory, which Straydog's budget does
/// not see: code, BLAS handles, graphs, kernels' scratch. Measured as the card's peak (sysfs) less
/// the counted bytes over cold, follow-up, 4K-document and warm requests: DeepSeek-V4.1 on two
/// R9700s 0.83-0.97 GiB (a 12.9K-token prefill included), Qwen3.6 at --vram 6 on one 0.93-1.04
/// GiB (more with a larger prefill batch). 1.5 GiB left the card 0.06 GiB under the budget at its
/// peak; this keeps ~0.2 GiB.
pub const RESERVE: u64 = 13 << 27;
pub const SCRATCH: u64 = 512 << 20;
/// Without a host tier budget, Straydog takes this share of the host memory in all, and the
/// experts' host tier what its other host memory leaves of it: the row cache, and the rest below.
/// (On a machine of 125 GiB, DeepSeek-V4.1's tier is then 103 GiB, Straydog's own memory 104 GiB:
/// an agent's turn reads half what it did from the drive at 0.75.)
pub const HOST_SHARE: f64 = 0.85;
/// The worker's host memory beside the tier and the row cache: the GPU runtime, the verity
/// trees' level-0 caches, read buffers and the passes' host copies.
pub const HOST_OTHER: u64 = 2 << 30;
/// Available physical RAM left free to the OS and other processes when automatically sizing the
/// host tier (matching DeepSeek-V4.1's `HOST_FLOOR + HOST_MARGIN` target of 7 GiB).
pub const HOST_KEEP_FREE: u64 = 7 << 30;

/// The experts' host tier: as given, else what Straydog's other host memory (the row cache and
/// the rest) leaves of its share of the host memory and of what is currently available on the
/// machine; never more than the experts VRAM lacks.
pub fn host_tier(settings: &Settings, beyond_vram: u64) -> u64 {
    host_tier_with_available(settings, beyond_vram, crate::host::available_bytes())
}

/// [`host_tier`] with the machine's currently available physical memory passed in directly (0 when unknown).
pub(crate) fn host_tier_with_available(settings: &Settings, beyond_vram: u64, available: u64) -> u64 {
    settings.host_expert_bytes.unwrap_or_else(|| {
        let overhead = settings.row_cache_bytes.saturating_add(HOST_OTHER);
        let by_total = ((settings.host_memory_bytes as f64 * HOST_SHARE) as u64).saturating_sub(overhead);
        let capped = if available > 0 {
            let by_available = available.saturating_sub(HOST_KEEP_FREE.saturating_add(overhead));
            by_total.min(by_available)
        } else {
            by_total
        };
        capped.min(beyond_vram)
    })
}

/// `parts` consecutive layer ranges covering `layers`, cut only at `cuts`, the fullest part (its
/// `load` over its device's budget, `budgets` in part order) as empty as it can be; None when
/// there are too few cuts.
pub fn split_layers(layers: usize, cuts: &[usize], load: &dyn Fn(std::ops::Range<usize>) -> u64, budgets: &[u64])
                    -> Option<Vec<std::ops::Range<usize>>> {
    let parts = budgets.len();
    if parts <= 1 {
        return Some(std::iter::once(0..layers).collect());
    }
    if cuts.len() + 1 < parts {
        return None;
    }
    // Over every choice of cuts (few layers: exhaustive DP). best[part][end]: the fullest part's
    // share of its budget and the part ends, for `part` parts ending at `end`.
    type Choice = Option<(u128, Vec<usize>)>;
    let share = |range: std::ops::Range<usize>, part: usize| ((load(range) as u128) << 64) / budgets[part].max(1) as u128;
    let mut best: Vec<Vec<Choice>> = vec![vec![None; layers + 1]; parts + 1];
    best[0][0] = Some((0, Vec::new()));
    for part in 1..=parts {
        let ends: Vec<usize> = if part == parts { vec![layers] } else { cuts.to_vec() };
        for &end in &ends {
            let starts = std::iter::once(0).chain(cuts.iter().copied()).filter(|&start| start < end);
            let mut choice: Choice = None;
            for start in starts {
                if let Some((worst, path)) = &best[part - 1][start] {
                    let candidate = (*worst).max(share(start..end, part - 1));
                    if choice.as_ref().is_none_or(|(value, _)| candidate < *value) {
                        let mut path = path.clone();
                        path.push(end);
                        choice = Some((candidate, path));
                    }
                }
            }
            best[part][end] = choice;
        }
    }
    let (_, ends) = best[parts][layers].clone()?;
    let mut start = 0;
    Some(ends.into_iter().map(|end| { let range = start..end; start = end; range }).collect())
}

/// How a served model is placed.
pub struct Settings {
    pub devices: Vec<usize>,
    /// With several GPUs: Experts splits every layer across them (experts by rows), Layer gives
    /// each a range of layers.
    pub split_mode: SplitMode,
    /// Each GPU's VRAM budget, in `devices` order.
    pub vram_bytes: Vec<u64>,
    pub context: usize,
    /// Most tokens one pass takes (a prompt is prefilled in chunks of this many); 0 lets DeepSeek-V4.1's
    /// placement choose from the GPUs' budgets.
    pub batch: usize,
    /// The experts' host tier; None plans it from `host_memory_bytes`.
    pub host_expert_bytes: Option<u64>,
    pub host_memory_bytes: u64,
    /// Host memory caching the gathered tables' rows (the Engram table), read from the drive as
    /// needed and verified as read; 0 reads them through the mapping.
    pub row_cache_bytes: u64,
    /// Prefill products as FP16 GEMMs with F32 sums (`--gemm fp16`), where an architecture takes them.
    pub half_gemm: bool,
    /// Whether the model drafts with its bundle's DSpark drafter where the file is there: false with `draft_max = 0` given.
    pub drafts: bool,
    /// Explicit speculative draft count (`--draft-max`), or 0 for the architecture's default.
    pub draft_max: usize,
    /// Optional explicit companion drafter path (`--model-draft` / `-md`); `None` auto-discovers beside the model.
    pub drafter: Option<std::path::PathBuf>,
    /// Optional explicit vision projector path (`--mmproj`); `None` auto-discovers beside the model where supported.
    pub mmproj: Option<std::path::PathBuf>,
    /// LoRA adapters (`--lora`, `--lora-scaled`) and their strengths, in order; an architecture that applies none refuses any.
    pub lora: Vec<(std::path::PathBuf, f32)>,
    /// Requested concurrent execution policy (`--parallel <1|N|auto>`).
    pub parallel: ParallelMode,
}

/// The sequence state saved where a prompt's reply began (or, the root, where its system prompt
/// ended), and the tokens before it.
struct Checkpoint {
    slot: usize,
    tokens: Vec<u32>,
    root: bool,
}

/// The new tokens of a prompt from which its progress is told before its first pass (a shorter one's pass ends about as soon).
const PROGRESS_AT_ONCE: usize = 4096;

/// A kept conversation's sections ([`Session::export_conversation`]): its tokens, then the engines' checkpoint.
const KEPT_TOKENS: u64 = u64::from_le_bytes(*b"KEPTTOKS");
const KEPT_CHECKPOINT: u64 = u64::from_le_bytes(*b"KEPTSNAP");
/// The fewest tokens a kept conversation has: a one-off question (a server's health check after a start) is no conversation to take
/// back, and it would take the place of the one the person was in.
const KEPT_MINIMUM: usize = 1024;

/// The fewest tokens a system prompt has to be checkpointed as a conversation's root (a shorter
/// one prefills in about a second).
const ROOT_MINIMUM: usize = 1024;

/// Which checkpoint gives its slot up when all are taken and the state `history` is to be saved: an
/// earlier turn of the same conversation first (one whose tokens `history` extends: the newer turn
/// replaces it), the oldest of them; else the oldest turn of any conversation; the root last. A
/// helper conversation sent to the same server (an agent's sub-agent, some tens of requests with its
/// own system prompt) so reuses its own slot, and the conversation it interrupted keeps its latest
/// turn to come back to, where taking the oldest turn of any conversation gave all of them up.
fn evicted(checkpoints: &[Checkpoint], history: &[u32]) -> usize {
    checkpoints.iter().position(|checkpoint| !checkpoint.root && history.starts_with(&checkpoint.tokens))
        .or_else(|| checkpoints.iter().position(|checkpoint| !checkpoint.root))
        .unwrap_or(0)
}

/// The conversation roots kept as roots: the last two system prompts' states. With one, a second client's request (a team's test, a
/// helper with its own system prompt) made the first client's root an ordinary checkpoint, which the first client's next conversation
/// then gave up as an earlier turn of its own (see [`evicted`]), so the conversation after that read its whole system prompt again:
/// on two R9700 with DeepSeek-V4.1 two clients taking turns, each with a 5.8K-token system prompt and a new question, waited 3.4 to
/// 3.5 s for the first token of every other new conversation, and 0.3 to 0.5 s where the root was still there.
const ROOTS: usize = 2;

/// The roots that become ordinary checkpoints when a root of `history` is saved: the oldest, so that [`ROOTS`] stay with the new one
/// (which may be one of them saved again).
fn demoted(checkpoints: &[Checkpoint], history: &[u32]) -> Vec<usize> {
    let others: Vec<usize> = checkpoints.iter().enumerate().filter(|(_, checkpoint)| checkpoint.root && checkpoint.tokens != history)
        .map(|(index, _)| index).collect();
    others[..(others.len() + 1).saturating_sub(ROOTS)].to_vec()
}

/// A root a conversation starts from becomes the latest root (the last in the order): the roots kept are the last ones used,
/// so a stem that every new conversation starts from stays while the roots of the conversations' own system prompts come and go.
/// Where the checkpoint now is.
fn refreshed(checkpoints: &mut Vec<Checkpoint>, index: usize) -> usize {
    if !checkpoints[index].root {
        return index;
    }
    let root = checkpoints.remove(index);
    checkpoints.push(root);
    checkpoints.len() - 1
}

/// Where a prompt whose generation prompt begins with `start` has its turn checkpointed ([`Session::turn_mark`]): [`TURN_BACK`]
/// before the last `start` within its last [`TURN_REACH`] tokens; where that is not past the `reused` tokens the request resumed
/// from (or its root, just saved), there, where the state already is. Put one token past them instead, the token was read alone,
/// by the one-row pass, where a request reading the same prompt from elsewhere read it within a longer pass: on two R9700 with
/// DeepSeek-V4.1 a new conversation's prompt logits from its root differed from the same prompt read from nothing
/// (deepseek41_served), as each start split the prompt where it resumed.
fn turn_at(tokens: &[u32], reused: usize, start: u32) -> Option<usize> {
    let lowest = tokens.len().saturating_sub(TURN_REACH).max(reused + 1);
    let begins = (lowest..tokens.len()).rev().find(|&index| tokens[index] == start)?;
    let turn = begins.saturating_sub(TURN_BACK);
    if turn > reused { Some(turn) } else { (reused > 0).then_some(reused) }
}

/// Where a prompt's system prompt ends (its first user message begins): the index of the first
/// occurrence of `end` in `tokens`, at least [`ROOT_MINIMUM`] tokens in and strictly past `reused`.
fn root_at(tokens: &[u32], reused: usize, end: &[u32]) -> Option<usize> {
    if end.is_empty() || tokens.len() < end.len() {
        return None;
    }
    let root = tokens.windows(end.len()).position(|window| window == end)?;
    (root >= ROOT_MINIMUM && reused < root).then_some(root)
}

/// How far before a prompt's end its reply's generation prompt may begin to be checkpointed.
const TURN_REACH: usize = 64;
/// How far before its reply's generation prompt a turn is checkpointed: the last tokens of the message before it are split otherwise
/// by what follows them in the next prompt. A tool's result that ended `</tool_result>` before the generation prompt was split
/// otherwise where an app's note followed it after a stopped reply: the next prompt agreed one token short of the checkpoint, and an
/// agent's 48K-token conversation was read again from its system prompt (43K tokens, 23.6 s on two R9700s).
const TURN_BACK: usize = 8;

/// A stem is worth a checkpoint where it is this much longer than what the request resumed from.
const STEM_GAIN: usize = 1024;
/// How far before the place two system prompts part their stem ends: the tokens just before it can be split otherwise by what
/// follows them (the first letters of a folder's name, the first digits of a date).
const STEM_BACK: usize = 16;

/// Where the system prompt of a new conversation is checkpointed before its end: at its stem, the beginning it shares with a
/// system prompt the engines read before, when its end is another (a client that writes the folder, the date or its files
/// into its system prompt). Such a prompt extends no root, and was read from its first token each time: two agent tools read
/// their 5.5K- and 7K-token system prompts again at every new conversation (3.8 s on two R9700 with DeepSeek-V4.1), where a
/// client whose system prompt stays the same waits 0.5 s from its root. The next conversation starts from the stem.
/// `agreed`: how far the prompt agrees with what was held or checkpointed; `fed`: where the request resumed; `root`: where its
/// system prompt ends.
fn stem(agreed: usize, fed: usize, root: usize) -> Option<usize> {
    let stem = agreed.min(root).saturating_sub(STEM_BACK);
    (agreed < root && stem >= ROOT_MINIMUM && stem >= fed + STEM_GAIN).then_some(stem)
}

/// The tokens of a reply between two marks of its sequence ([`Engines::mark`]). A client that keeps a long reply only in
/// part (it stopped a file being written at a line's end and has the model go on, or its person pressed stop) sends a prompt
/// that leaves the held sequence a few tokens before its end: the next request then goes on from the last mark, where it
/// read the whole reply again from the checkpoint before it.
const MARK_EVERY: usize = 512;

/// The marks kept, the last ones taken. The last mark alone is of no use to a prompt that leaves the reply before it: a reply
/// stopped a few tokens after a mark and kept to its last whole line (one request in three of a first measurement, where the
/// mark was 4 tokens past the part kept) went back to the checkpoint before the reply all the same. The one before it is then
/// at most [`MARK_EVERY`] tokens further back.
pub const MARKS: usize = 2;

/// Per-S1-slot metadata tracked by [`Session`].
struct SlotMeta {
    history: Vec<u32>,
    marks: Vec<usize>,
    status: SlotStatus,
    last_used: Instant,
    /// Total prompt tokens committed to an in-flight prefill on this slot (so `enforce_admission`
    /// accounts for remaining un-fed prefill KV across pass-boundary yields, Phase 3 P1-1).
    planned_tokens: usize,
    /// Set after a recoverable PartLink void pass invalidated SWA/DFlash2 rings while keeping
    /// Full-KV pages intact: forbids `"live"` / `"step"` resume and forces checkpoint restore (or
    /// full release if the slot finishes without retrying).
    void_dirty: bool,
}

/// A placed model serving one or more concurrent requests across S1 VRAM slots.
pub struct Session<E: Engines> {
    pub engines: E,
    files: &'static Pinned,
    vocabulary: usize,
    pub context: usize,
    pub batch: usize,
    /// The tokens held by `active_slot`, in order (swapped with `slots[s].history` on switch so
    /// the `N == 1` fast path pays zero indirection).
    history: Vec<u32>,
    /// Tokens that end a reply (unsent).
    end: Vec<u32>,
    /// The token a reply's generation prompt begins with (`<|im_start|>`, `<｜Assistant｜>`): the
    /// state before it is checkpointed when the engines keep checkpoints.
    turn_start: Option<u32>,
    /// Whether that state is kept by the pass that reads past it, where the engines can ([`Engines::capture_at`]); else the
    /// tokens after it are a pass of their own (`STRAYDOG_CAPTURE=0`, as for Qwen3.8).
    pub capture_turns: bool,
    /// The token sequence a user message begins with (e.g. `[<｜User｜>]`, `[INST]`, or
    /// `[<|start|>, user, <|message|>]`): the state before a prompt's first is its conversation's
    /// root (system prompt and tools), checkpointed for the next conversation. Empty disables root
    /// checkpointing.
    root_end: Vec<u32>,
    /// Saved states, oldest first: the last ("turn") where the last prompt's reply began, the
    /// earlier ones ("prior") where earlier prompts' did, and the last root ("root").
    checkpoints: Vec<Checkpoint>,
    /// The held sequence's lengths where `active_slot`'s marks were taken ([`Engines::mark`]), oldest first.
    marks: Vec<usize>,
    /// Per-S1-slot tracking (`slots.len() == engines.total_slots().max(1)`).
    slots: Vec<SlotMeta>,
    /// Currently selected S1 slot whose `history`/`marks` live in `self.history`/`self.marks`.
    active_slot: usize,
    /// Most recently completed `Kept` slot (protected from DS41 `auto` 2% cap eviction, matching `--parallel 1`'s live conversation).
    last_kept_slot: Option<usize>,
    /// True while a `FixedSplit` layout is temporarily running a long prompt in combined single-slot mode.
    combined_single: bool,
    /// The last request's prompt tokens that agreed with what was held or checkpointed (more than
    /// it reused when it changed what came before).
    agreed: usize,
    /// The sampling the model card gives, for every mode.
    pub card: Sampling,
    /// How the model was placed (the ready frame shows it).
    pub placement: Value,
    pub state_bytes: u64,
    pub load_seconds: Vec<(String, f64)>,
    pub last_metrics: Map<String, Value>,
    /// Tests only: when set, each request's prompt logits (those its first token is chosen from).
    #[doc(hidden)]
    pub prompt_logits: Option<Vec<f32>>,
    /// The warm-up with an earlier run's experts (see [`Warm`]).
    warmth: Warm,
    /// The layers that have routed experts, and how many each has.
    routed: (Vec<usize>, usize),
}

/// What an architecture's placement gives a session.
pub struct Placed<E: Engines> {
    pub engines: E,
    pub files: &'static Pinned,
    pub vocabulary: usize,
    pub layers: usize,
    pub experts: usize,
    pub context: usize,
    pub batch: usize,
    pub end: Vec<u32>,
    pub turn_start: Option<u32>,
    pub root_end: Vec<u32>,
    pub card: Sampling,
    pub placement: Value,
    pub state_bytes: u64,
    pub load_seconds: Vec<(String, f64)>,
}

/// The sampling a GGUF's `general.sampling.*` gives (the model card's), else neutral.
pub fn card(header: &straydog_gguf::ModelHeader) -> Result<Sampling, String> {
    let number = |key: &str| header.metadata.get(key).and_then(|value| value.float());
    let card = Sampling {
        temperature: number("general.sampling.temp").unwrap_or(1.0),
        top_k: number("general.sampling.top_k").map_or(0, |value| value.max(0.0) as usize),
        top_p: number("general.sampling.top_p").unwrap_or(1.0),
        min_p: number("general.sampling.min_p").unwrap_or(0.0),
        presence_penalty: 0.0,
    };
    card.check()?;
    Ok(card)
}

/// What a reply's decoding did: tokens emitted, tokens fed in how many passes, drafts verified and
/// accepted.
#[derive(Debug, Default, PartialEq)]
struct Decoded {
    emitted: usize,
    fed: usize,
    passes: usize,
    drafted: usize,
    accepted: usize,
    engine_drafted: usize,
    engine_accepted: usize,
    /// The sequence's lengths at the last marks taken ([`MARK_EVERY`], [`MARKS`] of them), the marks taken and the seconds
    /// they took.
    marked: Vec<usize>,
    marks: usize,
    mark_seconds: f64,
    /// Long lookup matches seen ([`WIDE_PROBE`]): how many, the tokens a pass of [`WIDE_PROBE`] drafts would have
    /// emitted for them (its accepted drafts and the token after), and the passes those tokens took.
    wide: (usize, usize, usize),
    /// Those matches by the tokens such a pass would have emitted: index n - 1 for n tokens (1 to [`WIDE_PROBE`] + 1). What
    /// a wider pass would take of a copy, match by match, decides its width against what each row costs.
    wide_runs: [usize; WIDE_PROBE + 1],
}

/// The drafts a long lookup match is measured against (not verified): what a verify pass of eight rows would take of
/// a copy, against the engines' rows now (a diagnostic of whether wider verify passes would pay).
const WIDE_PROBE: usize = 7;

/// A long lookup match being followed: its drafts, the tokens emitted since it was proposed, the passes they took.
struct Probe {
    drafts: Vec<u32>,
    after: Vec<u32>,
    passes: usize,
}

impl Probe {
    /// The match's run once known: (its drafts' accepted count + the token after, the passes the sequence took to
    /// emit that many), or None while the emitted tokens still agree with the drafts.
    fn settled(&self) -> Option<(usize, usize)> {
        let agreed = self.drafts.iter().zip(&self.after).take_while(|(draft, token)| draft == token).count();
        (self.after.len() > agreed).then_some((agreed + 1, self.passes))
    }

    /// One more pass, which emitted `tokens` after those before: into `done` once the run is known (and the probe ends).
    fn passed(probe: &mut Option<Probe>, tokens: &[u32], done: &mut Decoded) {
        let Some(followed) = probe.as_mut() else { return };
        followed.passes += 1;
        followed.after.extend_from_slice(tokens);
        if let Some((tokens, passes)) = followed.settled() {
            (done.wide.0, done.wide.1, done.wide.2) = (done.wide.0 + 1, done.wide.1 + tokens, done.wide.2 + passes);
            done.wide_runs[tokens.clamp(1, WIDE_PROBE + 1) - 1] += 1;
            *probe = None;
        }
    }
}

/// How a drafter is to choose its tokens for a request with this sampling: drawn from its own distribution when
/// the request samples plainly, else by its argmax (the draft is then a point proposal for [`sampling::accept`]).
fn draw_for(sampling: &Sampling, seeds: &mut Rng) -> Option<Draw> {
    sampling.plain().then(|| Draw { inverse_temperature: (1.0 / sampling.temperature) as f32, seed: (seeds.random() * (1u64 << 53) as f64) as u64 })
}

/// Feed `tokens` (any count) through `engines` in passes of at most `batch`, each added to `history`;
/// the logits after the last. Cancelled before any pass (a pass can take many seconds): None, with
/// the history at what was fed. A failure forgets the sequence.
///
/// When `capture_at` is `Some(pos)`, [`Engines::capture_at`] is armed immediately before the final
/// pass only (never across earlier passes) and cleared immediately after that pass finishes.
#[cfg(test)]
fn feed_capturing<E: Engines>(engines: &mut E, history: &mut Vec<u32>, batch: usize, tokens: &[u32],
                              capture_at: Option<usize>, cancelled: &dyn Fn() -> bool,
                              progress: &mut dyn FnMut(usize)) -> Result<Option<Vec<f32>>, String> {
    let mut logits = None;
    for (index, piece) in tokens.chunks(batch).enumerate() {
        if cancelled() {
            return Ok(None);
        }
        // (the next pass's drive reads start before this pass, to land while it runs)
        let (first, ahead) = (index * batch, ((index + 2) * batch).min(tokens.len()));
        let armed = capture_at.is_some() && first + piece.len() == tokens.len();
        if armed {
            engines.capture_at(capture_at);
        }
        let output = if ahead > first + piece.len() { engines.prefetch_ahead(&tokens[first..ahead], piece.len()) } else { Ok(()) }
            .and_then(|()| engines.forward(piece));
        if armed {
            engines.capture_at(None);
        }
        match output {
            Ok(output) => logits = Some(output),
            Err(error) => {
                history.clear();
                engines.reset();
                return Err(error);
            }
        }
        history.extend_from_slice(piece);
        progress(history.len());
    }
    Ok(logits)
}

#[cfg(test)]
fn feed<E: Engines>(engines: &mut E, history: &mut Vec<u32>, batch: usize, tokens: &[u32], cancelled: &dyn Fn() -> bool,
                    progress: &mut dyn FnMut(usize)) -> Result<Option<Vec<f32>>, String> {
    feed_capturing(engines, history, batch, tokens, None, cancelled, progress)
}

/// Phase currently executing inside a resumable [`SessionTask`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StepPhase {
    Prefill,
    Decode,
}

/// Quantum budget passed to a single [`SessionTask::step`] invocation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StepBudget {
    /// Run to completion without yielding between passes (`N == 1` fast path).
    Unlimited,
    /// Yield after executing at most `passes` forward/verify passes (always at a safe pass boundary).
    Passes(usize),
    /// Yield after emitting at least `tokens` decode tokens (always at a safe pass boundary).
    Tokens(usize),
    /// Mixed phase budget (Phase 3): execute at most `prefill_passes` prefill passes before
    /// yielding at a pass boundary; once prefill finishes, emit up to `decode_tokens` tokens
    /// (or yield immediately before decode when `decode_tokens == 0`).
    Slice { prefill_passes: usize, decode_tokens: usize },
}

/// Outcome of one [`SessionTask::step`] invocation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StepOutcome {
    /// Paused cleanly at a safe pass boundary (`rewind` complete; `next` unchecked, unemitted, unfed).
    Yield { emitted_tokens: usize, phase: StepPhase },
    /// Paused cleanly BEFORE executing the next prefill/decode pass because the `SharedPaged`
    /// physical page pool is exhausted (`PagedWriteError::Exhausted`). Caller should preempt the
    /// youngest ticket-holding non-Pinned victim to Host Park and retry.
    NeedPagedPreempt,
    /// Generation completed normally (or was cancelled cleanly).
    Done,
}

/// One contiguous segment of a prompt prefill plan, with an optional post-segment checkpoint action.
#[derive(Clone, Debug, PartialEq, Eq)]
enum SegmentFinish {
    None,
    SaveCheckpoint { root: bool },
    SaveCaptured { position: usize },
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct PrefillSegment {
    start: usize,
    end: usize,
    capture_at: Option<usize>,
    finish: SegmentFinish,
    track_tail: bool,
}

#[derive(Default)]
struct TailAccum {
    tokens: usize,
    seconds: f64,
    vram: u64,
    host: u64,
    drive: u64,
}

/// Resumable pass-by-pass prefill state machine. Each [`PrefillState::step_pass`] executes at most
/// one `forward` pass (arming `capture_at` immediately before the final pass only) so callers can
/// yield cleanly at every pass boundary.
struct PrefillState {
    tokens: Vec<u32>,
    segments: Vec<PrefillSegment>,
    seg_index: usize,
    seg_offset: usize,
    reused: usize,
    resumed_from: &'static str,
    agreed: usize,
    resume_seconds: f64,
    checkpoint_seconds: f64,
    made_root: Option<usize>,
    /// Per-pass accumulated prefill telemetry (isolated from interleaved tasks, Phase 3).
    prefill_seconds: f64,
    vram_hits: u64,
    host_hits: u64,
    drive_reads: u64,
    drive_bytes: u64,
    profile: std::collections::BTreeMap<String, f64>,
    store: Option<crate::experts::Counts>,
    tail: Option<TailAccum>,
    /// Whether the most recently executed `forward` pass inside `step_pass` belonged to a
    /// `track_tail` segment (handles zero-length leading segments accurately, Phase 3 P2-1).
    last_pass_was_tail: bool,
    last_logits: Option<Vec<f32>>,
}

impl PrefillState {
    fn step_pass<E: Engines>(
        &mut self,
        session: &mut Session<E>,
        cancelled: &dyn Fn() -> bool,
        progress: &mut dyn FnMut(usize, usize),
    ) -> Result<Option<Option<Vec<f32>>>, String> {
        self.last_pass_was_tail = false;
        let total = self.tokens.len();
        crate::progress::touch();
        while self.seg_index < self.segments.len() {
            let seg = &self.segments[self.seg_index];
            let seg_len = seg.end - seg.start;
            if seg_len == 0 {
                match seg.finish {
                    SegmentFinish::SaveCheckpoint { root } => {
                        let saving = Instant::now();
                        session.save_checkpoint(root)?;
                        self.checkpoint_seconds += saving.elapsed().as_secs_f64();
                    }
                    SegmentFinish::SaveCaptured { .. } | SegmentFinish::None => {}
                }
                self.seg_index += 1;
                self.seg_offset = 0;
                continue;
            }
            if cancelled() {
                return Ok(Some(None));
            }
            if self.seg_offset == 0 && seg.track_tail {
                self.tail = Some(TailAccum { tokens: seg_len, ..TailAccum::default() });
            }
            self.last_pass_was_tail = seg.track_tail;
            let slice = &self.tokens[seg.start..seg.end];
            let piece_len = (seg_len - self.seg_offset).min(session.batch);
            let piece = &slice[self.seg_offset..self.seg_offset + piece_len];
            let ahead = (self.seg_offset + 2 * session.batch).min(seg_len);
            let is_last_in_seg = self.seg_offset + piece_len == seg_len;
            let armed = is_last_in_seg && seg.capture_at.is_some();
            if armed {
                session.engines.capture_at(seg.capture_at);
            }
            let output = if ahead > self.seg_offset + piece_len {
                session.engines.prefetch_ahead(&slice[self.seg_offset..ahead], piece_len)
            } else {
                Ok(())
            }
            .and_then(|()| session.engines.forward(piece));
            if armed {
                session.engines.capture_at(None);
            }
            match output {
                Ok(logits) => self.last_logits = Some(logits),
                Err(error) => {
                    if error.ends_with(PART_LINK_VOID_SUFFIX) {
                        session.invalidate_active_slot_for_void();
                    } else {
                        session.reset_active_slot();
                    }
                    return Err(error);
                }
            }
            session.history.extend_from_slice(piece);
            crate::progress::touch();
            progress(session.history.len(), total);
            self.seg_offset += piece_len;
            if is_last_in_seg {
                match seg.finish {
                    SegmentFinish::SaveCheckpoint { root } => {
                        let saving = Instant::now();
                        session.save_checkpoint(root)?;
                        self.checkpoint_seconds += saving.elapsed().as_secs_f64();
                    }
                    SegmentFinish::SaveCaptured { position } => {
                        let saving = Instant::now();
                        if let Err(error) = session.save_checkpoint_of(false, Some(position)) {
                            if error.contains("engine lost") {
                                session.reset_active_slot();
                                return Err(error);
                            }
                            eprintln!("WARN Straydog kept no checkpoint at the turn {position} tokens in: {error}");
                        }
                        self.checkpoint_seconds += saving.elapsed().as_secs_f64();
                    }
                    SegmentFinish::None => {}
                }
                self.seg_index += 1;
                self.seg_offset = 0;
            }
            return if self.seg_index >= self.segments.len() {
                Ok(Some(self.last_logits.take()))
            } else {
                Ok(None)
            };
        }
        Ok(Some(self.last_logits.take()))
    }
}

/// Resumable per-session decode state machine holding all session-owned local state from the
/// monolithic `decode()` loop so execution can yield cleanly after any pass boundary.
///
/// Yield invariant (design §4.1):
/// - Between [`DecodeState::step_round`] calls, any previous `verify` pass has been rewound and
///   `next` is an **unchecked, unemitted, unfed** token.
/// - Resuming always runs in exact order: `cancelled / end` check -> `generated.insert` -> `emit`
///   -> `max_new / cancelled` check -> next draft & forward/verify pass.
struct DecodeState {
    vocabulary: usize,
    end: Vec<u32>,
    max_new: usize,
    sampling: Sampling,
    rng: Rng,
    draws: Rng,
    sparse_seeds: Rng,
    generated: Generated,
    rows: usize,
    ngrams: Ngrams,
    policy: Policy,
    done: Decoded,
    probe: Option<Probe>,
    mark_at: usize,
    /// Unchecked, unemitted, unfed next token selected at the end of the previous pass (or prefill).
    next: u32,
    /// True once `next` has already been checked (`end`/`cancelled`), added to `generated`, emitted,
    /// and pushed to `ngrams` (e.g. when an E2 batch falls back to E1 after Step 1, preventing double emit; P0-3).
    next_emitted: bool,
    /// Scratch row buffer for drawn draft rejection reads.
    row: Vec<f32>,
    /// Scratch logits buffer for multi-row verify passes.
    verify_buf: Vec<f32>,
}

impl DecodeState {
    #[allow(clippy::too_many_arguments)]
    fn new<E: Engines>(
        engines: &E,
        history: &[u32],
        logits: &[f32],
        vocabulary: usize,
        end: &[u32],
        max_new: usize,
        sampling: &Sampling,
        seed: u64,
        constraint: Option<&mut Constraint>,
    ) -> Result<Self, String> {
        let mut rng = Rng::new(seed);
        // (the seeds of a drafter's draws come from a generator of their own, so that the choices of this one are those of a
        // drafter that draws nothing)
        let draws = Rng::new(seed ^ 0x6472_6177_5eed_d5a2);
        let sparse_seeds = Rng::new(seed ^ 0x7370_6172_7365_d5a2);
        let generated = Generated::new(vocabulary);
        let rows = engines.verify_rows();
        let mut ngrams = Ngrams::new();
        if rows > 1 {
            ngrams.extend(history);
        }
        let policy = Policy::new(rows);
        let mark_at = history.len() + MARK_EVERY;
        let mut constraint = constraint;
        let next = pick(logits, sampling, &generated, &mut rng, &mut constraint)?;
        Ok(Self {
            vocabulary,
            end: end.to_vec(),
            max_new,
            sampling: sampling.clone(),
            rng,
            draws,
            sparse_seeds,
            generated,
            rows,
            ngrams,
            policy,
            done: Decoded::default(),
            probe: None,
            mark_at,
            next,
            next_emitted: false,
            row: Vec::new(),
            verify_buf: Vec::new(),
        })
    }

    /// Execute one decode round (check `cancelled / end`, emit `self.next`, then run at most one
    /// forward/verify pass and rewind). Returns `Ok(true)` when paused at a safe yield boundary
    /// with the next unchecked/unemitted/unfed token in `self.next`, or `Ok(false)` when finished.
    fn step_round<E: Engines>(
        &mut self,
        engines: &mut E,
        history: &mut Vec<u32>,
        cancelled: &dyn Fn() -> bool,
        emit: &mut dyn FnMut(u32),
        mut constraint: Option<&mut Constraint>,
    ) -> Result<bool, String> {
        let vocabulary = self.vocabulary;
        let sampling = &self.sampling;
        let max_new = self.max_new;
        let rows = self.rows;
        crate::progress::touch();
        if !self.next_emitted {
            if cancelled() || self.end.contains(&self.next) {
                return Ok(false);
            }
            self.generated.insert(self.next);
            emit(self.next);
            self.done.emitted += 1;
            self.next_emitted = true;
            if self.done.emitted == max_new || cancelled() {
                return Ok(false);
            }
            if rows > 1 {
                self.ngrams.push(self.next);
            }
        } else if cancelled() {
            return Ok(false);
        }
        let mut probabilities = Vec::new();
        let mut sparse_proposals: Vec<Vec<(u32, f64)>> = Vec::new();
        if rows > 1 {
            // Start reading the anchor token's row-table entries (e.g. DeepSeek-V4.1's Engram rows)
            // before drafting runs so they overlap with the drafter's ~2.5 ms GPU pass.
            engines.prefetch_ahead(&[self.next], 1)?;
        }
        let (mut drafts, engine_draft) = if rows > 1 && constraint.as_deref().is_none_or(Constraint::takes_drafts) {
            // A long match is verified as it is: those drafts are accepted nearly always (an edit
            // repeats its source), and an engine's draft costs milliseconds to be no better.
            let (proposal, matched) = self.ngrams.propose(rows - 1);
            let mut lookup = None;
            if matched >= LONG_MATCH {
                lookup = Some(self.policy.width(matched).min(proposal.len()));
                if self.probe.is_none() {
                    let (drafts, _) = self.ngrams.propose(WIDE_PROBE);
                    self.probe = (!drafts.is_empty()).then_some(Probe { drafts, after: Vec::new(), passes: 0 });
                }
            }
            match lookup.filter(|&width| width > 0) {
                Some(width) => (proposal[..width.min(max_new - self.done.emitted)].to_vec(), false),
                None => {
                    if constraint.is_none() {
                        let max_depth = (rows - 1).min(max_new - self.done.emitted);
                        if let Some(tree) = engines.draft_tree(self.next, rows, max_depth, sampling)? {
                            if tree.tokens.len() >= 2 {
                                if tree.tokens.iter().any(|&tok| tok as usize >= vocabulary) {
                                    return Err("Straydog engine drafted a tree token out of range".into());
                                }
                                let tree_drafts = tree.tokens.len() - 1;
                                let fast_top_k = if !sampling.needs_logits() {
                                    Some(1usize)
                                } else {
                                    sampling.target_read_top()
                                };
                                let fast_top_p_k = if fast_top_k.is_none() {
                                    sampling.target_read_top_p()
                                } else {
                                    None
                                };
                                let (path, accepted_tokens, token) = if let Some(read_k) = fast_top_k {
                                    if let Some(top) = engines.verify_tree_top(&tree, read_k)? {
                                        (self.done.passes, self.done.fed, self.done.drafted) = (self.done.passes + 1, self.done.fed + tree.tokens.len(), self.done.drafted + tree_drafts);
                                        self.done.engine_drafted += tree_drafts;
                                        if let Some(res) = sampling::try_accept_tree_top(&tree.tokens, &tree.children, &top, vocabulary, sampling, &mut self.generated, &mut self.rng) {
                                            res
                                        } else {
                                            let rows_logits = engines.last_verify_logits()?;
                                            if rows_logits.len() != tree.tokens.len() * vocabulary {
                                                return Err("Straydog engines verified the wrong number of tree logits".into());
                                            }
                                            sampling::accept_tree(&tree.tokens, &tree.children, &rows_logits, vocabulary, sampling, &mut self.generated, &mut self.rng)
                                        }
                                    } else {
                                        engines.verify_tree_into(&tree, &mut self.verify_buf)?;
                                        if self.verify_buf.len() != tree.tokens.len() * vocabulary {
                                            return Err("Straydog engines verified the wrong number of tree logits".into());
                                        }
                                        (self.done.passes, self.done.fed, self.done.drafted) = (self.done.passes + 1, self.done.fed + tree.tokens.len(), self.done.drafted + tree_drafts);
                                        self.done.engine_drafted += tree_drafts;
                                        sampling::accept_tree(&tree.tokens, &tree.children, &self.verify_buf, vocabulary, sampling, &mut self.generated, &mut self.rng)
                                    }
                                } else if let Some(read_k) = fast_top_p_k {
                                    if let Some((top, totals)) = engines.verify_tree_top_p(&tree, read_k, sampling.temperature)? {
                                        (self.done.passes, self.done.fed, self.done.drafted) = (self.done.passes + 1, self.done.fed + tree.tokens.len(), self.done.drafted + tree_drafts);
                                        self.done.engine_drafted += tree_drafts;
                                        if let Some(res) = sampling::try_accept_tree_top_p(&tree.tokens, &tree.children, &top, &totals, vocabulary, sampling, &mut self.generated, &mut self.rng) {
                                            res
                                        } else {
                                            let rows_logits = engines.last_verify_logits()?;
                                            if rows_logits.len() != tree.tokens.len() * vocabulary {
                                                return Err("Straydog engines verified the wrong number of tree logits".into());
                                            }
                                            sampling::accept_tree(&tree.tokens, &tree.children, &rows_logits, vocabulary, sampling, &mut self.generated, &mut self.rng)
                                        }
                                    } else {
                                        engines.verify_tree_into(&tree, &mut self.verify_buf)?;
                                        if self.verify_buf.len() != tree.tokens.len() * vocabulary {
                                            return Err("Straydog engines verified the wrong number of tree logits".into());
                                        }
                                        (self.done.passes, self.done.fed, self.done.drafted) = (self.done.passes + 1, self.done.fed + tree.tokens.len(), self.done.drafted + tree_drafts);
                                        self.done.engine_drafted += tree_drafts;
                                        sampling::accept_tree(&tree.tokens, &tree.children, &self.verify_buf, vocabulary, sampling, &mut self.generated, &mut self.rng)
                                    }
                                } else {
                                    engines.verify_tree_into(&tree, &mut self.verify_buf)?;
                                    if self.verify_buf.len() != tree.tokens.len() * vocabulary {
                                        return Err("Straydog engines verified the wrong number of tree logits".into());
                                    }
                                    (self.done.passes, self.done.fed, self.done.drafted) = (self.done.passes + 1, self.done.fed + tree.tokens.len(), self.done.drafted + tree_drafts);
                                    self.done.engine_drafted += tree_drafts;
                                    sampling::accept_tree(&tree.tokens, &tree.children, &self.verify_buf, vocabulary, sampling, &mut self.generated, &mut self.rng)
                                };
                                let (mut kept, mut stop) = (accepted_tokens.len(), false);
                                for (index, &draft) in accepted_tokens.iter().enumerate() {
                                    if self.end.contains(&draft) {
                                        (kept, stop) = (index, true);
                                        break;
                                    }
                                    emit(draft);
                                    self.done.emitted += 1;
                                    if self.done.emitted == max_new || cancelled() {
                                        (kept, stop) = (index, true);
                                        break;
                                    }
                                }
                                engines.rewind_tree(&path[..1 + kept])?;
                                self.done.accepted += kept;
                                self.done.engine_accepted += kept;
                                history.push(self.next);
                                history.extend_from_slice(&accepted_tokens[..kept]);
                                self.ngrams.extend(&accepted_tokens[..kept]);
                                Probe::passed(&mut self.probe, &accepted_tokens[..kept].iter().copied().chain([token]).collect::<Vec<_>>(), &mut self.done);
                                if stop {
                                    return Ok(false);
                                }
                                mark(engines, history, &mut self.mark_at, &mut self.done)?;
                                self.next = token;
                                self.next_emitted = false;
                                return Ok(true);
                            }
                        }
                    }
                    let sparse = if sampling.temperature > 0.0 && constraint.is_none() {
                        let round_seed = (self.sparse_seeds.random() * (1u64 << 53) as f64) as u64;
                        engines.draft_sparse(self.next, rows - 1, sampling, round_seed)?
                    } else {
                        None
                    };
                    if let Some((mut tokens, mut dists)) = sparse {
                        let most = (rows - 1).min(max_new - self.done.emitted);
                        tokens.truncate(most);
                        dists.truncate(most);
                        if tokens.iter().any(|&token| token as usize >= vocabulary) {
                            return Err("Straydog engine drafted a token out of range".into());
                        }
                        if dists.len() == tokens.len() {
                            sparse_proposals = dists;
                        }
                        (tokens, true)
                    } else {
                        match engines.draft(self.next, rows - 1, draw_for(sampling, &mut self.draws))? {
                            Some(mut proposal) => {
                                let most = (rows - 1).min(max_new - self.done.emitted);
                                proposal.tokens.truncate(most);
                                proposal.probabilities.truncate(most);
                                if proposal.tokens.iter().any(|&token| token as usize >= vocabulary) {
                                    return Err("Straydog engine drafted a token out of range".into());
                                }
                                probabilities = proposal.probabilities;
                                (proposal.tokens, true)
                            }
                            None => {
                                let width = lookup.unwrap_or_else(|| self.policy.width(matched)).min(proposal.len()).min(max_new - self.done.emitted);
                                (proposal[..width].to_vec(), false)
                            }
                        }
                    }
                }
            }
        } else {
            (Vec::new(), false)
        };
        // A refused point proposal could only be rejected, and the draw after it is that row's all the same: no row is spent
        // on it. (A drawn one is left for the accept rule, whose replacement of it makes the tokens follow the target's distribution.)
        // Neither goes past where the reply stops taking drafts.
        if let Some(held) = constraint.as_deref().filter(|_| !drafts.is_empty()) {
            let taken = if probabilities.is_empty() { held.allowed_prefix(&drafts) } else { held.open_prefix(&drafts) };
            drafts.truncate(taken);
            probabilities.truncate(taken);
        }
        if drafts.is_empty() {
            let picked = if constraint.is_none() {
                if !sampling.needs_logits() {
                    if let Some(top) = engines.forward_top(&[self.next], 1)? {
                        if let Some(&(logit, tok)) = top.first() {
                            if logit.is_finite() && (tok as usize) < vocabulary {
                                Some(tok)
                            } else {
                                let logits = engines.last_verify_logits()?;
                                Some(pick(&logits, sampling, &self.generated, &mut self.rng, &mut constraint)?)
                            }
                        } else {
                            let logits = engines.last_verify_logits()?;
                            Some(pick(&logits, sampling, &self.generated, &mut self.rng, &mut constraint)?)
                        }
                    } else {
                        None
                    }
                } else if let Some(read_k) = sampling.target_read_top() {
                    if let Some(top) = engines.forward_top(&[self.next], read_k)? {
                        if let Some((_, tok)) = sampling::try_accept_top(&[], &[top], vocabulary, sampling, &mut self.generated, &mut self.rng) {
                            Some(tok)
                        } else {
                            let logits = engines.last_verify_logits()?;
                            Some(pick(&logits, sampling, &self.generated, &mut self.rng, &mut constraint)?)
                        }
                    } else {
                        None
                    }
                } else if let Some(read_k) = sampling.target_read_top_p() {
                    if let Some((top, total)) = engines.forward_top_p(&[self.next], read_k, sampling.temperature)? {
                        if let Some((_, tok)) = sampling::try_accept_top_p(&[], &[top], &[total], vocabulary, sampling, &mut self.generated, &mut self.rng) {
                            Some(tok)
                        } else {
                            let logits = engines.last_verify_logits()?;
                            Some(pick(&logits, sampling, &self.generated, &mut self.rng, &mut constraint)?)
                        }
                    } else {
                        None
                    }
                } else {
                    None
                }
            } else {
                None
            };
            let chosen = match picked {
                Some(tok) => {
                    history.push(self.next);
                    (self.done.passes, self.done.fed) = (self.done.passes + 1, self.done.fed + 1);
                    mark(engines, history, &mut self.mark_at, &mut self.done)?;
                    tok
                }
                None => {
                    let logits = engines.forward(&[self.next])?;
                    history.push(self.next);
                    (self.done.passes, self.done.fed) = (self.done.passes + 1, self.done.fed + 1);
                    mark(engines, history, &mut self.mark_at, &mut self.done)?;
                    pick(&logits, sampling, &self.generated, &mut self.rng, &mut constraint)?
                }
            };
            self.next = chosen;
            self.next_emitted = false;
            Probe::passed(&mut self.probe, &[self.next], &mut self.done);
            return Ok(true);
        }
        let fed: Vec<u32> = std::iter::once(self.next).chain(drafts.iter().copied()).collect();
        let fast_top_k = if probabilities.is_empty() && constraint.is_none() {
            if !sampling.needs_logits() {
                Some(1usize)
            } else {
                sampling.target_read_top()
            }
        } else {
            None
        };
        let fast_top_p_k = if fast_top_k.is_none() && probabilities.is_empty() && constraint.is_none() {
            sampling.target_read_top_p()
        } else {
            None
        };
        let (accepted, token) = if let Some(read_k) = fast_top_k {
            if let Some(top) = engines.verify_top(&fed, read_k)? {
                (self.done.passes, self.done.fed, self.done.drafted) = (self.done.passes + 1, self.done.fed + fed.len(), self.done.drafted + drafts.len());
                if engine_draft { self.done.engine_drafted += drafts.len(); }
                let resolved = if !sampling.needs_logits() {
                    if top.len() == fed.len()
                        && top.iter().all(|r| !r.is_empty() && r[0].0.is_finite() && (r[0].1 as usize) < vocabulary)
                    {
                        let mut acc = drafts.len();
                        let mut tok = top[drafts.len()][0].1;
                        for (index, draft) in drafts.iter().enumerate() {
                            if *draft != top[index][0].1 {
                                acc = index;
                                tok = top[index][0].1;
                                break;
                            }
                            self.generated.insert(*draft);
                        }
                        Some((acc, tok))
                    } else {
                        None
                    }
                } else if !sparse_proposals.is_empty() {
                    sampling::try_accept_top_sparse(&drafts, &sparse_proposals, &top, vocabulary, sampling, &mut self.generated, &mut self.rng)
                } else {
                    sampling::try_accept_top(&drafts, &top, vocabulary, sampling, &mut self.generated, &mut self.rng)
                };
                if let Some(pair) = resolved {
                    pair
                } else {
                    let rows_logits = engines.last_verify_logits()?;
                    if rows_logits.len() != fed.len() * vocabulary {
                        return Err("Straydog engines verified the wrong number of logits".into());
                    }
                    if !sparse_proposals.is_empty() {
                        sampling::accept_sparse(&drafts, &sparse_proposals, &rows_logits, vocabulary, sampling, &mut self.generated, &mut self.rng)
                    } else {
                        let mut drawn = Drawn { engines: &mut *engines, probabilities: &probabilities, row: &mut self.row, failure: None };
                        let pair = sampling::accept_drawn(&drafts, &mut drawn, &rows_logits, vocabulary, sampling, &mut self.generated, &mut self.rng);
                        if let Some(error) = drawn.failure {
                            return Err(error);
                        }
                        pair
                    }
                }
            } else {
                engines.verify_into(&fed, &mut self.verify_buf)?;
                if self.verify_buf.len() != fed.len() * vocabulary {
                    return Err("Straydog engines verified the wrong number of logits".into());
                }
                (self.done.passes, self.done.fed, self.done.drafted) = (self.done.passes + 1, self.done.fed + fed.len(), self.done.drafted + drafts.len());
                if engine_draft { self.done.engine_drafted += drafts.len(); }
                if !sparse_proposals.is_empty() {
                    sampling::accept_sparse(&drafts, &sparse_proposals, &self.verify_buf, vocabulary, sampling, &mut self.generated, &mut self.rng)
                } else {
                    let mut drawn = Drawn { engines: &mut *engines, probabilities: &probabilities, row: &mut self.row, failure: None };
                    let pair = sampling::accept_drawn(&drafts, &mut drawn, &self.verify_buf, vocabulary, sampling, &mut self.generated, &mut self.rng);
                    if let Some(error) = drawn.failure {
                        return Err(error);
                    }
                    pair
                }
            }
        } else if let Some(read_k) = fast_top_p_k {
            if let Some((top, totals)) = engines.verify_top_p(&fed, read_k, sampling.temperature)? {
                (self.done.passes, self.done.fed, self.done.drafted) = (self.done.passes + 1, self.done.fed + fed.len(), self.done.drafted + drafts.len());
                if engine_draft { self.done.engine_drafted += drafts.len(); }
                let resolved = if !sparse_proposals.is_empty() {
                    sampling::try_accept_top_p_sparse(&drafts, &sparse_proposals, &top, &totals, vocabulary, sampling, &mut self.generated, &mut self.rng)
                } else {
                    sampling::try_accept_top_p(&drafts, &top, &totals, vocabulary, sampling, &mut self.generated, &mut self.rng)
                };
                if let Some(pair) = resolved {
                    pair
                } else {
                    let rows_logits = engines.last_verify_logits()?;
                    if rows_logits.len() != fed.len() * vocabulary {
                        return Err("Straydog engines verified the wrong number of logits".into());
                    }
                    if !sparse_proposals.is_empty() {
                        sampling::accept_sparse(&drafts, &sparse_proposals, &rows_logits, vocabulary, sampling, &mut self.generated, &mut self.rng)
                    } else {
                        let mut drawn = Drawn { engines: &mut *engines, probabilities: &probabilities, row: &mut self.row, failure: None };
                        let pair = sampling::accept_drawn(&drafts, &mut drawn, &rows_logits, vocabulary, sampling, &mut self.generated, &mut self.rng);
                        if let Some(error) = drawn.failure {
                            return Err(error);
                        }
                        pair
                    }
                }
            } else {
                engines.verify_into(&fed, &mut self.verify_buf)?;
                if self.verify_buf.len() != fed.len() * vocabulary {
                    return Err("Straydog engines verified the wrong number of logits".into());
                }
                (self.done.passes, self.done.fed, self.done.drafted) = (self.done.passes + 1, self.done.fed + fed.len(), self.done.drafted + drafts.len());
                if engine_draft { self.done.engine_drafted += drafts.len(); }
                if !sparse_proposals.is_empty() {
                    sampling::accept_sparse(&drafts, &sparse_proposals, &self.verify_buf, vocabulary, sampling, &mut self.generated, &mut self.rng)
                } else {
                    let mut drawn = Drawn { engines: &mut *engines, probabilities: &probabilities, row: &mut self.row, failure: None };
                    let pair = sampling::accept_drawn(&drafts, &mut drawn, &self.verify_buf, vocabulary, sampling, &mut self.generated, &mut self.rng);
                    if let Some(error) = drawn.failure {
                        return Err(error);
                    }
                    pair
                }
            }
        } else {
            engines.verify_into(&fed, &mut self.verify_buf)?;
            if self.verify_buf.len() != fed.len() * vocabulary {
                return Err("Straydog engines verified the wrong number of logits".into());
            }
            (self.done.passes, self.done.fed, self.done.drafted) = (self.done.passes + 1, self.done.fed + fed.len(), self.done.drafted + drafts.len());
            if engine_draft { self.done.engine_drafted += drafts.len(); }
            if let Some(held) = constraint.as_deref() {
                held.mask_rows(&mut self.verify_buf, vocabulary, &drafts);
            }
            let (accepted, token) = if !sparse_proposals.is_empty() {
                sampling::accept_sparse(&drafts, &sparse_proposals, &self.verify_buf, vocabulary, sampling, &mut self.generated, &mut self.rng)
            } else {
                let mut drawn = Drawn { engines: &mut *engines, probabilities: &probabilities, row: &mut self.row, failure: None };
                let pair = sampling::accept_drawn(&drafts, &mut drawn, &self.verify_buf, vocabulary, sampling, &mut self.generated, &mut self.rng);
                if let Some(error) = drawn.failure {
                    return Err(error);
                }
                pair
            };
            let token = match constraint.as_deref_mut() {
                Some(held) => held.settle(&drafts[..accepted], token, &self.verify_buf[accepted * vocabulary..(accepted + 1) * vocabulary], sampling, &self.generated, &mut self.rng)?,
                None => token,
            };
            (accepted, token)
        };
        if !engine_draft { self.policy.record(drafts.len(), accepted); }
        // The accepted drafts go out in order: an end token among them ends the reply unsent, the
        // last token allowed ends it sent; either is left out of the state, as without drafts.
        let (mut kept, mut stop) = (accepted, false);
        for (index, &draft) in drafts[..accepted].iter().enumerate() {
            if self.end.contains(&draft) {
                (kept, stop) = (index, true);
                break;
            }
            emit(draft);
            self.done.emitted += 1;
            if self.done.emitted == max_new || cancelled() {
                (kept, stop) = (index, true);
                break;
            }
        }
        engines.rewind(1 + kept)?;
        self.done.accepted += kept;
        if engine_draft { self.done.engine_accepted += kept; }
        history.push(self.next);
        history.extend_from_slice(&drafts[..kept]);
        self.ngrams.extend(&drafts[..kept]);
        Probe::passed(&mut self.probe, &drafts[..kept].iter().copied().chain([token]).collect::<Vec<_>>(), &mut self.done);
        if stop {
            return Ok(false);
        }
        mark(engines, history, &mut self.mark_at, &mut self.done)?;
        self.next = token;
        self.next_emitted = false;
        Ok(true)
    }

    fn into_decoded(self) -> Decoded {
        self.done
    }
}

/// Sample from `logits` (after the held sequence, `history`) and continue it: up to `max_new`
/// tokens, each to `emit`; an end token ends the reply unsent. With engines that verify drafts,
/// each token is fed with engine drafts, else prompt-lookup drafts (drafts::Ngrams), in one pass;
/// the drafts the target distribution accepts (sampling::accept: exact for any sampling) are
/// emitted after it and kept, the rest rewound. A `constraint` keeps them where it takes any token
/// ([`Constraint::takes_drafts`]: one that only suppresses, a reasoning, a forced call past its
/// opening), masking the rows they are accepted on; elsewhere it chooses every token itself.
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
fn decode<E: Engines>(engines: &mut E, history: &mut Vec<u32>, logits: Vec<f32>, vocabulary: usize, end: &[u32], max_new: usize,
                      sampling: &Sampling, seed: u64, cancelled: &dyn Fn() -> bool, emit: &mut dyn FnMut(u32),
                      mut constraint: Option<&mut Constraint>) -> Result<Decoded, String> {
    let mut state = DecodeState::new(engines, history, &logits, vocabulary, end, max_new, sampling, seed, constraint.as_deref_mut())?;
    while state.step_round(engines, history, cancelled, emit, constraint.as_deref_mut())? {}
    Ok(state.into_decoded())
}

/// Between two passes of a reply: a mark of the sequence where it has grown [`MARK_EVERY`] tokens past the last (or past the
/// prompt), if the engines keep marks.
fn mark<E: Engines>(engines: &mut E, history: &[u32], mark_at: &mut usize, done: &mut Decoded) -> Result<(), String> {
    if history.len() < *mark_at {
        return Ok(());
    }
    *mark_at = history.len() + MARK_EVERY;
    let started = Instant::now();
    if engines.mark(None)? {
        if done.marked.len() == MARKS {
            done.marked.remove(0);
        }
        done.marked.push(history.len());
        done.marks += 1;
        done.mark_seconds += started.elapsed().as_secs_f64();
    }
    Ok(())
}

impl<E: Engines> Session<E> {
    pub fn new(placed: Placed<E>) -> Session<E> {
        let routed = (overview::routed_layers(placed.files.tensor_bytes().map(|(name, _)| name)), placed.experts);
        let total_slots = placed.engines.total_slots().max(1);
        let now = Instant::now();
        let slots = (0..total_slots)
            .map(|_| SlotMeta {
                history: Vec::new(),
                marks: Vec::new(),
                status: SlotStatus::Free,
                last_used: now,
                planned_tokens: 0,
                void_dirty: false,
            })
            .collect();
        Session {
            routed,
            engines: placed.engines, files: placed.files, vocabulary: placed.vocabulary,
            context: placed.context, batch: placed.batch, history: Vec::new(), end: placed.end, turn_start: placed.turn_start,
            capture_turns: true,
            root_end: placed.root_end, checkpoints: Vec::new(), marks: Vec::new(),
            slots, active_slot: 0, last_kept_slot: None, combined_single: false,
            agreed: 0, card: placed.card,
            placement: placed.placement, state_bytes: placed.state_bytes, load_seconds: placed.load_seconds,
            last_metrics: Map::new(), prompt_logits: None, warmth: Warm::new(placed.layers, placed.experts),
        }
    }

    pub fn total_slots(&self) -> usize {
        self.slots.len()
    }

    pub fn slot_layout(&self) -> SlotLayout {
        self.engines.slot_layout()
    }

    /// Maximum usable context length for one S1 slot (`self.context` unless `FixedSplit` and not combined).
    pub fn slot_context(&self) -> usize {
        let sc = self.engines.slot_context();
        if sc > 0 && !self.combined_single { sc.min(self.context) } else { self.context }
    }

    /// Split-mode per-slot context limit independent of whether `combined_single` is currently active (P1-2).
    pub fn split_slot_context(&self) -> usize {
        if self.engines.slot_layout() == SlotLayout::FixedSplit {
            let sc = self.engines.slot_context();
            if sc > 0 { sc.min(self.context) } else { self.context }
        } else {
            self.context
        }
    }

    /// Permanently downgrade a multi-slot session back to `Single` (e.g. if startup warmup OOMs, P1-5).
    pub fn downgrade_to_single(&mut self) -> Result<(), String> {
        self.engines.downgrade_to_single()?;
        self.slots.truncate(1);
        if self.slots.is_empty() {
            self.slots.push(SlotMeta {
                history: Vec::new(),
                marks: Vec::new(),
                status: SlotStatus::Free,
                last_used: Instant::now(),
                planned_tokens: 0,
                void_dirty: false,
            });
        }
        self.slots[0].status = SlotStatus::Free;
        self.slots[0].history.clear();
        self.slots[0].marks.clear();
        self.slots[0].planned_tokens = 0;
        self.slots[0].void_dirty = false;
        self.active_slot = 0;
        self.combined_single = false;
        self.last_kept_slot = None;
        self.history.clear();
        self.marks.clear();
        self.placement["total_slots"] = serde_json::json!(1);
        self.placement["slot_layout"] = serde_json::json!(SlotLayout::Single.as_str());
        self.placement["slot_context"] = serde_json::json!(self.context);
        Ok(())
    }

    pub fn active_slot(&self) -> usize {
        self.active_slot
    }

    pub fn is_combined_single(&self) -> bool {
        self.combined_single
    }

    /// Hint whether the engine should hold its prefill arena across interleaved decode quantums (Design §7.2).
    pub fn set_hold_prefill_arena(&mut self, hold: bool) -> Result<(), String> {
        self.engines.set_hold_prefill_arena(hold)
    }

    /// Tokens held by S1 slot `slot` without switching engines.
    pub fn held_slot(&self, slot: usize) -> &[u32] {
        if slot == self.active_slot {
            &self.history
        } else {
            self.slots.get(slot).map_or(&[], |s| s.history.as_slice())
        }
    }

    /// Switch the active S1 slot to `target`. Strictly no-op when `target == self.active_slot`
    /// (`N == 1` fast path pays zero overhead).
    pub fn switch_slot(&mut self, target: usize) -> Result<(), String> {
        if target >= self.slots.len() {
            return Err(format!("invalid S1 slot {target} (total {})", self.slots.len()));
        }
        if target == self.active_slot {
            return Ok(());
        }
        let prev = self.active_slot;
        std::mem::swap(&mut self.history, &mut self.slots[prev].history);
        std::mem::swap(&mut self.marks, &mut self.slots[prev].marks);
        if let Err(err) = self.engines.select_slot(target) {
            // Restore previous mapping before propagating error.
            std::mem::swap(&mut self.history, &mut self.slots[prev].history);
            std::mem::swap(&mut self.marks, &mut self.slots[prev].marks);
            return Err(err);
        }
        self.engines.note_slot_switch();
        self.active_slot = target;
        std::mem::swap(&mut self.history, &mut self.slots[target].history);
        std::mem::swap(&mut self.marks, &mut self.slots[target].marks);
        Ok(())
    }

    /// Reset only the currently active S1 slot without touching any other slot.
    pub fn reset_active_slot(&mut self) {
        self.history.clear();
        self.marks.clear();
        if let Some(meta) = self.slots.get_mut(self.active_slot) {
            meta.planned_tokens = 0;
            meta.void_dirty = false;
        }
        self.engines.reset_slot(self.active_slot);
    }

    /// Invalidate volatile rings on the active slot after a recoverable PartLink void pass,
    /// preserving Full-KV pages, lineage, `planned_tokens`, and `admitted_seq` when supported by
    /// the engine; otherwise falls back to `reset_active_slot()`.
    pub fn invalidate_active_slot_for_void(&mut self) {
        let slot = self.active_slot;
        let valid_len = self.history.len();
        if self.engines.invalidate_rings_for_void(slot, valid_len) {
            self.marks.clear();
            if let Some(meta) = self.slots.get_mut(slot) {
                meta.void_dirty = true;
            }
        } else {
            self.reset_active_slot();
        }
    }

    /// Invalidate volatile rings on `slot` after a recoverable PartLink void pass (used by E2
    /// batch decode), preserving Full-KV pages, lineage, `Active` status, `planned_tokens`, and
    /// `admitted_seq` when supported; otherwise falls back to `reset_slot(slot)`.
    pub fn invalidate_slot_for_void(&mut self, slot: usize) {
        if slot >= self.slots.len() {
            return;
        }
        let valid_len = self.held_slot(slot).len();
        if self.engines.invalidate_rings_for_void(slot, valid_len) {
            if slot == self.active_slot {
                self.marks.clear();
            } else {
                self.slots[slot].marks.clear();
            }
            self.slots[slot].void_dirty = true;
        } else {
            self.reset_slot(slot);
        }
    }

    /// Prepare the active slot for a PartLink void retry: preserves Full-KV pages and `admitted_seq`
    /// if the engine already invalidated rings in-place (or invalidates them now), falling back to
    /// `reset_active_slot()` on engines without in-place ring invalidation.
    pub fn prepare_void_retry_active_slot(&mut self) {
        if self.slots.get(self.active_slot).is_some_and(|m| m.void_dirty) {
            return;
        }
        self.invalidate_active_slot_for_void();
    }

    /// Reset S1 slot `slot` and mark it `Free` without affecting other slots.
    pub fn reset_slot(&mut self, slot: usize) {
        if slot >= self.slots.len() {
            return;
        }
        if slot == self.active_slot {
            self.history.clear();
            self.marks.clear();
        } else {
            self.slots[slot].history.clear();
            self.slots[slot].marks.clear();
        }
        self.slots[slot].status = SlotStatus::Free;
        self.slots[slot].planned_tokens = 0;
        self.slots[slot].void_dirty = false;
        if self.last_kept_slot == Some(slot) {
            self.last_kept_slot = None;
        }
        self.engines.reset_slot(slot);
    }

    /// Release S1 slot `slot` to `Free`, completing pending checkpoints and returning lent KV regions.
    pub fn release_slot(&mut self, slot: usize) -> Result<(), String> {
        if slot >= self.slots.len() {
            return Ok(());
        }
        if slot == self.active_slot {
            self.history.clear();
            self.marks.clear();
        } else {
            self.slots[slot].history.clear();
            self.slots[slot].marks.clear();
        }
        self.slots[slot].status = SlotStatus::Free;
        self.slots[slot].planned_tokens = 0;
        self.slots[slot].void_dirty = false;
        if self.last_kept_slot == Some(slot) {
            self.last_kept_slot = None;
        }
        self.engines.release_slot(slot)
    }

    /// Non-destructively pick the best available S1 slot for a prompt of `prompt` tokens (Phase B):
    /// 1. `Kept` slot that genuinely continues the same conversation (full held match, or >=64 tokens
    ///    and >=50% of held prefix) — so a 1-token BOS / shared system prompt does not clobber another
    ///    conversation when a `Free` slot is available (Design §3.4, P1-1),
    /// 2. First `Free` slot,
    /// 3. Longest-prefix-matching `Kept` slot (> 0),
    /// 4. Least-recently-used `Kept` slot (preferring non-`last_kept_slot`),
    /// 5. `None` when all slots are currently `Active`.
    pub fn peek_slot_for_prompt(&self, prompt: &[u32]) -> Option<usize> {
        let views: Vec<(SlotStatus, &[u32], Instant)> = self
            .slots
            .iter()
            .enumerate()
            .map(|(idx, meta)| (meta.status, self.held_slot(idx), meta.last_used))
            .collect();
        pick_slot_candidate(&views, self.last_kept_slot, prompt)
    }

    /// Acquire an S1 slot for execution (`Free` / `Kept` -> `Active`), returning `Ok(None)` if
    /// all slots are currently `Active`.
    pub fn acquire_slot(&mut self, prompt: &[u32]) -> Result<Option<usize>, String> {
        let Some(slot) = self.peek_slot_for_prompt(prompt) else {
            return Ok(None);
        };
        if self.slots[slot].status == SlotStatus::Active {
            return Ok(None);
        }
        if self.slots[slot].status == SlotStatus::Kept {
            let held = self.held_slot(slot);
            let common = held.iter().zip(prompt).take_while(|(a, b)| a == b).count();
            if common == 0 {
                // Reclaiming a Kept slot for an unrelated conversation: release lent KV cleanly.
                self.release_slot(slot)?;
            }
        }
        self.slots[slot].status = SlotStatus::Active;
        self.slots[slot].last_used = Instant::now();
        Ok(Some(slot))
    }

    /// Transition an `Active` S1 slot upon task completion (`keep = true` -> `Kept`, `false` -> `Free`).
    pub fn finish_slot(&mut self, slot: usize, keep: bool) -> Result<(), String> {
        if slot >= self.slots.len() {
            return Ok(());
        }
        let void_dirty = self.slots[slot].void_dirty;
        self.slots[slot].planned_tokens = 0;
        if keep && !void_dirty {
            self.engines.shrink_slot_reservation(slot);
            self.slots[slot].status = SlotStatus::Kept;
            self.slots[slot].last_used = Instant::now();
            self.last_kept_slot = Some(slot);
            Ok(())
        } else {
            self.release_slot(slot)
        }
    }

    /// Non-destructive admission check for `SlotLayout::SharedPaged`: returns `true` if a new
    /// request of `prompt_len + max_new` tokens can fit alongside all currently `Active` slots
    /// (freeing `Kept` slots only when admission actually proceeds).
    pub fn can_admit_paged(&self, prompt_len: usize, max_new: usize) -> bool {
        self.can_admit_paged_excluding(None, prompt_len, max_new)
    }

    /// Non-destructive admission check for an already-acquired `slot` (excluding `slot` itself
    /// from the other `Active` slots set, e.g. after re-alignment in `prepare_run`).
    pub fn can_admit_paged_for_slot(&self, slot: usize, prompt_len: usize, max_new: usize) -> bool {
        self.can_admit_paged_excluding(Some(slot), prompt_len, max_new)
    }

    /// Token-aware non-destructive admission check (`M3b`): returns true if either standard
    /// non-sharing admission OR Snapshot CoW Prefix Sharing fits (strictly `>=` non-sharing).
    pub fn can_admit_paged_tokens(&self, tokens: &[u32], max_new: usize) -> bool {
        self.can_admit_paged_tokens_excluding(None, tokens, max_new)
    }

    /// Slot-scoped token-aware non-destructive admission check (`M3b`).
    pub fn can_admit_paged_for_slot_tokens(&self, slot: usize, tokens: &[u32], max_new: usize) -> bool {
        self.can_admit_paged_tokens_excluding(Some(slot), tokens, max_new)
    }

    /// Number of complete 256-token Full-KV pages on `dst_slot` that `resume_with_share(tokens)`
    /// will keep intact in-place (via live extension, step mark, or intact-prefix checkpoint restore).
    fn intact_keep_pages_for_slot(&self, dst_slot: usize, tokens: &[u32]) -> usize {
        if self.engines.slot_layout() != SlotLayout::SharedPaged || tokens.len() < 2 {
            return 0;
        }
        let void_dirty = self.slots.get(dst_slot).is_some_and(|m| m.void_dirty);
        let limit = tokens.len() - 1;
        let held = self.held_slot(dst_slot);
        if !void_dirty && !held.is_empty() && held.len() <= limit && tokens.starts_with(held) {
            return held.len() / super::muse_glimmer::paged_kv::MUSE_KV_PAGE_SIZE;
        }
        let span = held.len().min(limit);
        let common = (0..span).find(|&i| held[i] != tokens[i]).unwrap_or(span);
        let whole = self.engines.whole_checkpoints();
        let best_cp = self
            .checkpoints
            .iter()
            .filter(|cp| {
                (whole || cp.tokens.len() <= common)
                    && cp.tokens.len() <= limit
                    && tokens.starts_with(&cp.tokens)
                    && self.engines.holds(cp.slot)
            })
            .max_by_key(|cp| cp.tokens.len());
        let reach = best_cp.map_or(0, |cp| cp.tokens.len());
        if !void_dirty {
            let marks = if dst_slot == self.active_slot {
                self.marks.as_slice()
            } else {
                self.slots.get(dst_slot).map_or(&[][..], |m| m.marks.as_slice())
            };
            if let Some(mark) = marks.iter().rev().copied().find(|&m| m > reach && m <= common) {
                return mark / super::muse_glimmer::paged_kv::MUSE_KV_PAGE_SIZE;
            }
        }
        if let Some(cp) = best_cp {
            if self.engines.slot_checkpoint_intact(dst_slot, cp.slot) {
                return cp.tokens.len() / super::muse_glimmer::paged_kv::MUSE_KV_PAGE_SIZE;
            }
        }
        0
    }

    fn plan_prefix_share_for_slot(
        &self,
        exclude_slot: Option<usize>,
        dst_slot: usize,
        tokens: &[u32],
    ) -> Option<(usize, usize, usize)> {
        if self.engines.slot_layout() != SlotLayout::SharedPaged || tokens.len() < 2 {
            return None;
        }
        // Intact in-place reuse on `dst_slot` (live, step, or intact own checkpoint) keeps its
        // own pages directly without cross-slot sharing.
        if self.intact_keep_pages_for_slot(dst_slot, tokens) > 0 {
            return None;
        }
        let limit = tokens.len() - 1;
        let held = self.held_slot(dst_slot);
        let span = held.len().min(limit);
        let common = (0..span).find(|&i| held[i] != tokens[i]).unwrap_or(span);
        let whole = self.engines.whole_checkpoints();
        let best_cp = self
            .checkpoints
            .iter()
            .filter(|cp| {
                (whole || cp.tokens.len() <= common)
                    && cp.tokens.len() <= limit
                    && tokens.starts_with(&cp.tokens)
                    && self.engines.holds(cp.slot)
            })
            .max_by_key(|cp| cp.tokens.len())?;
        let active: Vec<usize> = self
            .slots
            .iter()
            .enumerate()
            .filter(|&(i, m)| Some(i) != exclude_slot && m.status == SlotStatus::Active)
            .map(|(i, _)| i)
            .collect();
        let (src_slot, shared_full_pages) = self.engines.plan_prefix_share(dst_slot, best_cp.slot, &active)?;
        if shared_full_pages == 0 || src_slot == dst_slot {
            return None;
        }
        Some((best_cp.slot, src_slot, shared_full_pages))
    }

    fn can_admit_paged_tokens_excluding(
        &self,
        exclude_slot: Option<usize>,
        tokens: &[u32],
        max_new: usize,
    ) -> bool {
        if self.can_admit_paged_excluding(exclude_slot, tokens.len(), max_new) {
            return true;
        }
        // P1-2: Match `acquire_slot` exactly via `peek_slot_for_prompt` so pre-admission evaluates
        // the same destination slot (including live continuations on a Kept slot with shared pages).
        let Some(dst_slot) = (match exclude_slot {
            Some(s) => Some(s),
            None => self
                .peek_slot_for_prompt(tokens)
                .filter(|&s| self.slots.get(s).is_some_and(|m| m.status != SlotStatus::Active)),
        }) else {
            return false;
        };
        let limit = self.slot_context();
        let need_tokens = tokens
            .len()
            .saturating_add(max_new)
            .saturating_add(self.engines.verify_rows().max(1))
            .min(limit);
        let active: Vec<usize> = self
            .slots
            .iter()
            .enumerate()
            .filter(|&(i, m)| i != dst_slot && m.status == SlotStatus::Active)
            .map(|(i, _)| i)
            .collect();
        let keep_pages = self.intact_keep_pages_for_slot(dst_slot, tokens);
        if keep_pages > 0 {
            return self
                .engines
                .can_admit_paged_pages_keeping(dst_slot, need_tokens, &active, keep_pages);
        }
        let Some((_ckpt_slot, src_slot, shared_full_pages)) =
            self.plan_prefix_share_for_slot(Some(dst_slot), dst_slot, tokens)
        else {
            return false;
        };
        self.engines
            .can_admit_paged_pages_sharing(need_tokens, &active, src_slot, shared_full_pages)
    }

    fn can_admit_paged_excluding(&self, exclude_slot: Option<usize>, prompt_len: usize, max_new: usize) -> bool {
        if self.engines.slot_layout() != SlotLayout::SharedPaged {
            return true;
        }
        let limit = self.slot_context();
        let need_tokens = prompt_len
            .saturating_add(max_new)
            .saturating_add(self.engines.verify_rows().max(1))
            .min(limit);
        let active: Vec<usize> = self
            .slots
            .iter()
            .enumerate()
            .filter(|&(i, m)| Some(i) != exclude_slot && m.status == SlotStatus::Active)
            .map(|(i, _)| i)
            .collect();
        self.engines.can_admit_paged_pages(need_tokens, &active)
    }

    /// Preempt the newest non-oldest active slot for `requester_slot` on `SlotLayout::SharedPaged`
    /// using the dedicated non-destructive `evict_slot_to_host` API (Invariant B & C).
    /// Returns `Ok(Some(victim))` when `victim` was safely saved to host and its GPU pages freed,
    /// or `Ok(None)` when no victim could be safely evicted (leaving all slots intact).
    pub fn preempt_victim_slot_for(&mut self, requester_slot: usize) -> Result<Option<usize>, String> {
        if self.engines.slot_layout() != SlotLayout::SharedPaged {
            return Ok(None);
        }
        let active: Vec<usize> = self
            .slots
            .iter()
            .enumerate()
            .filter(|(_, m)| m.status == SlotStatus::Active)
            .map(|(i, _)| i)
            .collect();
        let Some(victim) = self.engines.select_preemption_victim(requester_slot, &active) else {
            return Ok(None);
        };
        let victim_tokens = self.held_slot(victim).to_vec();
        if victim_tokens.is_empty() {
            self.release_slot(victim)?;
            return Ok(Some(victim));
        }
        let engines = &self.engines;
        self.checkpoints.retain(|cp| engines.holds(cp.slot));
        let ckpt_slots = self.engines.checkpoints();
        if ckpt_slots == 0 {
            return Ok(None);
        }
        let replaced = (self.checkpoints.len() >= ckpt_slots).then(|| evicted(&self.checkpoints, &victim_tokens));
        let ckpt_slot = match replaced {
            Some(idx) => self.checkpoints[idx].slot,
            None => match (0..ckpt_slots).find(|s| self.checkpoints.iter().all(|cp| cp.slot != *s)) {
                Some(s) => s,
                None => return Ok(None),
            },
        };
        if !self.engines.evict_slot_to_host(victim, ckpt_slot)? {
            // Host budget refused or save failed: victim's GPU pages & checkpoints remain 100% intact.
            return Ok(None);
        }
        if let Some(idx) = replaced {
            self.checkpoints.remove(idx);
        }
        if self.engines.holds(ckpt_slot) {
            self.checkpoints.push(Checkpoint { slot: ckpt_slot, tokens: victim_tokens, root: false });
        }
        if victim == self.active_slot {
            self.history.clear();
        }
        if let Some(meta) = self.slots.get_mut(victim) {
            meta.history.clear();
            meta.planned_tokens = 0;
            meta.status = SlotStatus::Free;
        }
        if self.last_kept_slot == Some(victim) {
            self.last_kept_slot = None;
        }
        Ok(Some(victim))
    }

    /// Enter temporary combined single-request mode for a `FixedSplit` prompt longer than `slot_context`
    /// (Design §3.3 (B): evicts/resets all slots before switching so `lineage`/`prefix_intact` stay sound).
    pub fn enter_combined_single(&mut self) -> Result<(), String> {
        if self.combined_single {
            return Ok(());
        }
        for s in 0..self.slots.len() {
            self.release_slot(s)?;
        }
        self.switch_slot(0)?;
        self.engines.set_combined_single(true)?;
        self.combined_single = true;
        Ok(())
    }

    /// Exit temporary combined single-request mode and return to `FixedSplit`.
    pub fn exit_combined_single(&mut self) -> Result<(), String> {
        if !self.combined_single {
            return Ok(());
        }
        for s in 0..self.slots.len() {
            self.release_slot(s)?;
        }
        self.engines.set_combined_single(false)?;
        self.combined_single = false;
        Ok(())
    }

    /// Run architecture admission control (`vram_experts`, post-pin `residency_ratio`, and `auto` 2%
    /// `Kept` cap excluding `last_kept_slot`), releasing any flagged unprotected `Kept` slot.
    pub fn enforce_admission(&mut self, expected_new_tokens: usize) -> AdmissionState {
        let active: Vec<usize> = self
            .slots
            .iter()
            .enumerate()
            .filter(|(_, m)| m.status == SlotStatus::Active)
            .map(|(i, _)| i)
            .collect();
        // Sort Kept slots in LRU order (oldest first) so admission eviction follows Design §3.4.
        let mut kept_pairs: Vec<(usize, Instant)> = self
            .slots
            .iter()
            .enumerate()
            .filter(|(_, m)| m.status == SlotStatus::Kept)
            .map(|(i, m)| (i, m.last_used))
            .collect();
        kept_pairs.sort_by_key(|&(_, ts)| ts);
        let kept: Vec<usize> = kept_pairs.into_iter().map(|(i, _)| i).collect();
        let protected = self
            .last_kept_slot
            .filter(|&s| self.slots.get(s).is_some_and(|m| m.status == SlotStatus::Kept));
        // Include remaining un-fed prefill tokens of all Active slots so admission never
        // undercounts a long prefill paused at a pass boundary (Phase 3 P1-1).
        let pending_prefill: usize = active
            .iter()
            .map(|&s| self.slots[s].planned_tokens.saturating_sub(self.held_slot(s).len()))
            .sum();
        let mut state = self.engines.admission_check(
            &active,
            &kept,
            protected,
            expected_new_tokens.saturating_add(pending_prefill),
        );
        if let Some(evict) = state.evict_kept_slot {
            if self.slots.get(evict).is_some_and(|m| m.status == SlotStatus::Kept) {
                let _ = self.release_slot(evict);
                state.evict_kept_slot = None;
            }
        }
        state
    }

    pub fn vocabulary(&self) -> usize {
        self.vocabulary
    }

    /// The tokens that end a reply.
    pub fn end_tokens(&self) -> &[u32] {
        &self.end
    }

    /// Tests only: forget the held sequence and every checkpoint (the engines' copies are then
    /// unused), as a fresh start does, to run the same requests again from nothing.
    #[doc(hidden)]
    pub fn forget(&mut self) {
        self.reset();
        self.checkpoints.clear();
    }

    /// The tokens the engines hold, in order: the last request's prompt and what its reply fed.
    pub fn held(&self) -> &[u32] {
        &self.history
    }

    /// Tests only: forget the mark of the last long reply, as engines that keep none have none.
    #[doc(hidden)]
    pub fn forget_marks(&mut self) {
        self.marks.clear();
    }

    /// The model's metadata, authenticated.
    pub fn header(&self) -> &straydog_gguf::ModelHeader {
        &self.files.header
    }

    /// The model's files (resources beside them are read through the bundle's pins).
    pub fn files(&self) -> &'static Pinned {
        self.files
    }

    /// Forget every S1 slot's sequence (warm experts stay).
    pub fn reset(&mut self) {
        self.history.clear();
        self.marks.clear();
        for slot in &mut self.slots {
            slot.history.clear();
            slot.marks.clear();
            slot.status = SlotStatus::Free;
            slot.planned_tokens = 0;
            slot.void_dirty = false;
        }
        self.last_kept_slot = None;
        self.engines.reset();
    }

    /// The GPUs as the server reports them: summed, then each.
    pub fn info(&self) -> Result<Value, String> {
        let devices = self.engines.gpus().into_iter().map(|gpu| gpu.info()).collect::<Result<Vec<_>, _>>()?;
        let names: Vec<&str> = devices.iter().map(|device| device["name"].as_str().unwrap_or("")).collect();
        let mut info = json!({"name": names.join(" + "), "device": devices.first().map_or(Value::Null, |device| device["device"].clone())});
        for key in ["free_bytes", "total_bytes", "allocated_bytes", "budget_bytes"] {
            info[key] = devices.iter().map(|device| device[key].as_u64().unwrap_or(0)).sum::<u64>().into();
        }
        let (hits, host, drive) = self.engines.counts();
        info["experts"] = json!({"vram_hits": hits, "host_hits": host, "drive_reads": drive});
        info["devices"] = devices.into();
        Ok(info)
    }

    /// What the dashboard shows of the model beside its speed ([`crate::overview`]): what its memory holds and where its experts are now, and
    /// with `built` how it is built, which does not change. A part that cannot be told is null; no request fails for it.
    pub fn overview(&self, built: bool) -> Value {
        let mut host = self.engines.host_held();
        host.push((ledger::STATE, (0..self.engines.checkpoints()).filter(|&slot| self.engines.holds(slot))
            .map(|slot| self.engines.checkpoint_bytes(slot)).sum()));
        let mut held: Result<Vec<_>, String> = self.engines.gpus().into_iter().map(Backend::held).collect();
        for (held, lent) in held.iter_mut().flatten().zip(self.engines.lent()) {
            lent.into_iter().for_each(|(part, bytes)| held.lend(part, bytes));
        }
        let (layers, experts) = &self.routed;
        let placed = if layers.is_empty() || *experts == 0 { Default::default() } else {
            overview::stored(layers, *experts, &self.engines.shown_experts(), &self.engines.shown_uses())
        };
        let mut shown = json!({"memory": held.map_or(Value::Null, |held| overview::memory(&held, &host)), "experts": overview::experts(&placed)});
        if built {
            shown["structure"] = self.files.structure();
            shown["layers"] = self.engines.shown_layers();
        }
        shown
    }

    /// Continue the held sequence over `tokens` (or start anew when they do not extend it) and
    /// sample up to `max_new` tokens, each passed to `emit`; an end token ends it unsent.
    #[allow(clippy::too_many_arguments)]
    pub fn generate(&mut self, tokens: &[u32], max_new: usize, sampling: &Sampling, seed: u64, cancelled: &dyn Fn() -> bool,
                    progress: &mut dyn FnMut(usize, usize), emit: &mut dyn FnMut(u32)) -> Result<(), String> {
        self.generate_constrained(tokens, max_new, sampling, seed, cancelled, progress, emit, None)
    }

    /// [`Session::generate`] with the reply held to `constraint` ([`crate::constraint`]). A void pass
    /// (a DeepSeek-V4.1 part link's wait gave up: the other device's part came more than its timeout
    /// late, as when the host stalled) voids that pass, not the reply: once, the sequence starts over
    /// from the checkpoints with the tokens already sent as part of its prompt, and the reply goes on.
    #[allow(clippy::too_many_arguments)]
    pub fn generate_constrained(&mut self, tokens: &[u32], max_new: usize, sampling: &Sampling, seed: u64,
                                cancelled: &dyn Fn() -> bool, progress: &mut dyn FnMut(usize, usize), emit: &mut dyn FnMut(u32),
                                mut constraint: Option<&mut Constraint>) -> Result<(), String> {
        let mut sent = Vec::new();
        let first = self.generate_once(tokens, max_new, sampling, seed, cancelled, &mut *progress,
                                       &mut |token| { sent.push(token); emit(token) }, constraint.as_deref_mut());
        match first {
            Err(message) if message.ends_with(PART_LINK_VOID_SUFFIX) && !cancelled() => {
                eprintln!("Straydog: a pass was void ({message}); the reply goes on from its {} tokens sent", sent.len());
                // (the engines' state is the void pass's: the held sequence is left, the checkpoints kept)
                self.reset();
                if sent.len() == max_new {
                    return Ok(());
                }
                let prompt: Vec<u32> = tokens.iter().chain(&sent).copied().collect();
                let result = self.generate_once(&prompt, max_new - sent.len(), sampling, seed.wrapping_add(sent.len() as u64), cancelled,
                                                progress, emit, constraint);
                self.last_metrics.insert("void_pass_retried".into(), json!(true));
                result
            }
            other => other,
        }
    }
}

/// Completed prefill telemetry captured once prefill finishes and retained across decode yields.
struct PrefillSummary {
    total: usize,
    reused: usize,
    resumed_from: &'static str,
    agreed: usize,
    resume_seconds: f64,
    checkpoint_seconds: f64,
    made_root: Option<usize>,
    root_digest: Option<String>,
    prefill_seconds: f64,
    prefill_vram: u64,
    prefill_host: u64,
    prefill_drive: u64,
    prefill_drive_bytes: u64,
    prefill_tail: Value,
    prefill_profile: Map<String, Value>,
    prefill_store: Value,
}

/// Per-session decode telemetry accumulated across [`SessionTask::step`] quanta so engine-wide
/// destructive counters (`take_draft_stats`, `take_profile`, `counts`) never mix across sessions.
#[derive(Default)]
struct DecodeAccum {
    decode_seconds: f64,
    ttft: Option<f64>,
    vram_hits: u64,
    host_hits: u64,
    drive_reads: u64,
    cpu_routes: u64,
    decode_profile: std::collections::BTreeMap<String, f64>,
    draft_stats: Option<(usize, Vec<usize>, f64)>,
}

impl DecodeAccum {
    fn add_profile(&mut self, phases: Vec<(&'static str, f64)>) {
        for (phase, seconds) in phases {
            *self.decode_profile.entry(phase.to_string()).or_insert(0.0) += seconds;
        }
    }

    fn add_draft_stats(&mut self, stats: Option<(usize, Vec<usize>, f64)>) {
        let Some((runs, widths, draft_ms)) = stats else { return };
        match &mut self.draft_stats {
            Some((total_runs, total_widths, total_ms)) => {
                *total_runs += runs;
                if total_widths.len() < widths.len() {
                    total_widths.resize(widths.len(), 0);
                }
                for (dst, src) in total_widths.iter_mut().zip(widths) {
                    *dst += src;
                }
                *total_ms += draft_ms;
            }
            None => self.draft_stats = Some((runs, widths, draft_ms)),
        }
    }
}

enum TaskStage {
    Prefill(PrefillState),
    DecodeInit(Vec<f32>),
    Decode(DecodeState),
    Done,
}

/// Resumable single-attempt generation state machine driving [`Session`] across safe pass boundaries.
pub struct SessionTask {
    slot: usize,
    started: Instant,
    max_new: usize,
    sampling: Sampling,
    seed: u64,
    prefill: Option<PrefillSummary>,
    decode: DecodeAccum,
    metrics: Option<Map<String, Value>>,
    stage: TaskStage,
}

impl SessionTask {
    /// S1 VRAM slot bound to this task.
    pub fn slot(&self) -> usize {
        self.slot
    }

    /// Number of cached/reused prompt tokens already held before prefill begins on this task.
    pub fn prefill_cached(&self) -> usize {
        match &self.stage {
            TaskStage::Prefill(prefill) => prefill.reused,
            _ => self.prefill.as_ref().map_or(0, |summary| summary.reused),
        }
    }

    /// Take the completed request's per-session metrics map (isolated from other concurrent tasks).
    pub fn take_metrics(&mut self) -> Map<String, Value> {
        self.metrics.take().unwrap_or_default()
    }

    /// Current execution phase (`None` once finished).
    pub fn phase(&self) -> Option<StepPhase> {
        match self.stage {
            TaskStage::Prefill(_) => Some(StepPhase::Prefill),
            TaskStage::DecodeInit(_) | TaskStage::Decode(_) => Some(StepPhase::Decode),
            TaskStage::Done => None,
        }
    }

    /// Advance this task by at most `budget`, always returning at a safe pass boundary.
    #[allow(clippy::too_many_arguments)]
    pub fn step<E: Engines>(
        &mut self,
        session: &mut Session<E>,
        budget: StepBudget,
        cancelled: &dyn Fn() -> bool,
        progress: &mut dyn FnMut(usize, usize),
        emit: &mut dyn FnMut(u32),
        mut constraint: Option<&mut Constraint>,
    ) -> Result<StepOutcome, String> {
        session.switch_slot(self.slot)?;
        let mut passes_used = 0usize;
        let mut tokens_emitted = 0usize;
        let prefill_pass_limit = match budget {
            StepBudget::Passes(limit) => Some(limit.max(1)),
            StepBudget::Slice { prefill_passes, .. } => Some(prefill_passes.max(1)),
            _ => None,
        };
        let decode_pass_limit = match budget {
            StepBudget::Passes(limit) => Some(limit.max(1)),
            _ => None,
        };
        let token_limit = match budget {
            StepBudget::Tokens(limit) => Some(limit.max(1)),
            StepBudget::Slice { decode_tokens, .. } => (decode_tokens > 0).then_some(decode_tokens),
            _ => None,
        };
        let yield_before_decode = matches!(budget, StepBudget::Slice { decode_tokens: 0, .. });

        loop {
            match std::mem::replace(&mut self.stage, TaskStage::Done) {
                TaskStage::Prefill(mut prefill) => {
                    let pass_began = Instant::now();
                    let (hits_before, host_before, drive_before) = session.engines.counts();
                    let drive_bytes_before = session.engines.drive_bytes();
                    let store_before = session.engines.store_counts();
                    drop(session.engines.take_profile());
                    let step = match prefill.step_pass(session, cancelled, progress) {
                        Ok(step) => step,
                        Err(err) => {
                            // Drain destructive engine counters so failed prefill telemetry cannot leak into the next task (P2-6).
                            drop(session.engines.take_profile());
                            drop(session.engines.take_draft_stats());
                            return Err(err);
                        }
                    };
                    let pass_secs = pass_began.elapsed().as_secs_f64();
                    let (hits_after, host_after, drive_after) = session.engines.counts();
                    let d_vram = hits_after.saturating_sub(hits_before);
                    let d_host = host_after.saturating_sub(host_before);
                    let d_drive = drive_after.saturating_sub(drive_before);
                    let d_drive_bytes = session.engines.drive_bytes().saturating_sub(drive_bytes_before);
                    prefill.prefill_seconds += pass_secs;
                    prefill.vram_hits += d_vram;
                    prefill.host_hits += d_host;
                    prefill.drive_reads += d_drive;
                    prefill.drive_bytes += d_drive_bytes;
                    for (phase, secs) in session.engines.take_profile() {
                        *prefill.profile.entry(phase.to_string()).or_insert(0.0) += secs;
                    }
                    if let (Some(before), Some(after)) = (store_before, session.engines.store_counts()) {
                        let acc = prefill.store.get_or_insert_with(Default::default);
                        acc.writebacks += after.writebacks.saturating_sub(before.writebacks);
                        acc.host_drops += after.host_drops.saturating_sub(before.host_drops);
                        acc.host_drops_short += after.host_drops_short.saturating_sub(before.host_drops_short);
                        acc.prefetched += after.prefetched.saturating_sub(before.prefetched);
                        acc.prefetch_unused += after.prefetch_unused.saturating_sub(before.prefetch_unused);
                        acc.wait_seconds += (after.wait_seconds - before.wait_seconds).max(0.0);
                        acc.slot_wait_seconds += (after.slot_wait_seconds - before.slot_wait_seconds).max(0.0);
                        acc.pin_seconds += (after.pin_seconds - before.pin_seconds).max(0.0);
                    }
                    if prefill.last_pass_was_tail {
                        if let Some(tail) = prefill.tail.as_mut() {
                            tail.seconds += pass_secs;
                            tail.vram += d_vram;
                            tail.host += d_host;
                            tail.drive += d_drive;
                        }
                    }
                    passes_used += 1;
                    match step {
                        None => {
                            self.stage = TaskStage::Prefill(prefill);
                            if prefill_pass_limit.is_some_and(|limit| passes_used >= limit) {
                                return Ok(StepOutcome::Yield { emitted_tokens: 0, phase: StepPhase::Prefill });
                            }
                        }
                        Some(None) => {
                            self.stage = TaskStage::Done;
                            return Ok(StepOutcome::Done);
                        }
                        Some(Some(logits)) => {
                            if let Some(kept) = session.prompt_logits.as_mut() {
                                kept.clone_from(&logits);
                            }
                            let prefill_tail = match prefill.tail {
                                Some(tail) => json!({
                                    "tokens": tail.tokens, "seconds": tail.seconds,
                                    "vram": tail.vram, "host": tail.host, "drive": tail.drive,
                                }),
                                None => Value::Null,
                            };
                            let prefill_store = match prefill.store {
                                Some(acc) => json!({
                                    "writebacks": acc.writebacks,
                                    "host_drops": acc.host_drops,
                                    "host_drops_short": acc.host_drops_short,
                                    "prefetched": acc.prefetched,
                                    "prefetch_unused": acc.prefetch_unused,
                                    "wait_seconds": acc.wait_seconds,
                                    "slot_wait_seconds": acc.slot_wait_seconds,
                                    "pin_seconds": acc.pin_seconds,
                                }),
                                None => Value::Null,
                            };
                            let prefill_profile: Map<String, Value> = prefill.profile.into_iter()
                                .map(|(phase, seconds)| (phase, json!(seconds))).collect();
                            drop(session.engines.take_draft_stats());
                            let root_digest = prefill.made_root.map(|root| crate::prefix::tokens_digest(&prefill.tokens[..root]));
                            self.prefill = Some(PrefillSummary {
                                total: prefill.tokens.len(),
                                reused: prefill.reused,
                                resumed_from: prefill.resumed_from,
                                agreed: prefill.agreed,
                                resume_seconds: prefill.resume_seconds,
                                checkpoint_seconds: prefill.checkpoint_seconds,
                                made_root: prefill.made_root,
                                root_digest,
                                prefill_seconds: prefill.prefill_seconds,
                                prefill_vram: prefill.vram_hits,
                                prefill_host: prefill.host_hits,
                                prefill_drive: prefill.drive_reads,
                                prefill_drive_bytes: prefill.drive_bytes,
                                prefill_tail,
                                prefill_profile,
                                prefill_store,
                            });
                            self.stage = TaskStage::DecodeInit(logits);
                            if yield_before_decode || decode_pass_limit.is_some_and(|limit| passes_used >= limit) {
                                return Ok(StepOutcome::Yield { emitted_tokens: 0, phase: StepPhase::Prefill });
                            }
                        }
                    }
                }
                TaskStage::DecodeInit(logits) => {
                    if yield_before_decode {
                        self.stage = TaskStage::DecodeInit(logits);
                        return Ok(StepOutcome::Yield { emitted_tokens: 0, phase: StepPhase::Decode });
                    }
                    let state = DecodeState::new(
                        &session.engines,
                        &session.history,
                        &logits,
                        session.vocabulary,
                        &session.end,
                        self.max_new,
                        &self.sampling,
                        self.seed,
                        constraint.as_deref_mut(),
                    );
                    match state {
                        Ok(state) => self.stage = TaskStage::Decode(state),
                        Err(error) => {
                            drop(session.engines.take_profile());
                            drop(session.engines.take_draft_stats());
                            session.reset_active_slot();
                            self.stage = TaskStage::Done;
                            return Err(error);
                        }
                    }
                }
                TaskStage::Decode(mut state) => {
                    if yield_before_decode {
                        self.stage = TaskStage::Decode(state);
                        return Ok(StepOutcome::Yield { emitted_tokens: 0, phase: StepPhase::Decode });
                    }
                    let (hits_before, host_before, drive_before) = session.engines.counts();
                    let cpu_before = session.engines.cpu_routes();
                    let decoding = Instant::now();
                    let mut finished = false;
                    loop {
                        let emitted_before = state.done.emitted;
                        let passes_before = state.done.passes;
                        let step = state.step_round(
                            &mut session.engines,
                            &mut session.history,
                            cancelled,
                            &mut |token| {
                                self.decode.ttft.get_or_insert_with(|| self.started.elapsed().as_secs_f64());
                                emit(token);
                            },
                            constraint.as_deref_mut(),
                        );
                        match step {
                            Ok(true) => {
                                tokens_emitted += state.done.emitted - emitted_before;
                                passes_used += state.done.passes - passes_before;
                                if decode_pass_limit.is_some_and(|limit| passes_used >= limit)
                                    || token_limit.is_some_and(|limit| tokens_emitted >= limit)
                                {
                                    break;
                                }
                            }
                            Ok(false) => {
                                finished = true;
                                break;
                            }
                            Err(error) => {
                                drop(session.engines.take_profile());
                                drop(session.engines.take_draft_stats());
                                if error.ends_with(PART_LINK_VOID_SUFFIX) {
                                    session.invalidate_active_slot_for_void();
                                } else {
                                    session.reset_active_slot();
                                }
                                self.stage = TaskStage::Done;
                                return Err(error);
                            }
                        }
                    }
                    self.decode.decode_seconds += decoding.elapsed().as_secs_f64();
                    let (hits_after, host_after, drive_after) = session.engines.counts();
                    let cpu_after = session.engines.cpu_routes();
                    self.decode.vram_hits += hits_after.saturating_sub(hits_before);
                    self.decode.host_hits += host_after.saturating_sub(host_before);
                    self.decode.drive_reads += drive_after.saturating_sub(drive_before);
                    self.decode.cpu_routes += cpu_after.saturating_sub(cpu_before);
                    self.decode.add_profile(session.engines.take_profile());
                    self.decode.add_draft_stats(session.engines.take_draft_stats());
                    if !finished {
                        self.stage = TaskStage::Decode(state);
                        return Ok(StepOutcome::Yield { emitted_tokens: tokens_emitted, phase: StepPhase::Decode });
                    }
                    let decoded = state.into_decoded();
                    self.finalize_decoded(session, decoded);
                    return Ok(StepOutcome::Done);
                }
                TaskStage::Done => return Ok(StepOutcome::Done),
            }
        }
    }

    fn finalize_decoded<E: Engines>(&mut self, session: &mut Session<E>, decoded: Decoded) {
        let slot_marks = if self.slot == session.active_slot {
            &mut session.marks
        } else if let Some(st) = session.slots.get_mut(self.slot) {
            &mut st.marks
        } else {
            &mut session.marks
        };
        slot_marks.extend(&decoded.marked);
        let surplus = slot_marks.len().saturating_sub(MARKS);
        slot_marks.drain(..surplus);
        if let Some(prefill) = self.prefill.take() {
            let emitted = decoded.emitted;
            let steps = emitted.saturating_sub(1);
            let decode_profile: Map<String, Value> = self
                .decode
                .decode_profile
                .iter()
                .map(|(phase, &seconds)| (phase.clone(), json!(1e3 * seconds / steps.max(1) as f64)))
                .collect();
            let per = |value: u64| if steps > 0 { json!(value as f64 / steps as f64) } else { Value::Null };
            let decode_seconds = self.decode.decode_seconds;
            session.last_metrics = json!({
                "cached_tokens": prefill.reused, "resumed_from": prefill.resumed_from, "agreed_tokens": prefill.agreed,
                "prefill_tokens": prefill.total - prefill.reused, "prefill_seconds": prefill.prefill_seconds,
                "prefill_tokens_per_second": (prefill.total - prefill.reused) as f64 / prefill.prefill_seconds.max(1e-9),
                "resume_seconds": prefill.resume_seconds,
                "checkpoint_seconds": prefill.checkpoint_seconds,
                "prefill_experts": {"vram": prefill.prefill_vram, "host": prefill.prefill_host, "drive": prefill.prefill_drive},
                "prefill_drive_bytes": prefill.prefill_drive_bytes,
                "prefill_tail": prefill.prefill_tail,
                "prefill_profile": prefill.prefill_profile,
                "prefill_store": prefill.prefill_store,
                "ttft_seconds": self.decode.ttft, "generated_tokens": emitted, "decode_forward_tokens": decoded.fed, "decode_passes": decoded.passes,
                "draft_tokens": decoded.drafted, "accepted_drafts": decoded.accepted, "decode_seconds": decode_seconds,
                "engine_drafter": session.engines.drafter_name(),
                "engine_draft_tokens": decoded.engine_drafted, "accepted_engine_drafts": decoded.engine_accepted,
                "wide_lookup": [decoded.wide.0, decoded.wide.1, decoded.wide.2],
                "wide_lookup_runs": decoded.wide_runs,
                "decode_tokens_per_second": if steps > 0 { json!(steps as f64 / decode_seconds.max(1e-9)) } else { Value::Null },
                "experts_per_token": {"vram": per(self.decode.vram_hits), "host": per(self.decode.host_hits), "drive": per(self.decode.drive_reads), "cpu": per(self.decode.cpu_routes)},
                "decode_profile": decode_profile,
                "marks": decoded.marks, "mark_seconds": decoded.mark_seconds, "marked_tokens": decoded.marked,
            })
            .as_object()
            .unwrap()
            .clone();
            if let Some(root) = prefill.made_root {
                session.last_metrics.insert("root_checkpoint".into(), json!(root));
                if let Some(digest) = prefill.root_digest {
                    session.last_metrics.insert("root_digest".into(), json!(digest));
                }
            }
            if let Some((runs, widths, draft_ms)) = self.decode.draft_stats.take() {
                session.last_metrics.insert("engine_draft_runs".into(), json!(runs));
                session.last_metrics.insert("engine_draft_widths".into(), json!(widths));
                session.last_metrics.insert("engine_draft_ms".into(), json!(draft_ms));
            }
            self.metrics = Some(session.last_metrics.clone());
        }
        self.stage = TaskStage::Done;
    }
}

fn linear_draft_tree(anchor: u32, drafts: &[u32]) -> DraftTree {
    let n = 1 + drafts.len();
    let mut tokens = Vec::with_capacity(n);
    tokens.push(anchor);
    tokens.extend_from_slice(drafts);
    let parents: Vec<i32> = (0..n).map(|r| if r == 0 { -1 } else { (r - 1) as i32 }).collect();
    let depths: Vec<u32> = (0..n as u32).collect();
    let mut ancestors = vec![0u8; n * 16];
    let mut children = vec![Vec::new(); n];
    for r in 0..n {
        // `ancestors[r * 16 + d]` is the node index at depth `d` on the path from root `0` to `r` (P0-1).
        for d in 0..=r {
            ancestors[r * 16 + d] = d as u8;
        }
        if r + 1 < n {
            children[r].push(r + 1);
        }
    }
    DraftTree { tokens, parents, depths, ancestors, children }
}

impl<E: Engines> Session<E> {
    /// Whether E2 continuous slot batching is available on this session right now.
    pub fn supports_batch_decode(&self) -> bool {
        self.total_slots() > 1
            && !self.combined_single
            && self.engines.supports_batch_decode()
            && self.engines.batch_max_total_rows() >= 2
    }

    /// Maximum total rows (and therefore maximum number of slots) one E2 batched pass can hold.
    pub fn batch_max_total_rows(&self) -> usize {
        self.engines.batch_max_total_rows()
    }

    /// Execute one E2 continuous-batch decode round across 2+ decode-ready tasks:
    /// 1. Check cancellation/EOS and emit each task's pending `next` token (respecting `next_emitted`, P0-3).
    /// 2. Draft per slot (DFlash2 tree, prompt-lookup linear chain, constrained linear chain, or plain 1-row)
    ///    with per-slot failure isolation (P1-1).
    /// 3. Execute ONE shared `forward_batch` + packed per-slot readback (with 1x inline `PartLink` void retry).
    /// 4. Per-slot verify/sample (isolated via closure, P1-1), emit accepted tokens, commit KV/tap/DFlash2/history/swa_valid_from.
    /// 5. Attribute full round wall-clock seconds and per-slot draft stats, and synchronize 3-layer `active_slot`.
    pub fn step_batch_decode_round(&mut self, entries: &mut [BatchDecodeEntry<'_>]) -> Result<Vec<BatchTaskOutcome>, String> {
        let mut outcomes = vec![BatchTaskOutcome::Continue; entries.len()];
        let cap_total = self.engines.batch_max_total_rows();
        if entries.len() < 2 || !self.supports_batch_decode() || entries.len() > cap_total {
            return Ok(outcomes);
        }
        crate::progress::touch();
        let round_started = Instant::now();

        // Step 1: Extract (or initialize from DecodeInit) DecodeState, check cancel/end, emit `self.next` once (P0-3).
        let mut live: Vec<(usize, usize, DecodeState)> = Vec::with_capacity(entries.len());
        for (i, entry) in entries.iter_mut().enumerate() {
            let mut state = match std::mem::replace(&mut entry.task.stage, TaskStage::Done) {
                TaskStage::DecodeInit(logits) => {
                    if (entry.cancelled)() {
                        entry.task.finalize_decoded(self, Decoded::default());
                        outcomes[i] = BatchTaskOutcome::Done;
                        continue;
                    }
                    let hist = self.held_slot(entry.task.slot);
                    match DecodeState::new(
                        &self.engines,
                        hist,
                        &logits,
                        self.vocabulary,
                        &self.end,
                        entry.task.max_new,
                        &entry.task.sampling,
                        entry.task.seed,
                        entry.constraint.as_deref_mut(),
                    ) {
                        Ok(st) => st,
                        Err(err) => {
                            self.reset_slot(entry.task.slot);
                            outcomes[i] = BatchTaskOutcome::Failed(err);
                            continue;
                        }
                    }
                }
                TaskStage::Decode(st) => st,
                other => {
                    entry.task.stage = other;
                    outcomes[i] = BatchTaskOutcome::Done;
                    continue;
                }
            };
            if !state.next_emitted {
                if (entry.cancelled)() || state.end.contains(&state.next) {
                    let decoded = state.into_decoded();
                    entry.task.finalize_decoded(self, decoded);
                    outcomes[i] = BatchTaskOutcome::Done;
                    continue;
                }
                state.generated.insert(state.next);
                if entry.task.decode.ttft.is_none() {
                    entry.task.decode.ttft = Some(entry.task.started.elapsed().as_secs_f64());
                }
                (entry.emit)(state.next);
                state.done.emitted += 1;
                state.next_emitted = true;
                if state.done.emitted == state.max_new || (entry.cancelled)() {
                    let decoded = state.into_decoded();
                    entry.task.finalize_decoded(self, decoded);
                    outcomes[i] = BatchTaskOutcome::Done;
                    continue;
                }
                if state.rows > 1 {
                    state.ngrams.push(state.next);
                }
            } else if (entry.cancelled)() {
                let decoded = state.into_decoded();
                entry.task.finalize_decoded(self, decoded);
                outcomes[i] = BatchTaskOutcome::Done;
                continue;
            }
            live.push((i, entry.task.slot, state));
        }
        if live.len() < 2 {
            // Surviving state retains `next_emitted = true` so subsequent E1/E2 never re-emits `next` (P0-3).
            for (i, _, state) in live {
                entries[i].task.stage = TaskStage::Decode(state);
            }
            return Ok(outcomes);
        }

        // Canonical ascending slot order keeps E2 Graph keys compact and deterministic.
        live.sort_by_key(|&(_, slot, _)| slot);

        // Step 2: Per-slot drafting (supports DFlash2 tree, linear engine draft, LONG_MATCH / ngram
        // lookup, constrained linear, or plain) with fair leftover row distribution and per-slot error isolation.
        let slot_ctx = self.slot_context();
        struct PreparedBatchSlot {
            entry_idx: usize,
            slot: usize,
            state: DecodeState,
            tree: Option<DraftTree>,
            plain_tok: [u32; 1],
            engine_draft: bool,
            top_k: Option<(usize, Option<f64>)>,
        }
        let mut prepared: Vec<PreparedBatchSlot> = Vec::with_capacity(live.len());
        let total_live = live.len();

        // Pre-plan per-slot row budgets and ngram LONG_MATCH proposals so all engine-tree-draft
        // slots can run in ONE batched DFlash2 GPU pass (`draft_trees_batch`, S2-3).
        struct SlotDraftPlan {
            entry_idx: usize,
            slot: usize,
            state: DecodeState,
            slot_cap: usize,
            rem_out: usize,
            takes_drafts: bool,
            proposal: Vec<u32>,
            matched: usize,
            lookup: Option<usize>,
            pre_tree: Option<DraftTree>,
            needs_engine_tree: bool,
        }
        let mut plans: Vec<SlotDraftPlan> = Vec::with_capacity(total_live);
        let mut budget_left = cap_total;
        for (pos_idx, (i, slot, mut state)) in live.into_iter().enumerate() {
            let rem_slots = total_live - pos_idx;
            let max_for_this = budget_left.saturating_sub(rem_slots.saturating_sub(1)).max(1);
            let fair_cap = budget_left.div_ceil(rem_slots).min(max_for_this).max(1);
            let held_len = self.held_slot(slot).len();
            let room = slot_ctx.saturating_sub(held_len);
            let rem_out = state.max_new.saturating_sub(state.done.emitted);
            let slot_cap = fair_cap.min(room).min(rem_out.saturating_add(1)).max(1);
            let constraint_ref = entries[i].constraint.as_deref();
            let takes_drafts = constraint_ref.is_none_or(Constraint::takes_drafts);
            let mut proposal = Vec::new();
            let mut matched = 0usize;
            let mut lookup = None;
            let mut pre_tree = None;
            let mut needs_engine_tree = false;

            if slot_cap >= 2 && state.rows > 1 && takes_drafts {
                let (prop, m) = state.ngrams.propose(slot_cap - 1);
                proposal = prop;
                matched = m;
                if matched >= LONG_MATCH {
                    lookup = Some(state.policy.width(matched).min(proposal.len()).min(slot_cap - 1));
                    if state.probe.is_none() {
                        let (wide, _) = state.ngrams.propose(WIDE_PROBE);
                        state.probe = (!wide.is_empty()).then_some(Probe { drafts: wide, after: Vec::new(), passes: 0 });
                    }
                }
                if let Some(width) = lookup.filter(|&w| w > 0) {
                    let mut drafts = proposal[..width.min(rem_out)].to_vec();
                    if let Some(held) = constraint_ref {
                        drafts.truncate(held.allowed_prefix(&drafts));
                    }
                    if !drafts.is_empty() {
                        pre_tree = Some(linear_draft_tree(state.next, &drafts));
                    }
                } else if constraint_ref.is_none() {
                    needs_engine_tree = true;
                }
            }
            let reserved = if let Some(t) = &pre_tree {
                t.tokens.len()
            } else if slot_cap >= 2 && state.rows > 1 && takes_drafts {
                slot_cap
            } else {
                1
            };
            budget_left = budget_left.saturating_sub(reserved);
            plans.push(SlotDraftPlan {
                entry_idx: i,
                slot,
                state,
                slot_cap,
                rem_out,
                takes_drafts,
                proposal,
                matched,
                lookup,
                pre_tree,
                needs_engine_tree,
            });
        }

        // Attempt batched multi-slot tree drafting when 2+ slots need unconstrained engine tree drafts.
        let batch_plan_indices: Vec<usize> = plans
            .iter()
            .enumerate()
            .filter_map(|(pi, pl)| pl.needs_engine_tree.then_some(pi))
            .collect();
        let mut batched_trees: Vec<Option<Option<DraftTree>>> = vec![None; plans.len()];
        if batch_plan_indices.len() >= 2 {
            let reqs: Vec<BatchDraftSlot> = batch_plan_indices
                .iter()
                .map(|&pi| {
                    let pl = &plans[pi];
                    BatchDraftSlot {
                        slot: pl.slot,
                        anchor: pl.state.next,
                        max_nodes: pl.slot_cap,
                        max_depth: pl.slot_cap - 1,
                        temperature: pl.state.sampling.temperature,
                    }
                })
                .collect();
            match self.engines.draft_trees_batch(&reqs) {
                Ok(Some(trees)) if trees.len() == batch_plan_indices.len() => {
                    let stats = self.engines.take_draft_stats();
                    let n_b = batch_plan_indices.len();
                    for (k_idx, (&pi, tree_opt)) in batch_plan_indices.iter().zip(trees).enumerate() {
                        batched_trees[pi] = Some(tree_opt);
                        if let Some((calls, ref hist, secs)) = stats {
                            let share_calls = calls / n_b + usize::from(k_idx < calls % n_b);
                            let share_secs = secs / n_b as f64;
                            let share_hist = if k_idx == 0 { hist.clone() } else { Vec::new() };
                            entries[plans[pi].entry_idx]
                                .task
                                .decode
                                .add_draft_stats(Some((share_calls, share_hist, share_secs)));
                        }
                    }
                }
                Ok(_) | Err(_) => {
                    // Unsupported (None) or transient batch-draft failure: fall back cleanly to
                    // per-slot drafting so speculative drafting errors never abort healthy slots.
                    drop(self.engines.take_draft_stats());
                }
            }
        }

        for (pi, plan) in plans.into_iter().enumerate() {
            let i = plan.entry_idx;
            let slot = plan.slot;
            let mut state = plan.state;
            let slot_cap = plan.slot_cap;
            let rem_out = plan.rem_out;
            let constraint_ref = entries[i].constraint.as_deref();
            let mut tree: Option<DraftTree> = plan.pre_tree;
            let mut engine_draft = false;
            let mut slot_prep_err: Option<String> = None;

            if tree.is_none()
                && slot_cap >= 2
                && state.rows > 1
                && plan.takes_drafts
                && plan.lookup.is_none_or(|w| w == 0)
            {
                if let Some(batched_opt) = batched_trees[pi].take() {
                    let mut tried_linear = false;
                    match batched_opt {
                        Some(t) if t.tokens.len() >= 2 => {
                            if t.tokens.iter().any(|&tok| tok as usize >= self.vocabulary) {
                                slot_prep_err = Some("Straydog engine drafted a tree token out of range".into());
                            } else {
                                tree = Some(t);
                                engine_draft = true;
                            }
                        }
                        _ => {
                            tried_linear = true;
                        }
                    }
                    if tried_linear && slot_prep_err.is_none() {
                        if let Err(err) = self.switch_slot(slot) {
                            slot_prep_err = Some(err);
                        } else {
                            match self.engines.draft(state.next, slot_cap - 1, None) {
                                Ok(Some(mut prop)) => {
                                    prop.tokens.truncate((slot_cap - 1).min(rem_out));
                                    if !prop.tokens.is_empty() {
                                        if prop.tokens.iter().any(|&tok| tok as usize >= self.vocabulary) {
                                            slot_prep_err = Some("Straydog engine drafted a token out of range".into());
                                        } else {
                                            tree = Some(linear_draft_tree(state.next, &prop.tokens));
                                            engine_draft = true;
                                        }
                                    }
                                }
                                Ok(None) => {
                                    if plan.matched > 0 {
                                        let width = state
                                            .policy
                                            .width(plan.matched)
                                            .min(plan.proposal.len())
                                            .min(slot_cap - 1)
                                            .min(rem_out);
                                        if width > 0 {
                                            let drafts = plan.proposal[..width].to_vec();
                                            tree = Some(linear_draft_tree(state.next, &drafts));
                                        }
                                    }
                                }
                                Err(err) => {
                                    slot_prep_err = Some(err);
                                }
                            }
                            entries[i].task.decode.add_draft_stats(self.engines.take_draft_stats());
                        }
                    }
                } else if let Err(err) = self.switch_slot(slot) {
                    slot_prep_err = Some(err);
                } else {
                    let mut tried_linear = false;
                    if constraint_ref.is_none() {
                        match self.engines.draft_tree(state.next, slot_cap, slot_cap - 1, &state.sampling) {
                            Ok(Some(t)) if t.tokens.len() >= 2 => {
                                if t.tokens.iter().any(|&tok| tok as usize >= self.vocabulary) {
                                    slot_prep_err = Some("Straydog engine drafted a tree token out of range".into());
                                } else {
                                    tree = Some(t);
                                    engine_draft = true;
                                }
                            }
                            Ok(_) => {
                                tried_linear = true;
                            }
                            Err(err) => {
                                slot_prep_err = Some(err);
                            }
                        }
                        entries[i].task.decode.add_draft_stats(self.engines.take_draft_stats());
                    } else {
                        tried_linear = true;
                    }
                    if tried_linear && slot_prep_err.is_none() {
                        match self.engines.draft(state.next, slot_cap - 1, None) {
                            Ok(Some(mut prop)) => {
                                prop.tokens.truncate((slot_cap - 1).min(rem_out));
                                if let Some(held) = constraint_ref {
                                    prop.tokens.truncate(held.allowed_prefix(&prop.tokens));
                                }
                                if !prop.tokens.is_empty() {
                                    if prop.tokens.iter().any(|&tok| tok as usize >= self.vocabulary) {
                                        slot_prep_err = Some("Straydog engine drafted a token out of range".into());
                                    } else {
                                        tree = Some(linear_draft_tree(state.next, &prop.tokens));
                                        engine_draft = true;
                                    }
                                }
                            }
                            Ok(None) => {
                                if plan.matched > 0 {
                                    let width = plan
                                        .lookup
                                        .unwrap_or_else(|| state.policy.width(plan.matched))
                                        .min(plan.proposal.len())
                                        .min(slot_cap - 1)
                                        .min(rem_out);
                                    if width > 0 {
                                        let mut drafts = plan.proposal[..width].to_vec();
                                        if let Some(held) = constraint_ref {
                                            drafts.truncate(held.allowed_prefix(&drafts));
                                        }
                                        if !drafts.is_empty() {
                                            tree = Some(linear_draft_tree(state.next, &drafts));
                                        }
                                    }
                                }
                            }
                            Err(err) => {
                                slot_prep_err = Some(err);
                            }
                        }
                        entries[i].task.decode.add_draft_stats(self.engines.take_draft_stats());
                    }
                }
            }
            if let Some(err) = slot_prep_err {
                self.reset_slot(slot);
                entries[i].task.stage = TaskStage::Done;
                outcomes[i] = BatchTaskOutcome::Failed(err);
                continue;
            }
            let top_k = if constraint_ref.is_some() {
                None
            } else if !state.sampling.needs_logits() {
                Some((1usize, None))
            } else if let Some(k) = state.sampling.target_read_top() {
                Some((k, None))
            } else if let Some(k) = state.sampling.target_read_top_p() {
                Some((k, Some(state.sampling.temperature)))
            } else {
                None
            };
            let plain_tok = [state.next];
            prepared.push(PreparedBatchSlot {
                entry_idx: i,
                slot,
                state,
                tree,
                plain_tok,
                engine_draft,
                top_k,
            });
        }
        if prepared.len() < 2 {
            // Surviving slot retains `next_emitted = true` so subsequent E1 never re-emits `next` (P0-3, P1-1).
            for p in prepared {
                entries[p.entry_idx].task.stage = TaskStage::Decode(p.state);
            }
            self.engines.sync_batch_slot();
            return Ok(outcomes);
        }

        // Step 3: Execute ONE shared batched forward pass across all prepared slots.
        let (hits_before, host_before, drive_before) = self.engines.counts();
        let cpu_before = self.engines.cpu_routes();
        let batch_inputs: Vec<BatchForwardSlot<'_>> = prepared
            .iter()
            .map(|p| match &p.tree {
                Some(t) => BatchForwardSlot {
                    slot: p.slot,
                    tokens: &t.tokens,
                    tree: Some((&t.depths, &t.ancestors)),
                    top_k: p.top_k,
                },
                None => BatchForwardSlot {
                    slot: p.slot,
                    tokens: &p.plain_tok,
                    tree: None,
                    top_k: p.top_k,
                },
            })
            .collect();
        let batch_outputs = match self.engines.forward_batch(&batch_inputs) {
            Ok(out) if out.is_empty() => {
                // Clean capacity fallback to E1 before any GPU state mutation (keep `next_emitted = true`).
                for p in prepared {
                    entries[p.entry_idx].task.stage = TaskStage::Decode(p.state);
                }
                self.engines.sync_batch_slot();
                return Ok(outcomes);
            }
            Ok(out) => out,
            Err(err) => {
                // Reset ONLY participating slots (never uninvolved Kept slots, P0-3).
                // On recoverable PartLink void passes, preserve Full-KV pages & admitted_seq so
                // retries restore their own checkpoints in-place while reloading SWA/DFlash rings.
                drop(self.engines.take_profile());
                drop(self.engines.take_draft_stats());
                let is_void = err.ends_with(PART_LINK_VOID_SUFFIX);
                for p in &prepared {
                    if is_void {
                        self.invalidate_slot_for_void(p.slot);
                    } else {
                        self.reset_slot(p.slot);
                    }
                    entries[p.entry_idx].task.stage = TaskStage::Done;
                    outcomes[p.entry_idx] = BatchTaskOutcome::Failed(err.clone());
                }
                self.engines.sync_batch_slot();
                return Ok(outcomes);
            }
        };

        // Step 4: Per-slot verification (isolated via closure, P1-1), acceptance, emit, KV/tap compaction,
        // DFlash2 ingest, and state commit.
        let vocabulary = self.vocabulary;
        let active_slot_now = self.active_slot;
        let mut participated: Vec<usize> = Vec::with_capacity(prepared.len());
        let mut mark_candidates: Vec<(usize, usize)> = Vec::new();
        let mut to_finalize: Vec<(usize, Decoded)> = Vec::new();
        struct VerifiedBatchSlot {
            entry_idx: usize,
            slot: usize,
            state: DecodeState,
            engine_draft: bool,
            row_off: usize,
            rows_fed: usize,
            pos0: usize,
            path: Vec<usize>,
            accepted_tokens: Vec<u32>,
            committed: Vec<u32>,
            kept: usize,
            stop: bool,
            next_tok: u32,
        }
        let mut verified: Vec<VerifiedBatchSlot> = Vec::with_capacity(prepared.len());
        for (mut p, out) in prepared.into_iter().zip(batch_outputs) {
            let entry = &mut entries[p.entry_idx];
            let rows_fed = out.rows;
            let drafts_count = rows_fed.saturating_sub(1);
            p.state.done.passes += 1;
            p.state.done.fed += rows_fed;
            p.state.done.drafted += drafts_count;
            if p.engine_draft {
                p.state.done.engine_drafted += drafts_count;
            }
            let verify_res: Result<(Vec<usize>, Vec<u32>, u32), String> = (|| match (&p.tree, out.read) {
                (Some(tree), BatchReadPayload::TopK { rows, totals }) => {
                    let resolved = if let Some(tots) = totals {
                        sampling::try_accept_tree_top_p(
                            &tree.tokens,
                            &tree.children,
                            &rows,
                            &tots,
                            vocabulary,
                            &p.state.sampling,
                            &mut p.state.generated,
                            &mut p.state.rng,
                        )
                    } else {
                        sampling::try_accept_tree_top(
                            &tree.tokens,
                            &tree.children,
                            &rows,
                            vocabulary,
                            &p.state.sampling,
                            &mut p.state.generated,
                            &mut p.state.rng,
                        )
                    };
                    match resolved {
                        Some(res) => Ok(res),
                        None => {
                            let full = self.engines.read_batch_logits_slice(out.row_off, rows_fed)?;
                            Ok(sampling::accept_tree(
                                &tree.tokens,
                                &tree.children,
                                &full,
                                vocabulary,
                                &p.state.sampling,
                                &mut p.state.generated,
                                &mut p.state.rng,
                            ))
                        }
                    }
                }
                (Some(tree), BatchReadPayload::FullLogits(mut full)) => {
                    if let Some(held) = entry.constraint.as_deref() {
                        // Linear-as-tree with constraint: mask draft rows and settle token cleanly.
                        let drafts = &tree.tokens[1..];
                        held.mask_rows(&mut full, vocabulary, drafts);
                    }
                    let (path, accepted_tokens, mut tok) = sampling::accept_tree(
                        &tree.tokens,
                        &tree.children,
                        &full,
                        vocabulary,
                        &p.state.sampling,
                        &mut p.state.generated,
                        &mut p.state.rng,
                    );
                    if let Some(held) = entry.constraint.as_deref_mut() {
                        let last_node = *path.last().unwrap_or(&0);
                        tok = held.settle(
                            &accepted_tokens,
                            tok,
                            &full[last_node * vocabulary..(last_node + 1) * vocabulary],
                            &p.state.sampling,
                            &p.state.generated,
                            &mut p.state.rng,
                        )?;
                    }
                    Ok((path, accepted_tokens, tok))
                }
                (None, BatchReadPayload::TopK { rows, totals }) => {
                    let picked = if !p.state.sampling.needs_logits() {
                        rows.first()
                            .and_then(|r| r.first())
                            .filter(|&&(logit, tok)| logit.is_finite() && (tok as usize) < vocabulary)
                            .map(|&(_, tok)| tok)
                    } else if let Some(tots) = totals {
                        sampling::try_accept_top_p(
                            &[],
                            &rows,
                            &tots,
                            vocabulary,
                            &p.state.sampling,
                            &mut p.state.generated,
                            &mut p.state.rng,
                        )
                        .map(|(_, tok)| tok)
                    } else {
                        sampling::try_accept_top(
                            &[],
                            &rows,
                            vocabulary,
                            &p.state.sampling,
                            &mut p.state.generated,
                            &mut p.state.rng,
                        )
                        .map(|(_, tok)| tok)
                    };
                    match picked {
                        Some(tok) => Ok((vec![0usize], Vec::new(), tok)),
                        None => {
                            let full = self.engines.read_batch_logits_slice(out.row_off, 1)?;
                            let tok = pick(&full, &p.state.sampling, &p.state.generated, &mut p.state.rng, &mut entry.constraint)?;
                            Ok((vec![0usize], Vec::new(), tok))
                        }
                    }
                }
                (None, BatchReadPayload::FullLogits(full)) => {
                    let tok = pick(&full, &p.state.sampling, &p.state.generated, &mut p.state.rng, &mut entry.constraint)?;
                    Ok((vec![0usize], Vec::new(), tok))
                }
            })();
            let (path, accepted_tokens, next_tok) = match verify_res {
                Ok(v) => v,
                Err(err) => {
                    self.reset_slot(p.slot);
                    entry.task.stage = TaskStage::Done;
                    outcomes[p.entry_idx] = BatchTaskOutcome::Failed(err);
                    continue;
                }
            };
            if !p.engine_draft && drafts_count > 0 {
                p.state.policy.record(drafts_count, accepted_tokens.len());
            }
            let (mut kept, mut stop) = (accepted_tokens.len(), false);
            for (idx, &draft) in accepted_tokens.iter().enumerate() {
                if p.state.end.contains(&draft) {
                    (kept, stop) = (idx, true);
                    break;
                }
                (entry.emit)(draft);
                p.state.done.emitted += 1;
                if p.state.done.emitted == p.state.max_new || (entry.cancelled)() {
                    (kept, stop) = (idx, true);
                    break;
                }
            }
            let mut committed = Vec::with_capacity(1 + kept);
            committed.push(p.state.next);
            committed.extend_from_slice(&accepted_tokens[..kept]);
            verified.push(VerifiedBatchSlot {
                entry_idx: p.entry_idx,
                slot: p.slot,
                state: p.state,
                engine_draft: p.engine_draft,
                row_off: out.row_off,
                rows_fed,
                pos0: out.pos0,
                path: path[..1 + kept].to_vec(),
                accepted_tokens,
                committed,
                kept,
                stop,
                next_tok,
            });
        }

        // Batch-commit all verified slots together with per-slot error isolation (S2-4): healthy
        // slots continue even if one sibling slot fails commit.
        if !verified.is_empty() {
            let commit_items: Vec<BatchCommitSlot<'_>> = verified
                .iter()
                .map(|v| BatchCommitSlot {
                    slot: v.slot,
                    row_off: v.row_off,
                    rows_fed: v.rows_fed,
                    pos0: v.pos0,
                    path: &v.path,
                    accepted_tokens: &v.committed,
                })
                .collect();
            let commit_results = self.engines.commit_batch_slots(&commit_items);
            let engine_tracks_drafts = self.engines.take_draft_stats().is_some();
            for (mut v, res) in verified.into_iter().zip(commit_results) {
                if let Err(err) = res {
                    self.reset_slot(v.slot);
                    entries[v.entry_idx].task.stage = TaskStage::Done;
                    outcomes[v.entry_idx] = BatchTaskOutcome::Failed(err);
                    continue;
                }
                let entry = &mut entries[v.entry_idx];
                if engine_tracks_drafts && v.engine_draft && v.rows_fed > 1 {
                    let mut hist = vec![0usize; v.kept + 1];
                    hist[v.kept] = 1;
                    entry.task.decode.add_draft_stats(Some((0, hist, 0.0)));
                }
                // Update Session's own history for this slot cleanly (active_slot_now never changes inside Step 4).
                let slot_hist_len = if v.slot == active_slot_now {
                    self.history.extend_from_slice(&v.committed);
                    self.history.len()
                } else if let Some(st) = self.slots.get_mut(v.slot) {
                    st.history.extend_from_slice(&v.committed);
                    st.history.len()
                } else {
                    0
                };
                v.state.done.accepted += v.kept;
                if v.engine_draft {
                    v.state.done.engine_accepted += v.kept;
                }
                v.state.ngrams.extend(&v.accepted_tokens[..v.kept]);
                Probe::passed(
                    &mut v.state.probe,
                    &v.accepted_tokens[..v.kept].iter().copied().chain([v.next_tok]).collect::<Vec<_>>(),
                    &mut v.state.done,
                );
                participated.push(v.entry_idx);
                if v.stop {
                    to_finalize.push((v.entry_idx, v.state.into_decoded()));
                    outcomes[v.entry_idx] = BatchTaskOutcome::Done;
                } else {
                    if slot_hist_len >= v.state.mark_at {
                        mark_candidates.push((v.entry_idx, v.slot));
                    }
                    v.state.next = v.next_tok;
                    v.state.next_emitted = false;
                    entry.task.stage = TaskStage::Decode(v.state);
                    outcomes[v.entry_idx] = BatchTaskOutcome::Continue;
                }
            }
        }

        // Step 4b: Take periodic marks AFTER all slots committed and updated histories (never switches
        // slots mid-Step-4 so `batch_rewinds` and `active_slot_now` stay 100% invariant).
        for (entry_idx, slot) in mark_candidates {
            if let TaskStage::Decode(ref mut st) = entries[entry_idx].task.stage {
                let res = self.switch_slot(slot).and_then(|()| {
                    let history = &self.history;
                    mark(&mut self.engines, history, &mut st.mark_at, &mut st.done)
                });
                if let Err(err) = res {
                    self.reset_slot(slot);
                    entries[entry_idx].task.stage = TaskStage::Done;
                    outcomes[entry_idx] = BatchTaskOutcome::Failed(err);
                }
            }
        }

        // Step 5: Attribute full round wall-clock seconds and expert counts (P2-2),
        // finalize completed tasks, sync 3-layer active_slot (`Session`, `Engine`, `Drafter`), and clear shared profile.
        let (hits_after, host_after, drive_after) = self.engines.counts();
        let cpu_after = self.engines.cpu_routes();
        let round_secs = round_started.elapsed().as_secs_f64();
        let n_part = participated.len().max(1) as u64;
        let d_hits = hits_after.saturating_sub(hits_before);
        let d_host = host_after.saturating_sub(host_before);
        let d_drive = drive_after.saturating_sub(drive_before);
        let d_cpu = cpu_after.saturating_sub(cpu_before);
        for (k, &idx) in participated.iter().enumerate() {
            let k = k as u64;
            entries[idx].task.decode.decode_seconds += round_secs;
            entries[idx].task.decode.vram_hits += d_hits / n_part + u64::from(k < d_hits % n_part);
            entries[idx].task.decode.host_hits += d_host / n_part + u64::from(k < d_host % n_part);
            entries[idx].task.decode.drive_reads += d_drive / n_part + u64::from(k < d_drive % n_part);
            entries[idx].task.decode.cpu_routes += d_cpu / n_part + u64::from(k < d_cpu % n_part);
        }
        for (idx, decoded) in to_finalize {
            entries[idx].task.finalize_decoded(self, decoded);
        }
        self.engines.sync_batch_slot();
        drop(self.engines.take_profile());
        drop(self.engines.take_draft_stats());
        Ok(outcomes)
    }
    /// Prepare a resumable [`SessionTask`] on the currently active slot.
    pub fn start_task(
        &mut self,
        tokens: &[u32],
        max_new: usize,
        sampling: &Sampling,
        seed: u64,
        progress: &mut dyn FnMut(usize, usize),
    ) -> Result<SessionTask, String> {
        let slot = self.active_slot;
        self.start_task_on_slot(slot, tokens, max_new, sampling, seed, progress)
    }

    /// Prepare a resumable [`SessionTask`] bound to S1 VRAM slot `slot` (validates bounds against
    /// `slot_context`, resumes from the best held/checkpointed prefix on `slot`, and plans prefill
    /// checkpoint segments without executing any pass yet).
    pub fn start_task_on_slot(
        &mut self,
        slot: usize,
        tokens: &[u32],
        max_new: usize,
        sampling: &Sampling,
        seed: u64,
        progress: &mut dyn FnMut(usize, usize),
    ) -> Result<SessionTask, String> {
        self.switch_slot(slot)?;
        let prev_status = self.slots.get(slot).map(|m| m.status).unwrap_or(SlotStatus::Free);
        let started = Instant::now();
        self.last_metrics = Map::new();
        let limit = self.slot_context();
        if tokens.is_empty() || max_new == 0 || tokens.len() + max_new > limit {
            return Err("Straydog prompt plus output exceeds the allocated context".into());
        }
        // Invariant B (`SharedPaged`) + Stage M3b CoW Prefix Sharing:
        // Order: (1) plan share -> (2) pin `src_slot` -> (3) delta reserve with unique physical-page
        // accounting -> (4) if delta reserve fails while `src_slot` is pinned, unpin and fall back
        // to standard `Kept` eviction + full reservation (guarantees sharing >= non-sharing admission).
        let mut reserved_paged = false;
        let mut paged_need_tokens = 0usize;
        let mut planned_share: Option<(usize, usize, usize)> = None;
        if self.engines.slot_layout() == SlotLayout::SharedPaged {
            let need_tokens = tokens
                .len()
                .saturating_add(max_new)
                .saturating_add(self.engines.verify_rows().max(1))
                .min(limit);
            paged_need_tokens = need_tokens;
            let other_active: Vec<usize> = self
                .slots
                .iter()
                .enumerate()
                .filter(|&(i, m)| i != slot && m.status == SlotStatus::Active)
                .map(|(i, _)| i)
                .collect();

            // P0-2 / P1-2: Check intact in-place reuse on `slot` (live extension, step mark, or
            // active-slot loop/void retry onto an intact checkpoint sharing pages with other active slots).
            // Distinguish active-slot re-entry (`planned_tokens > 0`) from fresh acquisition after
            // `acquire_slot` (which marks `status = Active` with `planned_tokens == 0`).
            let is_active_reentry = prev_status == SlotStatus::Active
                && self.slots.get(slot).is_some_and(|m| m.planned_tokens > 0);
            let fresh_admit = !is_active_reentry;
            let keep_intact_pages = self.intact_keep_pages_for_slot(slot, tokens);
            let mut reserved = false;
            if keep_intact_pages > 0 {
                if self.engines.can_admit_paged_pages_keeping(
                    slot,
                    need_tokens,
                    &other_active,
                    keep_intact_pages,
                ) {
                    let mut ok = self.engines.reserve_slot_pages_keeping(
                        slot,
                        need_tokens,
                        keep_intact_pages,
                        true,
                        fresh_admit,
                    )?;
                    while !ok {
                        let mut kept: Vec<(usize, Instant)> = self
                            .slots
                            .iter()
                            .enumerate()
                            .filter(|&(i, m)| i != slot && m.status == SlotStatus::Kept)
                            .map(|(i, m)| (i, m.last_used))
                            .collect();
                        kept.sort_by_key(|&(i, ts)| (self.last_kept_slot == Some(i), ts));
                        let Some((victim_kept, _)) = kept.first().copied() else {
                            break;
                        };
                        self.release_slot(victim_kept)?;
                        ok = self.engines.reserve_slot_pages_keeping(
                            slot,
                            need_tokens,
                            keep_intact_pages,
                            true,
                            fresh_admit,
                        )?;
                    }
                    reserved = ok;
                }
            }

            // Step 1-3: Try Snapshot-based CoW Prefix Sharing with `src_slot` pinned.
            if !reserved {
                if let Some((ckpt_slot, src_slot, shared_full_pages)) =
                    self.plan_prefix_share_for_slot(Some(slot), slot, tokens)
                {
                    if self.engines.can_admit_paged_pages_sharing(
                        need_tokens,
                        &other_active,
                        src_slot,
                        shared_full_pages,
                    ) {
                        let mut ok = self.engines.reserve_slot_pages_for_share(
                            slot,
                            need_tokens,
                            src_slot,
                            shared_full_pages,
                            true,
                            fresh_admit,
                        )?;
                        while !ok {
                            let mut kept: Vec<(usize, Instant)> = self
                                .slots
                                .iter()
                                .enumerate()
                                .filter(|&(i, m)| i != slot && i != src_slot && m.status == SlotStatus::Kept)
                                .map(|(i, m)| (i, m.last_used))
                                .collect();
                            kept.sort_by_key(|&(i, ts)| (self.last_kept_slot == Some(i), ts));
                            let Some((victim_kept, _)) = kept.first().copied() else {
                                break;
                            };
                            self.release_slot(victim_kept)?;
                            ok = self.engines.reserve_slot_pages_for_share(
                                slot,
                                need_tokens,
                                src_slot,
                                shared_full_pages,
                                true,
                                fresh_admit,
                            )?;
                        }
                        if ok {
                            reserved = true;
                            planned_share = Some((ckpt_slot, src_slot, shared_full_pages));
                        }
                    }
                }
            }

            // Fallback (P1-E): unpin `src_slot` and run standard `Kept` eviction + full reservation.
            // Use `reserve_slot_pages_keeping(..., 0, true, fresh_admit)` so active re-entries
            // without an intact checkpoint never discount unkept shared pages while preserving `admitted_seq`.
            if !reserved {
                planned_share = None;
                if !self.can_admit_paged_excluding(Some(slot), tokens.len(), max_new) {
                    return Err("Straydog SharedPaged KV pool lacks free pages for admission".into());
                }
                reserved = self
                    .engines
                    .reserve_slot_pages_keeping(slot, need_tokens, 0, true, fresh_admit)?;
                while !reserved {
                    let mut kept: Vec<(usize, Instant)> = self
                        .slots
                        .iter()
                        .enumerate()
                        .filter(|&(i, m)| i != slot && m.status == SlotStatus::Kept)
                        .map(|(i, m)| (i, m.last_used))
                        .collect();
                    kept.sort_by_key(|&(i, ts)| (self.last_kept_slot == Some(i), ts));
                    let Some((victim_kept, _)) = kept.first().copied() else {
                        break;
                    };
                    self.release_slot(victim_kept)?;
                    reserved = self
                        .engines
                        .reserve_slot_pages_keeping(slot, need_tokens, 0, true, fresh_admit)?;
                }
                if !reserved {
                    if let Some(meta) = self.slots.get_mut(slot) {
                        meta.status = prev_status;
                    }
                    return Err("Straydog SharedPaged KV pool lacks free pages for admission".into());
                }
            }
            reserved_paged = true;
        }
        if let Some(meta) = self.slots.get_mut(slot) {
            meta.status = SlotStatus::Active;
            meta.last_used = Instant::now();
        }
        let rollback_paged = |this: &mut Self| {
            if reserved_paged {
                if prev_status == SlotStatus::Kept {
                    this.engines.shrink_slot_reservation(slot);
                } else {
                    this.engines.release_slot_reservation(slot);
                }
            }
            if let Some(meta) = this.slots.get_mut(slot) {
                meta.status = prev_status;
            }
        };
        // (an image position's id is past the vocabulary: engines that read images take its rows)
        let vision = self.engines.vision();
        if tokens.iter().any(|&token| token as usize >= self.vocabulary && !(vision && token >= crate::vision::IMAGE_TOKEN)) {
            rollback_paged(self);
            return Err("Straydog token is out of range".into());
        }
        if let Err(err) = sampling.check() {
            rollback_paged(self);
            return Err(err);
        }
        if let Err(err) = self.files.check_unchanged() {
            rollback_paged(self);
            return Err(err);
        }
        self.agreed = 0;
        let (reused, resumed_from) = match self.resume_with_share(tokens, planned_share) {
            Ok(pair) => pair,
            Err(err) => {
                rollback_paged(self);
                return Err(err);
            }
        };
        // Tighten `future_pages` down to this request's exact post-resume need using floor(`reused/256`)
        // kept full pages so a mid-page shared boundary ALWAYS retains +1 CoW page (preserving `admitted_seq`).
        if reserved_paged {
            let keep_full = reused / super::muse_glimmer::paged_kv::MUSE_KV_PAGE_SIZE;
            match self
                .engines
                .reserve_slot_pages_keeping(slot, paged_need_tokens, keep_full, true, false)
            {
                Ok(true) => {}
                Ok(false) => {
                    rollback_paged(self);
                    return Err("Straydog SharedPaged KV pool lacks free pages for admission".into());
                }
                Err(err) => {
                    rollback_paged(self);
                    return Err(err);
                }
            }
        }
        // Set `planned_tokens` and clear `void_dirty` AFTER `resume()` and tighten succeed.
        if let Some(meta) = self.slots.get_mut(slot) {
            meta.planned_tokens = tokens.len();
            meta.void_dirty = false;
        }
        let agreed = self.agreed.max(reused);
        let resume_seconds = started.elapsed().as_secs_f64();
        let total = tokens.len();
        // (a long prompt's progress shows at once, where it was resumed: its first pass's report came after that pass, 7-8 s into
        // an 87K-token prompt that read 82K)
        if total - reused > PROGRESS_AT_ONCE {
            progress(reused, total);
        }
        let mut fed = reused;
        let mut made_root = None;
        let mut segments = Vec::new();
        if let Some(root) = self.root_mark(tokens, reused) {
            if let Some(stem) = stem(agreed, fed, root) {
                segments.push(PrefillSegment {
                    start: fed,
                    end: stem,
                    capture_at: None,
                    finish: SegmentFinish::SaveCheckpoint { root: true },
                    track_tail: false,
                });
                fed = stem;
            }
            segments.push(PrefillSegment {
                start: fed,
                end: root,
                capture_at: None,
                finish: SegmentFinish::SaveCheckpoint { root: true },
                track_tail: false,
            });
            fed = root;
            made_root = Some(root);
        }
        // (a turn inside the last pass of what is left: that pass keeps the state there, saved after it;
        //  arm capture_at immediately before the final pass only so earlier passes stay interruptible)
        let mut captured = None;
        if let Some(start) = self.turn_mark(tokens, fed) {
            let last_pass = fed + (total - fed - 1) / self.batch * self.batch;
            if self.capture_turns && start > last_pass && start < total && self.engines.capture_at(None) {
                captured = Some(start);
            } else {
                segments.push(PrefillSegment {
                    start: fed,
                    end: start,
                    capture_at: None,
                    finish: SegmentFinish::SaveCheckpoint { root: false },
                    track_tail: false,
                });
                fed = start;
            }
        }
        segments.push(PrefillSegment {
            start: fed,
            end: total,
            capture_at: captured,
            finish: match captured {
                Some(position) => SegmentFinish::SaveCaptured { position },
                None => SegmentFinish::None,
            },
            track_tail: fed > reused,
        });
        Ok(SessionTask {
            slot,
            started,
            max_new,
            sampling: sampling.clone(),
            seed,
            prefill: None,
            decode: DecodeAccum::default(),
            metrics: None,
            stage: TaskStage::Prefill(PrefillState {
                tokens: tokens.to_vec(),
                segments,
                seg_index: 0,
                seg_offset: 0,
                reused,
                resumed_from,
                agreed,
                resume_seconds,
                checkpoint_seconds: 0.0,
                made_root,
                prefill_seconds: resume_seconds,
                vram_hits: 0,
                host_hits: 0,
                drive_reads: 0,
                drive_bytes: 0,
                profile: std::collections::BTreeMap::new(),
                store: None,
                tail: None,
                last_pass_was_tail: false,
                last_logits: None,
            }),
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn generate_once(&mut self, tokens: &[u32], max_new: usize, sampling: &Sampling, seed: u64, cancelled: &dyn Fn() -> bool,
                     progress: &mut dyn FnMut(usize, usize), emit: &mut dyn FnMut(u32), constraint: Option<&mut Constraint>)
                     -> Result<(), String> {
        let mut task = self.start_task(tokens, max_new, sampling, seed, &mut *progress)?;
        let outcome = task.step(self, StepBudget::Unlimited, cancelled, progress, emit, constraint)?;
        debug_assert_eq!(outcome, StepOutcome::Done);
        Ok(())
    }
}

impl<E: Engines> Session<E> {

    /// The prompt tokens already held, after restoring the state they need: the held sequence when
    /// the prompt extends it ("live"), else the longest checkpoint the prompt extends that the
    /// held sequence matches as far ("turn", the last, "prior", or "root"; its K/V rows are then
    /// the held ones) or, whole, whatever is held, else none (the engines start over). At least one
    /// prompt token is left to run.
    fn resume_with_share(
        &mut self,
        tokens: &[u32],
        planned_share: Option<(usize, usize, usize)>,
    ) -> Result<(usize, &'static str), String> {
        let void_dirty = self.slots.get(self.active_slot).is_some_and(|m| m.void_dirty);
        let limit = tokens.len() - 1;
        let held = &self.history;
        if !void_dirty && !held.is_empty() && held.len() <= limit && tokens.starts_with(held) {
            return Ok((held.len(), "live"));
        }
        let span = held.len().min(limit);
        let common = (0..span).find(|&index| held[index] != tokens[index]).unwrap_or(span);
        // (how far the prompt agrees with what is held or checkpointed: where a client changed it)
        self.agreed = self.checkpoints.iter()
            .map(|checkpoint| checkpoint.tokens.iter().zip(tokens).take_while(|(a, b)| a == b).count())
            .chain([common]).max().unwrap_or(0);
        let whole = self.engines.whole_checkpoints();
        let best = self.checkpoints.iter().enumerate()
            .filter(|(_, checkpoint)| (whole || checkpoint.tokens.len() <= common) && checkpoint.tokens.len() <= limit
                    && tokens.starts_with(&checkpoint.tokens) && self.engines.holds(checkpoint.slot))
            .max_by_key(|(_, checkpoint)| checkpoint.tokens.len())
            .map(|(index, _)| index);
        // The last mark of the reply the held sequence ends with that the prompt keeps the sequence as far as, where no
        // checkpoint reaches further: the sequence goes back to it in place (skipped when rings are void-dirty).
        let reach = best.map_or(0, |index| self.checkpoints[index].tokens.len());
        if !void_dirty {
            while let Some(mark) = self.marks.iter().rev().copied().find(|&mark| mark > reach && mark <= common) {
                match self.engines.mark(Some(mark)) {
                    Ok(true) => {
                        // (a mark above it is of what the sequence has left)
                        self.marks.retain(|&kept| kept <= mark);
                        self.history.truncate(mark);
                        return Ok((mark, "step"));
                    }
                    Ok(false) => self.marks.retain(|&kept| kept != mark),
                    Err(error) => {
                        self.reset_active_slot();
                        return Err(error);
                    }
                }
            }
        }
        let Some(index) = best else {
            self.reset_active_slot();
            return Ok((0, "none"));
        };
        let index = refreshed(&mut self.checkpoints, index);
        let checkpoint = &self.checkpoints[index];
        let kind = if checkpoint.root {
            "root"
        } else if self.checkpoints[index + 1..].iter().all(|later| later.root) {
            "turn"
        } else {
            "prior"
        };
        let (slot, saved) = (checkpoint.slot, checkpoint.tokens.clone());
        let restore_res = match planned_share {
            Some((expected_ckpt, src_slot, shared_full_pages)) if expected_ckpt == slot => {
                self.engines
                    .restore_checkpoint_with_shared_prefix(slot, src_slot, shared_full_pages)
            }
            _ => self.engines.checkpoint(slot, false),
        };
        if let Err(error) = restore_res {
            self.reset_active_slot();
            return Err(error);
        }
        // (the marks were above where the sequence now is, or of another sequence)
        self.marks.clear();
        self.history = saved;
        Ok((self.history.len(), kind))
    }

    /// Where the prompt's last generation prompt begins, less [`TURN_BACK`], to be checkpointed: past
    /// what is held, within the prompt's last [`TURN_REACH`] tokens.
    fn turn_mark(&self, tokens: &[u32], reused: usize) -> Option<usize> {
        let start = self.turn_start.filter(|_| self.engines.checkpoints() > 0)?;
        turn_at(tokens, reused, start)
    }

    /// Where the prompt's system prompt ends (its first user message begins), to be checkpointed
    /// as its conversation's root: past what is held, at least [`ROOT_MINIMUM`] tokens in, and only
    /// with a checkpoint left for the turns.
    fn root_mark(&self, tokens: &[u32], reused: usize) -> Option<usize> {
        if self.engines.checkpoints() <= 1 {
            return None;
        }
        root_at(tokens, reused, &self.root_end)
    }

    /// Save the held state as a checkpoint, the root (the last root becoming a turn's) or the last
    /// turn's: one of the same tokens just becomes the last; else a free slot takes it, one chosen by
    /// [`evicted`] giving its up when all are taken. The engines' budget gives the root's up last.
    fn save_checkpoint(&mut self, root: bool) -> Result<(), String> {
        self.save_checkpoint_of(root, None)
    }

    /// [`Session::save_checkpoint`] of the held state, or of the state the last pass kept partway at `captured` tokens
    /// ([`Engines::capture_at`]).
    fn save_checkpoint_of(&mut self, root: bool, captured: Option<usize>) -> Result<(), String> {
        let tokens = &self.history[..captured.unwrap_or(self.history.len())];
        // (checkpoints the engines gave up are gone: one of the same tokens is taken again)
        let engines = &self.engines;
        self.checkpoints.retain(|checkpoint| engines.holds(checkpoint.slot));
        let demoted_indices = if root { demoted(&self.checkpoints, tokens) } else { Vec::new() };
        for &index in &demoted_indices {
            self.checkpoints[index].root = false;
        }
        let mut did_save = false;
        if let Some(index) = self.checkpoints.iter().position(|checkpoint| checkpoint.tokens == tokens) {
            let mut same = self.checkpoints.remove(index);
            same.root |= root;
            self.checkpoints.push(same);
            did_save = true;
        } else {
            let slots = self.engines.checkpoints();
            if slots == 0 {
                for &index in &demoted_indices {
                    self.checkpoints[index].root = true;
                }
                return Ok(());
            }
            // Invariant C: compute replacement candidate WITHOUT removing it before save succeeds,
            // so a failed or budget-skipped save never drops an existing valid checkpoint.
            let replaced = (self.checkpoints.len() >= slots).then(|| evicted(&self.checkpoints, tokens));
            let slot = match replaced {
                Some(idx) => self.checkpoints[idx].slot,
                None => (0..slots)
                    .find(|slot| self.checkpoints.iter().all(|checkpoint| checkpoint.slot != *slot))
                    .ok_or("no free Straydog checkpoint")?,
            };
            let tokens = tokens.to_vec();
            let save_res = match captured {
                Some(_) => self.engines.checkpoint_captured_save(slot),
                None => self.engines.checkpoint_save(slot),
            };
            let saved = match save_res {
                Ok(saved) => saved,
                Err(err) => {
                    for &index in &demoted_indices {
                        self.checkpoints[index].root = true;
                    }
                    return Err(err);
                }
            };
            match saved {
                CheckpointSaved::Saved => {
                    did_save = true;
                    if let Some(idx) = replaced {
                        self.checkpoints.remove(idx);
                    }
                    let engines = &self.engines;
                    self.checkpoints.retain(|checkpoint| engines.holds(checkpoint.slot));
                    if self.engines.holds(slot) {
                        self.checkpoints.push(Checkpoint { slot, tokens, root });
                    }
                }
                CheckpointSaved::SkippedBudget => {
                    // Restore any root flags we speculatively demoted and leave existing
                    // checkpoints completely untouched (prevents P0-1 stale snapshot aliasing).
                    for &index in &demoted_indices {
                        self.checkpoints[index].root = true;
                    }
                    let engines = &self.engines;
                    self.checkpoints.retain(|checkpoint| engines.holds(checkpoint.slot));
                }
            }
        }
        // (the root a budget gives up last: the latest conversation's; and the latest turn right before it)
        let kept = self.checkpoints.iter().rev().find(|checkpoint| checkpoint.root).map(|checkpoint| checkpoint.slot);
        self.engines.keep_checkpoint(kept);
        // Pin the newly-created root checkpoint (only when actually saved, not on SkippedBudget)
        // so a `tend_memory` tick between `done` and `prefix_state` export cannot evict it.
        if root && did_save {
            if let Some(slot) = kept {
                self.engines.pin_checkpoint(slot, true);
            }
        }
        let recent_turn = self.checkpoints.iter().rev().find(|checkpoint| !checkpoint.root).map(|checkpoint| checkpoint.slot);
        self.engines.recent_turn_checkpoint(recent_turn);
        Ok(())
    }

    /// A token a kept conversation may hold: the vocabulary's, and an image position's where the engines read images (its id from the
    /// image's digest, as the next request's prompt gives it again: an agent's conversation holds the pages it checked, and none was kept).
    fn keeps(&self, token: u32) -> bool {
        (token as usize) < self.vocabulary || (token >= crate::vision::IMAGE_TOKEN && self.engines.vision())
    }

    /// The checkpoint a kept conversation is: the latest turn's the engines still hold, of at least [`KEPT_MINIMUM`] tokens. None without
    /// one, or when it holds tokens [`keeps`](Self::keeps) refuses.
    fn kept_checkpoint(&self) -> Option<&Checkpoint> {
        self.checkpoints.iter().rev()
            .find(|checkpoint| !checkpoint.root && checkpoint.tokens.len() >= KEPT_MINIMUM && self.engines.holds(checkpoint.slot))
            .filter(|checkpoint| checkpoint.tokens.iter().all(|&token| self.keeps(token)))
    }

    /// The kept conversation (`--keep-conversation`, [`Engines::export_checkpoint`]): the [`kept_checkpoint`](Self::kept_checkpoint), where
    /// the last reply began, as a prefix state's bytes ([`crate::prefix::header`]: the tokens, then the engines' checkpoint) and its tokens.
    pub fn export_conversation(&mut self) -> Result<Option<(Vec<u32>, Vec<u8>)>, String> {
        let Some(checkpoint) = self.kept_checkpoint() else {
            return Ok(None);
        };
        let (slot, tokens) = (checkpoint.slot, checkpoint.tokens.clone());
        let est = self.engines.checkpoint_bytes(slot);
        if !self.engines.can_accept_s2(est) {
            return Err("host RAM is under pressure (< 4 GiB available); skipping conversation export".into());
        }
        let state = self.engines.export_checkpoint(slot)?;
        let mut bytes = crate::prefix::header(tokens.len(), 0, &[(KEPT_TOKENS, 4 * tokens.len() as u64), (KEPT_CHECKPOINT, state.len() as u64)]);
        bytes.extend_from_slice(&crate::prefix::token_bytes(&tokens));
        bytes.extend_from_slice(&state);
        Ok(Some((tokens, bytes)))
    }

    /// The system block's state for the next start: the newest root checkpoint the engines hold, as [`export_conversation`]'s bytes are
    /// (the tokens, then the engines' checkpoint), and its tokens. None without one.
    pub fn export_root(&mut self) -> Result<Option<(Vec<u32>, Vec<u8>)>, String> {
        self.export_root_matching(None)
    }

    /// [`Session::export_root`] pinned to a specific root `digest` when provided (so a deferred
    /// `prefix_state` save still exports the exact root requested even if another conversation
    /// subsequently created a newer root).
    pub fn export_root_matching(&mut self, digest: Option<&str>) -> Result<Option<(Vec<u32>, Vec<u8>)>, String> {
        let engines = &self.engines;
        let found = match digest {
            Some(want) => self
                .checkpoints
                .iter()
                .rev()
                .find(|checkpoint| {
                    checkpoint.root
                        && engines.holds(checkpoint.slot)
                        && crate::prefix::tokens_digest(&checkpoint.tokens) == want
                })
                .or_else(|| {
                    self.checkpoints.iter().rev().find(|checkpoint| {
                        engines.holds(checkpoint.slot)
                            && crate::prefix::tokens_digest(&checkpoint.tokens) == want
                    })
                }),
            None => self.checkpoints.iter().rev().find(|checkpoint| checkpoint.root && engines.holds(checkpoint.slot)),
        };
        let Some(checkpoint) = found else {
            return Ok(None);
        };
        let (slot, tokens) = (checkpoint.slot, checkpoint.tokens.clone());
        let est = self.engines.checkpoint_bytes(slot);
        if !self.engines.can_accept_s2(est) {
            self.engines.pin_checkpoint(slot, false);
            return Ok(None);
        }
        let state = self.engines.export_checkpoint(slot);
        // Export finished (or failed): release the temporary export pin so normal eviction applies.
        self.engines.pin_checkpoint(slot, false);
        let state = state?;
        let mut bytes = crate::prefix::header(tokens.len(), 0, &[(KEPT_TOKENS, 4 * tokens.len() as u64), (KEPT_CHECKPOINT, state.len() as u64)]);
        bytes.extend_from_slice(&crate::prefix::token_bytes(&tokens));
        bytes.extend_from_slice(&state);
        Ok(Some((tokens, bytes)))
    }

    /// Take another start's [`export_root`](Self::export_root) as the root checkpoint of its tokens, as
    /// [`import_conversation`](Self::import_conversation) takes a conversation: a request that begins with them goes on from there, and
    /// the budget gives the root up last. The tokens it holds.
    pub fn import_root(&mut self, bytes: &[u8]) -> Result<usize, String> {
        let held = self.import_conversation(bytes)?;
        if let Some(checkpoint) = self.checkpoints.last_mut() {
            checkpoint.root = true;
        }
        let kept = self.checkpoints.iter().rev().find(|checkpoint| checkpoint.root).map(|checkpoint| checkpoint.slot);
        self.engines.keep_checkpoint(kept);
        Ok(held)
    }

    /// About the host bytes a kept conversation of `tokens` takes once read ([`Engines::state_bytes`]; 0: not known).
    pub fn state_size(&self, tokens: usize) -> u64 {
        self.engines.state_bytes(tokens)
    }

    /// How many of `tokens` the session can go on from without a kept state: the held sequence, or a checkpoint, that they begin with.
    pub fn held_prefix(&self, tokens: &[u32]) -> usize {
        let live = if !self.history.is_empty() && tokens.starts_with(&self.history) { self.history.len() } else { 0 };
        self.checkpoints.iter().filter(|checkpoint| self.engines.holds(checkpoint.slot) && tokens.starts_with(&checkpoint.tokens))
            .map(|checkpoint| checkpoint.tokens.len()).chain([live]).max().unwrap_or(0)
    }

    /// How many of `tokens` are covered by a saved checkpoint (survives `self.reset()`, e.g. on a `VOID_PASS` retry).
    pub fn checkpointed_prefix(&self, tokens: &[u32]) -> usize {
        self.checkpoints.iter()
            .filter(|checkpoint| self.engines.holds(checkpoint.slot) && tokens.starts_with(&checkpoint.tokens))
            .map(|checkpoint| checkpoint.tokens.len())
            .max()
            .unwrap_or(0)
    }

    /// The bytes [`export_conversation`](Self::export_conversation) would give now (the latest turn's tokens with them); None as it gives none.
    pub fn conversation_size(&self) -> Option<(usize, u64)> {
        let checkpoint = self.kept_checkpoint()?;
        // (an estimate before the copy: the state grows with its tokens about as the engines' snapshots do)
        Some((checkpoint.tokens.len(), self.engines.checkpoint_bytes(checkpoint.slot)))
    }

    /// Take another start's [`export_conversation`](Self::export_conversation) as a checkpoint of its tokens (a free slot, or one
    /// [`evicted`] gives up): the next request that begins with them goes on from there. Refused with nothing changed if the bytes are not
    /// such a state or do not fit these engines to the byte. The tokens it holds.
    pub fn import_conversation(&mut self, bytes: &[u8]) -> Result<usize, String> {
        let parsed = crate::prefix::parse(bytes)?;
        let expected = parsed.sections.first().map(|&(_, held)| held);
        if parsed.sections.len() != 2 || parsed.sections[0].0 != KEPT_TOKENS || parsed.sections[1].0 != KEPT_CHECKPOINT
            || expected != Some(4 * parsed.tokens as u64) {
            return Err("not a kept conversation of these engines".into());
        }
        let tokens = crate::prefix::tokens_of(parsed.payload, parsed.tokens);
        if tokens.is_empty() || !tokens.iter().all(|&token| self.keeps(token)) {
            return Err("a kept conversation with tokens outside the vocabulary".into());
        }
        let engines = &self.engines;
        self.checkpoints.retain(|checkpoint| engines.holds(checkpoint.slot));
        let slots = self.engines.checkpoints();
        if slots == 0 {
            return Err("these engines keep no checkpoints".into());
        }
        // (a free slot, or the one evicted gives up: its checkpoint is forgotten only once the import holds)
        let replaced = (self.checkpoints.len() >= slots).then(|| evicted(&self.checkpoints, &tokens));
        let slot = match replaced {
            Some(index) => self.checkpoints[index].slot,
            None => (0..slots).find(|slot| self.checkpoints.iter().all(|checkpoint| checkpoint.slot != *slot)).ok_or("no free Straydog checkpoint")?,
        };
        let held = self.engines.import_checkpoint(slot, &parsed.payload[4 * tokens.len()..], &tokens)?;
        if let Some(index) = replaced {
            self.checkpoints.remove(index);
        }
        // (and those whose slots the budget gave up for it)
        let engines = &self.engines;
        self.checkpoints.retain(|checkpoint| engines.holds(checkpoint.slot));
        self.checkpoints.push(Checkpoint { slot, tokens, root: false });
        Ok(held)
    }

    /// What a later start warms up with ([`Warm::state`]).
    pub fn warm_state(&self) -> Value {
        self.warmth.state(&self.engines)
    }

    /// Warm up with an earlier run's [`warm_state`](Self::warm_state), step by step
    /// ([`warm_step`](Self::warm_step)) while no request runs ([`Warm::start`]). The experts to bring
    /// into VRAM and the host tier.
    pub fn warm(&mut self, state: &Value) -> Result<(usize, usize), String> {
        self.warmth.start(&mut self.engines, state)
    }

    /// One step of the warm-up ([`Warm::step`]).
    pub fn warm_step(&mut self, count: usize, in_flight: usize) -> Result<Warmed, String> {
        self.warmth.step(&mut self.engines, count, in_flight)
    }

    /// The warm-up's steps and its waits since the last call ([`Warm::waits`]).
    pub fn warm_waits(&mut self) -> (usize, usize, usize) {
        self.warmth.waits()
    }

    /// What the fill placed so far ([`Warm::filled`]).
    pub fn filled(&self) -> (usize, usize, u64) {
        self.warmth.filled(&self.engines)
    }

    /// Wait for the expert stores' reads and copies (before the process ends).
    pub fn settle(&mut self) -> Result<(), String> {
        self.engines.settle()
    }

    /// Between requests: a step of copying the checkpoints taken, then of making the stores' room
    /// for the next prefill (without waiting); whether that is done.
    pub fn make_room(&mut self) -> Result<bool, String> {
        self.engines.make_room()
    }

    /// Between requests: the host tier given back where the machine's memory runs short ([`Engines::tend_memory`]).
    pub fn tend_memory(&mut self) -> Result<(), String> {
        self.engines.tend_memory()
    }

    /// Idle-only vision encoder read-ahead, decoupled from [`Session::tend_memory`].
    pub fn warm_vision_idle(&mut self) {
        self.engines.warm_vision_idle();
    }

    /// Whether the session's host checkpoint store is under RAM pressure.
    pub fn is_ram_pressured(&self) -> bool {
        self.engines.is_ram_pressured()
    }

    /// After the first passes: lend the expert stores the VRAM the cards still have spare
    /// ([`Engines::lend_spare`]); the placement then counts the slots they have now.
    pub fn lend_spare(&mut self) -> Result<(), String> {
        let slots = self.engines.lend_spare()?;
        if !slots.is_empty() {
            self.placement["expert_slots"] = json!(slots);
        }
        Ok(())
    }
}

/// Pure S1 slot selection policy used by [`Session::peek_slot_for_prompt`] (Design §3.4, P1-1).
fn pick_slot_candidate(
    slots: &[(SlotStatus, &[u32], Instant)],
    last_kept_slot: Option<usize>,
    prompt: &[u32],
) -> Option<usize> {
    let mut best_continuation: Option<(usize, usize)> = None;
    let mut best_partial: Option<(usize, usize)> = None;
    for (idx, &(status, held, _)) in slots.iter().enumerate() {
        if status != SlotStatus::Kept || held.is_empty() {
            continue;
        }
        let common = held.iter().zip(prompt).take_while(|(a, b)| a == b).count();
        if common == 0 {
            continue;
        }
        let is_continuation = common == held.len() || (common >= 64 && common.saturating_mul(2) >= held.len());
        if is_continuation && best_continuation.is_none_or(|(_, best)| common > best) {
            best_continuation = Some((idx, common));
        }
        if best_partial.is_none_or(|(_, best)| common > best) {
            best_partial = Some((idx, common));
        }
    }
    if let Some((idx, _)) = best_continuation {
        return Some(idx);
    }
    if let Some(free) = slots.iter().position(|&(status, _, _)| status == SlotStatus::Free) {
        return Some(free);
    }
    if let Some((idx, _)) = best_partial {
        return Some(idx);
    }
    slots
        .iter()
        .enumerate()
        .filter(|(_, &(status, _, _))| status == SlotStatus::Kept)
        .min_by_key(|(idx, &(_, _, last_used))| (last_kept_slot == Some(*idx), last_used))
        .map(|(idx, _)| idx)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A toy model over a small vocabulary: after a sequence it favors the token that followed the
    /// last token's previous occurrence (else a fixed successor), with smaller logits for the rest
    /// that depend on the whole sequence. It verifies up to `rows` tokens a pass.
    #[derive(Default)]
    struct Toy {
        vocabulary: usize,
        rows: usize,
        held: Vec<u32>,
        verified_from: Option<usize>,
        proposals: std::collections::VecDeque<Result<Option<Vec<u32>>, String>>,
        draft_calls: Vec<(u32, usize)>,
        draws: Vec<Option<Draw>>,
        verified: Vec<Vec<u32>>,
        rewinds: Vec<usize>,
        /// Whether it keeps marks, and the lengths of what it held at each one saved.
        keeps_marks: bool,
        marks: Vec<usize>,
    }

    impl Toy {
        fn logits(&self) -> Vec<f32> {
            let seq = &self.held;
            let last = *seq.last().unwrap();
            let favored = seq[..seq.len() - 1].iter().rposition(|&token| token == last)
                .map_or((last * 3 + 1) % self.vocabulary as u32, |at| seq[at + 1]);
            let mut hash = seq.iter().fold(0x9e37_79b9_7f4a_7c15u64, |hash, &token| (hash ^ u64::from(token)).wrapping_mul(0x100_0000_01b3));
            (0..self.vocabulary as u32).map(|token| {
                hash = hash.rotate_left(17).wrapping_mul(0x9e37_79b9_7f4a_7c15);
                (hash >> 40) as f32 / (1u64 << 24) as f32 + if token == favored { 2.0 } else { 0.0 }
            }).collect()
        }
    }

    impl Engines for Toy {
        fn forward(&mut self, tokens: &[u32]) -> Result<Vec<f32>, String> {
            self.held.extend_from_slice(tokens);
            self.verified_from = None;
            Ok(self.logits())
        }
        fn reset(&mut self) {
            self.held.clear();
        }
        fn counts(&self) -> (u64, u64, u64) {
            (0, 0, 0)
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
            Vec::new()
        }
        fn settle(&mut self) -> Result<(), String> {
            Ok(())
        }
        fn verify_rows(&self) -> usize {
            self.rows
        }
        fn draft(&mut self, anchor: u32, max: usize, draw: Option<Draw>) -> Result<Option<Proposal>, String> {
            self.draft_calls.push((anchor, max));
            self.draws.push(draw);
            self.proposals.pop_front().unwrap_or(Ok(None)).map(|tokens| tokens.map(|tokens| Proposal { tokens, probabilities: Vec::new() }))
        }
        fn verify(&mut self, tokens: &[u32]) -> Result<Vec<f32>, String> {
            assert!(tokens.len() <= self.rows);
            self.verified.push(tokens.to_vec());
            self.verified_from = Some(self.held.len());
            let mut rows = Vec::new();
            for &token in tokens {
                self.held.push(token);
                rows.extend(self.logits());
            }
            Ok(rows)
        }
        fn rewind(&mut self, keep: usize) -> Result<(), String> {
            self.rewinds.push(keep);
            let from = self.verified_from.take().ok_or("no verify to rewind")?;
            self.held.truncate(from + keep);
            Ok(())
        }
        fn mark(&mut self, back_to: Option<usize>) -> Result<bool, String> {
            if !self.keeps_marks {
                return Ok(false);
            }
            let Some(at) = back_to else {
                // (between passes: nothing of a verify pass is still to be taken back)
                assert!(self.verified_from.is_none());
                self.marks.push(self.held.len());
                return Ok(true);
            };
            // (the last MARKS taken are kept)
            let kept = &self.marks[self.marks.len().saturating_sub(MARKS)..];
            if !kept.contains(&at) || at > self.held.len() {
                return Ok(false);
            }
            self.held.truncate(at);
            self.marks.retain(|&mark| mark <= at);
            Ok(true)
        }
    }

    /// Decides: a long reply is marked every [`MARK_EVERY`] tokens of its sequence, between passes and with what the session
    /// holds, whatever the passes' widths; engines that keep no marks are asked and nothing is recorded.
    #[test]
    fn a_long_reply_is_marked_as_it_grows() {
        for rows in [1, 4] {
            let mut toy = Toy { vocabulary: 8, rows, keeps_marks: true, ..Toy::default() };
            let mut history = PROMPT.to_vec();
            let logits = toy.forward(&PROMPT).unwrap();
            let max_new = 3 * MARK_EVERY + 40;
            let done = decode(&mut toy, &mut history, logits, 8, &[], max_new, &Sampling::GREEDY, 1, &|| false, &mut |_| {}, None).unwrap();
            assert_eq!(done.marks, 3, "rows {rows}: {:?}", toy.marks);
            assert_eq!(done.marked, toy.marks[1..], "the last two");
            let mut last = PROMPT.len();
            for &at in &toy.marks {
                assert!(at >= last + MARK_EVERY && at < last + MARK_EVERY + rows, "rows {rows}: {:?}", toy.marks);
                last = at;
            }
            // (the first is no longer kept; back at the one before the last, the engines hold the sequence that far)
            assert!(!toy.mark(Some(toy.marks[0])).unwrap());
            let before = toy.marks[1];
            assert!(toy.mark(Some(before)).unwrap());
            assert_eq!(toy.held, history[..before]);
        }
        let (_, done) = run(4, &PROMPT, &[], 2 * MARK_EVERY + 40, &Sampling::GREEDY, 1);
        assert_eq!((done.marks, done.marked), (0, Vec::new()));
    }

    /// Decides: a helper conversation between two requests of another (a sub-agent's, with its own system prompt) gives up
    /// its own earlier turns, not the other conversation's latest, so that conversation resumes from its last turn. Within one
    /// conversation the oldest turn goes first, as before, and a root goes last.
    #[test]
    fn a_helper_conversation_reuses_its_own_slot_and_leaves_the_other_its_latest_turn() {
        let checkpoint = |slot: usize, tokens: &[u32], root: bool| Checkpoint { slot, tokens: tokens.to_vec(), root };
        // the main conversation: its root, then turns 1..3 (each extends the one before)
        let main = [1, 1, 1, 1];
        let mut held = vec![checkpoint(0, &main[..1], true), checkpoint(1, &[1, 1, 2], false), checkpoint(2, &[1, 1, 2, 3, 4], false),
                            checkpoint(3, &[1, 1, 2, 3, 4, 5, 6], false)];
        // a helper's first request (another system prompt): nothing of its own yet, so the main conversation's oldest turn goes
        let helper_first = [9, 9, 7];
        assert_eq!(evicted(&held, &helper_first), 1);
        held.remove(1);
        held.push(checkpoint(1, &helper_first, false));
        // its next requests give up its own previous turn, each time
        for (step, helper) in [vec![9, 9, 7, 8, 7], vec![9, 9, 7, 8, 7, 8, 7]].iter().enumerate() {
            let given_up = evicted(&held, helper);
            assert!(helper.starts_with(&held[given_up].tokens) && !held[given_up].root, "step {step}");
            let slot = held.remove(given_up).slot;
            held.push(checkpoint(slot, helper, false));
        }
        // the main conversation's latest turn is still there to come back to
        assert!(held.iter().any(|kept| kept.tokens == [1, 1, 2, 3, 4, 5, 6]));
        assert!(held.iter().any(|kept| kept.root));
        // one conversation alone: its oldest turn first (each later turn extends it), the root last
        let alone = vec![checkpoint(0, &[1], true), checkpoint(1, &[1, 2], false), checkpoint(2, &[1, 2, 3], false)];
        assert_eq!(evicted(&alone, &[1, 2, 3, 4]), 1);
        assert_eq!(evicted(&[checkpoint(0, &[1], true)], &[1, 2]), 0);
    }

    /// Decides: two clients with their own system prompts taking turns each keep their root, so a new conversation of either starts
    /// from it; a third system prompt makes the oldest root an ordinary checkpoint, and a root saved again demotes none.
    /// Decides: a system prompt that shares its beginning with one read before and ends otherwise is checkpointed at that
    /// beginning, a little before the place the two part; not one that is new, nor one that is the same to its end, nor one whose
    /// beginning the request already resumed from, nor a short beginning. And the stem a conversation starts from stays a root
    /// while each conversation's own root replaces the one before.
    #[test]
    fn a_system_prompt_with_another_end_is_checkpointed_at_its_stem_which_stays() {
        // (agreed, fed, root)
        assert_eq!(stem(5000, 0, 5400), Some(5000 - STEM_BACK), "the same for 5,000 tokens of 5,400");
        assert_eq!(stem(0, 0, 5400), None, "a new system prompt");
        assert_eq!(stem(5400, 0, 5400), None, "the same system prompt: its root is the checkpoint");
        assert_eq!(stem(7000, 0, 5400), None, "the same conversation further on");
        assert_eq!(stem(5010, 4984, 5400), None, "resumed from the stem already");
        assert_eq!(stem(1030, 0, 5400), None, "too short to be worth a checkpoint");
        assert_eq!(stem(3000, 1500, 5400), Some(3000 - STEM_BACK), "longer than what it resumed from by enough");
        let checkpoint = |slot: usize, tokens: &[u32], root: bool| Checkpoint { slot, tokens: tokens.to_vec(), root };
        // a stem, the first conversation's root and its turn; the second conversation starts from the stem
        let mut held = vec![checkpoint(0, &[1, 1], true), checkpoint(1, &[1, 1, 5], true), checkpoint(2, &[1, 1, 5, 9], false)];
        let at = refreshed(&mut held, 0);
        assert_eq!((at, held[at].slot), (2, 0));
        // its own root is saved: the first conversation's root is the one that stops being a root, the stem stays
        let own = [1u32, 1, 6];
        let demote = demoted(&held, &own);
        assert_eq!(demote.iter().map(|&index| held[index].slot).collect::<Vec<_>>(), [1]);
        // (a turn's checkpoint resumed from stays where it is)
        assert_eq!(refreshed(&mut held, 1), 1);
    }

    #[test]
    fn the_last_two_conversation_roots_stay_roots() {
        let checkpoint = |slot: usize, tokens: &[u32], root: bool| Checkpoint { slot, tokens: tokens.to_vec(), root };
        let (first, second, third) = ([1u32, 1], [2u32, 2], [3u32, 3]);
        // one root and a turn of its conversation: a second client's root demotes nothing
        let mut held = vec![checkpoint(0, &first, true), checkpoint(1, &[1, 1, 5], false)];
        assert!(demoted(&held, &second).is_empty());
        held.push(checkpoint(2, &second, true));
        // the first client's next conversation saves a turn with every slot taken: its own earlier turn goes, neither root
        held.push(checkpoint(3, &[2, 2, 6], false));
        let given_up = evicted(&held, &[1, 1, 7]);
        assert_eq!(held[given_up].tokens, [1, 1, 5]);
        // the first root saved again (a prompt that reached it from nothing) demotes none
        assert!(demoted(&held, &first).is_empty());
        // a third system prompt: the oldest root becomes an ordinary checkpoint
        assert_eq!(demoted(&held, &third), [0]);
    }

    /// Decides: a turn is checkpointed a few tokens before its generation prompt, where the next prompt still agrees when what
    /// follows the last message there splits that message's last tokens otherwise; never at or before what was resumed from.
    #[test]
    fn a_turn_is_checkpointed_a_few_tokens_before_its_generation_prompt() {
        let prompt: Vec<u32> = std::iter::repeat(1).take(100).chain([7, 8]).collect();
        assert_eq!(turn_at(&prompt, 0, 7), Some(100 - TURN_BACK));
        assert_eq!(turn_at(&prompt, 95, 7), Some(95), "at what was resumed from, not a token past it");
        assert_eq!(turn_at(&prompt, 0, 9), None, "no generation prompt");
        let far: Vec<u32> = [7].into_iter().chain(std::iter::repeat(1).take(TURN_REACH + 4)).collect();
        assert_eq!(turn_at(&far, 0, 7), None, "only within the last tokens");
    }

    /// Decides: where a prompt is split for its turn does not depend on where the request resumed: a short first message after a
    /// root has its turn at the root, whether the request read the root itself or resumed from it.
    #[test]
    fn a_turn_short_of_its_margin_is_where_the_request_resumed() {
        let prompt: Vec<u32> = std::iter::repeat_n(1, 5920).chain([3, 4, 5, 7, 8]).collect();
        assert_eq!(turn_at(&prompt, 5920, 7), Some(5920), "at the root, read or resumed from");
        assert_eq!(turn_at(&[1, 1, 1, 7, 8], 0, 7), None, "from nothing, short of the margin: no turn");
    }

    /// Decides: a conversation's root is found before the first single-token or multi-token user
    /// opening past [`ROOT_MINIMUM`] and past what was reused; leading system/developer headers
    /// sharing the same opening token or partial matches are skipped, and an empty marker disables it.
    #[test]
    fn root_checkpoint_matches_single_and_multi_token_user_openings() {
        const START: u32 = 200_022;
        const MESSAGE: u32 = 200_023;
        const EOT: u32 = 200_008;
        const SYSTEM: u32 = 15_651;
        const DEV: u32 = 54_018;
        const USER: u32 = 1_556;
        const INST: u32 = 3;

        // Multi-token Muse-Glimmer layout: leading system + developer blocks, then first user block.
        let mut muse = vec![200_000, START, SYSTEM, MESSAGE];
        muse.extend(std::iter::repeat_n(10u32, 900));
        muse.extend([EOT, START, DEV, MESSAGE]);
        // Partial `[START, USER]` without `MESSAGE` must not trigger a false match.
        muse.extend([START, USER, 99]);
        muse.extend(std::iter::repeat_n(11u32, 300));
        muse.push(EOT);
        let user_pos = muse.len();
        muse.extend([START, USER, MESSAGE, 42, EOT, START, 140_680]);
        let marker = [START, USER, MESSAGE];

        assert_eq!(root_at(&muse, 0, &marker), Some(user_pos));
        assert_eq!(root_at(&muse, user_pos - 1, &marker), Some(user_pos));
        assert_eq!(root_at(&muse, user_pos, &marker), None, "already resumed from root");
        assert_eq!(root_at(&muse, user_pos + 10, &marker), None, "resumed past root");
        assert_eq!(root_at(&muse, 0, &[]), None, "empty marker disables root checkpointing");

        // Short system prompt (< ROOT_MINIMUM) is not checkpointed as a root.
        let short: Vec<u32> = [START, SYSTEM, MESSAGE, 1, 2, EOT, START, USER, MESSAGE, 3].to_vec();
        assert_eq!(root_at(&short, 0, &marker), None);

        // Single-token NemoChonk / DeepSeek / Inkling layout: first `[INST]` past ROOT_MINIMUM.
        let mut nemo = vec![1u32, 17];
        nemo.extend(std::iter::repeat_n(20u32, ROOT_MINIMUM + 50));
        nemo.push(18);
        let inst_pos = nemo.len();
        nemo.extend([INST, 30, 4, INST, 31, 4]);
        assert_eq!(root_at(&nemo, 0, &[INST]), Some(inst_pos));
        assert_eq!(root_at(&nemo, inst_pos, &[INST]), None);
    }

    /// A cancel is seen before every pass, the first too: a prompt's next stretch (after a
    /// checkpoint) starts no pass for a client that has left.
    #[test]
    fn a_cancelled_feed_starts_no_further_pass() {
        let feed_until = |passes: usize| {
            let (mut toy, mut history) = (Toy { vocabulary: 8, rows: 1, ..Toy::default() }, Vec::new());
            let (run, mut reported) = (std::cell::Cell::new(0), Vec::new());
            let logits = feed(&mut toy, &mut history, 2, &[1, 2, 3, 4, 5], &|| run.get() >= passes, &mut |done| {
                run.set(run.get() + 1);
                reported.push(done);
            }).unwrap();
            assert_eq!(toy.held, history);
            (logits.is_some(), history, reported)
        };
        assert_eq!(feed_until(0), (false, vec![], vec![]));
        assert_eq!(feed_until(1), (false, vec![1, 2], vec![2]));
        assert_eq!(feed_until(3), (true, vec![1, 2, 3, 4, 5], vec![2, 4, 5]));
    }

    fn run(rows: usize, prompt: &[u32], end: &[u32], max_new: usize, sampling: &Sampling, seed: u64) -> (Vec<u32>, Decoded) {
        let mut toy = Toy { vocabulary: 8, rows, ..Toy::default() };
        let mut history = prompt.to_vec();
        let logits = toy.forward(prompt).unwrap();
        let mut out = Vec::new();
        let decoded = decode(&mut toy, &mut history, logits, 8, end, max_new, sampling, seed, &|| false, &mut |token| out.push(token), None).unwrap();
        // the engines hold what the session thinks they hold
        assert_eq!(toy.held, history);
        assert_eq!(history.len(), prompt.len() + decoded.emitted - usize::from(decoded.emitted == max_new), "{decoded:?}");
        (out, decoded)
    }

    const PROMPT: [u32; 9] = [1, 2, 3, 4, 5, 1, 2, 3, 6];

    /// Every token a constrained reply takes keeps it a JSON object's prefix (whole once it
    /// ends), with no drafts though the engines verify them.
    #[test]
    fn a_constrained_reply_holds_to_its_json_and_takes_no_drafts() {
        use std::sync::Arc;

        use crate::constraint::{Alternative, JsonMatcher, Schema, TokenBytes};
        let pieces = ["<e>", "{", "}", "x", " ", "\"", "a", ":"];
        let tokens = Arc::new(TokenBytes::new(pieces.iter().map(|piece| piece.as_bytes().to_vec()).collect(), vec![false; 8]));
        for seed in 1..20 {
            let mut constraint = Constraint::new(Arc::clone(&tokens), &[0], false, vec![Alternative::json(Schema::any_object())]);
            let mut toy = Toy { vocabulary: 8, rows: 3, ..Toy::default() };
            let mut history = PROMPT.to_vec();
            let logits = toy.forward(&PROMPT).unwrap();
            let mut out = Vec::new();
            let sampling = Sampling { temperature: 1.0, ..Sampling::recommended(false) };
            let done = decode(&mut toy, &mut history, logits, 8, &[0], 120, &sampling, seed, &|| false,
                              &mut |token| out.push(token), Some(&mut constraint)).unwrap();
            assert_eq!(done.drafted, 0);
            let text: String = out.iter().map(|&token| pieces[token as usize]).collect();
            let mut json = JsonMatcher::new(Arc::new(Schema::any_object()));
            assert!(json.feed_all(text.as_bytes()), "seed {seed}: {text}");
            assert!(done.emitted == 120 || json.complete(), "seed {seed}: {text}");
        }
    }

    /// A reply that only suppresses comes out of the same decode: no draft refused is kept, whichever way it was made, the tokens
    /// otherwise as without the suppression where it refuses nothing.
    #[test]
    fn a_suppressed_reply_keeps_its_drafts_and_never_holds_a_refused_token() {
        use std::sync::Arc;

        use crate::constraint::{TokenBytes, NOT_CP932_HAN};
        use crate::pyjson::Value;
        fn held(pieces: &[&str]) -> Constraint {
            let tokens = Arc::new(TokenBytes::new(pieces.iter().map(|piece| piece.as_bytes().to_vec()).collect(), vec![false; pieces.len()]));
            Constraint::suppressing(None, &Value::Str(NOT_CP932_HAN.into()), tokens).unwrap().unwrap()
        }
        let decoding = |rows: usize, constraint: Option<&mut Constraint>, sampling: &Sampling, seed: u64, proposals: Vec<Result<Option<Vec<u32>>, String>>| {
            let mut toy = Toy { vocabulary: 8, rows, proposals: proposals.into(), ..Toy::default() };
            let mut history = PROMPT.to_vec();
            let logits = toy.forward(&PROMPT).unwrap();
            let mut out = Vec::new();
            let done = decode(&mut toy, &mut history, logits, 8, &[], 200, sampling, seed, &|| false, &mut |token| out.push(token), constraint).unwrap();
            assert_eq!(toy.held, history);
            (out, done, toy)
        };
        let samplings = [Sampling::GREEDY, Sampling { temperature: 1.0, ..Sampling::GREEDY }, Sampling::recommended(true), Sampling::recommended(false)];
        // Refusing nothing: the very tokens of a reply without it, drafts and all.
        let clean = ["a", "b", "c", "d", "e", "f", "g", "h"];
        for sampling in &samplings {
            for rows in [1, 4] {
                let (plain, plain_done, _) = decoding(rows, None, sampling, 3, Vec::new());
                let (out, done, _) = decoding(rows, Some(&mut held(&clean)), sampling, 3, Vec::new());
                assert_eq!(out, plain, "{sampling:?} {rows}");
                assert_eq!(done, plain_done, "{sampling:?} {rows}");
            }
        }
        // 4 and 5 (the toy's best after 1, and after 4) are refused.
        let refusing = ["a", "b", "c", "d", "员", "约", "g", "h"];
        let mut drafted = 0;
        for sampling in &samplings {
            for seed in 0..8 {
                for rows in [1, 4] {
                    let (out, done, _) = decoding(rows, Some(&mut held(&refusing)), sampling, seed, Vec::new());
                    assert_eq!(out.len(), 200);
                    assert!(out.iter().all(|&token| token != 4 && token != 5), "{sampling:?} {seed} {rows}: {out:?}");
                    drafted += done.drafted;
                }
            }
        }
        assert!(drafted > 0, "the prompt's lookup still drafts");
        // An engine's proposal refused: not verified from there on.
        let (out, done, toy) = decoding(4, Some(&mut held(&refusing)), &Sampling::GREEDY, 1, vec![Ok(Some(vec![6, 4, 7]))]);
        assert!(!out.contains(&4));
        assert_eq!((done.engine_drafted, toy.verified[0].len()), (1, 2), "{:?}", toy.verified);
    }

    /// A reply held to a forced call takes drafts past the call's opening and while it reasons, with the tokens of one that takes
    /// none (greedy), and, free from its start, the very decode of a reply held to nothing, drafts, draws and all, sampled or not.
    #[test]
    fn a_forced_call_takes_drafts_past_its_opening() {
        use std::sync::Arc;

        use crate::constraint::{Alternative, TokenBytes};
        // 0 end, 1 "</think>", 2 "a", 3 "b", then letters
        let pieces = ["<e>", "</think>", "a", "b", "c", "d", "e", "f"];
        let tokens = Arc::new(TokenBytes::new(pieces.iter().map(|piece| piece.as_bytes().to_vec()).collect(), vec![false; 8]).with_think_close(Some(1)));
        let decoding = |rows: usize, constraint: Option<Constraint>, sampling: &Sampling, seed: u64| {
            let mut constraint = constraint;
            let mut toy = Toy { vocabulary: 8, rows, ..Toy::default() };
            let mut history = PROMPT.to_vec();
            let logits = toy.forward(&PROMPT).unwrap();
            let mut out = Vec::new();
            let done = decode(&mut toy, &mut history, logits, 8, &[0], 160, sampling, seed, &|| false, &mut |token| out.push(token),
                              constraint.as_mut()).unwrap();
            assert_eq!(toy.held, history);
            (out, done)
        };
        let samplings = [Sampling::GREEDY, Sampling { temperature: 1.0, ..Sampling::GREEDY }, Sampling::recommended(true), Sampling::recommended(false)];
        for thinking in [false, true] {
            let call = || Some(Constraint::new(Arc::clone(&tokens), &[0], thinking, vec![Alternative::prefix("ab", 0), Alternative::prefix("ac", 0)]));
            let (one, _) = decoding(1, call(), &Sampling::GREEDY, 1);
            let (out, done) = decoding(4, call(), &Sampling::GREEDY, 1);
            assert_eq!(out, one, "thinking {thinking}");
            assert!(done.drafted > 0, "thinking {thinking}: {done:?}");
            for sampling in &samplings {
                for seed in 0..6 {
                    let (out, _) = decoding(4, call(), sampling, seed);
                    let answer = if thinking { out.iter().position(|&token| token == 1).map_or(&[][..], |at| &out[at + 1..]) } else { &out[..] };
                    let text: String = answer.iter().map(|&token| pieces[token as usize]).collect();
                    assert!(text.starts_with("ab") || text.starts_with("ac") || text == "a" || text.is_empty(), "{sampling:?} {seed} thinking {thinking}: {text}");
                }
            }
        }
        for sampling in &samplings {
            for seed in 0..4 {
                let free = || Some(Constraint::new(Arc::clone(&tokens), &[0], false, vec![Alternative::Free]));
                assert_eq!(decoding(4, free(), sampling, seed), decoding(4, None, sampling, seed), "{sampling:?} {seed}");
            }
        }
    }

    /// Whether the engines are asked to draw their drafts: when the request samples plainly (a temperature, nothing cut,
    /// no penalty), at its temperature and with a seed of each round's own; never for a greedy reply or a cut one, whose
    /// drafts are point proposals.
    #[test]
    fn engines_are_asked_to_draw_only_for_a_plain_sample() {
        let draws = |sampling: &Sampling| {
            let mut toy = Toy { vocabulary: 8, rows: 4, ..Toy::default() };
            let mut history = PROMPT.to_vec();
            let logits = toy.forward(&PROMPT).unwrap();
            decode(&mut toy, &mut history, logits, 8, &[], 30, sampling, 5, &|| false, &mut |_| {}, None).unwrap();
            toy.draws
        };
        let plain = Sampling { temperature: 0.5, ..Sampling::GREEDY };
        let asked = draws(&plain);
        assert!(asked.len() > 5 && asked.iter().all(|draw| draw.is_some_and(|draw| draw.inverse_temperature == 2.0)), "{asked:?}");
        let seeds: std::collections::HashSet<u64> = asked.iter().map(|draw| draw.unwrap().seed).collect();
        assert_eq!(seeds.len(), asked.len(), "a seed for each round");
        assert_eq!(draws(&plain), asked, "the same seed asks the same");
        for other in [Sampling::GREEDY, Sampling { top_k: 3, ..plain.clone() }, Sampling { top_p: 0.9, ..plain.clone() },
                      Sampling { min_p: 0.05, ..plain.clone() }, Sampling { presence_penalty: 0.5, ..plain.clone() }] {
            let asked = draws(&other);
            assert!(!asked.is_empty() && asked.iter().all(Option::is_none), "{other:?}: {asked:?}");
        }
    }

    fn scripted(rows: usize, prompt: &[u32], end: &[u32], max_new: usize,
                proposals: Vec<Result<Option<Vec<u32>>, String>>) -> (Toy, Vec<u32>, Decoded) {
        let mut toy = Toy { vocabulary: 8, rows, proposals: proposals.into(), ..Toy::default() };
        let mut history = prompt.to_vec();
        let logits = toy.forward(prompt).unwrap();
        let mut out = Vec::new();
        let done = decode(&mut toy, &mut history, logits, 8, end, max_new, &Sampling::GREEDY, 1,
            &|| false, &mut |token| out.push(token), None).unwrap();
        assert_eq!(toy.held, history);
        assert_eq!(history.len(), prompt.len() + done.emitted - usize::from(done.emitted == max_new));
        (toy, out, done)
    }

    #[test]
    fn engine_drafts_use_existing_acceptance_rewind_and_both_width_limits() {
        let (plain, _) = run(1, &[1], &[], 8, &Sampling::GREEDY, 1);
        assert_eq!(plain, [4, 5, 0, 1, 4, 5, 0, 1]);
        let wrong = (plain[2] + 1) % 8;
        let proposals = vec![
            Ok(Some(vec![plain[1], wrong, 7, u32::MAX])), // Too wide: cap at rows-1.
            Ok(Some(plain[3..6].to_vec())),
            Ok(Some(vec![plain[7], 99, 99])), // Only one output remains.
        ];
        let (toy, out, done) = scripted(4, &[1], &[], 8, proposals);
        assert_eq!(out, plain);
        assert_eq!(toy.draft_calls, [(plain[0], 3), (plain[2], 3), (plain[6], 3)]);
        assert_eq!(toy.verified, [vec![plain[0], plain[1], wrong, 7], plain[2..6].to_vec(), plain[6..8].to_vec()]);
        assert_eq!(toy.rewinds, [2, 4, 1]); // Rejection, all accepted, final emitted token stays unfed.
        assert_eq!(done, Decoded { emitted: 8, fed: 10, passes: 3, drafted: 7, accepted: 4,
            engine_drafted: 7, engine_accepted: 4, ..Decoded::default() });
    }

    #[test]
    fn none_keeps_prompt_lookup_and_empty_explicitly_declines_it() {
        let (plain, _) = run(1, &PROMPT, &[], 80, &Sampling::GREEDY, 1);
        let (_, lookup_done) = run(4, &PROMPT, &[], 80, &Sampling::GREEDY, 1);
        assert!(lookup_done.drafted > 0 && lookup_done.accepted > 0);
        let (fallback, out, done) = scripted(4, &PROMPT, &[], 80, vec![Ok(None)]);
        assert_eq!(out, plain);
        assert_eq!(done, lookup_done);
        assert!(!fallback.verified.is_empty() && !fallback.draft_calls.is_empty());
        assert_eq!((done.engine_drafted, done.engine_accepted), (0, 0));
        // (eight tokens: the toy's reply repeats two tokens and its matches stay below a long one)
        let (plain, plain_done) = run(1, &PROMPT, &[], 8, &Sampling::GREEDY, 1);
        let (empty, out, done) = scripted(4, &PROMPT, &[], 8, vec![Ok(Some(Vec::new())); 8]);
        assert_eq!(out, plain);
        assert_eq!(done, plain_done);
        assert_eq!(empty.draft_calls.len(), 7);
        assert!(empty.verified.is_empty() && empty.rewinds.is_empty());
    }

    /// A long lookup match is followed: the toy's reply repeats itself, so a pass of eight rows would take each run in one pass
    /// where the engine's rows of four take two or more; nothing of what is decoded changes.
    #[test]
    fn long_lookup_matches_say_what_a_wider_pass_would_take() {
        // (a reply that copies seven tokens over and over: each run is eight tokens, two passes of four rows)
        let copied = [1, 2, 3, 4, 5, 6, 7, 1, 2, 3, 4, 5, 6, 7, 1];
        let (plain, _) = run(1, &copied, &[], 80, &Sampling::GREEDY, 1);
        let (out, done) = run(4, &copied, &[], 80, &Sampling::GREEDY, 1);
        assert_eq!(out, plain);
        let (matches, tokens, passes) = done.wide;
        // (the last run may end at max_new)
        assert!(matches > 1 && tokens > (matches - 1) * (WIDE_PROBE + 1) && tokens <= matches * (WIDE_PROBE + 1) && passes == 2 * matches,
                "{:?}", done.wide);
        // (a reply whose matches are short ones: each run a pass, as wide as now)
        let (out, done) = run(4, &PROMPT, &[], 80, &Sampling::GREEDY, 1);
        assert_eq!(out, run(1, &PROMPT, &[], 80, &Sampling::GREEDY, 1).0);
        assert!(done.wide.0 > 0 && done.wide.2 == done.wide.0, "{:?}", done.wide);
        assert_eq!(done.wide_runs.iter().sum::<usize>(), done.wide.0, "every match counted by its run: {:?}", done.wide_runs);
        assert_eq!(done.wide_runs.iter().enumerate().map(|(at, count)| (at + 1) * count).sum::<usize>(), done.wide.1, "{:?}", done.wide_runs);
        // (one row a pass has no lookup)
        assert_eq!(run(1, &copied, &[], 80, &Sampling::GREEDY, 1).1.wide, (0, 0, 0));
    }

    /// A lookup match of [`LONG_MATCH`] tokens is verified without asking the engine for a draft,
    /// whatever it would have said; shorter matches leave the draft to the engine.
    #[test]
    fn a_long_lookup_match_is_verified_without_asking_the_engine() {
        let (plain, _) = run(1, &PROMPT, &[], 80, &Sampling::GREEDY, 1);
        // (the toy repeats 3, 6: the match reaches 8 tokens with the eighth reply token)
        let (toy, out, done) = scripted(4, &PROMPT, &[], 80, vec![Ok(Some(Vec::new())); 80]);
        assert_eq!(out, plain);
        assert_eq!(toy.draft_calls.len(), 7);
        assert!(!toy.verified.is_empty() && done.drafted > 0 && done.accepted > 0);
        assert_eq!((done.engine_drafted, done.engine_accepted), (0, 0));
        // an engine that has drafts for every round is heard only while the matches are short
        let (toy, out, done) = scripted(4, &PROMPT, &[], 80, vec![Ok(Some(vec![3])); 80]);
        assert_eq!(out, plain);
        assert!(toy.draft_calls.len() < done.passes && done.engine_drafted >= 1 && done.drafted > done.engine_drafted);
    }

    #[test]
    fn an_engine_can_return_to_prompt_lookup_on_the_next_round() {
        let (plain, _) = run(1, &PROMPT, &[], 80, &Sampling::GREEDY, 1);
        let (toy, out, done) = scripted(4, &PROMPT, &[], 80, vec![Ok(Some(vec![plain[1]])), Ok(None)]);
        assert_eq!(out, plain);
        assert_eq!(toy.verified[0], plain[..2]);
        assert_eq!((done.engine_drafted, done.engine_accepted), (1, 1));
        assert!(done.drafted > done.engine_drafted && done.accepted > done.engine_accepted);
    }

    #[test]
    fn engine_drafts_stop_at_an_end_token_and_are_not_asked_without_verify_rows() {
        let (toy, out, done) = scripted(4, &[1], &[0], 8, vec![Ok(Some(vec![5, 0, 1]))]);
        assert_eq!(out, [4, 5]);
        assert_eq!(toy.rewinds, [2]);
        assert_eq!((done.engine_drafted, done.engine_accepted), (3, 1));
        let (plain, plain_done) = run(1, &PROMPT, &[], 20, &Sampling::GREEDY, 1);
        let (toy, out, done) = scripted(1, &PROMPT, &[], 20, vec![Err("must not ask".into())]);
        assert_eq!(out, plain);
        assert_eq!(done, plain_done);
        assert!(toy.draft_calls.is_empty() && toy.verified.is_empty());
        assert_eq!(toy.proposals.len(), 1);
    }

    #[test]
    fn engine_draft_failure_or_invalid_token_does_not_enter_verification() {
        for (proposal, expected) in [(Err("draft failed".into()), "draft failed"),
            (Ok(Some(vec![8])), "Straydog engine drafted a token out of range")] {
            let mut toy = Toy { vocabulary: 8, rows: 4, proposals: [proposal].into(), ..Toy::default() };
            let mut history = vec![1];
            let logits = toy.forward(&history).unwrap();
            let error = decode(&mut toy, &mut history, logits, 8, &[], 2, &Sampling::GREEDY, 1,
                &|| false, &mut |_| {}, None).unwrap_err();
            assert_eq!(error, expected);
            assert_eq!(toy.held, [1]);
            assert_eq!(history, [1]);
            assert!(toy.verified.is_empty() && toy.rewinds.is_empty());
        }
    }

    #[test]
    fn greedy_drafts_change_nothing_but_the_passes() {
        let greedy = Sampling { temperature: 0.0, ..Sampling::recommended(false) };
        let (plain, plain_done) = run(1, &PROMPT, &[], 300, &greedy, 1);
        assert_eq!((plain_done.drafted, plain_done.passes), (0, 299));
        for rows in [2, 3, 4] {
            let (drafted, done) = run(rows, &PROMPT, &[], 300, &greedy, 1);
            assert_eq!(drafted, plain, "{rows} rows");
            assert!(done.accepted > 0 && done.passes < plain_done.passes, "{rows} rows: {done:?}");
        }
    }

    #[test]
    fn an_end_token_or_the_limit_ends_a_reply_as_without_drafts() {
        let greedy = Sampling { temperature: 0.0, ..Sampling::recommended(false) };
        for end in [vec![5], vec![6], vec![0]] {
            for max_new in [1, 2, 7, 40] {
                let (plain, _) = run(1, &PROMPT, &end, max_new, &greedy, 3);
                let (drafted, _) = run(4, &PROMPT, &end, max_new, &greedy, 3);
                assert_eq!(drafted, plain, "end {end:?}, at most {max_new}");
            }
        }
    }

    #[test]
    fn sampled_drafts_keep_the_target_distribution() {
        let sampling = Sampling { temperature: 1.0, top_k: 0, top_p: 1.0, min_p: 0.0, presence_penalty: 0.0 };
        let trials = 6000;
        let mut counts = [[[0usize; 8]; 6]; 2];
        let mut accepted = 0;
        for (side, rows) in [1, 4].into_iter().enumerate() {
            for seed in 0..trials {
                let (out, done) = run(rows, &PROMPT, &[], 6, &sampling, seed as u64 * 7919 + 13);
                accepted += done.accepted;
                for (position, &token) in out.iter().enumerate() {
                    counts[side][position][token as usize] += 1;
                }
            }
        }
        // (the favored token's probability is about a half, so about every other draft is taken)
        assert!(accepted > trials / 10, "drafts were accepted ({accepted})");
        // every position's token frequencies agree within sampling noise
        for (position, (plain, drafted)) in counts[0].iter().zip(&counts[1]).enumerate() {
            for (token, (&a, &b)) in plain.iter().zip(drafted).enumerate() {
                let (a, b) = (a as f64 / trials as f64, b as f64 / trials as f64);
                assert!((a - b).abs() < 0.03, "position {position}, token {token}: {a:.3} vs {b:.3}");
            }
        }
    }

    /// Drafts in a reasoning held to a forced call, whose rows refuse the end and an id no token has, and whose `</think>` is the
    /// last draft a pass takes before the call's opening, which is chosen token by token: the tokens come as often as without drafts.
    #[test]
    fn sampled_drafts_in_a_held_reasoning_keep_the_target_distribution() {
        use std::sync::Arc;

        use crate::constraint::{Alternative, TokenBytes};
        // 0 end, 1 "</think>", 2 "b" (the call's opening), 7 no token
        let pieces = ["<e>", "</think>", "b", "c", "d", "e", "f", ""];
        let tokens = Arc::new(TokenBytes::new(pieces.iter().map(|piece| piece.as_bytes().to_vec()).collect(), vec![false; 8]).with_think_close(Some(1)));
        let sampling = Sampling { temperature: 1.0, top_k: 0, top_p: 1.0, min_p: 0.0, presence_penalty: 0.0 };
        let trials = 6000;
        let mut counts = [[[0usize; 8]; 6]; 2];
        let mut drafted = 0;
        for (side, rows) in [1, 4].into_iter().enumerate() {
            for seed in 0..trials {
                let mut held = Constraint::new(Arc::clone(&tokens), &[0], true, vec![Alternative::prefix("b", 0)]);
                let mut toy = Toy { vocabulary: 8, rows, ..Toy::default() };
                let mut history = PROMPT.to_vec();
                let logits = toy.forward(&PROMPT).unwrap();
                let mut out = Vec::new();
                let done = decode(&mut toy, &mut history, logits, 8, &[0], 6, &sampling, seed as u64 * 7919 + 13, &|| false,
                                  &mut |token| out.push(token), Some(&mut held)).unwrap();
                assert_eq!(toy.held, history);
                drafted += done.drafted;
                let close = out.iter().position(|&token| token == 1);
                assert!(!out.contains(&7), "{out:?}");
                if let Some(at) = close {
                    assert!(out.get(at + 1).is_none_or(|&token| token == 2), "the call's opening after the close: {out:?}");
                }
                for (position, &token) in out.iter().enumerate() {
                    counts[side][position][token as usize] += 1;
                }
            }
        }
        assert!(drafted > trials / 10, "drafts were taken ({drafted})");
        for (position, (plain, drafts)) in counts[0].iter().zip(&counts[1]).enumerate() {
            for (token, (&a, &b)) in plain.iter().zip(drafts).enumerate() {
                let (a, b) = (a as f64 / trials as f64, b as f64 / trials as f64);
                assert!((a - b).abs() < 0.03, "position {position}, token {token}: {a:.3} vs {b:.3}");
            }
        }
    }

    #[test]
    fn host_tier_caps_by_available_memory_without_shrinking_dedicated_hosts() {
        let gib = |n: u64| n << 30;
        let settings = Settings {
            host_memory_bytes: gib(125),
            row_cache_bytes: gib(1),
            host_expert_bytes: None,
            devices: vec![0, 1],
            vram_bytes: vec![gib(30), gib(30)],
            context: 262_144,
            batch: 0,
            split_mode: SplitMode::Experts,
            half_gemm: true,
            drafts: true,
            draft_max: 0,
            drafter: None,
            mmproj: None, lora: Vec::new(),
            parallel: ParallelMode::Single,
        };
        let by_total = ((gib(125) as f64 * HOST_SHARE) as u64) - (gib(1) + HOST_OTHER);
        // Dedicated 125 GiB host with ~122 GiB available: unchanged from HOST_SHARE.
        assert_eq!(host_tier_with_available(&settings, gib(240), gib(122)), by_total);
        // Desktop 125 GiB host with 30 GiB used by other apps (~95 GiB available): capped to keep HOST_KEEP_FREE.
        assert_eq!(host_tier_with_available(&settings, gib(240), gib(95)), gib(95) - HOST_KEEP_FREE - gib(1) - HOST_OTHER);
        // Unknown available memory (0): falls back to HOST_SHARE.
        assert_eq!(host_tier_with_available(&settings, gib(240), 0), by_total);
        // Explicit --host-experts always wins.
        let explicit = Settings { host_expert_bytes: Some(gib(90)), ..settings };
        assert_eq!(host_tier_with_available(&explicit, gib(240), gib(50)), gib(90));
    }

    #[test]
    fn feed_capturing_arms_capture_at_only_around_final_pass() {
        #[derive(Default)]
        struct CaptureToy {
            inner: Toy,
            armed: Option<usize>,
            forward_armed_states: Vec<Option<usize>>,
            capture_calls: Vec<Option<usize>>,
            fail_on_pass: Option<usize>,
            passes: usize,
        }

        impl Engines for CaptureToy {
            fn forward(&mut self, tokens: &[u32]) -> Result<Vec<f32>, String> {
                let pass = self.passes;
                self.passes += 1;
                self.forward_armed_states.push(self.armed);
                if self.fail_on_pass == Some(pass) {
                    return Err("injected forward failure".into());
                }
                self.inner.forward(tokens)
            }
            fn reset(&mut self) {
                self.inner.reset();
            }
            fn counts(&self) -> (u64, u64, u64) {
                (0, 0, 0)
            }
            fn contents(&self) -> Contents {
                (Vec::new(), Vec::new())
            }
            fn warm(&mut self, vram: &[(usize, usize)], host: &[(usize, usize)]) -> Result<(usize, usize, usize), String> {
                self.inner.warm(vram, host)
            }
            fn poll(&mut self) -> Result<usize, String> {
                Ok(0)
            }
            fn devices_per_expert(&self) -> usize {
                1
            }
            fn gpus(&self) -> Vec<&Backend> {
                Vec::new()
            }
            fn settle(&mut self) -> Result<(), String> {
                Ok(())
            }
            fn capture_at(&mut self, position: Option<usize>) -> bool {
                self.armed = position;
                self.capture_calls.push(position);
                true
            }
        }

        // 1. Multi-pass prefill (10 tokens, batch 4 -> 3 passes): only pass 2 sees Some(9).
        let mut toy = CaptureToy { inner: Toy { vocabulary: 8, ..Toy::default() }, ..Default::default() };
        let mut history = Vec::new();
        let tokens: Vec<u32> = (1..=10).map(|x| x % 8).collect();
        let out = feed_capturing(&mut toy, &mut history, 4, &tokens, Some(9), &|| false, &mut |_| {}).unwrap();
        assert!(out.is_some());
        assert_eq!(toy.forward_armed_states, vec![None, None, Some(9)]);
        assert_eq!(toy.capture_calls, vec![Some(9), None]);
        assert_eq!(toy.armed, None);

        // 2. Cancelled before final pass: capture_at is never armed.
        let mut toy = CaptureToy { inner: Toy { vocabulary: 8, ..Toy::default() }, ..Default::default() };
        let mut history = Vec::new();
        let seen = std::cell::Cell::new(0usize);
        let out = feed_capturing(&mut toy, &mut history, 4, &tokens, Some(9), &|| seen.get() >= 2, &mut |_| seen.set(seen.get() + 1)).unwrap();
        assert!(out.is_none());
        assert_eq!(toy.forward_armed_states, vec![None, None]);
        assert!(toy.capture_calls.is_empty());

        // 3. Failure during final pass still disarms capture_at(None).
        let mut toy = CaptureToy { inner: Toy { vocabulary: 8, ..Toy::default() }, fail_on_pass: Some(2), ..Default::default() };
        let mut history = Vec::new();
        assert!(feed_capturing(&mut toy, &mut history, 4, &tokens, Some(9), &|| false, &mut |_| {}).is_err());
        assert_eq!(toy.capture_calls, vec![Some(9), None]);
        assert_eq!(toy.armed, None);

        // 4. Mid-pass ROW_READ_REFUSED resets held sequence cleanly so the next request succeeds.
        let mut toy = CaptureToy { inner: Toy { vocabulary: 8, ..Toy::default() }, fail_on_pass: Some(1), ..Default::default() };
        let mut history = Vec::new();
        let err = feed_capturing(&mut toy, &mut history, 4, &tokens, None, &|| false, &mut |_| {}).unwrap_err();
        assert!(err.contains("injected forward failure"));
        assert!(history.is_empty());
        assert!(toy.inner.held.is_empty());
        toy.fail_on_pass = None;
        let recovered = feed_capturing(&mut toy, &mut history, 4, &tokens, None, &|| false, &mut |_| {}).unwrap();
        assert!(recovered.is_some());
        assert_eq!(history, tokens);
        assert_eq!(toy.inner.held, tokens);
    }

    #[test]
    fn decode_state_step_yields_match_monolithic_decode_and_never_leak_end_token() {
        for rows in [1, 4] {
            for (end, max_new) in [(&[0u32][..], 80usize), (&[][..], 45usize)] {
                let mut baseline_toy = Toy { vocabulary: 8, rows, keeps_marks: true, ..Toy::default() };
                let mut baseline_history = PROMPT.to_vec();
                let logits = baseline_toy.forward(&PROMPT).unwrap();
                let mut baseline_out = Vec::new();
                let baseline_done = decode(
                    &mut baseline_toy,
                    &mut baseline_history,
                    logits.clone(),
                    8,
                    end,
                    max_new,
                    &Sampling::GREEDY,
                    7,
                    &|| false,
                    &mut |token| baseline_out.push(token),
                    None,
                )
                .unwrap();

                // Step round-by-round (yielding after every single pass boundary).
                let mut stepped_toy = Toy { vocabulary: 8, rows, keeps_marks: true, ..Toy::default() };
                let mut stepped_history = PROMPT.to_vec();
                let stepped_logits = stepped_toy.forward(&PROMPT).unwrap();
                let mut state = DecodeState::new(
                    &stepped_toy,
                    &stepped_history,
                    &stepped_logits,
                    8,
                    end,
                    max_new,
                    &Sampling::GREEDY,
                    7,
                    None,
                )
                .unwrap();
                let mut stepped_out = Vec::new();
                let mut yields = 0usize;
                while state
                    .step_round(&mut stepped_toy, &mut stepped_history, &|| false, &mut |token| stepped_out.push(token), None)
                    .unwrap()
                {
                    yields += 1;
                    // At every yield boundary, no verify pass is left unrewound.
                    assert!(stepped_toy.verified_from.is_none());
                }
                let stepped_done = state.into_decoded();
                assert_eq!(stepped_out, baseline_out, "rows={rows} end={end:?}");
                assert_eq!(stepped_history, baseline_history, "rows={rows} end={end:?}");
                assert_eq!(stepped_toy.held, baseline_toy.held, "rows={rows} end={end:?}");
                assert_eq!(stepped_done.emitted, baseline_done.emitted);
                assert_eq!(stepped_done.passes, baseline_done.passes);
                assert_eq!(stepped_done.fed, baseline_done.fed);
                assert_eq!(stepped_done.drafted, baseline_done.drafted);
                assert_eq!(stepped_done.accepted, baseline_done.accepted);
                assert_eq!(stepped_done.marked, baseline_done.marked);
                for &e in end {
                    assert!(!stepped_out.contains(&e), "end token {e} must never be emitted");
                }
                if baseline_done.passes > 1 {
                    assert!(yields >= 1);
                }
            }
        }
    }

    #[test]
    fn decode_accum_merges_profile_and_draft_stats_across_yields() {
        let mut accum = DecodeAccum::default();
        accum.add_profile(vec![("attn", 0.2), ("moe", 0.5)]);
        accum.add_profile(vec![("attn", 0.3), ("head", 0.1)]);
        assert!((accum.decode_profile["attn"] - 0.5).abs() < 1e-12);
        assert!((accum.decode_profile["moe"] - 0.5).abs() < 1e-12);
        assert!((accum.decode_profile["head"] - 0.1).abs() < 1e-12);

        accum.add_draft_stats(Some((2, vec![1, 1], 4.0)));
        accum.add_draft_stats(Some((3, vec![0, 2, 1], 6.5)));
        assert_eq!(accum.draft_stats, Some((5, vec![1, 3, 1], 10.5)));
    }

    #[test]
    fn parallel_mode_parses_single_auto_and_fixed() {
        assert_eq!(ParallelMode::parse("1").unwrap(), ParallelMode::Single);
        assert_eq!(ParallelMode::parse("auto").unwrap(), ParallelMode::Auto);
        assert_eq!(ParallelMode::parse("AUTO").unwrap(), ParallelMode::Auto);
        assert_eq!(ParallelMode::parse("2").unwrap(), ParallelMode::Fixed(2));
        assert_eq!(ParallelMode::parse("4").unwrap(), ParallelMode::Fixed(4));
        assert!(ParallelMode::parse("0").is_err());
        assert!(ParallelMode::parse("99").is_err());
        assert!(ParallelMode::parse("bad").is_err());
    }

    #[test]
    fn multi_slot_timeslice_interleaves_two_tasks_and_isolates_slot_reset() {
        struct MultiSlotToy {
            slots: Vec<Toy>,
            active: usize,
            switches: usize,
            fail_slot: Option<usize>,
        }
        impl MultiSlotToy {
            fn new(n: usize) -> Self {
                Self {
                    slots: (0..n).map(|_| Toy { vocabulary: 8, rows: 4, keeps_marks: true, ..Toy::default() }).collect(),
                    active: 0,
                    switches: 0,
                    fail_slot: None,
                }
            }
        }
        impl Engines for MultiSlotToy {
            fn forward(&mut self, tokens: &[u32]) -> Result<Vec<f32>, String> {
                if self.fail_slot == Some(self.active) {
                    return Err("simulated slot fault".into());
                }
                self.slots[self.active].forward(tokens)
            }
            fn reset(&mut self) {
                for s in &mut self.slots {
                    s.reset();
                }
            }
            fn counts(&self) -> (u64, u64, u64) { (0, 0, 0) }
            fn contents(&self) -> Contents { (Vec::new(), Vec::new()) }
            fn warm(&mut self, _: &[(usize, usize)], _: &[(usize, usize)]) -> Result<(usize, usize, usize), String> { Ok((0, 0, 0)) }
            fn poll(&mut self) -> Result<usize, String> { Ok(0) }
            fn devices_per_expert(&self) -> usize { 1 }
            fn gpus(&self) -> Vec<&Backend> { Vec::new() }
            fn settle(&mut self) -> Result<(), String> { Ok(()) }
            fn verify_rows(&self) -> usize { self.slots[self.active].verify_rows() }
            fn verify(&mut self, tokens: &[u32]) -> Result<Vec<f32>, String> { self.slots[self.active].verify(tokens) }
            fn rewind(&mut self, keep: usize) -> Result<(), String> { self.slots[self.active].rewind(keep) }
            fn total_slots(&self) -> usize { self.slots.len() }
            fn slot_layout(&self) -> SlotLayout {
                if self.slots.len() > 1 { SlotLayout::PerSlotLent } else { SlotLayout::Single }
            }
            fn select_slot(&mut self, slot: usize) -> Result<(), String> {
                self.active = slot;
                Ok(())
            }
            fn reset_slot(&mut self, slot: usize) {
                self.slots[slot].reset();
            }
            fn note_slot_switch(&mut self) {
                self.switches += 1;
            }
        }

        // Compare two concurrent interleaved tasks against standalone baselines.
        let prompt_a = [1u32, 2, 3, 4, 1, 2];
        let prompt_b = [5u32, 6, 7, 1, 5, 6];
        let run_solo = |prompt: &[u32]| {
            let mut eng = MultiSlotToy::new(1);
            let mut hist = prompt.to_vec();
            let logits = eng.forward(prompt).unwrap();
            let mut out = Vec::new();
            let _ = decode(&mut eng, &mut hist, logits, 8, &[], 24, &Sampling::GREEDY, 42, &|| false, &mut |t| out.push(t), None).unwrap();
            assert_eq!(eng.switches, 0, "N=1 must perform zero slot switches");
            (out, hist)
        };
        let (expected_a, expected_hist_a) = run_solo(&prompt_a);
        let (expected_b, expected_hist_b) = run_solo(&prompt_b);

        let mut eng = MultiSlotToy::new(2);
        let (mut hist_a, mut hist_b) = (prompt_a.to_vec(), prompt_b.to_vec());
        eng.select_slot(0).unwrap();
        let logits_a = eng.forward(&prompt_a).unwrap();
        let mut state_a = DecodeState::new(&eng, &hist_a, &logits_a, 8, &[], 24, &Sampling::GREEDY, 42, None).unwrap();

        eng.select_slot(1).unwrap();
        eng.note_slot_switch();
        let logits_b = eng.forward(&prompt_b).unwrap();
        let mut state_b = DecodeState::new(&eng, &hist_b, &logits_b, 8, &[], 24, &Sampling::GREEDY, 42, None).unwrap();

        let (mut out_a, mut out_b) = (Vec::new(), Vec::new());
        let (mut done_a, mut done_b) = (false, false);
        while !done_a || !done_b {
            if !done_a {
                eng.select_slot(0).unwrap();
                eng.note_slot_switch();
                for _ in 0..2 {
                    if !state_a.step_round(&mut eng, &mut hist_a, &|| false, &mut |t| out_a.push(t), None).unwrap() {
                        done_a = true;
                        break;
                    }
                }
            }
            if !done_b {
                eng.select_slot(1).unwrap();
                eng.note_slot_switch();
                for _ in 0..2 {
                    if !state_b.step_round(&mut eng, &mut hist_b, &|| false, &mut |t| out_b.push(t), None).unwrap() {
                        done_b = true;
                        break;
                    }
                }
            }
        }
        assert_eq!(out_a, expected_a);
        assert_eq!(out_b, expected_b);
        assert_eq!(hist_a, expected_hist_a);
        assert_eq!(hist_b, expected_hist_b);
        assert!(eng.switches > 0);

        // Fault + reset_slot on slot 1 must keep slot 0's held sequence intact.
        let held_a_before = eng.slots[0].held.clone();
        eng.fail_slot = Some(1);
        eng.select_slot(1).unwrap();
        assert!(eng.forward(&[3, 4]).is_err());
        eng.reset_slot(1);
        assert_eq!(eng.slots[0].held, held_a_before, "slot 0 must remain untouched when slot 1 fails");
        assert!(eng.slots[1].held.is_empty(), "failing slot 1 must be reset");
    }

    #[test]
    fn slot_selection_prefers_free_over_weak_prefix_and_never_reallocates_active() {
        let t0 = Instant::now();
        let t1 = t0 + std::time::Duration::from_secs(1);
        let kept_conv = [1u32, 2, 3, 4, 5, 6, 7, 8];
        // Slot 0 is Kept, slot 1 is Free: a 1-token BOS match must pick Free slot 1 (P1-1).
        let slots = [(SlotStatus::Kept, &kept_conv[..], t0), (SlotStatus::Free, &[][..], t1)];
        assert_eq!(pick_slot_candidate(&slots, Some(0), &[1, 99, 100]), Some(1));
        // True continuation of slot 0 reuses slot 0.
        assert_eq!(pick_slot_candidate(&slots, Some(0), &[1, 2, 3, 4, 5, 6, 7, 8, 9]), Some(0));
        // Active slots are never returned even if their prefix matches (P0-2).
        let all_active = [(SlotStatus::Active, &kept_conv[..], t0), (SlotStatus::Active, &[][..], t1)];
        assert_eq!(pick_slot_candidate(&all_active, None, &[1, 2, 3, 4, 5, 6, 7, 8, 9]), None);
        // When no Free slot exists, evict unprotected LRU Kept slot rather than protected `last_kept_slot`.
        let kept_b = [20u32, 21, 22];
        let full_kept = [(SlotStatus::Kept, &kept_conv[..], t0), (SlotStatus::Kept, &kept_b[..], t1)];
        assert_eq!(pick_slot_candidate(&full_kept, Some(0), &[77, 78]), Some(1));
        assert_eq!(pick_slot_candidate(&full_kept, Some(1), &[77, 78]), Some(0));
    }

    #[test]
    fn image_and_text_tasks_do_not_leak_images_across_slots_in_either_order() {
        use std::sync::Arc;
        struct ImageSlotToy {
            active: usize,
            images: Vec<(usize, Arc<Vec<f32>>)>,
            saved: Vec<Vec<(usize, Arc<Vec<f32>>)>>,
            seen_per_slot: Vec<Vec<usize>>,
        }
        impl ImageSlotToy {
            fn new() -> Self {
                Self {
                    active: 0,
                    images: Vec::new(),
                    saved: vec![Vec::new(), Vec::new()],
                    seen_per_slot: vec![Vec::new(), Vec::new()],
                }
            }
            fn select_slot(&mut self, slot: usize) {
                if slot == self.active {
                    return;
                }
                std::mem::swap(&mut self.saved[self.active], &mut self.images);
                self.active = slot;
                std::mem::swap(&mut self.saved[self.active], &mut self.images);
            }
            fn set_images(&mut self, spans: Vec<(usize, Arc<Vec<f32>>)>) {
                self.images = spans;
            }
            fn reset(&mut self) {
                self.images.clear();
            }
            fn forward_record(&mut self) {
                self.seen_per_slot[self.active].push(self.images.len());
            }
        }

        let img_span = vec![(0usize, Arc::new(vec![1.0f32; 4]))];
        // Both arrival orders: (image first, text second) and (text first, image second) (P0-1).
        for image_first in [true, false] {
            let mut eng = ImageSlotToy::new();
            let (img_slot, txt_slot) = if image_first { (0, 1) } else { (1, 0) };
            for _ in 0..3 {
                // Switch slot FIRST, then set_images (the P0-1 fix order).
                eng.select_slot(img_slot);
                eng.set_images(img_span.clone());
                eng.forward_record();

                eng.select_slot(txt_slot);
                eng.set_images(Vec::new());
                eng.forward_record();
            }
            assert_eq!(eng.seen_per_slot[img_slot], vec![1, 1, 1]);
            assert_eq!(eng.seen_per_slot[txt_slot], vec![0, 0, 0]);
            eng.select_slot(img_slot);
            eng.reset();
            assert!(eng.images.is_empty(), "reset must clear active slot images");
        }
    }

    #[test]
    fn prefill_pass_boundary_preemption_interleaves_with_decode_and_isolates_metrics() {
        struct CountingMultiToy {
            active: usize,
            slots: Vec<Toy>,
            vram_hits: u64,
            switches: usize,
        }
        impl CountingMultiToy {
            fn new(n: usize) -> Self {
                Self {
                    active: 0,
                    slots: (0..n).map(|_| Toy { vocabulary: 8, rows: 1, ..Toy::default() }).collect(),
                    vram_hits: 0,
                    switches: 0,
                }
            }
        }
        impl Engines for CountingMultiToy {
            fn forward(&mut self, tokens: &[u32]) -> Result<Vec<f32>, String> {
                self.vram_hits += (tokens.len() as u64) * 10;
                self.slots[self.active].forward(tokens)
            }
            fn reset(&mut self) { self.slots[self.active].reset(); }
            fn counts(&self) -> (u64, u64, u64) { (self.vram_hits, 0, 0) }
            fn contents(&self) -> Contents { (Vec::new(), Vec::new()) }
            fn warm(&mut self, _: &[(usize, usize)], _: &[(usize, usize)]) -> Result<(usize, usize, usize), String> { Ok((0, 0, 0)) }
            fn poll(&mut self) -> Result<usize, String> { Ok(0) }
            fn devices_per_expert(&self) -> usize { 1 }
            fn gpus(&self) -> Vec<&Backend> { Vec::new() }
            fn settle(&mut self) -> Result<(), String> { Ok(()) }
            fn total_slots(&self) -> usize { self.slots.len() }
            fn slot_layout(&self) -> SlotLayout {
                if self.slots.len() > 1 { SlotLayout::PerSlotLent } else { SlotLayout::Single }
            }
            fn select_slot(&mut self, slot: usize) -> Result<(), String> {
                self.active = slot;
                Ok(())
            }
            fn reset_slot(&mut self, slot: usize) { self.slots[slot].reset(); }
            fn note_slot_switch(&mut self) { self.switches += 1; }
        }

        // Long 16-token prompt split across 4 prefill passes (batch = 4) interleaved with a 10-token decode task.
        let long_prompt: Vec<u32> = (0..16).map(|i| (i % 7) as u32 + 1).collect();
        let short_prompt: Vec<u32> = vec![5, 6, 7];

        // Baseline solo runs via SessionTask::step(Unlimited).
        let files: &'static Pinned = Box::leak(Box::new(Pinned::empty_for_tests()));
        let make_session = |slots: usize| {
            Session::new(Placed {
                engines: CountingMultiToy::new(slots),
                files,
                vocabulary: 8,
                layers: 1,
                experts: 1,
                context: 64,
                batch: 4,
                end: Vec::new(),
                turn_start: None,
                root_end: Vec::new(),
                card: Sampling::GREEDY,
                placement: Value::Null,
                state_bytes: 0,
                load_seconds: Vec::new(),
            })
        };
        let mut solo_long = make_session(1);
        let mut expected_long = Vec::new();
        solo_long.generate(&long_prompt, 8, &Sampling::GREEDY, 1, &|| false, &mut |_, _| {}, &mut |t| expected_long.push(t)).unwrap();
        let mut solo_short = make_session(1);
        let mut expected_short = Vec::new();
        solo_short.generate(&short_prompt, 10, &Sampling::GREEDY, 2, &|| false, &mut |_, _| {}, &mut |t| expected_short.push(t)).unwrap();

        // Interleaved run on 2 S1 slots using StepBudget::Slice { prefill_passes: 1, decode_tokens: 1 }.
        let mut sess = make_session(2);
        let slot_a = sess.acquire_slot(&long_prompt).unwrap().unwrap();
        let mut task_a = sess.start_task_on_slot(slot_a, &long_prompt, 8, &Sampling::GREEDY, 1, &mut |_, _| {}).unwrap();
        let slot_b = sess.acquire_slot(&short_prompt).unwrap().unwrap();
        let mut task_b = sess.start_task_on_slot(slot_b, &short_prompt, 10, &Sampling::GREEDY, 2, &mut |_, _| {}).unwrap();

        let (mut out_a, mut out_b) = (Vec::new(), Vec::new());
        let (mut done_a, mut done_b) = (false, false);
        let mut prefill_yields_a = 0usize;
        let mut b_tokens_during_a_prefill = 0usize;
        while !done_a || !done_b {
            if !done_a {
                let budget = if task_a.phase() == Some(StepPhase::Prefill) {
                    StepBudget::Slice { prefill_passes: 1, decode_tokens: 1 }
                } else {
                    StepBudget::Tokens(3)
                };
                match task_a.step(&mut sess, budget, &|| false, &mut |_, _| {}, &mut |t| out_a.push(t), None).unwrap() {
                    StepOutcome::Yield { phase: StepPhase::Prefill, .. } => prefill_yields_a += 1,
                    StepOutcome::Yield { .. } | StepOutcome::NeedPagedPreempt => {}
                    StepOutcome::Done => done_a = true,
                }
            }
            if !done_b {
                let before = out_b.len();
                let budget = if task_b.phase() == Some(StepPhase::Prefill) {
                    StepBudget::Slice { prefill_passes: 1, decode_tokens: 1 }
                } else {
                    StepBudget::Tokens(3)
                };
                match task_b.step(&mut sess, budget, &|| false, &mut |_, _| {}, &mut |t| out_b.push(t), None).unwrap() {
                    StepOutcome::Yield { .. } | StepOutcome::NeedPagedPreempt => {}
                    StepOutcome::Done => done_b = true,
                }
                if !done_a && task_a.phase() == Some(StepPhase::Prefill) {
                    b_tokens_during_a_prefill += out_b.len() - before;
                }
            }
        }
        assert_eq!(prefill_yields_a, 3, "16-token prompt at batch=4 must yield after passes 1, 2, and 3");
        assert!(b_tokens_during_a_prefill >= 4, "short task B must decode tokens between long task A's prefill passes");
        assert_eq!(out_a, expected_long, "preempted multi-pass prefill must produce bit-identical output");
        assert_eq!(out_b, expected_short, "interleaved decode task must produce bit-identical output");

        // Verify per-pass prefill_experts metric attribution is completely isolated (no leakage from task B).
        let metrics_a = task_a.take_metrics();
        let metrics_b = task_b.take_metrics();
        assert_eq!(metrics_a["prefill_experts"]["vram"].as_u64(), Some(160), "task A prefill read 16 tokens * 10 = 160");
        assert_eq!(metrics_b["prefill_experts"]["vram"].as_u64(), Some(30), "task B prefill read 3 tokens * 10 = 30");

        // P2-2: Slice { decode_tokens: 0 } must yield immediately when already in Decode stage instead of running unbounded.
        let mut sess_z = make_session(1);
        let mut task_z = sess_z.start_task_on_slot(0, &short_prompt, 10, &Sampling::GREEDY, 3, &mut |_, _| {}).unwrap();
        let mut out_z = Vec::new();
        let y1 = task_z.step(&mut sess_z, StepBudget::Slice { prefill_passes: 1, decode_tokens: 0 }, &|| false, &mut |_, _| {}, &mut |t| out_z.push(t), None).unwrap();
        assert_eq!(y1, StepOutcome::Yield { emitted_tokens: 0, phase: StepPhase::Prefill });
        let y2 = task_z.step(&mut sess_z, StepBudget::Slice { prefill_passes: 1, decode_tokens: 0 }, &|| false, &mut |_, _| {}, &mut |t| out_z.push(t), None).unwrap();
        assert_eq!(y2, StepOutcome::Yield { emitted_tokens: 0, phase: StepPhase::Decode });
        assert!(out_z.is_empty());
    }

    #[test]
    fn admission_counts_remaining_prefill_tokens_across_pass_boundary_yields() {
        struct AdmissionSpyToy {
            slots: Vec<Toy>,
            active: usize,
            last_expected_new: usize,
        }
        impl Engines for AdmissionSpyToy {
            fn forward(&mut self, tokens: &[u32]) -> Result<Vec<f32>, String> { self.slots[self.active].forward(tokens) }
            fn reset(&mut self) { self.slots[self.active].reset(); }
            fn counts(&self) -> (u64, u64, u64) { (0, 0, 0) }
            fn contents(&self) -> Contents { (Vec::new(), Vec::new()) }
            fn warm(&mut self, _: &[(usize, usize)], _: &[(usize, usize)]) -> Result<(usize, usize, usize), String> { Ok((0, 0, 0)) }
            fn poll(&mut self) -> Result<usize, String> { Ok(0) }
            fn devices_per_expert(&self) -> usize { 1 }
            fn gpus(&self) -> Vec<&Backend> { Vec::new() }
            fn settle(&mut self) -> Result<(), String> { Ok(()) }
            fn total_slots(&self) -> usize { self.slots.len() }
            fn slot_layout(&self) -> SlotLayout { SlotLayout::PerSlotLent }
            fn select_slot(&mut self, slot: usize) -> Result<(), String> { self.active = slot; Ok(()) }
            fn reset_slot(&mut self, slot: usize) { self.slots[slot].reset(); }
            fn admission_check(&mut self, _active: &[usize], _kept: &[usize], _protected: Option<usize>, expected_new: usize) -> AdmissionState {
                self.last_expected_new = expected_new;
                AdmissionState {
                    effective_parallel: if expected_new > 20 { 1 } else { 2 },
                    pressure: if expected_new > 20 { "vram_experts" } else { "none" },
                    evict_kept_slot: None,
                }
            }
        }
        let files: &'static Pinned = Box::leak(Box::new(Pinned::empty_for_tests()));
        let mut sess = Session::new(Placed {
            engines: AdmissionSpyToy {
                slots: vec![Toy { vocabulary: 8, rows: 1, ..Toy::default() }, Toy { vocabulary: 8, rows: 1, ..Toy::default() }],
                active: 0,
                last_expected_new: 0,
            },
            files,
            vocabulary: 8,
            layers: 1,
            experts: 1,
            context: 64,
            batch: 4,
            end: Vec::new(),
            turn_start: None,
            root_end: Vec::new(),
            card: Sampling::GREEDY,
            placement: Value::Null,
            state_bytes: 0,
            load_seconds: Vec::new(),
        });
        let prompt: Vec<u32> = (0..16).map(|i| (i % 7) as u32 + 1).collect();
        let slot = sess.acquire_slot(&prompt).unwrap().unwrap();
        let mut task = sess.start_task_on_slot(slot, &prompt, 4, &Sampling::GREEDY, 1, &mut |_, _| {}).unwrap();
        // After 1 pass (4 of 16 tokens fed), 12 prefill tokens are still pending on slot 0 (P1-1).
        let y = task.step(&mut sess, StepBudget::Slice { prefill_passes: 1, decode_tokens: 1 }, &|| false, &mut |_, _| {}, &mut |_| {}, None).unwrap();
        assert_eq!(y, StepOutcome::Yield { emitted_tokens: 0, phase: StepPhase::Prefill });
        let adm = sess.enforce_admission(10);
        assert_eq!(sess.engines.last_expected_new, 22, "10 incoming + 12 remaining prefill = 22");
        assert_eq!(adm.effective_parallel, 1);
        assert_eq!(adm.pressure, "vram_experts");
        // After releasing the slot, planned_tokens clears back to 0.
        sess.finish_slot(slot, false).unwrap();
        let adm_idle = sess.enforce_admission(10);
        assert_eq!(sess.engines.last_expected_new, 10);
        assert_eq!(adm_idle.effective_parallel, 2);
    }

    #[test]
    fn e2_batch_decode_matches_solo_with_non_contiguous_tree_and_isolates_failure() {
        struct BatchToy {
            slots: Vec<Toy>,
            active: usize,
            synced_count: usize,
            batch_calls: usize,
            last_commits: Vec<(usize, usize, usize, Vec<usize>)>,
            fail_next_batch: Option<String>,
        }
        impl BatchToy {
            fn logits_for(vocab: usize, tok: u32) -> Vec<f32> {
                let mut l = vec![-5.0f32; vocab];
                let next = ((tok + 1) % (vocab as u32 - 1)) + 1;
                l[next as usize] = 10.0;
                l
            }
        }
        impl Engines for BatchToy {
            fn forward(&mut self, tokens: &[u32]) -> Result<Vec<f32>, String> {
                self.slots[self.active].forward(tokens)?;
                let last = *tokens.last().unwrap_or(&1);
                Ok(Self::logits_for(self.slots[self.active].vocabulary, last))
            }
            fn reset(&mut self) { self.slots[self.active].reset(); }
            fn counts(&self) -> (u64, u64, u64) { (0, 0, 0) }
            fn contents(&self) -> Contents { (Vec::new(), Vec::new()) }
            fn warm(&mut self, _: &[(usize, usize)], _: &[(usize, usize)]) -> Result<(usize, usize, usize), String> { Ok((0, 0, 0)) }
            fn poll(&mut self) -> Result<usize, String> { Ok(0) }
            fn devices_per_expert(&self) -> usize { 1 }
            fn gpus(&self) -> Vec<&Backend> { Vec::new() }
            fn settle(&mut self) -> Result<(), String> { Ok(()) }
            fn verify_rows(&self) -> usize { 16 }
            fn total_slots(&self) -> usize { self.slots.len() }
            fn slot_layout(&self) -> SlotLayout { SlotLayout::IndependentFull }
            fn select_slot(&mut self, slot: usize) -> Result<(), String> { self.active = slot; Ok(()) }
            fn reset_slot(&mut self, slot: usize) { self.slots[slot].reset(); }
            fn supports_batch_decode(&self) -> bool { true }
            fn batch_max_total_rows(&self) -> usize { 16 }
            fn draft_tree(&mut self, anchor: u32, max_nodes: usize, _max_depth: usize, _sampling: &Sampling) -> Result<Option<DraftTree>, String> {
                if max_nodes < 3 {
                    return Ok(None);
                }
                // Branching tree where node 1 is WRONG and node 2 is RIGHT -> tests non-contiguous path [0, 2]!
                let vocab = self.slots[self.active].vocabulary as u32;
                let right = ((anchor + 1) % (vocab - 1)) + 1;
                let wrong = ((right + 1) % (vocab - 1)) + 1;
                let tokens = vec![anchor, wrong, right];
                let parents = vec![-1, 0, 0];
                let depths = vec![0, 1, 1];
                let mut ancestors = vec![0u8; 3 * 16];
                // Real node-index ancestor format (`ancestors[r * 16 + d] = node index at depth d`, P0-1).
                ancestors[0] = 0;
                ancestors[16] = 0; ancestors[17] = 1;
                ancestors[32] = 0; ancestors[33] = 2;
                let children = vec![vec![1, 2], vec![], vec![]];
                Ok(Some(DraftTree { tokens, parents, depths, ancestors, children }))
            }
            fn verify_tree_into(&mut self, tree: &DraftTree, into: &mut Vec<f32>) -> Result<(), String> {
                into.clear();
                let vocab = self.slots[self.active].vocabulary;
                for &tok in &tree.tokens {
                    into.extend_from_slice(&Self::logits_for(vocab, tok));
                }
                self.slots[self.active].held.extend_from_slice(&tree.tokens);
                Ok(())
            }
            fn rewind_tree(&mut self, path: &[usize]) -> Result<(), String> {
                let len = self.slots[self.active].held.len();
                let base = len.saturating_sub(3);
                let toks: Vec<u32> = path.iter().map(|&idx| self.slots[self.active].held[base + idx]).collect();
                self.slots[self.active].held.truncate(base);
                self.slots[self.active].held.extend_from_slice(&toks);
                Ok(())
            }
            fn forward_batch(&mut self, inputs: &[BatchForwardSlot<'_>]) -> Result<Vec<BatchForwardOutput>, String> {
                self.batch_calls += 1;
                if let Some(err) = self.fail_next_batch.take() {
                    return Err(err);
                }
                let mut out = Vec::with_capacity(inputs.len());
                let mut row_off = 0usize;
                for inp in inputs {
                    let vocab = self.slots[inp.slot].vocabulary;
                    let pos0 = self.slots[inp.slot].held.len();
                    let rows = inp.tokens.len();
                    let read = match inp.top_k {
                        Some((k, temp)) => {
                            let mut top_rows = Vec::with_capacity(rows);
                            for &tok in inp.tokens {
                                let logits = Self::logits_for(vocab, tok);
                                let mut pairs: Vec<(f32, u32)> = logits.into_iter().enumerate().map(|(i, v)| (v, i as u32)).collect();
                                pairs.sort_by(|a, b| b.0.total_cmp(&a.0));
                                pairs.truncate(k);
                                top_rows.push(pairs);
                            }
                            let totals = temp.map(|_| vec![1.0f64; rows]);
                            BatchReadPayload::TopK { rows: top_rows, totals }
                        }
                        None => {
                            let mut full = Vec::with_capacity(rows * vocab);
                            for &tok in inp.tokens {
                                full.extend_from_slice(&Self::logits_for(vocab, tok));
                            }
                            BatchReadPayload::FullLogits(full)
                        }
                    };
                    out.push(BatchForwardOutput { slot: inp.slot, row_off, rows, pos0, read });
                    row_off += rows;
                }
                Ok(out)
            }
            fn commit_batch_slot(&mut self, slot: usize, row_off: usize, rows_fed: usize, pos0: usize, path: &[usize], accepted: &[u32]) -> Result<(), String> {
                assert_eq!(self.slots[slot].held.len(), pos0);
                self.slots[slot].held.extend_from_slice(accepted);
                self.last_commits.push((slot, row_off, rows_fed, path.to_vec()));
                Ok(())
            }
            fn sync_batch_slot(&mut self) { self.synced_count += 1; }
        }

        let files: &'static Pinned = Box::leak(Box::new(Pinned::empty_for_tests()));
        let make_sess = || Session::new(Placed {
            engines: BatchToy {
                slots: vec![
                    Toy { vocabulary: 12, rows: 16, ..Toy::default() },
                    Toy { vocabulary: 12, rows: 16, ..Toy::default() },
                    Toy { vocabulary: 12, rows: 16, ..Toy::default() },
                ],
                active: 0,
                synced_count: 0,
                batch_calls: 0,
                last_commits: Vec::new(),
                fail_next_batch: None,
            },
            files,
            vocabulary: 12,
            layers: 1,
            experts: 1,
            context: 64,
            batch: 8,
            end: Vec::new(),
            turn_start: None,
            root_end: Vec::new(),
            card: Sampling::GREEDY,
            placement: Value::Null,
            state_bytes: 0,
            load_seconds: Vec::new(),
        });

        let mut sess = make_sess();
        // Keep slot 2 as an uninvolved Kept slot to verify failure isolation.
        let kept_prompt = vec![9, 10];
        let mut kept_task = sess.start_task_on_slot(2, &kept_prompt, 2, &Sampling::GREEDY, 7, &mut |_, _| {}).unwrap();
        let _ = kept_task.step(&mut sess, StepBudget::Unlimited, &|| false, &mut |_, _| {}, &mut |_| {}, None).unwrap();
        sess.finish_slot(2, true).unwrap();
        let kept_hist_before = sess.held_slot(2).to_vec();

        let p0 = vec![1, 2];
        let p1 = vec![4, 5];
        let mut t0 = sess.start_task_on_slot(0, &p0, 8, &Sampling::GREEDY, 1, &mut |_, _| {}).unwrap();
        let mut t1 = sess.start_task_on_slot(1, &p1, 8, &Sampling::GREEDY, 2, &mut |_, _| {}).unwrap();
        // Prefill both slots to enter Decode stage.
        let mut o0 = Vec::new();
        let mut o1 = Vec::new();
        assert_eq!(t0.step(&mut sess, StepBudget::Slice { prefill_passes: 1, decode_tokens: 0 }, &|| false, &mut |_, _| {}, &mut |t| o0.push(t), None).unwrap(), StepOutcome::Yield { emitted_tokens: 0, phase: StepPhase::Prefill });
        assert_eq!(t1.step(&mut sess, StepBudget::Slice { prefill_passes: 1, decode_tokens: 0 }, &|| false, &mut |_, _| {}, &mut |t| o1.push(t), None).unwrap(), StepOutcome::Yield { emitted_tokens: 0, phase: StepPhase::Prefill });

        // Run E2 batched decode rounds until both finish.
        for _ in 0..10 {
            if t0.phase().is_none() && t1.phase().is_none() { break; }
            let mut entries = [
                BatchDecodeEntry { task: &mut t0, cancelled: &|| false, emit: &mut |t| o0.push(t), constraint: None },
                BatchDecodeEntry { task: &mut t1, cancelled: &|| false, emit: &mut |t| o1.push(t), constraint: None },
            ];
            let outcomes = sess.step_batch_decode_round(&mut entries).unwrap();
            assert!(!outcomes.iter().any(|o| matches!(o, BatchTaskOutcome::Failed(_))), "unexpected failure: {outcomes:?}");
        }
        assert!(sess.engines.batch_calls >= 2, "must execute batched forward passes: batch_calls={}, t0={:?}, t1={:?}, o0={:?}, o1={:?}", sess.engines.batch_calls, t0.phase(), t1.phase(), o0, o1);
        assert!(sess.engines.synced_count >= 2, "must sync 3-layer active_slot every round");
        // Verify non-contiguous path [0, 2] was committed on BOTH slot 0 (row_off=0) and slot 1 (row_off=3)!
        assert!(sess.engines.last_commits.iter().any(|(s, off, _, path)| *s == 0 && *off == 0 && path == &[0, 2]));
        assert!(sess.engines.last_commits.iter().any(|(s, off, _, path)| *s == 1 && *off == 3 && path == &[0, 2]));
        // Compare E2 batched output directly against exact solo execution on both prompts!
        let mut solo_sess = make_sess();
        let mut solo_o0 = Vec::new();
        let mut solo_o1 = Vec::new();
        let mut st0 = solo_sess.start_task_on_slot(0, &p0, 8, &Sampling::GREEDY, 1, &mut |_, _| {}).unwrap();
        let _ = st0.step(&mut solo_sess, StepBudget::Unlimited, &|| false, &mut |_, _| {}, &mut |t| solo_o0.push(t), None).unwrap();
        let mut st1 = solo_sess.start_task_on_slot(1, &p1, 8, &Sampling::GREEDY, 2, &mut |_, _| {}).unwrap();
        let _ = st1.step(&mut solo_sess, StepBudget::Unlimited, &|| false, &mut |_, _| {}, &mut |t| solo_o1.push(t), None).unwrap();
        assert_eq!(o0, solo_o0, "slot 0 E2 batched output must match solo output bit-for-bit");
        assert_eq!(o1, solo_o1, "slot 1 E2 batched output must match solo output bit-for-bit");
        assert_eq!(sess.held_slot(2), kept_hist_before.as_slice(), "uninvolved Kept slot 2 must remain intact");

        // Now verify forward_batch failure resets ONLY participating slots 0 & 1, leaving Kept slot 2 intact!
        let mut t0b = sess.start_task_on_slot(0, &p0, 4, &Sampling::GREEDY, 1, &mut |_, _| {}).unwrap();
        let mut t1b = sess.start_task_on_slot(1, &p1, 4, &Sampling::GREEDY, 2, &mut |_, _| {}).unwrap();
        let _ = t0b.step(&mut sess, StepBudget::Slice { prefill_passes: 1, decode_tokens: 0 }, &|| false, &mut |_, _| {}, &mut |_| {}, None).unwrap();
        let _ = t1b.step(&mut sess, StepBudget::Slice { prefill_passes: 1, decode_tokens: 0 }, &|| false, &mut |_, _| {}, &mut |_| {}, None).unwrap();
        sess.engines.fail_next_batch = Some(format!("simulated {}", PART_LINK_VOID_SUFFIX));
        let mut entries = [
            BatchDecodeEntry { task: &mut t0b, cancelled: &|| false, emit: &mut |_| {}, constraint: None },
            BatchDecodeEntry { task: &mut t1b, cancelled: &|| false, emit: &mut |_| {}, constraint: None },
        ];
        let outcomes = sess.step_batch_decode_round(&mut entries).unwrap();
        assert!(matches!(&outcomes[0], BatchTaskOutcome::Failed(m) if m.ends_with(PART_LINK_VOID_SUFFIX)));
        assert!(matches!(&outcomes[1], BatchTaskOutcome::Failed(m) if m.ends_with(PART_LINK_VOID_SUFFIX)));
        assert_eq!(sess.held_slot(2), kept_hist_before.as_slice(), "Kept slot 2 must survive batch failure");
    }

    #[test]
    fn e2_linear_draft_tree_ancestors_use_node_indices() {
        // P0-1 regression: `ancestors[r * 16 + d]` must hold the node index `d` at depth `d`,
        // NOT a boolean 1-mask (which caused anchor row 0 to read draft row 1's KV).
        let tree = linear_draft_tree(10, &[20, 30, 40]);
        assert_eq!(tree.tokens, vec![10, 20, 30, 40]);
        assert_eq!(tree.parents, vec![-1, 0, 1, 2]);
        assert_eq!(tree.depths, vec![0, 1, 2, 3]);
        assert_eq!(tree.children, vec![vec![1], vec![2], vec![3], vec![]]);
        assert_eq!(&tree.ancestors[0..4], &[0, 0, 0, 0]);
        assert_eq!(&tree.ancestors[16..20], &[0, 1, 0, 0]);
        assert_eq!(&tree.ancestors[32..36], &[0, 1, 2, 0]);
        assert_eq!(&tree.ancestors[48..52], &[0, 1, 2, 3]);
    }

    #[test]
    fn e2_staggered_finish_plain_no_draft_and_per_slot_verify_isolation() {
        struct PlainAndIsolateToy {
            slots: Vec<Toy>,
            active: usize,
            verify_rows_val: usize,
            max_total_rows: usize,
            fail_read_slice_at: Option<usize>,
            batch_calls: usize,
        }
        impl PlainAndIsolateToy {
            fn logits_for(vocab: usize, tok: u32) -> Vec<f32> {
                let mut v = vec![-5.0f32; vocab];
                let next = ((tok as usize) % (vocab - 1)) + 1;
                v[next] = 10.0;
                v
            }
        }
        impl Engines for PlainAndIsolateToy {
            fn forward(&mut self, tokens: &[u32]) -> Result<Vec<f32>, String> {
                self.slots[self.active].held.extend_from_slice(tokens);
                let last = *tokens.last().unwrap_or(&0);
                Ok(Self::logits_for(self.slots[self.active].vocabulary, last))
            }
            fn reset(&mut self) { self.slots[self.active].reset(); }
            fn counts(&self) -> (u64, u64, u64) { (0, 0, 0) }
            fn contents(&self) -> Contents { (Vec::new(), Vec::new()) }
            fn warm(&mut self, _: &[(usize, usize)], _: &[(usize, usize)]) -> Result<(usize, usize, usize), String> { Ok((0, 0, 0)) }
            fn poll(&mut self) -> Result<usize, String> { Ok(0) }
            fn devices_per_expert(&self) -> usize { 1 }
            fn gpus(&self) -> Vec<&Backend> { Vec::new() }
            fn settle(&mut self) -> Result<(), String> { Ok(()) }
            fn verify_rows(&self) -> usize { self.verify_rows_val }
            fn total_slots(&self) -> usize { self.slots.len() }
            fn slot_layout(&self) -> SlotLayout { SlotLayout::IndependentFull }
            fn select_slot(&mut self, slot: usize) -> Result<(), String> { self.active = slot; Ok(()) }
            fn reset_slot(&mut self, slot: usize) { self.slots[slot].reset(); }
            fn supports_batch_decode(&self) -> bool { true }
            fn batch_max_total_rows(&self) -> usize { self.max_total_rows }
            fn forward_batch(&mut self, inputs: &[BatchForwardSlot<'_>]) -> Result<Vec<BatchForwardOutput>, String> {
                self.batch_calls += 1;
                let total: usize = inputs.iter().map(|i| i.tokens.len()).sum();
                assert!(total <= self.max_total_rows, "total rows {total} exceeds cap {}", self.max_total_rows);
                let mut out = Vec::with_capacity(inputs.len());
                let mut row_off = 0usize;
                for inp in inputs {
                    let vocab = self.slots[inp.slot].vocabulary;
                    let pos0 = self.slots[inp.slot].held.len();
                    let rows = inp.tokens.len();
                    let read = if self.fail_read_slice_at == Some(row_off) {
                        // Force fallback to `read_batch_logits_slice` (returns NaN top-k).
                        BatchReadPayload::TopK { rows: vec![vec![(f32::NAN, 0)]; rows], totals: None }
                    } else {
                        let mut full = Vec::with_capacity(rows * vocab);
                        for &tok in inp.tokens {
                            full.extend_from_slice(&Self::logits_for(vocab, tok));
                        }
                        BatchReadPayload::FullLogits(full)
                    };
                    out.push(BatchForwardOutput { slot: inp.slot, row_off, rows, pos0, read });
                    row_off += rows;
                }
                Ok(out)
            }
            fn read_batch_logits_slice(&mut self, row_off: usize, _rows: usize) -> Result<Vec<f32>, String> {
                if self.fail_read_slice_at == Some(row_off) {
                    return Err("Straydog's constraint left no token to choose".into());
                }
                Err("unexpected read_batch_logits_slice".into())
            }
            fn commit_batch_slot(&mut self, slot: usize, _row_off: usize, _rows_fed: usize, pos0: usize, _path: &[usize], accepted: &[u32]) -> Result<(), String> {
                assert_eq!(self.slots[slot].held.len(), pos0);
                self.slots[slot].held.extend_from_slice(accepted);
                Ok(())
            }
        }

        let files: &'static Pinned = Box::leak(Box::new(Pinned::empty_for_tests()));
        let make = |fail_slice: Option<usize>| Session::new(Placed {
            engines: PlainAndIsolateToy {
                slots: vec![
                    Toy { vocabulary: 12, rows: 1, ..Toy::default() },
                    Toy { vocabulary: 12, rows: 1, ..Toy::default() },
                    Toy { vocabulary: 12, rows: 1, ..Toy::default() },
                ],
                active: 0,
                verify_rows_val: 1, // Plain / no-DFlash config (P0-2)
                max_total_rows: 16,
                fail_read_slice_at: fail_slice,
                batch_calls: 0,
            },
            files,
            vocabulary: 12,
            layers: 1,
            experts: 1,
            context: 64,
            batch: 8,
            end: Vec::new(),
            turn_start: None,
            root_end: Vec::new(),
            card: Sampling::GREEDY,
            placement: Value::Null,
            state_bytes: 0,
            load_seconds: Vec::new(),
        });

        // 1. P0-2 + P0-3: Plain decode (`verify_rows == 1`) + staggered `max_new` (slot 0 = 3, slot 1 = 6).
        // When slot 0 finishes in Step 1, slot 1 transitions from E2 -> E1 with ZERO duplicate tokens!
        let mut sess = make(None);
        let mut t0 = sess.start_task_on_slot(0, &[1, 2], 3, &Sampling::GREEDY, 1, &mut |_, _| {}).unwrap();
        let mut t1 = sess.start_task_on_slot(1, &[4, 5], 6, &Sampling::GREEDY, 2, &mut |_, _| {}).unwrap();
        let mut o0 = Vec::new();
        let mut o1 = Vec::new();
        let _ = t0.step(&mut sess, StepBudget::Slice { prefill_passes: 1, decode_tokens: 0 }, &|| false, &mut |_, _| {}, &mut |t| o0.push(t), None).unwrap();
        let _ = t1.step(&mut sess, StepBudget::Slice { prefill_passes: 1, decode_tokens: 0 }, &|| false, &mut |_, _| {}, &mut |t| o1.push(t), None).unwrap();
        // Run E2 until slot 0 finishes (leaving slot 1 alone in `live.len() == 1` with `next_emitted == true`).
        for _ in 0..5 {
            if t0.phase().is_none() || t1.phase().is_none() { break; }
            let mut entries = [
                BatchDecodeEntry { task: &mut t0, cancelled: &|| false, emit: &mut |t| o0.push(t), constraint: None },
                BatchDecodeEntry { task: &mut t1, cancelled: &|| false, emit: &mut |t| o1.push(t), constraint: None },
            ];
            let outcomes = sess.step_batch_decode_round(&mut entries).unwrap();
            assert!(!outcomes.iter().any(|o| matches!(o, BatchTaskOutcome::Failed(_))));
        }
        assert!(t0.phase().is_none(), "slot 0 should finish at max_new=3");
        assert_eq!(t1.phase(), Some(StepPhase::Decode), "slot 1 should remain live for E1 finish");
        assert!(sess.engines.batch_calls >= 2, "plain no-DFlash must batch cleanly (P0-2)");
        // Finish slot 1 via E1 `step()`: must NOT duplicate the token emitted in E2 Step 1!
        let _ = t1.step(&mut sess, StepBudget::Unlimited, &|| false, &mut |_, _| {}, &mut |t| o1.push(t), None).unwrap();
        assert_eq!(o0, vec![3, 4, 5], "slot 0 exact sequence");
        assert_eq!(o1, vec![6, 7, 8, 9, 10, 11], "slot 1 exact sequence with zero duplicate tokens across E2->E1 (P0-3)");

        // 2. P1-1: Verify-phase error on slot 0 (row_off=0) must isolate to slot 0 and NEVER abort slot 1!
        let mut sess2 = make(Some(0));
        let mut a0 = sess2.start_task_on_slot(0, &[1, 2], 4, &Sampling::GREEDY, 1, &mut |_, _| {}).unwrap();
        let mut a1 = sess2.start_task_on_slot(1, &[4, 5], 4, &Sampling::GREEDY, 2, &mut |_, _| {}).unwrap();
        let mut ao0 = Vec::new();
        let mut ao1 = Vec::new();
        let _ = a0.step(&mut sess2, StepBudget::Slice { prefill_passes: 1, decode_tokens: 0 }, &|| false, &mut |_, _| {}, &mut |t| ao0.push(t), None).unwrap();
        let _ = a1.step(&mut sess2, StepBudget::Slice { prefill_passes: 1, decode_tokens: 0 }, &|| false, &mut |_, _| {}, &mut |t| ao1.push(t), None).unwrap();
        let mut entries = [
            BatchDecodeEntry { task: &mut a0, cancelled: &|| false, emit: &mut |t| ao0.push(t), constraint: None },
            BatchDecodeEntry { task: &mut a1, cancelled: &|| false, emit: &mut |t| ao1.push(t), constraint: None },
        ];
        let outcomes = sess2.step_batch_decode_round(&mut entries).unwrap();
        assert!(matches!(&outcomes[0], BatchTaskOutcome::Failed(m) if m.contains("constraint left no token")));
        assert!(matches!(&outcomes[1], BatchTaskOutcome::Continue), "slot 1 must NOT be aborted by slot 0 verify error (P1-1)");
        // Slot 1 completes cleanly via E1 with exact expected tokens!
        let _ = a1.step(&mut sess2, StepBudget::Unlimited, &|| false, &mut |_, _| {}, &mut |t| ao1.push(t), None).unwrap();
        assert_eq!(ao1, vec![6, 7, 8, 9], "slot 1 must finish cleanly after peer failure");
    }

    #[test]
    fn e2_batch_linear_drafter_capacity_fallback_and_slot_mark_isolation() {
        struct LinearBatchToy {
            slots: Vec<Toy>,
            active: usize,
            capacity_fallback_once: bool,
            linear_draft_calls: usize,
            batch_calls: usize,
        }
        impl Engines for LinearBatchToy {
            fn forward(&mut self, tokens: &[u32]) -> Result<Vec<f32>, String> {
                self.slots[self.active].held.extend_from_slice(tokens);
                let vocab = self.slots[self.active].vocabulary;
                let last = *tokens.last().unwrap_or(&0);
                let next = (last + 1) % vocab as u32;
                let mut row = vec![-10.0f32; vocab];
                row[next as usize] = 10.0;
                Ok(row)
            }
            fn reset(&mut self) {
                self.slots[self.active].reset();
            }
            fn counts(&self) -> (u64, u64, u64) { (0, 0, 0) }
            fn contents(&self) -> Contents { (Vec::new(), Vec::new()) }
            fn warm(&mut self, _: &[(usize, usize)], _: &[(usize, usize)]) -> Result<(usize, usize, usize), String> { Ok((0, 0, 0)) }
            fn poll(&mut self) -> Result<usize, String> { Ok(0) }
            fn devices_per_expert(&self) -> usize { 1 }
            fn gpus(&self) -> Vec<&Backend> { Vec::new() }
            fn settle(&mut self) -> Result<(), String> { Ok(()) }
            fn total_slots(&self) -> usize {
                self.slots.len()
            }
            fn slot_layout(&self) -> SlotLayout {
                SlotLayout::PerSlotLent
            }
            fn select_slot(&mut self, slot: usize) -> Result<(), String> {
                self.active = slot;
                Ok(())
            }
            fn reset_slot(&mut self, slot: usize) {
                self.slots[slot].reset();
            }
            fn verify_rows(&self) -> usize {
                6
            }
            fn draft(&mut self, anchor: u32, max: usize, _draw: Option<Draw>) -> Result<Option<Proposal>, String> {
                self.linear_draft_calls += 1;
                if self.active == 0 && max >= 2 {
                    // Slot 0 drafts 2 linear tokens (next = anchor + 1, anchor + 2) matching Toy's rule.
                    let d1 = (anchor + 1) % self.slots[0].vocabulary as u32;
                    let d2 = (anchor + 2) % self.slots[0].vocabulary as u32;
                    Ok(Some(Proposal { tokens: vec![d1, d2], probabilities: Vec::new() }))
                } else {
                    // Slot 1 returns None -> plain 1-row (tests mixed 1-row + multi-row batching!).
                    Ok(None)
                }
            }
            fn mark(&mut self, back_to: Option<usize>) -> Result<bool, String> {
                self.slots[self.active].mark(back_to)
            }
            fn supports_batch_decode(&self) -> bool {
                true
            }
            fn batch_max_total_rows(&self) -> usize {
                6
            }
            fn forward_batch(&mut self, inputs: &[BatchForwardSlot<'_>]) -> Result<Vec<BatchForwardOutput>, String> {
                self.batch_calls += 1;
                if std::mem::take(&mut self.capacity_fallback_once) {
                    return Ok(Vec::new());
                }
                let mut out = Vec::with_capacity(inputs.len());
                let mut row_off = 0usize;
                for inp in inputs {
                    let pos0 = self.slots[inp.slot].held.len();
                    let vocab = self.slots[inp.slot].vocabulary;
                    let mut full = Vec::with_capacity(inp.tokens.len() * vocab);
                    for &tok in inp.tokens {
                        let next = (tok + 1) % vocab as u32;
                        let mut row = vec![-10.0f32; vocab];
                        row[next as usize] = 10.0;
                        full.extend_from_slice(&row);
                    }
                    out.push(BatchForwardOutput {
                        slot: inp.slot,
                        row_off,
                        rows: inp.tokens.len(),
                        pos0,
                        read: BatchReadPayload::FullLogits(full),
                    });
                    row_off += inp.tokens.len();
                }
                Ok(out)
            }
            fn commit_batch_slot(&mut self, slot: usize, _row_off: usize, _rows_fed: usize, pos0: usize, path: &[usize], accepted: &[u32]) -> Result<(), String> {
                assert_eq!(path.len(), accepted.len());
                assert!(path.iter().enumerate().all(|(i, &n)| n == i));
                assert_eq!(self.slots[slot].held.len(), pos0);
                self.slots[slot].held.extend_from_slice(accepted);
                Ok(())
            }
        }

        let files: &'static Pinned = Box::leak(Box::new(Pinned::empty_for_tests()));
        let mut sess = Session::new(Placed {
            engines: LinearBatchToy {
                slots: vec![
                    Toy { vocabulary: 32, rows: 6, keeps_marks: true, ..Toy::default() },
                    Toy { vocabulary: 32, rows: 6, keeps_marks: true, ..Toy::default() },
                ],
                active: 0,
                capacity_fallback_once: true,
                linear_draft_calls: 0,
                batch_calls: 0,
            },
            files,
            vocabulary: 32,
            layers: 1,
            experts: 1,
            context: 1024,
            batch: 64,
            end: Vec::new(),
            turn_start: None,
            root_end: Vec::new(),
            card: Sampling::GREEDY,
            placement: Value::Null,
            state_bytes: 0,
            load_seconds: Vec::new(),
        });

        let mut t0 = sess.start_task_on_slot(0, &[1, 2], 7, &Sampling::GREEDY, 1, &mut |_, _| {}).unwrap();
        let mut t1 = sess.start_task_on_slot(1, &[10, 11], 5, &Sampling::GREEDY, 2, &mut |_, _| {}).unwrap();
        let mut o0 = Vec::new();
        let mut o1 = Vec::new();
        let _ = t0.step(&mut sess, StepBudget::Slice { prefill_passes: 1, decode_tokens: 0 }, &|| false, &mut |_, _| {}, &mut |t| o0.push(t), None).unwrap();
        let _ = t1.step(&mut sess, StepBudget::Slice { prefill_passes: 1, decode_tokens: 0 }, &|| false, &mut |_, _| {}, &mut |t| o1.push(t), None).unwrap();

        // Round 1 triggers `forward_batch() -> Ok(Vec::new())` capacity fallback: must NOT reset either slot
        // and must preserve `next_emitted = true` so subsequent rounds emit ZERO duplicate tokens!
        let mut entries = [
            BatchDecodeEntry { task: &mut t0, cancelled: &|| false, emit: &mut |t| o0.push(t), constraint: None },
            BatchDecodeEntry { task: &mut t1, cancelled: &|| false, emit: &mut |t| o1.push(t), constraint: None },
        ];
        let outcomes = sess.step_batch_decode_round(&mut entries).unwrap();
        assert_eq!(outcomes, vec![BatchTaskOutcome::Continue, BatchTaskOutcome::Continue]);
        assert_eq!(o0, vec![3], "slot 0 emitted initial token once before capacity fallback");
        assert_eq!(o1, vec![12], "slot 1 emitted initial token once before capacity fallback");

        // Subsequent E2 rounds execute linear drafts on slot 0 (3 rows) + plain on slot 1 (1 row).
        for _ in 0..8 {
            if t0.phase().is_none() || t1.phase().is_none() {
                break;
            }
            let mut entries = [
                BatchDecodeEntry { task: &mut t0, cancelled: &|| false, emit: &mut |t| o0.push(t), constraint: None },
                BatchDecodeEntry { task: &mut t1, cancelled: &|| false, emit: &mut |t| o1.push(t), constraint: None },
            ];
            let outcomes = sess.step_batch_decode_round(&mut entries).unwrap();
            assert!(!outcomes.iter().any(|o| matches!(o, BatchTaskOutcome::Failed(_))));
        }
        // Finish whichever task remained via E1.
        if t0.phase().is_some() {
            let _ = t0.step(&mut sess, StepBudget::Unlimited, &|| false, &mut |_, _| {}, &mut |t| o0.push(t), None).unwrap();
        }
        if t1.phase().is_some() {
            let _ = t1.step(&mut sess, StepBudget::Unlimited, &|| false, &mut |_, _| {}, &mut |t| o1.push(t), None).unwrap();
        }
        assert!(sess.engines.linear_draft_calls >= 2, "E2 must invoke linear draft() when draft_tree() returns None");
        assert_eq!(o0, vec![3, 4, 5, 6, 7, 8, 9], "slot 0 exact sequence across capacity fallback + linear E2");
        assert_eq!(o1, vec![12, 13, 14, 15, 16], "slot 1 exact sequence with zero duplicates");

        // Verify `finalize_decoded` isolates `marks` into the task's own slot, never polluting `active_slot`.
        sess.switch_slot(1).unwrap();
        sess.marks.clear();
        sess.slots[0].marks.clear();
        let mut done_dummy = Decoded::default();
        done_dummy.marked.push(512);
        let mut finished_slot0 = sess.start_task_on_slot(0, &[1, 2], 1, &Sampling::GREEDY, 3, &mut |_, _| {}).unwrap();
        sess.switch_slot(1).unwrap(); // make slot 1 active while finalizing slot 0
        finished_slot0.finalize_decoded(&mut sess, done_dummy);
        assert!(sess.marks.is_empty(), "active slot 1 marks must not be polluted by slot 0 finalize_decoded");
        assert_eq!(sess.slots[0].marks, vec![512], "slot 0 marks must land in slot 0's own mark vec");
    }

    #[test]
    fn e2_batch_draft_fallback_and_per_slot_commit_isolation() {
        struct S2IsolationToy {
            slots: Vec<Toy>,
            active: usize,
            fail_batch_draft_once: bool,
            fail_commit_slot: Option<usize>,
            batch_draft_calls: usize,
            per_slot_draft_calls: usize,
            batch_commit_calls: usize,
        }
        impl Engines for S2IsolationToy {
            fn reset(&mut self) { self.slots[self.active].reset(); }
            fn forward(&mut self, tokens: &[u32]) -> Result<Vec<f32>, String> { self.slots[self.active].forward(tokens) }
            fn counts(&self) -> (u64, u64, u64) { (0, 0, 0) }
            fn contents(&self) -> Contents { (Vec::new(), Vec::new()) }
            fn warm(&mut self, _: &[(usize, usize)], _: &[(usize, usize)]) -> Result<(usize, usize, usize), String> { Ok((0, 0, 0)) }
            fn poll(&mut self) -> Result<usize, String> { Ok(0) }
            fn devices_per_expert(&self) -> usize { 1 }
            fn gpus(&self) -> Vec<&Backend> { Vec::new() }
            fn settle(&mut self) -> Result<(), String> { Ok(()) }
            fn total_slots(&self) -> usize { self.slots.len() }
            fn slot_layout(&self) -> SlotLayout { SlotLayout::PerSlotLent }
            fn select_slot(&mut self, slot: usize) -> Result<(), String> { self.active = slot; Ok(()) }
            fn reset_slot(&mut self, slot: usize) { self.slots[slot].reset(); }
            fn verify_rows(&self) -> usize { 8 }
            fn supports_batch_decode(&self) -> bool { true }
            fn batch_max_total_rows(&self) -> usize { 16 }
            fn draft_trees_batch(&mut self, requests: &[BatchDraftSlot]) -> Result<Option<Vec<Option<DraftTree>>>, String> {
                self.batch_draft_calls += 1;
                if std::mem::take(&mut self.fail_batch_draft_once) {
                    return Err("simulated transient batch draft failure".into());
                }
                let mut out = Vec::with_capacity(requests.len());
                for r in requests {
                    let vocab = self.slots[r.slot].vocabulary as u32;
                    let d1 = ((r.anchor + 1) % (vocab - 1)) + 1;
                    out.push(Some(linear_draft_tree(r.anchor, &[d1])));
                }
                Ok(Some(out))
            }
            fn draft_tree(&mut self, anchor: u32, _max_nodes: usize, _max_depth: usize, _sampling: &Sampling) -> Result<Option<DraftTree>, String> {
                self.per_slot_draft_calls += 1;
                let vocab = self.slots[self.active].vocabulary as u32;
                let d1 = ((anchor + 1) % (vocab - 1)) + 1;
                Ok(Some(linear_draft_tree(anchor, &[d1])))
            }
            fn forward_batch(&mut self, inputs: &[BatchForwardSlot<'_>]) -> Result<Vec<BatchForwardOutput>, String> {
                let mut out = Vec::with_capacity(inputs.len());
                let mut row_off = 0usize;
                for inp in inputs {
                    let pos0 = self.slots[inp.slot].held.len();
                    let vocab = self.slots[inp.slot].vocabulary;
                    let mut rows = Vec::with_capacity(inp.tokens.len());
                    for &tok in inp.tokens {
                        let next = ((tok + 1) % (vocab as u32 - 1)) + 1;
                        rows.push(vec![(5.0f32, next)]);
                    }
                    out.push(BatchForwardOutput {
                        slot: inp.slot,
                        row_off,
                        rows: inp.tokens.len(),
                        pos0,
                        read: BatchReadPayload::TopK { rows, totals: None },
                    });
                    row_off += inp.tokens.len();
                }
                Ok(out)
            }
            fn verify_tree_into(&mut self, tree: &DraftTree, into: &mut Vec<f32>) -> Result<(), String> {
                let vocab = self.slots[self.active].vocabulary;
                into.clear();
                into.resize(tree.tokens.len() * vocab, -10.0);
                for (r, &tok) in tree.tokens.iter().enumerate() {
                    let next = ((tok + 1) % (vocab as u32 - 1)) + 1;
                    into[r * vocab + next as usize] = 10.0;
                }
                Ok(())
            }
            fn rewind_tree(&mut self, path: &[usize]) -> Result<(), String> {
                for _ in path {
                    self.slots[self.active].held.push(1);
                }
                Ok(())
            }
            fn commit_batch_slot(&mut self, slot: usize, _row_off: usize, _rows_fed: usize, pos0: usize, _path: &[usize], accepted: &[u32]) -> Result<(), String> {
                self.batch_commit_calls += 1;
                if self.fail_commit_slot == Some(slot) {
                    return Err(format!("simulated commit failure on slot {slot}"));
                }
                assert_eq!(self.slots[slot].held.len(), pos0);
                self.slots[slot].held.extend_from_slice(accepted);
                Ok(())
            }
            // Deliberately inherit the default `commit_batch_slots` implementation so this test
            // directly verifies per-slot isolation in `Engines::commit_batch_slots`.
        }

        let files: &'static Pinned = Box::leak(Box::new(Pinned::empty_for_tests()));
        let mut sess = Session::new(Placed {
            engines: S2IsolationToy {
                slots: vec![
                    Toy { vocabulary: 32, rows: 8, ..Toy::default() },
                    Toy { vocabulary: 32, rows: 8, ..Toy::default() },
                ],
                active: 0,
                fail_batch_draft_once: true,
                fail_commit_slot: None,
                batch_draft_calls: 0,
                per_slot_draft_calls: 0,
                batch_commit_calls: 0,
            },
            files,
            vocabulary: 32,
            layers: 1,
            experts: 1,
            context: 1024,
            batch: 64,
            end: Vec::new(),
            turn_start: None,
            root_end: Vec::new(),
            card: Sampling::GREEDY,
            placement: Value::Null,
            state_bytes: 0,
            load_seconds: Vec::new(),
        });

        let mut t0 = sess.start_task_on_slot(0, &[1, 2], 6, &Sampling::GREEDY, 1, &mut |_, _| {}).unwrap();
        let mut t1 = sess.start_task_on_slot(1, &[10, 11], 6, &Sampling::GREEDY, 2, &mut |_, _| {}).unwrap();
        let mut o0 = Vec::new();
        let mut o1 = Vec::new();
        let _ = t0.step(&mut sess, StepBudget::Slice { prefill_passes: 1, decode_tokens: 0 }, &|| false, &mut |_, _| {}, &mut |t| o0.push(t), None).unwrap();
        let _ = t1.step(&mut sess, StepBudget::Slice { prefill_passes: 1, decode_tokens: 0 }, &|| false, &mut |_, _| {}, &mut |t| o1.push(t), None).unwrap();

        // Round 1 (P1-4): `draft_trees_batch` fails -> must fall back cleanly to per-slot `draft_tree`
        // without failing either slot!
        let mut entries = [
            BatchDecodeEntry { task: &mut t0, cancelled: &|| false, emit: &mut |t| o0.push(t), constraint: None },
            BatchDecodeEntry { task: &mut t1, cancelled: &|| false, emit: &mut |t| o1.push(t), constraint: None },
        ];
        let outcomes = sess.step_batch_decode_round(&mut entries).unwrap();
        assert_eq!(outcomes, vec![BatchTaskOutcome::Continue, BatchTaskOutcome::Continue]);
        assert_eq!(sess.engines.batch_draft_calls, 1);
        assert_eq!(sess.engines.per_slot_draft_calls, 2, "must fall back to per-slot drafting on batch draft error");
        assert_eq!(sess.engines.batch_commit_calls, 2, "default commit_batch_slots invokes per-slot commit for each slot");

        // Round 2 (P1-3): `commit_batch_slots` fails ONLY slot 0 -> slot 0 fails, slot 1 MUST continue cleanly!
        sess.engines.fail_commit_slot = Some(0);
        let mut entries = [
            BatchDecodeEntry { task: &mut t0, cancelled: &|| false, emit: &mut |t| o0.push(t), constraint: None },
            BatchDecodeEntry { task: &mut t1, cancelled: &|| false, emit: &mut |t| o1.push(t), constraint: None },
        ];
        let outcomes2 = sess.step_batch_decode_round(&mut entries).unwrap();
        assert!(matches!(outcomes2[0], BatchTaskOutcome::Failed(_)), "slot 0 commit error must fail slot 0");
        assert_eq!(outcomes2[1], BatchTaskOutcome::Continue, "slot 1 MUST stay healthy when slot 0 fails commit");
        assert_eq!(sess.engines.batch_draft_calls, 2);
        // Slot 1 finishes cleanly on its own.
        let _ = t1.step(&mut sess, StepBudget::Unlimited, &|| false, &mut |_, _| {}, &mut |t| o1.push(t), None).unwrap();
        assert_eq!(o1.len(), 6, "slot 1 must finish full decode unharmed");
    }

    #[test]
    fn s4_shared_paged_admission_eviction_and_non_destructive_checkpoint_save() {
        use crate::arch::muse_glimmer::paged_kv::PagedKvPool;
        struct S4PagedToy {
            pool: PagedKvPool,
            active: usize,
            histories: Vec<Vec<u32>>,
            ckpts: Vec<Option<Vec<u32>>>,
            fail_ckpt: bool,
            skip_budget_ckpt: bool,
            refuse_evict: bool,
        }
        impl Engines for S4PagedToy {
            fn forward(&mut self, tokens: &[u32]) -> Result<Vec<f32>, String> {
                let pos0 = self.histories[self.active].len();
                let plan = self.pool.prepare_cow_plan(self.active, pos0, pos0 + tokens.len())?;
                self.pool.commit_cow_plan(plan);
                self.histories[self.active].extend_from_slice(tokens);
                let mut l = vec![0.0f32; 16];
                l[1] = 10.0;
                Ok(l)
            }
            fn reset(&mut self) {
                self.pool.clear_slot_pages(self.active);
                self.pool.reclaim_all_synced();
                self.histories[self.active].clear();
            }
            fn reset_slot(&mut self, slot: usize) {
                self.pool.clear_slot_pages(slot);
                self.pool.reclaim_all_synced();
                self.histories[slot].clear();
            }
            fn release_slot(&mut self, slot: usize) -> Result<(), String> {
                self.reset_slot(slot);
                self.pool.release_slot_reservation(slot);
                Ok(())
            }
            fn total_slots(&self) -> usize { self.histories.len() }
            fn slot_layout(&self) -> SlotLayout { SlotLayout::SharedPaged }
            fn slot_context(&self) -> usize { 1024 }
            fn select_slot(&mut self, slot: usize) -> Result<(), String> { self.active = slot; Ok(()) }
            fn can_admit_paged_pages(&self, req: usize, active: &[usize]) -> bool {
                self.pool.can_reserve_with_active(req, active)
            }
            fn can_admit_paged_pages_keeping(
                &self,
                slot: usize,
                req: usize,
                active: &[usize],
                keep_intact_pages: usize,
            ) -> bool {
                self.pool.can_reserve_keeping_slot_prefix(slot, req, active, keep_intact_pages)
            }
            fn reserve_slot_pages(
                &mut self,
                slot: usize,
                req: usize,
                bounded: bool,
                fresh_admit: bool,
            ) -> Result<bool, String> {
                self.pool.reserve_slot(slot, req, bounded, fresh_admit)
            }
            fn reserve_slot_pages_keeping(
                &mut self,
                slot: usize,
                req: usize,
                keep_intact_pages: usize,
                bounded: bool,
                fresh_admit: bool,
            ) -> Result<bool, String> {
                self.pool
                    .reserve_slot_keeping_prefix(slot, req, keep_intact_pages, bounded, fresh_admit)
            }
            fn release_slot_reservation(&mut self, slot: usize) {
                self.pool.release_slot_reservation(slot);
            }
            fn shrink_slot_reservation(&mut self, slot: usize) {
                self.pool.shrink_reservation_to_materialized(slot);
            }
            fn select_preemption_victim(&self, req: usize, active: &[usize]) -> Option<usize> {
                self.pool.select_preemption_victim(req, active)
            }
            fn evict_slot_to_host(&mut self, slot: usize, ckpt_slot: usize) -> Result<bool, String> {
                if self.refuse_evict {
                    return Ok(false);
                }
                self.ckpts[ckpt_slot] = Some(self.histories[slot].clone());
                self.release_slot(slot)?;
                Ok(true)
            }
            fn checkpoints(&self) -> usize { self.ckpts.len() }
            fn checkpoint(&mut self, slot: usize, _save: bool) -> Result<(), String> {
                self.checkpoint_save(slot).map(|_| ())
            }
            fn checkpoint_save(&mut self, slot: usize) -> Result<CheckpointSaved, String> {
                if self.fail_ckpt {
                    return Err("simulated checkpoint save failure".into());
                }
                if self.skip_budget_ckpt {
                    return Ok(CheckpointSaved::SkippedBudget);
                }
                self.ckpts[slot] = Some(self.histories[self.active].clone());
                Ok(CheckpointSaved::Saved)
            }
            fn holds(&self, slot: usize) -> bool { self.ckpts[slot].is_some() }
            fn settle(&mut self) -> Result<(), String> { Ok(()) }
            fn counts(&self) -> (u64, u64, u64) { (0, 0, 0) }
            fn store_counts(&self) -> Option<crate::experts::Counts> { None }
            fn contents(&self) -> crate::experts::Contents { (Vec::new(), Vec::new()) }
            fn warm(&mut self, _: &[(usize, usize)], _: &[(usize, usize)]) -> Result<(usize, usize, usize), String> { Ok((0, 0, 0)) }
            fn poll(&mut self) -> Result<usize, String> { Ok(0) }
            fn devices_per_expert(&self) -> usize { 1 }
            fn gpus(&self) -> Vec<&crate::gpu::Backend> { Vec::new() }
        }

        // Pool of 4 pages (1024 tokens) shared across 3 slots; 1 checkpoint slot to test Invariant C replacement!
        let files: &'static Pinned = Box::leak(Box::new(Pinned::empty_for_tests()));
        let eng = S4PagedToy {
            pool: PagedKvPool::new(3, 1024, 4).unwrap(),
            active: 0,
            histories: vec![Vec::new(); 3],
            ckpts: vec![None],
            fail_ckpt: false,
            skip_budget_ckpt: false,
            refuse_evict: false,
        };
        let mut sess = Session::new(Placed {
            engines: eng,
            files,
            vocabulary: 16,
            layers: 1,
            experts: 1,
            context: 1024,
            batch: 256,
            end: Vec::new(),
            turn_start: None,
            root_end: Vec::new(),
            card: Sampling::GREEDY,
            placement: Value::Null,
            state_bytes: 0,
            load_seconds: Vec::new(),
        });

        // 1. Invariant C + P0-1: existing checkpoint MUST NOT be dropped or aliased to new tokens
        //    when replacement save either errors OR skips due to host budget!
        sess.history = vec![1, 2, 3];
        sess.engines.histories[0] = vec![1, 2, 3];
        sess.save_checkpoint(true).unwrap();
        assert_eq!(sess.checkpoints.len(), 1);
        assert!(sess.checkpoints[0].root);
        sess.history = vec![4, 5, 6];
        sess.engines.histories[0] = vec![4, 5, 6];
        sess.engines.fail_ckpt = true;
        assert!(sess.save_checkpoint(true).is_err());
        assert_eq!(sess.checkpoints.len(), 1, "failed checkpoint save must NOT drop prior checkpoint!");
        assert_eq!(sess.checkpoints[0].tokens, vec![1, 2, 3]);
        assert!(sess.checkpoints[0].root, "failed root save must NOT demote prior root!");
        sess.engines.fail_ckpt = false;
        sess.engines.skip_budget_ckpt = true;
        sess.save_checkpoint(true).unwrap();
        assert_eq!(sess.checkpoints.len(), 1);
        assert_eq!(
            sess.checkpoints[0].tokens,
            vec![1, 2, 3],
            "SkippedBudget must preserve prior Checkpoint tokens instead of aliasing new tokens to old snapshot!"
        );
        assert!(sess.checkpoints[0].root);
        assert_eq!(sess.engines.ckpts[0].as_deref(), Some(&[1, 2, 3][..]));
        sess.engines.skip_budget_ckpt = false;
        sess.release_slot(0).unwrap();

        // 2. P1-1 + Invariant B: cold-start `start_task_on_slot` (BEFORE any prefill step runs!)
        //    MUST retain both its page reservation and `admitted_seq` across `resume()` cold reset!
        let p0 = vec![2u32; 300];
        let p1 = vec![3u32; 300];
        let mut t0 = sess.start_task_on_slot(0, &p0, 100, &Sampling::GREEDY, 1, &mut |_, _| {}).unwrap();
        let mut t1 = sess.start_task_on_slot(1, &p1, 100, &Sampling::GREEDY, 2, &mut |_, _| {}).unwrap();
        assert_eq!(sess.engines.pool.total_reserved_pages(), 4, "cold-start resume() must NOT wipe reservations!");
        // Before ANY prefill step runs, slot 2 MUST be denied (both via non-destructive `can_admit_paged` and `start_task_on_slot`).
        assert!(!sess.can_admit_paged(2, 100));
        assert!(sess.start_task_on_slot(2, &[5, 6], 100, &Sampling::GREEDY, 3, &mut |_, _| {}).is_err());

        // Advance prefill on slots 0 & 1 so both materialize 2 pages each (4/4).
        let mut o0 = Vec::new();
        let mut o1 = Vec::new();
        let _ = t0.step(&mut sess, StepBudget::Slice { prefill_passes: 2, decode_tokens: 0 }, &|| false, &mut |_, _| {}, &mut |t| o0.push(t), None).unwrap();
        let _ = t1.step(&mut sess, StepBudget::Slice { prefill_passes: 2, decode_tokens: 0 }, &|| false, &mut |_, _| {}, &mut |t| o1.push(t), None).unwrap();

        // 3. P1-3 non-destructive admission: if slot 1 is Kept (2 pages) and slot 0 is Active (2 pages),
        //    an incoming request needing 3 pages (768 tok) CANNOT fit alongside Active slot 0 even if
        //    slot 1 were freed -> MUST fail without evicting Kept slot 1!
        sess.finish_slot(1, true).unwrap();
        assert_eq!(sess.slots[1].status, SlotStatus::Kept);
        assert!(!sess.can_admit_paged(600, 100));
        assert!(sess.start_task_on_slot(2, &vec![7u32; 600], 100, &Sampling::GREEDY, 9, &mut |_, _| {}).is_err());
        assert_eq!(sess.slots[1].status, SlotStatus::Kept, "impossible admission must NOT evict Kept slots!");
        assert_eq!(sess.engines.pool.slot_materialized_pages(1), 2);

        // Re-activate slot 1 (fresh_admit stamps newer admitted_seq > slot 0) so we can test preemption.
        let mut t1b = sess.start_task_on_slot(1, &p1, 100, &Sampling::GREEDY, 2, &mut |_, _| {}).unwrap();
        let _ = t1b.step(&mut sess, StepBudget::Slice { prefill_passes: 2, decode_tokens: 0 }, &|| false, &mut |_, _| {}, &mut |t| o1.push(t), None).unwrap();

        // 4. Invariant C refusal: when host budget refuses eviction, victim slot 1 MUST keep its pages!
        sess.engines.refuse_evict = true;
        assert_eq!(sess.preempt_victim_slot_for(2).unwrap(), None);
        assert_eq!(sess.slots[1].status, SlotStatus::Active);
        assert_eq!(sess.engines.pool.slot_materialized_pages(1), 2);

        // 5. Invariant B + C preemption: host accepts eviction -> newest non-oldest slot 1 is evicted
        //    (oldest slot 0 strictly protected!), its checkpoint saved, and slot 2 now admits cleanly!
        sess.engines.refuse_evict = false;
        assert_eq!(sess.preempt_victim_slot_for(2).unwrap(), Some(1));
        assert_eq!(sess.slots[1].status, SlotStatus::Free);
        assert_eq!(sess.slots[0].status, SlotStatus::Active);
        assert_eq!(sess.engines.pool.slot_materialized_pages(1), 0);
        assert_eq!(sess.engines.pool.slot_materialized_pages(0), 2);
        assert!(sess.can_admit_paged(2, 100));
        let _t2 = sess.start_task_on_slot(2, &[5, 6], 100, &Sampling::GREEDY, 3, &mut |_, _| {}).unwrap();
    }

    #[test]
    fn shared_paged_prefix_sharing_pin_fallback_and_rollback() {
        use crate::arch::muse_glimmer::paged_kv::{PagedKvPool, MUSE_KV_PAGE_SIZE};

        struct M3bShareToy {
            pool: PagedKvPool,
            active: usize,
            histories: Vec<Vec<u32>>,
            lineages: Vec<u64>,
            ckpts: Vec<Option<(u64, Vec<u32>)>>,
            share_restore_calls: usize,
            plain_restore_calls: usize,
            fail_next_share_restore: bool,
            fail_next_forward_void: bool,
            fail_next_batch_void: bool,
            ring_invalidations: usize,
            ring_valid: Vec<bool>,
        }
        impl M3bShareToy {
            fn new(slots: usize, max_ctx: usize, total_pages: usize, ckpts: usize) -> Self {
                Self {
                    pool: PagedKvPool::new(slots, max_ctx, total_pages).unwrap(),
                    active: 0,
                    histories: vec![Vec::new(); slots],
                    lineages: (1..=slots as u64).map(|i| i * 10).collect(),
                    ckpts: vec![None; ckpts],
                    share_restore_calls: 0,
                    plain_restore_calls: 0,
                    fail_next_share_restore: false,
                    fail_next_forward_void: false,
                    fail_next_batch_void: false,
                    ring_invalidations: 0,
                    ring_valid: vec![true; slots],
                }
            }
        }
        impl Engines for M3bShareToy {
            fn forward(&mut self, tokens: &[u32]) -> Result<Vec<f32>, String> {
                if self.fail_next_forward_void {
                    self.fail_next_forward_void = false;
                    return Err(format!("simulated PartLink timeout: {PART_LINK_VOID_SUFFIX}"));
                }
                let pos0 = self.histories[self.active].len();
                let plan = match self.pool.prepare_cow_plan(self.active, pos0, pos0 + tokens.len()) {
                    Ok(p) => p,
                    Err(_) => {
                        self.pool.reclaim_all_synced();
                        self.pool.prepare_cow_plan(self.active, pos0, pos0 + tokens.len())?
                    }
                };
                self.pool.commit_cow_plan(plan);
                self.histories[self.active].extend_from_slice(tokens);
                let mut l = vec![0.0f32; 16];
                l[1] = 10.0;
                Ok(l)
            }
            fn supports_batch_decode(&self) -> bool { true }
            fn batch_max_total_rows(&self) -> usize { 16 }
            fn forward_batch(&mut self, slots: &[BatchForwardSlot<'_>]) -> Result<Vec<BatchForwardOutput>, String> {
                if self.fail_next_batch_void {
                    self.fail_next_batch_void = false;
                    return Err(format!("simulated batch PartLink timeout: {PART_LINK_VOID_SUFFIX}"));
                }
                let mut out = Vec::with_capacity(slots.len());
                for (i, s) in slots.iter().enumerate() {
                    let pos0 = self.histories[s.slot].len();
                    let plan = match self.pool.prepare_cow_plan(s.slot, pos0, pos0 + s.tokens.len()) {
                        Ok(p) => p,
                        Err(_) => {
                            self.pool.reclaim_all_synced();
                            self.pool.prepare_cow_plan(s.slot, pos0, pos0 + s.tokens.len())?
                        }
                    };
                    self.pool.commit_cow_plan(plan);
                    self.histories[s.slot].extend_from_slice(s.tokens);
                    let mut l = vec![0.0f32; 16];
                    l[1] = 10.0;
                    out.push(BatchForwardOutput {
                        slot: s.slot,
                        row_off: i,
                        rows: s.tokens.len(),
                        pos0,
                        read: BatchReadPayload::FullLogits(l),
                    });
                }
                Ok(out)
            }
            fn invalidate_rings_for_void(&mut self, slot: usize, valid_len: usize) -> bool {
                self.ring_invalidations += 1;
                if let Some(h) = self.histories.get_mut(slot) {
                    h.truncate(valid_len);
                }
                self.pool.truncate_slot(slot, valid_len);
                if let Some(v) = self.ring_valid.get_mut(slot) {
                    *v = false;
                }
                true
            }
            fn reset(&mut self) {
                self.pool.clear_slot_pages(self.active);
                self.pool.reclaim_all_synced();
                self.histories[self.active].clear();
                self.lineages[self.active] += 100;
            }
            fn reset_slot(&mut self, slot: usize) {
                self.pool.clear_slot_pages(slot);
                self.pool.reclaim_all_synced();
                self.histories[slot].clear();
                self.lineages[slot] += 100;
            }
            fn release_slot(&mut self, slot: usize) -> Result<(), String> {
                self.reset_slot(slot);
                self.pool.release_slot_reservation(slot);
                Ok(())
            }
            fn total_slots(&self) -> usize { self.histories.len() }
            fn slot_layout(&self) -> SlotLayout { SlotLayout::SharedPaged }
            fn slot_context(&self) -> usize { self.pool.max_logical_pages() * MUSE_KV_PAGE_SIZE }
            fn select_slot(&mut self, slot: usize) -> Result<(), String> { self.active = slot; Ok(()) }
            fn can_admit_paged_pages(&self, req: usize, active: &[usize]) -> bool {
                self.pool.can_reserve_with_active(req, active)
            }
            fn slot_checkpoint_intact(&self, slot: usize, ckpt_slot: usize) -> bool {
                let Some((lin, toks)) = self.ckpts.get(ckpt_slot).and_then(Option::as_ref) else {
                    return false;
                };
                self.lineages[slot] == *lin
                    && self.histories[slot].len() >= toks.len()
                    && self.histories[slot][..toks.len()] == toks[..]
            }
            fn can_admit_paged_pages_keeping(
                &self,
                slot: usize,
                req: usize,
                active: &[usize],
                keep_intact_pages: usize,
            ) -> bool {
                self.pool.can_reserve_keeping_slot_prefix(slot, req, active, keep_intact_pages)
            }
            fn plan_prefix_share(
                &self,
                dst_slot: usize,
                ckpt_slot: usize,
                active_slots: &[usize],
            ) -> Option<(usize, usize)> {
                let (lin, toks) = self.ckpts.get(ckpt_slot)?.as_ref()?;
                let pages = toks.len() / MUSE_KV_PAGE_SIZE;
                if pages == 0 {
                    return None;
                }
                let mut best: Option<(bool, usize, usize)> = None;
                for s in 0..self.histories.len() {
                    if s != dst_slot
                        && self.lineages[s] == *lin
                        && self.histories[s].len() >= toks.len()
                        && self.histories[s][..toks.len()] == toks[..]
                        && self.pool.slot_materialized_pages(s) >= pages
                    {
                        let key = (!active_slots.contains(&s), self.pool.slot_materialized_pages(s), s);
                        if best.is_none_or(|cur| key < cur) {
                            best = Some(key);
                        }
                    }
                }
                best.map(|(_, _, src)| (src, pages))
            }
            fn can_admit_paged_pages_sharing(
                &self,
                req: usize,
                active: &[usize],
                src_slot: usize,
                shared_full_pages: usize,
            ) -> bool {
                self.pool.can_reserve_with_active_sharing(req, active, src_slot, shared_full_pages)
            }
            fn reserve_slot_pages(
                &mut self,
                slot: usize,
                req: usize,
                bounded: bool,
                fresh_admit: bool,
            ) -> Result<bool, String> {
                self.pool.reserve_slot(slot, req, bounded, fresh_admit)
            }
            fn reserve_slot_pages_keeping(
                &mut self,
                slot: usize,
                req: usize,
                keep_intact_pages: usize,
                bounded: bool,
                fresh_admit: bool,
            ) -> Result<bool, String> {
                self.pool
                    .reserve_slot_keeping_prefix(slot, req, keep_intact_pages, bounded, fresh_admit)
            }
            fn reserve_slot_pages_for_share(
                &mut self,
                slot: usize,
                req: usize,
                src_slot: usize,
                shared_full_pages: usize,
                bounded: bool,
                fresh_admit: bool,
            ) -> Result<bool, String> {
                self.pool.reserve_slot_for_share(slot, req, src_slot, shared_full_pages, bounded, fresh_admit)
            }
            fn release_slot_reservation(&mut self, slot: usize) { self.pool.release_slot_reservation(slot); }
            fn shrink_slot_reservation(&mut self, slot: usize) { self.pool.shrink_reservation_to_materialized(slot); }
            fn whole_checkpoints(&self) -> bool { true }
            fn checkpoints(&self) -> usize { self.ckpts.len() }
            fn holds(&self, slot: usize) -> bool { self.ckpts.get(slot).is_some_and(Option::is_some) }
            fn checkpoint(&mut self, slot: usize, save: bool) -> Result<(), String> {
                if save {
                    self.ckpts[slot] = Some((self.lineages[self.active], self.histories[self.active].clone()));
                    return Ok(());
                }
                self.plain_restore_calls += 1;
                let (lin, toks) = self.ckpts[slot].clone().ok_or("missing ckpt")?;
                let prefix_intact = self.lineages[self.active] == lin
                    && self.histories[self.active].len() >= toks.len()
                    && self.histories[self.active][..toks.len()] == toks[..];
                if !prefix_intact {
                    // Mirror real Engine::restore_impl (P0-1): clear ONLY when slot holds shared pages,
                    // then run 2-phase prepare_cow_plan (reclaiming deferred_free if needed).
                    if self.pool.slot_has_shared_pages(self.active) {
                        self.pool.clear_slot_pages(self.active);
                    }
                    let plan = match self.pool.prepare_cow_plan(self.active, 0, toks.len()) {
                        Ok(p) => p,
                        Err(_) => {
                            self.pool.reclaim_all_synced();
                            self.pool.prepare_cow_plan(self.active, 0, toks.len())?
                        }
                    };
                    self.pool.commit_cow_plan(plan);
                }
                self.pool.truncate_slot(self.active, toks.len());
                self.lineages[self.active] = lin;
                self.histories[self.active] = toks;
                self.ring_valid[self.active] = true;
                Ok(())
            }
            fn restore_checkpoint_with_shared_prefix(
                &mut self,
                ckpt_slot: usize,
                src_slot: usize,
                shared_full_pages: usize,
            ) -> Result<(), String> {
                self.share_restore_calls += 1;
                if std::mem::take(&mut self.fail_next_share_restore) {
                    return Err("injected GPU restore failure".into());
                }
                let (lin, toks) = self.ckpts[ckpt_slot].clone().ok_or("missing ckpt")?;
                self.pool.clear_slot_pages(self.active);
                self.pool.share_prefix_pages(src_slot, self.active, shared_full_pages)?;
                let shared_rows = shared_full_pages * MUSE_KV_PAGE_SIZE;
                if toks.len() > shared_rows {
                    let plan = self.pool.prepare_cow_plan(self.active, shared_rows, toks.len())?;
                    self.pool.commit_cow_plan(plan);
                }
                self.lineages[self.active] = lin;
                self.histories[self.active] = toks;
                self.ring_valid[self.active] = true;
                Ok(())
            }
            fn settle(&mut self) -> Result<(), String> { Ok(()) }
            fn counts(&self) -> (u64, u64, u64) { (0, 0, 0) }
            fn store_counts(&self) -> Option<crate::experts::Counts> { None }
            fn contents(&self) -> crate::experts::Contents { (Vec::new(), Vec::new()) }
            fn warm(&mut self, _: &[(usize, usize)], _: &[(usize, usize)]) -> Result<(usize, usize, usize), String> { Ok((0, 0, 0)) }
            fn poll(&mut self) -> Result<usize, String> { Ok(0) }
            fn devices_per_expert(&self) -> usize { 1 }
            fn gpus(&self) -> Vec<&crate::gpu::Backend> { Vec::new() }
        }

        // Pool of 6 pages (1536 tok) across 3 slots.
        let files: &'static Pinned = Box::leak(Box::new(Pinned::empty_for_tests()));
        let mut sess = Session::new(Placed {
            engines: M3bShareToy::new(3, 1536, 6, 2),
            files,
            vocabulary: 16,
            layers: 1,
            experts: 1,
            context: 1536,
            batch: 256,
            end: Vec::new(),
            turn_start: None,
            root_end: Vec::new(),
            card: Sampling::GREEDY,
            placement: Value::Null,
            state_bytes: 0,
            load_seconds: Vec::new(),
        });

        // 1. Slot 0 prefills a 600-token fractional prefix (2 full pages + 88 tail tokens) and saves checkpoint.
        let prefix: Vec<u32> = (0..600).map(|i| (i % 10 + 1) as u32).collect();
        let mut prompt0 = prefix.clone();
        prompt0.extend_from_slice(&[11, 12, 13, 14]);
        let mut t0 = sess.start_task_on_slot(0, &prompt0, 10, &Sampling::GREEDY, 1, &mut |_, _| {}).unwrap();
        let mut out0 = Vec::new();
        let _ = t0.step(&mut sess, StepBudget::Slice { prefill_passes: 3, decode_tokens: 0 }, &|| false, &mut |_, _| {}, &mut |t| out0.push(t), None).unwrap();
        // Save checkpoint at exact fractional prefix P=600 (floor(600/256) = 2 shared pages, 88 tail rows).
        sess.switch_slot(0).unwrap();
        sess.history = prefix.clone();
        sess.engines.histories[0] = prefix.clone();
        sess.save_checkpoint(true).unwrap();
        // Extend slot 0 to 4 pages (1024 tok) total so slot 0 holds 4 unique pages in the 6-page pool.
        let extra0 = vec![12u32; 424];
        sess.engines.forward(&extra0).unwrap();
        sess.history.extend_from_slice(&extra0);
        sess.engines.pool.reserve_slot(0, 1024, true, false).unwrap();
        assert_eq!(sess.engines.pool.unique_materialized_pages(), 4);

        // 2. Request 1 shares prefix P=600 and needs 1000 total tokens (4 pages = 2 shared + 2 delta).
        //    Plain admission needs 4 + 4 = 8 > 6 (DENIED), but sharing admission needs 4 + 2 = 6 <= 6 (ADMITTED!).
        let mut prompt1 = prefix.clone();
        prompt1.extend_from_slice(&vec![13u32; 100]);
        assert!(!sess.can_admit_paged(prompt1.len(), 200));
        assert!(sess.can_admit_paged_tokens(&prompt1, 200));

        // 3. Rollback test: inject GPU restore error -> slot 1 returns to Free, reservation released, slot 0 intact!
        sess.engines.fail_next_share_restore = true;
        assert!(sess.start_task_on_slot(1, &prompt1, 200, &Sampling::GREEDY, 2, &mut |_, _| {}).is_err());
        assert_eq!(sess.slots[1].status, SlotStatus::Free);
        assert_eq!(sess.engines.pool.unique_materialized_pages(), 4);
        assert_eq!(sess.engines.pool.committed_physical_pages(), 4);
        sess.engines.pool.verify_invariants().unwrap();

        // 4. Retry succeeds via zero-copy sharing! 2 Full pages shared (refcount=2), 1 fractional tail page allocated.
        let _t1 = sess.start_task_on_slot(1, &prompt1, 200, &Sampling::GREEDY, 2, &mut |_, _| {}).unwrap();
        assert_eq!(sess.engines.share_restore_calls, 2);
        assert_eq!(sess.engines.plain_restore_calls, 0);
        assert_eq!(sess.engines.pool.unique_materialized_pages(), 5, "4 from slot 0 + 1 fractional tail on slot 1");
        assert_eq!(sess.engines.pool.committed_physical_pages(), 6);
        sess.engines.pool.verify_invariants().unwrap();

        // 5. Fallback test (P1-E): finish both slots -> release slot 1, keep slot 0 as Kept with 5 pages (1280 tok).
        //    Request on slot 1 needs 5 pages (1280 tok) with P=600 (2 shared pages, 3 delta).
        //    With slot 0 pinned: 5 (slot 0) + 3 (delta) = 8 > 6 -> delta reserve FAILS!
        //    Must UNPIN slot 0, evict Kept slot 0, and succeed via standard plain full restore (5 <= 6)!
        sess.release_slot(1).unwrap();
        sess.switch_slot(0).unwrap();
        sess.engines.forward(&vec![14u32; 256]).unwrap(); // slot 0 now 5 pages (1280 tok)
        sess.history.extend_from_slice(&vec![14u32; 256]);
        sess.finish_slot(0, true).unwrap(); // Kept, 5 pages materialized
        assert_eq!(sess.slots[0].status, SlotStatus::Kept);
        assert_eq!(sess.engines.pool.unique_materialized_pages(), 5);

        let mut prompt2 = prefix.clone();
        prompt2.extend_from_slice(&vec![15u32; 500]); // 1100 + 150 = 1250 -> 5 pages
        assert!(sess.can_admit_paged_tokens(&prompt2, 150));
        let _t2 = sess.start_task_on_slot(1, &prompt2, 150, &Sampling::GREEDY, 3, &mut |_, _| {}).unwrap();
        assert_eq!(sess.slots[0].status, SlotStatus::Free, "Kept src_slot must be unpinned & evicted on delta shortfall!");
        assert_eq!(sess.engines.plain_restore_calls, 1, "must fall back to standard plain restore");
        sess.engines.pool.verify_invariants().unwrap();

        // 6. P0-1 regression: plain restore (`!prefix_intact`) onto a Kept slot that holds shared + private
        //    pages MUST NOT fail with reservation limit exceeded (clears stale shared refs before alloc).
        //    Scenario: 16-page pool, Active A=8 pages, Kept K=4 shared with A + 2 private; new request on K
        //    needing 8 pages with unrelated checkpoint P=1536 (6 pages).
        {
            let mut s = Session::new(Placed {
                engines: M3bShareToy::new(3, 4096, 16, 2),
                files,
                vocabulary: 16,
                layers: 1,
                experts: 1,
                context: 4096,
                batch: 256,
                end: Vec::new(),
                turn_start: None,
                root_end: Vec::new(),
                card: Sampling::GREEDY,
                placement: Value::Null,
                state_bytes: 0,
                load_seconds: Vec::new(),
            });
            let shared_pref: Vec<u32> = (0..1024).map(|i| (i % 7 + 1) as u32).collect();
            let other_pref: Vec<u32> = (0..1536).map(|i| (i % 5 + 8) as u32).collect();
            // Save unrelated checkpoint `other_pref` (P=1536, lineage 999) in ckpt slot 0.
            s.engines.ckpts[0] = Some((999, other_pref.clone()));
            s.checkpoints.push(Checkpoint { slot: 0, tokens: other_pref.clone(), root: true });
            // Active slot 0 holds 8 pages (2048 tok) starting with `shared_pref`.
            let mut a_toks = shared_pref.clone();
            a_toks.extend(vec![2u32; 1024]);
            s.switch_slot(0).unwrap();
            s.engines.pool.reserve_slot(0, 2048, true, true).unwrap();
            s.engines.forward(&a_toks).unwrap();
            s.history = a_toks;
            s.slots[0].status = SlotStatus::Active;
            // Kept slot 1 holds 4 shared pages with slot 0 + 2 private pages (6 pages = 1536 tok).
            s.switch_slot(1).unwrap();
            s.engines.pool.share_prefix_pages(0, 1, 4).unwrap();
            s.engines.histories[1] = shared_pref.clone();
            s.engines.lineages[1] = s.engines.lineages[0];
            s.engines.forward(&vec![3u32; 512]).unwrap();
            s.history = s.engines.histories[1].clone();
            s.finish_slot(1, true).unwrap();
            assert_eq!(s.engines.pool.unique_materialized_pages(), 10);
            // Admit unrelated conversation (needs 8 pages, resumes from `other_pref` P=1536 via plain restore) on slot 1!
            let mut req_k = other_pref.clone();
            req_k.extend(vec![14u32; 100]);
            let _tk = s.start_task_on_slot(1, &req_k, 300, &Sampling::GREEDY, 7, &mut |_, _| {}).unwrap();
            s.engines.pool.verify_invariants().unwrap();
            assert_eq!(s.engines.pool.committed_physical_pages(), 16);
        }

        // 7. P0-2 + P1-2 regression: Active slot re-entry (loop/void retry) AND Kept live-extension
        //    pre-admission (`can_admit_paged_tokens` via `peek_slot_for_prompt`) when pool is 24/24 full
        //    thanks to 4 shared pages between A and B!
        {
            let mut s = Session::new(Placed {
                engines: M3bShareToy::new(3, 4096, 24, 2),
                files,
                vocabulary: 16,
                layers: 1,
                experts: 1,
                context: 4096,
                batch: 256,
                end: Vec::new(),
                turn_start: None,
                root_end: Vec::new(),
                card: Sampling::GREEDY,
                placement: Value::Null,
                state_bytes: 0,
                load_seconds: Vec::new(),
            });
            let pref: Vec<u32> = (0..1024).map(|i| (i % 6 + 1) as u32).collect();
            // Active A (slot 0): 8 pages (2048 tok).
            let mut a_toks = pref.clone();
            a_toks.extend(vec![9u32; 1024]);
            s.switch_slot(0).unwrap();
            s.engines.pool.reserve_slot(0, 2048, true, true).unwrap();
            s.engines.forward(&a_toks).unwrap();
            s.history = a_toks;
            s.slots[0].status = SlotStatus::Active;
            // Active B (slot 1): 4 shared pages with A + 8 private pages = 12 pages (3072 tok), turn checkpoint at 2500.
            s.switch_slot(1).unwrap();
            s.engines.pool.reserve_slot_for_share(1, 3072, 0, 4, true, true).unwrap();
            s.engines.pool.share_prefix_pages(0, 1, 4).unwrap();
            s.engines.histories[1] = pref.clone();
            s.engines.lineages[1] = s.engines.lineages[0];
            let b_tail = vec![11u32; 2048];
            s.engines.forward(&b_tail).unwrap();
            s.history = s.engines.histories[1].clone();
            s.slots[1].status = SlotStatus::Active;
            s.slots[1].planned_tokens = s.history.len();
            let b_seq_before = s.engines.pool.slot_reservation(1).admitted_seq;
            let b_ckpt_toks = s.history[..2500].to_vec();
            s.engines.ckpts[0] = Some((s.engines.lineages[1], b_ckpt_toks.clone()));
            s.checkpoints.push(Checkpoint { slot: 0, tokens: b_ckpt_toks.clone(), root: false });
            // Active C (slot 2): 8 private pages (2048 tok). Total unique = 8 + 8 + 8 = 24 / 24!
            s.switch_slot(2).unwrap();
            s.engines.pool.reserve_slot(2, 2048, true, true).unwrap();
            s.engines.forward(&vec![13u32; 2048]).unwrap();
            s.history = s.engines.histories[2].clone();
            s.slots[2].status = SlotStatus::Active;
            assert_eq!(s.engines.pool.committed_physical_pages(), 24);

            // P0-2: Active B loop/void retry re-enters `start_task_on_slot(1, ...)` hitting B's own turn checkpoint!
            let mut b_retry = b_ckpt_toks.clone();
            b_retry.extend(vec![12u32; 200]); // 2700 + 300 = 3000 <= 12 pages
            let _tb = s.start_task_on_slot(1, &b_retry, 300, &Sampling::GREEDY, 9, &mut |_, _| {}).unwrap();
            assert_eq!(s.engines.pool.slot_reservation(1).admitted_seq, b_seq_before, "active re-entry must preserve admitted_seq!");
            s.engines.pool.verify_invariants().unwrap();
            assert_eq!(s.engines.pool.committed_physical_pages(), 24);

            // P1-2: Transition B to Kept -> incoming live extension of B MUST pass `can_admit_paged_tokens`
            // (because `peek_slot_for_prompt` selects B, which keeps its 4 shared pages with Active A!).
            s.switch_slot(1).unwrap();
            s.finish_slot(1, true).unwrap();
            let mut b_live_ext = s.held_slot(1).to_vec();
            b_live_ext.extend(vec![15u32; 50]); // live extension of Kept B, total <= 12 pages
            assert!(!s.can_admit_paged(b_live_ext.len(), 100), "plain check ignores B's 4 shared pages with A");
            assert!(
                s.can_admit_paged_tokens(&b_live_ext, 100),
                "token-aware pre-admission via peek_slot_for_prompt MUST admit Kept B's live extension!"
            );
        }

        // 8. P0-2 (Round 2): Real E1 void-pass recovery through `step_task` -> `PART_LINK_VOID_SUFFIX`
        //    -> `prepare_void_retry_active_slot()` -> `start_task_on_slot()` on a full 24/24 pool
        //    (A=8, B=12 w/ 4 shared, C=8). Must preserve Full-KV shared pages & `admitted_seq`,
        //    invalidate volatile rings (forcing checkpoint restore instead of "live"), and succeed!
        {
            let mut s = Session::new(Placed {
                engines: M3bShareToy::new(3, 4096, 24, 3),
                files,
                vocabulary: 16,
                layers: 1,
                experts: 1,
                context: 4096,
                batch: 256,
                end: Vec::new(),
                turn_start: None,
                root_end: Vec::new(),
                card: Sampling::GREEDY,
                placement: Value::Null,
                state_bytes: 0,
                load_seconds: Vec::new(),
            });
            let pref: Vec<u32> = (0..1024).map(|i| (i % 6 + 1) as u32).collect();
            let mut a_toks = pref.clone();
            a_toks.extend(vec![9u32; 1024]);
            s.switch_slot(0).unwrap();
            s.engines.pool.reserve_slot(0, 2048, true, true).unwrap();
            s.engines.forward(&a_toks).unwrap();
            s.history = a_toks.clone();
            s.slots[0].status = SlotStatus::Active;
            s.slots[0].planned_tokens = a_toks.len();
            s.engines.ckpts[1] = Some((s.engines.lineages[0], a_toks[..1800].to_vec()));
            s.checkpoints.push(Checkpoint { slot: 1, tokens: a_toks[..1800].to_vec(), root: false });

            // Active B (slot 1): 4 shared pages with A + 8 private = 12 pages, checkpoint at 2500.
            s.switch_slot(1).unwrap();
            s.engines.pool.reserve_slot_for_share(1, 3072, 0, 4, true, true).unwrap();
            s.engines.pool.share_prefix_pages(0, 1, 4).unwrap();
            s.engines.histories[1] = pref.clone();
            s.engines.lineages[1] = s.engines.lineages[0];
            s.engines.forward(&vec![11u32; 1500]).unwrap(); // pos=2524
            s.history = s.engines.histories[1].clone();
            s.slots[1].status = SlotStatus::Active;
            s.slots[1].planned_tokens = s.history.len();
            let b_seq = s.engines.pool.slot_reservation(1).admitted_seq;
            let b_ckpt = s.history[..2500].to_vec();
            s.engines.ckpts[0] = Some((s.engines.lineages[1], b_ckpt.clone()));
            s.checkpoints.push(Checkpoint { slot: 0, tokens: b_ckpt.clone(), root: false });

            // Active C (slot 2): 8 private pages -> total committed = 8 + 12 + 8 - 4 = 24 / 24!
            let c_toks = vec![13u32; 2000];
            s.switch_slot(2).unwrap();
            s.engines.pool.reserve_slot(2, 2048, true, true).unwrap();
            s.engines.forward(&c_toks).unwrap();
            s.history = c_toks.clone();
            s.slots[2].status = SlotStatus::Active;
            s.slots[2].planned_tokens = c_toks.len();
            s.engines.ckpts[2] = Some((s.engines.lineages[2], c_toks[..1800].to_vec()));
            s.checkpoints.push(Checkpoint { slot: 2, tokens: c_toks[..1800].to_vec(), root: false });
            assert_eq!(s.engines.pool.committed_physical_pages(), 24);

            // 8a. P1 (Round 3): Real E1 PREFILL void-pass recovery (`PrefillState::step_pass` -> void)!
            let mut b_prompt = s.held_slot(1).to_vec();
            b_prompt.push(12);
            let mut task_b_pf = s.start_task_on_slot(1, &b_prompt, 100, &Sampling::GREEDY, 1, &mut |_, _| {}).unwrap();
            s.engines.fail_next_forward_void = true;
            let pf_err = task_b_pf.step(&mut s, StepBudget::Slice { prefill_passes: 4, decode_tokens: 0 }, &|| false, &mut |_, _| {}, &mut |_| {}, None).unwrap_err();
            assert!(pf_err.ends_with(PART_LINK_VOID_SUFFIX));
            assert!(s.slots[1].void_dirty, "E1 prefill void must mark slot void_dirty instead of hard reset");
            assert!(!s.engines.ring_valid[1], "E1 prefill void must invalidate volatile rings");
            assert_eq!(s.engines.pool.slot_reservation(1).admitted_seq, b_seq);
            s.switch_slot(1).unwrap();
            s.prepare_void_retry_active_slot();
            let restores_before_pf = s.engines.plain_restore_calls;
            let mut task_b = s.start_task_on_slot(1, &b_prompt, 100, &Sampling::GREEDY, 2, &mut |_, _| {}).unwrap();
            assert_eq!(s.engines.plain_restore_calls, restores_before_pf + 1, "prefill void retry MUST restore checkpoint in-place");
            assert!(s.engines.ring_valid[1]);
            assert!(!s.slots[1].void_dirty);
            assert_eq!(s.engines.pool.slot_reservation(1).admitted_seq, b_seq);

            // 8b. P0-2 (Round 2): Finish prefill -> Decode stage, then inject PartLink void in E1 decode!
            let out = task_b.step(&mut s, StepBudget::Slice { prefill_passes: 4, decode_tokens: 0 }, &|| false, &mut |_, _| {}, &mut |_| {}, None).unwrap();
            assert!(matches!(out, StepOutcome::Yield { phase: StepPhase::Prefill, .. }));
            s.engines.fail_next_forward_void = true;
            let err = task_b.step(&mut s, StepBudget::Passes(1), &|| false, &mut |_, _| {}, &mut |_| {}, None).unwrap_err();
            assert!(err.ends_with(PART_LINK_VOID_SUFFIX));
            assert!(s.slots[1].void_dirty, "E1 void error must mark slot void_dirty instead of hard reset");
            assert!(!s.engines.ring_valid[1], "E1 void error must invalidate volatile rings");
            assert_eq!(s.engines.pool.slot_reservation(1).admitted_seq, b_seq);

            // Worker E1 void recovery: `switch_slot` + `prepare_void_retry_active_slot` + `start_task_on_slot`!
            s.switch_slot(1).unwrap();
            s.prepare_void_retry_active_slot();
            let restores_before = s.engines.plain_restore_calls;
            let _retried_b = s.start_task_on_slot(1, &b_prompt, 100, &Sampling::GREEDY, 2, &mut |_, _| {}).unwrap();
            assert_eq!(s.engines.plain_restore_calls, restores_before + 1, "void_dirty MUST force checkpoint restore (never live)");
            assert!(s.engines.ring_valid[1], "checkpoint restore must reload rings");
            assert!(!s.slots[1].void_dirty);
            assert_eq!(s.engines.pool.slot_reservation(1).admitted_seq, b_seq);
            s.engines.pool.verify_invariants().unwrap();

            // 9. P0-2 (Round 2): Real E2 batch void-pass recovery (`step_batch_decode_round` -> void on [A, B, C])!
            let mut a_p = a_toks.clone();
            a_p.push(5);
            let mut ta = s.start_task_on_slot(0, &a_p, 10, &Sampling::GREEDY, 3, &mut |_, _| {}).unwrap();
            let _ = ta.step(&mut s, StepBudget::Slice { prefill_passes: 4, decode_tokens: 0 }, &|| false, &mut |_, _| {}, &mut |_| {}, None).unwrap();
            let mut tb = s.start_task_on_slot(1, &b_prompt, 100, &Sampling::GREEDY, 4, &mut |_, _| {}).unwrap();
            let _ = tb.step(&mut s, StepBudget::Slice { prefill_passes: 4, decode_tokens: 0 }, &|| false, &mut |_, _| {}, &mut |_| {}, None).unwrap();
            let mut c_p = c_toks.clone();
            c_p.push(6);
            let mut tc = s.start_task_on_slot(2, &c_p, 10, &Sampling::GREEDY, 5, &mut |_, _| {}).unwrap();
            let _ = tc.step(&mut s, StepBudget::Slice { prefill_passes: 4, decode_tokens: 0 }, &|| false, &mut |_, _| {}, &mut |_| {}, None).unwrap();

            s.engines.fail_next_batch_void = true;
            let never = || false;
            let mut emit_a = |_: u32| {};
            let mut emit_b = |_: u32| {};
            let mut emit_c = |_: u32| {};
            let mut batch_entries = vec![
                BatchDecodeEntry { task: &mut ta, cancelled: &never, emit: &mut emit_a, constraint: None },
                BatchDecodeEntry { task: &mut tb, cancelled: &never, emit: &mut emit_b, constraint: None },
                BatchDecodeEntry { task: &mut tc, cancelled: &never, emit: &mut emit_c, constraint: None },
            ];
            let batch_out = s.step_batch_decode_round(&mut batch_entries).unwrap();
            assert!(batch_out.iter().all(|o| matches!(o, BatchTaskOutcome::Failed(e) if e.ends_with(PART_LINK_VOID_SUFFIX))));
            for slot in 0..3 {
                assert!(s.slots[slot].void_dirty, "E2 batch void must mark slot {slot} void_dirty");
                assert_eq!(s.slots[slot].status, SlotStatus::Active, "E2 batch void must keep slot {slot} Active");
                assert!(!s.engines.ring_valid[slot]);
            }
            // Recover all 3 slots through the worker's exact E2 void retry sequence!
            for (slot, prompt, rem) in [(0usize, &a_p, 10usize), (1, &b_prompt, 100), (2, &c_p, 10)] {
                s.switch_slot(slot).unwrap();
                s.prepare_void_retry_active_slot();
                let _ = s.start_task_on_slot(slot, prompt, rem, &Sampling::GREEDY, 9, &mut |_, _| {}).unwrap();
                assert!(!s.slots[slot].void_dirty);
                assert!(s.engines.ring_valid[slot]);
            }
            assert_eq!(s.engines.pool.slot_reservation(1).admitted_seq, b_seq);
            s.engines.pool.verify_invariants().unwrap();
        }

        // 10. P1 (Round 2): Post-resume tighten at a mid-page shared boundary MUST retain +1 CoW page!
        //     Scenario (24-page pool): Kept A=8 pages (root=1100, turn=1800), Active B shares 7 pages
        //     from A's turn (need=12). New 8-page request on A branches from root=1100 (4 full pages +
        //     76 rows on SHARED page 4). Tighten MUST keep `future == 4` (NOT 3), reject a 9-page
        //     request D, admit an 8-page request D, and let A's first CoW write at 1100 succeed!
        {
            let mut s = Session::new(Placed {
                engines: M3bShareToy::new(3, 4096, 24, 2),
                files,
                vocabulary: 16,
                layers: 1,
                experts: 1,
                context: 4096,
                batch: 256,
                end: Vec::new(),
                turn_start: None,
                root_end: Vec::new(),
                card: Sampling::GREEDY,
                placement: Value::Null,
                state_bytes: 0,
                load_seconds: Vec::new(),
            });
            let root_toks: Vec<u32> = (0..1100).map(|i| (i % 7 + 1) as u32).collect();
            let mut turn_toks = root_toks.clone();
            turn_toks.extend(vec![8u32; 700]); // 1800 tok -> 8 pages (0..7 full, page 7 partial)
            s.switch_slot(0).unwrap();
            s.engines.pool.reserve_slot(0, 2048, true, true).unwrap();
            s.engines.forward(&turn_toks).unwrap();
            s.history = turn_toks.clone();
            s.engines.ckpts[0] = Some((s.engines.lineages[0], root_toks.clone()));
            s.checkpoints.push(Checkpoint { slot: 0, tokens: root_toks.clone(), root: true });
            s.engines.ckpts[1] = Some((s.engines.lineages[0], turn_toks.clone()));
            s.checkpoints.push(Checkpoint { slot: 1, tokens: turn_toks.clone(), root: false });
            s.finish_slot(0, true).unwrap(); // Kept A: 8 pages (0..7)

            // Active B (slot 1): shares 7 full pages (0..7) from A, needs 12 pages total (future=5).
            s.switch_slot(1).unwrap();
            s.engines.pool.reserve_slot_for_share(1, 3072, 0, 7, true, true).unwrap();
            s.engines.pool.share_prefix_pages(0, 1, 7).unwrap();
            s.engines.histories[1] = turn_toks[..1792].to_vec();
            s.engines.lineages[1] = s.engines.lineages[0];
            s.history = s.engines.histories[1].clone();
            s.slots[1].status = SlotStatus::Active;
            s.slots[1].planned_tokens = 1792;

            // Request on A branching from root=1100 needing 8 pages (2048 tokens).
            let mut a_branch = root_toks.clone();
            a_branch.extend(vec![14u32; 100]); // 1200 + 840 + 1 <= 2048 -> 8 pages
            let _ta = s.start_task_on_slot(0, &a_branch, 840, &Sampling::GREEDY, 1, &mut |_, _| {}).unwrap();
            // After restore(root=1100): A has 5 shared pages (0..4); page 4 is SHARED with B!
            // Keep=4 full pages => A MUST reserve `future = 8 - 4 = 4` (for CoW page 4 + fresh 5,6,7),
            // total committed = 7 (unique) + 5 (B future) + 4 (A future) = 16 / 24!
            assert_eq!(s.engines.pool.slot_reservation(0).future_pages, 4, "tighten MUST retain +1 CoW page for shared page 4!");
            assert_eq!(s.engines.pool.committed_physical_pages(), 16);
            // 9-page request D (16 + 9 = 25 > 24) MUST be rejected!
            assert!(!s.can_admit_paged_tokens(&vec![15u32; 2200], 100));
            // 8-page request D (16 + 8 = 24 <= 24) fits on slot 2!
            let d_toks = vec![15u32; 1900];
            assert!(s.can_admit_paged_tokens(&d_toks, 100));
            let _td = s.start_task_on_slot(2, &d_toks, 100, &Sampling::GREEDY, 2, &mut |_, _| {}).unwrap();
            assert_eq!(s.engines.pool.committed_physical_pages(), 24);
            // Now A's very first write at pos=1100 triggers CoW on shared page 4 -> MUST succeed (never reservation exceeded)!
            s.switch_slot(0).unwrap();
            s.engines.forward(&vec![14u32; 100]).unwrap();
            s.engines.pool.verify_invariants().unwrap();
        }
    }
}
