//! The worker's side of a bundle read on demand ([`straydog_engine::pinned`]): the architecture the
//! bundle's pins name (DeepSeek-V4.1) places its engines into a served session, the
//! tokenizer and chat template come from the model's pinned resources (else the GGUF's own
//! metadata), and the request loop of [`crate::worker`] runs over it.

use std::collections::VecDeque;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc};
use std::time::{Duration, Instant};

use serde_json::{json, Value};
use straydog_engine::arch::served::{
    BatchDecodeEntry, BatchTaskOutcome, Engines, ParallelMode, Session, SessionTask, Settings, SlotLayout, StepBudget,
    StepOutcome, StepPhase, VisionInput, Warmed, DEFAULT_DECODE_QUANTUM, PART_LINK_VOID_SUFFIX,
};
use straydog_engine::arch::deepseek41;
use straydog_engine::bundle;
use straydog_engine::chat::{self, ChatTemplate};
use straydog_engine::constraint::{Constraint, TokenBytes};
use straydog_engine::reply::THINK_CLOSE;
use straydog_engine::pyjson;
use straydog_engine::sampling::Sampling;
use straydog_engine::text::Text;

use crate::images;
use crate::loop_guard::{self, LoopGuard, Seen};
use crate::worker::{
    apply_kept_result, check_kept_needed, engine_failed, engine_lost, gpu_info_or_null, loop_guarding, refused,
    rejected, serve_sink, session_lost, ErrorClass, Failure, JobTracker, Output, Plan, WorkerArgs, WorkerSink,
    KEPT_INTER_CHUNK_PATIENCE, KEPT_PATIENCE, LOOPS_ENDING,
};

/// Architecture profile for on-demand models: centralizes every architecture-specific hook so
/// adding a new model causes the compiler to point out every required branch exhaustively.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum OnDemandArch {
    DeepSeek,
    Inkling,
    NemoChonk,
    MuseGlimmer,
}

impl OnDemandArch {
    fn from_name(architecture: &str) -> Result<Self, String> {
        match architecture {
            "deepseek41" => Ok(Self::DeepSeek),
            straydog_engine::arch::inkling2::ARCHITECTURE => Ok(Self::Inkling),
            straydog_engine::arch::nemochonk::ARCHITECTURE => Ok(Self::NemoChonk),
            straydog_engine::arch::muse_glimmer::ARCHITECTURE => Ok(Self::MuseGlimmer),
            other => Err(format!("no engine for the {other} architecture")),
        }
    }

    fn uses_auto_batch(self) -> bool {
        !matches!(self, Self::Inkling)
    }

    fn needs_vision_warmup(self) -> bool {
        matches!(self, Self::Inkling)
    }

    fn warm_prompt(self) -> &'static [u32] {
        match self {
            // Warm 16 tokens so BLAS GEMM and BLAS-Flash-GQA kernels compile at startup even with --draft-max 0.
            Self::MuseGlimmer => &[0, 1000, 2000, 3000, 0, 1000, 2000, 3000, 0, 1000, 2000, 3000, 0, 1000, 2000, 3000],
            Self::DeepSeek | Self::Inkling | Self::NemoChonk => &[0, 1000, 2000, 3000],
        }
    }

    fn media_marker_parts(self) -> bool {
        matches!(self, Self::NemoChonk)
    }

    /// Inkling never retries a void pass, so its live held prefix is safe to skip; other engines
    /// skip only images covered by a checkpoint.
    fn uses_held_prefix_for_images(self) -> bool {
        matches!(self, Self::Inkling)
    }

    fn push_template_variables(self, body: &pyjson::Value, variables: &mut Vec<(&'static str, pyjson::Value)>) -> Result<(), String> {
        use pyjson::Value as Py;
        match self {
            Self::DeepSeek => {
                // As a budget in 1..100 (low 50, medium 62, high 75, max 100), which every DeepSeek-V4.1
                // template takes (the GSQ-RCO bundle's knows no "medium"); it refuses others.
                let effort = match body.get("reasoning_effort") {
                    None | Some(Py::Null) => Py::Int(75),
                    Some(Py::Str(level)) => match level.as_str() {
                        "low" => Py::Int(50),
                        "medium" => Py::Int(62),
                        "high" => Py::Int(75),
                        "max" => Py::Int(100),
                        _ => Py::Str(level.clone()),
                    },
                    Some(effort @ Py::Int(_)) => effort.clone(),
                    Some(_) => return Err("invalid Straydog reasoning effort".into()),
                };
                variables.push(("reasoning_effort", effort));
            }
            Self::NemoChonk => {
                // NemoChonk's chat template expects bos_token, eos_token, and reasoning_effort in ["low", "high", "max"].
                variables.push(("bos_token", Py::Str("<s>".into())));
                variables.push(("eos_token", Py::Str("</s>".into())));
                let effort = match body.get("reasoning_effort") {
                    None | Some(Py::Null) => "high",
                    Some(Py::Str(level)) => match level.as_str() {
                        "none" | "off" | "minimal" | "low" => "low",
                        "medium" | "high" => "high",
                        "max" | "xhigh" => "max",
                        _ => return Err("invalid Straydog reasoning effort".into()),
                    },
                    Some(_) => return Err("invalid Straydog reasoning effort".into()),
                };
                variables.push(("reasoning_effort", Py::Str(effort.into())));
            }
            Self::MuseGlimmer => {
                // Muse-Glimmer's chat template expects bos_token and reasoning_effort in ["low", "medium", "high", "xhigh"].
                variables.push(("bos_token", Py::Str("<|begin_of_text|>".into())));
                let effort = match body.get("reasoning_effort") {
                    None | Some(Py::Null) => "xhigh",
                    Some(Py::Str(level)) => match level.as_str() {
                        "none" | "off" | "minimal" | "low" => "low",
                        "medium" => "medium",
                        "high" => "high",
                        "max" | "xhigh" => "xhigh",
                        _ => return Err("invalid Straydog reasoning effort".into()),
                    },
                    Some(_) => return Err("invalid Straydog reasoning effort".into()),
                };
                variables.push(("reasoning_effort", Py::Str(effort.into())));
            }
            Self::Inkling => {
                // Inkling-2-Mini's template takes the level by its own name (none, minimal, low, medium, high, xhigh).
                match body.get("reasoning_effort") {
                    None | Some(Py::Null) => {}
                    Some(level @ Py::Str(_)) => variables.push(("reasoning_effort", level.clone())),
                    Some(_) => return Err("invalid Straydog reasoning effort".into()),
                }
            }
        }
        Ok(())
    }

    fn rewrite_image_prompt(self, prompt: String) -> Result<String, String> {
        match self {
            Self::Inkling => images::inkling_prompt(&prompt),
            Self::MuseGlimmer => Ok(images::muse_prompt(&prompt)),
            Self::NemoChonk => Ok(images::nemo_prompt(&prompt)),
            Self::DeepSeek => Ok(prompt),
        }
    }

    fn prepare_image(self, bytes: &[u8]) -> Result<images::Image, String> {
        match self {
            Self::Inkling => images::prepare_inkling(bytes),
            Self::MuseGlimmer => images::prepare_muse(bytes),
            Self::NemoChonk => images::prepare_nemo(bytes),
            Self::DeepSeek => images::prepare(bytes),
        }
    }

    fn close_tag(self) -> &'static str {
        match self {
            Self::NemoChonk => "[/THINK]",
            Self::DeepSeek | Self::Inkling | Self::MuseGlimmer => THINK_CLOSE,
        }
    }

    /// Control tokens forwarded as dedicated worker events (`(event_name, [(token_id, tag, kind)])`).
    fn control_tokens(self, text: &Text, any_close: Option<u32>) -> Option<(&'static str, Vec<(Option<u32>, &'static str, &'static str)>)> {
        match self {
            Self::NemoChonk => Some((
                "nemo_control",
                vec![
                    (text.added_token("[THINK]"), "[THINK]", "think_open"),
                    (any_close, "[/THINK]", "think_close"),
                    (text.added_token("[TOOL_CALLS]"), "[TOOL_CALLS]", "tool_calls"),
                    (text.added_token("[CALL_ID]"), "[CALL_ID]", "call_id"),
                    (text.added_token("[ARGS]"), "[ARGS]", "args"),
                ],
            )),
            Self::MuseGlimmer => Some((
                "muse_control",
                vec![
                    (text.added_token("<|start|>"), "<|start|>", "start"),
                    (text.added_token("<|message|>"), "<|message|>", "message"),
                    (text.added_token("<|eom|>"), "<|eom|>", "eom"),
                    (text.added_token("<|eot|>"), "<|eot|>", "eot"),
                ],
            )),
            Self::DeepSeek | Self::Inkling => None,
        }
    }

    fn places_kind(self, text: &Text, think_close: Option<u32>, any_close: Option<u32>) -> PlacesKind {
        match self {
            Self::Inkling => PlacesKind::Inkling {
                think_open: text.added_token(INKLING_THINK_OPEN),
                tool_open: text.added_token(INKLING_TOOL_OPEN),
                text_open: text.added_token(INKLING_TEXT_OPEN),
                end_message: text.added_token(INKLING_END_MESSAGE),
            },
            Self::NemoChonk => PlacesKind::NemoChonk {
                think_open: text.added_token("[THINK]"),
                think_close: any_close,
                tool_open: text.added_token("[TOOL_CALLS]"),
                eos: text.added_token("</s>"),
            },
            Self::MuseGlimmer => PlacesKind::MuseGlimmer {
                start: text.added_token("<|start|>"),
                message: text.added_token("<|message|>"),
                eom: text.added_token("<|eom|>"),
                eot: text.added_token("<|eot|>"),
            },
            Self::DeepSeek => PlacesKind::DeepSeek { reasoning_close: think_close },
        }
    }

    /// Whether a second reasoning-close token ends a thinking reply in `generate_guarded`.
    fn ends_on_second_close(self) -> bool {
        matches!(self, Self::DeepSeek | Self::NemoChonk)
    }
}

/// The model and its template, on the thread that made them: the engines hold device state that
/// stays on one thread.
struct Loaded<E: Engines> {
    model: Session<E>,
    template: ChatTemplate,
    arch: OnDemandArch,
    /// The span rows of the images encoded last (by their bytes' digest), newest last, with each one's shape: a
    /// conversation sends its images again with every turn.
    encoded: Vec<([u8; 32], Arc<Vec<f32>>, images::Shape)>,
}

/// Bytes of image rows kept for the turns after ([`Loaded::encoded`]): ~30 screenshots (a
/// 1440x900 one is ~740 positions of DeepSeek-V4.1-Flash's 5120 values, ~15 MB). At 64 MiB an
/// agent's nine screenshots evicted each other in turn (each request sends them all, in order)
/// and every request encoded all nine again, 2.7-2.9 s of each wait.
const ENCODED_BYTES: usize = 512 << 20;

/// How an architecture's engines are placed.
type Place<E> = fn(&Path, bundle::Id, &Path, &Settings, &(dyn Fn(&str, u64, u64) + Sync)) -> Result<Session<E>, String>;

/// A request for the model's thread.
enum Job {
    Run { id: String, body: pyjson::Value, cancel: Arc<AtomicBool>, started: Instant },
    WarmState { id: String },
    Warm(Value),
    /// The kept conversation's state at a stop (`--keep-conversation`), within so many bytes.
    ConversationState { id: String, limit: u64 },
    /// The system block's state, optionally pinned to a specific root `digest`.
    PrefixState { id: String, digest: Option<String> },
    /// A system block's state an earlier start saved, taken as a root checkpoint (`Session::import_root`); the seconds the server took
    /// to read it, and when its frame came.
    Prefix(Vec<u8>, f64, Instant),
    /// A chunk arrived for an in-flight kept conversation transfer (resets timeout to inter-chunk 30 s).
    ConversationChunk { for_id: Option<String>, arrived_at: Instant },
    /// Kept conversation transfer completed or failed; resumes any matching [`WaitingKept`] request.
    ConversationReady { for_id: Option<String>, result: Result<(Vec<u8>, f64), String> },
}

/// Phase A/B validated request ready for Phase C execution (either immediately or after
/// `WaitingState` receives a kept conversation from the runtime).
struct PreparedRun {
    ids: Vec<u32>,
    spans: Vec<(usize, usize)>,
    images: Vec<images::Image>,
    encode_seconds: f64,
    thinking: bool,
    max_new: usize,
    sampling: Sampling,
    seed: u64,
    initial_constraint: Option<Constraint>,
    /// Snapshot of `Session::held_slot(slot)` at prepare time so `WaitingKept` can detect if
    /// another request mutated `held` while parked and re-align `ids`/`spans` cleanly before execution.
    held_len: usize,
    held_digest: String,
    /// True when a `FixedSplit` layout received a prompt+output exceeding `slot_context` but within
    /// full `context` (must wait until all active slots finish, then run in combined single mode).
    needs_combined: bool,
}

/// Request queued on the model thread waiting for an S1 slot (when `effective_parallel` shrunk
/// or while waiting for `FixedSplit` combined single-request mode).
struct QueuedRun {
    id: String,
    body: pyjson::Value,
    prepared: PreparedRun,
    cancel: Arc<AtomicBool>,
    started: Instant,
    kept_seconds: Option<f64>,
}

/// Active concurrent S1 session driven across `StepBudget::Tokens(quantum)` timeslices.
struct ActiveTask<'t> {
    id: String,
    slot: usize,
    combined_single: bool,
    body: pyjson::Value,
    cancel: Arc<AtomicBool>,
    started: Instant,
    encode_seconds: f64,
    image_seconds: f64,
    kept_seconds: Option<f64>,
    prompt_len: usize,
    image_count: usize,
    images_spans: Vec<(usize, Arc<Vec<f32>>)>,
    sampling: Sampling,
    seed: u64,
    thinking: bool,
    think_close: Option<u32>,
    any_close: Option<u32>,
    control_tokens: Option<(&'static str, Vec<(Option<u32>, &'static str, &'static str)>)>,
    stream: Option<straydog_engine::text::Detokenizer<'t>>,
    generated: usize,
    first_text: Option<f64>,
    decode_error: Option<Failure>,
    guarded: GuardedState,
    places: ReplyPlaces,
    answered: usize,
    found_loop: Option<(usize, usize)>,
    closed_again: bool,
    void_retried: bool,
    session_task: SessionTask,
    first_metrics: Option<serde_json::Map<String, Value>>,
    total_decode_seconds: f64,
    total_decode_forward: u64,
    total_decode_passes: u64,
    total_draft: u64,
    total_accepted: u64,
    total_engine_draft: u64,
    total_engine_accepted: u64,
    total_marks: u64,
    total_mark_seconds: f64,
}

/// Decode timeslice quantum in emitted tokens when multiple S1 sessions run concurrently
/// (`STRAYDOG_DECODE_QUANTUM`, default 48 tokens ≈ 0.7-1.0 s on DS41).
fn decode_quantum() -> usize {
    std::env::var("STRAYDOG_DECODE_QUANTUM")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .map_or(DEFAULT_DECODE_QUANTUM, |n| n.clamp(1, 1024))
}

/// Phase 3 DS41 prefill arena & preemption policy (Design §7.2).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ArenaPolicy {
    /// Policy A: yield after every 1 prefill pass and hold the reclaimed prefill arena across
    /// interleaved decode quantums while concurrent prefill + decode are both active.
    Hold,
    /// Policy B: execute up to `passes` consecutive prefill passes before yielding to decode,
    /// restoring the prefill arena on switch so decode uses full VRAM expert slots.
    Hysteresis(usize),
    /// Control baseline: yield after every 1 prefill pass and restore the arena on switch.
    Release,
}

impl ArenaPolicy {
    fn prefill_passes(self) -> usize {
        match self {
            Self::Hysteresis(k) => k.max(1),
            Self::Hold | Self::Release => 1,
        }
    }

    fn holds_arena(self) -> bool {
        matches!(self, Self::Hold)
    }

    fn as_str(self) -> String {
        match self {
            Self::Hold => "hold".into(),
            Self::Hysteresis(k) => format!("hysteresis:{k}"),
            Self::Release => "release".into(),
        }
    }
}

fn parse_arena_policy(raw: Option<&str>) -> ArenaPolicy {
    let Some(val) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return ArenaPolicy::Hold;
    };
    let lower = val.to_ascii_lowercase();
    if lower == "hold" {
        ArenaPolicy::Hold
    } else if lower == "release" {
        ArenaPolicy::Release
    } else if lower == "hysteresis" {
        ArenaPolicy::Hysteresis(2)
    } else if let Some(rest) = lower.strip_prefix("hysteresis:") {
        let k = rest.trim().parse::<usize>().ok().map_or(2, |n| n.clamp(1, 8));
        ArenaPolicy::Hysteresis(k)
    } else {
        eprintln!("WARN Straydog: ignoring unknown STRAYDOG_DS41_ARENA_POLICY={val:?} (expected hold, hysteresis[:K], or release)");
        ArenaPolicy::Hold
    }
}

fn arena_policy() -> ArenaPolicy {
    parse_arena_policy(std::env::var("STRAYDOG_DS41_ARENA_POLICY").ok().as_deref())
}

fn sync_arena_hold<E: Engines>(model: &mut Session<E>, held: &mut bool, want: bool) {
    if *held == want {
        return;
    }
    match model.set_hold_prefill_arena(want) {
        Ok(()) => *held = want,
        Err(err) => eprintln!("WARN Straydog: set_hold_prefill_arena({want}) failed: {err}"),
    }
}

fn task_step_budget(phase: Option<StepPhase>, active_len: usize, quantum: usize, policy: ArenaPolicy) -> StepBudget {
    if phase == Some(StepPhase::Prefill) {
        // Solo task: yield after each prefill pass so a newly arriving 2nd request is admitted at
        // the very next pass boundary (zero slot switch if none arrives), then run full `quantum`.
        // Concurrent tasks: honor `policy.prefill_passes()` and yield after emitting token 1 so
        // waiting tasks get low-latency turns instead of waiting for a full 48-token burst.
        let prefill_passes = if active_len > 1 { policy.prefill_passes() } else { 1 };
        let decode_tokens = if active_len > 1 { 1 } else { quantum };
        StepBudget::Slice { prefill_passes, decode_tokens }
    } else {
        StepBudget::Tokens(quantum)
    }
}

/// Request parked in `WaitingState` while the runtime reads and streams a kept conversation file,
/// freeing the model thread to serve other requests in the meantime.
struct WaitingKept {
    id: String,
    body: pyjson::Value,
    prepared: PreparedRun,
    cancel: Arc<AtomicBool>,
    started: Instant,
    slot: usize,
    requested_at: Instant,
    first_chunk_seen: bool,
    last_chunk_at: Instant,
}

/// Warm-up experts started per step while the model is idle (a step every millisecond), and
/// the reads (one per device of an expert) at most on their way: enough to keep the drive's
/// sixteen bulk reads busy (~300 MB queued); a request's reads go ahead of them.
const WARM_STEP: usize = 64;
const WARM_IN_FLIGHT: usize = 64;
/// How often the machine's available memory is looked at while no request comes (the served model's `tend_memory`).
const MEMORY_LOOK: std::time::Duration = std::time::Duration::from_secs(10);
/// Maximum deferral for background warm-up steps under sustained load (Design §6.3).
const WARM_MAX_DEFER: std::time::Duration = std::time::Duration::from_secs(30);
/// Maximum deferral before running a bounded `make_room` burst under sustained load (Design §6.3).
const MAKE_ROOM_MAX_DEFER: std::time::Duration = std::time::Duration::from_secs(30);
/// Maximum wall time spent per `make_room` boundary burst under sustained load (Design §6.3).
const MAKE_ROOM_BUDGET: std::time::Duration = std::time::Duration::from_millis(20);

/// Where a span of a warm-up (`elapsed`, from the readers' totals `at` to now) spent its time: the readers' bytes and their rate, the drive's
/// reads in flight on average (of the sixteen the shared readers admit) and the checks', and the time it stood `paused` for requests and for
/// making room. A start's warm-up reads ~138 GB back from the drive (the 101 GiB host tier lives in the process alone): 39-57 s at 2.4-3.5
/// GB/s where the drive's direct reads give 4.3-4.5 (two R9700s, 2026-11-19), and requests meanwhile read their misses from the drive too.
fn reads_note(at: (u64, u64, u64, u64), elapsed: std::time::Duration, paused: std::time::Duration) -> String {
    let now = straydog_engine::experts::reader_totals();
    let (reads, bytes, read_ns, verify_ns) = (now.0 - at.0, now.1 - at.1, now.2 - at.2, now.3 - at.3);
    let seconds = elapsed.as_secs_f64().max(1e-9);
    format!("the readers {reads} reads, {:.1} GB, {:.2} GB/s; the drive's reads in flight {:.1} on average, the checks {:.1}; paused {:.1} s for \
             requests and making room", bytes as f64 / 1e9, bytes as f64 / 1e9 / seconds, read_ns as f64 / 1e9 / seconds,
            verify_ns as f64 / 1e9 / seconds, paused.as_secs_f64())
}

/// Where a warm-up's steps went (the served model's `warm_waits`): of those with experts to read, the share
/// that found the reads in flight at their most (the drive's pace) and the share that found no room for the next (the host tier still
/// being pinned, or no slot free).
fn waits_note((steps, full, roomless): (usize, usize, usize)) -> String {
    let share = |part: usize| 100.0 * part as f64 / steps.max(1) as f64;
    format!("of {steps} steps with experts to read, {:.0}% found the reads at their most, {:.0}% no room", share(full), share(roomless))
}

/// Non-blocking sink from the lock-free stdin reader to the on-demand model thread.
struct OnDemandSink(mpsc::Sender<Job>);

impl WorkerSink for OnDemandSink {
    fn chat(&self, id: String, body: pyjson::Value, cancel: Arc<AtomicBool>, started: Instant) -> Result<(), String> {
        self.0.send(Job::Run { id, body, cancel, started }).map_err(|_| "the Straydog model thread has stopped".into())
    }
    fn warm_state(&self, id: String) -> Result<(), String> {
        self.0.send(Job::WarmState { id }).map_err(|_| "the Straydog model thread has stopped".into())
    }
    fn warm(&self, state: Value) -> Result<(), String> {
        self.0.send(Job::Warm(state)).map_err(|_| "the Straydog model thread has stopped".into())
    }
    fn prefix_state(&self, id: String, digest: Option<String>) -> Result<(), String> {
        self.0.send(Job::PrefixState { id, digest }).map_err(|_| "the Straydog model thread has stopped".into())
    }
    fn conversation_state(&self, id: String, limit: u64) -> Result<(), String> {
        self.0.send(Job::ConversationState { id, limit }).map_err(|_| "the Straydog model thread has stopped".into())
    }
    fn prefix(&self, state: Vec<u8>, read_seconds: f64, arrived: Instant) -> Result<(), String> {
        if self.0.send(Job::Prefix(state, read_seconds, arrived)).is_err() {
            eprintln!("Straydog prefix: not restored (the model thread has stopped)");
        }
        Ok(())
    }
    fn conversation_chunk(&self, for_id: Option<String>, arrived_at: Instant) {
        let _ = self.0.send(Job::ConversationChunk { for_id, arrived_at });
    }
    fn conversation_ready(&self, for_id: Option<String>, result: Result<(Vec<u8>, f64), String>) {
        let _ = self.0.send(Job::ConversationReady { for_id, result });
    }
}

fn failure_event(id: &str, failure: Failure) -> Value {
    let fatal = failure.fatal || failure.class == ErrorClass::EngineLost;
    let mut event = json!({
        "id": id,
        "event": "error",
        "message": failure.message.chars().take(500).collect::<String>(),
        "fatal": fatal,
    });
    if let Some(kind) = failure.kind.filter(|_| !fatal) {
        event["kind"] = kind.into();
    }
    event
}

fn cancelled_done(id: &str, prompt_tokens: usize, encode_seconds: f64) -> Value {
    json!({
        "id": id,
        "event": "done",
        "finish_reason": "cancelled",
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": 0,
            "total_tokens": prompt_tokens,
            "cached_tokens": 0,
        },
        "timings": {"encode_seconds": encode_seconds},
    })
}

#[allow(clippy::too_many_arguments)]
fn execute_and_finish<E: Engines>(
    served: &mut Loaded<E>,
    text: &Text,
    output: &Output,
    tracker: &JobTracker,
    id: &str,
    body: &pyjson::Value,
    prepared: PreparedRun,
    cancel: &AtomicBool,
    started: Instant,
    kept_seconds: Option<f64>,
) -> bool {
    let _running = straydog_engine::banks::RequestRunning::begin();
    let outcome = served.execute_run(text, output, id, body, prepared, cancel, started, kept_seconds);
    let mut terminal = match outcome {
        Ok(done) => done,
        Err(failure) => {
            if failure.class != ErrorClass::Rejected {
                served.model.reset();
            }
            failure_event(id, failure)
        }
    };
    let ok = terminal["event"] == "done";
    if ok {
        terminal["pressure"] = tracker.pressure_str().into();
    }
    tracker.finish(id);
    output.send(&terminal);
    ok
}

pub(crate) fn main(args: &WorkerArgs, plan: &Plan, output: Output, report: &(dyn Fn(&str, u64, u64) + Sync)) -> Result<(), String> {
    let architecture = bundle::architecture_of(args.bundle()?)?;
    let arch = OnDemandArch::from_name(&architecture)?;
    // (an adapter is never left out unsaid: only Muse-Glimmer's engine applies them, every other refuses one)
    if args.lora.len() != args.lora_strength.len() {
        return Err("each LoRA adapter takes one strength".into());
    }
    if !args.lora.is_empty() && arch != OnDemandArch::MuseGlimmer {
        return Err(format!("the {architecture} engine applies no LoRA adapter"));
    }
    match arch {
        OnDemandArch::DeepSeek => run::<deepseek41::serve::Engines>(args, plan, output, report, deepseek41::serve::place),
        OnDemandArch::Inkling => run::<straydog_engine::arch::inkling2::Engines>(args, plan, output, report, straydog_engine::arch::inkling2::place),
        OnDemandArch::NemoChonk => run::<straydog_engine::arch::nemochonk::serve::Engines>(
            args, plan, output, report, straydog_engine::arch::nemochonk::serve::place,
        ),
        OnDemandArch::MuseGlimmer => run::<straydog_engine::arch::muse_glimmer::serve::Engines>(
            args, plan, output, report, straydog_engine::arch::muse_glimmer::serve::place,
        ),
    }
}

fn run<E: Engines + 'static>(args: &WorkerArgs, plan: &Plan, output: Output, report: &(dyn Fn(&str, u64, u64) + Sync),
                             place: Place<E>) -> Result<(), String> {
    let data_dir = args.data_dir.as_deref().ok_or("a bundle read on demand needs its data directory (the verity trees)")?;
    let host_memory_bytes = if args.host_memory_bytes > 0 { args.host_memory_bytes } else { straydog_engine::host::host_memory_bytes() };
    let arch = OnDemandArch::from_name(&bundle::architecture_of(args.bundle()?)?)?;
    let settings = Settings {
        devices: args.devices.clone(),
        split_mode: plan.split,
        vram_bytes: plan.budgets.clone(),
        context: args.context,
        // (0: the architecture's own choice, from the memory it has)
        batch: if args.prefill_batch_size == "auto" && arch.uses_auto_batch() {
            0
        } else {
            plan.batch
        },
        host_expert_bytes: args.host_expert_bytes,
        host_memory_bytes,
        row_cache_bytes: args.row_cache_bytes.unwrap_or(straydog_engine::rows::DEFAULT_CACHE_BYTES),
        half_gemm: args.gemm == "fp16",
        drafts: !args.no_drafts,
        draft_max: args.speculative,
        drafter: args.drafter.clone(),
        mmproj: args.mmproj.clone(),
        lora: args.lora.iter().cloned().zip(args.lora_strength.iter().copied()).collect(),
        parallel: ParallelMode::parse(&args.parallel)?,
    };
    let (jobs, queue) = mpsc::channel::<Job>();
    let (loaded, ready) = mpsc::channel::<Result<(Value, Arc<Text>), String>>();
    let tracker = JobTracker::new();
    let model_output = output.clone();
    let model_tracker = Arc::clone(&tracker);
    let result = std::thread::scope(|scope| {
        scope.spawn(move || {
            let _panic_guard = crate::worker::ModelThreadGuard::new(Arc::clone(&model_tracker), model_output.clone());
            // (the kernel's reclaiming from here to the warm-up's end; the memory as the start found it is the worker's first line)
            let memory_at_start = straydog_engine::host::reclaim_counts();
            let initialized = load(args, data_dir, &settings, report, place).and_then(|(served, frame, text)| {
                #[cfg(windows)]
                if plan.startup_vram_reduced() {
                    // lend_spare adds expert slots within each Backend's existing cap. Read that
                    // enforced cap after warm-up; an expert-parallel group can use its least budget.
                    let actual = served.model.engines.gpus().into_iter()
                        .map(|gpu| gpu.memory().map(|(_, budget)| (gpu.ordinal, budget)))
                        .collect::<Result<Vec<_>, String>>()?;
                    plan.report_startup_vram(&actual)?;
                }
                Ok((served, frame, text))
            });
            let (mut served, text) = match initialized {
                Ok((served, frame, text)) => {
                    let _ = loaded.send(Ok((frame, Arc::clone(&text))));
                    (served, text)
                }
                Err(error) => {
                    let _ = loaded.send(Err(plan.startup_error(error)));
                    return;
                }
            };
            // (Inkling-2-Mini's vision tower once, at the first moment no job waits: a device's first encode loads its products' kernels,
            //  0.44 s of a 1280x800 screenshot's on an RTX 5070 Ti after a restart and 3.83 s with the driver's cache cold, 0.16 s after.
            //  An 80x80 image's encode loads the same ones; run between jobs, it keeps no text request or restore waiting)
            let mut vision_cold = served.arch.needs_vision_warmup() && served.model.engines.vision();
            // Between requests, the stores make room for the next prefill a few write-backs at a
            // time (and copy the checkpoints a request took); an earlier run's experts come back a
            // few reads at a time, then the free slots fill, in the time that leaves.
            let mut warming: Option<Instant> = None;
            let mut listed: Option<Instant> = None;
            let mut rooming = false;
            let mut waiting_kept: Vec<WaitingKept> = Vec::new();
            let mut deferred_jobs: VecDeque<Job> = VecDeque::new();
            let mut active_tasks: Vec<ActiveTask> = Vec::new();
            let mut queued_runs: VecDeque<QueuedRun> = VecDeque::new();
            let mut rr_cursor: usize = 0;
            let quantum = decode_quantum();
            // STRAYDOG_DS41_ARENA_POLICY applies strictly to DeepSeek-V4.1; other architectures
            // always yield after 1 prefill pass without arena holding (Phase 3 P2-7).
            let policy = if arch == OnDemandArch::DeepSeek {
                arena_policy()
            } else {
                ArenaPolicy::Release
            };
            let mut arena_held = false;
            let multi_slot = served.model.total_slots() > 1;
            if multi_slot && arch == OnDemandArch::DeepSeek {
                eprintln!("Straydog DeepSeek prefill arena policy: {} (quantum={quantum})", policy.as_str());
            }
            model_tracker.set_effective_parallel(served.model.total_slots());
            let mut last_tend_memory = Instant::now();
            let mut last_warm_step = Instant::now();
            let mut last_make_room = Instant::now();
            // (where a warm-up's time went: the readers' totals at its start and at its last line, and the time it stood paused for requests
            // and for making room, which it does not run beside)
            let mut reads_at = straydog_engine::experts::reader_totals();
            let mut paused = std::time::Duration::ZERO;
            loop {
                // Starvation-prevention maintenance at safe request/quantum boundaries (Design §6.3):
                // - `tend_memory`: max deferral 10 s (never runs initial vision read).
                // - `warm_step`: max deferral 30 s while warming is active.
                if last_tend_memory.elapsed() >= MEMORY_LOOK {
                    last_tend_memory = Instant::now();
                    if let Err(error) = served.model.tend_memory() {
                        eprintln!("Straydog could not give host memory back: {error}");
                    }
                    let adm = served.model.enforce_admission(0);
                    model_tracker.set_pressure_str(adm.pressure);
                    model_tracker.set_effective_parallel(adm.effective_parallel);
                }
                if let Some(since) = warming {
                    if last_warm_step.elapsed() >= WARM_MAX_DEFER {
                        last_warm_step = Instant::now();
                        match served.model.warm_step(WARM_STEP, WARM_IN_FLIGHT) {
                            Ok(Warmed::Going) => {}
                            Ok(Warmed::Listed) => {
                                eprintln!(
                                    "Straydog warmed up in {:.1} s; {}; {}; memory {}",
                                    since.elapsed().as_secs_f64(),
                                    reads_note(reads_at, since.elapsed(), paused),
                                    waits_note(served.model.warm_waits()),
                                    straydog_engine::host::machine_memory_note(Some(memory_at_start))
                                );
                                listed = Some(Instant::now());
                                reads_at = straydog_engine::experts::reader_totals();
                                paused = std::time::Duration::ZERO;
                            }
                            Ok(Warmed::Done) => {
                                let (vram, host, bytes) = served.model.filled();
                                eprintln!(
                                    "Straydog filled its free slots with {vram} experts for VRAM, {host} for the host tier \
                                     ({:.1} GiB from the drive) in {:.1} s; {}; {}",
                                    bytes as f64 / (1u64 << 30) as f64,
                                    listed.map_or(0.0, |listed| listed.elapsed().as_secs_f64()),
                                    reads_note(reads_at, listed.map_or(std::time::Duration::ZERO, |listed| listed.elapsed()), paused),
                                    waits_note(served.model.warm_waits())
                                );
                                warming = None;
                                rooming = true;
                            }
                            Err(error) => {
                                eprintln!("Straydog stopped warming up: {error}");
                                warming = None;
                            }
                        }
                    }
                }
                if rooming && model_tracker.active_count() > 0 && last_make_room.elapsed() >= MAKE_ROOM_MAX_DEFER {
                    // Bounded 20 ms make_room burst only under sustained load (>= 30 s since last
                    // make_room) so single-request N=1 latency is never delayed at normal boundaries.
                    let began = Instant::now();
                    while rooming && began.elapsed() < MAKE_ROOM_BUDGET {
                        match served.model.make_room() {
                            Ok(done) => rooming = !done,
                            Err(error) => {
                                eprintln!("Straydog stopped making room for the next prefill: {error}");
                                rooming = false;
                            }
                        }
                    }
                    last_make_room = Instant::now();
                    if warming.is_some() {
                        paused += began.elapsed();
                    }
                }
                // Drain queued ConversationChunk/ConversationReady frames BEFORE checking WaitingKept
                // deadlines (P1-9), so chunks that arrived while another request occupied the model
                // thread are accounted for with their true stdin arrival timestamps.
                if !waiting_kept.is_empty() {
                    let mut ready_now: Vec<(WaitingKept, Option<Result<(Vec<u8>, f64), String>>)> = Vec::new();
                    while let Ok(pending) = queue.try_recv() {
                        match pending {
                            Job::ConversationChunk { for_id, arrived_at } => {
                                let entry = match for_id.as_deref() {
                                    Some(id) => waiting_kept.iter_mut().find(|w| w.id == id),
                                    None if waiting_kept.len() == 1 => waiting_kept.first_mut(),
                                    None => None,
                                };
                                if let Some(w) = entry {
                                    w.first_chunk_seen = true;
                                    if arrived_at > w.last_chunk_at {
                                        w.last_chunk_at = arrived_at;
                                    }
                                }
                            }
                            Job::ConversationReady { for_id, result } => {
                                let pos = match for_id.as_deref() {
                                    Some(id) => waiting_kept.iter().position(|w| w.id == id),
                                    None if waiting_kept.len() == 1 => Some(0),
                                    None => None,
                                };
                                if let Some(idx) = pos {
                                    ready_now.push((waiting_kept.remove(idx), Some(result)));
                                }
                            }
                            other => deferred_jobs.push_back(other),
                        }
                    }
                    let mut idx = 0;
                    while idx < waiting_kept.len() {
                        let w = &waiting_kept[idx];
                        if w.cancel.load(Ordering::SeqCst) {
                            let w = waiting_kept.remove(idx);
                            let done = cancelled_done(&w.id, w.prepared.ids.len(), w.prepared.encode_seconds);
                            model_tracker.finish(&w.id);
                            model_output.send(&done);
                            continue;
                        }
                        if !w.first_chunk_seen && w.requested_at.elapsed() > KEPT_PATIENCE {
                            eprintln!(
                                "Straydog conversation: not loaded (the server sent nothing in {} s)",
                                KEPT_PATIENCE.as_secs()
                            );
                            ready_now.push((waiting_kept.remove(idx), None));
                            continue;
                        }
                        if w.first_chunk_seen && w.last_chunk_at.elapsed() > KEPT_INTER_CHUNK_PATIENCE {
                            eprintln!(
                                "Straydog conversation: not loaded (chunk transfer stalled for {} s)",
                                KEPT_INTER_CHUNK_PATIENCE.as_secs()
                            );
                            ready_now.push((waiting_kept.remove(idx), None));
                            continue;
                        }
                        idx += 1;
                    }
                    for (w, kept_result) in ready_now {
                        if w.cancel.load(Ordering::SeqCst) {
                            let done = cancelled_done(&w.id, w.prepared.ids.len(), w.prepared.encode_seconds);
                            model_tracker.finish(&w.id);
                            model_output.send(&done);
                            continue;
                        }
                        let mut prepared = w.prepared;
                        let kept_seconds = kept_result.and_then(|res| {
                            apply_kept_result(&mut served.model, w.slot, &prepared.ids, res, w.requested_at)
                        });
                        // If another request mutated `held()` while parked (or kept import updated
                        // it), re-align `ids`/`spans` against the current held prefix before running.
                        let cur_held = served.model.held();
                        let cur_digest = straydog_engine::prefix::tokens_digest(cur_held);
                        if cur_held.len() != prepared.held_len || cur_digest != prepared.held_digest {
                            match served.prepare_run(&text, &w.body, w.started, None) {
                                Ok(fresh) => prepared = fresh,
                                Err(failure) => {
                                    model_tracker.finish(&w.id);
                                    model_output.send(&failure_event(&w.id, failure));
                                    continue;
                                }
                            }
                        }
                        if multi_slot {
                            queued_runs.push_back(QueuedRun {
                                id: w.id,
                                body: w.body,
                                prepared,
                                cancel: w.cancel,
                                started: w.started,
                                kept_seconds,
                            });
                        } else {
                            let running = Instant::now();
                            execute_and_finish(
                                &mut served,
                                &text,
                                &model_output,
                                &model_tracker,
                                &w.id,
                                &w.body,
                                prepared,
                                &w.cancel,
                                w.started,
                                kept_seconds,
                            );
                            if warming.is_some() {
                                paused += running.elapsed();
                            }
                            if let Err(error) = served.model.tend_memory() {
                                eprintln!("Straydog could not give host memory back: {error}");
                            }
                            model_tracker.set_ram_pressure(served.model.is_ram_pressured());
                            last_tend_memory = Instant::now();
                            rooming = true;
                        }
                    }
                }
                // Multi-slot SessionPool: drain immediately available incoming commands BEFORE
                // admission so a request arriving during a long prefill pass is admitted and
                // scheduled at the very next pass boundary without waiting an extra pass (Phase 3).
                if multi_slot && (!active_tasks.is_empty() || !queued_runs.is_empty()) {
                    while let Ok(pending) = queue.try_recv() {
                        deferred_jobs.push_back(pending);
                    }
                    while matches!(deferred_jobs.front(), Some(Job::Run { .. })) {
                        if let Some(Job::Run { id, body, cancel, started }) = deferred_jobs.pop_front() {
                            if cancel.load(Ordering::SeqCst) {
                                let done = cancelled_done(&id, 0, started.elapsed().as_secs_f64());
                                model_tracker.finish(&id);
                                model_output.send(&done);
                            } else {
                                match served.prepare_run(&text, &body, started, None) {
                                    Ok(prepared) => {
                                        if let Some((slot, wanted)) = check_kept_needed(&served.model, &prepared.ids) {
                                            let now = Instant::now();
                                            model_output.send(&json!({"id": id, "event": "conversation_wanted", "tokens": wanted, "slot": slot}));
                                            waiting_kept.push(WaitingKept {
                                                id,
                                                body,
                                                prepared,
                                                cancel,
                                                started,
                                                slot,
                                                requested_at: now,
                                                first_chunk_seen: false,
                                                last_chunk_at: now,
                                            });
                                        } else {
                                            queued_runs.push_back(QueuedRun {
                                                id,
                                                body,
                                                prepared,
                                                cancel,
                                                started,
                                                kept_seconds: None,
                                            });
                                        }
                                    }
                                    Err(failure) => {
                                        model_tracker.finish(&id);
                                        model_output.send(&failure_event(&id, failure));
                                    }
                                }
                            }
                        }
                    }
                }
                // Multi-slot SessionPool: sweep any cancelled runs across the entire queue (P2-3),
                // then admit queued runs into free/kept S1 slots using per-request KV admission (P1-6)
                // and honoring `FixedSplit` exclusive combined-single mode (P1-2).
                if multi_slot && !queued_runs.is_empty() {
                    let mut keep_queue = VecDeque::with_capacity(queued_runs.len());
                    while let Some(q) = queued_runs.pop_front() {
                        if q.cancel.load(Ordering::SeqCst) {
                            let done = cancelled_done(&q.id, q.prepared.ids.len(), q.prepared.encode_seconds);
                            model_tracker.finish(&q.id);
                            model_output.send(&done);
                        } else {
                            keep_queue.push_back(q);
                        }
                    }
                    queued_runs = keep_queue;
                    while let Some(front) = queued_runs.front() {
                        let expected_tokens = front.prepared.ids.len().saturating_add(front.prepared.max_new);
                        let adm = served.model.enforce_admission(expected_tokens);
                        model_tracker.set_pressure_str(adm.pressure);
                        model_tracker.set_effective_parallel(adm.effective_parallel);
                        if front.prepared.needs_combined {
                            if !active_tasks.is_empty() {
                                break;
                            }
                            let q = queued_runs.pop_front().unwrap();
                            match start_active_task(&mut served, &text, q, true) {
                                StartTaskOutcome::Started(task) => {
                                    active_tasks.push(task);
                                    break;
                                }
                                StartTaskOutcome::Requeue(q) => {
                                    queued_runs.push_front(q);
                                    break;
                                }
                                StartTaskOutcome::Failed(id, failure) => {
                                    model_tracker.finish(&id);
                                    model_output.send(&failure_event(&id, failure));
                                    continue;
                                }
                            }
                        }
                        if active_tasks.iter().any(|t| t.combined_single) {
                            break;
                        }
                        if active_tasks.len() >= adm.effective_parallel {
                            break;
                        }
                        let q = queued_runs.pop_front().unwrap();
                        match start_active_task(&mut served, &text, q, false) {
                            StartTaskOutcome::Started(task) => active_tasks.push(task),
                            StartTaskOutcome::Requeue(q) => {
                                queued_runs.push_front(q);
                                break;
                            }
                            StartTaskOutcome::Failed(id, failure) => {
                                model_tracker.finish(&id);
                                model_output.send(&failure_event(&id, failure));
                            }
                        }
                    }
                }
                // Multi-slot SessionPool: execute one prefill pass slice or decode timeslice quantum
                // on the next active task in round-robin order (yielding immediately if a non-Run
                // control job is waiting at front of `deferred_jobs`).
                if multi_slot && !active_tasks.is_empty() {
                    if deferred_jobs.front().is_some_and(|j| !matches!(j, Job::Run { .. })) {
                        // Let the normal match below process the control job at this safe boundary.
                    } else {
                        let has_prefill = active_tasks
                            .iter()
                            .any(|t| t.session_task.phase() == Some(StepPhase::Prefill));
                        let want_hold = policy.holds_arena() && has_prefill && active_tasks.len() > 1;
                        sync_arena_hold(&mut served.model, &mut arena_held, want_hold);

                        let running = Instant::now();
                        let _running_guard = straydog_engine::banks::RequestRunning::begin();
                        rr_cursor %= active_tasks.len();
                        let mut idx = rr_cursor;
                        let decode_ready_count = active_tasks
                            .iter()
                            .filter(|t| t.session_task.phase() == Some(StepPhase::Decode) && !t.combined_single)
                            .count();
                        if served.model.supports_batch_decode()
                            && decode_ready_count >= 2
                            && active_tasks[idx].session_task.phase() == Some(StepPhase::Decode)
                        {
                            let (fatal_exit, non_batched_count, made_progress) = step_batch_decode_tasks(
                                &mut served,
                                &text,
                                &model_output,
                                &model_tracker,
                                &mut active_tasks,
                                idx,
                                quantum,
                                &queue,
                                &mut deferred_jobs,
                                &mut rooming,
                            );
                            if warming.is_some() {
                                paused += running.elapsed();
                            }
                            if fatal_exit {
                                break;
                            }
                            // Non-batched tasks (e.g. Prefill) are placed at `active_tasks[0..non_batched_count]`
                            // in cyclic round-robin order after `idx`, so resetting `rr_cursor = 0` gives exact
                            // 1:1 prefill fairness regardless of how many decode slots ran in the wave (P1-5).
                            rr_cursor = if !active_tasks.is_empty() && non_batched_count > 0 {
                                0
                            } else if !active_tasks.is_empty() {
                                (idx + 1) % active_tasks.len()
                            } else {
                                0
                            };
                            if active_tasks.is_empty() {
                                if let Err(err) = served.model.set_hold_prefill_arena(false) {
                                    eprintln!("WARN Straydog: release prefill arena on idle failed: {err}");
                                }
                                arena_held = false;
                                if let Err(error) = served.model.tend_memory() {
                                    eprintln!("Straydog could not give host memory back: {error}");
                                }
                                let adm = served.model.enforce_admission(0);
                                model_tracker.set_pressure_str(adm.pressure);
                                model_tracker.set_effective_parallel(adm.effective_parallel);
                                last_tend_memory = Instant::now();
                                continue;
                            }
                            if made_progress {
                                continue;
                            }
                            // Zero-progress E2 fallback (e.g. live pass_limit temporarily insufficient):
                            // refresh `idx` against the reordered `active_tasks` and fall through to E1.
                            rr_cursor %= active_tasks.len();
                            idx = rr_cursor;
                        }
                        let budget = task_step_budget(
                            active_tasks[idx].session_task.phase(),
                            active_tasks.len(),
                            quantum,
                            policy,
                        );
                        let outcome = step_active_task(
                            &mut served,
                            &text,
                            &model_output,
                            &mut active_tasks[idx],
                            budget,
                        );
                        if warming.is_some() {
                            paused += running.elapsed();
                        }
                        match outcome {
                            Ok(true) => {
                                // Advance without premature `% len` so if len was 1 and a 2nd task
                                // arrives before the next iteration, `1 % 2 == 1` steps it next.
                                rr_cursor = idx + 1;
                            }
                            Ok(false) => {
                                let finished = active_tasks.remove(idx);
                                let keep = !finished.cancel.load(Ordering::SeqCst);
                                let was_combined = finished.combined_single;
                                let slot = finished.slot;
                                let id = finished.id.clone();
                                let mut done = build_active_done(&served, finished);
                                if was_combined {
                                    if let Err(err) = served.model.exit_combined_single() {
                                        sync_arena_hold(&mut served.model, &mut arena_held, false);
                                        let failure = engine_failed(err, "exit_combined_single");
                                        model_tracker.finish(&id);
                                        model_output.send(&failure_event(&id, failure));
                                        break;
                                    }
                                } else {
                                    let _ = served.model.finish_slot(slot, keep);
                                }
                                let still_prefill = active_tasks
                                    .iter()
                                    .any(|t| t.session_task.phase() == Some(StepPhase::Prefill));
                                sync_arena_hold(
                                    &mut served.model,
                                    &mut arena_held,
                                    policy.holds_arena() && still_prefill && active_tasks.len() > 1,
                                );
                                let adm = served.model.enforce_admission(0);
                                model_tracker.set_pressure_str(adm.pressure);
                                model_tracker.set_effective_parallel(adm.effective_parallel);
                                done["pressure"] = adm.pressure.into();
                                done["effective_parallel"] = adm.effective_parallel.into();
                                model_tracker.finish(&id);
                                model_output.send(&done);
                                if !active_tasks.is_empty() {
                                    rr_cursor = idx % active_tasks.len();
                                } else {
                                    rr_cursor = 0;
                                }
                                rooming = true;
                            }
                            Err(failure) => {
                                let failed = active_tasks.remove(idx);
                                let was_combined = failed.combined_single;
                                let slot = failed.slot;
                                let id = failed.id;
                                let mut fatal_exit = false;
                                if was_combined {
                                    if let Err(err) = served.model.exit_combined_single() {
                                        eprintln!("Straydog: exit_combined_single failed: {err}");
                                        fatal_exit = true;
                                    }
                                } else {
                                    // Always release an acquired active slot even if a late Rejected error occurred (P2-2).
                                    let _ = served.model.finish_slot(slot, false);
                                }
                                let still_prefill = active_tasks
                                    .iter()
                                    .any(|t| t.session_task.phase() == Some(StepPhase::Prefill));
                                sync_arena_hold(
                                    &mut served.model,
                                    &mut arena_held,
                                    !fatal_exit && policy.holds_arena() && still_prefill && active_tasks.len() > 1,
                                );
                                let adm = served.model.enforce_admission(0);
                                model_tracker.set_pressure_str(adm.pressure);
                                model_tracker.set_effective_parallel(adm.effective_parallel);
                                model_tracker.finish(&id);
                                let is_engine_lost = failure.class == ErrorClass::EngineLost || fatal_exit;
                                model_output.send(&failure_event(&id, failure));
                                if is_engine_lost {
                                    break;
                                }
                                if !active_tasks.is_empty() {
                                    rr_cursor = idx % active_tasks.len();
                                } else {
                                    rr_cursor = 0;
                                }
                                rooming = true;
                            }
                        }
                        if active_tasks.is_empty() {
                            // Unconditionally release any reclaimed prefill arena (even if `arena_held`
                            // was false, e.g. after a cancelled/errored solo multi-pass prefill — P1-2).
                            if let Err(err) = served.model.set_hold_prefill_arena(false) {
                                eprintln!("WARN Straydog: release prefill arena on idle failed: {err}");
                            }
                            arena_held = false;
                            if let Err(error) = served.model.tend_memory() {
                                eprintln!("Straydog could not give host memory back: {error}");
                            }
                            let adm = served.model.enforce_admission(0);
                            model_tracker.set_pressure_str(adm.pressure);
                            model_tracker.set_effective_parallel(adm.effective_parallel);
                            last_tend_memory = Instant::now();
                        }
                        continue;
                    }
                }
                let job = if let Some(job) = deferred_jobs.pop_front() {
                    job
                } else if warming.is_some() || rooming || vision_cold {
                    match recv_within(&queue, std::time::Duration::from_millis(1)) {
                        Ok(job) => job,
                        Err(mpsc::RecvTimeoutError::Timeout) => {
                            if vision_cold {
                                vision_cold = false;
                                let started = Instant::now();
                                let gray = straydog_engine::vision::Rgb { width: 80, height: 80, pixels: vec![128; 80 * 80 * 3] };
                                match straydog_engine::inkling_vision::prepare(gray)
                                    .and_then(|image| served.model.engines.encode_vision(&[VisionInput::Inkling(&image)])) {
                                    Ok(_) => eprintln!("Straydog vision: warmed in {:.2} s", started.elapsed().as_secs_f64()),
                                    Err(message) => eprintln!("Straydog vision: not warmed ({message})"),
                                }
                            } else if rooming {
                                let rooming_began = Instant::now();
                                let made = served.model.make_room();
                                last_make_room = Instant::now();
                                if warming.is_some() {
                                    paused += rooming_began.elapsed();
                                }
                                match made {
                                    Ok(done) => rooming = !done,
                                    Err(error) => {
                                        eprintln!("Straydog stopped making room for the next prefill: {error}");
                                        rooming = false;
                                    }
                                }
                            } else if let Some(since) = warming {
                                last_warm_step = Instant::now();
                                match served.model.warm_step(WARM_STEP, WARM_IN_FLIGHT) {
                                    Ok(Warmed::Going) => {}
                                    Ok(Warmed::Listed) => {
                                        eprintln!("Straydog warmed up in {:.1} s; {}; {}; memory {}", since.elapsed().as_secs_f64(),
                                                  reads_note(reads_at, since.elapsed(), paused), waits_note(served.model.warm_waits()),
                                                  straydog_engine::host::machine_memory_note(Some(memory_at_start)));
                                        listed = Some(Instant::now());
                                        reads_at = straydog_engine::experts::reader_totals();
                                        paused = std::time::Duration::ZERO;
                                    }
                                    Ok(Warmed::Done) => {
                                        let (vram, host, bytes) = served.model.filled();
                                        eprintln!("Straydog filled its free slots with {vram} experts for VRAM, {host} for the host tier \
                                                   ({:.1} GiB from the drive) in {:.1} s; {}; {}", bytes as f64 / (1u64 << 30) as f64,
                                                  listed.map_or(0.0, |listed| listed.elapsed().as_secs_f64()),
                                                  reads_note(reads_at, listed.map_or(std::time::Duration::ZERO, |listed| listed.elapsed()), paused),
                                                  waits_note(served.model.warm_waits()));
                                        warming = None;
                                        rooming = true;
                                    }
                                    Err(error) => {
                                        eprintln!("Straydog stopped warming up: {error}");
                                        warming = None;
                                    }
                                }
                            }
                            continue;
                        }
                        Err(mpsc::RecvTimeoutError::Disconnected) => break,
                    }
                } else if !waiting_kept.is_empty() {
                    match queue.recv_timeout(Duration::from_millis(50)) {
                        Ok(job) => job,
                        Err(mpsc::RecvTimeoutError::Timeout) => continue,
                        Err(mpsc::RecvTimeoutError::Disconnected) => break,
                    }
                } else {
                    // (while no request comes, the machine's memory is looked at every few seconds: what grows beside the host tier;
                    //  DS41's idle vision encoder read-ahead also runs here, never inside active request boundaries)
                    match queue.recv_timeout(MEMORY_LOOK) {
                        Ok(job) => job,
                        Err(mpsc::RecvTimeoutError::Timeout) => {
                            if model_tracker.active_count() == 0 {
                                served.model.warm_vision_idle();
                            }
                            last_tend_memory = Instant::now();
                            if let Err(error) = served.model.tend_memory() {
                                eprintln!("Straydog could not give host memory back: {error}");
                            }
                            if multi_slot {
                                let adm = served.model.enforce_admission(0);
                                model_tracker.set_pressure_str(adm.pressure);
                                model_tracker.set_effective_parallel(adm.effective_parallel);
                            } else {
                                model_tracker.set_ram_pressure(served.model.is_ram_pressured());
                            }
                            continue;
                        }
                        Err(mpsc::RecvTimeoutError::Disconnected) => break,
                    }
                };
                match job {
                    Job::Run { id, body, cancel, started } => {
                        if cancel.load(Ordering::SeqCst) {
                            let done = cancelled_done(&id, 0, started.elapsed().as_secs_f64());
                            model_tracker.finish(&id);
                            model_output.send(&done);
                            continue;
                        }
                        let prepared = match served.prepare_run(&text, &body, started, None) {
                            Ok(prepared) => prepared,
                            Err(failure) => {
                                model_tracker.finish(&id);
                                model_output.send(&failure_event(&id, failure));
                                continue;
                            }
                        };
                        if let Some((slot, wanted)) = check_kept_needed(&served.model, &prepared.ids) {
                            let now = Instant::now();
                            model_output.send(&json!({"id": id, "event": "conversation_wanted", "tokens": wanted, "slot": slot}));
                            waiting_kept.push(WaitingKept {
                                id,
                                body,
                                prepared,
                                cancel,
                                started,
                                slot,
                                requested_at: now,
                                first_chunk_seen: false,
                                last_chunk_at: now,
                            });
                            continue;
                        }
                        if multi_slot {
                            queued_runs.push_back(QueuedRun {
                                id,
                                body,
                                prepared,
                                cancel,
                                started,
                                kept_seconds: None,
                            });
                            continue;
                        }
                        let running = Instant::now();
                        execute_and_finish(
                            &mut served,
                            &text,
                            &model_output,
                            &model_tracker,
                            &id,
                            &body,
                            prepared,
                            &cancel,
                            started,
                            None,
                        );
                        if warming.is_some() {
                            paused += running.elapsed();
                        }
                        if let Err(error) = served.model.tend_memory() {
                            eprintln!("Straydog could not give host memory back: {error}");
                        }
                        model_tracker.set_ram_pressure(served.model.is_ram_pressured());
                        last_tend_memory = Instant::now();
                        rooming = true;
                    }
                    Job::ConversationChunk { for_id, arrived_at } => {
                        let entry = match for_id.as_deref() {
                            Some(id) => waiting_kept.iter_mut().find(|w| w.id == id),
                            None if waiting_kept.len() == 1 => waiting_kept.first_mut(),
                            None => None,
                        };
                        if let Some(w) = entry {
                            w.first_chunk_seen = true;
                            if arrived_at > w.last_chunk_at {
                                w.last_chunk_at = arrived_at;
                            }
                        }
                    }
                    Job::ConversationReady { for_id, result } => {
                        let pos = match for_id.as_deref() {
                            Some(id) => waiting_kept.iter().position(|w| w.id == id),
                            None if waiting_kept.len() == 1 => Some(0),
                            None => None,
                        };
                        if let Some(idx) = pos {
                            let w = waiting_kept.remove(idx);
                            if w.cancel.load(Ordering::SeqCst) {
                                let done = cancelled_done(&w.id, w.prepared.ids.len(), w.prepared.encode_seconds);
                                model_tracker.finish(&w.id);
                                model_output.send(&done);
                                continue;
                            }
                            let mut prepared = w.prepared;
                            let kept_seconds = apply_kept_result(&mut served.model, w.slot, &prepared.ids, result, w.requested_at);
                            let cur_held = served.model.held();
                            let cur_digest = straydog_engine::prefix::tokens_digest(cur_held);
                            if cur_held.len() != prepared.held_len || cur_digest != prepared.held_digest {
                                match served.prepare_run(&text, &w.body, w.started, None) {
                                    Ok(fresh) => prepared = fresh,
                                    Err(failure) => {
                                        model_tracker.finish(&w.id);
                                        model_output.send(&failure_event(&w.id, failure));
                                        continue;
                                    }
                                }
                            }
                            if multi_slot {
                                queued_runs.push_back(QueuedRun {
                                    id: w.id,
                                    body: w.body,
                                    prepared,
                                    cancel: w.cancel,
                                    started: w.started,
                                    kept_seconds,
                                });
                                continue;
                            }
                            let running = Instant::now();
                            execute_and_finish(
                                &mut served,
                                &text,
                                &model_output,
                                &model_tracker,
                                &w.id,
                                &w.body,
                                prepared,
                                &w.cancel,
                                w.started,
                                kept_seconds,
                            );
                            if warming.is_some() {
                                paused += running.elapsed();
                            }
                            if let Err(error) = served.model.tend_memory() {
                                eprintln!("Straydog could not give host memory back: {error}");
                            }
                            model_tracker.set_ram_pressure(served.model.is_ram_pressured());
                            last_tend_memory = Instant::now();
                            rooming = true;
                        }
                    }
                    Job::WarmState { id } => {
                        let state = served.model.warm_state();
                        let overview = served.model.overview(false);
                        model_output.send(&json!({"id": id, "event": "warm_state", "state": state, "overview": overview}));
                    }
                    Job::ConversationState { id, limit } => {
                        match served.conversation_state(limit) {
                            Ok(Some((mut header, bytes))) => {
                                header["id"] = id.into();
                                header["event"] = "conversation_state".into();
                                model_output.send_with_body(&header, bytes);
                            }
                            Ok(None) => model_output.send(&json!({
                                "id": id,
                                "event": "conversation_state",
                                "bytes": 0,
                                "reason": "the model holds no conversation to keep"
                            })),
                            Err(message) => model_output.send(&json!({
                                "id": id,
                                "event": "conversation_state",
                                "bytes": 0,
                                "reason": message
                            })),
                        }
                    }
                    Job::PrefixState { id, digest } => {
                        let res = served.model.export_root_matching(digest.as_deref()).map(|root| {
                            root.map(|(tokens, bytes)| {
                                (json!({"tokens": tokens.len(), "digest": straydog_engine::prefix::tokens_digest(&tokens)}), bytes)
                            })
                        });
                        match res {
                            Ok(Some((_, bytes))) if bytes.len() as u64 > crate::frames::BODY_LIMIT => {
                                model_output.send(&json!({"id": id, "event": "prefix_state", "bytes": 0, "reason": "too large"}));
                            }
                            Ok(Some((mut header, bytes))) => {
                                header["id"] = id.into();
                                header["event"] = "prefix_state".into();
                                model_output.send_with_body(&header, bytes);
                            }
                            Ok(None) => model_output.send(&json!({"id": id, "event": "prefix_state", "bytes": 0})),
                            Err(message) => model_output.send(&json!({"id": id, "event": "error", "message": message, "fatal": false})),
                        }
                    }
                    Job::Prefix(state, read_seconds, arrived) => {
                        let taking = Instant::now();
                        match served.model.import_root(&state) {
                            Ok(tokens) => eprintln!("Straydog prefix: restored {tokens} tokens ({} MB) in {:.1} s, {:.1} s after its frame",
                                                    state.len() >> 20, taking.elapsed().as_secs_f64(),
                                                    read_seconds + arrived.elapsed().as_secs_f64()),
                            Err(message) => eprintln!("Straydog prefix: not restored ({message})"),
                        }
                    }
                    Job::Warm(state) => match served.model.warm(&state) {
                        Ok((vram, host)) => {
                            eprintln!("Straydog warming up with {vram} experts for VRAM, {host} for the host tier");
                            warming = Some(Instant::now());
                            listed = None;
                            reads_at = straydog_engine::experts::reader_totals();
                            paused = std::time::Duration::ZERO;
                        }
                        Err(error) => eprintln!("Straydog cannot warm up: {error}"),
                    },
                }
            }
            if let Err(error) = served.model.settle() {
                eprintln!("Straydog could not settle the expert store: {error}");
            }
        });
        let (frame, text) = ready.recv().map_err(|_| "the Straydog model thread failed to start".to_string())??;
        output.send(&frame);
        serve_sink(OnDemandSink(jobs), text, output.clone(), tracker)
    });
    output.finish();
    result
}

/// Open, authenticate and place the model; the ready frame.
fn load<E: Engines>(args: &WorkerArgs, data_dir: &Path, settings: &Settings, report: &(dyn Fn(&str, u64, u64) + Sync),
                    place: Place<E>) -> Result<(Loaded<E>, Value, Arc<Text>), String> {
    report("open", 0, 0);
    let id = args.bundle()?;
    let mut model = place(&args.model, id, data_dir, settings, report)?;
    report("prepare", 0, 0);
    let header = model.header();
    let architecture = header.architecture.clone();
    // The official tokenizer and chat template when the bundle pins them, else the GGUF's (but
    // DeepSeek-V4.1's own: not every GGUF carries the reference's).
    let resources = bundle::on_demand(id)?.resources;
    let resource = |name: &str| resources.iter().find(|asset| asset.name == name)
        .map(|asset| straydog_engine::pinned::resource(&args.model, asset)).transpose();
    let text = match resource("tokenizer.json")? {
        Some(json) => Text::new(&json),
        None => Text::from_gguf(header),
    }.map_err(|exc| exc.to_string())?;
    let source = match resource("chat_template.jinja")? {
        Some(bytes) => String::from_utf8(bytes).map_err(|exc| exc.to_string())?,
        None if architecture == "deepseek41" => straydog_engine::arch::deepseek41::CHAT_TEMPLATE.to_string(),
        None => header.metadata.get("tokenizer.chat_template").and_then(|value| value.text())
            .ok_or("the GGUF has no chat template")?.to_string(),
    };
    // (a template that renders the latest_reminder role: the app's notes beside a user's message, apart from what the user said)
    let reminders = source.contains("latest_reminder");
    let template = ChatTemplate::new(&source).map_err(|exc| exc.0)?;
    let system_after_first = template.takes_system_after_first();
    let arch = OnDemandArch::from_name(&architecture)?;
    report("warm", 0, 0);
    let warming = Instant::now();
    // One short prompt and a token, so no request pays for the first passes' setup.
    model.generate(arch.warm_prompt(), 2, &Sampling::GREEDY, 0, &|| false, &mut |_, _| {}, &mut |_| {})?;
    model.reset();
    // Warm every additional S1 slot and verify width BEFORE `lend_spare` claims spare VRAM (Design §3.2).
    // If multi-slot warmup fails (e.g. VRAM tight during extra-slot graph capture), downgrade cleanly
    // to `Single` instead of aborting worker startup (P1-5).
    if let Err(err) = model.engines.warm_all_slots(arch.warm_prompt()) {
        eprintln!("WARN Straydog: S1 multi-slot warmup failed ({err}); downgrading to Single slot");
        model.downgrade_to_single()?;
    }
    model.reset();
    // (the runtime has what it keeps beside the counted buffers now: the VRAM left over is slots)
    model.lend_spare()?;
    let mut seconds = serde_json::Map::new();
    for (step, value) in &model.load_seconds {
        seconds.insert(step.to_string(), (*value).into());
    }
    seconds.insert("warm".into(), warming.elapsed().as_secs_f64().into());
    let card = model.card.clone();
    let prefix_layout = model.engines.prefix_layout(&model.placement);
    let total_slots = model.total_slots();
    let slot_layout = model.slot_layout();
    let slot_context = model.slot_context();
    let concurrency_mode = if total_slots > 1 { "timeslice" } else { "serial" };
    let frame = json!({
        "event": "ready", "protocol": 1, "engine": "Straydog",
        "model": id.model, "provider": id.provider, "architecture": architecture,
        "quantization": id.quant, "context": model.context, "state_bytes": model.state_bytes,
        "parallel": total_slots,
        "effective_parallel": total_slots,
        "slot_context": slot_context,
        "slot_layout": slot_layout.as_str(),
        "concurrency_mode": concurrency_mode,
        "pressure": "none",
        "speculative_drafts": model.placement["dflash2"]["max_drafts"].as_u64()
            .or_else(|| model.placement["mtp"]["drafts"].as_u64())
            .unwrap_or(0),
        "speculation": speculation(&model.placement),
        "placement": model.placement,
        "sampling": {"temperature": card.temperature, "top_k": card.top_k, "top_p": card.top_p, "min_p": card.min_p,
                     "presence_penalty": card.presence_penalty},
        "load_seconds": seconds,
        "gpu": model.info()?,
        // (for the dashboard alone, as beside a request's "gpu" and the warm-up state: the server takes it off the frame)
        "overview": model.overview(true),
        "vision": model.engines.vision(),
        "latest_reminder": reminders,
        "system_after_first": system_after_first,
        // (what the kept conversation's file is keyed on beside the bundle and the build: Session::export_conversation's layout)
        "prefix": {"version": straydog_engine::prefix::VERSION, "layout": prefix_layout},
    });
    Ok((Loaded { model, template, arch, encoded: Vec::new() }, frame, Arc::new(text)))
}

/// The speculation a served model runs, as its ready frame says: DSpark when it is placed (the most
/// tokens it drafts a pass, and the experts it keeps in each stage), and always prompt lookup, which
/// proposes where DSpark does not.
fn speculation(placement: &Value) -> Value {
    let mut kinds = Vec::new();
    if let Some(kept) = placement["dspark"]["resident"].as_array() {
        let drafts = straydog_engine::arch::deepseek41::drafter::MAX_SLOTS - 1;
        kinds.push(json!({"kind": "dspark", "drafts": drafts, "resident": kept}));
    }
    if let Some(drafts) = placement["dflash2"]["max_drafts"].as_u64() {
        kinds.push(json!({"kind": "dflash2", "drafts": drafts}));
    }
    if let Some(drafts) = placement["mtp"]["drafts"].as_u64() {
        kinds.push(json!({"kind": "mtp", "drafts": drafts}));
    }
    kinds.push(json!({"kind": "lookup"}));
    Value::Array(kinds)
}

impl<E: Engines> crate::worker::KeepsConversation for Session<E> {
    fn held_prefix(&self, prompt: &[u32]) -> usize {
        Session::held_prefix(self, prompt)
    }
    fn state_size(&self, tokens: usize) -> u64 {
        Session::state_size(self, tokens)
    }
    fn import_conversation(&mut self, bytes: &[u8], _positions: usize) -> Result<usize, String> {
        Session::import_conversation(self, bytes)
    }
}

impl<E: Engines> Loaded<E> {
    /// The kept conversation's state, within `limit` bytes: the session's latest turn ([`Session::export_conversation`]).
    fn conversation_state(&mut self, limit: u64) -> Result<Option<(Value, Vec<u8>)>, String> {
        let Some((tokens, size)) = self.model.conversation_size() else { return Ok(None) };
        if size > limit {
            return Err(format!("the state of {tokens} tokens is {} MB, and there is room for {} MB", size >> 20, limit >> 20));
        }
        Ok(self.model.export_conversation()?.map(|(tokens, bytes)| {
            (json!({"tokens": tokens.len(), "digest": straydog_engine::prefix::tokens_digest(&tokens)}), bytes)
        }))
    }

    fn build_constraint_for(
        arch: OnDemandArch,
        text: &Text,
        end_tokens: &[u32],
        body: &pyjson::Value,
        thinking: bool,
    ) -> Result<Option<Constraint>, String> {
        use pyjson::Value as Py;
        let token_bytes = text.token_bytes();
        let constraint = if arch == OnDemandArch::MuseGlimmer {
            let held = Constraint::from_request(
                body.get("constraint").unwrap_or(&Py::Null),
                Arc::clone(&token_bytes),
                end_tokens,
                false,
            )?;
            match (held, thinking, text.added_token("<|eom|>")) {
                (Some(held), true, Some(eom)) => Some(held.with_muse_thinking(eom)),
                (held, _, _) => held,
            }
        } else {
            Constraint::from_request(
                body.get("constraint").unwrap_or(&Py::Null),
                Arc::clone(&token_bytes),
                end_tokens,
                thinking,
            )?
        };
        let constraint = Constraint::suppressing(constraint, body.get("suppress").unwrap_or(&Py::Null), Arc::clone(&token_bytes))?;
        Ok(if thinking { constraint } else { Constraint::closing_once(constraint, Arc::clone(&token_bytes), false) })
    }

    fn prepare_run(&self, text: &Text, body: &pyjson::Value, started: Instant, target_slot: Option<usize>) -> Result<PreparedRun, Failure> {
        use pyjson::Value as Py;
        let messages = body.get("messages").ok_or_else(|| refused("'messages'"))?;
        let (messages, images) = images::take_for(messages, self.arch.media_marker_parts()).map_err(refused)?;
        if !images.is_empty() && !self.model.engines.vision() {
            return Err(refused("this model reads no images: its vision encoder file is not beside it (`straydog setup --vision-only` fetches it)"));
        }
        let messages = &messages;
        let tools = body.get("tools").cloned().unwrap_or(Py::Null);
        let thinking = body.get("thinking").is_some_and(Py::truthy);
        let mut variables = vec![("enable_thinking", Py::Bool(thinking))];
        self.arch.push_template_variables(body, &mut variables).map_err(refused)?;
        let defuse = |own: &str, assistant: bool| text.defuse_own(own, assistant).into_owned();
        let (messages, tools) = (&chat::defuse_messages(messages, &defuse), chat::defuse_tools(&tools, &defuse));
        let prompt = self.template.render_with(messages, &tools, &variables).map_err(|exc| refused(exc.0))?;
        const THINK_OPEN: &str = "<think>";
        let unreasoned = thinking && matches!(body.get("reasoning"), Some(Py::Bool(false)));
        let prompt = if unreasoned && prompt.ends_with(THINK_OPEN) { prompt + THINK_CLOSE } else { prompt };
        let thinking = thinking && !unreasoned;
        let prompt = if images.is_empty() {
            prompt
        } else {
            self.arch.rewrite_image_prompt(prompt).map_err(refused)?
        };
        let pieces = images::pieces(&prompt, images.len()).map_err(refused)?;
        let kept_plan = |digest: &[u8; 32]| self.encoded.iter().find(|(kept, _, _)| kept == digest).map(|&(_, _, shape)| shape);
        let gone: Vec<[u8; 32]> = images.iter().filter_map(|image| match image {
            images::Taken::Held(digest) if kept_plan(digest).is_none() => Some(*digest),
            _ => None,
        }).collect();
        if !gone.is_empty() {
            return Err(crate::worker::not_held(&gone));
        }
        let images: Vec<images::Image> = images
            .iter()
            .map(|image| match image {
                images::Taken::Held(digest) => Ok(images::known(*digest, kept_plan(digest).expect("a kept image"))),
                images::Taken::Bytes(bytes) => {
                    let digest = images::digest(bytes);
                    match kept_plan(&digest) {
                        Some(plan) => Ok(images::known(digest, plan)),
                        None => self.arch.prepare_image(bytes),
                    }
                }
            })
            .collect::<Result<_, _>>()
            .map_err(refused)?;
        let (ids, spans) = images::ids(text, &pieces, &images).map_err(Failure::from)?;
        let parts: Vec<Part> = {
            let mut placed = spans.iter();
            pieces.iter().map(|piece| match piece {
                images::Piece::Text(part) => Part::Text(part),
                images::Piece::Image(_) => {
                    let &(index, start) = placed.next().expect("a span for each picture placed");
                    Part::Image(&ids[start..start + images[index].shape.tokens()])
                }
            }).collect()
        };
        let reach = |held: &[u32], part: &str| text.reach(held, part);
        let encoded = |part: &str| text.encode(part).map_err(Failure::from);
        let chosen_slot = target_slot
            .or_else(|| self.model.peek_slot_for_prompt(&ids))
            .unwrap_or_else(|| self.model.active_slot());
        let held = self.model.held_slot(chosen_slot);
        let held_len = held.len();
        let held_digest = straydog_engine::prefix::tokens_digest(held);
        let (kept, starts) = written(held, &parts, reach, encoded)?;
        let agreed = |ids: &[u32]| ids.iter().zip(held).take_while(|(new, old)| new == old).count();
        let (mut ids, mut spans) = if agreed(&kept) > agreed(&ids) {
            (kept, spans.iter().zip(starts).map(|(&(index, _), start)| (index, start)).collect::<Vec<_>>())
        } else {
            (ids.clone(), spans.clone())
        };
        for tokens in crate::worker::kept_tokens() {
            let (from_kept, kept_starts) = written(&tokens, &parts, reach, encoded)?;
            if from_kept.len() > tokens.len() && from_kept.starts_with(&tokens) && !ids.starts_with(&tokens) {
                spans = spans.iter().zip(kept_starts).map(|(&(index, _), start)| (index, start)).collect();
                ids = from_kept;
                break;
            }
        }
        let encode_seconds = started.elapsed().as_secs_f64();
        let context = self.model.context;
        // Always evaluate FixedSplit boundaries against the split-mode per-slot context (not the
        // temporary combined-single full context) so long prompts arriving during combined-single
        // mode are still flagged `needs_combined = true` (P1-2).
        let split_context = self.model.split_slot_context();
        let is_fixed_split = self.model.slot_layout() == SlotLayout::FixedSplit && split_context < context;
        let max_new_raw = match body.get("max_tokens") {
            None => 512,
            Some(Py::Null) => {
                if is_fixed_split && ids.len() < split_context {
                    split_context as i128 - ids.len() as i128
                } else {
                    context as i128 - ids.len() as i128
                }
            }
            Some(Py::Int(value)) => *value,
            Some(_) => return Err(refused("Straydog max_tokens must be an integer")),
        };
        let card = self.model.card.clone();
        let number = |key: &str, card: f64| match body.get(key) {
            None | Some(Py::Null) => Ok(card),
            Some(Py::Int(value)) => Ok(*value as f64),
            Some(Py::Float(value)) => Ok(*value),
            Some(_) => Err(refused(format!("invalid Straydog {key}"))),
        };
        let top_k = match body.get("top_k") {
            None | Some(Py::Null) => card.top_k,
            Some(Py::Int(value)) if (0..=1_000_000).contains(value) => *value as usize,
            Some(_) => return Err(refused("invalid Straydog top_k")),
        };
        let sampling = Sampling {
            temperature: number("temperature", card.temperature)?,
            top_k,
            top_p: number("top_p", card.top_p)?,
            min_p: number("min_p", card.min_p)?,
            presence_penalty: number("presence_penalty", card.presence_penalty)?,
        };
        let seed = match body.get("seed") {
            None => 0,
            Some(Py::Int(value)) if *value >= 0 => *value as u64,
            Some(_) => return Err(refused("invalid Straydog seed")),
        };
        let needs_combined = is_fixed_split && ids.len() >= split_context;
        let effective_limit = if needs_combined { context } else { split_context };
        let max_new = crate::worker::fitted_max_new(ids.len(), max_new_raw, effective_limit);
        if ids.is_empty() || max_new < 1 || max_new > effective_limit as i128 || ids.len() as i128 + max_new > effective_limit as i128 {
            return Err(refused("Straydog prompt plus output exceeds the allocated context"));
        }
        sampling.check().map_err(refused)?;
        let max_new = max_new as usize;
        let end_tokens = self.model.end_tokens().to_vec();
        let initial_constraint = Self::build_constraint_for(self.arch, text, &end_tokens, body, thinking).map_err(refused)?;
        Ok(PreparedRun {
            ids,
            spans,
            images,
            encode_seconds,
            thinking,
            max_new,
            sampling,
            seed,
            initial_constraint,
            held_len,
            held_digest,
            needs_combined,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn execute_run(
        &mut self,
        text: &Text,
        output: &Output,
        id: &str,
        body: &pyjson::Value,
        prepared: PreparedRun,
        cancel: &AtomicBool,
        started: Instant,
        kept_seconds: Option<f64>,
    ) -> Result<Value, Failure> {
        let PreparedRun {
            ids,
            spans,
            images,
            encode_seconds,
            thinking,
            max_new,
            sampling,
            seed,
            initial_constraint,
            ..
        } = prepared;
        let token_bytes = text.token_bytes();
        let end_tokens = self.model.end_tokens().to_vec();
        let arch = self.arch;
        let build_constraint = || Self::build_constraint_for(arch, text, &end_tokens, body, thinking);
        // Phase C (execution prep): encode needed images, then arm `set_images` immediately before generation.
        let image_started = Instant::now();
        // (an image covered by a checkpoint needs no rows, as even a VOID_PASS retry from checkpoints skips past it;
        //  for Inkling, which never retries a void pass, the live held prefix is also safe to skip)
        let held = if self.arch.uses_held_prefix_for_images() {
            self.model.held_prefix(&ids)
        } else {
            self.model.checkpointed_prefix(&ids)
        };
        let rows = self.image_rows(&images, &spans, held)?;
        let image_seconds = image_started.elapsed().as_secs_f64();
        let mut stream = text.stream();
        let mut generated = 0usize;
        let mut first_text: Option<f64> = None;
        let mut decode_error: Option<Failure> = None;
        let cancelled = || cancel.load(Ordering::SeqCst);
        self.model.engines.set_images(spans.iter().map(|&(index, start)| (start, rows[index].clone().unwrap_or_default())).collect());
        // A reply that reasons ends it with the template's `</think>`, its one added token: the deltas
        // go without it and a reasoning_end event marks the place. The same text otherwise written (the
        // reasoning quoting a tag) stays the reasoning's.
        let close_tag = self.arch.close_tag();
        let mut think_close = if thinking { text.added_token(close_tag) } else { None };
        let any_close = text.added_token(close_tag);
        let control_tokens = self.arch.control_tokens(text, any_close);
        let places_kind = self.arch.places_kind(text, think_close, any_close);
        let mut first_metrics: Option<serde_json::Map<String, Value>> = None;
        let mut total_decode_seconds = 0.0f64;
        let mut total_decode_forward = 0u64;
        let mut total_decode_passes = 0u64;
        let mut total_draft = 0u64;
        let mut total_accepted = 0u64;
        let mut total_engine_draft = 0u64;
        let mut total_engine_accepted = 0u64;
        let mut total_marks = 0u64;
        let mut total_mark_seconds = 0.0f64;
        let outcome = generate_guarded(
            &ids,
            max_new,
            loop_guarding(),
            &token_bytes,
            places_kind,
            // (a reply that reasons ends at a second `</think>`; Inkling's and Muse-Glimmer's templates have none of it)
            if thinking && self.arch.ends_on_second_close() { any_close } else { None },
            &cancelled,
            initial_constraint,
            build_constraint,
            |prompt, remaining, going_on, stop, on_token, constraint| {
                let attempt_seed = seed.wrapping_add((prompt.len() - ids.len()) as u64);
                let result = self.model.generate_constrained(
                    prompt,
                    remaining,
                    &sampling,
                    attempt_seed,
                    stop,
                    &mut |done, total| {
                        if !going_on {
                            output.send(&json!({"id": id, "event": "progress", "done": done, "total": total}));
                        }
                    },
                    on_token,
                    constraint,
                );
                if result.is_ok() {
                    let metrics = &self.model.last_metrics;
                    total_decode_seconds += metrics.get("decode_seconds").and_then(Value::as_f64).unwrap_or(0.0);
                    total_decode_forward += metrics.get("decode_forward_tokens").and_then(Value::as_u64).unwrap_or(0);
                    total_decode_passes += metrics.get("decode_passes").and_then(Value::as_u64).unwrap_or(0);
                    total_draft += metrics.get("draft_tokens").and_then(Value::as_u64).unwrap_or(0);
                    total_accepted += metrics.get("accepted_drafts").and_then(Value::as_u64).unwrap_or(0);
                    total_engine_draft += metrics.get("engine_draft_tokens").and_then(Value::as_u64).unwrap_or(0);
                    total_engine_accepted += metrics.get("accepted_engine_drafts").and_then(Value::as_u64).unwrap_or(0);
                    total_marks += metrics.get("marks").and_then(Value::as_u64).unwrap_or(0);
                    total_mark_seconds += metrics.get("mark_seconds").and_then(Value::as_f64).unwrap_or(0.0);
                    if first_metrics.is_none() {
                        first_metrics = Some(metrics.clone());
                    }
                }
                result
            },
            |token| {
                generated += 1;
                match stream.push(token) {
                    Ok(delta) => {
                        if let Some((event_name, controls)) = &control_tokens {
                            if let Some(&(_, tag, kind)) = controls.iter().find(|&&(tok, _, _)| tok == Some(token)) {
                                let before = delta.strip_suffix(tag).unwrap_or(&delta);
                                if !before.is_empty() {
                                    first_text.get_or_insert_with(|| started.elapsed().as_secs_f64());
                                    output.send(&json!({"id": id, "event": "delta", "content": before, "tokens": generated}));
                                }
                                if kind == "think_close" {
                                    think_close = None;
                                }
                                output.send(&json!({"id": id, "event": event_name, "kind": kind, "tokens": generated}));
                            } else if !delta.is_empty() {
                                first_text.get_or_insert_with(|| started.elapsed().as_secs_f64());
                                output.send(&json!({"id": id, "event": "delta", "content": delta, "tokens": generated}));
                            }
                        } else {
                            let ended = think_close == Some(token);
                            let delta = crate::worker::reply_text(delta, token, any_close);
                            if !delta.is_empty() {
                                first_text.get_or_insert_with(|| started.elapsed().as_secs_f64());
                                output.send(&json!({"id": id, "event": "delta", "content": delta, "tokens": generated}));
                            }
                            if ended {
                                think_close = None;
                                output.send(&json!({"id": id, "event": "reasoning_end", "tokens": generated}));
                            }
                        }
                    }
                    Err(exc) => {
                        decode_error.get_or_insert_with(|| session_lost(exc.to_string()));
                    }
                }
            },
        )
        .map_err(|message| engine_failed(message, concat!(file!(), ":", line!(), " model.generate")))?;
        if let Some(failure) = decode_error {
            return Err(failure);
        }
        let rest = stream.finish().map_err(|exc| session_lost(exc.to_string()))?;
        if !rest.is_empty() {
            output.send(&json!({"id": id, "event": "delta", "content": rest, "tokens": generated}));
        }
        let finish_reason = if cancelled() {
            "cancelled"
        } else if generated == max_new {
            "length"
        } else {
            "stop"
        };
        let mut timings = first_metrics.unwrap_or_else(|| self.model.last_metrics.clone());
        if outcome.loops > 0 {
            let steps = generated.saturating_sub(1);
            timings.insert("generated_tokens".into(), json!(generated));
            timings.insert("decode_seconds".into(), json!(total_decode_seconds));
            timings.insert("decode_forward_tokens".into(), json!(total_decode_forward));
            timings.insert("decode_passes".into(), json!(total_decode_passes));
            timings.insert("draft_tokens".into(), json!(total_draft));
            timings.insert("accepted_drafts".into(), json!(total_accepted));
            timings.insert("engine_draft_tokens".into(), json!(total_engine_draft));
            timings.insert("accepted_engine_drafts".into(), json!(total_engine_accepted));
            timings.insert("marks".into(), json!(total_marks));
            timings.insert("mark_seconds".into(), json!(total_mark_seconds));
            timings.insert("decode_tokens_per_second".into(),
                           if steps > 0 && total_decode_seconds > 0.0 { json!(steps as f64 / total_decode_seconds) } else { Value::Null });
            timings.insert("loops".into(), json!(outcome.loops));
            timings.insert("loop_dropped_tokens".into(), json!(outcome.loop_dropped));
        }
        timings.insert("encode_seconds".into(), json!(encode_seconds));
        if !spans.is_empty() {
            timings.insert("images".into(), json!(spans.len()));
            timings.insert("image_seconds".into(), json!(image_seconds));
        }
        timings.insert("first_text_seconds".into(), json!(first_text));
        if let Some(seconds) = kept_seconds {
            timings.insert("kept_seconds".into(), json!(seconds));
        }
        timings.insert("request_seconds".into(), json!(started.elapsed().as_secs_f64()));
        let cached = timings.get("cached_tokens").and_then(Value::as_u64).unwrap_or(0);
        Ok(json!({
            "id": id, "event": "done", "finish_reason": finish_reason,
            "usage": {"prompt_tokens": ids.len(), "completion_tokens": generated, "total_tokens": ids.len() + generated,
                      "cached_tokens": cached},
            "gpu": gpu_info_or_null(self.model.info(), concat!(file!(), ":", line!(), " model.info")),
            "overview": self.model.overview(false),
            "timings": timings,
        }))
    }
}

enum StartTaskOutcome<'t> {
    Started(ActiveTask<'t>),
    Requeue(QueuedRun),
    Failed(String, Failure),
}

/// Acquire an S1 slot and initialize a resumable [`ActiveTask`] for multi-slot timeslice execution.
fn start_active_task<'t, E: Engines>(
    served: &mut Loaded<E>,
    text: &'t Text,
    q: QueuedRun,
    combined_single: bool,
) -> StartTaskOutcome<'t> {
    let QueuedRun { id, body, prepared, cancel, started, kept_seconds } = q;
    let slot = if combined_single {
        if let Err(err) = served.model.enter_combined_single() {
            return StartTaskOutcome::Failed(id, engine_failed(err, "enter_combined_single"));
        }
        0
    } else {
        // P1-3 (`SharedPaged`): check whether active slots leave enough physical KV pages BEFORE
        // acquiring or evicting any slot, cleanly requeueing instead of failing when pool is full.
        if served.model.slot_layout() == SlotLayout::SharedPaged
            && !served.model.can_admit_paged_tokens(&prepared.ids, prepared.max_new)
        {
            return StartTaskOutcome::Requeue(QueuedRun { id, body, prepared, cancel, started, kept_seconds });
        }
        match served.model.acquire_slot(&prepared.ids) {
            Ok(Some(slot)) => slot,
            Ok(None) => return StartTaskOutcome::Failed(id, refused("no free S1 slot available")),
            Err(err) => return StartTaskOutcome::Failed(id, engine_failed(err, "acquire_slot")),
        }
    };
    // Re-align `ids`/`spans` if the actually acquired slot has a different held prefix.
    let prepared = {
        let cur_held = served.model.held_slot(slot);
        let cur_digest = straydog_engine::prefix::tokens_digest(cur_held);
        if cur_held.len() != prepared.held_len || cur_digest != prepared.held_digest {
            match served.prepare_run(text, &body, started, Some(slot)) {
                Ok(fresh) => {
                    // If re-alignment expanded the prompt past `split_slot_context`, release the
                    // split slot and re-queue for exclusive combined-single execution (P1-2).
                    if fresh.needs_combined && !combined_single {
                        let _ = served.model.finish_slot(slot, false);
                        return StartTaskOutcome::Requeue(QueuedRun {
                            id,
                            body,
                            prepared: fresh,
                            cancel,
                            started,
                            kept_seconds,
                        });
                    }
                    // If re-alignment increased required SharedPaged pages past current headroom,
                    // preserve any prior held state on `slot` and re-queue instead of failing.
                    if served.model.slot_layout() == SlotLayout::SharedPaged
                        && !combined_single
                        && !served.model.can_admit_paged_for_slot_tokens(slot, &fresh.ids, fresh.max_new)
                    {
                        let keep_prior = !served.model.held_slot(slot).is_empty();
                        let _ = served.model.finish_slot(slot, keep_prior);
                        return StartTaskOutcome::Requeue(QueuedRun {
                            id,
                            body,
                            prepared: fresh,
                            cancel,
                            started,
                            kept_seconds,
                        });
                    }
                    fresh
                }
                Err(failure) => {
                    if combined_single {
                        let _ = served.model.exit_combined_single();
                    } else {
                        let _ = served.model.finish_slot(slot, false);
                    }
                    return StartTaskOutcome::Failed(id, failure);
                }
            }
        } else {
            prepared
        }
    };
    let PreparedRun {
        ids,
        spans,
        images,
        encode_seconds,
        thinking,
        max_new,
        sampling,
        seed,
        initial_constraint,
        held_len,
        held_digest,
        needs_combined,
    } = prepared;
    let image_started = Instant::now();
    let held_prefix = if served.arch.uses_held_prefix_for_images() {
        let h = served.model.held_slot(slot);
        h.iter().zip(&ids).take_while(|(a, b)| a == b).count()
    } else {
        served.model.checkpointed_prefix(&ids)
    };
    let rows = match served.image_rows(&images, &spans, held_prefix) {
        Ok(rows) => rows,
        Err(failure) => {
            if combined_single {
                let _ = served.model.exit_combined_single();
            } else {
                let _ = served.model.finish_slot(slot, false);
            }
            return StartTaskOutcome::Failed(id, failure);
        }
    };
    let image_seconds = image_started.elapsed().as_secs_f64();
    let images_spans: Vec<(usize, Arc<Vec<f32>>)> = spans
        .iter()
        .map(|&(index, start)| (start, rows[index].clone().unwrap_or_default()))
        .collect();
    let image_count = spans.len();
    let token_bytes = text.token_bytes();
    let close_tag = served.arch.close_tag();
    let think_close = if thinking { text.added_token(close_tag) } else { None };
    let any_close = text.added_token(close_tag);
    let control_tokens = served.arch.control_tokens(text, any_close);
    let places_kind = served.arch.places_kind(text, think_close, any_close);
    let close_ends = if thinking && served.arch.ends_on_second_close() { any_close } else { None };
    let session_task = match served.model.start_task_on_slot(slot, &ids, max_new, &sampling, seed, &mut |_, _| {}) {
        Ok(task) => task,
        Err(err) => {
            if !combined_single && err.contains("lacks free pages for admission") {
                let keep_prior = !served.model.held_slot(slot).is_empty();
                let _ = served.model.finish_slot(slot, keep_prior);
                return StartTaskOutcome::Requeue(QueuedRun {
                    id,
                    body,
                    prepared: PreparedRun {
                        ids,
                        spans,
                        images,
                        encode_seconds,
                        thinking,
                        max_new,
                        sampling,
                        seed,
                        initial_constraint,
                        held_len,
                        held_digest,
                        needs_combined,
                    },
                    cancel,
                    started,
                    kept_seconds,
                });
            }
            if combined_single {
                let _ = served.model.exit_combined_single();
            } else {
                let _ = served.model.finish_slot(slot, false);
            }
            return StartTaskOutcome::Failed(id, engine_failed(err, "start_task_on_slot"));
        }
    };
    let guarded = GuardedState::new(
        &ids,
        max_new,
        loop_guarding(),
        &token_bytes,
        places_kind,
        close_ends,
        initial_constraint,
    );
    let places = ReplyPlaces::new(places_kind);
    StartTaskOutcome::Started(ActiveTask {
        id,
        slot,
        combined_single,
        body,
        cancel,
        started,
        encode_seconds,
        image_seconds,
        kept_seconds,
        prompt_len: ids.len(),
        image_count,
        images_spans,
        sampling,
        seed,
        thinking,
        think_close,
        any_close,
        control_tokens,
        stream: Some(text.stream()),
        generated: 0,
        first_text: None,
        decode_error: None,
        guarded,
        places,
        answered: 0,
        found_loop: None,
        closed_again: false,
        void_retried: false,
        session_task,
        first_metrics: None,
        total_decode_seconds: 0.0,
        total_decode_forward: 0,
        total_decode_passes: 0,
        total_draft: 0,
        total_accepted: 0,
        total_engine_draft: 0,
        total_engine_accepted: 0,
        total_marks: 0,
        total_mark_seconds: 0.0,
    })
}

#[allow(clippy::too_many_arguments)]
fn emit_token_live(
    id: &str,
    started: Instant,
    generated: &mut usize,
    first_text: &mut Option<f64>,
    think_close: &mut Option<u32>,
    any_close: Option<u32>,
    control_tokens: &Option<(&'static str, Vec<(Option<u32>, &'static str, &'static str)>)>,
    stream: &mut Option<straydog_engine::text::Detokenizer<'_>>,
    decode_error: &mut Option<Failure>,
    output: &Output,
    token: u32,
) {
    *generated += 1;
    let Some(detok) = stream.as_mut() else { return };
    match detok.push(token) {
        Ok(delta) => {
            if let Some((event_name, controls)) = control_tokens {
                if let Some(&(_, tag, kind)) = controls.iter().find(|&&(tok, _, _)| tok == Some(token)) {
                    let before = delta.strip_suffix(tag).unwrap_or(&delta);
                    if !before.is_empty() {
                        first_text.get_or_insert_with(|| started.elapsed().as_secs_f64());
                        output.send(&json!({"id": id, "event": "delta", "content": before, "tokens": *generated}));
                    }
                    if kind == "think_close" {
                        *think_close = None;
                    }
                    output.send(&json!({"id": id, "event": event_name, "kind": kind, "tokens": *generated}));
                } else if !delta.is_empty() {
                    first_text.get_or_insert_with(|| started.elapsed().as_secs_f64());
                    output.send(&json!({"id": id, "event": "delta", "content": delta, "tokens": *generated}));
                }
            } else {
                let ended = *think_close == Some(token);
                let delta = crate::worker::reply_text(delta, token, any_close);
                if !delta.is_empty() {
                    first_text.get_or_insert_with(|| started.elapsed().as_secs_f64());
                    output.send(&json!({"id": id, "event": "delta", "content": delta, "tokens": *generated}));
                }
                if ended {
                    *think_close = None;
                    output.send(&json!({"id": id, "event": "reasoning_end", "tokens": *generated}));
                }
            }
        }
        Err(exc) => {
            decode_error.get_or_insert_with(|| session_lost(exc.to_string()));
        }
    }
}

fn emit_active_token(task: &mut ActiveTask, output: &Output, token: u32) {
    emit_token_live(
        &task.id,
        task.started,
        &mut task.generated,
        &mut task.first_text,
        &mut task.think_close,
        task.any_close,
        &task.control_tokens,
        &mut task.stream,
        &mut task.decode_error,
        output,
        token,
    );
}

/// Advance one [`ActiveTask`] by at most `budget`. Returns `Ok(true)` if the task yielded and
/// should continue on a future quantum, `Ok(false)` when complete (ready for `build_active_done`),
/// or `Err(Failure)` on error.
fn step_active_task<E: Engines>(
    served: &mut Loaded<E>,
    text: &Text,
    output: &Output,
    task: &mut ActiveTask,
    budget: StepBudget,
) -> Result<bool, Failure> {
    if task.cancel.load(Ordering::SeqCst) {
        return Ok(false);
    }
    // Switch S1 slot BEFORE setting per-task image spans so images never leak into the previous
    // conversation's slot (P0-1).
    served
        .model
        .switch_slot(task.slot)
        .map_err(|e| engine_failed(e, "switch_slot"))?;
    served.model.engines.set_images(task.images_spans.clone());
    let looped_flag = AtomicBool::new(task.found_loop.is_some());
    let closed_flag = AtomicBool::new(task.closed_again);
    let cancel_ref = &task.cancel;
    let stop = || {
        cancel_ref.load(Ordering::SeqCst)
            || looped_flag.load(Ordering::SeqCst)
            || closed_flag.load(Ordering::SeqCst)
    };
    let step_res = {
        let ActiveTask {
            ref id,
            started,
            ref mut think_close,
            any_close,
            ref control_tokens,
            ref mut stream,
            ref mut generated,
            ref mut first_text,
            ref mut decode_error,
            ref mut guarded,
            ref mut places,
            ref mut answered,
            ref mut found_loop,
            ref mut closed_again,
            ref mut session_task,
            ..
        } = *task;
        let going_on = guarded.going_on;
        let GuardedState {
            ref mut reply,
            ref mut waiting,
            ref mut sent,
            ref mut guard,
            guarding,
            ref token_bytes,
            close_ends,
            ref mut constraint,
            ..
        } = *guarded;
        let cached = session_task.prefill_cached();
        let mut on_progress = |done: usize, total: usize| {
            if !going_on {
                output.send(&json!({"id": id, "event": "progress", "done": done, "total": total, "cached": cached}));
            }
        };
        // Stream tokens in real time inside the emit callback (guard -> detokenize -> delta) so
        // first-token latency (`first_text_seconds`) never waits for the 48-token quantum and loop
        // guard / second `</think>` halt immediately (P0-3).
        let mut on_token = |token: u32| {
            if looped_flag.load(Ordering::SeqCst) || closed_flag.load(Ordering::SeqCst) || decode_error.is_some() {
                return;
            }
            if close_ends == Some(token) && !places.reasoning {
                if *answered > 0 && !places.in_tool {
                    *closed_again = true;
                    closed_flag.store(true, Ordering::SeqCst);
                }
                return;
            }
            let worded = !token_bytes.bytes_of(token).iter().all(u8::is_ascii_whitespace);
            if !places.reasoning && worded {
                *answered += 1;
            }
            reply.push(token);
            let bounds = if places.reasoning { loop_guard::REASONING } else { loop_guard::ANSWER };
            let seen = guard.push(token, bounds, loop_guard::word(token_bytes.bytes_of(token)));
            places.push(token, token_bytes);
            match seen {
                Seen::Loop { keep, period } if guarding && !places.in_tool => {
                    *found_loop = Some((keep, period));
                    looped_flag.store(true, Ordering::SeqCst);
                }
                Seen::Repeating if guarding && !places.in_tool => {
                    waiting.push(token);
                }
                _ => {
                    for held in waiting.drain(..) {
                        *sent += 1;
                        emit_token_live(
                            id, started, generated, first_text, think_close, any_close, control_tokens,
                            stream, decode_error, output, held,
                        );
                    }
                    *sent += 1;
                    emit_token_live(
                        id, started, generated, first_text, think_close, any_close, control_tokens,
                        stream, decode_error, output, token,
                    );
                }
            }
        };
        session_task.step(
            &mut served.model,
            budget,
            &stop,
            &mut on_progress,
            &mut on_token,
            constraint.as_mut(),
        )
    };

    if let Some(failure) = task.decode_error.take() {
        return Err(failure);
    }

    match step_res {
        Ok(StepOutcome::Yield { .. } | StepOutcome::NeedPagedPreempt) => {
            if let Some((keep, period)) = task.found_loop.take() {
                return handle_active_loop_retry(served, text, output, task, keep, period);
            }
            if task.closed_again || task.cancel.load(Ordering::SeqCst) {
                return finish_active_stream(task, output);
            }
            Ok(true)
        }
        Ok(StepOutcome::Done) => {
            let metrics = task.session_task.take_metrics();
            accumulate_task_metrics(task, metrics);
            if let Some((keep, period)) = task.found_loop.take() {
                return handle_active_loop_retry(served, text, output, task, keep, period);
            }
            // Flush any tokens held by loop guard when reply ends cleanly.
            let flush: Vec<u32> = task.guarded.waiting.drain(..).collect();
            for tok in flush {
                task.guarded.sent += 1;
                emit_active_token(task, output, tok);
            }
            finish_active_stream(task, output)
        }
        Err(message) if message.ends_with(PART_LINK_VOID_SUFFIX) && !task.void_retried && !task.cancel.load(Ordering::SeqCst) => {
            // PartLink void pass recovery scoped strictly to this active slot without dropping its
            // `Active` status (Design §5.2, P0-2).
            task.void_retried = true;
            eprintln!(
                "Straydog: a pass was void on slot {} ({message}); the reply goes on from its {} tokens sent",
                task.slot, task.guarded.sent
            );
            served
                .model
                .switch_slot(task.slot)
                .map_err(|e| engine_failed(e, "void_pass_switch"))?;
            served.model.prepare_void_retry_active_slot();
            if task.guarded.reply.len() >= task.guarded.max_new {
                return finish_active_stream(task, output);
            }
            let resume_prompt: Vec<u32> = task
                .guarded
                .prompt_ids
                .iter()
                .chain(&task.guarded.reply)
                .copied()
                .collect();
            let remaining = task.guarded.max_new.saturating_sub(task.guarded.reply.len());
            let attempt_seed = task.seed.wrapping_add(task.guarded.reply.len() as u64);
            task.session_task = served
                .model
                .start_task_on_slot(task.slot, &resume_prompt, remaining, &task.sampling, attempt_seed, &mut |_, _| {})
                .map_err(|e| engine_failed(e, "void_pass_retry"))?;
            Ok(true)
        }
        Err(message) => Err(engine_failed(message, concat!(file!(), ":", line!(), " model.step"))),
    }
}

/// Drive 2+ decode-ready tasks simultaneously via E2 continuous slot batching (`Muse-Glimmer`).
/// Runs batched rounds up to `quantum` tokens per task (matching E1 fairness during concurrent
/// prefill, P1-1), yielding immediately when a control/chat job arrives on `queue` or when any
/// participating task finishes, cancels, hits loop guard, or fails. Returns `true` on fatal `EngineLost`.
#[allow(clippy::too_many_arguments)]
fn step_batch_decode_tasks<E: Engines>(
    served: &mut Loaded<E>,
    text: &Text,
    output: &Output,
    tracker: &JobTracker,
    active_tasks: &mut Vec<ActiveTask>,
    start_idx: usize,
    quantum: usize,
    queue: &mpsc::Receiver<Job>,
    deferred_jobs: &mut VecDeque<Job>,
    rooming: &mut bool,
) -> (bool, usize, bool) {
    let max_batch_slots = served.model.batch_max_total_rows();
    let mut batch_tasks: Vec<ActiveTask> = Vec::with_capacity(active_tasks.len());
    let mut other_tasks: Vec<ActiveTask> = Vec::new();
    // Drain in cyclic order starting right after `start_idx` so non-batched tasks (e.g. Prefill)
    // keep exact round-robin fairness when placed at the front of `active_tasks` after the wave (P1-5).
    if !active_tasks.is_empty() {
        let rot = (start_idx + 1) % active_tasks.len();
        active_tasks.rotate_left(rot);
    }
    for task in active_tasks.drain(..) {
        if task.session_task.phase() == Some(StepPhase::Decode)
            && !task.combined_single
            && batch_tasks.len() < max_batch_slots
        {
            batch_tasks.push(task);
        } else {
            other_tasks.push(task);
        }
    }
    // Count tokens including any held in loop-guard `waiting` buffer so quantum cannot stall (P2-4).
    let mut start_counts: Vec<usize> = batch_tasks.iter().map(|t| t.guarded.reply.len()).collect();
    let mut fatal_exit = false;
    let mut made_progress = false;

    while batch_tasks.len() >= 2 {
        // Re-check live batch capacity every iteration so dynamic shrinking never spins.
        let cap_now = served.model.batch_max_total_rows();
        if cap_now < 2 {
            break;
        }
        while batch_tasks.len() > cap_now {
            if let Some(extra) = batch_tasks.pop() {
                start_counts.pop();
                other_tasks.push(extra);
            }
        }
        if batch_tasks.len() < 2 {
            break;
        }
        let pre_round_emitted: usize = batch_tasks.iter().map(|t| t.guarded.reply.len()).sum();
        // Yield promptly whenever a new request or control command arrives (mark `made_progress` so
        // the outer loop services `deferred_jobs` immediately instead of running an extra E1 step, P2-3).
        let mut saw_incoming = false;
        while let Ok(pending) = queue.try_recv() {
            deferred_jobs.push_back(pending);
            saw_incoming = true;
        }
        if saw_incoming {
            made_progress = true;
            break;
        }
        let looped_flags: Vec<AtomicBool> = batch_tasks
            .iter()
            .map(|t| AtomicBool::new(t.found_loop.is_some()))
            .collect();
        let closed_flags: Vec<AtomicBool> = batch_tasks
            .iter()
            .map(|t| AtomicBool::new(t.closed_again))
            .collect();

        // Build per-task stop predicates (cloning Arc<AtomicBool> so batch_tasks can be mutably borrowed).
        let cancels: Vec<Arc<AtomicBool>> = batch_tasks.iter().map(|t| Arc::clone(&t.cancel)).collect();
        let stop_fns: Vec<_> = cancels
            .iter()
            .enumerate()
            .map(|(i, cancel_ref)| {
                let lf = &looped_flags[i];
                let cf = &closed_flags[i];
                move || {
                    cancel_ref.load(Ordering::SeqCst)
                        || lf.load(Ordering::SeqCst)
                        || cf.load(Ordering::SeqCst)
                }
            })
            .collect();

        let round_res = {
            let mut callbacks: Vec<Box<dyn FnMut(u32) + '_>> = Vec::with_capacity(batch_tasks.len());
            let mut task_refs: Vec<(&mut SessionTask, Option<&mut Constraint>)> = Vec::with_capacity(batch_tasks.len());
            for (i, task) in batch_tasks.iter_mut().enumerate() {
                let lf = &looped_flags[i];
                let cf = &closed_flags[i];
                let ActiveTask {
                    ref id,
                    started,
                    ref mut think_close,
                    any_close,
                    ref control_tokens,
                    ref mut stream,
                    ref mut generated,
                    ref mut first_text,
                    ref mut decode_error,
                    ref mut guarded,
                    ref mut places,
                    ref mut answered,
                    ref mut found_loop,
                    ref mut closed_again,
                    ref mut session_task,
                    ..
                } = *task;
                let GuardedState {
                    ref mut reply,
                    ref mut waiting,
                    ref mut sent,
                    ref mut guard,
                    guarding,
                    ref token_bytes,
                    close_ends,
                    ref mut constraint,
                    ..
                } = *guarded;
                let on_token = move |token: u32| {
                    if lf.load(Ordering::SeqCst) || cf.load(Ordering::SeqCst) || decode_error.is_some() {
                        return;
                    }
                    if close_ends == Some(token) && !places.reasoning {
                        if *answered > 0 && !places.in_tool {
                            *closed_again = true;
                            cf.store(true, Ordering::SeqCst);
                        }
                        return;
                    }
                    let worded = !token_bytes.bytes_of(token).iter().all(u8::is_ascii_whitespace);
                    if !places.reasoning && worded {
                        *answered += 1;
                    }
                    reply.push(token);
                    let bounds = if places.reasoning { loop_guard::REASONING } else { loop_guard::ANSWER };
                    let seen = guard.push(token, bounds, loop_guard::word(token_bytes.bytes_of(token)));
                    places.push(token, token_bytes);
                    match seen {
                        Seen::Loop { keep, period } if guarding && !places.in_tool => {
                            *found_loop = Some((keep, period));
                            lf.store(true, Ordering::SeqCst);
                        }
                        Seen::Repeating if guarding && !places.in_tool => {
                            waiting.push(token);
                        }
                        _ => {
                            for held in waiting.drain(..) {
                                *sent += 1;
                                emit_token_live(
                                    id, started, generated, first_text, think_close, any_close, control_tokens,
                                    stream, decode_error, output, held,
                                );
                            }
                            *sent += 1;
                            emit_token_live(
                                id, started, generated, first_text, think_close, any_close, control_tokens,
                                stream, decode_error, output, token,
                            );
                        }
                    }
                };
                callbacks.push(Box::new(on_token));
                task_refs.push((session_task, constraint.as_mut()));
            }
            let mut entries: Vec<BatchDecodeEntry<'_>> = task_refs
                .into_iter()
                .zip(callbacks.iter_mut())
                .enumerate()
                .map(|(i, ((task, constraint), cb))| BatchDecodeEntry {
                    task,
                    cancelled: &stop_fns[i],
                    emit: cb.as_mut(),
                    constraint,
                })
                .collect();
            served.model.step_batch_decode_round(&mut entries)
        };

        let outcomes = match round_res {
            Ok(outcomes) => outcomes,
            Err(err) => {
                // Fatal pre-forward error (e.g. switch_slot / draft fault): fail all participating tasks cleanly.
                let failure = engine_failed(err, "step_batch_decode_round");
                let is_fatal = failure.class == ErrorClass::EngineLost;
                for task in batch_tasks.drain(..) {
                    let slot = task.slot;
                    let id = task.id;
                    let _ = served.model.finish_slot(slot, false);
                    tracker.finish(&id);
                    output.send(&failure_event(&id, engine_failed(failure.message.clone(), "batch_decode")));
                }
                if is_fatal {
                    fatal_exit = true;
                }
                break;
            }
        };

        // Post-round handling AFTER all slots committed and 3-layer active_slot is synced (P1-6).
        let mut survivors: Vec<ActiveTask> = Vec::with_capacity(batch_tasks.len());
        let mut any_transition = false;
        for (mut task, outcome) in batch_tasks.into_iter().zip(outcomes) {
            if let Some(failure) = task.decode_error.take() {
                let slot = task.slot;
                let id = task.id;
                let is_fatal = failure.class == ErrorClass::EngineLost;
                let _ = served.model.finish_slot(slot, false);
                tracker.finish(&id);
                output.send(&failure_event(&id, failure));
                any_transition = true;
                if is_fatal {
                    fatal_exit = true;
                }
                continue;
            }
            match outcome {
                BatchTaskOutcome::Continue => {
                    if let Some((keep, period)) = task.found_loop.take() {
                        any_transition = true;
                        match handle_active_loop_retry(served, text, output, &mut task, keep, period) {
                            Ok(true) => other_tasks.push(task),
                            Ok(false) => {
                                let keep_slot = !task.cancel.load(Ordering::SeqCst);
                                let slot = task.slot;
                                let id = task.id.clone();
                                let mut done = build_active_done(served, task);
                                let _ = served.model.finish_slot(slot, keep_slot);
                                let adm = served.model.enforce_admission(0);
                                tracker.set_pressure_str(adm.pressure);
                                tracker.set_effective_parallel(adm.effective_parallel);
                                done["pressure"] = adm.pressure.into();
                                done["effective_parallel"] = adm.effective_parallel.into();
                                tracker.finish(&id);
                                output.send(&done);
                                *rooming = true;
                            }
                            Err(failure) => {
                                let slot = task.slot;
                                let id = task.id;
                                let is_fatal = failure.class == ErrorClass::EngineLost;
                                let _ = served.model.finish_slot(slot, false);
                                tracker.finish(&id);
                                output.send(&failure_event(&id, failure));
                                if is_fatal {
                                    fatal_exit = true;
                                }
                            }
                        }
                    } else if task.closed_again || task.cancel.load(Ordering::SeqCst) {
                        any_transition = true;
                        match finish_active_stream(&mut task, output) {
                            Ok(_) => {
                                let keep_slot = !task.cancel.load(Ordering::SeqCst);
                                let slot = task.slot;
                                let id = task.id.clone();
                                let mut done = build_active_done(served, task);
                                let _ = served.model.finish_slot(slot, keep_slot);
                                let adm = served.model.enforce_admission(0);
                                tracker.set_pressure_str(adm.pressure);
                                tracker.set_effective_parallel(adm.effective_parallel);
                                done["pressure"] = adm.pressure.into();
                                done["effective_parallel"] = adm.effective_parallel.into();
                                tracker.finish(&id);
                                output.send(&done);
                                *rooming = true;
                            }
                            Err(failure) => {
                                let slot = task.slot;
                                let id = task.id;
                                let is_fatal = failure.class == ErrorClass::EngineLost;
                                let _ = served.model.finish_slot(slot, false);
                                tracker.finish(&id);
                                output.send(&failure_event(&id, failure));
                                if is_fatal {
                                    fatal_exit = true;
                                }
                            }
                        }
                    } else {
                        survivors.push(task);
                    }
                }
                BatchTaskOutcome::Done => {
                    any_transition = true;
                    let metrics = task.session_task.take_metrics();
                    accumulate_task_metrics(&mut task, metrics);
                    if let Some((keep, period)) = task.found_loop.take() {
                        match handle_active_loop_retry(served, text, output, &mut task, keep, period) {
                            Ok(true) => {
                                other_tasks.push(task);
                                continue;
                            }
                            Ok(false) => {}
                            Err(failure) => {
                                let slot = task.slot;
                                let id = task.id;
                                let is_fatal = failure.class == ErrorClass::EngineLost;
                                let _ = served.model.finish_slot(slot, false);
                                tracker.finish(&id);
                                output.send(&failure_event(&id, failure));
                                if is_fatal {
                                    fatal_exit = true;
                                }
                                continue;
                            }
                        }
                    }
                    let flush: Vec<u32> = task.guarded.waiting.drain(..).collect();
                    for tok in flush {
                        task.guarded.sent += 1;
                        emit_active_token(&mut task, output, tok);
                    }
                    match finish_active_stream(&mut task, output) {
                        Ok(_) => {
                            let keep_slot = !task.cancel.load(Ordering::SeqCst);
                            let slot = task.slot;
                            let id = task.id.clone();
                            let mut done = build_active_done(served, task);
                            let _ = served.model.finish_slot(slot, keep_slot);
                            let adm = served.model.enforce_admission(0);
                            tracker.set_pressure_str(adm.pressure);
                            tracker.set_effective_parallel(adm.effective_parallel);
                            done["pressure"] = adm.pressure.into();
                            done["effective_parallel"] = adm.effective_parallel.into();
                            tracker.finish(&id);
                            output.send(&done);
                            *rooming = true;
                        }
                        Err(failure) => {
                            let slot = task.slot;
                            let id = task.id;
                            let is_fatal = failure.class == ErrorClass::EngineLost;
                            let _ = served.model.finish_slot(slot, false);
                            tracker.finish(&id);
                            output.send(&failure_event(&id, failure));
                            if is_fatal {
                                fatal_exit = true;
                            }
                        }
                    }
                }
                BatchTaskOutcome::Failed(message) => {
                    any_transition = true;
                    if message.ends_with(PART_LINK_VOID_SUFFIX)
                        && !task.void_retried
                        && !task.cancel.load(Ordering::SeqCst)
                    {
                        task.void_retried = true;
                        eprintln!(
                            "Straydog: a batched pass was void on slot {} ({message}); resuming from {} tokens sent",
                            task.slot, task.guarded.sent
                        );
                        if task.guarded.reply.len() >= task.guarded.max_new {
                            match finish_active_stream(&mut task, output) {
                                Ok(_) => {
                                    let slot = task.slot;
                                    let id = task.id.clone();
                                    let mut done = build_active_done(served, task);
                                    let _ = served.model.finish_slot(slot, true);
                                    let adm = served.model.enforce_admission(0);
                                    tracker.set_pressure_str(adm.pressure);
                                    tracker.set_effective_parallel(adm.effective_parallel);
                                    done["pressure"] = adm.pressure.into();
                                    done["effective_parallel"] = adm.effective_parallel.into();
                                    tracker.finish(&id);
                                    output.send(&done);
                                    *rooming = true;
                                }
                                Err(failure) => {
                                    let slot = task.slot;
                                    let id = task.id;
                                    let is_fatal = failure.class == ErrorClass::EngineLost;
                                    let _ = served.model.finish_slot(slot, false);
                                    tracker.finish(&id);
                                    output.send(&failure_event(&id, failure));
                                    if is_fatal {
                                        fatal_exit = true;
                                    }
                                    *rooming = true;
                                }
                            }
                            continue;
                        }
                        let resume_prompt: Vec<u32> = task
                            .guarded
                            .prompt_ids
                            .iter()
                            .chain(&task.guarded.reply)
                            .copied()
                            .collect();
                        let remaining = task.guarded.max_new.saturating_sub(task.guarded.reply.len());
                        let attempt_seed = task.seed.wrapping_add(task.guarded.reply.len() as u64);
                        match served
                            .model
                            .switch_slot(task.slot)
                            .and_then(|()| {
                                served.model.prepare_void_retry_active_slot();
                                served.model.start_task_on_slot(
                                    task.slot,
                                    &resume_prompt,
                                    remaining,
                                    &task.sampling,
                                    attempt_seed,
                                    &mut |_, _| {},
                                )
                            }) {
                            Ok(restarted) => {
                                task.session_task = restarted;
                                other_tasks.push(task);
                                continue;
                            }
                            Err(err) => {
                                let slot = task.slot;
                                let id = task.id;
                                let failure = engine_failed(err, "batch_void_retry");
                                let is_fatal = failure.class == ErrorClass::EngineLost;
                                let _ = served.model.finish_slot(slot, false);
                                tracker.finish(&id);
                                output.send(&failure_event(&id, failure));
                                if is_fatal {
                                    fatal_exit = true;
                                }
                                continue;
                            }
                        }
                    }
                    let slot = task.slot;
                    let id = task.id;
                    let failure = engine_failed(message, "step_batch_decode");
                    let is_fatal = failure.class == ErrorClass::EngineLost;
                    let _ = served.model.finish_slot(slot, false);
                    let adm = served.model.enforce_admission(0);
                    tracker.set_pressure_str(adm.pressure);
                    tracker.set_effective_parallel(adm.effective_parallel);
                    tracker.finish(&id);
                    output.send(&failure_event(&id, failure));
                    if is_fatal {
                        fatal_exit = true;
                    }
                    *rooming = true;
                }
            }
        }
        batch_tasks = survivors;
        let post_round_emitted: usize = batch_tasks.iter().map(|t| t.guarded.reply.len()).sum();
        let round_progress = post_round_emitted > pre_round_emitted || any_transition;
        if round_progress {
            made_progress = true;
        } else {
            // Zero progress (e.g. E2 capacity fallback to E1): exit E2 loop cleanly so caller runs E1.
            break;
        }
        if fatal_exit || any_transition {
            break;
        }
        // Run up to `quantum` tokens per batch wave so decode gets full E1-equivalent share even
        // when another slot is in long prefill (P1-1, P2-4).
        let max_emitted_delta = batch_tasks
            .iter()
            .zip(&start_counts)
            .map(|(t, &s0)| t.guarded.reply.len().saturating_sub(s0))
            .max()
            .unwrap_or(0);
        if max_emitted_delta >= quantum {
            break;
        }
    }

    let other_count = other_tasks.len();
    active_tasks.extend(other_tasks);
    active_tasks.extend(batch_tasks);
    (fatal_exit, other_count, made_progress)
}

fn accumulate_task_metrics(task: &mut ActiveTask, metrics: serde_json::Map<String, Value>) {
    task.total_decode_seconds += metrics.get("decode_seconds").and_then(Value::as_f64).unwrap_or(0.0);
    task.total_decode_forward += metrics.get("decode_forward_tokens").and_then(Value::as_u64).unwrap_or(0);
    task.total_decode_passes += metrics.get("decode_passes").and_then(Value::as_u64).unwrap_or(0);
    task.total_draft += metrics.get("draft_tokens").and_then(Value::as_u64).unwrap_or(0);
    task.total_accepted += metrics.get("accepted_drafts").and_then(Value::as_u64).unwrap_or(0);
    task.total_engine_draft += metrics.get("engine_draft_tokens").and_then(Value::as_u64).unwrap_or(0);
    task.total_engine_accepted += metrics.get("accepted_engine_drafts").and_then(Value::as_u64).unwrap_or(0);
    task.total_marks += metrics.get("marks").and_then(Value::as_u64).unwrap_or(0);
    task.total_mark_seconds += metrics.get("mark_seconds").and_then(Value::as_f64).unwrap_or(0.0);
    if task.first_metrics.is_none() && !metrics.is_empty() {
        task.first_metrics = Some(metrics);
    }
}

fn handle_active_loop_retry<E: Engines>(
    served: &mut Loaded<E>,
    text: &Text,
    output: &Output,
    task: &mut ActiveTask,
    keep: usize,
    period: usize,
) -> Result<bool, Failure> {
    let end_tokens = served.model.end_tokens().to_vec();
    let arch = served.arch;
    let body = &task.body;
    let thinking = task.thinking;
    let mut build_constraint = || Loaded::<E>::build_constraint_for(arch, text, &end_tokens, body, thinking);
    let cancelled = || task.cancel.load(Ordering::SeqCst);
    let resume = task
        .guarded
        .transition_decode_to_prefill(keep, period, &cancelled, &mut build_constraint)
        .map_err(refused)?;
    if !resume {
        return finish_active_stream(task, output);
    }
    task.places = ReplyPlaces::from_reply(task.guarded.places_kind, &task.guarded.reply, &task.guarded.token_bytes);
    let worded = |tok: u32| !task.guarded.token_bytes.bytes_of(tok).iter().all(u8::is_ascii_whitespace);
    task.answered = task
        .guarded
        .close_ends
        .and_then(|close| task.guarded.reply.iter().position(|&t| t == close))
        .map_or(0, |at| task.guarded.reply[at + 1..].iter().filter(|&&t| worded(t)).count());
    let remaining = task.guarded.max_new.saturating_sub(task.guarded.reply.len());
    let attempt_seed = task.seed.wrapping_add((task.guarded.prompt.len() - task.prompt_len) as u64);
    task.session_task = served
        .model
        .start_task_on_slot(task.slot, &task.guarded.prompt, remaining, &task.sampling, attempt_seed, &mut |_, _| {})
        .map_err(|e| engine_failed(e, "loop_retry"))?;
    Ok(true)
}

fn finish_active_stream(task: &mut ActiveTask, output: &Output) -> Result<bool, Failure> {
    if let Some(stream) = task.stream.take() {
        let rest = stream.finish().map_err(|exc| session_lost(exc.to_string()))?;
        if !rest.is_empty() {
            output.send(&json!({"id": task.id, "event": "delta", "content": rest, "tokens": task.generated}));
        }
    }
    Ok(false)
}

fn build_active_done<E: Engines>(served: &Loaded<E>, task: ActiveTask) -> Value {
    let finish_reason = if task.cancel.load(Ordering::SeqCst) {
        "cancelled"
    } else if task.generated == task.guarded.max_new {
        "length"
    } else {
        "stop"
    };
    let mut timings = task.first_metrics.unwrap_or_default();
    if task.guarded.loops > 0 {
        let steps = task.generated.saturating_sub(1);
        timings.insert("generated_tokens".into(), json!(task.generated));
        timings.insert("decode_seconds".into(), json!(task.total_decode_seconds));
        timings.insert("decode_forward_tokens".into(), json!(task.total_decode_forward));
        timings.insert("decode_passes".into(), json!(task.total_decode_passes));
        timings.insert("draft_tokens".into(), json!(task.total_draft));
        timings.insert("accepted_drafts".into(), json!(task.total_accepted));
        timings.insert("engine_draft_tokens".into(), json!(task.total_engine_draft));
        timings.insert("accepted_engine_drafts".into(), json!(task.total_engine_accepted));
        timings.insert("marks".into(), json!(task.total_marks));
        timings.insert("mark_seconds".into(), json!(task.total_mark_seconds));
        timings.insert(
            "decode_tokens_per_second".into(),
            if steps > 0 && task.total_decode_seconds > 0.0 {
                json!(steps as f64 / task.total_decode_seconds)
            } else {
                Value::Null
            },
        );
        timings.insert("loops".into(), json!(task.guarded.loops));
        timings.insert("loop_dropped_tokens".into(), json!(task.guarded.loop_dropped));
    }
    if task.void_retried {
        timings.insert("void_pass_retried".into(), json!(true));
    }
    timings.insert("encode_seconds".into(), json!(task.encode_seconds));
    if task.image_count > 0 {
        timings.insert("images".into(), json!(task.image_count));
        timings.insert("image_seconds".into(), json!(task.image_seconds));
    }
    timings.insert("first_text_seconds".into(), json!(task.first_text));
    if let Some(seconds) = task.kept_seconds {
        timings.insert("kept_seconds".into(), json!(seconds));
    }
    timings.insert("request_seconds".into(), json!(task.started.elapsed().as_secs_f64()));
    let cached = timings.get("cached_tokens").and_then(Value::as_u64).unwrap_or(0);
    json!({
        "id": task.id, "event": "done", "finish_reason": finish_reason,
        "usage": {
            "prompt_tokens": task.prompt_len,
            "completion_tokens": task.generated,
            "total_tokens": task.prompt_len + task.generated,
            "cached_tokens": cached,
        },
        "gpu": gpu_info_or_null(served.model.info(), concat!(file!(), ":", line!(), " model.info")),
        "overview": served.model.overview(false),
        "timings": timings,
    })
}

impl<E: Engines> Loaded<E> {
    /// The span rows of the placed images (by index; none for an image the prompt does not hold, or one whose
    /// positions all lie in the `held` prefix the session goes on from): those encoded lately kept, the others
    /// encoded together.
    fn image_rows(&mut self, images: &[images::Image], spans: &[(usize, usize)], held: usize) -> Result<Vec<Option<Arc<Vec<f32>>>>, Failure> {
        let mut rows: Vec<Option<Arc<Vec<f32>>>> = vec![None; images.len()];
        let mut missing = Vec::new();
        for &(index, start) in spans {
            if passed(start, images[index].shape.tokens(), held) {
                continue;
            }
            match self.encoded.iter().position(|(digest, _, _)| *digest == images[index].digest) {
                Some(at) => {
                    let kept = self.encoded.remove(at);
                    rows[index] = Some(kept.1.clone());
                    self.encoded.push(kept);
                }
                None if !missing.contains(&index) => missing.push(index),
                None => {}
            }
        }
        if missing.is_empty() {
            return Ok(rows);
        }
        // (an image taken as known had its rows above: one with no input here would be a mistake of this worker's, said and not served)
        let gone = || refused("an image's kept rows went before they were read".to_string());
        let inputs: Vec<VisionInput<'_>> = missing
            .iter()
            .map(|&index| images[index].input.as_ref().map(images::Input::as_vision_input).ok_or_else(gone))
            .collect::<Result<_, _>>()?;
        let encoded = match self.model.engines.encode_vision(&inputs) {
            Ok(encoded) => {
                straydog_engine::progress::touch();
                encoded
            }
            Err(message) => {
                // Probe device health before classifying: a sound GPU stays `Rejected` without resetting live state,
                // while a dead GPU promotes immediately to `EngineLost`.
                return Err(match self.model.engines.check_device_health() {
                    Ok(()) => rejected(format!("the vision encoder: {message}")),
                    Err(health) => engine_lost(format!("the vision encoder: {message} (device health check failed: {health})")),
                });
            }
        };
        for (index, values) in missing.into_iter().zip(encoded) {
            let values = Arc::new(values);
            rows[index] = Some(values.clone());
            self.encoded.push((images[index].digest, values, images[index].shape));
        }
        while self.encoded.iter().map(|(_, values, _)| values.len() * 4).sum::<usize>() > ENCODED_BYTES && self.encoded.len() > 1 {
            self.encoded.remove(0);
        }
        Ok(rows)
    }
}

/// A piece of a prompt for [`written`]: a text, or a picture's ids.
enum Part<'a> {
    Text(&'a str),
    Image(&'a [u32]),
}

/// The prompt's ids, with the session's `held` ids kept as written: through each text they spell (`reach`: how many, and how far
/// into the text) and each picture whose ids they are, in order; from the first place they part, each text encoded (`encoded`)
/// and each picture's ids as they are. With the place each picture's ids begin.
fn written(held: &[u32], parts: &[Part], reach: impl Fn(&[u32], &str) -> (usize, usize),
           encoded: impl Fn(&str) -> Result<Vec<u32>, Failure>) -> Result<(Vec<u32>, Vec<usize>), Failure> {
    let (mut ids, mut starts, mut kept) = (Vec::new(), Vec::new(), Some(0));
    for part in parts {
        match *part {
            Part::Text(text) => {
                let Some(at_held) = kept else {
                    ids.extend(encoded(text)?);
                    continue;
                };
                let (count, at) = reach(&held[at_held..], text);
                ids.extend_from_slice(&held[at_held..at_held + count]);
                if at == text.len() {
                    kept = Some(at_held + count);
                } else {
                    ids.extend(encoded(&text[at..])?);
                    kept = None;
                }
            }
            Part::Image(image) => {
                starts.push(ids.len());
                kept = kept.filter(|&at_held| held[at_held..].starts_with(image)).map(|at_held| at_held + image.len());
                ids.extend_from_slice(image);
            }
        }
    }
    Ok((ids, starts))
}

/// Whether an image span of `tokens` positions from `start` lies wholly in the `held` prefix, short of its last position (the one place
/// a pass may read again): its rows are then not read.
fn passed(start: usize, tokens: usize, held: usize) -> bool {
    start + tokens < held
}

/// DSML tool-call block markers in DeepSeek-V4.1 replies (the loop guard reads none of what is between them, as a tool
/// call writing a file may repeat itself; requiring a newline after `>` avoids matching inline prose quoting the tag).
const DSML_CALLS_OPEN_LF: &[u8] = "<｜DSML｜ calls>\n".as_bytes();
const DSML_CALLS_OPEN_CRLF: &[u8] = "<｜DSML｜ calls>\r\n".as_bytes();
const DSML_CALLS_CLOSE: &[u8] = "</｜DSML｜ calls>".as_bytes();
const DSML_MAX_MARKER: usize = DSML_CALLS_OPEN_CRLF.len();

/// Inkling-2-Mini segment markers (added tokens in its tokenizer).
const INKLING_THINK_OPEN: &str = "<|content_thinking|>";
const INKLING_TOOL_OPEN: &str = "<|content_invoke_tool_json|>";
const INKLING_TEXT_OPEN: &str = "<|content_text|>";
const INKLING_END_MESSAGE: &str = "<|end_message|>";

/// How an on-demand model's reply marks reasoning and tool-call spans for [`LoopGuard`].
#[derive(Clone, Copy)]
enum PlacesKind {
    DeepSeek { reasoning_close: Option<u32> },
    Inkling { think_open: Option<u32>, tool_open: Option<u32>, text_open: Option<u32>, end_message: Option<u32> },
    NemoChonk { think_open: Option<u32>, think_close: Option<u32>, tool_open: Option<u32>, eos: Option<u32> },
    MuseGlimmer { start: Option<u32>, message: Option<u32>, eom: Option<u32>, eot: Option<u32> },
}

/// Tracks whether the reply so far is still reasoning and whether it is inside a tool call.
struct ReplyPlaces {
    kind: PlacesKind,
    reasoning: bool,
    in_tool: bool,
    muse_header: bool,
    tail: Vec<u8>,
}

impl ReplyPlaces {
    fn new(kind: PlacesKind) -> ReplyPlaces {
        let reasoning = match kind {
            PlacesKind::DeepSeek { reasoning_close } => reasoning_close.is_some(),
            PlacesKind::Inkling { .. } | PlacesKind::NemoChonk { .. } | PlacesKind::MuseGlimmer { .. } => false,
        };
        let muse_header = matches!(kind, PlacesKind::MuseGlimmer { .. });
        ReplyPlaces { kind, reasoning, in_tool: false, muse_header, tail: Vec::new() }
    }

    fn from_reply(kind: PlacesKind, reply: &[u32], token_bytes: &TokenBytes) -> ReplyPlaces {
        let mut places = ReplyPlaces::new(kind);
        for &token in reply {
            places.push(token, token_bytes);
        }
        places
    }

    fn push(&mut self, token: u32, token_bytes: &TokenBytes) {
        match self.kind {
            PlacesKind::DeepSeek { reasoning_close } => {
                if Some(token) == reasoning_close {
                    self.reasoning = false;
                }
                self.push_dsml(token_bytes.bytes_of(token));
            }
            PlacesKind::Inkling { think_open, tool_open, text_open, end_message } => {
                if Some(token) == think_open {
                    self.reasoning = true;
                    self.in_tool = false;
                } else if Some(token) == tool_open {
                    self.in_tool = true;
                    self.reasoning = false;
                } else if Some(token) == text_open || Some(token) == end_message {
                    self.reasoning = false;
                    self.in_tool = false;
                }
            }
            PlacesKind::NemoChonk { think_open, think_close, tool_open, eos } => {
                if Some(token) == think_open {
                    self.reasoning = true;
                    self.in_tool = false;
                } else if Some(token) == think_close {
                    self.reasoning = false;
                } else if Some(token) == tool_open {
                    self.in_tool = true;
                    self.reasoning = false;
                } else if Some(token) == eos {
                    self.reasoning = false;
                    self.in_tool = false;
                }
            }
            PlacesKind::MuseGlimmer { start, message, eom, eot } => {
                if Some(token) == start {
                    self.muse_header = true;
                    self.reasoning = false;
                    self.in_tool = false;
                    self.tail.clear();
                } else if Some(token) == message {
                    let hdr = String::from_utf8_lossy(&self.tail);
                    let recipient = hdr.find("to=").map(|at| hdr[at + 3..].trim()).unwrap_or("");
                    self.muse_header = false;
                    self.reasoning = recipient == "self";
                    self.in_tool = !recipient.is_empty() && !matches!(recipient, "self" | "user" | "commentary");
                    self.tail.clear();
                } else if Some(token) == eom || Some(token) == eot {
                    self.muse_header = false;
                    self.reasoning = false;
                    self.in_tool = false;
                    self.tail.clear();
                } else if self.muse_header && self.tail.len() < 128 {
                    self.tail.extend_from_slice(token_bytes.bytes_of(token));
                }
            }
        }
    }

    fn push_dsml(&mut self, bytes: &[u8]) {
        if bytes.is_empty() {
            return;
        }
        self.tail.extend_from_slice(bytes);
        let mut at = 0usize;
        loop {
            if !self.in_tool {
                let found = find_bytes(&self.tail[at..], DSML_CALLS_OPEN_LF)
                    .map(|pos| (pos, DSML_CALLS_OPEN_LF.len()))
                    .into_iter()
                    .chain(find_bytes(&self.tail[at..], DSML_CALLS_OPEN_CRLF).map(|pos| (pos, DSML_CALLS_OPEN_CRLF.len())))
                    .min_by_key(|&(pos, _)| pos);
                let Some((rel, len)) = found else { break };
                self.in_tool = true;
                at += rel + len;
            } else {
                let Some(rel) = find_bytes(&self.tail[at..], DSML_CALLS_CLOSE) else { break };
                self.in_tool = false;
                at += rel + DSML_CALLS_CLOSE.len();
            }
        }
        let keep = DSML_MAX_MARKER - 1;
        let remaining = self.tail.len() - at;
        if remaining > keep {
            self.tail.drain(..self.tail.len() - keep);
        } else if at > 0 {
            self.tail.drain(..at);
        }
    }
}

fn find_bytes(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    haystack.windows(needle.len()).position(|window| window == needle)
}

#[derive(Debug, Default, PartialEq, Eq)]
struct GuardedOutcome {
    loops: usize,
    loop_dropped: usize,
    /// The reply ended at a second `close_ends` (written after its reasoning had closed).
    closed_again: bool,
}

/// Explicit session-owned state for loop-guarded generation, modeling the `Decode -> Prefill`
/// retry transition cleanly when a repeating block is detected.
struct GuardedState {
    prompt_ids: Vec<u32>,
    max_new: usize,
    guarding: bool,
    token_bytes: Arc<TokenBytes>,
    places_kind: PlacesKind,
    close_ends: Option<u32>,
    guard: LoopGuard,
    reply: Vec<u32>,
    waiting: Vec<u32>,
    sent: usize,
    prompt: Vec<u32>,
    going_on: bool,
    loops: usize,
    loop_dropped: usize,
    constraint: Option<Constraint>,
}

impl GuardedState {
    fn new(
        prompt_ids: &[u32],
        max_new: usize,
        guarding: bool,
        token_bytes: &Arc<TokenBytes>,
        places_kind: PlacesKind,
        close_ends: Option<u32>,
        constraint: Option<Constraint>,
    ) -> Self {
        Self {
            prompt_ids: prompt_ids.to_vec(),
            max_new,
            guarding,
            token_bytes: Arc::clone(token_bytes),
            places_kind,
            close_ends,
            guard: LoopGuard::new(),
            reply: Vec::new(),
            waiting: Vec::new(),
            sent: 0,
            prompt: prompt_ids.to_vec(),
            going_on: false,
            loops: 0,
            loop_dropped: 0,
            constraint,
        }
    }

    /// Transition from `Decode` back to `Prefill` after a repeating block `(keep, period)` is
    /// detected: drops unsent copies, truncates reply/guard state, rebuilds and advances the
    /// constraint with a temporary ban on the loop-opening token. Returns `Ok(true)` to resume
    /// from the updated `self.prompt`, or `Ok(false)` to terminate the reply.
    fn transition_decode_to_prefill(
        &mut self,
        keep: usize,
        period: usize,
        cancelled: &dyn Fn() -> bool,
        build_constraint: &mut impl FnMut() -> Result<Option<Constraint>, String>,
    ) -> Result<bool, String> {
        let cut = keep.max(self.sent);
        let refused = self.reply.get(cut).copied();
        self.loops += 1;
        self.loop_dropped += self.reply.len() - cut;
        eprintln!(
            "Straydog loop guard: a loop of {period}-token blocks from token {} of the reply; {} tokens let go{}",
            keep - period,
            self.reply.len() - cut,
            if self.loops == LOOPS_ENDING { ", the reply ends" } else { "" }
        );
        self.reply.truncate(cut);
        self.waiting.clear();
        self.guard.truncate(cut);
        if self.loops == LOOPS_ENDING || cut >= self.max_new || cancelled() {
            return Ok(false);
        }
        self.constraint = build_constraint()?;
        if let Some(held) = self.constraint.as_mut() {
            for &token in &self.reply {
                held.advance(token);
            }
        }
        if let Some(refused) = refused {
            let steps = (2 * period).max(32) as u32;
            match self.constraint.as_mut() {
                Some(held) => held.ban(refused, steps),
                None => self.constraint = Some(Constraint::banning(Arc::clone(&self.token_bytes), refused, steps)),
            }
        }
        self.prompt = self.prompt_ids.iter().chain(&self.reply).copied().collect();
        self.going_on = true;
        Ok(true)
    }
}

/// Drive generation under [`LoopGuard`]: tokens of a repeating run wait here so that a loop's extra copies never reach the
/// client. Once a loop is seen, generation stops, the unsent copies are dropped, the constraint is rebuilt and replayed over
/// the kept prefix (preserving `Constraint::closing_once` and request constraints), the loop-opening token is banned, and
/// generation resumes from `prompt_ids + reply[..cut]`. A third loop ends the reply.
///
/// `close_ends`: the template's `</think>` of a reply that reasons. Written again once the reasoning has closed, it ends the
/// reply there, unsent, as an end of sentence would: DeepSeek-V4.1-Flash-1214 with experts left out (--expert-keep) put it
/// where its answer should end (teacher forced, P 0.15-0.58 against 0.001-0.007 with every expert), and the end of sentence
/// and it together held 0.81-0.98 of the probability there, near the 0.92-1.00 of the end of sentence with every expert.
#[allow(clippy::too_many_arguments)]
fn generate_guarded(
    prompt_ids: &[u32],
    max_new: usize,
    guarding: bool,
    token_bytes: &Arc<TokenBytes>,
    places_kind: PlacesKind,
    close_ends: Option<u32>,
    cancelled: &dyn Fn() -> bool,
    constraint: Option<Constraint>,
    mut build_constraint: impl FnMut() -> Result<Option<Constraint>, String>,
    mut generate_attempt: impl FnMut(&[u32], usize, bool, &dyn Fn() -> bool, &mut dyn FnMut(u32), Option<&mut Constraint>) -> Result<(), String>,
    mut emit_token: impl FnMut(u32),
) -> Result<GuardedOutcome, String> {
    let mut state = GuardedState::new(prompt_ids, max_new, guarding, token_bytes, places_kind, close_ends, constraint);
    let looped = AtomicBool::new(false);
    let closed_again = AtomicBool::new(false);
    loop {
        let stop = || cancelled() || looped.load(Ordering::SeqCst) || closed_again.load(Ordering::SeqCst);
        let mut places = ReplyPlaces::from_reply(state.places_kind, &state.reply, &state.token_bytes);
        // (the answer's tokens so far that are not whitespace alone: those after the reply's first `close_ends`; the line breaks
        //  before a tool call's opening are none)
        let worded = |token: u32| !state.token_bytes.bytes_of(token).iter().all(u8::is_ascii_whitespace);
        let mut answered = state.close_ends.and_then(|close| state.reply.iter().position(|&token| token == close))
            .map_or(0, |at| state.reply[at + 1..].iter().filter(|&&token| worded(token)).count());
        let mut found: Option<(usize, usize)> = None;
        let remaining = state.max_new - state.reply.len();
        let attempt = generate_attempt(
            &state.prompt,
            remaining,
            state.going_on,
            &stop,
            &mut |token| {
                // (a pass's tokens after a loop's last, or after the reply's end: let go with it)
                if found.is_some() || closed_again.load(Ordering::SeqCst) {
                    return;
                }
                if state.close_ends == Some(token) && !places.reasoning {
                    // (it ends an answer the reply has written, outside a tool call; before the answer's first word (line breaks
                    //  before a tool call's opening are none), or inside a call, it is let go unsent and the reply goes on, as the
                    //  worker would drop it from the text anyway)
                    if answered > 0 && !places.in_tool {
                        closed_again.store(true, Ordering::SeqCst);
                    }
                    return;
                }
                if !places.reasoning && worded(token) {
                    answered += 1;
                }
                state.reply.push(token);
                let bounds = if places.reasoning { loop_guard::REASONING } else { loop_guard::ANSWER };
                let seen = state.guard.push(token, bounds, loop_guard::word(state.token_bytes.bytes_of(token)));
                places.push(token, &state.token_bytes);
                match seen {
                    Seen::Loop { keep, period } if state.guarding && !places.in_tool => {
                        found = Some((keep, period));
                        looped.store(true, Ordering::SeqCst);
                    }
                    Seen::Repeating if state.guarding && !places.in_tool => state.waiting.push(token),
                    _ => {
                        for waited in state.waiting.drain(..).chain([token]) {
                            emit_token(waited);
                            state.sent += 1;
                        }
                    }
                }
            },
            state.constraint.as_mut(),
        );
        let Some((keep, period)) = found.filter(|_| attempt.is_ok()) else {
            if attempt.is_ok() {
                for waited in state.waiting.drain(..) {
                    emit_token(waited);
                }
            }
            attempt?;
            let closed_again = closed_again.load(Ordering::SeqCst);
            if closed_again {
                eprintln!("Straydog reply ended at a second </think> after {} tokens", state.reply.len());
            }
            return Ok(GuardedOutcome { loops: state.loops, loop_dropped: state.loop_dropped, closed_again });
        };
        looped.store(false, Ordering::SeqCst);
        if !state.transition_decode_to_prefill(keep, period, cancelled, &mut build_constraint)? {
            return Ok(GuardedOutcome { loops: state.loops, loop_dropped: state.loop_dropped, closed_again: false });
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use straydog_engine::constraint::{Constraint, TokenBytes};
    use super::{generate_guarded, GuardedOutcome, PlacesKind};

    fn vocab(pieces: &[&str], think_close: Option<u32>) -> Arc<TokenBytes> {
        let bytes = pieces.iter().map(|s| s.as_bytes().to_vec()).collect();
        let mut special = vec![false; pieces.len()];
        if let Some(close) = think_close {
            special[close as usize] = true;
        }
        Arc::new(TokenBytes::new(bytes, special).with_think_close(think_close))
    }

    /// Repeating answer block (like a post-`</think>` monologue loop): copies are dropped before reaching the client,
    /// the loop-opening token is banned on rewind, and the reply resumes cleanly from the kept prefix.
    #[test]
    fn loop_guard_breaks_repeating_answer_and_resumes_without_sending_copies() {
        // 0..20: distinct tokens; block = [10, 11, ..., 25] (16 tokens)
        let pieces: Vec<String> = (0..40).map(|i| format!("t{i} ")).collect();
        let refs: Vec<&str> = pieces.iter().map(String::as_str).collect();
        let tokens = vocab(&refs, None);
        let prompt = [1u32, 2, 3];
        let block: Vec<u32> = (10..26).collect();
        let mut attempts = 0usize;
        let mut emitted = Vec::new();
        let mut seen_prompts = Vec::new();
        let mut banned_at_retry = false;
        let outcome = generate_guarded(
            &prompt,
            300,
            true,
            &tokens,
            PlacesKind::DeepSeek { reasoning_close: None },
            None,
            &|| false,
            None,
            || Ok(None),
            |cur_prompt, _remaining, going_on, stop, on_token, mut constraint| {
                attempts += 1;
                seen_prompts.push(cur_prompt.to_vec());
                if !going_on {
                    // Prefix [4, 5], then 4 copies of 16-token block (64 tokens) plus 2 extra speculative tokens after stop.
                    for &tok in &[4u32, 5] {
                        on_token(tok);
                    }
                    for _ in 0..4 {
                        for &tok in &block {
                            on_token(tok);
                        }
                    }
                    assert!(stop(), "loop guard should trigger stop after 4 copies of 16-token block");
                    // Extra tokens in the same verify pass after loop detection must be ignored.
                    on_token(35);
                    on_token(36);
                } else {
                    // Attempt 2: the loop-opening token at cut must be banned.
                    let held = constraint.as_deref_mut().expect("ban constraint present on retry");
                    let cut_idx = cur_prompt.len() - prompt.len();
                    let expected_refused = block[(cut_idx - 2) % block.len()];
                    banned_at_retry = !held.allows(expected_refused);
                    // Resume with a non-repeating closing token.
                    assert!(held.allows(39));
                    held.advance(39);
                    on_token(39);
                }
                Ok(())
            },
            |tok| emitted.push(tok),
        )
        .unwrap();
        assert_eq!(attempts, 2);
        assert!(banned_at_retry, "first dropped token must be banned on retry");
        assert_eq!(outcome.loops, 1);
        assert!(outcome.loop_dropped > 0);
        // No extra speculative tokens (35, 36) and no 3rd/4th copies reached the client.
        assert!(!emitted.contains(&35));
        assert!(!emitted.contains(&36));
        assert_eq!(*emitted.last().unwrap(), 39);
        assert_eq!(seen_prompts[1].len(), prompt.len() + emitted.len() - 1);
    }

    /// A reply that falls into three consecutive loops ends cleanly without hitting max_new.
    #[test]
    fn loop_guard_ends_reply_on_third_loop() {
        let mut pieces: Vec<String> = (0..20).map(|i| format!("w{i}")).collect();
        pieces[5] = " here".into();
        pieces[6] = " there".into();
        pieces[7] = " again".into();
        let refs: Vec<&str> = pieces.iter().map(String::as_str).collect();
        let tokens = vocab(&refs, None);
        let mut attempts = 0usize;
        let mut emitted = Vec::new();
        let outcome = generate_guarded(
            &[1, 2],
            500,
            true,
            &tokens,
            PlacesKind::DeepSeek { reasoning_close: None },
            None,
            &|| false,
            None,
            || Ok(None),
            |_prompt, _remaining, _going_on, stop, on_token, _constraint| {
                attempts += 1;
                let word_tok = (4 + attempts) as u32;
                for _ in 0..10 {
                    if stop() {
                        break;
                    }
                    on_token(word_tok);
                }
                Ok(())
            },
            |tok| emitted.push(tok),
        )
        .unwrap();
        assert_eq!(attempts, 3);
        assert_eq!(outcome.loops, 3);
        // Each word token was emitted once (copies 2..6 held and dropped).
        assert_eq!(emitted, vec![5, 6, 7]);
        assert_eq!(outcome.loop_dropped, 15);
    }

    /// `Constraint::closing_once` state is preserved across LoopGuard restarts:
    /// - After `</think>` was already emitted, a second `</think>` remains refused after restart.
    /// - Before `</think>` (loop inside reasoning), `</think>` remains allowed after restart.
    #[test]
    fn loop_guard_preserves_closing_once_across_restart_after_and_before_think_close() {
        let pieces = ["<e>", "</think>", " here", " think", " ok", " end"];
        let think_close = 1u32;
        let tokens = vocab(&pieces, Some(think_close));
        let build = || Ok(Constraint::closing_once(None, Arc::clone(&tokens), true));

        // Case 1: loop in answer AFTER `</think>` -> `</think>` must stay refused on retry.
        let mut allows_close_after_answer_loop = None;
        let outcome = generate_guarded(
            &[0],
            200,
            true,
            &tokens,
            PlacesKind::DeepSeek { reasoning_close: Some(think_close) },
            None,
            &|| false,
            build().unwrap(),
            build,
            |_prompt, _remaining, going_on, stop, on_token, constraint| {
                let held = constraint.expect("closing_once constraint must exist");
                if !going_on {
                    assert!(held.allows(think_close));
                    held.advance(3);
                    on_token(3);
                    held.advance(think_close);
                    on_token(think_close);
                    assert!(!held.allows(think_close));
                    for _ in 0..8 {
                        if stop() {
                            break;
                        }
                        held.advance(2);
                        on_token(2);
                    }
                } else {
                    allows_close_after_answer_loop = Some(held.allows(think_close));
                    assert!(!held.allows(2), "loop token ' here' must be banned");
                    held.advance(4);
                    on_token(4);
                }
                Ok(())
            },
            |_| {},
        )
        .unwrap();
        assert_eq!(outcome.loops, 1);
        assert_eq!(allows_close_after_answer_loop, Some(false), "second </think> must stay refused after rewind");

        // Case 2: loop inside reasoning BEFORE `</think>` -> `</think>` must stay allowed on retry.
        let mut allows_close_after_reasoning_loop = None;
        let outcome2 = generate_guarded(
            &[0],
            200,
            true,
            &tokens,
            PlacesKind::DeepSeek { reasoning_close: Some(think_close) },
            None,
            &|| false,
            build().unwrap(),
            build,
            |_prompt, _remaining, going_on, stop, on_token, constraint| {
                let held = constraint.expect("closing_once constraint must exist");
                if !going_on {
                    for _ in 0..8 {
                        if stop() {
                            break;
                        }
                        held.advance(2);
                        on_token(2);
                    }
                } else {
                    allows_close_after_reasoning_loop = Some(held.allows(think_close));
                    held.advance(think_close);
                    on_token(think_close);
                    held.advance(4);
                    on_token(4);
                }
                Ok(())
            },
            |_| {},
        )
        .unwrap();
        assert_eq!(outcome2.loops, 1);
        assert_eq!(allows_close_after_reasoning_loop, Some(true), "first </think> must still be allowed after reasoning rewind");
    }

    /// With guarding disabled (`STRAYDOG_LOOP_GUARD=0`), all repeating tokens go through untouched.
    #[test]
    fn loop_guard_off_emits_all_tokens_untouched() {
        let tokens = vocab(&["a", " here"], None);
        let mut emitted = Vec::new();
        let outcome = generate_guarded(
            &[0],
            100,
            false,
            &tokens,
            PlacesKind::DeepSeek { reasoning_close: None },
            None,
            &|| false,
            None,
            || Ok(None),
            |_prompt, _remaining, _going_on, stop, on_token, _constraint| {
                for _ in 0..10 {
                    assert!(!stop());
                    on_token(1);
                }
                Ok(())
            },
            |tok| emitted.push(tok),
        )
        .unwrap();
        assert_eq!(outcome, GuardedOutcome { loops: 0, loop_dropped: 0, closed_again: false });
        assert_eq!(emitted, vec![1; 10]);
    }

    /// DSML tool calls (`<｜DSML｜ calls>\n ... </｜DSML｜ calls>`) suppress loop detection even when the
    /// opening tag is split across tokens, while inline prose quoting `<｜DSML｜ calls>` without a newline
    /// does not disable the guard.
    #[test]
    fn loop_guard_ignores_repetition_inside_dsml_tool_calls_but_guards_prose() {
        let pieces = [
            "a",
            "<｜DSML｜",
            " calls>",
            "\n",
            " here",
            "</｜DSML｜",
            " calls>",
            " done",
            "\"<｜DSML｜ calls>\" ",
        ];
        let tokens = vocab(&pieces, None);

        // Inside a split DSML tool call: 10 copies of " here" are NOT interrupted.
        let mut emitted = Vec::new();
        let outcome = generate_guarded(
            &[0],
            100,
            true,
            &tokens,
            PlacesKind::DeepSeek { reasoning_close: None },
            None,
            &|| false,
            None,
            || Ok(None),
            |_prompt, _remaining, _going_on, stop, on_token, _constraint| {
                for &tok in &[1u32, 2, 3] {
                    on_token(tok);
                }
                for _ in 0..10 {
                    assert!(!stop(), "repetition inside DSML tool call must not trigger loop guard");
                    on_token(4);
                }
                for &tok in &[5u32, 6, 7] {
                    on_token(tok);
                }
                Ok(())
            },
            |tok| emitted.push(tok),
        )
        .unwrap();
        assert_eq!(outcome, GuardedOutcome { loops: 0, loop_dropped: 0, closed_again: false });
        assert_eq!(emitted.len(), 16);

        // Inline quote `"<｜DSML｜ calls>" ` (no newline after `>`): guard stays active and catches the loop.
        let mut prose_emitted = Vec::new();
        let outcome_prose = generate_guarded(
            &[0],
            100,
            true,
            &tokens,
            PlacesKind::DeepSeek { reasoning_close: None },
            None,
            &|| false,
            None,
            || Ok(None),
            |_prompt, _remaining, going_on, stop, on_token, _constraint| {
                if !going_on {
                    on_token(8);
                    for _ in 0..8 {
                        if stop() {
                            break;
                        }
                        on_token(4);
                    }
                } else {
                    on_token(7);
                }
                Ok(())
            },
            |tok| prose_emitted.push(tok),
        )
        .unwrap();
        assert_eq!(outcome_prose.loops, 1);
        assert_eq!(prose_emitted, vec![8, 4, 7]);
    }

    /// Inkling-2-Mini segments: tool JSON calls suppress LoopGuard, thinking uses REASONING bounds (4 copies of a
    /// 40-token block), and text uses ANSWER bounds (3 copies of a 40-token block).
    #[test]
    fn loop_guard_tracks_inkling_thinking_and_tool_segments() {
        let mut pieces: Vec<String> = (0..50).map(|i| format!("k{i}")).collect();
        pieces[1] = "<|content_thinking|>".into();
        pieces[2] = "<|content_invoke_tool_json|>".into();
        pieces[3] = "<|content_text|>".into();
        pieces[4] = "<|end_message|>".into();
        pieces[5] = " here".into();
        let refs: Vec<&str> = pieces.iter().map(String::as_str).collect();
        let tokens = vocab(&refs, None);
        let kind = PlacesKind::Inkling {
            think_open: Some(1),
            tool_open: Some(2),
            text_open: Some(3),
            end_message: Some(4),
        };
        let block: Vec<u32> = (10..50).collect(); // 40 tokens: 3 copies = 120 (answer loop, not reasoning loop)

        // Thinking with 3 copies + tool call with 10x " here": neither triggers a loop.
        let mut emitted = Vec::new();
        let outcome = generate_guarded(
            &[0],
            300,
            true,
            &tokens,
            kind,
            None,
            &|| false,
            None,
            || Ok(None),
            |_prompt, _remaining, _going_on, stop, on_token, _constraint| {
                on_token(1); // <|content_thinking|>
                for _ in 0..3 {
                    for &tok in &block {
                        assert!(!stop(), "3 copies of 40 tokens inside thinking must stay below REASONING bounds");
                        on_token(tok);
                    }
                }
                on_token(4); // <|end_message|>
                on_token(2); // <|content_invoke_tool_json|>
                for _ in 0..10 {
                    assert!(!stop(), "repetition inside Inkling tool call must not trigger loop guard");
                    on_token(5);
                }
                on_token(4); // <|end_message|>
                Ok(())
            },
            |tok| emitted.push(tok),
        )
        .unwrap();
        assert_eq!(outcome, GuardedOutcome { loops: 0, loop_dropped: 0, closed_again: false });
        assert_eq!(emitted.len(), 1 + 120 + 1 + 1 + 10 + 1);

        // Text segment with 3 copies of the same 40-token block DOES trigger ANSWER loop guard.
        let outcome_text = generate_guarded(
            &[0],
            300,
            true,
            &tokens,
            kind,
            None,
            &|| false,
            None,
            || Ok(None),
            |_prompt, _remaining, going_on, stop, on_token, _constraint| {
                if !going_on {
                    on_token(3); // <|content_text|>
                    for _ in 0..3 {
                        for &tok in &block {
                            if stop() {
                                break;
                            }
                            on_token(tok);
                        }
                    }
                } else {
                    on_token(4);
                }
                Ok(())
            },
            |_| {},
        )
        .unwrap();
        assert_eq!(outcome_text.loops, 1);
    }

    /// If a reply ends naturally while holding `Seen::Repeating` tokens, every waited token is flushed to the client.
    #[test]
    fn loop_guard_flushes_waiting_tokens_when_reply_ends_normally() {
        let tokens = vocab(&["a", " here"], None);
        let mut emitted = Vec::new();
        let outcome = generate_guarded(
            &[0],
            100,
            true,
            &tokens,
            PlacesKind::DeepSeek { reasoning_close: None },
            None,
            &|| false,
            None,
            || Ok(None),
            |_prompt, _remaining, _going_on, _stop, on_token, _constraint| {
                // 3 copies of " here": copies 2 and 3 are held in `waiting` (WORD_COPIES = 6), then EOS.
                on_token(1);
                on_token(1);
                on_token(1);
                Ok(())
            },
            |tok| emitted.push(tok),
        )
        .unwrap();
        assert_eq!(outcome, GuardedOutcome { loops: 0, loop_dropped: 0, closed_again: false });
        assert_eq!(emitted, vec![1, 1, 1]);
    }
    /// The replies held are kept as written across the pictures: each text the held ids spell keeps them, each picture whose ids
    /// they are keeps its place; from where they part, texts are encoded and pictures are as given, and every picture's start
    /// follows its text.
    #[test]
    fn replies_are_kept_as_written_across_the_pictures() {
        use super::{written, Part};
        // (the texts "ab" and "cd": the held reply wrote "ab" as 5, an encoder writes 6 7; "cd" is 8 either way; a picture 100 101)
        let spell = |text: &str| -> Vec<(u32, &'static str)> { match text { "ab" => vec![(5, "ab")], "cd" => vec![(8, "cd")], _ => vec![] } };
        let reach = |held: &[u32], text: &str| -> (usize, usize) {
            let mut at = 0;
            let mut count = 0;
            for (&token, (id, piece)) in held.iter().zip(spell(text)) {
                if token != id {
                    break;
                }
                count += 1;
                at += piece.len();
            }
            (count, at)
        };
        let encoded = |text: &str| Ok::<_, super::Failure>(match text { "ab" => vec![6, 7], "cd" => vec![8], "b" => vec![7], _ => vec![] });
        let picture = [100, 101];
        let parts = [Part::Text("ab"), Part::Image(&picture), Part::Text("cd")];
        let ok = |result: Result<(Vec<u32>, Vec<usize>), super::Failure>| result.ok().unwrap();
        // the reply before the picture as the model wrote it, the picture in place
        assert_eq!(ok(written(&[5, 100, 101, 8, 9], &parts, reach, encoded)), (vec![5, 100, 101, 8], vec![1]));
        // nothing held: all encoded, the picture after its text
        assert_eq!(ok(written(&[], &parts, reach, encoded)), (vec![6, 7, 100, 101, 8], vec![2]));
        // another picture held there: the text before it kept, the rest as given
        assert_eq!(ok(written(&[5, 200, 201, 8], &parts, reach, encoded)), (vec![5, 100, 101, 8], vec![1]));
    }

    /// An image is passed only when all of it lies before the held prefix's last position, which a pass may read again.
    #[test]
    fn an_image_the_session_holds_past_needs_no_rows() {
        assert!(super::passed(100, 50, 151), "positions 100..149, held 0..150");
        assert!(!super::passed(100, 50, 150), "its last position is the held prefix's last");
        assert!(!super::passed(100, 50, 120), "half of it is new");
        assert!(!super::passed(100, 50, 0), "nothing held");
    }

    /// A reply that reasons ends at a second `</think>` (written once its reasoning has closed): the token and any after it in
    /// the same pass go unsent, and generation stops there. The first `</think>`, which closes the reasoning, goes out as before.
    #[test]
    fn a_second_think_close_ends_the_reply_unsent() {
        // 0 end, 1 "</think>", 2.. words
        let pieces = ["<e>", "</think>", " plan", " answer", " again", " more"];
        let tokens = vocab(&pieces, Some(1));
        let mut emitted = Vec::new();
        let mut stopped_after = None;
        let outcome = generate_guarded(
            &[0],
            100,
            true,
            &tokens,
            PlacesKind::DeepSeek { reasoning_close: Some(1) },
            Some(1),
            &|| false,
            None,
            || Ok(None),
            |_prompt, _remaining, _going_on, stop, on_token, _constraint| {
                for (at, &token) in [2u32, 1, 3, 3, 1, 4, 5].iter().enumerate() {
                    on_token(token);
                    if stop() {
                        stopped_after = Some(at);
                        break;
                    }
                }
                Ok(())
            },
            |token| emitted.push(token),
        )
        .unwrap();
        assert!(outcome.closed_again);
        assert_eq!(emitted, vec![2, 1, 3, 3], "the reasoning's close goes out, the second does not, nor what follows");
        // (a second close before the answer's first token is let go, and the reply goes on)
        let mut early = Vec::new();
        let outcome = generate_guarded(&[0], 100, true, &tokens, PlacesKind::DeepSeek { reasoning_close: Some(1) }, Some(1), &|| false, None,
                                       || Ok(None), |_p, _r, _g, stop, on_token, _c| {
                                           for token in [2u32, 1, 1, 3, 1, 4] { on_token(token); if stop() { break; } }
                                           Ok(())
                                       }, |token| early.push(token)).unwrap();
        assert!(outcome.closed_again);
        assert_eq!(early, vec![2, 1, 3], "an empty answer does not end at once");
        // (nor one of line breaks alone, as before a tool call's opening)
        let pieces = ["<e>", "</think>", " plan", "\n\n", "<call>"];
        let tokens = vocab(&pieces, Some(1));
        let mut lines = Vec::new();
        let outcome = generate_guarded(&[0], 100, true, &tokens, PlacesKind::DeepSeek { reasoning_close: Some(1) }, Some(1), &|| false, None,
                                       || Ok(None), |_p, _r, _g, stop, on_token, _c| {
                                           for token in [2u32, 1, 3, 1, 4] { on_token(token); if stop() { break; } }
                                           Ok(())
                                       }, |token| lines.push(token)).unwrap();
        assert!(!outcome.closed_again);
        assert_eq!(lines, vec![2, 1, 3, 4], "a second close after line breaks alone is let go and the call follows");
        assert_eq!(stopped_after, Some(4), "generation stops at the second close");
        // (without `close_ends`, as for a reply that does not reason, nothing ends there)
        let mut all = Vec::new();
        let outcome = generate_guarded(&[0], 100, true, &tokens, PlacesKind::DeepSeek { reasoning_close: Some(1) }, None, &|| false, None,
                                       || Ok(None), |_p, _r, _g, _s, on_token, _c| { for token in [2u32, 1, 3, 1, 4] { on_token(token); } Ok(()) },
                                       |token| all.push(token)).unwrap();
        assert!(!outcome.closed_again);
        assert_eq!(all, vec![2, 1, 3, 1, 4]);
    }

    #[test]
    fn arena_policy_parses_hold_hysteresis_and_release_and_chooses_budgets() {
        use super::{parse_arena_policy, task_step_budget, ArenaPolicy, StepBudget, StepPhase};
        assert_eq!(parse_arena_policy(None), ArenaPolicy::Hold);
        assert_eq!(parse_arena_policy(Some("hold")), ArenaPolicy::Hold);
        assert_eq!(parse_arena_policy(Some("HOLD")), ArenaPolicy::Hold);
        assert_eq!(parse_arena_policy(Some("release")), ArenaPolicy::Release);
        assert_eq!(parse_arena_policy(Some("hysteresis")), ArenaPolicy::Hysteresis(2));
        assert_eq!(parse_arena_policy(Some("hysteresis:3")), ArenaPolicy::Hysteresis(3));
        assert_eq!(parse_arena_policy(Some("hysteresis:99")), ArenaPolicy::Hysteresis(8));
        assert_eq!(parse_arena_policy(Some("unknown")), ArenaPolicy::Hold);

        assert_eq!(
            task_step_budget(Some(StepPhase::Prefill), 1, 48, ArenaPolicy::Hysteresis(2)),
            StepBudget::Slice { prefill_passes: 1, decode_tokens: 48 }
        );
        assert_eq!(
            task_step_budget(Some(StepPhase::Prefill), 2, 48, ArenaPolicy::Hysteresis(2)),
            StepBudget::Slice { prefill_passes: 2, decode_tokens: 1 }
        );
        assert_eq!(
            task_step_budget(Some(StepPhase::Prefill), 2, 48, ArenaPolicy::Hold),
            StepBudget::Slice { prefill_passes: 1, decode_tokens: 1 }
        );
        assert_eq!(
            task_step_budget(Some(StepPhase::Decode), 2, 48, ArenaPolicy::Hold),
            StepBudget::Tokens(48)
        );
    }
}

/// The next job on `queue` within `wait`, as `recv_timeout` gives it, but waiting `wait` on Windows too: there a channel's wait of 1 ms took
/// 15.5 (the timer's tick, where nothing asked for a finer one), where a thread's sleep takes its time.
fn recv_within<T>(queue: &mpsc::Receiver<T>, wait: std::time::Duration) -> Result<T, mpsc::RecvTimeoutError> {
    if !cfg!(windows) {
        return queue.recv_timeout(wait);
    }
    let gone = |error| match error {
        mpsc::TryRecvError::Empty => mpsc::RecvTimeoutError::Timeout,
        mpsc::TryRecvError::Disconnected => mpsc::RecvTimeoutError::Disconnected,
    };
    match queue.try_recv() {
        Err(mpsc::TryRecvError::Empty) => {
            std::thread::sleep(wait);
            queue.try_recv().map_err(gone)
        }
        got => got.map_err(gone),
    }
}
