//! The server's ownership of the single isolated worker: startup, a bounded queue of
//! generations run one at a time, interruption and cancellation, and failure reports.

use std::collections::{HashMap, HashSet, VecDeque};
use std::ffi::OsString;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime};

use futures::future::BoxFuture;
use futures::FutureExt;
use serde_json::{json, Value};
use straydog_api::{Engine, EngineState, Generation, SubmitError};
use straydog_engine::pyjson;
use tokio::io::{AsyncBufRead, AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
use tokio::process::{Child, ChildStdin, ChildStdout};
use tokio::sync::{mpsc, oneshot, watch};

use crate::config::{Gemm, Settings, SplitMode};
use crate::conversation::Keeper;
use crate::prefix::{Cache, Restored};
use crate::worker::FRAME_BYTES;

/// Generations accepted at once: the running one and the rest waiting their turn. A client that runs helpers side by side sends several
/// requests at once (an agent's explore helpers, five and more): with three waiting, the fifth was refused (503 server_busy) and its helper
/// failed, where a server that queues them has each wait. A waiting request holds only its body.
const QUEUE: usize = 64;
const STDERR_TAIL: usize = 8192;
/// Finished generations the dashboard keeps.
const RECENT: usize = 120;
/// A client that takes none of its generation's unsent events for this long has gone: only that
/// generation is cancelled (the timer runs only while unsent events are queued for that client).
const SEND_PATIENCE: Duration = Duration::from_secs(30);
/// Maximum unsent event bytes buffered per slow client before cancelling only that generation.
const UNSENT_BYTES_LIMIT: usize = 4 << 20;
/// Worker progress heartbeat warning (60 s without progress while jobs are active) and hang
/// restart threshold (300 s without progress -> EngineLost).
const HEARTBEAT_WARN: Duration = Duration::from_secs(60);
const HEARTBEAT_HANG: Duration = Duration::from_secs(300);
/// How long the worker has to end a cancelled generation before it counts as hung and is
/// restarted (exceeding 3 worker failures within 10 minutes ends the server). It ends one when the
/// pass it is in ends, and a fresh prefill's pass of 8192 rows takes
/// ~14 s on an NVMe drive (longer on a slower drive or with a larger model): a client that leaves
/// during one must not cost the loaded model.
const CANCEL_PATIENCE: Duration = Duration::from_secs(600);

/// The program and arguments that start the worker (isolated, in production).
pub type Command = (PathBuf, Vec<OsString>);

/// How the server finds out why the OS refused its worker (Windows: the drive keeps no file
/// permissions, or the worker's profile has no read entry on a path), once the worker has failed
/// to start with "access denied". None when it cannot tell.
pub type Refusal = Arc<dyn Fn() -> Option<String> + Send + Sync>;

/// How Rust renders Win32's ERROR_ACCESS_DENIED at the end of an OS error's message, whatever
/// language the system's message is in.
const ACCESS_DENIED: &str = "(os error 5)";

/// What runs before the worker starts and yields its command (building missing verity trees,
/// then the isolation command over them), reporting (stage, done, total).
pub type Prepare = Box<dyn FnOnce(&(dyn Fn(&str, u64, u64) + Sync)) -> Result<Command, String> + Send>;
/// The worker's command made again, for a worker started again after it failed ([`Runtime::start_served`]): its arguments carry the files'
/// marks as they are then (the first worker marks the files it read through and checked, after the command of the start was made).
pub type Relaunch = Arc<dyn Fn() -> Result<Command, String> + Send + Sync>;

/// One startup progress frame or the state the server reports.
#[derive(Debug, Clone)]
enum Phase {
    Idle,
    Loading(Value),
    Ready(Value),
    Failed(String),
}

enum Control {
    /// End this generation early; its done event still follows.
    Interrupt(String),
    /// The client is gone: end it and drop its events.
    Cancel(String),
}

struct Job {
    id: String,
    body: pyjson::Value,
    events: mpsc::Sender<Value>,
}

struct Shared {
    phase: Mutex<Phase>,
    /// The failure once the worker has failed (to start or later).
    failure: watch::Sender<Option<String>>,
    jobs: AtomicUsize,
    cancelled: Mutex<HashSet<String>>,
    stderr_tail: Mutex<Vec<u8>>,
    activity: Mutex<Activity>,
    overview: Mutex<Overview>,
}

/// What the worker says of the model for the dashboard alone ([`straydog_engine::overview`]): how it is built, what its memory holds and
/// where its experts are. Kept apart from the ready frame, which other clients see a part of, and off the status the page asks for twice
/// a second: the page asks for it when its version changes.
#[derive(Default)]
struct Overview {
    version: u64,
    latest: Value,
}

impl Overview {
    /// Take the overview off a worker's frame: a ready frame's (`whole`) replaces what a worker before it said, the others' add to it.
    fn take(&mut self, frame: &mut Value, whole: bool) {
        let Some(Value::Object(said)) = frame.as_object_mut().and_then(|frame| frame.remove("overview")) else { return };
        if whole || !self.latest.is_object() {
            self.latest = json!({});
        }
        // (a part the worker could not tell this time stays as it was)
        for (part, value) in said.into_iter().filter(|(_, value)| !value.is_null()) {
            self.latest[part] = value;
        }
        self.version += 1;
    }
}

/// Minimum prompt tokens required before reporting a prefill rate on the dashboard chart
/// (matches `PREFILL_RATE_TOKENS` in `dashboard/app.js`).
const PREFILL_CHART_MIN_TOKENS: u64 = 256;
/// Maximum recent completed prefill rates retained between 1 Hz dashboard samples.
const COMPLETED_PREFILL_CAP: usize = 32;

/// What the dashboard shows of the generations: those currently running and the latest finished.
#[derive(Default)]
struct Activity {
    live: Vec<Live>,
    recent: VecDeque<Value>,
    requests: u64,
    failed: u64,
    prompt_tokens: u64,
    cached_tokens: u64,
    completion_tokens: u64,
    /// Monotonic sequence for completed prefills recorded at first-token arrival (before decode finishes).
    prefill_seq: u64,
    /// Bounded queue of `(seq, live_id, prefill_tokens_per_second)` captured when prefill finishes.
    completed_prefills: VecDeque<(u64, String, f64)>,
}

/// What a request's speculation did, whichever worker ran it: the drafts it verified and the
/// drafts it kept, and by drafter (those that made any) the same. The Qwen (`qwen4exp`) worker
/// reports its drafter's counts as `drafted_tokens` and `accepted_tokens` (with `engine_drafter`
/// naming `"DFlash2"` or `"MTP"`, defaulting to `"mtp"` for backward compatibility); the worker of
/// a model read on demand reports all the drafts as `draft_tokens` and `accepted_drafts`, of which
/// the engine drafter's are `engine_draft_tokens` and `accepted_engine_drafts` and the rest prompt
/// lookup's.
fn speculation(timings: &Value) -> (u64, u64, Value) {
    let count = |key: &str| timings[key].as_u64().unwrap_or(0);
    let mut drafters = Vec::new();
    let mut add = |kind: &str, drafted: u64, accepted: u64| {
        if drafted > 0 {
            drafters.push(json!({"kind": kind, "drafted": drafted, "accepted": accepted}));
        }
    };
    let (drafted, accepted) = if timings["draft_tokens"].is_u64() {
        let (drafted, accepted) = (count("draft_tokens"), count("accepted_drafts"));
        let (engine, kept) = (count("engine_draft_tokens").min(drafted), count("accepted_engine_drafts").min(accepted));
        let engine_kind = timings["engine_drafter"].as_str().unwrap_or("DSpark").to_ascii_lowercase();
        add(&engine_kind, engine, kept);
        add("lookup", drafted - engine, accepted - kept);
        (drafted, accepted)
    } else {
        let (drafted, accepted) = (count("drafted_tokens"), count("accepted_tokens"));
        let kind = timings["engine_drafter"].as_str().unwrap_or("mtp").to_ascii_lowercase();
        add(&kind, drafted, accepted);
        (drafted, accepted)
    };
    (drafted, accepted, Value::Array(drafters))
}

/// The passes a reply's decode took: counted by the worker of a model read on demand (`decode_passes`),
/// by rows by that of a partially resident `qwen4exp` model (`partial_detail.passes`), or by
/// `speculative_passes` on a fully resident `qwen4exp` model; null when none is reported or zero.
fn decode_passes(timings: &Value) -> Value {
    if timings["decode_passes"].is_u64() {
        return timings["decode_passes"].clone();
    }
    if let Some(passes) = timings["partial_detail"]["passes"].as_array() {
        return passes.iter().filter_map(Value::as_u64).sum::<u64>().into();
    }
    match timings["speculative_passes"].as_u64() {
        Some(passes) if passes > 0 => passes.into(),
        _ => Value::Null,
    }
}

/// Where a generated token's experts were computed or found, whichever worker ran it, and what of its time went to them. A partially
/// resident model's: those in VRAM, those the GPU computed from host memory (`assist`) and those the CPU did, the experts swapped and
/// the milliseconds waited for the GPU and computed by the CPU. A model's read on demand: those VRAM held, those the host tier did,
/// those read from the drive and those the CPU computed. Null for a model without either.
fn token_experts(timings: &Value) -> Value {
    let detail = &timings["partial_detail"];
    if detail.is_object() {
        return json!({"vram": detail["gpu_routes"], "assist": detail["assisted_routes"], "cpu": detail["cpu_routes"],
                      "swaps": detail["swaps"], "wait_ms": detail["wait_ms"], "cpu_ms": detail["cpu_ms"]});
    }
    let found = &timings["experts_per_token"];
    let any = ["vram", "host", "drive", "cpu"].iter().any(|&place| found[place].as_f64().is_some_and(|experts| experts > 0.0));
    if any { found.clone() } else { Value::Null }
}

/// One running generation.
struct Live {
    id: String,
    started: Instant,
    /// Prompt tokens computed and to compute, from the worker's progress events.
    prefill: (u64, u64),
    /// Prompt tokens reused from KV cache (`cached` on progress events); `None` when unreported.
    prefill_cached: Option<u64>,
    /// Tokens generated so far, and when the first came.
    tokens: u64,
    first_token: Option<Instant>,
}

impl Activity {
    fn record(&mut self, event: &Value) {
        let (usage, timings) = (&event["usage"], &event["timings"]);
        self.requests += 1;
        self.prompt_tokens += usage["prompt_tokens"].as_u64().unwrap_or(0);
        self.cached_tokens += usage["cached_tokens"].as_u64().unwrap_or(0);
        self.completion_tokens += usage["completion_tokens"].as_u64().unwrap_or(0);
        let time = SystemTime::now().duration_since(SystemTime::UNIX_EPOCH).map_or(0.0, |time| time.as_secs_f64());
        let mut entry = json!({"id": self.requests, "time": time, "finish_reason": event["finish_reason"], "prompt_tokens": usage["prompt_tokens"],
                               "cached_tokens": usage["cached_tokens"], "completion_tokens": usage["completion_tokens"]});
        for key in ["prefill_tokens", "prefill_seconds", "prefill_tokens_per_second", "decode_tokens_per_second", "ttft_seconds",
                    "request_seconds", "resumed_from", "resume_seconds", "decode_seconds", "prefill_experts", "prefill_drive_bytes"] {
            entry[key] = timings[key].clone();
        }
        entry["decode_passes"] = decode_passes(timings);
        entry["experts"] = token_experts(timings);
        let (drafted, accepted, drafters) = speculation(timings);
        entry["drafted_tokens"] = drafted.into();
        entry["accepted_tokens"] = accepted.into();
        entry["drafters"] = drafters;
        if self.recent.len() == RECENT {
            self.recent.pop_front();
        }
        self.recent.push_back(entry);
    }

    fn observe_event(&mut self, id: &str, kind: &str, event: &Value) {
        match kind {
            "done" => self.record(event),
            "error" => self.failed += 1,
            _ => {}
        }
        let Some(live) = self.live.iter_mut().find(|live| live.id == id) else { return };
        match kind {
            "progress" => {
                live.prefill = (event["done"].as_u64().unwrap_or(0), event["total"].as_u64().unwrap_or(0));
                if let Some(cached) = event["cached"].as_u64() {
                    live.prefill_cached = Some(cached);
                }
            }
            "delta" => {
                let first_arrived = live.first_token.is_none();
                let first_at = *live.first_token.get_or_insert_with(Instant::now);
                live.tokens = event["tokens"].as_u64().unwrap_or(live.tokens);
                if first_arrived {
                    if let Some(cached) = live.prefill_cached {
                        let fresh = live.prefill.1.saturating_sub(cached);
                        if fresh >= PREFILL_CHART_MIN_TOKENS {
                            let elapsed = first_at.duration_since(live.started).as_secs_f64();
                            if elapsed > 0.0 {
                                let rate = fresh as f64 / elapsed;
                                let live_id = live.id.clone();
                                self.prefill_seq += 1;
                                let seq = self.prefill_seq;
                                if self.completed_prefills.len() == COMPLETED_PREFILL_CAP {
                                    self.completed_prefills.pop_front();
                                }
                                self.completed_prefills.push_back((seq, live_id, rate));
                            }
                        }
                    }
                }
            }
            _ => {}
        }
    }

    fn snapshot_live(&self) -> Value {
        Value::Array(
            self.live
                .iter()
                .map(|live| {
                    let decoding = live.first_token.map_or(0.0, |first| first.elapsed().as_secs_f64());
                    json!({
                        "id": live.id,
                        "seconds": live.started.elapsed().as_secs_f64(),
                        "prefill_done": live.prefill.0,
                        "prefill_total": live.prefill.1,
                        "prefill_cached": live.prefill_cached,
                        "tokens": live.tokens,
                        "decode_seconds": decoding,
                    })
                })
                .collect(),
        )
    }

    fn snapshot(&self) -> Value {
        json!({"live": self.snapshot_live(), "recent": self.recent, "requests": self.requests, "failed": self.failed,
               "prompt_tokens": self.prompt_tokens, "cached_tokens": self.cached_tokens,
               "completion_tokens": self.completion_tokens})
    }
}

pub struct Runtime {
    shared: Arc<Shared>,
    queue: mpsc::UnboundedSender<Job>,
    control: mpsc::UnboundedSender<Control>,
    driver: Mutex<Option<tokio::task::JoinHandle<()>>>,
}

/// The `straydog worker` arguments for these settings.
pub fn worker_args(settings: &Settings) -> Vec<OsString> {
    let mut args: Vec<OsString> = vec!["worker".into()];
    let mut push = |name: &str, value: String| {
        args.push(format!("--{name}").into());
        args.push(value.into());
    };
    push("model", settings.model.display().to_string());
    push("model-name", settings.bundle.model.to_string());
    push("provider", settings.bundle.provider.to_string());
    push("quant", settings.bundle.quant.to_string());
    if settings.draft_max > 0 {
        if let Some(drafter) = &settings.model_draft {
            push("drafter", drafter.display().to_string());
        } else if !settings.no_drafts
            && settings.bundle.is_local()
            && straydog_engine::bundle::architecture_of(settings.bundle).ok().as_deref()
                == Some(straydog_engine::arch::muse_glimmer::ARCHITECTURE)
        {
            // Resolve local companion DFlash2 path outside the worker sandbox so sibling `dflash*`
            // folders (e.g. `../dflash-Q8_0`) remain accessible when the worker cannot list `..`.
            if let Some(path) = straydog_engine::arch::muse_glimmer::dflash::find_dflash_gguf_in(&settings.model, None) {
                push("drafter", path.display().to_string());
            }
        }
        if settings.model_draft.is_some() || settings.bundle.is_on_demand() {
            push("speculative", settings.draft_max.to_string());
        }
    }
    if let Some(vision) = &settings.model_vision {
        push("mmproj", vision.display().to_string());
    }
    for (path, strength) in &settings.lora {
        push("lora", path.display().to_string());
        push("lora-strength", strength.to_string());
    }
    push("devices", settings.gpu.iter().map(usize::to_string).collect::<Vec<_>>().join(","));
    push("split-mode", if settings.split_mode == SplitMode::Layer { "layer" } else { "experts" }.into());
    push("context", settings.ctx_size.to_string());
    push("vram-bytes", settings.vram.bytes(settings.gpu.len())
        .map_or_else(|| "auto".into(), |bytes| bytes.iter().map(u64::to_string).collect::<Vec<_>>().join(",")));
    push("state-ram-bytes", ((settings.state_ram * (1u64 << 30) as f64) as u64).to_string());
    if let Some(mib) = settings.row_cache {
        push("row-cache-bytes", (u64::from(mib) << 20).to_string());
    }
    // (a batch the budgets derived goes as auto, so that the worker and the engine can tell it from one given: only the derived is narrowed)
    push("prefill-batch-size", match settings.batch_size {
        Some(batch) if !settings.batch_derived => batch.to_string(),
        _ => "auto".into(),
    });
    push("gemm", if settings.gemm == Gemm::Fp16 { "fp16" } else { "fp32" }.into());
    push("gemm-min-batch", settings.gemm_min_batch.to_string());
    // Isolation hides the worker's cgroup limits from it; host-memory policies (page-locking
    // expert banks) must see the memory this process tree may actually use.
    push("host-memory-bytes", straydog_engine::host::host_memory_bytes().to_string());
    for file in straydog_engine::host::memory_limit_files() {
        push("host-memory-limit-file", file.display().to_string());
    }
    push("data-dir", settings.data_dir.display().to_string());
    // (the marks kept beside the trees, of the files as they were when last read through and checked: the worker compares each with the file
    // it opens. Read here: a worker contained on Windows reads only the files granted to it, and a mark is written after the grants, so it
    // found none and every start read the whole model through: 76.7 GB in 17.6 s of a 19.4 s start on a PC, at each of its starts)
    for (name, mark) in kept_marks(settings) {
        push("file-mark", format!("{name}={mark}"));
    }
    if let Some(gib) = settings.expert_ram {
        push("host-expert-bytes", ((gib * (1u64 << 30) as f64) as u64).to_string());
    }
    push("parallel", settings.parallel.as_arg());
    // (draft_max = 0 given: the worker leaves DSpark out as well)
    if settings.no_drafts {
        args.push("--no-drafts".into());
    }
    args
}

/// The marks kept beside the pinned files' trees, by the files' names ([`straydog_engine::verity::kept_stamp`]): none where a file has none.
fn kept_marks(settings: &Settings) -> Vec<(String, String)> {
    use straydog_engine::bundle;
    bundle::verity_pins_in(&settings.model, settings.bundle).unwrap_or_default().into_iter()
        .filter_map(|(asset, _)| Some((asset.name.clone(), straydog_engine::verity::kept_stamp(&bundle::tree_path(&settings.data_dir, &asset))?)))
        .filter(|(name, mark)| !name.contains('=') && !mark.contains('\n'))
        .collect()
}

/// The verity trees the worker reads: the pinned shards' in the data directory.
fn trees(settings: &Settings) -> Result<Vec<PathBuf>, String> {
    use straydog_engine::bundle;
    Ok(bundle::verity_pins_in(&settings.model, settings.bundle)?.iter().map(|(asset, _)| bundle::tree_path(&settings.data_dir, asset)).collect())
}

/// Whether verity trees are still to be built (missing or stale/mismatched against the current
/// pins) before the worker can start.
pub fn missing_trees(settings: &Settings) -> Result<bool, String> {
    use straydog_engine::{bundle, verity};
    Ok(bundle::verity_files_in(&settings.model, settings.bundle)?.iter().any(|(_, asset, digest)| {
        let tree = bundle::tree_path(&settings.data_dir, asset);
        !matches!(
            verity::parse_digest(digest),
            Ok(expected) if verity::Verifier::open(&tree, asset.bytes, &expected, verity::BLOCK).is_ok()
        )
    }))
}

/// `--check-model`: whether the model the settings name loads as it is, said in one line. Every
/// pinned file is there at its size, and each verity tree is there with the pinned digest at its
/// top. Nothing is hashed, built, written or downloaded: a program updating Straydog asks the new
/// executable this before it serves, since pins that changed would only fail once loading began.
pub fn check_model(settings: &Settings) -> Result<String, String> {
    use straydog_engine::{bundle, verity};
    let sized = |path: &Path, asset: &bundle::Asset| match std::fs::metadata(path) {
        Ok(found) if found.len() == asset.bytes => Ok(()),
        Ok(found) => Err(format!("{}: {} bytes where the pinned file has {}", path.display(), found.len(), asset.bytes)),
        Err(exc) => Err(format!("{}: {exc}", path.display())),
    };
    let files = bundle::verity_files_in(&settings.model, settings.bundle)?;
    for (path, asset, digest) in &files {
        sized(path, asset)?;
        let tree = bundle::tree_path(&settings.data_dir, asset);
        if !tree.is_file() {
            return Err(format!("no verity tree {}: the server would build it first, hashing {}", tree.display(), path.display()));
        }
        verity::Verifier::open(&tree, asset.bytes, &verity::parse_digest(digest)?, verity::BLOCK)
            .map_err(|exc| format!("{exc} (not the pinned {})", asset.name))?;
    }
    let (resources, drafter) = if settings.bundle.is_on_demand() {
        (bundle::on_demand(settings.bundle)?.resources, None)
    } else {
        let pins = bundle::bundle(settings.bundle)?;
        // (a drafter of a file of its own: DFlash2's, or Qwen3.8's MTP layer; a GGUF holding its MTP layer has none)
        let drafter = settings.model_draft.as_ref().and_then(|directory| match straydog_engine::dflash2::find_in(directory) {
            Some((df, drafter)) => Some((df, drafter.asset())),
            None => pins.drafter.clone().map(|pin| (directory.join(&pin.name), pin)),
        });
        (pins.resources, drafter)
    };
    for asset in &resources {
        sized(&settings.model.join(&asset.name), asset)?;
    }
    if let Some((path, asset)) = &drafter {
        sized(path, asset)?;
    }
    let count = files.len() + resources.len() + usize::from(drafter.is_some());
    Ok(format!("Straydog model ready: {} in {} ({count} files)", settings.bundle, settings.model.display()))
}

/// The worker's isolated command (its trees must exist).
pub fn worker_command(settings: &Settings) -> Result<Command, String> {
    straydog_isolation::worker_command(&worker_args(settings), &exposure(settings)?)
}

/// What the worker reads (never writes): the pinned files and their directories, never the API
/// key file, and the shards' verity trees in the data directory.
pub fn exposure(settings: &Settings) -> Result<straydog_isolation::Exposure, String> {
    use straydog_engine::bundle;
    let mut trees = trees(settings)?;
    if let Some(tree) = trees.iter().find(|tree| !tree.is_file()) {
        return Err(format!("no verity tree {}: it is built at the server's start, or by `straydog verify`", tree.display()));
    }
    trees.extend(straydog_engine::host::memory_limit_files());
    let tree_directory = Some(settings.data_dir.join("verity")).filter(|directory| directory.is_dir());
    let add_exposed = |files: &mut Vec<PathBuf>, directories: &mut Vec<PathBuf>, path: PathBuf| {
        if let Some(parent) = path.parent() {
            if !directories.iter().any(|dir| dir == parent) {
                directories.push(parent.to_path_buf());
            }
        }
        if !files.iter().any(|existing| existing == &path) {
            files.push(path);
        }
    };
    if settings.bundle.is_on_demand() {
        let pins = bundle::on_demand(settings.bundle)?;
        let sidecars = pins.sidecars.iter().map(|sidecar| &sidecar.asset);
        let mut files: Vec<PathBuf> =
            pins.shards.iter().chain(&pins.resources).chain(sidecars).map(|asset| settings.model.join(&asset.name)).collect();
        let mut directories: Vec<PathBuf> = [settings.model.clone()].into_iter().chain(tree_directory).collect();
        // (the built vision encoder and every pinned prebuilt GGUF sidecar present: their verity trees are among `trees`)
        if let Some(vision) = bundle::vision_source(settings.bundle)?
            .map(|vision| settings.model.join(&vision.asset.name))
            .filter(|path| path.is_file())
        {
            add_exposed(&mut files, &mut directories, vision);
        }
        for (sidecar, path) in bundle::all_sidecars_in(&settings.model, settings.bundle)? {
            if sidecar.kind.is_drafter() && settings.no_drafts && sidecar.kind != bundle::SidecarKind::Dspark {
                continue;
            }
            add_exposed(&mut files, &mut directories, path);
        }
        if let Some(vision) = settings.model_vision.as_deref() {
            add_exposed(&mut files, &mut directories, vision.to_path_buf());
        }
        let arch = bundle::architecture_of(settings.bundle).ok();
        if !settings.no_drafts {
            let extra_drafter = match arch.as_deref() {
                Some(straydog_engine::arch::muse_glimmer::ARCHITECTURE) => match settings.model_draft.as_deref() {
                    Some(explicit) => straydog_engine::arch::muse_glimmer::dflash::find_dflash_gguf_in(explicit, None),
                    None if settings.bundle.is_local() => {
                        straydog_engine::arch::muse_glimmer::dflash::find_dflash_gguf_in(&settings.model, None)
                    }
                    None => None,
                },
                Some(straydog_engine::arch::nemochonk::ARCHITECTURE) => match settings.model_draft.as_deref() {
                    Some(explicit) => straydog_engine::arch::nemochonk::mtp::find_mtp_gguf_in(explicit, None),
                    None if settings.bundle.is_local() => {
                        straydog_engine::arch::nemochonk::mtp::find_mtp_gguf_in(&settings.model, None)
                    }
                    None => None,
                },
                _ => None,
            };
            if let Some(path) = extra_drafter {
                add_exposed(&mut files, &mut directories, path);
            }
        }
        if arch.as_deref() == Some(straydog_engine::arch::muse_glimmer::ARCHITECTURE) {
            // (the LoRA adapters, read whole by the worker)
            for (adapter, _) in &settings.lora {
                add_exposed(&mut files, &mut directories, adapter.clone());
            }
        }
        files.extend(trees);
        return Ok(straydog_isolation::Exposure {
            executable: std::env::current_exe().map_err(|exc| exc.to_string())?,
            files,
            directories,
            working_directory: settings.model.clone(),
            secrets: settings.api_key_file.iter().cloned().collect(),
        });
    }
    let pins = straydog_engine::bundle::bundle(settings.bundle)?;
    let mut files: Vec<PathBuf> =
        pins.shards.iter().chain(&pins.resources).map(|asset| settings.model.join(&asset.name)).collect();
    let mut directories = vec![settings.model.clone()];
    // (a more exact engram table the bundle reads in its last shard's place, there or beside it)
    if let Some((_, path)) = bundle::table_in(&settings.model, settings.bundle)?.filter(|(table, _)| !table.bundled) {
        if let Some(shard) = pins.shards.last() {
            files.retain(|file| *file != settings.model.join(&shard.name));
        }
        directories.extend(path.parent().map(std::path::Path::to_path_buf).filter(|directory| *directory != settings.model));
        files.push(path);
    }
    if let (Some(drafter), true) = (&settings.model_draft, settings.draft_max > 0) {
        let path = straydog_engine::dflash2::file_in(drafter).or_else(|| pins.drafter.as_ref().map(|pin| drafter.join(&pin.name)));
        if let Some(path) = path {
            files.push(path);
            directories.push(drafter.clone());
        }
    }
    if let Some(vision) = &settings.model_vision {
        files.push(vision.clone());
        directories.extend(vision.parent().map(std::path::Path::to_path_buf));
    }
    for (adapter, _) in &settings.lora {
        add_exposed(&mut files, &mut directories, adapter.clone());
    }
    files.extend(trees);
    directories.extend(tree_directory);
    Ok(straydog_isolation::Exposure {
        executable: std::env::current_exe().map_err(|exc| exc.to_string())?,
        files,
        directories,
        working_directory: settings.model.clone(),
        secrets: settings.api_key_file.iter().cloned().collect(),
    })
}

/// The paths the worker reads, for [`straydog_isolation::why_refused`]: the pinned files, then the
/// directories it opens them in.
#[cfg(any(windows, test))]
fn refusal_paths(exposure: &straydog_isolation::Exposure) -> Vec<PathBuf> {
    exposure.files.iter().chain(&exposure.directories).cloned().collect()
}

/// [`Refusal`] for these settings: on Windows, what [`straydog_isolation::why_refused`] says of the
/// paths the worker reads; elsewhere nothing.
fn refusal_of(settings: &Settings) -> Refusal {
    #[cfg(windows)]
    {
        let settings = settings.clone();
        Arc::new(move || straydog_isolation::why_refused(&refusal_paths(&exposure(&settings).ok()?)))
    }
    #[cfg(not(windows))]
    {
        let _ = settings;
        Arc::new(|| None)
    }
}

/// The start of the server's message for a worker that was still loading when its startup timeout ran out.
const STARTUP_TIMEOUT: &str = "Straydog did not load within its startup timeout";
/// The start of the server's message for a worker whose ready frame is not the one asked for: the server's own finding, reported as
/// it is (the worker's last line is an earlier step's).
const STARTUP_MISMATCH: &str = "Straydog startup contract mismatch";

/// The reason a worker failed to start, cut to its last 500 characters: the panic it ended in (its
/// `panicked at` line and the message after it, without Rust's backtrace note), else the last line
/// it wrote to standard error that is not a warning of its launcher's; or `message` when it wrote
/// none. A worker the startup timeout stopped was still loading: its last line is where it was, not
/// why it failed, so the timeout leads and the line follows (a test server pinning a 112 GiB host tier
/// beside a full page cache was reported as "Straydog dense authentication: 881 tensors, ...").
fn start_reason(tail: &str, message: String) -> String {
    let lines: Vec<&str> = tail.lines().map(str::trim).filter(|line| !line.is_empty()).collect();
    let panic = lines.iter().rposition(|line| line.starts_with("thread '") && line.contains(" panicked at "));
    let reason = match panic {
        Some(at) => {
            let message = lines[at + 1..].iter().take_while(|line| !line.starts_with("note: ") && **line != "stack backtrace:");
            std::iter::once(&lines[at]).chain(message).copied().collect::<Vec<_>>().join(" ")
        }
        None => match lines.iter().rev().find(|line| !line.starts_with(straydog_isolation::LAUNCHER_WARNING)) {
            Some(line) if message.starts_with(STARTUP_TIMEOUT) => format!("{message}; the worker's last line: {line}"),
            Some(line) => line.to_string(),
            None => return message,
        },
    };
    reason.chars().skip(reason.chars().count().saturating_sub(500)).collect()
}

/// Whether the reason says the OS refused the worker access (so the server looks for why).
fn was_refused(reason: &str) -> bool {
    reason.contains(ACCESS_DENIED)
}

/// What the server reports of a worker that failed to start, with `why` after the worker's reason.
fn start_failure(reason: &str, why: Option<&str>) -> String {
    let reason = why.map_or_else(|| reason.to_string(), |why| format!("{reason}: {why}"));
    format!("Straydog failed to start ({reason}); see the server log and restart the server")
}

/// The minimal environment the worker starts with: no proxy, token, secret or key variables.
fn worker_environment() -> Vec<(OsString, OsString)> {
    // On Windows the launcher passes on what the worker needs (and gives it its own TEMP).
    #[cfg(windows)]
    let system: &[&str] = &straydog_isolation::WORKER_VARIABLES;
    #[cfg(not(windows))]
    let system: &[&str] = &["PATH", "HOME", "USER", "LANG", "TZ", "TERM"];
    // (and the engine's switches: the containment passes the same list on, bubblewrap and the AppContainer alike)
    let keep: Vec<&str> = system.iter().chain(&straydog_isolation::ENGINE_VARIABLES).copied().collect();
    std::env::vars_os()
        .filter(|(name, _)| keep.iter().any(|kept| name.to_string_lossy().eq_ignore_ascii_case(kept)))
        .collect()
}

/// How the model was placed: what decides its speed.
pub fn ready_summary(ready: &Value) -> String {
    let placement = &ready["placement"];
    if let Some(slots) = placement["expert_slots"].as_array() {
        // Engines over the GPUs (each over one or several, splitting its layers), routed experts
        // in VRAM slots and a host tier.
        let gib = |value: &Value| value.as_u64().unwrap_or(0) as f64 / (1u64 << 30) as f64;
        let devices = placement["devices"].as_array().cloned().unwrap_or_default();
        let layers: Vec<String> = placement["layers"].as_array().into_iter().flatten().enumerate().map(|(index, range)| {
            let on: Vec<String> = devices.get(index).and_then(Value::as_array).into_iter().flatten().map(Value::to_string).collect();
            let gpus = if on.len() > 1 { format!(" on GPUs {}", on.join("+")) } else if on.len() == 1 { format!(" on GPU {}", on[0]) } else { String::new() };
            format!("{}-{}{gpus}", range[0], range[1].as_u64().unwrap_or(1).saturating_sub(1))
        }).collect();
        let slots: Vec<String> = slots.iter().map(|slots| slots.to_string()).collect();
        // (DeepSeek-V4.1's DSpark drafter, when it is placed: the experts it keeps in each stage)
        let dspark = match placement["dspark"]["resident"].as_array() {
            Some(kept) => format!(", DSpark drafter with {} experts a stage", kept.iter().map(Value::to_string).collect::<Vec<_>>().join("/")),
            None => String::new(),
        };
        let expert_keep = match (placement["expert_keep"]["keep"].as_u64(), placement["expert_keep"]["table"].as_str()) {
            (Some(keep), Some(table)) => format!(", expert keep {keep}/384 ({table})"),
            _ => String::new(),
        };
        return format!(
            "Straydog ready: {} {}, context {}, layers {} with {} expert slots, {:.1} GiB host tier, prefill batch {}{dspark}{expert_keep}; {} using {:.1} of {:.1} GiB",
            ready["model"].as_str().unwrap_or("-"), ready["quantization"].as_str().unwrap_or("-"), ready["context"],
            layers.join(" | "), slots.join(" | "), gib(&placement["host_expert_bytes"]), placement["prefill_batch_size"],
            ready["gpu"]["name"].as_str().unwrap_or("GPU"), gib(&ready["gpu"]["allocated_bytes"]), gib(&ready["gpu"]["budget_bytes"]),
        );
    }
    let residency = if placement["resident"] == true {
        "fully resident"
    } else if placement["partial"] == true {
        "partially resident"
    } else {
        "bounded expert cache"
    };
    let drafts = ready["speculative_drafts"].as_u64().unwrap_or(0);
    let gib = |value: &Value| value.as_u64().unwrap_or(0) as f64 / (1u64 << 30) as f64;
    let gpu = &ready["gpu"];
    let names: Vec<&str> = gpu["name"].as_str().unwrap_or("GPU").split(" + ").collect();
    let devices = if names.len() > 1 && names.iter().all(|name| *name == names[0]) {
        format!("{}× {}", names.len(), names[0])
    } else {
        names.join(" + ")
    };
    let engram = ready["engram"]["precision"].as_str()
        .map_or_else(String::new, |precision| format!(", engram {precision} ({})", ready["engram"]["file"].as_str().unwrap_or("-")));
    // (what the placement's first choice would have needed: a little more VRAM, a faster start)
    let note = placement["note"].as_str().map_or_else(String::new, |note| format!(" ({note})"));
    // (a read of enough new tokens is read in wider batches than the ones asked for, where the workspaces hold them)
    let wide = match (placement["prefill_wide_rows"].as_u64(), placement["prefill_wide_from"].as_u64()) {
        (Some(rows), Some(from)) if rows > 0 => format!(", up to {rows} rows from a read of {from} new tokens"),
        _ => placement["prefill_wide_note"].as_str().map_or_else(String::new, |note| format!(" ({note})")),
    };
    // (Inkling-2-Mini's DSpark drafter, placed: it drafts with no `speculative_drafts` of its own)
    let spec_label = if placement["dspark"] == true {
        "DSpark drafter".to_string()
    } else if drafts > 0 {
        let kind = ready["speculation"]
            .as_array()
            .and_then(|list| list.first())
            .and_then(|item| item["kind"].as_str())
            .unwrap_or("mtp");
        let name = if kind == "dflash2" { "DFlash2" } else { "MTP" };
        format!("{name} {drafts}")
    } else {
        "no speculation".into()
    };
    // (LoRA adapters attached to the model, each with its strength)
    let lora: String = placement["lora"]
        .as_array()
        .map(|adapters| {
            adapters.iter().map(|adapter| format!(", LoRA {} x{}", adapter["file"].as_str().unwrap_or("-"), adapter["strength"])).collect()
        })
        .unwrap_or_default();
    let expert_keep = match (placement["expert_keep"]["keep"].as_u64(), placement["expert_keep"]["table"].as_str()) {
        (Some(keep), Some(table)) => {
            let mode = if placement["expert_keep"]["compact"] == true { ", compact" } else { "" };
            format!(", expert keep {keep} ({table}{mode})")
        }
        _ => String::new(),
    };
    format!(
        "Straydog ready: {}{engram}, context {}, {residency}, {}{lora}{expert_keep}, K/V in {}, prefill batch {}{wide}{note}; {devices} using {:.1} of {:.1} GiB",
        ready["quantization"].as_str().unwrap_or("-"),
        ready["context"],
        spec_label,
        if placement["host_kv"] == true { "host memory" } else { "VRAM" },
        placement["prefill_batch_size"],
        gib(&gpu["allocated_bytes"]),
        gib(&gpu["budget_bytes"]),
    )
}

/// A loading stage as the log names it.
fn stage_name(stage: &str, total: u64) -> String {
    let size = if total > 0 { format!(" ({:.1} GB)", total as f64 / 1e9) } else { String::new() };
    match stage {
        "authenticate" => format!("authenticating the model files{size}"),
        "drafter" => format!("authenticating the drafter{size}"),
        "prepare" => "placing the model on the GPUs".into(),
        "load" => format!("reading and authenticating the model into place{size}"),
        "warm" => "warming up the GPU code".into(),
        "vram" if total > 0 => format!("waiting for another process to free GPU memory ({:.1} GiB needed on a GPU)",
                                       total as f64 / (1u64 << 30) as f64),
        "vram" => "waiting for another process to free GPU memory".into(),
        other => format!("{other}{size}"),
    }
}

/// New prompt tokens from which a prefill's rate is shown: a few tokens' time is the request's fixed cost (the checkpoint
/// plan, the last row's head, the MTP layer's pairs), and their rate says nothing of how fast a prompt is read.
pub const PREFILL_RATE_TOKENS: u64 = 256;

/// What a request's prompt read: its new tokens and their time, and their rate from PREFILL_RATE_TOKENS on.
fn prefill_summary(usage: &Value, timings: &Value) -> String {
    let fresh = timings["prefill_tokens"].as_u64().or_else(|| {
        Some(usage["prompt_tokens"].as_u64()?.saturating_sub(usage["cached_tokens"].as_u64().unwrap_or(0)))
    });
    match (fresh, timings["prefill_seconds"].as_f64()) {
        (Some(fresh), Some(seconds)) => {
            let rate = if fresh >= PREFILL_RATE_TOKENS && seconds > 0.0 { format!(" ({:.0} tok/s)", fresh as f64 / seconds) } else { String::new() };
            // (the batches it ran in, and how wide: a partially resident prompt streams nearly every expert outside the slots once a batch)
            let batches = match (timings["prefill_batches"].as_u64(), timings["prefill_batch_rows"].as_u64()) {
                (Some(batches), Some(rows)) if batches > 0 => format!(" in {batches} batch{} of up to {rows} rows", if batches == 1 { "" } else { "es" }),
                _ => String::new(),
            };
            format!("new {fresh} in {:.0} ms{rate}{batches}", seconds * 1e3)
        }
        (Some(fresh), None) => format!("new {fresh}"),
        _ => "new -".into(),
    }
}

/// An exit status as the log gives it: on Windows a failure code in hex, with those of memory and crashes named (STATUS_NO_MEMORY is
/// what a refused allocation ends a process with, STATUS_COMMITMENT_LIMIT the system's commit charge at its limit).
fn exit_status(status: &std::process::ExitStatus) -> String {
    #[cfg(windows)]
    if let Some(code) = status.code().map(|code| code as u32).filter(|code| *code >= 0x8000_0000) {
        let name = match code {
            0xC000_0017 => " STATUS_NO_MEMORY: out of memory",
            0xC000_012D => " STATUS_COMMITMENT_LIMIT: the system's commit charge reached its limit",
            0xC000_0005 => " STATUS_ACCESS_VIOLATION",
            0xC000_0409 => " STATUS_STACK_BUFFER_OVERRUN: a fail-fast abort",
            0xC000_00FD => " STATUS_STACK_OVERFLOW",
            _ => "",
        };
        return format!("exit code 0x{code:08X}{name}");
    }
    #[cfg(unix)]
    if std::os::unix::process::ExitStatusExt::signal(status) == Some(9) {
        return format!("{status}; the system may have stopped it for memory");
    }
    status.to_string()
}

/// Whether a line the worker wrote on stderr is in the log without --verbose. The warm-up's own account stays: how long it took, and what it
/// placed; so does the account of the host banks a partially resident model page-locked; of the GPU memory freed after the start that the
/// expert slots took, or could not; and of the drafts a pass offers and those a long match's copy takes, which the engine chooses by
/// what their passes cost, at the first choice and at each change. When the read-ahead hint opens and shuts (Windows) is only with
/// --verbose: it follows the drive's reads, a line every few seconds through a day of serving, and each request's line already says how
/// many hints were taken and left. The expert store's account of its evictions against an LRU's and the best possible ones stays: a line
/// every 2^20 uses of decode and verify passes, a few minutes
/// of decoding. A row table's account of its cache (Engram's rows) stays too: a line every 2^20 rows asked, ~20K tokens. So does what
/// DSpark's confidences met on served drafts: a line every 4096 drafts tried, some minutes of an agent's use. The machine's memory as a start
/// finds it is a line a start. A read's phases (STRAYDOG_PREFILL_PHASES) are what that switch asks for: written only with it set. A failed
/// request whose reset failed too keeps its original failure here: the request's own error says only that the reset failed (a GPU fault is
/// found at the reset's wait), and the operation that faulted, with its file and line, was otherwise only in a --verbose log; and so does the
/// line that says where in the request a fatal failure came (the prompt's read or the reply, the banks locked, the GPUs' budgets). A K/V
/// grown ahead between requests is a line a growth, a few a conversation; a reply's loop let go (crate::loop_guard), a line a loop.
fn stays_in_the_log(line: &str) -> bool {
    ["Straydog warm", "Straydog filled", "Straydog stopped warming", "Straydog cannot warm", "Straydog host banks", "Straydog speed first",
     "Straydog prefix", "Straydog conversation", "Straydog layer trace:", "Straydog CPU experts", "Straydog GPU read-only host registration:",
     "Straydog VRAM:", "WARN Straydog VRAM:", "WARN Straydog host banks", "WARN Straydog cannot lock more banks", "Straydog drafts:",
     "Straydog copies:", "Straydog row proofs:", "Straydog layer split", "Straydog expert slots by device", "Straydog pipelined",
     "Straydog state digest", "Straydog pass:", "Straydog assist profile:", "Straydog expert reuse", "Straydog vision", "Straydog row cache:",
     "Straydog DSpark calibration", "Straydog memory at the start", "PHASES ", "Straydog could not reset after a failed generation",
     "Straydog failure place: ", "Straydog gather ahead", "Straydog host tier", "Straydog trees:", "Straydog K/V:", "WARN Straydog K/V:",
     "Straydog loop guard:", "Straydog reply ended at a second"]
        .iter().any(|start| line.starts_with(start))
}

/// Whether a frame from the worker answers an ask for the warm-up state ([`Runtime::save_warm_state`]): the state, or an error to it (no
/// other frame carries that id).
fn is_late_warm_state(event: &Value) -> bool {
    event["id"] == "warm-state"
}

/// The worker's last lines on stderr (an allocation that failed, a GPU error, a panic), for the log line that says it stopped: empty
/// when it wrote none.
fn worker_said(tail: &[u8]) -> String {
    let text = String::from_utf8_lossy(tail);
    let lines: Vec<&str> = text.lines().map(str::trim).filter(|line| !line.is_empty()).collect();
    let last = &lines[lines.len().saturating_sub(6)..];
    if last.is_empty() { String::new() } else { format!("; its last lines: {}", last.join(" | ")) }
}

/// A partially resident request's breakdown: a generated token's wait for the GPU and the CPU experts' time, where its routes ran, its passes,
/// the experts its prompt streamed over the bus (and the routes of others the CPU computed), and the memory it ended with.
fn partial_summary(detail: &Value, timings: &Value) -> String {
    let number = |key: &str| detail[key].as_f64().unwrap_or(0.0);
    let decode = timings["decode_tokens_per_second"].as_f64().map_or(0.0, |rate| 1e3 / rate.max(1e-9));
    let (wait, cpu) = (number("wait_ms"), number("cpu_ms"));
    // (the passes by rows, a pass of one row and of two always, and of more where there were some: the drafts a pass offers go up to three)
    let pass_rows = |rows: usize| (detail["passes"][rows - 1].as_u64().unwrap_or(0), detail["pass_ms"][rows - 1].as_f64().unwrap_or(0.0));
    let passes = (pass_rows(1), pass_rows(2));
    let wider: String = (3..=4).map(pass_rows).zip(3..).filter(|((count, _), _)| *count > 0)
        .map(|((count, ms), rows)| format!(", {count} of {rows} ({ms:.1} ms)")).collect();
    // (where a drafter is: the drafts a pass offered at the end of the request, which the engine chooses by what its passes cost)
    let drafts = detail["drafts"].as_u64().map_or_else(String::new, |drafts| format!("; drafts in force: {drafts}"));
    let order = if timings["prefill_order"] == "layer" {
        // (the passes through every layer, each reading the banks, and the rows a pass takes at most)
        let passes = match (timings["prefill_layer_passes"].as_u64(), timings["prefill_layer_rows"].as_u64()) {
            (Some(passes), Some(rows)) => format!(" in {passes} passes of up to {rows} rows,"),
            _ => String::new(),
        };
        // (the hidden rows to the GPU and back: their bytes and the wall time of the copies)
        let number = |key: &str| timings[key].as_f64();
        let moved = match (number("prefill_rows_up_bytes"), number("prefill_rows_up_seconds"), number("prefill_rows_down_bytes"),
                           number("prefill_rows_down_seconds")) {
            (Some(up), Some(up_seconds), Some(down), Some(down_seconds)) =>
                format!(", hidden rows up {:.1} GB in {up_seconds:.1} s and down {:.1} GB in {down_seconds:.1} s", up / 1e9, down / 1e9),
            _ => String::new(),
        };
        // (where the pass's rows were: held in VRAM, or on the host and why)
        let held = match (timings["prefill_rows_vram"] == true, timings["prefill_rows_host_reason"].as_str()) {
            (true, _) => ", rows held in VRAM".to_string(),
            (false, Some(reason)) => {
                // (on the host: moving beside the compute, with what the compute still waited for, or why not)
                let beside = if timings["prefill_rows_overlap"] == true {
                    // (what page-locking the rows took of the commit, where it is known: whether Windows charges rows charged when they were allocated)
                    let charged = number("prefill_rows_lock_commit_bytes").map_or_else(String::new, |bytes| format!("; the lock took {:.2} GiB of commit", bytes / (1u64 << 30) as f64));
                    match (number("prefill_rows_overlap_stream_wait_seconds"), number("prefill_rows_overlap_host_wait_seconds")) {
                        (Some(rows), Some(last)) => format!(", copied beside the compute (it waited {rows:.1} s for rows to come up and {last:.1} s for the last to go down{charged})"),
                        _ => format!(", copied beside the compute{}", if charged.is_empty() { String::new() } else { format!(" ({})", &charged[2..]) }),
                    }
                } else {
                    timings["prefill_rows_overlap_reason"].as_str().map_or_else(String::new, |why| format!(", not copied beside the compute ({why})"))
                };
                format!(", rows on the host ({reason}){beside}")
            }
            _ => String::new(),
        };
        // (the layers' banks the pass loaded: their loads' time, of it the CPU's gathers of banks not page-locked and the waits for the staging's
        // copies, and the time the pass waited for a layer's bank to be read: where a pass whose experts take 1.5 ms each spends it, as an RTX
        // 4060 PC's 5,089-token prompt did, 80.8 s where another 4060 took 16.9 s for as many)
        // (and how they were read ahead: into how many buffers, around the page cache or through it. One buffer puts a layer's read after
        // the copy before it has gone up: a PC with 1.8 GiB of commit left read a 2,076-token prompt's 48 layers in 11.3 s, its reads and
        // gathers one after the other)
        // (with what the choice was made of: the bytes the pass reads from the files against the memory available then. An RTX 4060 PC's
        // first requests read around the cache, 42-74 GB from the drive, and the log could not say why)
        let chosen_by = match (number("prefill_bank_reread_bytes"), number("prefill_bank_available_bytes")) {
            (Some(reread), Some(available)) => format!(" ({:.1} GB to read from the files, {:.1} GB available)", reread / 1e9, available / 1e9),
            _ => String::new(),
        };
        let ahead = match (timings["prefill_bank_buffers"].as_u64(), timings["prefill_bank_direct"].as_bool()) {
            (Some(buffers), Some(direct)) => format!(", read ahead into {buffers} buffer{} {} the page cache{chosen_by}", if buffers == 1 { "" } else { "s" },
                                                     if direct { "around" } else { "through" }),
            _ => ", not read ahead".into(),
        };
        let banks = match (number("prefill_bank_loads"), number("prefill_bank_load_seconds")) {
            (Some(loads), Some(load)) if loads > 0.0 => format!(", banks {loads:.0} loads in {load:.1} s (gathers {:.1} s, staging waits {:.1} s), \
                                                             waited {:.1} s for their reads{ahead}", number("prefill_bank_gather_seconds").unwrap_or(0.0),
                                                            number("prefill_bank_staging_wait_seconds").unwrap_or(0.0),
                                                            number("prefill_bank_wait_seconds").unwrap_or(0.0)),
            _ => String::new(),
        };
        // (the experts the expert slots kept through the pass: the reply's first tokens find them there, where a pool let go whole was filled again)
        let kept = match number("prefill_slots_kept") {
            Some(kept) => format!(", {kept:.0} experts kept in the slots"),
            None => String::new(),
        };
        format!("; prefill layers first,{passes} {} rows a batch{held}{moved}{banks}{kept}", timings["prefill_batch_rows"].as_u64().unwrap_or(0))
    } else {
        // (a long prompt's layer order considered and not taken: the rows it could have had, the banks and the memory they had now)
        let policy = &timings["layer_prefill_policy"];
        match (policy["selected"].as_bool(), policy["layer_batch_rows"].as_u64()) {
            (Some(false), Some(rows)) => {
                let gib = |key: &str| policy[key].as_f64().map_or("-".into(), |bytes| format!("{:.1} GiB", bytes / (1u64 << 30) as f64));
                format!("; layer order not taken: {rows} rows a batch, banks {}, room {}", gib("bank_bytes"), gib("bank_room"))
            }
            _ => String::new(),
        }
    };
    // (decode passes the assist's round timed, one row each with no drafts: this request's decode rate is not its usual)
    let round = timings["assist_round_passes"].as_u64().filter(|passes| *passes > 0)
        .map_or_else(String::new, |passes| format!("; assist round: {passes} passes timed"));
    // (passes of a probe of the drafts' width chooser, at a width not in force)
    let probe = timings["drafts_probe_passes"].as_u64().filter(|passes| *passes > 0)
        .map_or_else(String::new, |passes| format!("; drafts probe: {passes} passes at another width"));
    let memory = match (detail["resident_gib"].as_f64(), detail["available_gib"].as_f64()) {
        (Some(resident), Some(available)) => {
            // (what the drive gave back for faults while it ran: Windows counts every process's)
            // (and of them the reply's, after the prompt had been read: an RTX 4060 PC's first replies took 68 ms a token of CPU, and whether
            // their experts' pages came from the drive the line could not say)
            let read_back = detail["fault_read_pages"].as_u64().map_or_else(String::new, |pages| {
                let whose = if detail["fault_reads_system"] == true { "every process" } else { "" };
                let reply = detail["fault_read_pages_reply"].as_u64()
                    .map_or_else(String::new, |reply| format!("{}{:.2} GB of them in the reply", if whose.is_empty() { "" } else { "; " },
                                                              reply as f64 * 4096.0 / 1e9));
                let note = if whose.is_empty() && reply.is_empty() { String::new() } else { format!(" ({whose}{reply})") };
                format!(", {:.2} GB read back from the drive{note}", pages as f64 * 4096.0 / 1e9)
            });
            let limit = detail["working_set_limit_gib"].as_f64().map_or_else(String::new, |gib| format!(", working set limit {gib:.1} GiB"));
            let kv = match (detail["kv_positions"].as_u64(), detail["kv_gib"].as_f64()) {
                (Some(positions), Some(gib)) => format!(", K/V {positions} positions {gib:.2} GiB in {}", if detail["kv_host"] == true { "host memory" } else { "VRAM" }),
                _ => String::new(),
            };
            format!("; memory: {resident:.1} GiB resident, {available:.1} GiB available, {} page faults{read_back}{limit}{kv}",
                    detail["page_faults"].as_u64().unwrap_or(0))
        }
        _ => String::new(),
    };
    // (Windows: the hints that read a layer's cold experts ahead, taken while the machine paged and left when it did not)
    let read_aheads = detail["read_aheads"].as_array().filter(|counts| counts.iter().any(|count| count.as_u64().unwrap_or(0) > 0))
        .map_or_else(String::new, |counts| format!("; read-ahead: {} taken, {} left", counts[0].as_u64().unwrap_or(0), counts[1].as_u64().unwrap_or(0)));
    // (where the GPU may take some of the CPU's routes: the level the engine's measuring left in force, 0 to the most)
    let assist = detail["assist"].as_u64().map_or_else(String::new, |level| format!(" (level {level})"));
    // (what "other" is made of, where the engine timed the step: the draft, the head, the first layer with the PLE,
    // the acceptance and the commit, and what the layers spent beyond the wait and the CPU; a part under 0.05 ms is left out.
    // Older metrics named the first layer and the PLE apart; those still add into first/PLE.)
    let steps = &detail["steps_ms"];
    let ms = |key: &str| steps[key].as_f64().unwrap_or(0.0);
    let parts: Vec<String> = [("draft", ms("draft")), ("head", ms("head")),
                              ("first/PLE", ms("first/PLE") + ms("first layer") + ms("PLE wait") + ms("PLE")),
                              ("accept", ms("accept")), ("in layers", (ms("layers") - wait - cpu).max(0.0))]
        .into_iter().filter_map(|(name, ms)| (ms >= 0.05).then(|| format!("{name} {ms:.1}"))).collect();
    let other_parts = if parts.is_empty() { String::new() } else { format!(" ({})", parts.join(", ")) };
    // (the CPU's time by the engine's phases: gate and up, the products, down with the weighted sum; the rest is the call's own)
    let cpu_parts = detail["cpu_phases_ms"].as_array().filter(|ms| ms.len() == 3 && cpu >= 0.05).map_or_else(String::new, |ms| {
        let ms: Vec<f64> = ms.iter().map(|value| value.as_f64().unwrap_or(0.0)).collect();
        format!(" (gate and up {:.1}, products {:.1}, down {:.1})", ms[0], ms[1], ms[2])
    });
    // (a prompt batch's experts with the fewest rows: the CPU computes their routes instead of the bus streaming them)
    let prompt_cpu = Some(number("prompt_cpu_routes")).filter(|routes| *routes >= 0.5).map_or_else(String::new, |routes| format!(" and the CPU {routes:.0} routes"));
    // (the wait by the GPU's own clock: its layer work from the CPU's result to the export, the rest of the wait launching and handing
    // over; and its resident experts, which run beside the CPU)
    let wait_parts = Some(number("layer_ms")).filter(|ms| *ms >= 0.05)
        .map_or_else(String::new, |ms| format!(" (the GPU's layer work {ms:.1}, its experts {:.1} beside the CPU)", number("gpu_experts_ms")));
    format!("; ms a token: GPU wait {wait:.1}{wait_parts}, CPU {cpu:.1}{cpu_parts}, other {:.1}{other_parts}; routes a token: GPU {:.0}, CPU {:.0}, assisted {:.0}{assist}, swaps {:.1}, in {} slots; passes: {} of 1 row ({:.1} ms), {} of 2 ({:.1} ms){wider}{drafts}; prompt streamed {:.0} experts{prompt_cpu}; graphs {} ({} replays){read_aheads}{memory}{order}{round}{probe}",
            (decode - wait - cpu).max(0.0), number("gpu_routes"), number("cpu_routes"), number("assisted_routes"), number("swaps"), detail["slots"].as_u64().unwrap_or(0),
            passes.0 .0, passes.0 .1, passes.1 .0, passes.1 .1, number("streamed"), detail["graphs"].as_u64().unwrap_or(0), detail["replays"].as_u64().unwrap_or(0))
}

/// The id the client named its request by (the worker request's `request_id`, see [`straydog_api::WorkerRequest`]).
fn client_request_id(body: &pyjson::Value) -> Option<&str> {
    match body.get("request_id") {
        Some(pyjson::Value::Str(id)) => Some(id),
        _ => None,
    }
}

/// One line per finished generation: what was read, what was reused, how fast; first the id the client named it by, if it did.
pub fn request_summary(event: &Value, id: Option<&str>) -> String {
    let (usage, timings) = (&event["usage"], &event["timings"]);
    let number = |value: &Value, digits: usize| value.as_f64().map_or("-".into(), |value| format!("{value:.digits$}"));
    let count = |value: &Value| value.as_u64().map_or("-".into(), |value| value.to_string());
    format!(
        "Straydog request: {}prompt {} tokens (reused {} from {}{}{}){}, {}, first token {} s{}, {} tokens at {} tok/s{}{}{}{}{}{}{}",
        id.map_or(String::new(), |id| format!("id {id}, ")),
        count(&usage["prompt_tokens"]),
        count(&usage["cached_tokens"]),
        timings["resumed_from"].as_str().unwrap_or("-"),
        // (the conversation an earlier run kept, loaded for this request: the time it took)
        timings["kept_seconds"].as_f64().map_or(String::new(), |seconds| format!(", loaded in {seconds:.1} s")),
        // (a prompt that agreed further than it could reuse: the client changed what came before)
        match timings["agreed_tokens"].as_u64() {
            Some(agreed) if agreed > usage["cached_tokens"].as_u64().unwrap_or(0) => format!(", the same as before for {agreed}"),
            _ => String::new(),
        },
        // (images, and the time their rows took: the encoder's, for those not kept from a turn before)
        match timings["images"].as_u64() {
            Some(images) => format!(", {images} image{} ({:.2} s)", if images == 1 { "" } else { "s" },
                                    timings["image_seconds"].as_f64().unwrap_or(0.0)),
            None => String::new(),
        },
        prefill_summary(usage, timings),
        number(&timings["ttft_seconds"], 2),
        // (of which restoring a checkpoint and saving the request's: copies of the whole state; and what is neither the prompt's reading
        // nor that: encoding the rendered conversation, copying out the earlier conversation's positions this prompt overwrites, growing the K/V,
        // putting the expert slots back)
        match (timings["resume_seconds"].as_f64().unwrap_or(0.0), timings["checkpoint_seconds"].as_f64().unwrap_or(0.0)) {
            (restore, save) if restore + save >= 0.05 => format!(" (checkpoints: restore {restore:.2} s, save {save:.2} s)"),
            _ => String::new(),
        } + &{
            let parts: Vec<String> = [("encode", "encode_seconds"), ("parking", "park_seconds"), ("K/V growth", "kv_growth_seconds"), ("slots back", "rebalance_seconds")]
                .into_iter().filter_map(|(name, key)| timings[key].as_f64().filter(|seconds| *seconds >= 0.05).map(|seconds| format!("{name} {seconds:.2} s")))
                .collect();
            if parts.is_empty() { String::new() } else { format!(" (besides reading: {})", parts.join(", ")) }
        },
        count(&usage["completion_tokens"]),
        number(&timings["decode_tokens_per_second"], 1),
        // (a generation that did not end of itself: what stopped it. A client that closed the stream (an agent that stopped a reply it
        // did not want) threw those tokens away, and its next prompt goes on from before them)
        match event["finish_reason"].as_str() {
            Some("cancelled") => ", stopped by the client".to_string(),
            Some("length") => ", stopped at its max_tokens".to_string(),
            _ => String::new(),
        } +
        // (an engine that verifies drafts says how many it checked and kept, and of those the engine's own)
        &match timings["draft_tokens"].as_u64() {
            Some(drafted) if drafted > 0 => format!(" ({} of {} drafts kept in {} passes; {} {} of {}{})", count(&timings["accepted_drafts"]), drafted,
                                                   count(&timings["decode_passes"]), timings["engine_drafter"].as_str().unwrap_or("DSpark"),
                                                   count(&timings["accepted_engine_drafts"]),
                                                   count(&timings["engine_draft_tokens"]),
                                                   // (DSpark's drafts made, whatever was verified of them, and how wide)
                                                   match (timings["engine_draft_runs"].as_u64(), timings["engine_draft_widths"].as_array()) {
                                                       (Some(runs), Some(widths)) => format!(", {runs} draft runs by width {}{}",
                                                           widths.iter().map(&count).collect::<Vec<_>>().join("/"),
                                                           // (what a draft took, the host's wait for it: of a drafted pass's time between passes)
                                                           timings["engine_draft_ms"].as_f64().filter(|_| runs > 0)
                                                               .map_or_else(String::new, |ms| format!(", {:.1} ms each", ms / runs as f64))),
                                                       _ => String::new(),
                                                   }),
            _ => String::new(),
        } + &match timings["wide_lookup"].as_array().map(|wide| wide.iter().map(|value| value.as_u64().unwrap_or(0)).collect::<Vec<_>>()).as_deref() {
            // (long lookup matches, followed: the tokens a verify pass of eight rows would have emitted for them, against the passes they took)
            Some(&[matches, tokens, passes]) if matches > 0 => format!("; long lookup matches {matches}: {tokens} tokens in {passes} passes, a pass of 8 each{}",
                timings["wide_lookup_runs"].as_array().map_or_else(String::new, |runs| {
                    format!(" (by tokens 1-8: {})", runs.iter().map(|count| count.as_u64().unwrap_or(0).to_string()).collect::<Vec<_>>().join("/"))
                })),
            _ => String::new(),
        } + &match (timings["penalty_top_passes"].as_u64(), timings["penalty_top_fallback_passes"].as_u64()) {
            (Some(passes), Some(retries)) => format!("; penalized top: {passes} passes, {retries} full-logit retries"),
            _ => String::new(),
        },
        // (an engine that streams experts says where the prefill's came from: what the first token waited on)
        match &timings["prefill_experts"] {
            experts if experts.is_object() => format!("; prefill expert reads: VRAM {}, host {}, drive {} ({:.0} MB)",
                                                      count(&experts["vram"]), count(&experts["host"]), count(&experts["drive"]),
                                                      timings["prefill_drive_bytes"].as_f64().unwrap_or(0.0) / 1e6),
            _ => String::new(),
        } + &match &timings["prefill_tail"] {
            // (the last tokens after a checkpoint taken on the way, a pass of their own: part of the reads above)
            tail if tail.is_object() => format!(", of them its last {} tokens after the checkpoint, a pass of their own: {:.0} ms, VRAM {}, host {}, drive {}",
                                                count(&tail["tokens"]), 1e3 * tail["seconds"].as_f64().unwrap_or(0.0),
                                                count(&tail["vram"]), count(&tail["host"]), count(&tail["drive"])),
            _ => String::new(),
        },
        // (the experts' other costs in the prefill)
        match &timings["prefill_store"] {
            store if store.is_object() => format!("; prefill store: {} write-backs, {} host-tier drops ({} while it was still filling), {} of {} prefetched unused, waits {:.3} s for reads, {:.3} s for slots, {:.3} s pinning",
                                                  count(&store["writebacks"]), count(&store["host_drops"]), count(&store["host_drops_short"]),
                                                  count(&store["prefetch_unused"]), count(&store["prefetched"]),
                                                  store["wait_seconds"].as_f64().unwrap_or(0.0), store["slot_wait_seconds"].as_f64().unwrap_or(0.0),
                                                  store["pin_seconds"].as_f64().unwrap_or(0.0)),
            _ => String::new(),
        },
        // (with DS41_PROFILE: the prefill's phases, longest first; a "… (count)" phase counts
        // events, so it has no unit and follows the timed ones)
        match &timings["prefill_profile"] {
            Value::Object(phases) if !phases.is_empty() => {
                let counter = |phase: &str| phase.ends_with(" (count)");
                let mut phases: Vec<(&String, f64)> = phases.iter().map(|(phase, value)| (phase, value.as_f64().unwrap_or(0.0))).collect();
                phases.sort_by(|a, b| counter(a.0).cmp(&counter(b.0)).then(b.1.total_cmp(&a.1)));
                format!("; prefill phases: {}", phases.iter().map(|(phase, value)| if counter(phase) {
                    format!("{phase} {value:.0}")
                } else {
                    format!("{phase} {value:.3} s")
                }).collect::<Vec<_>>().join(", "))
            }
            _ => String::new(),
        },
        // (a partially resident model says what held a token up, what a prompt streamed, and how the machine's memory stood)
        match &timings["partial_detail"] {
            detail if detail.is_object() => partial_summary(detail, timings),
            _ => String::new(),
        },
        // (an engine that streams experts says where a decoded token's came from)
        match &timings["experts_per_token"] {
            experts if experts["vram"].is_number() => format!("; decode expert reads a token: VRAM {}, host {}, drive {}",
                                                              number(&experts["vram"], 1), number(&experts["host"], 2),
                                                              number(&experts["drive"], 2)),
            _ => String::new(),
        },
        // (with DS41_PROFILE: the decode's phases, longest first; a "… (count)" phase has no unit
        // and follows the timed ones)
        match &timings["decode_profile"] {
            Value::Object(phases) if !phases.is_empty() => {
                let counter = |phase: &str| phase.ends_with(" (count)");
                let mut phases: Vec<(&String, f64)> = phases.iter().map(|(phase, ms)| (phase, ms.as_f64().unwrap_or(0.0))).collect();
                phases.sort_by(|a, b| counter(a.0).cmp(&counter(b.0)).then(b.1.total_cmp(&a.1)));
                let rows = timings["decode_pass_rows"].as_object().map_or_else(String::new, |rows| format!("; passes by rows: {}",
                    rows.iter().map(|(rows, pass)| {
                        let spent = |phase: &str| pass["phases"][phase].as_f64().map_or_else(String::new, |ms| format!(", {phase} {ms:.2}"));
                        format!("{rows}: {} at {:.2} ms{}{}", pass["passes"], pass["ms"].as_f64().unwrap_or(0.0), spent("export wait"), spent("CPU"))
                    }).collect::<Vec<_>>().join("; ")));
                format!("; decode phases (ms a token): {}{rows}", phases.iter().map(|(phase, value)| if counter(phase) {
                    format!("{phase} {value:.1}")
                } else {
                    format!("{phase} {value:.3}")
                }).collect::<Vec<_>>().join(", "))
            }
            _ => String::new(),
        },
    )
}

/// How long a stopped worker's processes and GPU memory are waited for.
///
/// Only the Linux wait reads it. Elsewhere there is no driver path to wait on.
#[cfg(target_os = "linux")]
const RELEASE_PATIENCE: Duration = Duration::from_secs(60);

/// The processes under `root`, it included, from /proc's parent links (Linux; elsewhere none).
fn descendants(root: u32) -> Vec<u32> {
    #[cfg(target_os = "linux")]
    {
        let mut children: std::collections::HashMap<u32, Vec<u32>> = std::collections::HashMap::new();
        for entry in std::fs::read_dir("/proc").into_iter().flatten().flatten() {
            let Some(pid) = entry.file_name().to_str().and_then(|name| name.parse::<u32>().ok()) else { continue };
            // The parent is the second field after the command name's closing parenthesis.
            let Ok(stat) = std::fs::read_to_string(entry.path().join("stat")) else { continue };
            if let Some(parent) = stat.rsplit_once(')').and_then(|(_, rest)| rest.split_whitespace().nth(1)?.parse().ok()) {
                children.entry(parent).or_default().push(pid);
            }
        }
        let (mut found, mut todo) = (Vec::new(), vec![root]);
        while let Some(pid) = todo.pop() {
            found.push(pid);
            todo.extend(children.remove(&pid).unwrap_or_default());
        }
        found
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = root;
        Vec::new()
    }
}

/// Whether `pid` still runs or still holds GPU memory: a process that has not exited (a zombie
/// has), or one whose memory the amdgpu driver is still freeing, which it does after the
/// process is gone (its entry under /sys/class/kfd/kfd/proc goes then).
#[cfg(target_os = "linux")]
fn holding(pid: u32) -> bool {
    let running = std::fs::read_to_string(format!("/proc/{pid}/stat"))
        .is_ok_and(|stat| stat.rsplit_once(')').and_then(|(_, rest)| rest.split_whitespace().next()) != Some("Z"));
    running || std::path::Path::new(&format!("/sys/class/kfd/kfd/proc/{pid}")).exists()
}

/// Wait until the worker's processes have exited and the GPU driver has let go of their
/// memory, so that a server started next finds the GPUs free (up to [`RELEASE_PATIENCE`]).
async fn released(holders: &[u32]) {
    #[cfg(target_os = "linux")]
    {
        let started = Instant::now();
        let mut said = false;
        loop {
            let held = holders.iter().filter(|&&pid| holding(pid)).count();
            if held == 0 {
                if said {
                    tracing::info!("Straydog's worker released the GPUs after {:.1} s", started.elapsed().as_secs_f64());
                }
                return;
            }
            if started.elapsed() >= RELEASE_PATIENCE {
                tracing::warn!("Straydog's worker has not released the GPUs after {} s", RELEASE_PATIENCE.as_secs());
                return;
            }
            if !said && started.elapsed() >= Duration::from_millis(500) {
                tracing::info!("Straydog waiting for its worker to exit and release the GPUs");
                said = true;
            }
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
    }
    #[cfg(not(target_os = "linux"))]
    let _ = holders;
}

/// The worker's pipes, and the process tree it heads (the sandbox and the worker in it).
struct Process {
    child: Child,
    tree: straydog_isolation::ProcessTree,
    stdin: ChildStdin,
    stdout: Frames<BufReader<ChildStdout>>,
    /// The tree's processes as last seen (the sandbox's leave the child's process group).
    holders: Vec<u32>,
}

/// Newline-terminated JSON frames from the worker. A read may be dropped midway (a control
/// message or a timeout wins the select it waits in): the bytes of the frame read so far stay
/// here, and the next read continues the same frame.
struct Frames<R> {
    reader: R,
    partial: Vec<u8>,
    /// Asks for the warm-up state the server stopped waiting for ([`Runtime::save_warm_state`]): their answers, when they come, are
    /// passed over by whichever read meets them. A worker busy reading its warm-up answered one after the 30 s wait, and the first
    /// request after a restart took it for its own and was refused as a mismatch (the worker started again under it).
    late_warm_states: usize,
}

impl<R: AsyncBufRead + Unpin> Frames<R> {
    fn new(reader: R) -> Frames<R> {
        Frames { reader, partial: Vec::new(), late_warm_states: 0 }
    }

    async fn read(&mut self) -> Result<Value, String> {
        loop {
            let frame = self.read_one().await?;
            // (nothing awaits between the frame's end and this: a read dropped in a select loses no frame and no count)
            if self.late_warm_states > 0 && is_late_warm_state(&frame) {
                self.late_warm_states -= 1;
                continue;
            }
            return Ok(frame);
        }
    }

    async fn read_one(&mut self) -> Result<Value, String> {
        // read_until appends what it consumes to `partial` before it can be dropped.
        let room = (FRAME_BYTES + 1).saturating_sub(self.partial.len()) as u64;
        let read = (&mut self.reader).take(room).read_until(b'\n', &mut self.partial).await;
        let line = std::mem::take(&mut self.partial);
        match read {
            Ok(0) if line.is_empty() => Err("Straydog worker ended".into()),
            Ok(_) if line.len() > FRAME_BYTES || !line.ends_with(b"\n") => Err("Straydog worker sent an invalid frame".into()),
            Ok(_) => serde_json::from_slice::<Value>(&line)
                .ok()
                .filter(Value::is_object)
                .ok_or_else(|| "invalid Straydog response".into()),
            Err(exc) => Err(exc.to_string()),
        }
    }
}

impl Process {
    /// Add the tree's running processes to [`Process::holders`].
    fn note_holders(&mut self) {
        if let Some(root) = self.child.id() {
            for pid in descendants(root) {
                if !self.holders.contains(&pid) {
                    self.holders.push(pid);
                }
            }
        }
    }

    /// End the whole tree: ask, then after `grace` force, and reap the child.
    async fn end(&mut self, grace: Duration) {
        if self.child.try_wait().ok().flatten().is_none() {
            let _ = self.tree.terminate();
            if tokio::time::timeout(grace, self.child.wait()).await.is_err() {
                let _ = self.tree.kill();
                let _ = self.child.wait().await;
            }
        }
    }
}

impl Process {
    /// Split stdin/stdout pipes into dedicated async writer (urgent JSON + 4 MiB chunked bulk
    /// interleaving) and reader (continuous JSON + chunked body reassembly) tasks.
    fn split_io(self) -> (ChildProcess, WriterHandle, mpsc::UnboundedReceiver<Incoming>) {
        let Process { child, tree, stdin, stdout, holders } = self;
        let (urgent_tx, urgent_rx) = mpsc::unbounded_channel::<UrgentWrite>();
        let (bulk_tx, bulk_rx) = mpsc::unbounded_channel::<BulkWrite>();
        let writer_task = tokio::spawn(run_stdin_writer(stdin, urgent_rx, bulk_rx));
        let (in_tx, in_rx) = mpsc::unbounded_channel::<Incoming>();
        let reader_task = tokio::spawn(run_stdout_reader(stdout, in_tx));
        (
            ChildProcess { child, tree, holders, writer_task, reader_task },
            WriterHandle { urgent: urgent_tx, bulk: bulk_tx },
            in_rx,
        )
    }

    async fn read(&mut self) -> Result<Value, String> {
        self.stdout.read().await
    }
}

struct ChildProcess {
    child: Child,
    tree: straydog_isolation::ProcessTree,
    holders: Vec<u32>,
    writer_task: tokio::task::JoinHandle<()>,
    reader_task: tokio::task::JoinHandle<()>,
}

impl ChildProcess {
    fn note_holders(&mut self) {
        if let Some(root) = self.child.id() {
            for pid in descendants(root) {
                if !self.holders.contains(&pid) {
                    self.holders.push(pid);
                }
            }
        }
    }

    async fn end(&mut self, grace: Duration) {
        self.writer_task.abort();
        self.reader_task.abort();
        if self.child.try_wait().ok().flatten().is_none() {
            let _ = self.tree.terminate();
            if tokio::time::timeout(grace, self.child.wait()).await.is_err() {
                let _ = self.tree.kill();
                let _ = self.child.wait().await;
            }
        }
    }
}

enum UrgentWrite {
    Line(Vec<u8>),
    AbortBulk { tag: String, reason: String },
}

struct BulkWrite {
    header: pyjson::Value,
    body: Vec<u8>,
    tag: Option<String>,
    done: Option<oneshot::Sender<()>>,
}

/// Cloneable handle to the worker's dedicated stdin writer task.
#[derive(Clone)]
struct WriterHandle {
    urgent: mpsc::UnboundedSender<UrgentWrite>,
    bulk: mpsc::UnboundedSender<BulkWrite>,
}

impl WriterHandle {
    fn send(&self, frame: &pyjson::Value) -> Result<(), String> {
        let line = pyjson::dumps(frame).into_bytes();
        if line.len() >= FRAME_BYTES {
            return Err("Straydog request exceeds its IPC frame limit".into());
        }
        self.send_line(line)
    }

    fn send_line(&self, mut line: Vec<u8>) -> Result<(), String> {
        line.push(b'\n');
        self.urgent
            .send(UrgentWrite::Line(line))
            .map_err(|_| "Straydog worker stdin writer closed".to_string())
    }

    /// Queue a binary body transfer that streams in 4 MiB chunks, interleaving urgent control
    /// frames (`cancel`, `chat`, etc.) between chunks, and return a receiver that fires once the
    /// final chunk (or abort) has been flushed to the pipe.
    fn send_with_body_tracked(
        &self,
        header: &pyjson::Value,
        body: Vec<u8>,
        tag: Option<String>,
    ) -> Result<oneshot::Receiver<()>, String> {
        let (tx, rx) = oneshot::channel();
        self.bulk
            .send(BulkWrite {
                header: header.clone(),
                body,
                tag,
                done: Some(tx),
            })
            .map_err(|_| "Straydog worker stdin writer closed".to_string())?;
        Ok(rx)
    }

    /// Queue a binary body transfer without waiting for completion.
    fn send_with_body(&self, header: &pyjson::Value, body: Vec<u8>, tag: Option<String>) -> Result<(), String> {
        self.bulk
            .send(BulkWrite {
                header: header.clone(),
                body,
                tag,
                done: None,
            })
            .map_err(|_| "Straydog worker stdin writer closed".to_string())
    }

    /// Cancel any queued or in-flight bulk transfer tagged with `tag`, emitting a protocol `abort`
    /// frame if at least one chunk was already written so the worker releases its assembly buffer.
    fn abort_bulk(&self, tag: &str, reason: &str) {
        let _ = self.urgent.send(UrgentWrite::AbortBulk {
            tag: tag.to_string(),
            reason: reason.to_string(),
        });
    }
}

struct ActiveBulk {
    header: pyjson::Value,
    body: Vec<u8>,
    offset: usize,
    seq: u64,
    tag: Option<String>,
    done: Option<oneshot::Sender<()>>,
}

async fn apply_urgent<W: tokio::io::AsyncWrite + Unpin>(
    stdin: &mut W,
    active_bulk: &mut VecDeque<ActiveBulk>,
    msg: UrgentWrite,
) -> Result<(), ()> {
    match msg {
        UrgentWrite::Line(line) => {
            if stdin.write_all(&line).await.is_err() || stdin.flush().await.is_err() {
                return Err(());
            }
        }
        UrgentWrite::AbortBulk { tag, reason } => {
            let mut idx = 0;
            while idx < active_bulk.len() {
                if active_bulk[idx].tag.as_deref() == Some(tag.as_str()) {
                    let removed = active_bulk.remove(idx).expect("index in bounds");
                    if removed.seq > 0 {
                        if crate::frames::write_abort_async(stdin, &removed.header, &reason).await.is_err() {
                            return Err(());
                        }
                    }
                    if let Some(tx) = removed.done {
                        let _ = tx.send(());
                    }
                } else {
                    idx += 1;
                }
            }
        }
    }
    Ok(())
}

async fn run_stdin_writer<W: tokio::io::AsyncWrite + Unpin>(
    mut stdin: W,
    mut urgent_rx: mpsc::UnboundedReceiver<UrgentWrite>,
    mut bulk_rx: mpsc::UnboundedReceiver<BulkWrite>,
) {
    let mut active_bulk: VecDeque<ActiveBulk> = VecDeque::new();
    let mut urgent_closed = false;
    let mut bulk_closed = false;
    loop {
        while let Ok(item) = bulk_rx.try_recv() {
            active_bulk.push_back(ActiveBulk {
                header: item.header,
                body: item.body,
                offset: 0,
                seq: 0,
                tag: item.tag,
                done: item.done,
            });
        }
        // Always drain all urgent JSON lines / bulk aborts before sending another 4 MiB bulk chunk.
        while let Ok(msg) = urgent_rx.try_recv() {
            if apply_urgent(&mut stdin, &mut active_bulk, msg).await.is_err() {
                return;
            }
        }
        if let Some(front) = active_bulk.front_mut() {
            let end = (front.offset + crate::frames::CHUNK_BYTES).min(front.body.len());
            let eof = end >= front.body.len();
            let total_bytes = if front.seq == 0 { Some(front.body.len() as u64) } else { None };
            let chunk = &front.body[front.offset..end];
            if crate::frames::write_chunk_with_total_async(
                &mut stdin,
                &front.header,
                front.seq,
                eof,
                chunk,
                total_bytes,
            )
            .await
            .is_err()
            {
                return;
            }
            if eof {
                if let Some(finished) = active_bulk.pop_front() {
                    if let Some(tx) = finished.done {
                        let _ = tx.send(());
                    }
                }
            } else {
                front.offset = end;
                front.seq += 1;
            }
            continue;
        }
        if urgent_closed && bulk_closed {
            return;
        }
        tokio::select! {
            biased;
            msg = urgent_rx.recv(), if !urgent_closed => match msg {
                Some(msg) => {
                    if apply_urgent(&mut stdin, &mut active_bulk, msg).await.is_err() {
                        return;
                    }
                }
                None => urgent_closed = true,
            },
            msg = bulk_rx.recv(), if !bulk_closed => match msg {
                Some(item) => active_bulk.push_back(ActiveBulk {
                    header: item.header,
                    body: item.body,
                    offset: 0,
                    seq: 0,
                    tag: item.tag,
                    done: item.done,
                }),
                None => bulk_closed = true,
            },
        }
    }
}

enum Incoming {
    Frame { header: Value, body: Option<Vec<u8>> },
    Error(String),
}

async fn run_stdout_reader(mut frames: Frames<BufReader<ChildStdout>>, tx: mpsc::UnboundedSender<Incoming>) {
    let mut assembler = crate::frames::ChunkAssembler::new();
    loop {
        let header = match frames.read().await {
            Ok(header) => header,
            Err(message) => {
                let _ = tx.send(Incoming::Error(message));
                return;
            }
        };
        let has_binary = header.get("bytes").is_some()
            || header.get("seq").is_some()
            || header.get("abort").is_some();
        if !has_binary {
            if tx.send(Incoming::Frame { header, body: None }).is_err() {
                return;
            }
            continue;
        }
        let chunk_header = match crate::frames::ChunkHeader::from_json(&header) {
            Ok(ch) => ch,
            Err(message) => {
                let _ = tx.send(Incoming::Error(message));
                return;
            }
        };
        let chunk_bytes = if chunk_header.bytes > 0 {
            match crate::frames::read_body_async(&mut frames.reader, chunk_header.bytes).await {
                Ok(data) => data,
                Err(message) => {
                    let _ = tx.send(Incoming::Error(message));
                    return;
                }
            }
        } else {
            Vec::new()
        };
        let key = header["id"].as_str().unwrap_or("").to_string();
        let reason = header.get("reason").and_then(Value::as_str).map(str::to_string);
        match assembler.push(&key, chunk_header, chunk_bytes, reason, Instant::now()) {
            Ok(Some(crate::frames::Assembled::Complete { data, .. })) => {
                let mut done_header = header;
                done_header["bytes"] = (data.len() as u64).into();
                if tx.send(Incoming::Frame { header: done_header, body: Some(data) }).is_err() {
                    return;
                }
            }
            Ok(Some(crate::frames::Assembled::Aborted { reason })) => {
                let mut aborted_header = header;
                aborted_header["bytes"] = 0u64.into();
                aborted_header["abort"] = true.into();
                if let Some(reason) = reason {
                    aborted_header["reason"] = reason.into();
                }
                if tx.send(Incoming::Frame { header: aborted_header, body: Some(Vec::new()) }).is_err() {
                    return;
                }
            }
            Ok(None) => {}
            Err(message) => {
                let _ = tx.send(Incoming::Error(message));
                return;
            }
        }
    }
}

/// Spawn a per-job delivery task that buffers up to [`UNSENT_BYTES_LIMIT`] (4 MiB) of unsent
/// events and arms [`SEND_PATIENCE`] (30 s) ONLY while unsent events are sitting in the queue
/// waiting for the client to consume them. If the client disconnects, stalls for 30 s with zero
/// consumption progress, or exceeds 4 MiB buffered, only this job is cancelled via `control`.
fn spawn_job_forwarder(
    id: String,
    client: mpsc::Sender<Value>,
    control: mpsc::UnboundedSender<Control>,
) -> mpsc::UnboundedSender<Value> {
    spawn_job_forwarder_with_patience(id, client, control, SEND_PATIENCE)
}

fn spawn_job_forwarder_with_patience(
    id: String,
    client: mpsc::Sender<Value>,
    control: mpsc::UnboundedSender<Control>,
    patience: Duration,
) -> mpsc::UnboundedSender<Value> {
    let (tx, mut rx) = mpsc::unbounded_channel::<Value>();
    tokio::spawn(async move {
        let mut queue: VecDeque<(Value, usize)> = VecDeque::new();
        let mut unsent_bytes = 0usize;
        let mut stalled_since: Option<tokio::time::Instant> = None;
        let mut closed = false;
        loop {
            if queue.is_empty() {
                stalled_since = None;
                if closed {
                    return;
                }
                match rx.recv().await {
                    Some(event) => {
                        let size = event.to_string().len();
                        if size > UNSENT_BYTES_LIMIT {
                            tracing::warn!("Straydog client event exceeded {} MiB unsent buffer cap: cancelling its generation", UNSENT_BYTES_LIMIT >> 20);
                            let _ = control.send(Control::Cancel(id));
                            return;
                        }
                        unsent_bytes += size;
                        queue.push_back((event, size));
                    }
                    None => return,
                }
            } else {
                let deadline = *stalled_since.get_or_insert_with(tokio::time::Instant::now) + patience;
                tokio::select! {
                    biased;
                    permit = client.reserve() => match permit {
                        Ok(permit) => {
                            let (event, size) = queue.pop_front().expect("queue non-empty");
                            unsent_bytes = unsent_bytes.saturating_sub(size);
                            permit.send(event);
                            // Progress made: reset stall timer (cleared when queue drains).
                            stalled_since = if queue.is_empty() { None } else { Some(tokio::time::Instant::now()) };
                        }
                        Err(_) => {
                            let _ = control.send(Control::Cancel(id));
                            return;
                        }
                    },
                    next = rx.recv(), if !closed => match next {
                        Some(event) => {
                            let size = event.to_string().len();
                            if unsent_bytes.saturating_add(size) > UNSENT_BYTES_LIMIT {
                                tracing::warn!("Straydog client buffered over {} MiB of unsent events: cancelling its generation", UNSENT_BYTES_LIMIT >> 20);
                                let _ = control.send(Control::Cancel(id));
                                return;
                            }
                            unsent_bytes += size;
                            queue.push_back((event, size));
                        }
                        None => closed = true,
                    },
                    () = tokio::time::sleep_until(deadline) => {
                        tracing::warn!("Straydog client took no events for {} s: cancelling its generation", SEND_PATIENCE.as_secs());
                        let _ = control.send(Control::Cancel(id));
                        return;
                    }
                }
            }
        }
    });
    tx
}

fn frame(entries: Vec<(&str, pyjson::Value)>) -> pyjson::Value {
    pyjson::Value::Object(entries.into_iter().map(|(key, value)| (key.to_string(), value)).collect())
}

fn new_id() -> String {
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    format!("{:x}-{:x}", std::process::id(), NEXT.fetch_add(1, Ordering::Relaxed))
}

impl Runtime {
    /// Start the worker from `command` and drive it; generations wait until it is ready.
    pub fn start(settings: &Settings, command: Command) -> Runtime {
        Runtime::start_prepared(settings, Box::new(move |_| Ok(command)))
    }

    /// [`Runtime::start`] once `prepare` has run (shown as loading) and given the command.
    pub fn start_prepared(settings: &Settings, prepare: Prepare) -> Runtime {
        Runtime::driven(settings, prepare, CANCEL_PATIENCE, refusal_of(settings), None)
    }

    /// [`Runtime::start_prepared`], a worker started again after it failed having its command made again by `relaunch`: the server's own,
    /// whose files' marks a first worker wrote after the start's command was made. A worker started again with the start's read the whole
    /// model through and hashed it again: on an RTX 4060 PC 75 s, where the starts after it took 5-7 s.
    pub fn start_served(settings: &Settings, prepare: Prepare, relaunch: Relaunch) -> Runtime {
        Runtime::driven(settings, prepare, CANCEL_PATIENCE, refusal_of(settings), Some(relaunch))
    }

    /// Tests only: [`Runtime::start`] with its worker given `patience` to end a cancelled generation.
    #[doc(hidden)]
    pub fn start_with_cancel_patience(settings: &Settings, command: Command, patience: Duration) -> Runtime {
        Runtime::driven(settings, Box::new(move |_| Ok(command)), patience, refusal_of(settings), None)
    }

    /// Tests only: [`Runtime::start`] with `refusal` in place of the search for why the OS refused the worker.
    #[doc(hidden)]
    pub fn start_with_refusal(settings: &Settings, command: Command, refusal: Refusal) -> Runtime {
        Runtime::driven(settings, Box::new(move |_| Ok(command)), CANCEL_PATIENCE, refusal, None)
    }

    fn driven(settings: &Settings, prepare: Prepare, cancel_patience: Duration, refusal: Refusal, relaunch: Option<Relaunch>) -> Runtime {
        let shared = Arc::new(Shared {
            phase: Mutex::new(Phase::Idle),
            failure: watch::Sender::new(None),
            jobs: AtomicUsize::new(0),
            cancelled: Mutex::new(HashSet::new()),
            stderr_tail: Mutex::new(Vec::new()),
            activity: Mutex::new(Activity::default()),
            overview: Mutex::new(Overview::default()),
        });
        let (queue, jobs) = mpsc::unbounded_channel();
        let (control, controls) = mpsc::unbounded_channel();
        let driver = Driver {
            shared: shared.clone(),
            control_tx: control.clone(),
            timeout: Duration::from_secs_f64(settings.startup_timeout),
            expected: (settings.ctx_size as u64, settings.bundle),
            trees: (settings.model.clone(), settings.data_dir.clone()),
            verbose: settings.verbose,
            warm_directory: Some(settings.data_dir.join("warm")),
            cancel_patience,
            refusal,
            prefix: Cache::new(settings),
            keeper: Keeper::new(settings),
            kept: Default::default(),
            saves: Mutex::new(Vec::new()),
            restarts: Mutex::new(Vec::new()),
            fallback: Mutex::new(false),
            fallback_marker: settings.data_dir.join("gpu-fault"),
            relaunch,
        };
        driver.read_fallback();
        if unlocked_from_start() && !*driver.fallback.lock().unwrap() {
            tracing::info!("Straydog starts its worker without page-locked banks or the gather ahead (the Windows default: a GPU's work faulted \
                            with them; STRAYDOG_START_LOCKS=on starts them)");
        }
        let driver = tokio::spawn(driver.run(prepare, jobs, controls));
        Runtime { shared, queue, control, driver: Mutex::new(Some(driver)) }
    }

    /// The engine as the dashboard shows it: its state (with the ready frame, the latest GPU
    /// telemetry and the load time), the queue and the generations.
    pub fn snapshot(&self) -> Value {
        let mut snapshot = match &*self.shared.phase.lock().unwrap() {
            Phase::Idle => json!({"state": "loading", "progress": {}}),
            Phase::Loading(progress) => json!({"state": "loading", "progress": progress}),
            Phase::Ready(ready) => json!({"state": "ready", "ready": ready}),
            Phase::Failed(message) => json!({"state": "failed", "error": message}),
        };
        let activity = self.shared.activity.lock().unwrap();
        let running = activity.live.len();
        snapshot["active"] = running.into();
        snapshot["queued"] = self.shared.jobs.load(Ordering::SeqCst).saturating_sub(running).into();
        snapshot["activity"] = activity.snapshot();
        let overview = self.shared.overview.lock().unwrap();
        snapshot["memory"] = overview.latest["memory"].clone();
        snapshot["overview"] = overview.version.into();
        snapshot
    }

    /// What the worker said last of how the model is built and where its experts are, and its version, which [`Runtime::snapshot`] gives.
    pub fn overview(&self) -> Value {
        let overview = self.shared.overview.lock().unwrap();
        json!({"version": overview.version, "structure": overview.latest["structure"], "layers": overview.latest["layers"],
               "experts": overview.latest["experts"]})
    }

    /// The running generation as [`Runtime::snapshot`] shows it, or null.
    pub fn live(&self) -> Value {
        self.shared.activity.lock().unwrap().snapshot_live()
    }

    /// Recent completed prefills `(seq, session_id, prefill_tokens_per_second)` captured at first-token
    /// arrival, plus the latest sequence number.
    pub fn completed_prefills(&self) -> (u64, Vec<(u64, String, f64)>) {
        let activity = self.shared.activity.lock().unwrap();
        (activity.prefill_seq, activity.completed_prefills.iter().cloned().collect())
    }

    /// The failure, once the worker has failed to start or later failed: the runtime serves
    /// nothing more (the server then ends).
    pub fn failed(&self) -> impl std::future::Future<Output = String> + Send + 'static {
        let mut failure = self.shared.failure.subscribe();
        async move {
            let message = failure.wait_for(Option::is_some).await.map(|message| message.clone().unwrap_or_default());
            match message {
                Ok(message) => message,
                Err(_) => std::future::pending().await,
            }
        }
    }

    /// Finish the queued generations, stop the worker and wait until it has exited and the
    /// GPU driver has let go of its memory.
    pub async fn close(self) {
        let Runtime { queue, driver, .. } = self;
        drop(queue);
        let driver = driver.lock().unwrap().take();
        if let Some(driver) = driver {
            let _ = driver.await;
        }
    }
}

struct Driver {
    shared: Arc<Shared>,
    control_tx: mpsc::UnboundedSender<Control>,
    timeout: Duration,
    expected: (u64, straydog_engine::bundle::Id),
    /// The model's directory and the data directory its trees are in: where the marks of the files a worker read through and checked are kept.
    trees: (PathBuf, PathBuf),
    verbose: bool,
    /// Where the expert store's contents are kept between runs (`<data-dir>/warm`), if anywhere.
    warm_directory: Option<PathBuf>,
    /// [`CANCEL_PATIENCE`].
    cancel_patience: Duration,
    /// Why the OS refused a worker that failed to start with "access denied".
    refusal: Refusal,
    /// What the run keeps of its system block's state, for the next start (Windows).
    prefix: Cache,
    /// What the run keeps of the conversation's state, for the next start, when the person asked for it (Windows).
    keeper: Keeper,
    /// The conversations earlier runs kept, by slot, with when each was last written or taken: which file a stop writes ([`crate::conversation::slot_for`]).
    kept: std::sync::Mutex<Vec<crate::conversation::Kept>>,
    /// The saves under way, each on a thread of its own: the server waits for them before it ends.
    saves: Mutex<Vec<tokio::task::JoinHandle<()>>>,
    /// When the worker was started again after it failed ([`RESTARTS`] within [`RESTART_WINDOW`] at the most).
    restarts: Mutex<Vec<Instant>>,
    /// Whether the worker starts with [`FALLBACK_VARIABLES`] after a GPU fault ([`fault_fallback_on`]), and the file that says so to the next
    /// start of this version (`<data-dir>/gpu-fault`).
    fallback: Mutex<bool>,
    fallback_marker: PathBuf,
    /// The command made again for a worker started again ([`Runtime::start_served`]); none: the start's command.
    relaunch: Option<Relaunch>,
}

/// What a worker is started with after its GPU work faulted, where [`fault_fallback_on`]: no page-locked banks (no host tier, no layer the
/// GPU reads in place or stages from) and no gather ahead's mirror. An RTX 4060 PC's request after each start's first faulted with an illegal
/// memory access, six starts in a row, each the first request after the banks' locking had begun, and every request before it served; past
/// the GPU's view of host memory the page locks fault the GPU's work (banks::visible_lock_cap). The locks' room was made larger for it, and
/// were that not the cause, this keeps a second fault from coming of the same thing: one request fails, not every other one.
const FALLBACK_VARIABLES: [(&str, &str); 2] = [("STRAYDOG_LOCK_BUDGET", "0"), ("STRAYDOG_PREGATHER", "0")];

/// Whether a worker's GPU fault starts the next one with [`FALLBACK_VARIABLES`]: on Windows (STRAYDOG_FAULT_FALLBACK=1 elsewhere, for a test).
/// Not on Linux by default, where two GPUs' decode depends on the locked layers (a layer not locked has no route staged to the GPU), and no
/// fault has come of them.
fn fault_fallback_on() -> bool {
    cfg!(windows) || std::env::var("STRAYDOG_FAULT_FALLBACK").is_ok_and(|value| value == "1")
}

/// Whether the workers start as a GPU fault starts them ([`FALLBACK_VARIABLES`]) from the first: the Windows default; STRAYDOG_START_LOCKS=on
/// starts them with page-locked banks and the gather ahead (Linux's default), =off without them anywhere. A switch of the pair the server's
/// own environment sets is kept as it is. The larger room for the locks did not stop the RTX 4060 PC's faults: its next version faulted the
/// same way with 5.97 GiB page-locked of 23.56 GiB reservable. Each of its seven faults, under two versions, was a worker's second request
/// (a short one going on from the first) after the first's banks were being locked, its host tier copied or its pages read back behind it,
/// in the prompt's read of the streamed experts; every worker started without them served the requests that came after.
fn unlocked_from_start() -> bool {
    match std::env::var("STRAYDOG_START_LOCKS").as_deref() {
        Ok("on") => false,
        Ok("off") => true,
        _ => cfg!(windows),
    }
}

/// The variables a worker starts with: [`FALLBACK_VARIABLES`] after a GPU fault, those of them the server's environment leaves unset where
/// [`unlocked_from_start`], none otherwise.
fn start_variables(faulted: bool, unlocked: bool, set: impl Fn(&str) -> bool) -> Vec<(&'static str, &'static str)> {
    FALLBACK_VARIABLES.iter().copied().filter(|(name, _)| faulted || (unlocked && !set(name))).collect()
}

/// Whether a worker's failure is its GPU work's fault, as the message names it (the GPU layer's errors end in "(file:line, code N)"): an
/// illegal or misaligned address, an address space or instruction that is not the kernel's, or a launch that failed. Such an error stays
/// with the GPU's context: what found it was the next wait, not the work that made it.
fn gpu_fault(message: &str) -> bool {
    ["code 700)", "code 715)", "code 716)", "code 717)", "code 719)"].iter().any(|code| message.contains(code))
        || message.contains("illegal memory access")
}

/// This build, as a fault's marker names it: a marker another version wrote is not this one's to follow.
fn build_name() -> String {
    format!("{} ({})", env!("CARGO_PKG_VERSION"), env!("STRAYDOG_COMMIT"))
}

/// How long the first request after a start waits for the system block's state still being read (the file decrypted and opened): the
/// state saves reading the block again (on an RTX 4060 PC 6,096 tokens took 41-89 s; restored, 8.1 s with its read), and a read that takes
/// longer than this is no longer one that pays.
const PREFIX_WAIT: Duration = Duration::from_secs(20);

/// A worker that failed (an error it called fatal, its exit, a cancelled generation it did not end) is started again, the request it
/// failed for told so and those queued served by the new one, up to this many times within [`RESTART_WINDOW`]; one more failure ends
/// the runtime as before. A GPU's memory or context that the failure left unusable is the old process's: the new one starts clean. On an
/// RTX 5070 Ti PC at --vram 5.5 the first 99K prompt after a start failed out of memory and the server stopped until it was restarted by
/// hand, where the same prompt read in the next process.
const RESTARTS: usize = 3;
const RESTART_WINDOW: Duration = Duration::from_secs(600);

/// How serving ended: the runtime closed (whether the warm-up state changed since it was last saved), or the worker failed (why, and
/// the worker ended).
enum Served {
    Closed(bool),
    Failed(String),
}

/// The name of the file that keeps a bundle's warm-up state, in the data directory's `warm`. The key hashes the bundle's pinned shards. A bundle read on
/// demand keeps the expert stores' state, `<quantization>-<key>.json`; a partially resident one (Qwen3.8's) keeps its route counts
/// ([`straydog_engine::routes`]), `<model>-<provider>-<quantization>-<key>.json` with a key of its own. The two kinds never share a name, nor a prefix a
/// search for an earlier version's file takes: Unsloth's UD-IQ1_M is the quantization of both models.
fn warm_file(id: straydog_engine::bundle::Id, shards: &[String]) -> String {
    use sha2::Digest;
    let mut key = sha2::Sha256::new();
    key.update(if id.is_on_demand() { &b"straydog warm-up state 2\n"[..] } else { &b"straydog route counts 1\n"[..] });
    for shard in shards {
        key.update(shard.as_bytes());
    }
    let key: String = key.finalize().iter().take(12).map(|byte| format!("{byte:02x}")).collect();
    if id.is_on_demand() {
        return format!("{}-{key}.json", id.quant);
    }
    let name = |label: &str| -> String {
        label.chars().map(|letter| if letter.is_ascii_alphanumeric() || matches!(letter, '.' | '-' | '_') { letter } else { '_' }).collect()
    };
    format!("{}-{}-{}-{key}.json", name(id.model), name(id.provider), name(id.quant))
}

/// How often a changed warm-up state is saved while the server runs.
const WARM_SAVE: Duration = Duration::from_secs(120);
/// The largest warm-up state read back.
const WARM_BYTES: u64 = 8 << 20;

impl Driver {
    fn set(&self, phase: Phase) {
        *self.shared.phase.lock().unwrap() = phase;
    }

    fn fail(&self, message: String) {
        tracing::error!("{message}");
        self.set(Phase::Failed(message.clone()));
        self.shared.failure.send_replace(Some(message));
    }

    async fn run(self, prepare: Prepare, mut jobs: mpsc::UnboundedReceiver<Job>,
                 mut controls: mpsc::UnboundedReceiver<Control>) {
        let mut command = self.prepare(prepare).await;
        let mut launched = match &command {
            Ok(command) => self.launch(command.clone()).await,
            Err(message) => Err((format!("Straydog failed to start ({message}); see the server log and restart the server"),
                                 Vec::new())),
        };
        // (a start that ran past --startup-timeout is made once more: on 2026-11-30 a start hung 165 s in its GPU warm-up and failed, and the
        // server stayed down until it was started again by hand, where the next start of the same build was ready in 27 s)
        let mut timed_out_once = false;
        let mut pending_jobs = crate::scheduler::PendingQueue::<Job>::new();
        let holders = loop {
            let process = match launched {
                Ok(process) => process,
                Err((message, holders)) if message.contains(STARTUP_TIMEOUT) && !timed_out_once && !jobs.is_closed() => {
                    timed_out_once = true;
                    tracing::warn!("{message}; Straydog starts its worker once more");
                    self.set(Phase::Loading(json!({"stage": "restarting"})));
                    released(&holders).await;
                    launched = match &command {
                        Ok(command) => self.launch(command.clone()).await,
                        Err(_) => unreachable!("a worker was launched, so its command was prepared"),
                    };
                    continue;
                }
                Err((message, holders)) => {
                    self.fail(message);
                    break holders;
                }
            };
            let (mut child, writer, mut incoming) = process.split_io();
            let warming = self.restore_warm_state(&writer);
            let restoring = self.ready_frame().and_then(|ready| self.prefix.restore(&ready));
            self.tell_kept_tokens(&writer).await;
            match self.serve(&mut child, &writer, &mut incoming, &mut jobs, &mut pending_jobs, &mut controls, warming, restoring).await {
                Served::Closed(_changed) => {
                    child.note_holders();
                    let shutdown = frame(vec![("id", pyjson::Value::Str("shutdown".into())),
                                              ("command", pyjson::Value::Str("shutdown".into()))]);
                    let _ = writer.send(&shutdown);
                    drop(writer);
                    if tokio::time::timeout(Duration::from_secs(10), child.child.wait()).await.is_err() {
                        child.end(Duration::from_secs(5)).await;
                    } else {
                        child.writer_task.abort();
                        child.reader_task.abort();
                    }
                    break child.holders;
                }
                Served::Failed(message) => {
                    // (the server is stopping, its queue closed, and the worker ended with it: a service's stop signals every process of the
                    // service, the worker too, and one started again here was loaded only to be ended, while the stop waited for it)
                    if jobs.is_closed() {
                        tracing::info!("{message}; the server is stopping, so its worker is not started again");
                        break child.holders;
                    }
                    if !self.restart_allowed() {
                        // (the reason goes to the server's last line; other clients see that it failed, nothing of why)
                        let message = format!("{message}; restart the server");
                        let public = message.split_once(": ").map_or(message.clone(), |(head, _)| format!("{head}; restart the server"));
                        tracing::error!("{message}");
                        self.set(Phase::Failed(public));
                        self.shared.failure.send_replace(Some(message));
                        break child.holders;
                    }
                    self.restarts.lock().unwrap().push(Instant::now());
                    tracing::warn!("{message}; Straydog starts its worker again ({} of {RESTARTS} within {} minutes)",
                                   self.restarts.lock().unwrap().len(), RESTART_WINDOW.as_secs() / 60);
                    self.fall_back_after(&message);
                    // (clients see it loading from now; the old worker's processes gone first, and with them what they held of the GPUs)
                    self.set(Phase::Loading(json!({"stage": "restarting"})));
                    released(&child.holders).await;
                    if let (Some(relaunch), Ok(_)) = (&self.relaunch, &command) {
                        match relaunch() {
                            Ok(fresh) => command = Ok(fresh),
                            Err(message) => tracing::warn!("Straydog starts its worker again with the start's command ({message})"),
                        }
                    }
                    launched = match &command {
                        Ok(command) => self.launch(command.clone()).await,
                        Err(_) => unreachable!("a worker ran, so its command was prepared"),
                    };
                }
            }
        };
        // (a state being sealed is written whole, or not at all: the end waits for it)
        let saves = std::mem::take(&mut *self.saves.lock().unwrap());
        for save in saves {
            let _ = save.await;
        }
        // The worker is gone: every queued generation fails instead of waiting forever.
        for job in pending_jobs.drain_all() {
            let _ = job.events.send(json!({"event": "error", "message": self.failure(), "fatal": true})).await;
            self.shared.jobs.fetch_sub(1, Ordering::SeqCst);
        }
        jobs.close();
        while let Some(job) = jobs.recv().await {
            let _ = job.events.send(json!({"event": "error", "message": self.failure(), "fatal": true})).await;
            self.shared.jobs.fetch_sub(1, Ordering::SeqCst);
        }
        released(&holders).await;
    }

    /// Whether a worker that failed may be started again: fewer than [`RESTARTS`] restarts within the last [`RESTART_WINDOW`].
    /// A worker's GPU work faulted ([`gpu_fault`]): where [`fault_fallback_on`], the workers of this run start with [`FALLBACK_VARIABLES`] from
    /// now, and so do those of the next starts of this version (the marker is written once, at the first fault).
    fn fall_back_after(&self, message: &str) {
        if !fault_fallback_on() || !gpu_fault(message) {
            return;
        }
        let mut fallback = self.fallback.lock().unwrap();
        if *fallback {
            return;
        }
        *fallback = true;
        let written = std::fs::create_dir_all(self.fallback_marker.parent().unwrap_or(Path::new(".")))
            .and_then(|()| std::fs::write(&self.fallback_marker, format!("{}\n{}\n", build_name(), message.chars().take(1000).collect::<String>())));
        let kept = match written {
            Ok(()) => "; so do this version's next starts".to_string(),
            Err(exc) => format!("; the next starts do not know it ({exc})"),
        };
        tracing::warn!("Straydog starts its worker without page-locked banks or the gather ahead from now, after its GPU work faulted{kept}");
    }

    /// At the start: a fault an earlier run of this version had ([`Driver::fall_back_after`]) starts the workers with [`FALLBACK_VARIABLES`];
    /// another version's marker is removed, and this one starts as it would.
    fn read_fallback(&self) {
        if !fault_fallback_on() {
            return;
        }
        let Ok(marker) = std::fs::read_to_string(&self.fallback_marker) else { return };
        let mut lines = marker.lines();
        if lines.next() == Some(build_name().as_str()) {
            *self.fallback.lock().unwrap() = true;
            tracing::warn!("Straydog starts its worker without page-locked banks or the gather ahead: an earlier run of this version faulted on the GPU ({})",
                           lines.next().unwrap_or("").chars().take(300).collect::<String>());
        } else {
            let _ = std::fs::remove_file(&self.fallback_marker);
        }
    }

    fn restart_allowed(&self) -> bool {
        let mut restarts = self.restarts.lock().unwrap();
        restarts.retain(|at| at.elapsed() < RESTART_WINDOW);
        restarts.len() < RESTARTS
    }

    /// What a request the worker failed for is told comes next.
    fn after_failure(&self) -> &'static str {
        if self.restart_allowed() { "; Straydog is starting its worker again" } else { "; restart the server" }
    }

    fn failure(&self) -> String {
        match &*self.shared.phase.lock().unwrap() {
            Phase::Failed(message) => message.clone(),
            _ => "Straydog runtime is closed".into(),
        }
    }

    /// Serve generations until the runtime closes or the worker fails, using dedicated async
    /// stdin-writer and stdout-reader tasks with correlated `active_jobs` / `control_waiters`,
    /// per-job unsent-only `SEND_PATIENCE` (30 s / 4 MiB), and progress heartbeat (60 s warn /
    /// 300 s hang).
    #[allow(clippy::too_many_arguments)]
    async fn serve(
        &self,
        child: &mut ChildProcess,
        writer: &WriterHandle,
        incoming: &mut mpsc::UnboundedReceiver<Incoming>,
        jobs: &mut mpsc::UnboundedReceiver<Job>,
        pending_jobs: &mut crate::scheduler::PendingQueue<Job>,
        controls: &mut mpsc::UnboundedReceiver<Control>,
        warming: bool,
        mut restoring: Option<tokio::task::JoinHandle<Option<Restored>>>,
    ) -> Served {
        struct ActiveJob {
            body: pyjson::Value,
            prefix: Option<crate::scheduler::PrefixKey>,
            delivery: mpsc::UnboundedSender<Value>,
            forwarding: bool,
            cancel_deadline: Option<Instant>,
        }

        const WARM_SAVE_MAX_DEFER: Duration = Duration::from_secs(15 * 60);

        let max_parallel = self
            .ready_frame()
            .and_then(|r| r["parallel"].as_u64())
            .map_or(1, |n| (n as usize).max(1));
        let mut effective_parallel = self
            .ready_frame()
            .and_then(|r| r["effective_parallel"].as_u64())
            .map_or(max_parallel, |n| (n as usize).clamp(1, max_parallel));

        let mut changed = warming;
        let mut warm_dirty_since: Option<Instant> = if warming { Some(Instant::now()) } else { None };
        let mut warm_save_in_flight = false;
        let (warm_saved_tx, mut warm_saved_rx) = mpsc::unbounded_channel::<bool>();
        let mut prefix_sending: Option<oneshot::Receiver<()>> = None;
        let mut closing = false;
        let mut active_jobs: HashMap<String, ActiveJob> = HashMap::new();
        let mut recent_prefixes: VecDeque<crate::scheduler::PrefixKey> = VecDeque::new();
        let mut control_waiters: HashMap<String, oneshot::Sender<(Value, Option<Vec<u8>>)>> = HashMap::new();
        let mut control_seq = 0u64;
        let mut save = tokio::time::interval(WARM_SAVE);
        save.tick().await;
        let mut tick = tokio::time::interval(Duration::from_secs(1));
        tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
        let mut last_progress = Instant::now();
        let mut last_warned: Option<Instant> = None;

        let fail_worker = |active_jobs: &mut HashMap<String, ActiveJob>, message: String| -> String {
            let told = format!("{message}{}", self.after_failure());
            for (_, job) in active_jobs.drain() {
                if job.forwarding {
                    let _ = job.delivery.send(json!({"event": "error", "message": told, "fatal": true}));
                }
                self.shared.jobs.fetch_sub(1, Ordering::SeqCst);
            }
            self.shared.activity.lock().unwrap().live.clear();
            message
        };

        loop {
            // Dispatch ready jobs up to `max_parallel` using Prefix-aware FIFO (max 3 overtakes).
            // Never dispatch a `chat` ahead of an in-flight startup `prefix` state transfer (P0-1)
            // so the first request always hits the restored prefix checkpoint; pending jobs remain
            // in `pending_jobs` and stay immediately cancellable while `prefix` streams.
            while active_jobs.len() < effective_parallel && prefix_sending.is_none() && !pending_jobs.is_empty() {
                if let Some(pending) = restoring.take() {
                    match tokio::time::timeout(PREFIX_WAIT, pending).await {
                        Ok(Ok(Some(restored))) => {
                            prefix_sending = self.hand_prefix(writer, restored);
                            if prefix_sending.is_some() {
                                break;
                            }
                        }
                        Ok(_) => {}
                        Err(_) => tracing::info!(
                            "Straydog prefix: not handed to the first request (still being read after {} s)",
                            PREFIX_WAIT.as_secs()
                        ),
                    }
                }
                let warm: Vec<crate::scheduler::PrefixKey> = active_jobs
                    .values()
                    .filter_map(|j| j.prefix.clone())
                    .chain(recent_prefixes.iter().cloned())
                    .collect();
                let Some((job_id, prefix, job)) =
                    pending_jobs.pop_next_with(&warm, |j| crate::scheduler::PrefixKey::from_body(&j.body))
                else {
                    break;
                };
                if self.shared.cancelled.lock().unwrap().remove(&job_id) {
                    self.shared.jobs.fetch_sub(1, Ordering::SeqCst);
                    continue;
                }
                let chat = pyjson::dumps(&frame(vec![
                    ("id", pyjson::Value::Str(job.id.clone())),
                    ("command", pyjson::Value::Str("chat".into())),
                    ("body", job.body.clone()),
                ]))
                .into_bytes();
                if chat.len() >= FRAME_BYTES {
                    let message = format!(
                        "Straydog request too large for its worker ({} MiB; at most {} MiB)",
                        chat.len() >> 20,
                        FRAME_BYTES >> 20
                    );
                    let _ = job.events.send(json!({"event": "error", "message": message, "fatal": false})).await;
                    self.shared.jobs.fetch_sub(1, Ordering::SeqCst);
                    continue;
                }
                if let Err(message) = writer.send_line(chat) {
                    let _ = job
                        .events
                        .send(json!({"event": "error", "message": format!("{message}{}", self.after_failure()), "fatal": true}))
                        .await;
                    self.shared.jobs.fetch_sub(1, Ordering::SeqCst);
                    let msg = fail_worker(&mut active_jobs, message);
                    child.end(Duration::from_secs(5)).await;
                    return Served::Failed(msg);
                }
                if active_jobs.is_empty() {
                    last_progress = Instant::now();
                    last_warned = None;
                }
                changed = true;
                warm_dirty_since.get_or_insert_with(Instant::now);
                self.shared.activity.lock().unwrap().live.push(Live {
                    id: job.id.clone(),
                    started: Instant::now(),
                    prefill: (0, 0),
                    prefill_cached: None,
                    tokens: 0,
                    first_token: None,
                });
                let delivery = spawn_job_forwarder(job.id.clone(), job.events, self.control_tx.clone());
                active_jobs.insert(
                    job.id,
                    ActiveJob {
                        body: job.body,
                        prefix,
                        delivery,
                        forwarding: true,
                        cancel_deadline: None,
                    },
                );
            }

            if closing && active_jobs.is_empty() && pending_jobs.is_empty() {
                // Drain in-flight control waiters (e.g. `prefix-state-*`, periodic `warm-state-*`)
                // with a bounded timeout before closing so saved prefix/warm states are never dropped (P1-1).
                let drain_deadline = tokio::time::Instant::now() + Duration::from_secs(30);
                while !control_waiters.is_empty() {
                    let remaining = drain_deadline.saturating_duration_since(tokio::time::Instant::now());
                    if remaining.is_zero() {
                        break;
                    }
                    match tokio::time::timeout(remaining, incoming.recv()).await {
                        Ok(Some(Incoming::Frame { header, body })) => {
                            let id = header["id"].as_str().unwrap_or("");
                            if let Some(waiter) = control_waiters.remove(id) {
                                let _ = waiter.send((header, body));
                            }
                        }
                        _ => break,
                    }
                }
                while let Ok(saved) = warm_saved_rx.try_recv() {
                    if saved {
                        changed = false;
                    }
                }
                if changed {
                    self.save_warm_state_pipe(writer, incoming, &mut control_waiters, &mut control_seq).await;
                }
                self.keep_conversation_pipe(writer, incoming, &mut control_waiters, &mut control_seq).await;
                return Served::Closed(changed);
            }

            // Compute earliest active cancel deadline so `start_with_cancel_patience` fires promptly.
            let next_cancel = active_jobs
                .values()
                .filter_map(|j| j.cancel_deadline)
                .min()
                .map(|deadline| tokio::time::Instant::from_std(deadline));

            tokio::select! {
                biased;
                Some(control) = controls.recv() => {
                    match control {
                        Control::Interrupt(id) => {
                            if active_jobs.contains_key(&id) {
                                let cancel_frame = frame(vec![
                                    ("id", pyjson::Value::Str(id)),
                                    ("command", pyjson::Value::Str("cancel".into())),
                                ]);
                                if let Err(message) = writer.send(&cancel_frame) {
                                    let msg = fail_worker(&mut active_jobs, message);
                                    child.end(Duration::from_secs(5)).await;
                                    return Served::Failed(msg);
                                }
                            }
                        }
                        Control::Cancel(id) => {
                            // Abort any queued or in-flight bulk transfer for this job immediately (P1-5).
                            writer.abort_bulk(&id, "cancelled");
                            if let Some(active) = active_jobs.get_mut(&id) {
                                if active.forwarding {
                                    active.forwarding = false;
                                    let cancel_frame = frame(vec![
                                        ("id", pyjson::Value::Str(id)),
                                        ("command", pyjson::Value::Str("cancel".into())),
                                    ]);
                                    if let Err(message) = writer.send(&cancel_frame) {
                                        let msg = fail_worker(&mut active_jobs, message);
                                        child.end(Duration::from_secs(5)).await;
                                        return Served::Failed(msg);
                                    }
                                }
                                active.cancel_deadline.get_or_insert(Instant::now() + self.cancel_patience);
                            } else if pending_jobs.remove(&id).is_some() {
                                // Waiting job cancelled immediately (< 100 ms) without touching worker.
                                self.shared.jobs.fetch_sub(1, Ordering::SeqCst);
                            } else if self.shared.jobs.load(Ordering::SeqCst) > active_jobs.len() + pending_jobs.len() {
                                // Only record pre-cancellation if there are jobs still in flight inside `jobs` channel.
                                self.shared.cancelled.lock().unwrap().insert(id);
                            }
                        }
                    }
                }
                _ = async { let _ = prefix_sending.as_mut().unwrap().await; }, if prefix_sending.is_some() => {
                    prefix_sending = None;
                }
                Some(saved) = warm_saved_rx.recv() => {
                    warm_save_in_flight = false;
                    if saved {
                        changed = false;
                        warm_dirty_since = None;
                    }
                }
                msg = incoming.recv() => {
                    let Some(msg) = msg else {
                        let status = match child.child.try_wait() {
                            Ok(Some(status)) => {
                                tokio::time::sleep(Duration::from_millis(200)).await;
                                format!("Straydog's worker exited ({}){}", exit_status(&status), worker_said(&self.shared.stderr_tail.lock().unwrap()))
                            }
                            _ => "Straydog worker ended".to_string(),
                        };
                        let msg = fail_worker(&mut active_jobs, status);
                        child.end(Duration::from_secs(5)).await;
                        return Served::Failed(msg);
                    };
                    match msg {
                        Incoming::Error(message) => {
                            let died = match child.child.try_wait() {
                                Ok(Some(status)) => {
                                    tokio::time::sleep(Duration::from_millis(200)).await;
                                    format!(" (the worker exited: {}{})", exit_status(&status), worker_said(&self.shared.stderr_tail.lock().unwrap()))
                                }
                                _ => String::new(),
                            };
                            let msg = fail_worker(&mut active_jobs, format!("{message}{died}"));
                            child.end(Duration::from_secs(5)).await;
                            return Served::Failed(msg);
                        }
                        Incoming::Frame { mut header, body } => {
                            let kind = header["event"].as_str().unwrap_or("").to_string();
                            if kind == "heartbeat" {
                                last_progress = Instant::now();
                                last_warned = None;
                                if let Some(eff) = header.get("effective_parallel").and_then(Value::as_u64) {
                                    effective_parallel = (eff as usize).clamp(1, max_parallel);
                                    if let Phase::Ready(ready) = &mut *self.shared.phase.lock().unwrap() {
                                        ready["effective_parallel"] = (effective_parallel as u64).into();
                                    }
                                }
                                if let Some(pressure) = header.get("pressure").and_then(Value::as_str) {
                                    if let Phase::Ready(ready) = &mut *self.shared.phase.lock().unwrap() {
                                        ready["pressure"] = pressure.into();
                                    }
                                }
                                continue;
                            }
                            let id = header["id"].as_str().unwrap_or("").to_string();
                            if let Some(waiter) = control_waiters.remove(&id) {
                                let _ = waiter.send((header, body));
                                continue;
                            }
                            if is_late_warm_state(&header)
                                || id.starts_with("warm-state-")
                                || id.starts_with("prefix-state-")
                                || id.starts_with("kept-state-")
                            {
                                continue;
                            }
                            if !active_jobs.contains_key(&id) {
                                if kind == "error" && header["fatal"] == true {
                                    let why: String = header["message"]
                                        .as_str()
                                        .unwrap_or("Straydog model thread failed")
                                        .chars()
                                        .take(500)
                                        .flat_map(char::escape_debug)
                                        .collect();
                                    let msg = fail_worker(
                                        &mut active_jobs,
                                        format!("Straydog reported a fatal inference error: {why}"),
                                    );
                                    child.end(Duration::from_secs(5)).await;
                                    return Served::Failed(msg);
                                }
                                let msg = fail_worker(&mut active_jobs, "Straydog generation request id mismatch".into());
                                child.end(Duration::from_secs(5)).await;
                                return Served::Failed(msg);
                            }
                            last_progress = Instant::now();
                            last_warned = None;
                            if let Some(gpu) = header.get("gpu").filter(|gpu| gpu.is_object()) {
                                if let Phase::Ready(ready) = &mut *self.shared.phase.lock().unwrap() {
                                    ready["gpu"] = gpu.clone();
                                }
                            }
                            if let Some(eff) = header.get("effective_parallel").and_then(Value::as_u64) {
                                effective_parallel = (eff as usize).clamp(1, max_parallel);
                                if let Phase::Ready(ready) = &mut *self.shared.phase.lock().unwrap() {
                                    ready["effective_parallel"] = (effective_parallel as u64).into();
                                }
                            }
                            if let Some(pressure) = header.get("pressure").and_then(Value::as_str) {
                                if let Phase::Ready(ready) = &mut *self.shared.phase.lock().unwrap() {
                                    ready["pressure"] = pressure.into();
                                }
                            }
                            if header.get("overview").is_some() {
                                self.shared.overview.lock().unwrap().take(&mut header, false);
                            }
                            if kind == "conversation_wanted" {
                                let slot = header["slot"].as_u64().unwrap_or(0) as usize;
                                self.spawn_hand_conversation(writer.clone(), slot, id);
                                continue;
                            }
                            let body_ref = &active_jobs[&id].body;
                            if kind == "done" {
                                tracing::info!("{}", request_summary(&header, client_request_id(body_ref)));
                                self.prefix.note_done(&header);
                            }
                            self.observe(&id, &kind, &header);
                            let fatal = kind == "error" && header["fatal"] == true;
                            let finish_cancelled = kind == "done" && header["finish_reason"].as_str() == Some("cancelled");
                            let why: String = header["message"]
                                .as_str()
                                .unwrap_or("no message")
                                .chars()
                                .take(500)
                                .flat_map(char::escape_debug)
                                .collect();
                            if fatal {
                                let told = format!("{}{}", header["message"].as_str().unwrap_or("Straydog failed"), self.after_failure());
                                header["message"] = told.into();
                            }
                            if kind == "error" {
                                let message: String = header["message"].as_str().unwrap_or("no message").chars().take(500).collect();
                                match client_request_id(body_ref) {
                                    Some(req_id) => tracing::warn!("Straydog request failed: id {req_id}, {message:?}"),
                                    None => tracing::warn!("Straydog request failed: {message:?}"),
                                }
                            }
                            let terminal = kind == "done" || kind == "error";
                            if let Some(active) = active_jobs.get(&id) {
                                if active.forwarding {
                                    let _ = active.delivery.send(header);
                                }
                            }
                            if terminal {
                                if let Some(done_job) = active_jobs.remove(&id) {
                                    if kind == "done"
                                        && !finish_cancelled
                                        && (max_parallel > 1 || !pending_jobs.is_empty())
                                    {
                                        let key = done_job
                                            .prefix
                                            .unwrap_or_else(|| crate::scheduler::PrefixKey::from_body(&done_job.body));
                                        recent_prefixes.push_front(key);
                                        recent_prefixes.truncate(4);
                                    }
                                }
                                self.shared.jobs.fetch_sub(1, Ordering::SeqCst);
                                self.shared.activity.lock().unwrap().live.retain(|live| live.id != id);
                                if fatal {
                                    let msg = fail_worker(
                                        &mut active_jobs,
                                        format!("Straydog reported a fatal inference error: {why}"),
                                    );
                                    child.end(Duration::from_secs(5)).await;
                                    return Served::Failed(msg);
                                }
                                if kind == "done" {
                                    if let Some(due) = self.ready_frame().and_then(|ready| self.prefix.due(&ready)) {
                                        control_seq += 1;
                                        let req_id = format!("prefix-state-{control_seq}");
                                        let request = frame(vec![
                                            ("id", pyjson::Value::Str(req_id.clone())),
                                            ("command", pyjson::Value::Str("prefix_state".into())),
                                            ("digest", pyjson::Value::Str(due.digest.clone())),
                                        ]);
                                        if writer.send(&request).is_ok() {
                                            let (tx, rx) = oneshot::channel();
                                            control_waiters.insert(req_id, tx);
                                            let saves_ref = &self.saves;
                                            let save_task = tokio::spawn(async move {
                                                match tokio::time::timeout(Duration::from_secs(120), rx).await {
                                                    Ok(Ok((header, body))) => {
                                                        if header["event"] != "prefix_state" {
                                                            tracing::warn!(
                                                                "Straydog's worker gave no prefix state ({})",
                                                                header["message"].as_str().unwrap_or("unexpected reply")
                                                            );
                                                            return;
                                                        }
                                                        let state = body.unwrap_or_default();
                                                        if state.is_empty() {
                                                            tracing::debug!("Straydog's worker holds no prefix state to give");
                                                            return;
                                                        }
                                                        if header["digest"].as_str() != Some(due.digest.as_str()) {
                                                            tracing::debug!("Straydog's worker gave the state of another block than the one asked for");
                                                            return;
                                                        }
                                                        let _ = due.save(state).await;
                                                    }
                                                    Ok(Err(_)) => {}
                                                    Err(_) => {
                                                        tracing::warn!("Straydog's worker did not finish its prefix state within 120 s");
                                                    }
                                                }
                                            });
                                            saves_ref.lock().unwrap().push(save_task);
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                job = jobs.recv(), if !closing => match job {
                    Some(job) => {
                        pending_jobs.push_lazy(job.id.clone(), job);
                    }
                    None => closing = true,
                },
                status = child.child.wait() => {
                    let status = status.map_or_else(|exc| exc.to_string(), |status| exit_status(&status));
                    tokio::time::sleep(Duration::from_millis(200)).await;
                    let said = worker_said(&self.shared.stderr_tail.lock().unwrap());
                    let msg = fail_worker(&mut active_jobs, format!("Straydog's worker exited ({status}){said}"));
                    child.end(Duration::from_secs(5)).await;
                    return Served::Failed(msg);
                }
                () = async { tokio::time::sleep_until(next_cancel.unwrap()).await }, if next_cancel.is_some() => {
                    let now = Instant::now();
                    if active_jobs.values().any(|j| j.cancel_deadline.is_some_and(|d| d <= now)) {
                        let msg = fail_worker(&mut active_jobs, "Straydog did not acknowledge cancellation".into());
                        child.end(Duration::from_secs(5)).await;
                        return Served::Failed(msg);
                    }
                }
                _ = tick.tick(), if !active_jobs.is_empty() => {
                    let silent = last_progress.elapsed();
                    if silent >= HEARTBEAT_HANG {
                        let msg = fail_worker(
                            &mut active_jobs,
                            format!("Straydog worker reported no progress for {} s", HEARTBEAT_HANG.as_secs()),
                        );
                        child.end(Duration::from_secs(5)).await;
                        return Served::Failed(msg);
                    }
                    if silent >= HEARTBEAT_WARN && last_warned.is_none_or(|t| t.elapsed() >= HEARTBEAT_WARN) {
                        tracing::warn!("Straydog worker has reported no progress for {:.0} s", silent.as_secs_f64());
                        last_warned = Some(Instant::now());
                    }
                }
                _ = save.tick(), if changed && !warm_save_in_flight && (active_jobs.is_empty() || warm_dirty_since.is_some_and(|t| t.elapsed() >= WARM_SAVE_MAX_DEFER)) => {
                    control_seq += 1;
                    let req_id = format!("warm-state-{control_seq}");
                    if let Some(path) = self.ready_frame().and_then(|_| self.warm_path()) {
                        let request = frame(vec![
                            ("id", pyjson::Value::Str(req_id.clone())),
                            ("command", pyjson::Value::Str("warm_state".into())),
                        ]);
                        if writer.send(&request).is_ok() {
                            warm_save_in_flight = true;
                            let (tx, rx) = oneshot::channel();
                            control_waiters.insert(req_id, tx);
                            let shared = self.shared.clone();
                            let done_tx = warm_saved_tx.clone();
                            tokio::spawn(async move {
                                let saved = match tokio::time::timeout(Duration::from_secs(30), rx).await {
                                    Ok(Ok((mut reply, _))) if reply["event"] == "warm_state" => {
                                        shared.overview.lock().unwrap().take(&mut reply, false);
                                        write_warm_state_file(&path, reply["state"].take())
                                    }
                                    _ => false,
                                };
                                let _ = done_tx.send(saved);
                            });
                        }
                    } else {
                        changed = false;
                        warm_dirty_since = None;
                    }
                }
                restored = async { restoring.as_mut().unwrap().await }, if restoring.is_some() => {
                    restoring = None;
                    if let Ok(Some(restored)) = restored {
                        prefix_sending = self.hand_prefix(writer, restored);
                    }
                }
            }
        }
    }

    /// Hand the worker the state of a system block an earlier run saved, streamed in 4 MiB chunks.
    /// Returns a completion receiver so `Driver::serve` never dispatches `chat` ahead of the final
    /// `prefix` chunk (P0-1).
    fn hand_prefix(&self, writer: &WriterHandle, restored: Restored) -> Option<oneshot::Receiver<()>> {
        if restored.state().len() as u64 > crate::frames::BODY_LIMIT {
            return None;
        }
        tracing::debug!("Straydog prefix: handing its worker {} MB, opened in {:.2} s", restored.state().len() >> 20, restored.seconds);
        let header = frame(vec![
            ("id", pyjson::Value::Str("prefix".into())),
            ("command", pyjson::Value::Str("prefix".into())),
            ("read_seconds", pyjson::Value::Float(restored.seconds)),
        ]);
        match writer.send_with_body_tracked(&header, restored.state().to_vec(), Some("prefix".into())) {
            Ok(done) => Some(done),
            Err(message) => {
                tracing::warn!("Straydog could not hand its worker the system block's state: {message}");
                None
            }
        }
    }

    /// Tell the worker which conversation the last run kept, if one is there, awaiting final chunk
    /// completion so queued `chat` requests cannot overtake `conversation_tokens` (P0-1).
    async fn tell_kept_tokens(&self, writer: &WriterHandle) {
        let Some(opening) = self.ready_frame().and_then(|ready| self.keeper.restore(&ready)) else { return };
        let Ok(kept) = opening.await else { return };
        let mut completions = Vec::new();
        for one in &kept {
            let header = frame(vec![
                ("id", pyjson::Value::Str("kept-tokens".into())),
                ("command", pyjson::Value::Str("conversation_tokens".into())),
                ("slot", pyjson::Value::Int(one.slot as i128)),
            ]);
            match writer.send_with_body_tracked(
                &header,
                straydog_engine::prefix::token_bytes(&one.tokens),
                None,
            ) {
                Ok(done) => completions.push(done),
                Err(message) => {
                    tracing::warn!("Straydog could not tell its worker a conversation an earlier run kept: {message}");
                }
            }
        }
        for done in completions {
            let _ = done.await;
        }
        *self.kept.lock().unwrap_or_else(|poisoned| poisoned.into_inner()) = kept;
    }

    /// Spawn an async task to read a kept conversation from disk and stream it to the worker in
    /// 4 MiB chunks tagged with `for_id` so the event loop is never blocked and `Cancel` can abort
    /// the transfer mid-flight.
    fn spawn_hand_conversation(&self, writer: WriterHandle, slot: usize, for_id: String) {
        for one in self.kept.lock().unwrap_or_else(|poisoned| poisoned.into_inner()).iter_mut().filter(|one| one.slot == slot) {
            one.at = std::time::SystemTime::now();
        }
        let ready = self.ready_frame();
        let keeper = self.keeper.clone();
        tokio::spawn(async move {
            let state = match ready {
                Some(ready) => tokio::task::spawn_blocking(move || keeper.state(&ready, slot))
                    .await
                    .map_err(|error| error.to_string())
                    .and_then(|state| state),
                None => Err("the engine is not ready".to_string()),
            };
            let header = |seconds: f64, reason: &str| {
                frame(vec![
                    ("id", pyjson::Value::Str("kept-state".into())),
                    ("for_id", pyjson::Value::Str(for_id.clone())),
                    ("command", pyjson::Value::Str("conversation".into())),
                    ("read_seconds", pyjson::Value::Float(seconds)),
                    ("reason", pyjson::Value::Str(reason.into())),
                ])
            };
            let tag = Some(for_id.clone());
            match state {
                Ok((state, seconds)) if (state.len() as u64) <= crate::frames::BODY_LIMIT => {
                    tracing::debug!("Straydog conversation: handing its worker {} MB, opened in {seconds:.2} s", state.len() >> 20);
                    let _ = writer.send_with_body(&header(seconds, ""), state, tag);
                }
                Ok(_) => {
                    let _ = writer.send_with_body(&header(0.0, "the state is larger than a frame"), Vec::new(), tag);
                }
                Err(reason) => {
                    let _ = writer.send_with_body(&header(0.0, &reason), Vec::new(), tag);
                }
            }
        });
    }

    /// Wait for one correlated control reply while draining any unrelated frames on `incoming`.
    async fn await_control(
        incoming: &mut mpsc::UnboundedReceiver<Incoming>,
        control_waiters: &mut HashMap<String, oneshot::Sender<(Value, Option<Vec<u8>>)>>,
        req_id: &str,
        timeout: Duration,
    ) -> Result<(Value, Option<Vec<u8>>), String> {
        let deadline = tokio::time::Instant::now() + timeout;
        loop {
            let remaining = deadline.saturating_duration_since(tokio::time::Instant::now());
            if remaining.is_zero() {
                return Err(format!("no reply within {} s", timeout.as_secs()));
            }
            match tokio::time::timeout(remaining, incoming.recv()).await {
                Ok(Some(Incoming::Frame { header, body })) => {
                    let id = header["id"].as_str().unwrap_or("");
                    if id == req_id {
                        return Ok((header, body));
                    }
                    if let Some(waiter) = control_waiters.remove(id) {
                        let _ = waiter.send((header, body));
                    }
                }
                Ok(Some(Incoming::Error(msg))) => return Err(msg),
                Ok(None) => return Err("Straydog worker ended".into()),
                Err(_) => return Err(format!("no reply within {} s", timeout.as_secs())),
            }
        }
    }

    /// Save warm-up state synchronously during graceful shutdown.
    async fn save_warm_state_pipe(
        &self,
        writer: &WriterHandle,
        incoming: &mut mpsc::UnboundedReceiver<Incoming>,
        control_waiters: &mut HashMap<String, oneshot::Sender<(Value, Option<Vec<u8>>)>>,
        control_seq: &mut u64,
    ) {
        let Some(path) = self.ready_frame().and_then(|_| self.warm_path()) else { return };
        *control_seq += 1;
        let req_id = format!("warm-state-{control_seq}");
        let request = frame(vec![
            ("id", pyjson::Value::Str(req_id.clone())),
            ("command", pyjson::Value::Str("warm_state".into())),
        ]);
        if let Err(message) = writer.send(&request) {
            tracing::warn!("Straydog's worker gave no warm-up state ({message})");
            return;
        }
        match Self::await_control(incoming, control_waiters, &req_id, Duration::from_secs(30)).await {
            Ok((mut reply, _)) if reply["event"] == "warm_state" => {
                self.shared.overview.lock().unwrap().take(&mut reply, false);
                write_warm_state_file(&path, reply["state"].take());
            }
            Ok((reply, _)) => {
                tracing::warn!(
                    "Straydog's worker gave no warm-up state ({})",
                    reply["message"].as_str().unwrap_or("unexpected reply")
                );
            }
            Err(message) => {
                tracing::warn!("Straydog's worker gave no warm-up state ({message})");
            }
        }
    }

    /// Save kept conversation synchronously during graceful shutdown (`--keep-conversation`).
    async fn keep_conversation_pipe(
        &self,
        writer: &WriterHandle,
        incoming: &mut mpsc::UnboundedReceiver<Incoming>,
        control_waiters: &mut HashMap<String, oneshot::Sender<(Value, Option<Vec<u8>>)>>,
        control_seq: &mut u64,
    ) {
        if !self.keeper.is_on() || !matches!(&*self.shared.phase.lock().unwrap(), Phase::Ready(_)) {
            return;
        }
        let Some(ready) = self.ready_frame() else { return };
        let started = Instant::now();
        let limit = self.keeper.room();
        *control_seq += 1;
        let req_id = format!("kept-state-{control_seq}");
        let request = frame(vec![
            ("id", pyjson::Value::Str(req_id.clone())),
            ("command", pyjson::Value::Str("conversation_state".into())),
            ("limit", pyjson::Value::Int(i128::from(limit))),
        ]);
        let given = async {
            writer.send(&request)?;
            let (header, body) = Self::await_control(incoming, control_waiters, &req_id, Duration::from_secs(120)).await?;
            if header["event"] != "conversation_state" {
                return Err(format!("the worker said {}", header["message"].as_str().unwrap_or("something else")));
            }
            let state = body.unwrap_or_default();
            if state.is_empty() {
                return Ok(Err(header["reason"].as_str().unwrap_or("it holds none").to_string()));
            }
            let held = held_tokens(&header);
            Ok(Ok((state, held)))
        }
        .await;
        let state = match given {
            Ok(Ok((state, held))) => {
                let tokens = match crate::conversation::state_tokens(&state) {
                    Ok(tokens) => tokens,
                    Err(message) => {
                        tracing::warn!("Straydog conversation: not kept ({message})");
                        return;
                    }
                };
                let kept = self.kept.lock().unwrap_or_else(|poisoned| poisoned.into_inner()).clone();
                match crate::conversation::slot_for(&tokens, &kept, crate::conversation::KEPT_SLOTS) {
                    Some(slot) => (state, slot),
                    None => {
                        tracing::info!("Straydog conversation: this run's {held} tokens are all in a conversation kept already; the kept ones stay");
                        return;
                    }
                }
            }
            Ok(Err(reason)) => {
                if reason.contains("room for") {
                    tracing::info!("Straydog conversation: not kept ({reason})");
                } else {
                    tracing::debug!("Straydog conversation: nothing to keep ({reason})");
                }
                return;
            }
            Err(message) => {
                tracing::warn!("Straydog conversation: not kept ({message})");
                return;
            }
        };
        let (state, slot) = state;
        let keeper = self.keeper.clone();
        match tokio::task::spawn_blocking(move || keeper.save(&ready, slot, state)).await {
            Ok(Ok(saved)) => tracing::info!("{}", crate::conversation::saved_line(&saved, started.elapsed().as_secs_f64())),
            Ok(Err(message)) => tracing::warn!("Straydog conversation: not kept ({message})"),
            Err(error) => tracing::warn!("Straydog conversation: not kept ({error})"),
        }
    }

    /// The file that keeps the model's warm-up state: one per model (its shards), whatever the
    /// placement. A state lists experts by layer and number, which any placement of the model
    /// takes: each into the store now holding its layer, as many as its slots hold.
    fn warm_path(&self) -> Option<PathBuf> {
        let directory = self.warm_directory.as_ref()?;
        let shards: Vec<String> = straydog_engine::bundle::shards(self.expected.1).ok()?.into_iter().map(|shard| shard.sha256.to_string()).collect();
        Some(directory.join(warm_file(self.expected.1, &shards)))
    }

    /// The model's warm-up state, else for a bundle read on demand the latest an earlier version kept per placement (its
    /// file named for the quantization too): only a list of experts to read, so any of the
    /// model's will do. A partially resident model's route counts have no such files, and another model's state is none of its.
    fn warm_source(&self) -> Option<PathBuf> {
        let path = self.warm_path()?;
        if path.is_file() {
            return Some(path);
        }
        if !self.expected.1.is_on_demand() {
            return None;
        }
        let prefix = format!("{}-", self.expected.1.quant);
        std::fs::read_dir(path.parent()?).ok()?.flatten()
            .filter(|entry| entry.file_name().to_str().is_some_and(|name| name.starts_with(&prefix) && name.ends_with(".json")))
            .filter_map(|entry| Some((entry.metadata().ok()?.modified().ok()?, entry.path())))
            .max()
            .map(|(_, path)| path)
    }

    fn ready_frame(&self) -> Option<Value> {
        match &*self.shared.phase.lock().unwrap() {
            Phase::Ready(ready) => Some(ready.clone()),
            _ => None,
        }
    }

    /// Hand the worker the state an earlier run saved for this model: it warms up with it in the
    /// background, never ahead of a request. Whether it was handed one.
    fn restore_warm_state(&self, writer: &WriterHandle) -> bool {
        let Some(path) = self.ready_frame().and_then(|_| self.warm_source()) else { return false };
        let state = std::fs::File::open(&path).ok().and_then(|file| {
            let mut bytes = Vec::new();
            std::io::Read::read_to_end(&mut std::io::Read::take(file, WARM_BYTES + 1), &mut bytes).ok()?;
            (bytes.len() as u64 <= WARM_BYTES).then(|| std::str::from_utf8(&bytes).ok().and_then(|text| pyjson::parse(text).ok()))?
        });
        let Some(state) = state.and_then(|saved| saved.get("state").cloned()) else { return false };
        tracing::info!("Straydog warming up with {}", path.display());
        let warm = frame(vec![("id", pyjson::Value::Str("warm".into())), ("command", pyjson::Value::Str("warm".into())),
                              ("state", state)]);
        match writer.send(&warm) {
            Ok(()) => true,
            Err(message) => {
                tracing::warn!("Straydog could not hand its worker the warm-up state: {message}");
                false
            }
        }
    }

    /// Run the preparation on a blocking thread, its progress shown as loading.
    async fn prepare(&self, prepare: Prepare) -> Result<Command, String> {
        let shared = self.shared.clone();
        let logged = Mutex::new((String::new(), 0u64));
        tokio::task::spawn_blocking(move || {
            prepare(&|stage: &str, done: u64, total: u64| {
                let mut logged = logged.lock().unwrap();
                let quarter = (done.min(total) * 4).checked_div(total).unwrap_or(0);
                if stage != logged.0 {
                    tracing::info!("Straydog preparing: {stage}");
                    *logged = (stage.to_string(), 0);
                } else if quarter > logged.1 {
                    tracing::info!("Straydog preparing: {stage} {}%", quarter * 25);
                    logged.1 = quarter;
                }
                *shared.phase.lock().unwrap() = Phase::Loading(json!({"stage": stage, "done": done, "total": total}));
            })
        })
        .await
        .map_err(|exc| exc.to_string())?
    }

    /// Start the worker and wait until it is ready; on failure the message and the worker's
    /// processes (gone, or going, by then).
    async fn launch(&self, (program, args): Command) -> Result<Process, (String, Vec<u32>)> {
        let mut command = std::process::Command::new(&program);
        command
            .args(&args)
            .env_clear()
            .envs(worker_environment())
            .envs(start_variables(*self.fallback.lock().unwrap(), unlocked_from_start(), |name| std::env::var_os(name).is_some()))
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        // Its own session (Linux) or console group (Windows), ended with the server. Spawned
        // here, on a runtime thread that lives as long as the worker.
        straydog_isolation::prepare(&mut command);
        let mut command = tokio::process::Command::from(command);
        command.kill_on_drop(true);
        let mut child = command.spawn()
            .map_err(|exc| (format!("Straydog failed to start ({}: {exc})", program.display()), Vec::new()))?;
        #[cfg(unix)]
        let tree = straydog_isolation::ProcessTree::from_pid(child.id().unwrap_or(0));
        #[cfg(windows)]
        let tree = straydog_isolation::ProcessTree::from_handle(child.raw_handle().unwrap_or(std::ptr::null_mut()));
        let tree = tree.map_err(|exc| (format!("Straydog failed to start ({exc})"), Vec::new()))?;
        let stderr = child.stderr.take().unwrap();
        let (shared, verbose) = (self.shared.clone(), self.verbose);
        tokio::spawn(async move {
            let mut lines = BufReader::new(stderr).split(b'\n');
            while let Ok(Some(line)) = lines.next_segment().await {
                // Kept as bytes: a localized OS error on Windows is in the system code page.
                let mut tail = shared.stderr_tail.lock().unwrap();
                tail.extend_from_slice(&line);
                tail.push(b'\n');
                let excess = tail.len().saturating_sub(STDERR_TAIL);
                tail.drain(..excess);
                let text = String::from_utf8_lossy(&line);
                if verbose || stays_in_the_log(&text) {
                    tracing::info!("worker: {text}");
                } else {
                    tracing::debug!("worker: {text}");
                }
            }
        });
        let mut process = Process {
            stdin: child.stdin.take().unwrap(),
            stdout: Frames::new(BufReader::new(child.stdout.take().unwrap())),
            child,
            tree,
            holders: Vec::new(),
        };
        self.set(Phase::Loading(json!({})));
        let started = Instant::now();
        let deadline = started + self.timeout;
        // The stage last logged, and the quarter of it reached.
        let mut logged = (String::new(), 0u64);
        let result = async {
            loop {
                let remaining = deadline.saturating_duration_since(Instant::now());
                let frame = tokio::time::timeout(remaining, process.read())
                    .await
                    .map_err(|_| format!("{STARTUP_TIMEOUT} of {:.0} s (--startup-timeout)", self.timeout.as_secs_f64()))??;
                // The worker (in its sandbox) is running: its processes are the ones to see gone.
                if process.holders.is_empty() {
                    process.note_holders();
                }
                if frame["event"] == "loading" {
                    let stage = frame["stage"].as_str().unwrap_or("").chars().take(32).collect::<String>();
                    let (done, total) = (frame["done"].as_u64().unwrap_or(0), frame["total"].as_u64().unwrap_or(0));
                    let quarter = (done.min(total) * 4).checked_div(total).unwrap_or(0);
                    if stage != logged.0 {
                        tracing::info!("Straydog loading: {}", stage_name(&stage, total));
                        logged = (stage.clone(), 0);
                    } else if quarter > logged.1 {
                        tracing::info!("Straydog loading: {} {}%", stage_name(&stage, 0), quarter * 25);
                        logged.1 = quarter;
                    }
                    self.set(Phase::Loading(json!({"stage": stage, "done": done, "total": total})));
                    continue;
                }
                let (context, id) = &self.expected;
                // (a model that runs whole in VRAM serves the context its GPUs hold, at most what was asked: the API reads it from the
                // ready frame)
                let served = frame["context"].as_u64().filter(|&served| served > 0 && served <= *context);
                let mismatch: Vec<&str> = [
                    (frame["event"] != "ready", "event"), (frame["protocol"] != 1, "protocol"), (frame["engine"] != "Straydog", "engine"),
                    (served.is_none(), "context"), (frame["model"].as_str() != Some(id.model), "model"),
                    (frame["provider"].as_str() != Some(id.provider), "provider"), (frame["quantization"].as_str() != Some(id.quant), "quantization"),
                ].into_iter().filter(|(differs, _)| *differs).map(|(_, field)| field).collect();
                if !mismatch.is_empty() {
                    return Err(format!("{STARTUP_MISMATCH}: the worker's ready frame differs in {} (context {} asked for, {} served)",
                                       mismatch.join(", "), context, frame["context"]));
                }
                if served != Some(*context) {
                    tracing::info!("Straydog serves context {} of the {context} asked for: what the GPUs hold", frame["context"]);
                }
                return Ok(frame);
            }
        }
        .await;
        match result {
            Ok(mut ready) => {
                tracing::info!("{} (loaded in {:.0} s)", ready_summary(&ready), started.elapsed().as_secs_f64());
                if let Some(steps) = ready["load_seconds"].as_object() {
                    let steps: Vec<String> = steps.iter()
                        .map(|(step, seconds)| format!("{step} {:.2} s", seconds.as_f64().unwrap_or(0.0)))
                        .collect();
                    tracing::info!("Straydog load steps: {}", steps.join(", "));
                }
                ready["loaded_seconds"] = started.elapsed().as_secs_f64().into();
                self.shared.overview.lock().unwrap().take(&mut ready, true);
                // (the files the worker read through and checked against their pins: marked beside their trees, where each is still as it found it)
                let verified: Vec<(String, String)> = ready["verified"].as_array().into_iter().flatten()
                    .filter_map(|entry| Some((entry["name"].as_str()?.to_string(), entry["stamp"].as_str()?.to_string())))
                    .collect();
                if !verified.is_empty() {
                    for name in straydog_provision::keep_stamps(&self.trees.0, self.expected.1, &self.trees.1, &verified) {
                        tracing::info!("Straydog checked {name} as it read it: the next start reads it unhashed");
                    }
                }
                self.set(Phase::Ready(ready));
                Ok(process)
            }
            Err(message) => {
                process.note_holders();
                process.end(Duration::from_secs(2)).await;
                // Let the last stderr lines arrive: the worker's last line names the cause.
                tokio::time::sleep(Duration::from_millis(200)).await;
                let tail = String::from_utf8_lossy(&self.shared.stderr_tail.lock().unwrap()).to_string();
                let reason = if message.starts_with(STARTUP_MISMATCH) { message } else { start_reason(&tail, message) };
                // (a file the worker found unlike its pin keeps no mark: the next start reads it through again)
                if let Some(name) = reason.split(straydog_engine::load::DIGEST_MISMATCH).nth(1).and_then(|rest| rest.split_whitespace().next()) {
                    straydog_provision::forget_stamp(&self.trees.0, self.expected.1, &self.trees.1, name);
                }
                // Refused by the OS: find out why, as the user (a drive that keeps no file
                // permissions, a path the worker's profile may not read) and say so.
                let why = if was_refused(&reason) {
                    let refusal = self.refusal.clone();
                    tokio::task::spawn_blocking(move || refusal()).await.ok().flatten()
                } else {
                    None
                };
                if let Some(why) = &why {
                    tracing::error!("Straydog worker was refused access: {why}");
                }
                Err((start_failure(&reason, why.as_deref()), process.holders))
            }
        }
    }

    /// Follow a generation's events for the dashboard.
    fn observe(&self, id: &str, kind: &str, event: &Value) {
        self.shared.activity.lock().unwrap().observe_event(id, kind, event);
    }
}

fn write_warm_state_file(path: &Path, state: Value) -> bool {
    if state.is_null() {
        return false;
    }
    let saved = json!({"state": state, "saved": SystemTime::now().duration_since(SystemTime::UNIX_EPOCH).map_or(0, |time| time.as_secs())});
    let partial = path.with_extension("json.part");
    let written = std::fs::create_dir_all(path.parent().unwrap())
        .and_then(|()| std::fs::write(&partial, serde_json::to_vec(&saved).unwrap_or_default()))
        .and_then(|()| std::fs::rename(&partial, path));
    match written {
        Ok(()) => {
            tracing::debug!("Straydog saved its warm-up state to {}", path.display());
            true
        }
        Err(error) => {
            tracing::warn!("Straydog could not save its warm-up state to {}: {error}", path.display());
            false
        }
    }
}

/// Cancels a generation whose events stream is dropped before it ended.
struct CancelOnDrop {
    id: String,
    control: mpsc::UnboundedSender<Control>,
    ended: bool,
}

impl Drop for CancelOnDrop {
    fn drop(&mut self) {
        if !self.ended {
            let _ = self.control.send(Control::Cancel(self.id.clone()));
        }
    }
}

/// The most tokens a pass drafts, as `/props` reports it: whichever drafter the ready frame lists drafts
/// most (`speculative_drafts` counts Qwen3.8's MTP drafts alone, so DSpark is in `speculation` only).
fn most_drafts(ready: &Value) -> u64 {
    let listed = ready["speculation"].as_array().into_iter().flatten().filter_map(|kind| kind["drafts"].as_u64());
    listed.chain(ready["speculative_drafts"].as_u64()).max().unwrap_or(0)
}

impl Engine for Runtime {
    fn state(&self) -> EngineState {
        match &*self.shared.phase.lock().unwrap() {
            Phase::Idle => EngineState::Loading { progress: json!({}) },
            Phase::Loading(progress) => EngineState::Loading { progress: progress.clone() },
            Phase::Ready(ready) => {
                let context = ready["context"].as_u64().unwrap_or(0);
                let active = self.shared.activity.lock().unwrap().live.len();
                let total_jobs = self.shared.jobs.load(Ordering::SeqCst);
                let queued = total_jobs.saturating_sub(active);
                let total_slots = ready["parallel"].as_u64().map_or(1, |n| (n as usize).max(1));
                let effective_parallel = ready["effective_parallel"]
                    .as_u64()
                    .map_or(total_slots, |n| (n as usize).clamp(1, total_slots));
                let slot_context = ready["slot_context"].as_u64().filter(|&n| n > 0).unwrap_or(context);
                let pressure = ready["pressure"].as_str().unwrap_or("none").to_string();
                let slot_layout = ready["slot_layout"].as_str().unwrap_or("single").to_string();
                let concurrency_mode = ready["concurrency_mode"]
                    .as_str()
                    .unwrap_or(if total_slots > 1 { "timeslice" } else { "serial" })
                    .to_string();
                EngineState::Ready {
                    context,
                    speculative: most_drafts(ready),
                    processing: total_jobs > 0,
                    active,
                    queued,
                    total_slots,
                    effective_parallel,
                    slot_context,
                    pressure,
                    slot_layout,
                    concurrency_mode,
                    placement: json!({"placement": ready["placement"], "speculative_drafts": ready["speculative_drafts"],
                                      "gpu": ready["gpu"], "sampling": ready["sampling"], "vision": ready["vision"] == true,
                                      "vision_refusal": ready["vision_refusal"], "latest_reminder": ready["latest_reminder"] == true,
                                      "system_after_first": ready["system_after_first"].as_bool()}),
                }
            }
            Phase::Failed(message) => EngineState::Failed(message.clone()),
        }
    }

    fn generate(&self, request: pyjson::Value) -> BoxFuture<'static, Result<Generation, SubmitError>> {
        let state = self.state();
        let shared = self.shared.clone();
        let (queue, control) = (self.queue.clone(), self.control.clone());
        async move {
            match state {
                EngineState::Ready { .. } => {}
                EngineState::Loading { .. } => return Err(SubmitError::Unavailable("Loading model".into())),
                EngineState::Failed(message) => return Err(SubmitError::Unavailable(message)),
            }
            if shared.jobs.fetch_add(1, Ordering::SeqCst) >= QUEUE {
                shared.jobs.fetch_sub(1, Ordering::SeqCst);
                return Err(SubmitError::Busy("Straydog generation queue is full".into()));
            }
            let id = new_id();
            let (events, receiver) = mpsc::channel(64);
            if queue.send(Job { id: id.clone(), body: request, events }).is_err() {
                shared.jobs.fetch_sub(1, Ordering::SeqCst);
                return Err(SubmitError::Unavailable("Straydog runtime is closed".into()));
            }
            let guard = CancelOnDrop { id: id.clone(), control: control.clone(), ended: false };
            let events = Box::pin(futures::stream::unfold((receiver, guard), |(mut receiver, mut guard)| async move {
                let event = receiver.recv().await?;
                // After its last event there is nothing left to cancel.
                guard.ended |= matches!(event["event"].as_str(), Some("done" | "error"));
                Some((event, (receiver, guard)))
            }));
            let interrupt = move || {
                let _ = control.send(Control::Interrupt(id.clone()));
            };
            Ok(Generation { events, interrupt: Box::new(interrupt) })
        }
        .boxed()
    }
}

/// The tokens of the conversation a worker's `conversation_state` header gives (a count: Qwen3.8's and DeepSeek-V4.1's workers both send one).
fn held_tokens(header: &Value) -> usize {
    header["tokens"].as_u64().map_or(0, |tokens| tokens as usize)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Decides: the count of a worker's conversation is read from its header, as it sends it.
    #[test]
    fn the_held_tokens_are_the_headers_count() {
        let header = json!({"id": "kept-state", "event": "conversation_state", "tokens": 1360, "digest": "ab", "bytes": 9 << 20});
        assert_eq!(held_tokens(&header), 1360);
    }

    /// Decides: the log line of a worker that stopped carries its last stderr lines (Rust's "memory allocation of N bytes failed" among
    /// them), at most six, and nothing when it wrote none; a worker the system killed says the system may have stopped it for memory.
    #[test]
    fn a_worker_that_stopped_is_logged_with_its_last_lines() {
        let tail = b"Straydog ready\n\nline 1\nline 2\nline 3\nline 4\nline 5\nmemory allocation of 1073741824 bytes failed\n";
        assert_eq!(worker_said(tail), "; its last lines: line 1 | line 2 | line 3 | line 4 | line 5 | memory allocation of 1073741824 bytes failed");
        assert_eq!(worker_said(b"\n \n"), "");
        #[cfg(unix)]
        {
            use std::os::unix::process::ExitStatusExt;
            assert!(exit_status(&std::process::ExitStatus::from_raw(9)).ends_with("the system may have stopped it for memory"));
            assert_eq!(exit_status(&std::process::ExitStatus::from_raw(1 << 8)), "exit status: 1");
        }
    }

    /// Decides: a bundle read on demand keeps its warm-up state under the name it always had, a partially resident one's route counts under a name of
    /// the bundle's three labels and a key of their own, and the two never meet: not by name, not by the prefix an earlier version's file is searched by
    /// (Unsloth's UD-IQ1_M is both models' quantization), and not by the shards they are keyed on.
    #[test]
    fn the_two_kinds_of_warm_up_state_are_named_apart() {
        use straydog_engine::bundle::{Id, DEEPSEEK, MODEL, UNSLOTH};
        let (qwen, deepseek) = (Id::find(Some(MODEL), Some(UNSLOTH), "UD-IQ1_M").unwrap(), Id::find(Some(DEEPSEEK), Some(UNSLOTH), "UD-IQ1_M").unwrap());
        let shards = ["aa".to_string(), "bb".to_string()];
        let key = |domain: &[u8]| -> String {
            use sha2::Digest;
            let mut hash = sha2::Sha256::new();
            hash.update(domain);
            shards.iter().for_each(|shard| hash.update(shard.as_bytes()));
            hash.finalize().iter().take(12).map(|byte| format!("{byte:02x}")).collect()
        };
        assert_eq!(warm_file(deepseek, &shards), format!("UD-IQ1_M-{}.json", key(b"straydog warm-up state 2\n")), "as it was named before");
        let named = warm_file(qwen, &shards);
        assert_eq!(named, format!("{MODEL}-{UNSLOTH}-UD-IQ1_M-{}.json", key(b"straydog route counts 1\n")));
        assert_ne!(named, warm_file(deepseek, &shards));
        assert!(!named.starts_with("UD-IQ1_M-"), "the search for an earlier version's files is by that prefix");
        assert_ne!(named, warm_file(qwen, &["aa".to_string(), "bc".to_string()]), "another build of the shards, another file");
        assert_ne!(named, warm_file(Id::find(Some(MODEL), Some(UNSLOTH), "UD-IQ1_S").unwrap(), &shards));
        assert!(named.chars().all(|letter| letter.is_ascii_alphanumeric() || matches!(letter, '.' | '-' | '_')));
    }

    /// The reason a worker failed to start is its last line, which its launcher's warning (printed
    /// before the worker starts) never is, unless the worker said nothing at all.
    #[test]
    fn the_reason_is_the_workers_last_line_and_never_a_warning() {
        let warning = format!("{} D:\\ is formatted exFAT, which keeps no file permissions, so Straydog's contained worker may not read D:\\m there; put it on an NTFS drive", straydog_isolation::LAUNCHER_WARNING);
        let tail = format!("{warning}\nStraydog loading weights\nStraydog VRAM budget is unavailable \r\n\n");
        assert_eq!(start_reason(&tail, "ended".into()), "Straydog VRAM budget is unavailable");
        // a worker that wrote nothing after the warning: the warning is not its reason
        assert_eq!(start_reason(&format!("{warning}\n"), "Straydog worker ended".into()), "Straydog worker ended");
        assert_eq!(start_reason("", "Straydog worker ended".into()), "Straydog worker ended");
        // (a worker the startup timeout stopped: the timeout first, then where it was)
        let timeout = format!("{STARTUP_TIMEOUT} of 180 s (--startup-timeout)");
        assert_eq!(start_reason("Straydog dense authentication: 881 tensors, 8 workers\n", timeout.clone()),
                   format!("{timeout}; the worker's last line: Straydog dense authentication: 881 tensors, 8 workers"));
        assert_eq!(start_reason("", timeout.clone()), timeout);
        // cut to the last 500 characters
        let long = format!("{}end (os error 5)", "あ".repeat(600));
        let reason = start_reason(&long, String::new());
        assert_eq!((reason.chars().count(), reason.ends_with("end (os error 5)")), (500, true));
    }

    /// A worker that panicked while it started is reported by its panic and the message after it,
    /// never by Rust's note on how to see a backtrace (nor by the backtrace itself).
    #[test]
    fn a_panicking_worker_is_reported_by_its_panic_not_the_backtrace_note() {
        let panic = "thread 'main' panicked at crates/straydog/src/worker.rs:88:14:\ncalled `Option::unwrap()` on a `None` value";
        let reason = "thread 'main' panicked at crates/straydog/src/worker.rs:88:14: called `Option::unwrap()` on a `None` value";
        let note = "note: run with `RUST_BACKTRACE=1` environment variable to display a backtrace";
        assert_eq!(start_reason(&format!("Straydog loading weights\n{panic}\n{note}\n"), "ended".into()), reason);
        // a message over several lines, and a backtrace printed after it
        let tail = format!("{panic}\nsecond line\r\nstack backtrace:\n   0: rust_begin_unwind\n{note}\n");
        assert_eq!(start_reason(&tail, "ended".into()), format!("{reason} second line"));
        // as current Rust words it, with the thread's id
        let numbered = "thread 'main' (835602) panicked at src/worker.rs:88:14:\nheld";
        assert_eq!(start_reason(&format!("{numbered}\n{note}\n"), "ended".into()), "thread 'main' (835602) panicked at src/worker.rs:88:14: held");
        // the panic is found even when the worker wrote more after it
        assert_eq!(start_reason(&format!("{panic}\n{note}\nStraydog worker ended\n"), "ended".into()), reason);
    }

    /// A worker the OS refused is told why after its own reason; any other failure reads as before.
    #[test]
    fn a_worker_refused_access_is_told_why_after_its_reason() {
        let denied = r"\\?\D:\Models\Qwen3.8-Flash-Next\IQ2_XS: アクセスが拒否されました。 (os error 5)";
        assert!(was_refused(denied));
        for other in ["Straydog VRAM budget is unavailable", "x: The system cannot find the file specified. (os error 2)",
                      "x: (os error 50)", "Straydog worker ended"] {
            assert!(!was_refused(other), "{other}");
        }
        let why = r"D:\ is formatted exFAT, which keeps no file permissions, so Straydog's contained worker may not read D:\Models\Qwen3.8-Flash-Next\IQ2_XS\a.gguf there; put it on an NTFS drive";
        assert_eq!(start_failure(denied, Some(why)),
                   format!("Straydog failed to start ({denied}: {why}); see the server log and restart the server"));
        assert_eq!(start_failure(denied, None),
                   format!("Straydog failed to start ({denied}); see the server log and restart the server"));
    }

    /// The files the worker reads come before the directories it opens them in.
    #[test]
    fn the_refusal_looks_at_the_files_then_the_directories() {
        let exposure = straydog_isolation::Exposure {
            executable: PathBuf::from("straydog.exe"),
            files: vec![PathBuf::from("m/a.gguf"), PathBuf::from("m/b.gguf")],
            directories: vec![PathBuf::from("m"), PathBuf::from("d")],
            ..Default::default()
        };
        assert_eq!(refusal_paths(&exposure), ["m/a.gguf", "m/b.gguf", "m", "d"].map(PathBuf::from));
    }

    /// Decides: the log tells a generation the client closed, or that its max_tokens stopped, from one that ended of itself (an agent's stopped
    /// drafts were found only from the next prompt's going on from before them: 15,401 tokens of one such request on 11-22).
    #[test]
    fn a_request_line_says_what_stopped_its_generation() {
        let line = |reason: &str| request_summary(&json!({"event": "done", "finish_reason": reason, "usage": {"completion_tokens": 15401},
                                                          "timings": {"decode_tokens_per_second": 55.7}}), None);
        assert!(line("cancelled").contains("15401 tokens at 55.7 tok/s, stopped by the client"), "{}", line("cancelled"));
        assert!(line("length").contains("15401 tokens at 55.7 tok/s, stopped at its max_tokens"), "{}", line("length"));
        assert!(!line("stop").contains("stopped"), "{}", line("stop"));
    }

    /// A counted prefill phase reads as a count after the timed phases, not as seconds.
    #[test]
    fn a_counted_prefill_phase_has_no_unit() {
        let event = json!({"event": "done", "tokens": [], "timings": {"prefill_profile": {
            "fills: waves (count)": 1420.0, "shared expert": 0.545, "attention": 0.021},
            "decode_profile": {"hybrid: CPU routes (count)": 307.0, "step: head": 1.25, "step: layers": 26.5}}});
        let summary = request_summary(&event, None);
        assert!(summary.contains("decode phases (ms a token): step: layers 26.500, step: head 1.250, hybrid: CPU routes (count) 307.0"), "{summary}");
        assert!(summary.contains("prefill phases: shared expert 0.545 s, attention 0.021 s, fills: waves (count) 1420"),
                "{summary}");
    }

    /// Decides: a log alone tells a prompt's batches, the time beside its reading, a layer order not taken and an assist round (the questions
    /// 2026-11-11's investigation answered from the API's timings or rebuilt diagnostic binaries).
    #[test]
    fn a_request_line_says_what_its_prompt_did_besides_the_tokens() {
        let detail = json!({"wait_ms": 6.0, "cpu_ms": 11.0, "gpu_routes": 300.0, "cpu_routes": 240.0, "assisted_routes": 0.0, "swaps": 15.0,
                            "slots": 3454, "passes": [10, 157], "pass_ms": [48.5, 33.7], "streamed": 23408.0});
        let event = json!({"event": "done", "tokens": [], "usage": {"prompt_tokens": 250387, "cached_tokens": 249988, "completion_tokens": 291},
            "timings": {"prefill_tokens": 399, "prefill_seconds": 5.657, "prefill_batches": 2, "prefill_batch_rows": 256, "ttft_seconds": 6.08,
                        "encode_seconds": 0.337, "rebalance_seconds": 0.423, "kv_growth_seconds": 0.01, "decode_tokens_per_second": 46.4,
                        "assist_round_passes": 63,
                        "layer_prefill_policy": {"selected": false, "layer_batch_rows": 128, "bank_bytes": 42283827200u64, "bank_room": 49477619712u64},
                        "partial_detail": detail}});
        let line = request_summary(&event, None);
        assert!(line.contains("new 399 in 5657 ms (71 tok/s) in 2 batches of up to 256 rows"), "{line}");
        assert!(line.contains("first token 6.08 s (besides reading: encode 0.34 s, slots back 0.42 s)"), "{line}");
        // (the earlier conversation's positions a long prompt overwrites are copied out before it is read: 0.59 s at 94027 positions)
        let mut parked = event.clone();
        parked["timings"]["park_seconds"] = json!(0.59);
        assert!(request_summary(&parked, None).contains("(besides reading: encode 0.34 s, parking 0.59 s, slots back 0.42 s)"));
        parked["timings"]["park_seconds"] = json!(0.004);
        assert!(request_summary(&parked, None).contains("(besides reading: encode 0.34 s, slots back 0.42 s)"));
        assert!(line.contains("; layer order not taken: 128 rows a batch, banks 39.4 GiB, room 46.1 GiB"), "{line}");
        assert!(line.contains("; assist round: 63 passes timed"), "{line}");
    }

    /// Decides: the memory a request ended with says what the drive gave back for faults while it ran (Windows: every process's), the
    /// working set's limit in force and the K/V's capacity, and a request whose passes probed another drafts width says so, still one line;
    /// a line from an engine that reports none of them reads as before (2026-11-11's investigation took them with scripts of its own).
    #[test]
    fn a_request_line_says_what_memory_held_and_what_the_drive_gave_back() {
        let detail = |extra: Value| {
            let mut detail = json!({"wait_ms": 6.0, "cpu_ms": 11.0, "gpu_routes": 300.0, "cpu_routes": 240.0, "assisted_routes": 0.0, "swaps": 15.0,
                                    "slots": 3454, "passes": [10, 157], "pass_ms": [48.5, 33.7], "streamed": 0.0,
                                    "resident_gib": 23.4, "available_gib": 4.0, "page_faults": 1741229});
            for (key, value) in extra.as_object().unwrap() {
                detail[key] = value.clone();
            }
            detail
        };
        let event = |detail: Value, probe: u64| json!({"event": "done", "tokens": [],
            "timings": {"decode_tokens_per_second": 33.7, "drafts_probe_passes": probe, "partial_detail": detail}});
        let before = request_summary(&event(detail(json!({})), 0), None);
        assert!(before.contains("; memory: 23.4 GiB resident, 4.0 GiB available, 1741229 page faults; ") || before.ends_with("1741229 page faults"), "{before}");
        assert!(!before.contains("read back") && !before.contains("working set") && !before.contains("K/V") && !before.contains("drafts probe"), "{before}");
        let windows = request_summary(&event(detail(json!({"fault_read_pages": 1_855_000, "fault_reads_system": true, "working_set_limit_gib": 27.04,
                                                             "kv_positions": 262144, "kv_gib": 6.5, "kv_host": true})), 12), None);
        assert!(windows.contains("; memory: 23.4 GiB resident, 4.0 GiB available, 1741229 page faults, 7.60 GB read back from the drive (every process), working set limit 27.0 GiB, K/V 262144 positions 6.50 GiB in host memory"), "{windows}");
        assert!(windows.contains("; drafts probe: 12 passes at another width") && windows.lines().count() == 1, "{windows}");
        // (and the reply's share of them, where the engine counted from the prompt's end)
        let split = request_summary(&event(detail(json!({"fault_read_pages": 1_855_000, "fault_reads_system": true,
                                                           "fault_read_pages_reply": 560_000})), 0), None);
        assert!(split.contains("7.60 GB read back from the drive (every process; 2.29 GB of them in the reply)"), "{split}");
        let linux_split = request_summary(&event(detail(json!({"fault_read_pages": 2_441, "fault_read_pages_reply": 0})), 0), None);
        assert!(linux_split.contains("0.01 GB read back from the drive (0.00 GB of them in the reply)"), "{linux_split}");
        // (Linux: the process's own major faults, no working set limit; a K/V the VRAM holds)
        let linux = request_summary(&event(detail(json!({"fault_read_pages": 2_000, "fault_reads_system": false,
                                                           "kv_positions": 32768, "kv_gib": 0.81, "kv_host": false})), 0), None);
        assert!(linux.contains("1741229 page faults, 0.01 GB read back from the drive, K/V 32768 positions 0.81 GiB in VRAM"), "{linux}");
    }

    /// Decides: a layer-order prompt's line says its passes through every layer and the rows a pass takes at most, beside its batch's
    /// rows; a line from an engine that does not count them reads as before.
    #[test]
    fn a_layer_order_line_says_its_passes() {
        let detail = json!({"wait_ms": 6.0, "cpu_ms": 11.0, "gpu_routes": 300.0, "cpu_routes": 240.0, "assisted_routes": 0.0, "swaps": 15.0,
                            "slots": 3454, "passes": [10, 157], "pass_ms": [48.5, 33.7], "streamed": 0.0});
        let event = |extra: Value| {
            let mut timings = json!({"decode_tokens_per_second": 22.2, "prefill_order": "layer", "prefill_batch_rows": 2048, "partial_detail": detail.clone()});
            for (key, value) in extra.as_object().unwrap() {
                timings[key] = value.clone();
            }
            json!({"event": "done", "tokens": [], "timings": timings})
        };
        let with = request_summary(&event(json!({"prefill_layer_passes": 4, "prefill_layer_rows": 65536})), None);
        assert!(with.contains("; prefill layers first, in 4 passes of up to 65536 rows, 2048 rows a batch"), "{with}");
        // (and the experts the slots kept through it, where the pool lent the pass only what it takes)
        let kept = request_summary(&event(json!({"prefill_layer_passes": 1, "prefill_layer_rows": 114688, "prefill_slots_kept": 2304})), None);
        assert!(kept.contains("2048 rows a batch, 2304 experts kept in the slots"), "{kept}");
        // (and the hidden rows it moved to the GPU and back, where the engine timed them)
        let moved = request_summary(&event(json!({"prefill_layer_passes": 16, "prefill_layer_rows": 16384, "prefill_rows_up_bytes": 491.2e9,
                                                  "prefill_rows_up_seconds": 31.04, "prefill_rows_down_bytes": 491.2e9,
                                                  "prefill_rows_down_seconds": 28.4})), None);
        assert!(moved.contains("; prefill layers first, in 16 passes of up to 16384 rows, 2048 rows a batch, hidden rows up 491.2 GB in 31.0 s \
                                and down 491.2 GB in 28.4 s"), "{moved}");
        assert_eq!(moved.lines().count(), 1);
        // (and the banks it loaded: their loads' time, the gathers and staging waits in it, and the waits for their reads)
        let banks = request_summary(&event(json!({"prefill_bank_loads": 96, "prefill_bank_load_seconds": 60.2, "prefill_bank_gather_seconds": 41.0,
                                                  "prefill_bank_staging_wait_seconds": 3.1, "prefill_bank_wait_seconds": 12.4})), None);
        assert!(banks.contains("2048 rows a batch, banks 96 loads in 60.2 s (gathers 41.0 s, staging waits 3.1 s), waited 12.4 s for their reads, \
                                not read ahead"), "{banks}");
        // (and how they were read ahead)
        let one = request_summary(&event(json!({"prefill_bank_loads": 48, "prefill_bank_load_seconds": 5.0, "prefill_bank_gather_seconds": 4.5,
                                                "prefill_bank_wait_seconds": 4.6, "prefill_bank_buffers": 1, "prefill_bank_direct": true})), None);
        assert!(one.contains("waited 4.6 s for their reads, read ahead into 1 buffer around the page cache"), "{one}");
        let four = request_summary(&event(json!({"prefill_bank_loads": 48, "prefill_bank_load_seconds": 2.0, "prefill_bank_buffers": 4,
                                                 "prefill_bank_direct": false})), None);
        assert!(four.contains("for their reads, read ahead into 4 buffers through the page cache"), "{four}");
        // (and what that was chosen by, where the engine says)
        let why = request_summary(&event(json!({"prefill_bank_loads": 48, "prefill_bank_load_seconds": 2.0, "prefill_bank_buffers": 4,
                                                "prefill_bank_direct": true, "prefill_bank_reread_bytes": 31.1e9,
                                                "prefill_bank_available_bytes": 20.5e9})), None);
        assert!(why.contains("read ahead into 4 buffers around the page cache (31.1 GB to read from the files, 20.5 GB available)"), "{why}");
        assert!(!moved.contains(", banks "), "no loads counted: no clause");
        // (the rows held in VRAM, or on the host with why)
        let held = request_summary(&event(json!({"prefill_layer_passes": 4, "prefill_layer_rows": 65536, "prefill_rows_vram": true})), None);
        assert!(held.contains("2048 rows a batch, rows held in VRAM"), "{held}");
        let host = request_summary(&event(json!({"prefill_layer_passes": 2, "prefill_layer_rows": 131072,
                                                 "prefill_rows_host_reason": "5.00 GiB of rows, 3.50 GiB of VRAM free"})), None);
        assert!(host.contains("2048 rows a batch, rows on the host (5.00 GiB of rows, 3.50 GiB of VRAM free)"), "{host}");
        // (and moving beside the compute, or why it did not)
        let beside = request_summary(&event(json!({"prefill_layer_passes": 3, "prefill_layer_rows": 16384, "prefill_rows_host_reason": "0.62 GiB of rows, 0.49 GiB of VRAM free",
                                                   "prefill_rows_overlap": true, "prefill_rows_overlap_stream_wait_seconds": 0.42,
                                                   "prefill_rows_overlap_host_wait_seconds": 0.07, "prefill_rows_up_bytes": 96.6e9,
                                                   "prefill_rows_up_seconds": 5.9, "prefill_rows_down_bytes": 96.6e9, "prefill_rows_down_seconds": 6.6})), None);
        assert!(beside.contains("rows on the host (0.62 GiB of rows, 0.49 GiB of VRAM free), copied beside the compute (it waited 0.4 s for rows to come up and 0.1 s for the last to go down), hidden rows up 96.6 GB in 5.9 s and down 96.6 GB in 6.6 s"), "{beside}");
        let not = request_summary(&event(json!({"prefill_layer_passes": 3, "prefill_layer_rows": 16384, "prefill_rows_host_reason": "0.62 GiB of rows, 0.49 GiB of VRAM free",
                                                "prefill_rows_overlap_reason": "STRAYDOG_LAYER_ROWS_OVERLAP=0"})), None);
        assert!(not.contains("rows on the host (0.62 GiB of rows, 0.49 GiB of VRAM free), not copied beside the compute (STRAYDOG_LAYER_ROWS_OVERLAP=0)"), "{not}");
        let without = request_summary(&event(json!({})), None);
        assert!(without.contains("; prefill layers first, 2048 rows a batch"), "{without}");
    }

    /// A partially resident request's line says the assist level its decode ended at, where the GPU may take the CPU's routes.
    #[test]
    fn a_partial_request_line_has_the_assist_level() {
        let detail = |assist: Value| json!({"wait_ms": 8.0, "cpu_ms": 20.0, "gpu_routes": 200.0, "cpu_routes": 180.0, "assisted_routes": 70.0,
                                            "swaps": 3.0, "slots": 900, "passes": [10, 0], "pass_ms": [70.0, 0.0], "assist": assist});
        let event = |assist: Value| json!({"event": "done", "tokens": [], "timings": {"decode_tokens_per_second": 14.0, "partial_detail": detail(assist)}});
        let with = request_summary(&event(json!(1)), None);
        assert!(with.contains("assisted 70 (level 1), swaps 3.0"), "{with}");
        let level_0 = request_summary(&event(json!(0)), None);
        assert!(level_0.contains("assisted 70 (level 0), swaps 3.0"), "{level_0}");
        // (no page-locked layer: no level to say)
        let without = request_summary(&event(Value::Null), None);
        assert!(without.contains("assisted 70, swaps 3.0"), "{without}");
    }

    /// The engine's account of the drafts a pass offers is in the log without --verbose, as its other accounts of how it chose; its other lines
    /// are not.
    #[test]
    fn the_drafts_a_pass_offers_are_said_in_the_log() {
        assert!(stays_in_the_log("Straydog drafts: 0 18.2 ms/token, 1 16.9, 2 17.4 (accepted 0.93, 0.71); keeping 1"));
        assert!(stays_in_the_log("Straydog K/V: grown ahead between requests, 40960 -> 57344 positions in 0.28 s"));
        assert!(stays_in_the_log("Straydog loop guard: a loop of 1-token blocks from token 1654 of the reply; 4 tokens let go"));
        assert!(stays_in_the_log("Straydog drafts: 0 41.0 ms/token, 1 23.8, 2 18.5, 3 16.5 (accepted 0.77, 0.56, 0.33); now 3 (was 1)"));
        assert!(stays_in_the_log("Straydog copies: 1 draft 5.9 ms/token, 3 drafts 4.8 (a pass of 2 rows 11.7, 4 rows 19.0 ms; kept 0.99); taking 3"));
        assert!(stays_in_the_log("Straydog host banks: 14 of 48 layers page-locked"));
        assert!(stays_in_the_log("PHASES device 0: 9 batches, 432 layers; stream time 5210.4 ms = 578.9 ms a batch"));
        assert!(stays_in_the_log("Straydog could not reset after a failed generation: Straydog GPU: an illegal memory access was encountered \
                                  (kernels.cpp:4374, code 700); original failure: Straydog GPU: an illegal memory access was encountered \
                                  (hybrid_slots.hpp:1200, code 700)"));
        assert!(stays_in_the_log("Straydog failure place: in the reply after 0 tokens, a prompt of 6602 tokens, 48 of 48 layers' banks locked, \
                                  GPU 0 4.71 of 5.38 GiB"));
        // (what the GPU's view of host memory held when the gather ahead made its mirror, or why it made none, and what the host tier copied)
        assert!(stays_in_the_log("Straydog gather ahead: off, no mirror of 0.72 GiB: the GPU's view of host memory holds 21.80 GiB of 23.60 GiB reservable \
                                  (budget 31.80 GiB), 2.00 GiB kept; the experts go over the bus as they do without it"));
        assert!(stays_in_the_log("Straydog host tier: 13963 experts of 48 layers to copy behind ready, 18.6 GiB, in place of 30 whole layers"));
        assert!(stays_in_the_log("PHASES   host a MoE layer (432): counts wait 0.10 ms, hints 0.20 ms, gather 9.40 ms, CPU routes 1.00 ms, settle 0.10 ms"));
        assert!(stays_in_the_log("Straydog memory at the start: free 0.8 GB, file cache 85.4 GB, available 17.7 GB, swap in use 1.4 GB"));
        assert!(stays_in_the_log("Straydog DSpark calibration on served drafts (skill 1.12, extra 0.74): slot 1: 0.9 812/861 (0.97 by calibration)"));
        // (why a picture was slow: the vision encoder on the CPU, as the GPU could not, and what the GPU took)
        assert!(stays_in_the_log("Straydog vision: on the CPU, as the GPU could not: no room for 412 MB more in this device's budget"));
        assert!(stays_in_the_log("Straydog vision: 3 image(s) on the GPU in 1.07 s (room 0.01 s, the expert pool let go, back 0.12 s)"));
        assert!(!stays_in_the_log("Straydog host paging: 4.5 GiB available; the CPU's experts are read ahead from now"));
        assert!(!stays_in_the_log("Straydog assist: 0 a layer 20.1±0.4 ms a pass, 1: 19.7±0.5; keeping 0"));
        assert!(stays_in_the_log("Straydog assist profile: decision round=2 held=0 qualified=4 chosen=4"));
        assert!(stays_in_the_log("Straydog assist profile: setter_succeeded from=0 to=4"));
        assert!(stays_in_the_log("Straydog expert reuse: 1048576 uses of decode and verify passes on the first GPU; VRAM missed 12.6%, an LRU \
                                  store of the same slots would miss 13.4%, the best possible 7.9%; by class (missed / LRU / best): 0 (layers 0-2, 400 \
                                  slots) 11.0 / 11.8 / 6.5%"));
        assert!(stays_in_the_log("Straydog row cache: 1048576 rows asked of a table of 768022850 rows of 176 B; 70.0% held, 314573 read from the \
                                  file; the cache holds 1342177 rows (225 MiB)"));
        assert!(!stays_in_the_log("some other line"));
    }

    /// A partially resident request's line gives its passes by rows up to four, the wider ones where there were some, and the drafts the engine
    /// had in force at its end where a drafter is placed (none, as with no drafter, says nothing).
    #[test]
    fn a_partial_request_line_has_the_drafts_in_force_and_the_wider_passes() {
        let detail = |passes: Value, pass_ms: Value, drafts: Value| json!({"wait_ms": 8.0, "cpu_ms": 20.0, "gpu_routes": 200.0, "cpu_routes": 180.0,
                                                                          "assisted_routes": 70.0, "swaps": 3.0, "slots": 900, "passes": passes,
                                                                          "pass_ms": pass_ms, "drafts": drafts});
        let event = |detail: Value| json!({"event": "done", "tokens": [], "timings": {"decode_tokens_per_second": 14.0, "partial_detail": detail}});
        let wide = request_summary(&event(detail(json!([12, 40, 400, 0]), json!([30.1, 41.5, 60.2, 0.0]), json!(2))), None);
        assert!(wide.contains("; passes: 12 of 1 row (30.1 ms), 40 of 2 (41.5 ms), 400 of 3 (60.2 ms); drafts in force: 2; prompt streamed"), "{wide}");
        let all = request_summary(&event(detail(json!([1, 2, 3, 4]), json!([30.0, 40.0, 50.0, 60.0]), json!(3))), None);
        assert!(all.contains("1 of 1 row (30.0 ms), 2 of 2 (40.0 ms), 3 of 3 (50.0 ms), 4 of 4 (60.0 ms); drafts in force: 3;"), "{all}");
        // (no drafter: the passes of one row, as before, and no drafts to say)
        let plain = request_summary(&event(detail(json!([463, 0, 0, 0]), json!([30.9, 0.0, 0.0, 0.0]), Value::Null)), None);
        assert!(plain.contains("; passes: 463 of 1 row (30.9 ms), 0 of 2 (0.0 ms); prompt streamed"), "{plain}");
        // (a worker that reports two counts alone: as before)
        let old = request_summary(&event(detail(json!([10, 3]), json!([20.0, 25.0]), Value::Null)), None);
        assert!(old.contains("; passes: 10 of 1 row (20.0 ms), 3 of 2 (25.0 ms); prompt streamed"), "{old}");
    }

    /// The GPU wait is followed by what the GPU's clock says of it: the layer work, and the resident experts beside the CPU; a build or
    /// path that timed none reads as before.
    #[test]
    fn a_partial_request_line_splits_the_gpu_wait_by_the_gpus_clock() {
        let detail = |layer: f64| json!({"wait_ms": 34.0, "cpu_ms": 15.0, "layer_ms": layer, "gpu_experts_ms": 1.1, "gpu_routes": 200.0,
                                         "cpu_routes": 180.0, "assisted_routes": 0.0, "swaps": 3.0, "slots": 900, "passes": [10, 0], "pass_ms": [55.0, 0.0]});
        let event = |layer: f64| json!({"event": "done", "tokens": [], "timings": {"decode_tokens_per_second": 1e3 / 55.0, "partial_detail": detail(layer)}});
        let line = request_summary(&event(14.2), None);
        assert!(line.contains("ms a token: GPU wait 34.0 (the GPU's layer work 14.2, its experts 1.1 beside the CPU), CPU 15.0, other 6.0;"), "{line}");
        let untimed = request_summary(&event(0.0), None);
        assert!(untimed.contains("ms a token: GPU wait 34.0, CPU 15.0, other 6.0;"), "{untimed}");
    }

    /// The CPU's time is followed by the engine's phases where it reports them: gate and up, the products, down with the weighted sum.
    #[test]
    fn a_partial_request_line_splits_the_cpu_by_phase() {
        let detail = |phases: Value| json!({"wait_ms": 9.3, "cpu_ms": 8.5, "cpu_phases_ms": phases, "gpu_routes": 200.0, "cpu_routes": 170.0,
                                            "assisted_routes": 110.0, "swaps": 8.8, "slots": 953, "passes": [10, 0], "pass_ms": [20.0, 0.0]});
        let event = |phases: Value| json!({"event": "done", "tokens": [], "timings": {"decode_tokens_per_second": 50.0, "partial_detail": detail(phases)}});
        let line = request_summary(&event(json!([5.9, 0.2, 2.4])), None);
        assert!(line.contains("ms a token: GPU wait 9.3, CPU 8.5 (gate and up 5.9, products 0.2, down 2.4), other 2.2;"), "{line}");
        // (no phases from the engine: the CPU's time alone, as before)
        let plain = request_summary(&event(Value::Null), None);
        assert!(plain.contains("CPU 8.5, other 2.2;"), "{plain}");
    }

    /// A partially resident request's "other" is followed by its parts when the engine timed them: the draft, the head, the first
    /// layer with the PLE, the acceptance and the commit, and what the layers spent beyond the GPU wait and the CPU. A part under 0.05 ms
    /// is left out. One parenthesis. A request with none known reads as it always did. Older metrics that named the first layer and the
    /// PLE apart still add into first/PLE.
    #[test]
    fn a_partial_request_line_breaks_other_into_its_parts() {
        let detail = |steps: Value| json!({"wait_ms": 42.0, "cpu_ms": 21.5, "gpu_routes": 200.0, "cpu_routes": 180.0, "assisted_routes": 0.0,
                                           "swaps": 3.0, "slots": 900, "passes": [10, 0], "pass_ms": [71.6, 0.0], "steps_ms": steps});
        let event = |steps: Value| json!({"event": "done", "tokens": [], "timings": {"decode_tokens_per_second": 1e3 / 71.6, "partial_detail": detail(steps)}});
        let steps = json!({"head": 2.0, "first layer": 3.0, "PLE wait": 1.0, "PLE": 0.5, "layers": 64.0});
        let line = request_summary(&event(steps.clone()), None);
        assert!(line.contains("ms a token: GPU wait 42.0, CPU 21.5, other 8.1 (head 2.0, first/PLE 4.5, in layers 0.5); routes a token:"), "{line}");
        // (a part under 0.05 ms: left out; the layers within the wait and the CPU: no part of their own)
        let small = request_summary(&event(json!({"head": 2.0, "draft": 0.04, "first layer": 0.0, "PLE wait": 1.0, "PLE": 0.0, "layers": 63.5})), None);
        assert!(small.contains("other 8.1 (head 2.0, first/PLE 1.0); routes a token:"), "{small}");
        // (a pass of drafts: the same parenthesis, draft and accept included, a part under 0.05 ms left out)
        let drafted = request_summary(&event(json!({"draft": 4.0, "head": 1.5, "first/PLE": 2.0, "accept": 0.04, "layers": 70.0})), None);
        assert!(drafted.contains("other 8.1 (draft 4.0, head 1.5, first/PLE 2.0, in layers 6.5); routes a token:"), "{drafted}");
        // (a step not timed: the line as before)
        for none in [json!({}), Value::Null] {
            let plain = request_summary(&event(none), None);
            assert!(plain.contains("other 8.1; routes a token:"), "{plain}");
        }
        // (with DS41_PROFILE the decode's phases follow as ever)
        let mut profiled = event(steps);
        profiled["timings"]["decode_profile"] = json!({"step: head": 2.1, "step: layers (first device)": 64.4});
        let line = request_summary(&profiled, None);
        assert!(line.contains("in layers 0.5); routes a token:") && line.contains("; decode phases (ms a token): step: layers (first device) 64.400, step: head 2.100"), "{line}");
    }

    /// The ready line says whether DSpark is placed, and with how many experts a stage.
    #[test]
    fn the_ready_line_names_the_placed_dspark_drafter() {
        let ready = json!({"model": "m", "quantization": "q", "context": 1, "gpu": {"name": "g"},
                           "placement": {"expert_slots": [10], "layers": [[0, 4]], "devices": [[0, 1]], "host_expert_bytes": 0,
                                         "prefill_batch_size": 4, "dspark": {"engine": 0, "resident": [87, 50, 29]}}});
        assert!(ready_summary(&ready).contains("prefill batch 4, DSpark drafter with 87/50/29 experts a stage;"), "{}", ready_summary(&ready));
        let mut plain = ready.clone();
        plain["placement"]["dspark"] = Value::Null;
        assert!(!ready_summary(&plain).contains("DSpark"));
        // (Inkling-2-Mini's placement says it with a flag: its line said "no speculation" while DSpark drafted)
        let inkling = json!({"quantization": "UD-Q8_K_XL", "context": 177204, "speculative_drafts": 0, "gpu": {"name": "g"},
                             "placement": {"dspark": true, "prefill_batch_size": null}});
        assert!(ready_summary(&inkling).contains(", DSpark drafter, ") && !ready_summary(&inkling).contains("no speculation"), "{}", ready_summary(&inkling));
        let mut without = inkling.clone();
        without["placement"]["dspark"] = json!(false);
        assert!(ready_summary(&without).contains("no speculation"), "{}", ready_summary(&without));
    }

    /// The ready line says what the placement's first choice would have needed, when the VRAM did not hold it.
    #[test]
    fn the_ready_line_says_what_the_first_placement_needed() {
        let ready = json!({"quantization": "q", "context": 1, "gpu": {"name": "g"}, "speculative_drafts": 3,
                           "placement": {"resident": true, "host_kv": true, "prefill_batch_size": 2048,
                                         "note": "K/V in VRAM, prefill batch 4096, MTP drafter would need 1.3 GiB more VRAM"}});
        assert!(ready_summary(&ready).contains(
            "K/V in host memory, prefill batch 2048 (K/V in VRAM, prefill batch 4096, MTP drafter would need 1.3 GiB more VRAM);"),
            "{}", ready_summary(&ready));
        let mut first = ready.clone();
        first["placement"]["note"] = Value::Null;
        assert!(ready_summary(&first).contains("prefill batch 2048; "), "{}", ready_summary(&first));
    }

    /// The ready line says how wide a long read's batches are where the workspaces hold more than the batch asked for, or what they lacked.
    #[test]
    fn the_ready_line_says_how_wide_a_long_reads_batches_are() {
        let ready = json!({"quantization": "q", "context": 1, "gpu": {"name": "g"}, "speculative_drafts": 3,
                           "placement": {"resident": true, "host_kv": true, "prefill_batch_size": 4096, "prefill_wide_rows": 8192, "prefill_wide_from": 16384}});
        assert!(ready_summary(&ready).contains("prefill batch 4096, up to 8192 rows from a read of 16384 new tokens; "), "{}", ready_summary(&ready));
        let mut lacking = ready.clone();
        lacking["placement"]["prefill_wide_rows"] = json!(0);
        lacking["placement"]["prefill_wide_note"] = json!("a long read's batches of 8192 rows would need 0.40 GiB more VRAM");
        assert!(ready_summary(&lacking).contains("prefill batch 4096 (a long read's batches of 8192 rows would need 0.40 GiB more VRAM); "), "{}", ready_summary(&lacking));
        let mut plain = ready.clone();
        plain["placement"]["prefill_wide_rows"] = json!(0);
        assert!(ready_summary(&plain).contains("prefill batch 4096; "), "{}", ready_summary(&plain));
    }

    /// `/props` counts DSpark's drafts as it counts MTP's: a model that drafts is not reported as one that does not.
    #[test]
    fn a_placed_dspark_drafter_is_speculation() {
        let dspark = json!({"speculative_drafts": 0, "speculation": [{"kind": "dspark", "drafts": 3, "resident": [87]}, {"kind": "lookup"}]});
        let mtp = json!({"speculative_drafts": 3, "speculation": [{"kind": "mtp", "drafts": 3}]});
        let lookup = json!({"speculative_drafts": 0, "speculation": [{"kind": "lookup"}]});
        let old = json!({"speculative_drafts": 2});
        assert_eq!([most_drafts(&dspark), most_drafts(&mtp), most_drafts(&lookup), most_drafts(&old)], [3, 3, 0, 2]);
    }

    /// A request the client named says its id first; one it did not name reads as it always did.
    #[test]
    fn the_summary_names_the_clients_request_id() {
        let event = json!({"event": "done", "usage": {"prompt_tokens": 997, "cached_tokens": 968}, "timings": {}});
        let body = |id: Option<&str>| {
            let mut fields = vec![("messages".to_string(), pyjson::Value::Array(vec![]))];
            fields.extend(id.map(|id| ("request_id".to_string(), pyjson::Value::Str(id.into()))));
            pyjson::Value::Object(fields)
        };
        let (named, plain) = (body(Some("s-41/7")), body(None));
        assert_eq!(request_summary(&event, client_request_id(&named)),
                   request_summary(&event, None).replacen("Straydog request: ", "Straydog request: id s-41/7, ", 1));
        assert!(request_summary(&event, client_request_id(&plain)).starts_with("Straydog request: prompt 997 tokens (reused 968"));
    }

    /// A request's prompt reads as its new tokens and their time, with a rate only for a prompt worth one.
    #[test]
    fn the_summary_gives_a_prompts_new_tokens_and_their_time() {
        let short = json!({"event": "done", "usage": {"prompt_tokens": 997, "cached_tokens": 968},
                           "timings": {"prefill_tokens": 29, "prefill_seconds": 0.108, "ttft_seconds": 0.11}});
        let summary = request_summary(&short, None);
        assert!(summary.contains("(reused 968 from -), new 29 in 108 ms, first token 0.11 s"), "{summary}");
        let long = json!({"event": "done", "usage": {"prompt_tokens": 20028, "cached_tokens": 0},
                          "timings": {"prefill_tokens": 20028, "prefill_seconds": 5.84, "ttft_seconds": 5.86}});
        assert!(request_summary(&long, None).contains("new 20028 in 5840 ms (3429 tok/s), first token 5.86 s"), "{}", request_summary(&long, None));
    }

    /// A request that verified drafts says how many were kept, and how many of them DSpark's.
    #[test]
    fn the_summary_counts_a_requests_drafts() {
        let event = json!({"event": "done", "timings": {"draft_tokens": 40, "accepted_drafts": 31, "decode_passes": 120,
                                                          "engine_draft_tokens": 25, "accepted_engine_drafts": 18}});
        assert!(request_summary(&event, None).contains("(31 of 40 drafts kept in 120 passes; DSpark 18 of 25)"), "{}", request_summary(&event, None));
        // (DSpark's draft runs, whatever was verified of them, by the width each was verified at)
        let event = json!({"event": "done", "timings": {"draft_tokens": 40, "accepted_drafts": 31, "decode_passes": 120,
                                                          "engine_draft_tokens": 25, "accepted_engine_drafts": 18,
                                                          "engine_draft_runs": 30, "engine_draft_widths": [7, 4, 12, 7]}});
        assert!(request_summary(&event, None).contains("DSpark 18 of 25, 30 draft runs by width 7/4/12/7)"), "{}", request_summary(&event, None));
        // (and what a draft took on average, where the engine timed them)
        let event = json!({"event": "done", "timings": {"draft_tokens": 40, "accepted_drafts": 31, "decode_passes": 120,
                                                          "engine_draft_tokens": 25, "accepted_engine_drafts": 18,
                                                          "engine_draft_runs": 30, "engine_draft_widths": [7, 4, 12, 7], "engine_draft_ms": 75.0}});
        assert!(request_summary(&event, None).contains("30 draft runs by width 7/4/12/7, 2.5 ms each)"), "{}", request_summary(&event, None));
        let none =json!({"event": "done", "timings": {"draft_tokens": 0, "accepted_drafts": 0}});
        assert!(!request_summary(&none, None).contains("drafts"));
    }

    /// The dashboard's speculative acceptance is the same stat for every worker: the drafts kept of
    /// the drafts verified, and by drafter.
    #[test]
    fn a_requests_speculation_is_counted_for_every_worker() {
        let mut activity = Activity::default();
        // a model read on demand: DSpark's drafts and prompt lookup's make up the drafts
        activity.record(&json!({"usage": {}, "timings": {"draft_tokens": 40, "accepted_drafts": 31, "engine_draft_tokens": 25, "accepted_engine_drafts": 18}}));
        // Qwen3.8: its MTP drafter's
        activity.record(&json!({"usage": {}, "timings": {"drafted_tokens": 30, "accepted_tokens": 21}}));
        // no drafts, and DSpark alone
        activity.record(&json!({"usage": {}, "timings": {"draft_tokens": 0, "accepted_drafts": 0, "engine_draft_tokens": 0}}));
        activity.record(&json!({"usage": {}, "timings": {"draft_tokens": 10, "accepted_drafts": 9, "engine_draft_tokens": 10, "accepted_engine_drafts": 9}}));
        // NemoChonk MTP and Muse-Glimmer DFlash2 report engine_drafter
        activity.record(&json!({"usage": {}, "timings": {"draft_tokens": 20, "accepted_drafts": 14, "engine_draft_tokens": 18, "accepted_engine_drafts": 13, "engine_drafter": "MTP"}}));
        activity.record(&json!({"usage": {}, "timings": {"draft_tokens": 12, "accepted_drafts": 8, "engine_draft_tokens": 12, "accepted_engine_drafts": 8, "engine_drafter": "DFlash2"}}));
        // Qwen4 / Qwen3.8 with DFlash2 reports drafted_tokens + engine_drafter: "DFlash2"
        activity.record(&json!({"usage": {}, "timings": {"drafted_tokens": 50, "accepted_tokens": 35, "engine_drafter": "DFlash2"}}));
        let seen: Vec<(Value, Value, Value)> = activity.recent.iter()
            .map(|entry| (entry["drafted_tokens"].clone(), entry["accepted_tokens"].clone(), entry["drafters"].clone())).collect();
        assert_eq!(seen[0], (json!(40), json!(31), json!([{"kind": "dspark", "drafted": 25, "accepted": 18},
                                                          {"kind": "lookup", "drafted": 15, "accepted": 13}])));
        assert_eq!(seen[1], (json!(30), json!(21), json!([{"kind": "mtp", "drafted": 30, "accepted": 21}])));
        assert_eq!(seen[2], (json!(0), json!(0), json!([])));
        assert_eq!(seen[3], (json!(10), json!(9), json!([{"kind": "dspark", "drafted": 10, "accepted": 9}])));
        assert_eq!(seen[4], (json!(20), json!(14), json!([{"kind": "mtp", "drafted": 18, "accepted": 13},
                                                          {"kind": "lookup", "drafted": 2, "accepted": 1}])));
        assert_eq!(seen[5], (json!(12), json!(8), json!([{"kind": "dflash2", "drafted": 12, "accepted": 8}])));
        assert_eq!(seen[6], (json!(50), json!(35), json!([{"kind": "dflash2", "drafted": 50, "accepted": 35}])));
    }

    /// Where a token's experts came from and how many passes a reply took are said the same way of both workers.
    #[test]
    fn a_requests_experts_and_passes_are_kept_for_every_worker() {
        let mut activity = Activity::default();
        activity.record(&json!({"usage": {}, "timings": {"decode_seconds": 2.5, "resume_seconds": 0.2,
            "partial_detail": {"gpu_routes": 300.0, "assisted_routes": 20.0, "cpu_routes": 40.0, "swaps": 3.0, "wait_ms": 8.0, "cpu_ms": 6.0, "passes": [10, 4]}}}));
        activity.record(&json!({"usage": {}, "timings": {"decode_passes": 9, "experts_per_token": {"vram": 230.0, "host": 12.0, "drive": 1.5, "cpu": 0.0},
                                                         "prefill_experts": {"vram": 5, "host": 4, "drive": 3}}}));
        // (a model without experts counts none, and a cancelled request may say nothing)
        activity.record(&json!({"usage": {}, "timings": {"decode_passes": 9, "experts_per_token": {"vram": 0.0, "host": 0.0, "drive": 0.0, "cpu": 0.0}}}));
        activity.record(&json!({"usage": {}, "timings": {}}));
        // Fully resident Qwen4 / Qwen3.8 reports `speculative_passes` (0 -> null, >0 -> count).
        activity.record(&json!({"usage": {}, "timings": {"speculative_passes": 210}}));
        activity.record(&json!({"usage": {}, "timings": {"speculative_passes": 0}}));
        let seen = |entry: usize, key: &str| activity.recent[entry][key].clone();
        assert_eq!(seen(0, "experts"), json!({"vram": 300.0, "assist": 20.0, "cpu": 40.0, "swaps": 3.0, "wait_ms": 8.0, "cpu_ms": 6.0}));
        assert_eq!((seen(0, "decode_passes"), seen(0, "decode_seconds"), seen(0, "resume_seconds")), (json!(14), json!(2.5), json!(0.2)));
        assert_eq!(seen(1, "experts"), json!({"vram": 230.0, "host": 12.0, "drive": 1.5, "cpu": 0.0}));
        assert_eq!((seen(1, "decode_passes"), seen(1, "prefill_experts")), (json!(9), json!({"vram": 5, "host": 4, "drive": 3})));
        assert_eq!((seen(2, "experts"), seen(3, "experts"), seen(3, "decode_passes")), (Value::Null, Value::Null, Value::Null));
        assert_eq!((seen(4, "decode_passes"), seen(5, "decode_passes")), (json!(210), Value::Null));
    }

    /// A worker's overview is taken off its frames: a ready frame's replaces an earlier worker's, a request's adds to it.
    #[test]
    fn an_overview_is_taken_off_the_frames() {
        let mut overview = Overview::default();
        let mut frame = json!({"event": "delta"});
        overview.take(&mut frame, false);
        assert_eq!(overview.version, 0);
        let mut ready = json!({"event": "ready", "overview": {"structure": {"layers": 2}, "experts": {"layer": [0]}, "memory": {"host": {}}}});
        overview.take(&mut ready, true);
        assert_eq!((ready, overview.version), (json!({"event": "ready"}), 1));
        let mut done = json!({"event": "done", "overview": {"experts": {"layer": [1]}, "memory": null}});
        overview.take(&mut done, false);
        assert_eq!((done, overview.version), (json!({"event": "done"}), 2));
        assert_eq!(overview.latest, json!({"structure": {"layers": 2}, "experts": {"layer": [1]}, "memory": {"host": {}}}));
        overview.take(&mut json!({"overview": {"memory": {"host": {"kv": 1}}}}), true);
        assert_eq!(overview.latest, json!({"memory": {"host": {"kv": 1}}}));
    }

    /// A frame split across writes survives a read dropped between its halves (as when a
    /// control message wins the select), and frames after it stay in step.
    #[tokio::test]
    async fn a_dropped_read_keeps_the_partial_frame() {
        let (mut worker, server) = tokio::io::duplex(64);
        let mut frames = Frames::new(BufReader::new(server));
        worker.write_all(br#"{"id":"a","event":"tok"#).await.unwrap();
        tokio::select! {
            biased;
            _ = frames.read() => panic!("half a frame read as a whole"),
            _ = tokio::time::sleep(Duration::from_millis(50)) => {}
        }
        worker.write_all(b"en\",\"text\":\"x\"}\n{\"id\":\"a\",\"event\":\"done\"}\n").await.unwrap();
        let first = frames.read().await.unwrap();
        assert_eq!(first, json!({"id": "a", "event": "token", "text": "x"}));
        assert_eq!(frames.read().await.unwrap()["event"], "done");
        drop(worker);
        assert_eq!(frames.read().await.unwrap_err(), "Straydog worker ended");
    }

    /// The failures that start the next worker without page locks: the GPU's sticky faults, not a memory refusal or a stand-in's error.
    #[test]
    fn a_gpu_fault_is_told_from_other_failures() {
        assert!(gpu_fault("Straydog reported a fatal inference error: The engine could not reset after this request failed: Straydog GPU: an \
                           illegal memory access was encountered (kernels.cpp:4374, code 700). Restart it before retrying."));
        assert!(gpu_fault("Straydog GPU: unspecified launch failure (hybrid_moe.hpp:700, code 719)"));
        assert!(gpu_fault("Straydog GPU: misaligned address (resident_moe.hpp:12, code 716)"));
        assert!(!gpu_fault("Straydog GPU: out of memory (kernels.cpp:4084, code 2)"));
        assert!(!gpu_fault("Straydog GPU: out of memory (a stand-in)"));
        assert!(!gpu_fault("Straydog generation request id mismatch"));
        assert!(!gpu_fault("Straydog GPU: the launch timed out and was terminated (kernels.cpp:700, code 702)"));
    }

    /// A worker starts without page locks and the gather ahead after a GPU fault whatever the server's environment says, and from the first where
    /// that is the default (Windows) with a switch the environment sets kept as it is; otherwise as it would.
    #[test]
    fn the_workers_start_unlocked_after_a_fault_and_where_that_is_the_default() {
        let none = |_: &str| false;
        let unlocked = vec![("STRAYDOG_LOCK_BUDGET", "0"), ("STRAYDOG_PREGATHER", "0")];
        assert_eq!(start_variables(true, false, none), unlocked);
        assert_eq!(start_variables(false, true, none), unlocked);
        assert_eq!(start_variables(false, false, none), Vec::<(&str, &str)>::new());
        // (a person who set the lock budget keeps theirs at a start, not after a fault)
        let budget = |name: &str| name == "STRAYDOG_LOCK_BUDGET";
        assert_eq!(start_variables(false, true, budget), vec![("STRAYDOG_PREGATHER", "0")]);
        assert_eq!(start_variables(true, true, budget), unlocked);
    }

    /// A warm-up state (or an error to its ask) that comes after the server stopped waiting for it is passed over by the next read,
    /// whatever that read waits for; one the server waits for is read, and so is any other frame.
    #[tokio::test]
    async fn a_late_warm_state_is_passed_over() {
        let (mut worker, server) = tokio::io::duplex(1024);
        let mut frames = Frames::new(BufReader::new(server));
        frames.late_warm_states = 1;
        worker.write_all(b"{\"id\":\"warm-state\",\"event\":\"warm_state\",\"state\":{}}\n{\"id\":\"r1\",\"event\":\"token\",\"text\":\"x\"}\n")
            .await.unwrap();
        assert_eq!(frames.read().await.unwrap()["id"], "r1");
        assert_eq!(frames.late_warm_states, 0);
        // (an ask the server waits for: its answer is read)
        worker.write_all(b"{\"id\":\"warm-state\",\"event\":\"warm_state\",\"state\":null}\n").await.unwrap();
        assert_eq!(frames.read().await.unwrap()["event"], "warm_state");
        // (a late error to such an ask goes the same way, so that the count comes back to 0 and the next ask's answer is read)
        frames.late_warm_states = 1;
        worker.write_all(b"{\"id\":\"warm-state\",\"event\":\"error\",\"message\":\"x\"}\n{\"id\":\"warm-state\",\"event\":\"warm_state\",\"state\":null}\n")
            .await.unwrap();
        assert_eq!(frames.read().await.unwrap()["event"], "warm_state");
        assert_eq!(frames.late_warm_states, 0);
        // (any other frame is read as it comes)
        frames.late_warm_states = 1;
        worker.write_all(b"{\"id\":\"r2\",\"event\":\"done\"}\n").await.unwrap();
        assert_eq!(frames.read().await.unwrap()["id"], "r2");
    }

    /// A frame cut off by the worker's end is refused, not taken as the end alone.
    #[tokio::test]
    async fn a_truncated_frame_is_invalid() {
        let (mut worker, server) = tokio::io::duplex(64);
        let mut frames = Frames::new(BufReader::new(server));
        worker.write_all(br#"{"id":"a""#).await.unwrap();
        drop(worker);
        assert_eq!(frames.read().await.unwrap_err(), "Straydog worker sent an invalid frame");
    }

    /// `SEND_PATIENCE` only counts while unsent events are queued for a slow client; a long quiet
    /// prefill never cancels the job, while zero consumption past patience or > 4 MiB buffered
    /// cancels only that job.
    #[tokio::test]
    async fn send_patience_only_ticks_with_unsent_bytes_and_caps_at_4_mib() {
        let patience = Duration::from_millis(80);
        // Case 1: quiet for 2x patience (no unsent events) -> NOT cancelled.
        let (client_tx, mut client_rx) = mpsc::channel(1);
        let (ctrl_tx, mut ctrl_rx) = mpsc::unbounded_channel();
        let fwd = spawn_job_forwarder_with_patience("j1".into(), client_tx, ctrl_tx, patience);
        tokio::time::sleep(Duration::from_millis(160)).await;
        assert!(ctrl_rx.try_recv().is_err(), "quiet prefill must not trigger SEND_PATIENCE");

        // Fill channel (cap 1) + queue 1 unsent event -> after patience expires, cancelled.
        fwd.send(json!({"event": "delta", "content": "a"})).unwrap();
        fwd.send(json!({"event": "delta", "content": "b"})).unwrap();
        let cancelled = tokio::time::timeout(Duration::from_secs(2), ctrl_rx.recv()).await.unwrap();
        assert!(matches!(cancelled, Some(Control::Cancel(id)) if id == "j1"));
        assert!(client_rx.recv().await.is_some());

        // Case 2: > 4 MiB unsent bytes cancels immediately.
        let (client_tx2, _client_rx2) = mpsc::channel(1);
        let (ctrl_tx2, mut ctrl_rx2) = mpsc::unbounded_channel();
        let fwd2 = spawn_job_forwarder_with_patience("j2".into(), client_tx2, ctrl_tx2, Duration::from_secs(30));
        let big = "x".repeat(2 << 20);
        fwd2.send(json!({"event": "delta", "content": big})).unwrap();
        fwd2.send(json!({"event": "delta", "content": big})).unwrap();
        fwd2.send(json!({"event": "delta", "content": big})).unwrap();
        fwd2.send(json!({"event": "delta", "content": big})).unwrap();
        let cancelled = tokio::time::timeout(Duration::from_secs(1), ctrl_rx2.recv()).await.unwrap();
        assert!(matches!(cancelled, Some(Control::Cancel(id)) if id == "j2"));
    }

    /// Regression test (P0-1 & P1-5): awaiting `send_with_body_tracked` guarantees every chunk of
    /// a multi-chunk (> 4 MiB) `prefix` state reaches the worker BEFORE the first `chat` frame,
    /// and `abort_bulk` emits an `abort: true` frame mid-transfer when a bulk transfer is cancelled.
    #[tokio::test]
    async fn multi_chunk_prefix_completes_before_chat_and_abort_bulk_stops_transfer() {
        let (writer_end, reader_end) = tokio::io::duplex(64 * 1024);
        let (urgent_tx, urgent_rx) = mpsc::unbounded_channel::<UrgentWrite>();
        let (bulk_tx, bulk_rx) = mpsc::unbounded_channel::<BulkWrite>();
        let writer_task = tokio::spawn(run_stdin_writer(writer_end, urgent_rx, bulk_rx));
        let handle = WriterHandle { urgent: urgent_tx, bulk: bulk_tx };

        let payload = vec![0xABu8; crate::frames::CHUNK_BYTES * 2 + 512];
        let prefix_header = frame(vec![
            ("id", pyjson::Value::Str("prefix".into())),
            ("command", pyjson::Value::Str("prefix".into())),
        ]);
        let prefix_done = handle
            .send_with_body_tracked(&prefix_header, payload.clone(), Some("prefix".into()))
            .unwrap();

        // Spawn reader concurrently so duplex buffer never fills.
        let reader_task = tokio::spawn(async move {
            let mut frames = Frames::new(BufReader::new(reader_end));
            let mut seen = Vec::new();
            let mut assembler = crate::frames::ChunkAssembler::new();
            let mut prefix_assembled = None;
            loop {
                let Ok(header) = frames.read().await else { break };
                let cmd = header["command"].as_str().unwrap_or("").to_string();
                if cmd == "prefix" || cmd == "conversation" {
                    let ch = crate::frames::ChunkHeader::from_json(&header).unwrap();
                    let bytes = if ch.bytes > 0 {
                        crate::frames::read_body_async(&mut frames.reader, ch.bytes).await.unwrap()
                    } else {
                        Vec::new()
                    };
                    seen.push((cmd.clone(), ch.seq, ch.eof, ch.abort, ch.total_bytes));
                    let key = header["id"].as_str().unwrap_or("").to_string();
                    if let Some(done) = assembler.push(&key, ch, bytes, None, Instant::now()).unwrap() {
                        if cmd == "prefix" {
                            prefix_assembled = Some(done);
                        }
                    }
                } else {
                    seen.push((cmd, 0, true, false, None));
                }
            }
            (seen, prefix_assembled)
        });

        // Wait for tracked prefix completion before sending chat (exact P0-1 ordering contract).
        prefix_done.await.unwrap();
        let chat_frame = frame(vec![
            ("id", pyjson::Value::Str("chat-1".into())),
            ("command", pyjson::Value::Str("chat".into())),
        ]);
        handle.send(&chat_frame).unwrap();

        // Also verify abort_bulk removes a queued bulk transfer before completion.
        let conv_header = frame(vec![
            ("id", pyjson::Value::Str("kept-state".into())),
            ("command", pyjson::Value::Str("conversation".into())),
        ]);
        let conv_done = handle
            .send_with_body_tracked(&conv_header, vec![1u8; crate::frames::CHUNK_BYTES * 3], Some("job-x".into()))
            .unwrap();
        handle.abort_bulk("job-x", "cancelled");
        conv_done.await.unwrap();

        drop(handle);
        writer_task.await.unwrap();
        let (seen, prefix_assembled) = reader_task.await.unwrap();

        let chat_pos = seen.iter().position(|(c, ..)| c == "chat").expect("chat delivered");
        let prefix_eof_pos = seen
            .iter()
            .position(|(c, _, eof, ..)| c == "prefix" && *eof)
            .expect("prefix eof delivered");
        assert!(prefix_eof_pos < chat_pos, "all prefix chunks must precede chat: {seen:?}");
        assert_eq!(seen[0].4, Some(payload.len() as u64), "chunk 0 must advertise total_bytes");
        match prefix_assembled {
            Some(crate::frames::Assembled::Complete { data, .. }) => assert_eq!(data, payload),
            other => panic!("expected complete prefix payload, got {other:?}"),
        }
        // Conversation transfer was either dropped before chunk 0 or terminated with abort: true (never full 3 chunks).
        let conv_eof_non_abort = seen.iter().any(|(c, _, eof, abort, _)| c == "conversation" && *eof && !*abort);
        assert!(!conv_eof_non_abort, "aborted conversation transfer must not complete normally: {seen:?}");
    }

    #[test]
    fn activity_observe_uses_fresh_prefill_excluding_cached_reuse() {
        let mut activity = Activity::default();
        let past = Instant::now() - Duration::from_millis(100);
        // 1. Mostly cached prompt: 20,000 reused + 29 fresh (< 256) must NOT emit a prefill bar.
        activity.live.push(Live {
            id: "cached-short".into(),
            started: past,
            prefill: (0, 0),
            prefill_cached: None,
            tokens: 0,
            first_token: None,
        });
        activity.observe_event("cached-short", "progress", &json!({"done": 20029, "total": 20029, "cached": 20000}));
        activity.observe_event("cached-short", "delta", &json!({"tokens": 1}));
        assert!(activity.completed_prefills.is_empty(), "fresh=29 (<256) must not record prefill: {:?}", activity.completed_prefills);

        // 2. Partial cache reuse with 1,000 fresh tokens: rate must reflect 1,000 (not 21,000).
        activity.live.push(Live {
            id: "cached-fresh".into(),
            started: past,
            prefill: (0, 0),
            prefill_cached: None,
            tokens: 0,
            first_token: None,
        });
        activity.observe_event("cached-fresh", "progress", &json!({"done": 21000, "total": 21000, "cached": 20000}));
        activity.observe_event("cached-fresh", "delta", &json!({"tokens": 1}));
        assert_eq!(activity.completed_prefills.len(), 1);
        let (_, id, rate) = &activity.completed_prefills[0];
        assert_eq!(id, "cached-fresh");
        // 1,000 tokens over ~0.1s is ~10,000 tok/s (never ~210,000 tok/s from total=21,000).
        assert!(*rate > 1_000.0 && *rate < 50_000.0, "expected fresh-based rate (~10k tok/s), got {rate}");

        // 3. Progress without `cached` field (legacy caller) must not fabricate a spike.
        activity.live.push(Live {
            id: "legacy".into(),
            started: past,
            prefill: (0, 0),
            prefill_cached: None,
            tokens: 0,
            first_token: None,
        });
        activity.observe_event("legacy", "progress", &json!({"done": 5000, "total": 5000}));
        activity.observe_event("legacy", "delta", &json!({"tokens": 1}));
        assert_eq!(activity.completed_prefills.len(), 1, "unreported cached count must not record prefill");
    }
}
