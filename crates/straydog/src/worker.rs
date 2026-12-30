//! `straydog worker`: the isolated engine process behind the server's private pipes.
//!
//! It opens no network listener and never executes tools. Requests arrive as JSON lines on
//! stdin; events leave as JSON lines on stdout. One generation runs at a time on its own
//! thread, so a cancellation is read while it runs. Every model byte is authenticated first.

use std::collections::{BTreeMap, HashMap, VecDeque};
use std::io::{BufRead, Read, Write};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicUsize, Ordering};
use std::sync::{mpsc, Arc, Condvar, Mutex, Weak};
use std::time::{Duration, Instant};

use crate::behind;
use crate::images;

use clap::Args;
use serde_json::{json, Value};
use straydog_engine::chat::{self, ChatTemplate};
use straydog_engine::constraint::Constraint;
use straydog_engine::reply::THINK_CLOSE;

use crate::loop_guard::{self, LoopGuard, Seen};
use straydog_engine::arch::served::{
    ParallelMode, StepBudget, StepOutcome, StepPhase, DEFAULT_DECODE_QUANTUM,
};
use straydog_engine::group::{Group, SplitMode};
use straydog_engine::model::{routed, Model, QwenTask, Settings, WarmStart, END_TOKENS};
use straydog_engine::pyjson;
use straydog_engine::qwen_vision::{Encoder, ImageSpan};
use straydog_engine::routes::{self, Routes};
use straydog_engine::sampling::Sampling;
use straydog_engine::text::{Text, TextError};
use straydog_engine::weights::Weights;

/// A token's text for the reply: the template's `</think>` (its one added token, `close`) is never the reply's text. The first of a
/// reply that reasons ends the reasoning (the caller marks the place); one the model writes again after that, or in a reply that does
/// not reason, is dropped as well, where it went out as text ("Hello! It's great to meet you.</think>He", DeepSeek-V4.1, 11-24). The same characters
/// written as ordinary tokens (a reasoning that quotes the tag) are other tokens and stay.
/// A tool call's opening and closing tokens in Qwen's templates: the loop guard reads none of what is between them (a file written
/// may repeat itself).
const TOOL_OPEN: &str = "<tool_call>";
const TOOL_CLOSE: &str = "</tool_call>";
/// The loop that ends a reply: the third.
pub(crate) const LOOPS_ENDING: usize = 3;

/// Whether the loop guard reads the replies: STRAYDOG_LOOP_GUARD=0 turns it off (a measurement's other side).
pub(crate) fn loop_guarding() -> bool {
    std::env::var("STRAYDOG_LOOP_GUARD").map_or(true, |value| value != "0")
}

/// After `reply`'s tokens: whether it still reasons (a reasoning closed by `close`), and whether it is inside a tool call.
fn reply_places(reply: &[u32], close: Option<u32>, open: Option<u32>, end: Option<u32>) -> (bool, bool) {
    let reasoning = close.is_some_and(|close| !reply.contains(&close));
    let in_tool = open.is_some_and(|open| reply.iter().rposition(|&token| token == open)
        .is_some_and(|at| end.is_none_or(|end| !reply[at..].contains(&end))));
    (reasoning, in_tool)
}

pub(crate) fn reply_text(delta: String, token: u32, close: Option<u32>) -> String {
    if close == Some(token) { delta.strip_suffix(THINK_CLOSE).map(str::to_string).unwrap_or(delta) } else { delta }
}

/// The largest frame either way: any request body the API takes ([`straydog_api::BODY_LIMIT`])
/// with room for the frame around it. At 16 MiB a conversation's tenth screenshot (a 64 MiB body
/// was taken) failed the runtime, and the server stopped serving.
pub const FRAME_BYTES: usize = straydog_api::BODY_LIMIT + (16 << 20);

/// What the runtime passes to its worker (not a public command line).
#[derive(Debug, Clone, Args)]
pub struct WorkerArgs {
    #[arg(long)]
    pub model: PathBuf,
    /// The bundle's three labels ([`straydog_engine::bundle::Id`]).
    #[arg(long)]
    pub model_name: String,
    #[arg(long)]
    pub provider: String,
    #[arg(long)]
    pub quant: String,
    #[arg(long)]
    pub drafter: Option<PathBuf>,
    /// Qwen3.8's vision encoder and projector.
    #[arg(long)]
    pub mmproj: Option<PathBuf>,
    /// LoRA adapters (Muse-Glimmer and `qwen4exp`), each with its strength in `lora_strength` at the same place.
    #[arg(long)]
    pub lora: Vec<PathBuf>,
    #[arg(long, allow_hyphen_values = true)]
    pub lora_strength: Vec<f32>,
    #[arg(long, default_value_t = 0)]
    pub speculative: usize,
    /// No drafter of any kind (draft_max = 0 given): a bundle's DSpark drafter is left out too.
    #[arg(long)]
    pub no_drafts: bool,
    #[arg(long, value_delimiter = ',', default_value = "0")]
    pub devices: Vec<usize>,
    #[arg(long, default_value = "experts")]
    pub split_mode: String,
    #[arg(long)]
    pub context: usize,
    /// Each GPU's VRAM budget in bytes (comma separated, one per device), or auto.
    #[arg(long)]
    pub vram_bytes: String,
    #[arg(long)]
    pub state_ram_bytes: u64,
    /// Tokens a prefill pass takes, or auto (from the budgets).
    #[arg(long)]
    pub prefill_batch_size: String,
    /// Bytes of the row cache of the PLE and Engram tables (0: rows through the page cache) [default:
    /// the default budget, and for Qwen3.8's PLE table as much as the host memory leaves].
    #[arg(long)]
    pub row_cache_bytes: Option<u64>,
    #[arg(long, default_value = "fp16")]
    pub gemm: String,
    #[arg(long, default_value_t = 2)]
    pub gemm_min_batch: u64,
    /// Host memory available to the worker (its cgroup limits are invisible inside isolation).
    #[arg(long, default_value_t = 0)]
    pub host_memory_bytes: u64,
    /// Parent cgroup counters, exposed read-only for a live prefetch budget inside isolation.
    #[arg(long = "host-memory-limit-file", hide = true)]
    pub host_memory_limit_files: Vec<PathBuf>,
    /// Straydog's data directory: the shards' verity trees (read only).
    #[arg(long)]
    pub data_dir: Option<PathBuf>,
    /// The marks kept beside the trees, NAME=MARK, as the server read them: the files a start reads unhashed where each is still as marked.
    #[arg(long = "file-mark", hide = true)]
    pub file_marks: Vec<String>,
    /// The routed experts' host tier of a bundle read on demand [default: planned from host memory].
    #[arg(long)]
    pub host_expert_bytes: Option<u64>,
    /// Concurrent request execution mode: `1`, `auto`, or explicit `N` (2..=16).
    #[arg(long, default_value = "1")]
    pub parallel: String,
}

struct BulkTransfer {
    header: Value,
    body: Arc<Vec<u8>>,
    offset: usize,
    seq: u64,
}

#[derive(Default)]
struct OutQueue {
    urgent: VecDeque<Vec<u8>>,
    bulk: VecDeque<BulkTransfer>,
    closed: bool,
}

struct OutInner {
    queue: Mutex<OutQueue>,
    cv: Condvar,
    writer: Mutex<Option<std::thread::JoinHandle<()>>>,
}

/// Frames go to stdout whole from a dedicated writer thread so producers never block on pipe
/// backpressure and large binary state transfers (4 MiB chunks) never stall `delta`/`done`/
/// `heartbeat` frames by more than one chunk.
#[derive(Clone)]
pub(crate) struct Output(Arc<OutInner>);

impl Output {
    /// Start the dedicated stdout writer thread.
    pub(crate) fn to_stdout() -> Self {
        let inner = Arc::new(OutInner {
            queue: Mutex::new(OutQueue::default()),
            cv: Condvar::new(),
            writer: Mutex::new(None),
        });
        let bg = Arc::clone(&inner);
        let handle = std::thread::Builder::new()
            .name("straydog-stdout".into())
            .spawn(move || {
                let stdout = std::io::stdout();
                let mut out = stdout.lock();
                loop {
                    let next = {
                        let mut q = bg.queue.lock().unwrap_or_else(|p| p.into_inner());
                        loop {
                            if let Some(line) = q.urgent.pop_front() {
                                break Some(Ok(line));
                            }
                            if let Some(front) = q.bulk.front_mut() {
                                let seq = front.seq;
                                let offset = front.offset;
                                let end = (offset + crate::frames::CHUNK_BYTES).min(front.body.len());
                                let eof = end >= front.body.len();
                                let body = Arc::clone(&front.body);
                                let total_bytes = if seq == 0 { Some(body.len() as u64) } else { None };
                                let header = front.header.clone();
                                if eof {
                                    q.bulk.pop_front();
                                } else {
                                    front.offset = end;
                                    front.seq += 1;
                                }
                                break Some(Err((header, seq, eof, body, offset, end, total_bytes)));
                            }
                            if q.closed {
                                break None;
                            }
                            q = bg.cv.wait(q).unwrap_or_else(|p| p.into_inner());
                        }
                    };
                    match next {
                        Some(Ok(line)) => {
                            // A closed pipe means the server is gone; stdin EOF ends the worker.
                            let _ = out.write_all(&line).and_then(|()| out.flush());
                        }
                        Some(Err((header, seq, eof, body, offset, end, total_bytes))) => {
                            let _ = crate::frames::write_chunk_with_total(
                                &mut out,
                                &header,
                                seq,
                                eof,
                                &body[offset..end],
                                total_bytes,
                            );
                        }
                        None => break,
                    }
                }
            })
            .expect("spawn straydog-stdout writer thread");
        *inner.writer.lock().unwrap() = Some(handle);
        Output(inner)
    }

    #[cfg(test)]
    pub(crate) fn for_test_sink(sink: Arc<Mutex<Vec<u8>>>) -> Self {
        let inner = Arc::new(OutInner {
            queue: Mutex::new(OutQueue::default()),
            cv: Condvar::new(),
            writer: Mutex::new(None),
        });
        let bg = Arc::clone(&inner);
        let handle = std::thread::Builder::new()
            .name("straydog-stdout-test".into())
            .spawn(move || loop {
                let next = {
                    let mut q = bg.queue.lock().unwrap_or_else(|p| p.into_inner());
                    loop {
                        if let Some(line) = q.urgent.pop_front() {
                            break Some(Ok(line));
                        }
                        if let Some(front) = q.bulk.front_mut() {
                            let seq = front.seq;
                            let offset = front.offset;
                            let end = (offset + crate::frames::CHUNK_BYTES).min(front.body.len());
                            let eof = end >= front.body.len();
                            let body = Arc::clone(&front.body);
                            let total_bytes = if seq == 0 { Some(body.len() as u64) } else { None };
                            let header = front.header.clone();
                            if eof {
                                q.bulk.pop_front();
                            } else {
                                front.offset = end;
                                front.seq += 1;
                            }
                            break Some(Err((header, seq, eof, body, offset, end, total_bytes)));
                        }
                        if q.closed {
                            break None;
                        }
                        q = bg.cv.wait(q).unwrap_or_else(|p| p.into_inner());
                    }
                };
                match next {
                    Some(Ok(line)) => {
                        let _ = sink.lock().unwrap().write_all(&line);
                    }
                    Some(Err((header, seq, eof, body, offset, end, total_bytes))) => {
                        let mut buf = sink.lock().unwrap();
                        let _ = crate::frames::write_chunk_with_total(
                            &mut *buf,
                            &header,
                            seq,
                            eof,
                            &body[offset..end],
                            total_bytes,
                        );
                    }
                    None => break,
                }
            })
            .expect("spawn test stdout writer");
        *inner.writer.lock().unwrap() = Some(handle);
        Output(inner)
    }

    pub(crate) fn send(&self, frame: &Value) {
        let mut line = serde_json::to_vec(frame).expect("frames serialize");
        if line.len() > FRAME_BYTES {
            line = serde_json::to_vec(&json!({"id": frame["id"], "event": "error", "fatal": false,
                                              "message": "Straydog response exceeds the IPC frame limit"}))
                .unwrap();
        }
        line.push(b'\n');
        let mut q = self.0.queue.lock().unwrap_or_else(|p| p.into_inner());
        q.urgent.push_back(line);
        self.0.cv.notify_one();
    }

    /// A frame that carries bytes ([`crate::frames`]): takes ownership of `body` (zero-copy) and
    /// streams it in 4 MiB chunks outside the queue lock so urgent control/delta frames interleave
    /// between chunks without blocking on large allocations or copies.
    pub(crate) fn send_with_body(&self, frame: &Value, body: Vec<u8>) {
        let transfer = BulkTransfer {
            header: frame.clone(),
            body: Arc::new(body),
            offset: 0,
            seq: 0,
        };
        let mut q = self.0.queue.lock().unwrap_or_else(|p| p.into_inner());
        q.bulk.push_back(transfer);
        self.0.cv.notify_one();
    }

    /// Flush every queued frame and join the dedicated writer thread.
    pub(crate) fn finish(&self) {
        {
            let mut q = self.0.queue.lock().unwrap_or_else(|p| p.into_inner());
            q.closed = true;
            self.0.cv.notify_all();
        }
        if let Some(handle) = self.0.writer.lock().unwrap_or_else(|p| p.into_inner()).take() {
            let _ = handle.join();
        }
    }
}

/// Startup progress before `ready`: each stage change at once, then a few frames per second.
struct Loading {
    output: Output,
    last: Mutex<(String, Instant)>,
}

impl Loading {
    fn report(&self, stage: &str, done: u64, total: u64) {
        let mut last = self.last.lock().unwrap();
        if last.0 == stage && last.1.elapsed().as_secs_f64() < 0.25 && done < total {
            return;
        }
        *last = (stage.to_string(), Instant::now());
        self.output.send(&json!({"event": "loading", "stage": stage, "done": done, "total": total}));
    }
}

struct Engine {
    model: Model,
    template: ChatTemplate,
    /// The vision encoder, or why images are refused.
    vision: Result<Encoder, String>,
    /// The rows of the images encoded last (by their bytes' digest), newest last: a conversation sends its images
    /// again with every turn.
    encoded: Vec<([u8; 32], Arc<Vec<f32>>, (usize, usize))>,
    /// The route counts of the runs before this one, from the warm-up state it started with (a partially resident model's: [`straydog_engine::routes`]).
    earlier: Option<Routes>,
    /// The draft widths that state kept, by placement, which the next state keeps beside this placement's own ([`routes::with_drafts`]).
    earlier_drafts: BTreeMap<String, u64>,
    /// This placement's key in those ([`placement_key`]).
    placement: String,
    /// The requests this run has begun: a warm start's slot fill ends with the first ([`fill_slots`]).
    requests: u64,
    /// The handle the request loop shares, for a locking that memory freed since the start allows ([`Engine::lock_more`]).
    me: Weak<Mutex<Engine>>,
    /// The GPUs' budgets were `auto`: GPU memory freed since the start is taken too ([`Engine::more_vram`]).
    #[cfg(not(windows))]
    vram_auto: bool,
    #[cfg(windows)]
    vram_limits: Vec<Option<VramLimit>>,
    /// Original per-device ceilings for explicit budgets, independent of pressure cooldowns.
    #[cfg(windows)]
    vram_caps: Option<Vec<u64>>,
    /// Failed explicit growth attempts keep their measured headroom requirement across budget cooldowns.
    #[cfg(windows)]
    vram_growth_holds: Vec<Option<VramGrowthHold>>,
    /// The budget a GPU wait timeout lowered each GPU to: its budget grows no further in this run ([`held_growth`]).
    #[cfg(windows)]
    vram_timed_out: Vec<Option<u64>>,
    #[cfg(windows)]
    vram_poison: ExplicitVramPoison,
}

/// Bytes of image rows kept for the turns after ([`Engine::encoded`]): about 40 full screens (1440x900 is 1260 rows of 2560 values).
const ENCODED_BYTES: usize = 512 << 20;

/// The positions past the held sequence that the K/V is grown to hold between requests ([`straydog_engine::model::Model::grow_kv_ahead`]):
/// an agent's follow-up and its reply (an RTX 5070 Ti's four-turn job: follow-ups of up to 11,248 new tokens, 18,398 once, replies of up to 1,750).
const KV_AHEAD: usize = 16_384;

/// What a model's images are refused with when it has no encoder file.
const NO_VISION_FILE: &str = "its vision encoder file is not beside it: `straydog setup` fetches it, or give --mmproj FILE";

/// A loaded model as the request loop drives it: one request at a time, and a reset after a
/// failed one.
pub(crate) trait Served: Send {
    fn run(&mut self, text: &Arc<Text>, output: &Output, id: &str, body: &pyjson::Value, cancel: &Arc<AtomicBool>,
           started: Instant) -> Result<Value, Failure>;
    fn reset(&mut self) -> Result<(), String>;
    /// After a request's last frame was sent, if the engine is still free: what the engine does between requests.
    fn after_request(&mut self) {}

    /// What a later start warms up with (the expert store's contents), or null.
    fn warm_state(&mut self) -> Result<Value, String> {
        Ok(Value::Null)
    }

    /// What the dashboard shows of the model beside its speed, as it is now ([`straydog_engine::overview`]), or null.
    fn overview(&mut self) -> Value {
        Value::Null
    }

    /// Warm up with an earlier run's state, in the background, never ahead of a request.
    fn warm(&mut self, _state: &Value) -> Result<(), String> {
        Ok(())
    }

    /// The state of the system block the held sequence began with, as bytes, and what names it (its tokens and their digest): none when the
    /// model keeps none. When `digest` is given, only a root matching that digest is returned.
    fn prefix_state(&mut self, _digest: Option<&str>) -> Result<Option<(Value, Vec<u8>)>, String> {
        Ok(None)
    }

    /// The state of the conversation the held sequence is, at the place its last reply began, as bytes, and what names it: none when the model keeps
    /// none or holds no conversation worth keeping. `limit` is the most bytes the server has room for: a state over it is no state given, and the
    /// reason is the error.
    fn conversation_state(&mut self, _limit: u64) -> Result<Option<(Value, Vec<u8>)>, String> {
        Ok(None)
    }

    /// Take a system block's state an earlier run saved, in the background, never ahead of a request. `read_seconds` is what the server
    /// spent getting it, `arrived` when its frame began.
    fn prefix_in_background(_engine: &Arc<Mutex<Self>>, _state: Vec<u8>, _read_seconds: f64, _arrived: Instant)
    where
        Self: Sized + 'static,
    {
    }

    /// [`Served::warm`] for a model whose warm-up steps run on a thread of their own, each under the engine's lock (`engine` is the handle the request loop
    /// shares: a request that comes meanwhile waits for one step at most).
    fn warm_in_background(engine: &Arc<Mutex<Self>>, state: &Value) -> Result<(), String>
    where
        Self: Sized + 'static,
    {
        engine.lock().unwrap().warm(state)
    }
}

impl Served for Engine {
    fn run(&mut self, text: &Arc<Text>, output: &Output, id: &str, body: &pyjson::Value, cancel: &Arc<AtomicBool>,
           started: Instant) -> Result<Value, Failure> {
        self.vram_ready().map_err(|message| engine_lost(format!("{message}. Restart the worker before retrying.")))?;
        self.requests += 1;
        // (while it runs, the locking behind "ready" checks its banks on a quarter of the cores, not all of them)
        let _running = straydog_engine::banks::RequestRunning::begin();
        self.more_vram(false, "request").map_err(|message| engine_failed(message, "adjusting the GPU memory budget"))?;
        let result = run(self, text, output, id, body, cancel, started);
        #[cfg(windows)]
        if let Err(error) = &result {
            if !error.fatal && error.message.ends_with(straydog_engine::gpu::HYBRID_WAIT_RECOVERED) {
                let lowered = self.backoff_vram().map_err(|message| engine_failed(message, "reducing the GPU memory budget after a wait timeout"))?;
                return Err(session_lost(if lowered {
                    "The GPU wait exceeded its limit. The memory budget was lowered and this request was stopped. You can retry with the next request."
                } else {
                    "The GPU wait exceeded its limit and this request was stopped. The GPU state was reset; you can retry with the next request."
                }));
            }
        }
        result
    }

    fn reset(&mut self) -> Result<(), String> {
        self.vram_ready()?;
        self.model.reset()
    }

    /// Memory freed since the start: GPU memory to the expert slots, host memory to more page-locked layers.
    fn after_request(&mut self) {
        if self.vram_ready().is_err() { return; }
        let adjusted = self.more_vram(true, "after_request");
        #[cfg(windows)]
        let permitted = self.vram_poison.after_request(self.vram_caps.is_some(), &adjusted, || ());
        if let Err(error) = adjusted { eprintln!("WARN Straydog VRAM: {error}"); }
        #[cfg(windows)]
        if permitted.is_err() { return; }
        // (the K/V grown now where the held sequence nears its capacity, while the client runs its tools, not at the next request's start)
        match self.model.grow_kv_ahead(KV_AHEAD) {
            Ok(Some((before, after, seconds))) => eprintln!("Straydog K/V: grown ahead between requests, {before} -> {after} positions in {seconds:.2} s"),
            Ok(None) => {}
            Err(error) => eprintln!("WARN Straydog K/V: not grown ahead: {error}"),
        }
        self.lock_more();
    }

    fn overview(&mut self) -> Value {
        self.model.overview(false)
    }

    /// A partially resident model's route counts: the earlier runs' aged by what this one adds, and its own; and the draft widths by placement: the
    /// earlier state's, with this placement's set to the width in force once the passes have chosen it (before, its earlier one stays). Null for a model
    /// that holds all its experts, and before any route was counted.
    fn warm_state(&mut self) -> Result<Value, String> {
        self.vram_ready()?;
        if !self.model.partial {
            return Ok(Value::Null);
        }
        let run = self.model.route_counts()?;
        let (layers, experts) = routed(self.model.shape());
        let earlier = self.earlier.clone().unwrap_or_else(|| Routes::new(layers, experts));
        let kept = earlier.aged_with(&run);
        if kept.total() == 0 {
            return Ok(Value::Null);
        }
        Ok(routes::with_drafts(kept.to_state(), &self.earlier_drafts, &self.placement, self.model.chosen_drafts()))
    }

    fn prefix_state(&mut self, digest: Option<&str>) -> Result<Option<(Value, Vec<u8>)>, String> {
        self.vram_ready()?;
        Ok(self
            .model
            .export_prefix()?
            .filter(|prefix| digest.is_none_or(|want| prefix.digest == want))
            .map(|prefix| (json!({"tokens": prefix.tokens, "digest": prefix.digest}), prefix.bytes)))
    }

    fn conversation_state(&mut self, limit: u64) -> Result<Option<(Value, Vec<u8>)>, String> {
        self.vram_ready()?;
        let Some((tokens, size)) = self.model.conversation_size() else { return Ok(None) };
        if size > limit {
            return Err(format!("the state of {tokens} tokens is {} MB, and there is room for {} MB", size >> 20, limit >> 20));
        }
        Ok(self.model.export_conversation()?.map(|state| (json!({"tokens": state.tokens, "digest": state.digest}), state.bytes)))
    }

    fn prefix_in_background(engine: &Arc<Mutex<Engine>>, state: Vec<u8>, read_seconds: f64, arrived: Instant) {
        let tokens = match straydog_engine::prefix::parse(&state) {
            Ok(parsed) => straydog_engine::prefix::tokens_of(parsed.payload, parsed.tokens),
            Err(message) => return eprintln!("Straydog prefix: not restored ({message})"),
        };
        let state = Arc::new(state);
        *pending_prefix() = Some(PendingPrefix { state: state.clone(), tokens, read_seconds, arrived });
        let weak = Arc::downgrade(engine);
        let spawned = std::thread::Builder::new().name("straydog-prefix".into()).spawn(move || restore_prefix(&weak, &state, read_seconds, arrived));
        if let Err(error) = spawned {
            eprintln!("Straydog prefix: not restored ({error})");
        }
    }

    fn warm_in_background(engine: &Arc<Mutex<Engine>>, state: &Value) -> Result<(), String> {
        // The warm-up holds the engine for its passes, and the request loop that is asking must go on reading: the thread behind "ready" begins
        // the warm start when the warm-up is over, as it was when the warm-up came before "ready".
        if behind::hold_warm_start(state) {
            return Ok(());
        }
        begin_warm_start(engine, state)
    }
}

/// The first step of a warm start under the engine's lock, then its background work on a thread of its own ([`warm_start`]).
fn begin_warm_start(engine: &Arc<Mutex<Engine>>, state: &Value) -> Result<(), String> {
    let began = Instant::now();
    let (start, requests) = {
        let mut engine = engine.lock().unwrap();
        match engine.warm_begin(state)? {
            Some(start) => (start, engine.requests),
            None => return Ok(()),
        }
    };
    spawn_warm_start(&Arc::downgrade(engine), start, requests, began)
}

/// The background work of a warm start whose first step is done ([`Engine::warm_begin`]).
fn spawn_warm_start(engine: &Weak<Mutex<Engine>>, start: WarmStart, requests: u64, began: Instant) -> Result<(), String> {
    let weak = engine.clone();
    std::thread::Builder::new().name("straydog-warm".into()).spawn(move || warm_start(&weak, start, requests, began))
        .map(drop).map_err(|exc| exc.to_string())
}

/// Swaps one step of a warm start's slot fill may issue (about 64 MB of experts at IQ1_M, which the device's copy thread issues without the engine's
/// compute thread waiting), and the pause between steps that lets a request take the engine.
const WARM_SWAPS: u64 = 64;
const WARM_PAUSE: Duration = Duration::from_millis(2);
/// How long a step waits for the engine before it takes it to be a request's.
const WARM_PATIENCE: Duration = Duration::from_millis(100);
/// The longest the slot fill goes on: it ends when the slots hold what the scores want, well within this.
const WARM_LONGEST: Duration = Duration::from_secs(120);

impl Engine {
    fn vram_ready(&self) -> Result<(), String> {
        #[cfg(windows)]
        return self.vram_poison.guard(|| ());
        #[cfg(not(windows))]
        Ok(())
    }

    /// Reconcile a partial model's budget with current headroom. Only the pause after a completed request may grow it.
    fn more_vram(&mut self, allow_grow: bool, phase: &str) -> Result<(), String> {
        self.vram_ready()?;
        if !self.model.partial {
            return Ok(());
        }
        #[cfg(windows)]
        return adjust_windows_vram(&mut self.model, &mut self.vram_limits, &mut self.vram_growth_holds, &self.vram_timed_out,
                                   self.vram_caps.as_deref(), self.requests, allow_grow, phase);
        #[cfg(not(windows))]
        {
            let _ = phase;
            if !self.vram_auto || !allow_grow { return Ok(()); }
            let gib = |bytes: u64| bytes as f64 / (1u64 << 30) as f64;
            for (index, (ordinal, used, budget)) in self.model.vram_budgets().unwrap_or_default().into_iter().enumerate() {
                let Ok(free) = self.model.vram_free(index) else { continue };
                let Ok((_, _, total)) = straydog_gpu::device_info(ordinal) else { continue };
                let wanted = auto_budget(cfg!(windows), free + used, total);
                if wanted < budget + (512 << 20) {
                    continue;
                }
                match self.model.raise_vram(index, wanted) {
                    Ok((before, after)) => eprintln!("Straydog VRAM: GPU {ordinal}'s budget {:.1} -> {:.1} GiB, memory other programs freed since the start \
                                                      ({:.1} GiB free); expert slots {before} -> {after}", gib(budget), gib(wanted), gib(free)),
                    Err(error) => eprintln!("WARN Straydog VRAM: GPU {ordinal}'s budget stays {:.1} GiB: {error}", gib(budget)),
                }
            }
            Ok(())
        }
    }

    #[cfg(windows)]
    fn backoff_vram(&mut self) -> Result<bool, String> {
        self.vram_ready()?;
        if !self.model.partial { return Ok(false); }
        let devices = self.model.vram_budgets()?;
        validate_vram_caps(self.vram_caps.as_deref(), devices.len())?;
        self.vram_limits.resize(devices.len(), None);
        self.vram_timed_out.resize(devices.len(), None);
        let mut lowered = false;
        for (index, (ordinal, _, budget)) in devices.into_iter().enumerate() {
            let cap = self.vram_caps.as_ref().map(|caps| caps[index]);
            let wanted = budget.saturating_sub(VRAM_GROWTH).min(cap.unwrap_or(u64::MAX));
            let (before, after) = self.model.resize_vram(index, wanted)?;
            let actual = self.model.vram_budgets()?[index].2;
            if actual >= budget {
                return Err(vram_refused(ordinal, "the memory budget could not be reduced after the wait timeout"));
            }
            self.vram_limits[index] = Some(VramLimit::new(actual, self.requests));
            self.vram_timed_out[index] = Some(self.vram_timed_out[index].map_or(actual, |held| held.min(actual)));
            eprintln!("Straydog VRAM: GPU {ordinal}'s budget {budget} -> {actual} bytes after a wait timeout; expert slots {before} -> {after}; \
                       it grows no further in this run");
            lowered = true;
        }
        Ok(lowered)
    }

    /// Memory freed since the start page-locks more layers ([`Model::more_bank_locks`]), on a thread of its own behind the requests as the start's
    /// locking is ([`lock_banks_behind`]): asked after each request's last frame ([`Served::after_request`]).
    fn lock_more(&mut self) {
        if self.vram_ready().is_err() { return; }
        if !self.model.partial {
            return;
        }
        // (this run's routes with the earlier runs' aged by them, as a warm state keeps them)
        let earlier = self.earlier.clone();
        let prior = |model: &Model| model.route_counts().ok().map(|run| earlier.as_ref().map_or_else(|| run.clone(), |earlier| earlier.aged_with(&run)));
        let Some(job) = self.model.more_bank_locks(prior) else { return };
        let (weak, requests) = (self.me.clone(), self.requests);
        let spawned = std::thread::Builder::new().name("straydog-relock".into())
            .spawn(move || lock_banks_behind(&weak, Some((job, requests)), Instant::now(), "behind the requests", "after the plan"));
        if let Err(error) = spawned {
            eprintln!("WARN Straydog cannot lock more banks behind the requests: {error}");
            self.model.banks_lock_ended(None);
        }
    }

    /// The first step of a warm start with `state`, under the engine's lock ([`straydog_engine::model::Model::warm_start`]): the earlier counts it keeps
    /// to save with the next state, the scores it sets, and what it plans; and the draft width the last run on this placement chose, which the model's
    /// passes begin at ([`straydog_engine::model::Model::start_drafts_at`]), the state's other widths kept to save beside it. None for a model that holds
    /// all its experts. A state of another kind, format or model is refused and the model starts as it would without.
    fn warm_begin(&mut self, state: &Value) -> Result<Option<WarmStart>, String> {
        self.vram_ready()?;
        if !self.model.partial {
            return Ok(None);
        }
        let (layers, experts) = routed(self.model.shape());
        let prior = Routes::from_state(state, layers, experts)?;
        let start = self.model.warm_start(&prior)?;
        self.earlier = Some(prior);
        self.earlier_drafts = routes::drafts_in(state);
        if let Some(width) = routes::saved_drafts(state, &self.placement, self.model.speculative) {
            if self.model.start_drafts_at(width) {
                eprintln!("Straydog drafts: starting at {width}, as the last run on this placement chose");
            }
        }
        Ok(Some(start))
    }
}

/// How a warm start's slot fill ended.
#[derive(Debug, PartialEq, Eq)]
enum Filled {
    /// The slots hold what the scores want.
    Done,
    /// A request began: its own routes and its rebalance take the slots from there.
    CutShort,
    Failed(String),
    /// The engine is gone (the worker ended).
    Gone,
}

/// Step `step` under the engine's lock (it says whether more is wanted), pausing between steps so that a request takes the lock, until it has nothing
/// more to do, the engine's request count moves from `began`, `longest` passes, or the engine is gone. The lock is only held in steps, and a request
/// that has it ends the fill: it is the request's slots by then, so a lock held for `patience` (a step is milliseconds) is a request's, and the fill is over
/// without waiting for the request to end.
fn fill_slots<S>(engine: &Weak<Mutex<S>>, began: u64, requests: impl Fn(&S) -> u64, mut step: impl FnMut(&mut S) -> Result<bool, String>,
                 pause: Duration, patience: Duration, longest: Duration) -> Filled {
    let started = Instant::now();
    loop {
        let Some(alive) = engine.upgrade() else { return Filled::Gone };
        {
            let asked = Instant::now();
            let mut guard = loop {
                match alive.try_lock() {
                    Ok(guard) => break guard,
                    Err(std::sync::TryLockError::Poisoned(_)) => return Filled::Gone,
                    Err(std::sync::TryLockError::WouldBlock) if asked.elapsed() >= patience => return Filled::CutShort,
                    Err(std::sync::TryLockError::WouldBlock) => std::thread::sleep(Duration::from_millis(1)),
                }
            };
            if requests(&guard) != began {
                return Filled::CutShort;
            }
            match step(&mut guard) {
                Ok(true) if started.elapsed() < longest => {}
                Ok(true) | Ok(false) => return Filled::Done,
                Err(message) => return Filled::Failed(message),
            }
        }
        drop(alive);
        std::thread::sleep(pause);
    }
}

/// A warm start's background work, after `warm_in_background`, on two threads at once, for the slots' copies and the OS's reads share the drive: one asks the
/// OS for the bank pages planned (each request a few hundred MB of the likeliest experts, the engine kept alive while the OS reads its mapping, no lock held),
/// the other fills the expert slots by the scores the first step set, a bounded number of swaps at a time. One line in the log says what it did and how long
/// it took.
fn warm_start(engine: &Weak<Mutex<Engine>>, start: WarmStart, requests: u64, began: Instant) {
    let mut fill = None;
    let (asked, refused, asking, filled) = std::thread::scope(|scope| {
        let asking = scope.spawn(|| {
            let (mut asked, mut refused) = (0u64, None);
            for request in &start.hints.requests {
                let Some(alive) = engine.upgrade() else { break };
                match straydog_engine::host::prefetch(&request.ranges) {
                    Ok(()) => asked += request.bytes,
                    Err(message) => {
                        refused = Some(message);
                        break;
                    }
                }
                drop(alive);
            }
            (asked, refused, began.elapsed())
        });
        let filled = fill_slots(engine, requests, |engine: &Engine| engine.requests, |engine: &mut Engine| {
            engine.vram_ready()?;
            let step = engine.model.warm_fill(WARM_SWAPS)?;
            fill = Some(step);
            Ok(step.pending > 0)
        }, WARM_PAUSE, WARM_PATIENCE, WARM_LONGEST);
        let (asked, refused, asking) = asking.join().unwrap_or_else(|_| (0, Some("its thread failed".to_string()), began.elapsed()));
        (asked, refused, asking, filled)
    });
    let (swapped, held, slots) = fill.map_or((0, start.held, start.slots), |fill| (fill.swapped.saturating_sub(start.swapped), fill.held, fill.slots));
    let note = match (&filled, &refused) {
        (Filled::CutShort, _) => " (a request began, and its own routes took the slots from there)".to_string(),
        (Filled::Failed(message), _) => format!(" (the slot fill stopped: {message})"),
        (_, Some(message)) => format!(" (the OS stopped a read-ahead: {message})"),
        _ => String::new(),
    };
    eprintln!("Straydog warm start: {swapped} expert slots filled ({held} of {slots} held), the OS asked for {} MB of bank pages ({} experts) in {:.1} s, \
               the slots done in {:.1} s{note}", asked >> 20, start.hints.experts, asking.as_secs_f64(), began.elapsed().as_secs_f64());
}

/// How long a restore waits for the engine before it takes the engine to be a request's: a warm start's step holds it for a few milliseconds, a request
/// for seconds.
const PREFIX_PATIENCE: Duration = Duration::from_millis(500);

/// The engine, once it is free within [`PREFIX_PATIENCE`], unless a request has had it: what a restore may take, never ahead of a request.
fn engine_for_prefix(engine: &Mutex<Engine>) -> Option<std::sync::MutexGuard<'_, Engine>> {
    let mut asked = Instant::now();
    loop {
        match engine.try_lock() {
            Ok(guard) => return (guard.requests == 0 && guard.vram_ready().is_ok()).then_some(guard),
            Err(std::sync::TryLockError::Poisoned(_)) => return None,
            Err(std::sync::TryLockError::WouldBlock) => {
                // (the warm-up behind "ready" holds the engine for seconds, and is not a request: a restore waits for it, for it ends at once
                // if a request comes, and its patience counts from there)
                if behind::WARMING.load(Ordering::SeqCst) {
                    asked = Instant::now();
                } else if asked.elapsed() >= PREFIX_PATIENCE {
                    return None;
                }
                std::thread::sleep(Duration::from_millis(1));
            }
        }
    }
}

/// Hand the model a system block's state an earlier run saved, if no request has the engine or has had it: a request that came first is never held up
/// by this (it holds the engine for the moment the plan takes and the moment the install takes, and decodes the few hundred megabytes without it), and
/// a model that has served one holds a sequence this state would only displace. One line in the log says what became of it.
fn restore_prefix(engine: &Weak<Mutex<Engine>>, state: &[u8], read_seconds: f64, arrived: Instant) {
    let not_restored = |why: &str| eprintln!("Straydog prefix: not restored ({why})");
    // (a request that came first has the state, and takes it itself where its prompt begins with it: take_prefix)
    let taken = || pending_prefix().as_ref().is_none_or(|pending| !std::ptr::eq(pending.state.as_slice(), state));
    let Some(alive) = engine.upgrade() else { return };
    let parsed = match straydog_engine::prefix::parse(state) {
        Ok(parsed) => parsed,
        Err(message) => return not_restored(&message),
    };
    // (a moment under the engine's lock: what the state must match)
    let plan = match engine_for_prefix(&alive) {
        Some(engine) => engine.model.prefix_plan(parsed.tokens, parsed.hidden),
        None if taken() => return,
        None => return not_restored("a request began first"),
    };
    let image = match plan.and_then(|plan| plan.decode(&parsed)) {
        Ok(image) => image,
        Err(message) => return not_restored(&message),
    };
    // (and another: the sequence it becomes)
    let Some(mut engine) = engine_for_prefix(&alive) else {
        if !taken() {
            not_restored("a request began first");
        }
        return;
    };
    // (under the engine's lock with no request yet: the state is this restore's from here)
    if pending_prefix().take().is_none() {
        return;
    }
    match engine.model.install_prefix(image, state) {
        Ok(tokens) => eprintln!("Straydog prefix: restored {tokens} tokens ({} MB) in {:.1} s", state.len() >> 20, read_seconds + arrived.elapsed().as_secs_f64()),
        Err(message) => not_restored(&message),
    }
}

/// A system block's state the server sent at the start, until one of two takes it: the restore behind "ready" ([`restore_prefix`]), which installs it
/// only while no request has come, or the first request ([`take_prefix`]). A static, as [`KEPT`] is: the frame arrives on the request loop's
/// thread, and the request that takes it holds the engine.
struct PendingPrefix {
    state: Arc<Vec<u8>>,
    /// The tokens it is held at.
    tokens: Vec<u32>,
    read_seconds: f64,
    arrived: Instant,
}

static PENDING_PREFIX: Mutex<Option<PendingPrefix>> = Mutex::new(None);

fn pending_prefix() -> std::sync::MutexGuard<'static, Option<PendingPrefix>> {
    PENDING_PREFIX.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// The first request takes the system block's state the restore behind "ready" has not installed: where its prompt begins with the state's tokens,
/// a token is left to run, and the model holds less of them, it imports the state and goes on from there, instead of reading those tokens again. The
/// restore gives way to any request, and the requests that came first after a start were the ones that began with the state: an RTX 4060 PC read the
/// same 6,096-token system block again in 41-89 s, five starts out of six, where restoring it took 8.1 s. The seconds the import took, or None.
fn take_prefix(model: &mut straydog_engine::model::Model, prompt: &[u32]) -> Option<f64> {
    let pending = pending_prefix().take()?;
    let wanted = pending.tokens.len();
    if prompt.len() <= wanted || prompt[..wanted] != pending.tokens[..] {
        eprintln!("Straydog prefix: not restored (the first request does not begin with it)");
        return None;
    }
    if model.held_prefix(prompt) >= wanted {
        return None;
    }
    // (a conversation an earlier run kept, which the prompt goes on from and which holds more of it: take_kept takes that one)
    if kept_for(&kept().tokens, prompt).is_some_and(|(_, kept)| kept > wanted) {
        eprintln!("Straydog prefix: not restored (a kept conversation holds more of the first request)");
        return None;
    }
    let started = Instant::now();
    match model.import_prefix(&pending.state) {
        Ok(tokens) => {
            eprintln!("Straydog prefix: restored {tokens} tokens ({} MB) by the first request in {:.1} s, {:.1} s after its frame",
                      pending.state.len() >> 20, started.elapsed().as_secs_f64(), pending.read_seconds + pending.arrived.elapsed().as_secs_f64());
            Some(started.elapsed().as_secs_f64())
        }
        Err(message) => {
            eprintln!("Straydog prefix: not restored by the first request ({message})");
            None
        }
    }
}

/// Events delivered to a request waiting on a kept conversation state from the server.
pub(crate) enum KeptEvent {
    /// At least one chunk has arrived (switches timeout from first-chunk 120 s to inter-chunk 30 s).
    Chunk,
    /// Transfer completed or aborted.
    Ready(Result<(Vec<u8>, f64), String>),
}

/// The conversation an earlier run kept ([`crate::conversation`]), as this run knows it: the tokens its state is held at, which the server read from the
/// file without the state, and where the state will arrive if a request has asked for it. A static, for the request loop that reads the frames and the
/// request that waits for one are different threads.
struct KeptConversation {
    /// The conversations earlier runs kept that no request of this one has taken: each by the server's slot of its file, with its tokens.
    tokens: Vec<(usize, Vec<u32>)>,
    /// Per-request waiters keyed by request `id`, receiving chunk progress and completion.
    waiting: HashMap<String, mpsc::Sender<KeptEvent>>,
}

static KEPT: std::sync::LazyLock<Mutex<KeptConversation>> =
    std::sync::LazyLock::new(|| Mutex::new(KeptConversation { tokens: Vec::new(), waiting: HashMap::new() }));

fn kept() -> std::sync::MutexGuard<'static, KeptConversation> {
    KEPT.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// How long a request waits for the server to read the kept state and send its first chunk (120 s).
pub(crate) const KEPT_PATIENCE: Duration = Duration::from_secs(120);
/// Maximum gap allowed between subsequent 4 MiB chunks once transfer has started (30 s).
pub(crate) const KEPT_INTER_CHUNK_PATIENCE: Duration = Duration::from_secs(30);
/// The host memory a load of the kept state leaves free besides its copies: the commit the rest of the engine asks for as it goes.
const KEPT_MARGIN: u64 = 2 << 30;

/// The server named the tokens of a conversation an earlier run kept, in the file of `slot`: this run takes the first request that begins with them
/// from there.
fn keep_tokens(bytes: &[u8], slot: usize) -> Result<(), String> {
    if bytes.is_empty() || bytes.len() % 4 != 0 {
        return Err(format!("{} bytes are no list of tokens", bytes.len()));
    }
    let tokens = straydog_engine::prefix::tokens_of(bytes, bytes.len() / 4);
    if let Some(token) = tokens.iter().find(|&&token| !kept_token(token)) {
        return Err(format!("a token outside the vocabulary that is no image's position ({token})"));
    }
    let mut kept = kept();
    kept.tokens.retain(|(held, _)| *held != slot);
    kept.tokens.push((slot, tokens));
    Ok(())
}

/// A token a kept conversation's list may hold: the vocabulary's, or an image position's (its id from the image's digest). Whether the
/// engines read images, and so take a state with them, is theirs to say at the import.
fn kept_token(token: u32) -> bool {
    u64::from(token) < straydog_engine::gpu::VOCABULARY || token >= straydog_engine::vision::IMAGE_TOKEN
}

/// The kept conversation's state, if the prompt begins with the tokens it is held at and the model holds no more of it than they: asked of the
/// server, which reads it from the drive, and handed to the model, which takes the request from there. The seconds it took, or None when the prompt
/// does not begin with them, or the state could not be had (one line in the log says why, and the file is left as it is for a later request).
/// What [`take_kept`] asks of a model: how much of a prompt it holds already, about the bytes a state of so many tokens takes (0: not
/// known), and the import of a kept state for a prompt of `positions`.
pub(crate) trait KeepsConversation {
    fn held_prefix(&self, prompt: &[u32]) -> usize;
    fn state_size(&self, tokens: usize) -> u64;
    fn import_conversation(&mut self, bytes: &[u8], positions: usize) -> Result<usize, String>;
}

impl KeepsConversation for straydog_engine::model::Model {
    fn held_prefix(&self, prompt: &[u32]) -> usize {
        straydog_engine::model::Model::held_prefix(self, prompt)
    }
    fn state_size(&self, tokens: usize) -> u64 {
        straydog_engine::model::Model::state_size(self, tokens, self.shape().hc_width())
    }
    fn import_conversation(&mut self, bytes: &[u8], positions: usize) -> Result<usize, String> {
        straydog_engine::model::Model::import_conversation(self, bytes, positions).map_err(|error| error.to_string())
    }
}

/// The tokens of the conversations earlier runs kept, while no request has taken them: the ids their replies were written in, which
/// a prompt that goes on from one is to keep ([`take_kept`] takes one only where the prompt begins with all of them).
pub(crate) fn kept_tokens() -> Vec<Vec<u32>> {
    kept().tokens.iter().map(|(_, tokens)| tokens.clone()).collect()
}

/// The kept conversation a prompt goes on from: the slot and length of the longest whose tokens the prompt begins with, a token left to run.
fn kept_for(kept: &[(usize, Vec<u32>)], prompt: &[u32]) -> Option<(usize, usize)> {
    kept.iter()
        .filter(|(_, tokens)| prompt.len() > tokens.len() && prompt[..tokens.len()] == tokens[..])
        .max_by_key(|(_, tokens)| tokens.len())
        .map(|(slot, tokens)| (*slot, tokens.len()))
}

/// Check whether `prompt` should ask the server for a kept conversation state without blocking.
/// Returns `Some((slot, wanted))` when a kept state is eligible and fits host memory.
pub(crate) fn check_kept_needed(model: &impl KeepsConversation, prompt: &[u32]) -> Option<(usize, usize)> {
    let (slot, wanted) = kept_for(&kept().tokens, prompt)?;
    if model.held_prefix(prompt) >= wanted {
        drop_kept_slot(slot);
        return None;
    }
    let size = model.state_size(wanted);
    #[cfg(target_os = "linux")]
    let left = {
        let avail = straydog_engine::host::prefetch_available_bytes();
        let phys = straydog_engine::host::available_bytes();
        (phys > 0).then_some(((), avail))
    };
    #[cfg(not(target_os = "linux"))]
    let left = straydog_engine::host::commit_left();
    if let Some((_, left)) = left.filter(|_| size > 0) {
        if left < 3 * size + KEPT_MARGIN {
            eprintln!(
                "Straydog conversation: not loaded (the state of {wanted} tokens is {} MB, and the host memory left for it is {} MB)",
                size >> 20,
                left >> 20
            );
            return None;
        }
    }
    Some((slot, wanted))
}

pub(crate) fn drop_kept_slot(slot: usize) {
    kept().tokens.retain(|(held, _)| *held != slot);
}

/// Apply a completed kept-conversation transfer result to `model` and log timing/errors.
pub(crate) fn apply_kept_result(
    model: &mut impl KeepsConversation,
    slot: usize,
    prompt: &[u32],
    arrived: Result<(Vec<u8>, f64), String>,
    started: Instant,
) -> Option<f64> {
    let arrived_at = started.elapsed().as_secs_f64();
    let (state, read_seconds) = match arrived {
        Ok(arrived) => arrived,
        Err(why) => {
            drop_kept_slot(slot);
            eprintln!("Straydog conversation: not loaded ({why})");
            return None;
        }
    };
    let importing = Instant::now();
    match model.import_conversation(&state, prompt.len() + 1) {
        Ok(tokens) => {
            drop_kept_slot(slot);
            let seconds = started.elapsed().as_secs_f64();
            eprintln!(
                "Straydog conversation: loaded {tokens} tokens ({} MB) in {seconds:.1} s (the server read it in {read_seconds:.1} s, it came in {:.1} s, the import took {:.1} s)",
                state.len() >> 20,
                (arrived_at - read_seconds).max(0.0),
                importing.elapsed().as_secs_f64()
            );
            Some(seconds)
        }
        Err(why) => {
            drop_kept_slot(slot);
            eprintln!("Straydog conversation: not loaded ({why})");
            None
        }
    }
}

fn notify_kept_chunk(for_id: Option<&str>) {
    let kept = kept();
    let target = match for_id {
        Some(id) => kept.waiting.get(id),
        None if kept.waiting.len() == 1 => kept.waiting.values().next(),
        None => None,
    };
    if let Some(tx) = target {
        let _ = tx.send(KeptEvent::Chunk);
    }
}

fn deliver_kept(for_id: Option<&str>, result: Result<(Vec<u8>, f64), String>) {
    let mut kept = kept();
    let tx = match for_id {
        Some(id) => kept.waiting.remove(id),
        None if kept.waiting.len() == 1 => {
            let only = kept.waiting.keys().next().cloned();
            only.and_then(|k| kept.waiting.remove(&k))
        }
        None => None,
    };
    if let Some(tx) = tx {
        let _ = tx.send(KeptEvent::Ready(result));
    }
}

pub(crate) fn take_kept(model: &mut impl KeepsConversation, output: &Output, id: &str, cancel: &AtomicBool, prompt: &[u32]) -> Option<f64> {
    let (slot, wanted) = check_kept_needed(model, prompt)?;
    let started = Instant::now();
    let (sender, receiver) = mpsc::channel();
    kept().waiting.insert(id.to_string(), sender);
    output.send(&json!({"id": id, "event": "conversation_wanted", "tokens": wanted, "slot": slot}));
    let mut first_chunk_seen = false;
    let mut last_chunk_at = started;
    let arrived = loop {
        match receiver.recv_timeout(Duration::from_millis(100)) {
            Ok(KeptEvent::Chunk) => {
                first_chunk_seen = true;
                last_chunk_at = Instant::now();
            }
            Ok(KeptEvent::Ready(arrived)) => break arrived,
            Err(mpsc::RecvTimeoutError::Timeout) => {
                if cancel.load(Ordering::SeqCst) {
                    kept().waiting.remove(id);
                    return None;
                }
                if !first_chunk_seen && started.elapsed() > KEPT_PATIENCE {
                    kept().waiting.remove(id);
                    eprintln!("Straydog conversation: not loaded (the server sent nothing in {} s)", KEPT_PATIENCE.as_secs());
                    return None;
                }
                if first_chunk_seen && last_chunk_at.elapsed() > KEPT_INTER_CHUNK_PATIENCE {
                    kept().waiting.remove(id);
                    eprintln!(
                        "Straydog conversation: not loaded (chunk transfer stalled for {} s)",
                        KEPT_INTER_CHUNK_PATIENCE.as_secs()
                    );
                    return None;
                }
            }
            Err(mpsc::RecvTimeoutError::Disconnected) => {
                kept().waiting.remove(id);
                return None;
            }
        }
    };
    apply_kept_result(model, slot, prompt, arrived, started)
}

/// Run two prompts and a few tokens once, so that no request pays for loading the GPU code it
/// runs (1.5 s more for the first 4,096 tokens on two R9700s); the model then starts empty. It runs behind "ready" ([`behind`]), so a request can
/// come in the middle of it: `cancelled` says so, and it stops at the next pass, resets the model as it does at its end, and a request's first
/// pass then loads what it needs, as after any reset. A prompt's pass reads the experts a cold page cache has not got from the drive, which took
/// 10 s of a 256-token prompt, so the model looks at `arrived` between the layers of the pass ([`Model::set_warm_stop`]) and ends it there. Whether it
/// ran to its end.
fn warm_up(model: &mut Model, cancelled: &dyn Fn() -> bool, arrived: &'static AtomicBool) -> Result<bool, String> {
    // (set for these passes alone, and gone before the reset and on every way out: a request's own prefill is read between its batches)
    model.set_warm_stop(Some(arrived));
    let passes = warm_up_passes(model, cancelled);
    model.set_warm_stop(None);
    let complete = match passes {
        Ok(complete) => complete,
        // (a pass stopped half way: what it left is what the reset below takes back)
        Err(error) if straydog_engine::model::is_warm_stop(&error) => false,
        Err(error) => return Err(error),
    };
    model.reset()?;
    // (the routes of these passes say nothing of a later run's: the warm-up state counts from the first request)
    model.clear_route_counts()?;
    Ok(complete)
}

/// The passes of [`warm_up`]: whether they ran to their ends.
fn warm_up_passes(model: &mut Model, cancelled: &dyn Fn() -> bool) -> Result<bool, String> {
    let longest = model.prefill_batch_size.min(model.context.saturating_sub(4));
    // (a model whose long reads take wider batches reads one such first: the first fresh 8K request after a start, Qwen4 on two R9700, took
    // 1.65-1.78 s where the next ones read 8K in 0.75)
    let wide = if model.wide_batch_size > model.prefill_batch_size {
        model.wide_batch_size.max(straydog_engine::model::wide_read_tokens())
    } else { 0 };
    let wide = if wide + 4 <= model.context { wide } else { 0 };
    let mut complete = true;
    for length in [wide, longest, longest.min(300)] {
        if length >= 2 {
            if cancelled() {
                complete = false;
                break;
            }
            let prompt: Vec<u32> = (0..length as u32).map(|index| 1000 + index % 50_000).collect();
            model.generate(&prompt, 2, &Sampling::GREEDY, 0, cancelled, &mut |_, _| {}, true, false, &mut |_| {})?;
            // (a request seen in the middle of a pass: that pass may not have run to its end)
            if cancelled() {
                complete = false;
                break;
            }
        }
    }
    Ok(complete)
}

/// How long a GPU's memory held by another process is waited for.
const VRAM_PATIENCE: Duration = Duration::from_secs(60);

/// What the worker settles before placing the model: each GPU's VRAM budget, the prefill batch
/// and the split.
pub(crate) struct Plan {
    pub budgets: Vec<u64>,
    /// Original explicit ceilings, before Windows chose smaller startup budgets.
    #[cfg(windows)]
    pub original_vram_caps: Option<Vec<u64>>,
    pub batch: usize,
    /// The batch was not given (`auto`): the engine's placement may narrow it.
    pub derived: bool,
    pub split: SplitMode,
}

impl Plan {
    pub(crate) fn startup_error(&self, error: String) -> String {
        #[cfg(windows)]
        return startup_vram_error(error, self.original_vram_caps.as_deref(), &self.budgets);
        #[cfg(not(windows))]
        error
    }

    /// (Windows: the startup budgets, which only Windows lowers below the caps given)
    #[cfg(windows)]
    pub(crate) fn startup_vram_reduced(&self) -> bool {
        self.original_vram_caps.as_ref().is_some_and(|caps| caps.iter().zip(&self.budgets).any(|(given, actual)| actual < given))
    }

    #[cfg(windows)]
    pub(crate) fn report_startup_vram(&self, actual: &[(usize, u64)]) -> Result<(), String> {
        if let Some(caps) = self.original_vram_caps.as_deref() {
            validate_vram_caps(Some(caps), actual.len())?;
            for (index, &(ordinal, budget)) in actual.iter().enumerate() {
                if let Some(line) = explicit_startup_line(ordinal, caps[index], budget) { eprintln!("{line}"); }
            }
        }
        Ok(())
    }
}

/// The margin `auto` leaves free on a GPU: 512 MiB or 3% of it, whichever is more; on Windows, where the
/// desktop and other programs share the GPU, an eighth of the card and 256 MiB, in whole 256 MiB, up to
/// 2 GiB: 1 GiB of 6 GB, 1.25 of 8, 1.75 of 12, and 2 from a 16 GB card up as before.
///
/// What it has to hold is the engine's own memory outside its budget and what the others come to want after
/// `auto` has looked. On an RTX 5070 Ti (15.9 GiB) the first is 0.74-0.77 GiB at --vram 4.5 to 5.3; of the card, with
/// others holding 2.85 GiB, 0.2-0.8 GiB left free stalled the desktop and 1.8 GiB did not (271d191). That leaves 0.25 GiB
/// for the others at 6 GB, and more would leave no budget that starts Qwen3.8 beside a desktop (`catalog::min_vram`). No small
/// card has been tried: that their engine's own memory is no larger and the others' growth smaller is the reasoning.
pub(crate) fn margin_on(windows: bool, total: u64) -> u64 {
    let least = if windows {
        ((total.div_ceil(8).div_ceil(256 << 20) + 1) * (256 << 20)).clamp(512 << 20, 2 << 30)
    } else {
        512 << 20
    };
    least.max(total / 100 * 3)
}

/// What `auto` takes of a GPU with `free` of `total` bytes free: the free memory less the margin, in whole 256 MiB
/// (on a small card under Windows, whole 64 MiB: there a rounding is a tenth of the expert slots).
pub(crate) fn auto_budget(windows: bool, free: u64, total: u64) -> u64 {
    let step: u64 = if windows && total < 12 << 30 { 64 << 20 } else { 256 << 20 };
    free.saturating_sub(margin_on(windows, total)) / step * step
}

#[cfg(any(windows, test))]
const VRAM_GROWTH: u64 = 512 << 20;

/// A budget reduced under pressure is retried gradually, after two further requests.
#[cfg(any(windows, test))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct VramLimit {
    bytes: u64,
    retry_after: u64,
}

#[cfg(any(windows, test))]
impl VramLimit {
    fn new(bytes: u64, requests: u64) -> Self {
        Self { bytes, retry_after: requests.saturating_add(2) }
    }
}

/// An explicit budget's fatal adjustment failure makes this worker unavailable.
/// Host-only work may finish, but every later model/GPU entry must pass the guard.
#[cfg(any(windows, test))]
#[derive(Default)]
struct ExplicitVramPoison {
    failure: Option<String>,
}

#[cfg(any(windows, test))]
impl ExplicitVramPoison {
    fn guard<T>(&self, work: impl FnOnce() -> T) -> Result<T, String> {
        match &self.failure { Some(error) => Err(error.clone()), None => Ok(work()) }
    }

    fn after_request<T>(&mut self, explicit: bool, adjusted: &Result<(), String>, work: impl FnOnce() -> T) -> Result<T, String> {
        if explicit {
            if let Err(error) = adjusted {
                if engine_failed(error.clone(), "adjusting the GPU memory budget").fatal {
                    self.failure.get_or_insert_with(|| error.clone());
                }
            }
        }
        self.guard(work)
    }
}

/// A rejected explicit growth must see both more headroom and eight further requests.
#[cfg(any(windows, test))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct VramGrowthHold {
    needed: i64,
    retry_after: u64,
}

#[cfg(any(windows, test))]
impl VramGrowthHold {
    fn failed(previous: Option<Self>, before: i64, after: Option<i64>, delta: u64, total: u64, requests: u64) -> Self {
        let required = i128::from(margin_on(false, total)) + i128::from(delta);
        let needed = (i128::from(before) + required - i128::from(after.unwrap_or(0))).clamp(0, i128::from(i64::MAX)) as i64;
        Self { needed: needed.max(previous.map_or(0, |hold| hold.needed)), retry_after: requests.saturating_add(8) }
    }
}

#[cfg(any(windows, test))]
fn growth_headroom_sufficient(headroom: i64, delta: u64, total: u64) -> bool {
    i128::from(headroom) >= i128::from(margin_on(false, total)) + i128::from(delta)
}

#[cfg(any(windows, test))]
fn explicit_growth_allowed(headroom: i64, delta: u64, total: u64, requests: u64, hold: Option<VramGrowthHold>) -> bool {
    growth_headroom_sufficient(headroom, delta, total)
        && hold.is_none_or(|hold| requests > hold.retry_after && headroom > hold.needed)
}

/// The rollback callback owns the actual resize and re-read. Even a failed post-growth
/// query must run it, and rollback failure takes precedence over that query's error.
#[cfg(any(windows, test))]
fn verify_explicit_growth(before: u64, actual: u64, total: u64, post: Result<i64, String>,
                          restore: impl FnOnce() -> Result<u64, String>) -> Result<Option<(u64, Result<i64, String>)>, String> {
    if post.as_ref().is_ok_and(|&headroom| growth_headroom_sufficient(headroom, actual.saturating_sub(before), total)) {
        return Ok(None);
    }
    let cause = match &post {
        Ok(headroom) => format!("post-growth headroom is {headroom} bytes"),
        Err(error) => format!("the post-growth headroom query failed: {error}"),
    };
    let restored = restore().map_err(|error| format!("could not restore the prior GPU budget after growth ({cause}): {error}; GPU memory state is unusable"))?;
    if restored > before {
        return Err(format!("could not restore the prior GPU budget after growth ({cause}): {restored} bytes exceeds {before}; GPU memory state is unusable"));
    }
    Ok(Some((restored, post)))
}

/// DXGI's headroom already excludes other allocations and may be negative. Leave a runtime margin
/// within that allowance; the larger desktop margin is still used when only runtime free bytes exist.
#[cfg(any(windows, test))]
fn headroom_budget(used: u64, headroom: i64, process_budget: bool, total: u64, cap: Option<u64>) -> u64 {
    let wanted = if !process_budget {
        auto_budget(true, used.saturating_add(headroom.max(0) as u64), total)
    } else {
        let available = (i128::from(used) + i128::from(headroom)).clamp(0, i128::from(total)) as u64;
        usable_windows_vram(available, total)
    };
    wanted.min(cap.unwrap_or(u64::MAX))
}

#[cfg(any(windows, test))]
fn usable_windows_vram(available: u64, total: u64) -> u64 {
    let step = if total < 12 << 30 { 64 << 20 } else { 256 << 20 };
    available.min(total).saturating_sub(margin_on(false, total)) / step * step
}

#[cfg(any(windows, test))]
fn vram_target(budget: u64, wanted: u64, requests: u64, allow_grow: bool, limit: Option<VramLimit>, cap: Option<u64>) -> u64 {
    let ceiling = cap.unwrap_or(u64::MAX);
    let (budget, wanted) = (budget.min(ceiling), wanted.min(ceiling));
    if wanted < budget { return wanted; }
    // Only reaching the original ceiling may use a smaller final growth step.
    let reaches_cap = cap.is_some_and(|cap| wanted == cap && budget < cap);
    if !allow_grow || (wanted < budget.saturating_add(VRAM_GROWTH) && !reaches_cap) { return budget; }
    if let Some(limit) = limit {
        if requests <= limit.retry_after { return budget; }
        return wanted.min(budget.saturating_add(VRAM_GROWTH)).min(limit.bytes.saturating_add(VRAM_GROWTH)).max(budget).min(ceiling);
    }
    wanted.min(budget.saturating_add(VRAM_GROWTH)).min(ceiling)
}

/// A growth of a budget that a GPU wait timeout lowered to `held`, which stops there for the rest of the run (a shrink is not held). On an RTX 4060
/// (8 GB) under Windows, every growth back to the budget that had timed out (4.57 -> 5.07 GiB) timed out again, 2 to 117 minutes later, three times
/// in one afternoon: each stopped a request, and the next one read its whole conversation again (22,452 and 28,303 tokens, 199 and 252 s).
#[cfg(any(windows, test))]
fn held_growth(budget: u64, target: u64, held: Option<u64>) -> u64 {
    match held {
        Some(held) if target > budget => target.min(held).max(budget),
        _ => target,
    }
}

#[cfg(any(windows, test))]
fn validate_vram_caps(caps: Option<&[u64]>, devices: usize) -> Result<(), String> {
    if let Some(caps) = caps {
        if caps.len() != devices {
            return Err(format!("{} explicit GPU memory ceilings do not match {devices} devices", caps.len()));
        }
    }
    Ok(())
}

#[cfg(windows)]
fn vram_refused(ordinal: usize, why: &str) -> String {
    format!("GPU {ordinal}: {why}; {}", straydog_engine::model::VRAM_NO_MEMORY)
}

/// Runs between passes with the model exclusively held. Every reduction is followed by a fresh
/// measurement: releasing the pool may change Windows' process budget as well as its usage.
#[cfg(windows)]
fn adjust_windows_vram(model: &mut Model, limits: &mut Vec<Option<VramLimit>>, growth_holds: &mut Vec<Option<VramGrowthHold>>,
                       timed_out: &[Option<u64>], caps: Option<&[u64]>, requests: u64, allow_grow: bool, phase: &str) -> Result<(), String> {
    let devices = model.vram_budgets()?;
    if std::env::var("STRAYDOG_VRAM_DIAGNOSTIC").as_deref() == Ok("1") {
        // (each GPU's allocations by what holds them, as this phase finds them: sizes in MiB, then how many allocations)
        for (index, (ordinal, _, _)) in devices.iter().enumerate() {
            match model.vram_items(index) {
                Ok(items) => for (what, bytes, count) in items {
                    eprintln!("Straydog VRAM: item phase={phase} GPU={ordinal} {:.2} MiB x{count} {what}", bytes as f64 / (1u64 << 20) as f64);
                },
                Err(error) => eprintln!("WARN Straydog VRAM: diagnostic GPU {ordinal} items: {error}"),
            }
        }
    }
    validate_vram_caps(caps, devices.len())?;
    limits.resize(devices.len(), None);
    growth_holds.resize(devices.len(), None);
    let explicit_startup = caps.is_some() && phase == "ready";
    for (index, (ordinal, _, _)) in devices.into_iter().enumerate() {
        let cap = caps.map(|caps| caps[index]);
        loop {
            let (_, used, budget) = model.vram_budgets()?[index];
            let (headroom, process_budget) = model.vram_headroom(index)?;
            let (_, _, total) = straydog_gpu::device_info(ordinal).map_err(|error| error.to_string())?;
            let wanted = headroom_budget(used, headroom, process_budget, total, cap);
            let mut target = vram_target(budget, wanted, requests, allow_grow, limits[index], cap);
            if cap.is_some() && target > budget
                && !explicit_growth_allowed(headroom, target - budget, total, requests, growth_holds[index]) {
                target = budget;
            }
            target = held_growth(budget, target, timed_out.get(index).copied().flatten());
            if std::env::var("STRAYDOG_VRAM_DIAGNOSTIC").as_deref() == Ok("1") {
                eprintln!("Straydog VRAM: diagnostic phase={phase} GPU={ordinal} used={used} budget={budget} headroom={headroom} \
                           process_budget={} wanted={wanted} target={target}", u8::from(process_budget));
            }
            if target == budget { break; }
            let shrinking = target < budget;
            let (before, after) = model.resize_vram(index, target)?;
            let changed = model.vram_budgets().map(|budgets| budgets[index].2);
            let (actual, post) = match changed {
                Ok(actual) if cap.is_some() && actual > budget => (actual, Some(model.vram_headroom(index).map(|(headroom, _)| headroom))),
                Ok(actual) => (actual, None),
                Err(error) if cap.is_some() && target > budget =>
                    (target, Some(Err(format!("could not read the GPU budget after growth: {error}")))),
                Err(error) => return Err(error),
            };
            if let Some(post) = post {
                let rolled_back = verify_explicit_growth(budget, actual, total, post, || {
                    model.resize_vram(index, budget)?;
                    Ok(model.vram_budgets()?[index].2)
                })?;
                if let Some((restored, observed)) = rolled_back {
                    growth_holds[index] = Some(VramGrowthHold::failed(growth_holds[index], headroom, observed.as_ref().ok().copied(),
                                                                    actual - budget, total, requests));
                    limits[index] = Some(VramLimit::new(restored, requests));
                    let observation = match &observed {
                        Ok(headroom) => format!("{headroom} bytes"),
                        Err(error) => format!("unavailable ({error})"),
                    };
                    eprintln!("Straydog VRAM: GPU {ordinal}'s attempted growth to {:.2} GiB was rolled back to {:.2} GiB; observed post-growth headroom {observation}",
                              actual as f64 / (1u64 << 30) as f64, restored as f64 / (1u64 << 30) as f64);
                    observed?;
                    // Re-measure after rollback: pressure may require an additional ordinary shrink.
                    continue;
                }
            }
            if shrinking && actual >= budget {
                return Err(vram_refused(ordinal, &format!("observed headroom is {headroom} bytes; requested {target} bytes from a {budget} byte budget, but the actual budget remains {actual} bytes and cannot be reduced further")));
            }
            if actual != budget {
                if shrinking || limits[index].is_some() { limits[index] = Some(VramLimit::new(actual, requests)); }
                if !explicit_startup {
                    eprintln!("Straydog VRAM: GPU {ordinal}'s budget {:.2} -> {:.2} GiB; observed headroom {headroom} bytes; expert slots {before} -> {after}",
                              budget as f64 / (1u64 << 30) as f64, actual as f64 / (1u64 << 30) as f64);
                }
            }
            if !shrinking { break; }
        }
    }
    Ok(())
}

/// How long `auto` waits for a GPU's free memory to stop growing (a previous worker releasing it).
const SETTLE: Duration = Duration::from_secs(5);
/// The same with more than a quarter of the GPU held. On Windows the desktop's programs hold that as often as not and keep it, so a start
/// waited [`VRAM_PATIENCE`] for nothing each time: `--vram auto` on an RTX 5070 Ti with 72% free came up in 78 s, of which 18 were the model's.
/// Ten seconds still went to that wait at every start (Inkling-2-Mini on the same card: 10 of 16 s, the desktop holding 3.8 GB). A Straydog
/// server that stops waits for its worker to give the GPUs back before it exits, so the next start finds that memory free: two seconds
/// without growth are enough for what another program is still releasing.
#[cfg(windows)]
const SETTLE_HELD: Duration = Duration::from_secs(2);
#[cfg(not(windows))]
const SETTLE_HELD: Duration = VRAM_PATIENCE;

#[cfg(any(windows, test))]
const WINDOWS_EXPLICIT_WAIT: Duration = Duration::from_secs(10);

#[cfg(any(windows, test))]
fn parse_explicit_vram_caps(given: &str, devices: usize) -> Result<Vec<u64>, String> {
    let caps = given.split(',').map(|part| part.parse::<u64>().map_err(|_| format!("invalid Straydog VRAM budget {given:?}")))
        .collect::<Result<Vec<_>, _>>()?;
    if caps.len() != devices { return Err("one Straydog VRAM budget per GPU".into()); }
    Ok(caps)
}

/// A prior worker has one shared grace period; the eventual choice keeps the
/// runtime reserve and original ceiling, even when that ceiling exceeds the card.
#[cfg(any(windows, test))]
fn explicit_startup_budget(given: u64, free: u64, total: u64, elapsed: Duration) -> Option<u64> {
    if free < given && elapsed < WINDOWS_EXPLICIT_WAIT { return None; }
    Some(usable_windows_vram(free, total).min(given))
}

#[cfg(windows)]
fn windows_explicit_budgets(devices: &[usize], caps: &[u64], report: &dyn Fn(&str, u64, u64)) -> Result<Vec<u64>, String> {
    validate_vram_caps(Some(caps), devices.len())?;
    let started = Instant::now();
    let mut chosen = Vec::new();
    for (index, &device) in devices.iter().enumerate() {
        loop {
            let (_, free, total) = straydog_gpu::device_info(device).map_err(|error| error.to_string())?;
            if let Some(budget) = explicit_startup_budget(caps[index], free, total, started.elapsed()) {
                chosen.push(budget);
                break;
            }
            report("vram", free, caps[index]);
            std::thread::sleep(Duration::from_millis(250).min(WINDOWS_EXPLICIT_WAIT.saturating_sub(started.elapsed())));
        }
    }
    // Placement owns the minimum: do not reject this route using the legacy generic 1 GiB check.
    Ok(chosen)
}

#[cfg(any(windows, test))]
fn explicit_startup_line(ordinal: usize, given: u64, actual: u64) -> Option<String> {
    (actual < given).then(|| format!("Straydog VRAM: GPU {ordinal}'s given {:.2} GiB is above the usable Windows budget after leaving its safety margin; using {:.2} GiB at startup",
                                   given as f64 / (1u64 << 30) as f64, actual as f64 / (1u64 << 30) as f64))
}

/// Retain the actual allocation/placement error, with the budgets Windows used.
/// Only known capacity failures say the smaller budget still could not fit.
#[cfg(any(windows, test))]
fn startup_vram_error(error: String, caps: Option<&[u64]>, budgets: &[u64]) -> String {
    let Some(caps) = caps else { return error };
    if let Err(shape) = validate_vram_caps(Some(caps), budgets.len()) { return format!("{shape}: {error}"); }
    if !caps.iter().zip(budgets).any(|(given, actual)| actual < given) { return error; }
    let gib = |values: &[u64]| values.iter().map(|&value| format!("{:.2}", value as f64 / (1u64 << 30) as f64)).collect::<Vec<_>>().join(", ");
    let capacity = error.contains("VRAM budget") || error.ends_with("; raise --vram") || error.starts_with("out of memory");
    let note = if capacity { "the reduced startup budget is still too small for this placement; " } else { "" };
    format!("Windows startup reduced the given GPU budgets [{}] GiB to [{}] GiB after leaving its safety margin; {note}{error}", gib(caps), gib(budgets))
}

/// Each GPU's budget. Windows explicit budgets use a ten-second grace period and the available safe budget.
/// The legacy selection below waits for given budgets until the GPU has them free: memory a previous worker still
/// holds is released after it exits, while memory another process keeps fails the start after
/// [`VRAM_PATIENCE`] (a GPU smaller than its budget is left to fail as it does). `auto` waits
/// until nine tenths of each GPU are free, or until its free memory has stopped growing for
/// [`SETTLE`] with at most a quarter of it held ([`SETTLE_HELD`] with more), and at most [`VRAM_PATIENCE`] in all; then it
/// takes what is free less a margin ([`auto_budget`]). A display's or another program's share is
/// left to it, but a job holding more of the GPU (a test or benchmark about to end) is waited
/// for, not placed around in the memory it leaves.
fn budgets(devices: &[usize], given: &str, report: &dyn Fn(&str, u64, u64)) -> Result<Vec<u64>, String> {
    #[cfg(windows)]
    if given != "auto" {
        let caps = parse_explicit_vram_caps(given, devices.len())?;
        return windows_explicit_budgets(devices, &caps, report);
    }
    let gib = |bytes: u64| bytes as f64 / (1u64 << 30) as f64;
    let wanted: Option<Vec<u64>> = if given == "auto" {
        None
    } else {
        let bytes = given.split(',').map(|part| part.parse::<u64>().map_err(|_| format!("invalid Straydog VRAM budget {given:?}")))
            .collect::<Result<Vec<_>, _>>()?;
        if bytes.len() != devices.len() {
            return Err("one Straydog VRAM budget per GPU".into());
        }
        Some(bytes)
    };
    let started = Instant::now();
    let mut chosen = Vec::new();
    for (index, &device) in devices.iter().enumerate() {
        // (the most free memory seen and when it last grew by more than 64 MiB)
        let mut grown = (0u64, Instant::now());
        loop {
            let (_, free, total) = straydog_gpu::device_info(device).map_err(|exc| exc.to_string())?;
            let need = match &wanted {
                Some(bytes) if free >= bytes[index] || total < bytes[index] => {
                    chosen.push(bytes[index]);
                    break;
                }
                Some(bytes) if started.elapsed() >= VRAM_PATIENCE => {
                    return Err(format!("GPU {device} has {:.1} GiB free for a {:.1} GiB budget after {} s: another process holds its memory",
                                       gib(free), gib(bytes[index]), VRAM_PATIENCE.as_secs()));
                }
                Some(bytes) => bytes[index],
                None => {
                    if free > grown.0 + (64 << 20) {
                        grown = (free, Instant::now());
                    }
                    // (a share of up to a quarter that another program keeps is left to it)
                    let settled = grown.1.elapsed() >= if free >= total / 4 * 3 { SETTLE } else { SETTLE_HELD };
                    if free >= total / 10 * 9 || settled || started.elapsed() >= VRAM_PATIENCE {
                        chosen.push(auto_budget(cfg!(windows), free, total));
                        break;
                    }
                    total / 10 * 9
                }
            };
            report("vram", free, need);
            std::thread::sleep(Duration::from_millis(250));
        }
    }
    if chosen.iter().any(|&budget| budget < 1 << 30) {
        return Err(format!("too little free GPU memory for Straydog: {} GiB",
                           chosen.iter().map(|&bytes| format!("{:.1}", gib(bytes))).collect::<Vec<_>>().join(", ")));
    }
    Ok(chosen)
}

impl WorkerArgs {
    /// The bundle its labels name: a pinned one, or the files of its model directory no release pins (provider `local`, which
    /// the worker registers from the directory as the server did).
    pub fn bundle(&self) -> Result<straydog_engine::bundle::Id, String> {
        if self.provider.eq_ignore_ascii_case(straydog_engine::bundle::LOCAL) {
            let id = straydog_engine::bundle::register_local(&self.model)?;
            if id.quant != self.quant || !id.model.eq_ignore_ascii_case(&self.model_name) {
                return Err(format!("{} holds {id}, not the {} / local / {} the server named", self.model.display(), self.model_name, self.quant));
            }
            return Ok(id);
        }
        straydog_engine::bundle::Id::find(Some(&self.model_name), Some(&self.provider), &self.quant)
    }
}

/// The budgets, batch and split for `args`. Budgets more than a tenth apart do not split every
/// layer across the GPUs (each would take the smaller share): the layers are split instead, in
/// proportion to the budgets.
pub(crate) fn plan(args: &WorkerArgs, report: &dyn Fn(&str, u64, u64)) -> Result<Plan, String> {
    #[cfg(windows)]
    let original_vram_caps = if args.vram_bytes == "auto" { None } else { Some(parse_explicit_vram_caps(&args.vram_bytes, args.devices.len())?) };
    let budgets = budgets(&args.devices, &args.vram_bytes, report)?;
    let on_demand = args.bundle()?.is_on_demand();
    let batch = match args.prefill_batch_size.as_str() {
        // (as the configuration derives it from given budgets: 4096 for the resident models from 48 GiB, narrowed by the placement, see config::resolve)
        "auto" if on_demand => if budgets.iter().sum::<u64>() >= 48 << 30 { 4096 } else { 1024 },
        "auto" => straydog_engine::model::resident_batch(budgets.iter().sum()),
        given => given.parse().map_err(|_| format!("invalid Straydog prefill batch {given:?}"))?,
    };
    let (least, most) = (*budgets.iter().min().unwrap(), *budgets.iter().max().unwrap());
    let split = if args.split_mode == "layer" || most - least > most / 10 { SplitMode::Layer } else { SplitMode::Experts };
    Ok(Plan { budgets, batch, derived: args.prefill_batch_size == "auto", split,
              #[cfg(windows)] original_vram_caps })
}

#[cfg(all(windows, feature = "cuda"))]
fn memory_diagnostic(devices: &[usize], ready: bool) {
    if std::env::var("STRAYDOG_VRAM_DIAGNOSTIC").as_deref() != Ok("1") {
        return;
    }
    for &ordinal in devices {
        if let Err(error) = straydog_gpu::memory_diagnostic(ordinal, ready) {
            let phase = if ready { "ready" } else { "startup" };
            eprintln!("WARN Straydog VRAM: diagnostic GPU {ordinal} {phase}: {error}");
        }
    }
}

/// A VRAM budget as the key of a placement names it: its size in GiB, to hundredths, without the zeros the hundredths leave (`12G`, `11.5G`).
fn budget_label(bytes: u64) -> String {
    let gib = format!("{:.2}", bytes as f64 / (1u64 << 30) as f64);
    format!("{}G", gib.trim_end_matches('0').trim_end_matches('.'))
}

/// The key of this placement in the warm-up state's draft widths ([`routes::saved_drafts`]), so that another placement of the same model does not take this
/// one's width: each GPU used (its ordinal and name) with its VRAM budget as it was given (`vram`, as the worker takes it: `auto`, or each GPU's bytes; not
/// what `auto` took, which moves with what other programs hold), the context size, and whether a drafter is loaded: `0:NVIDIA GeForce RTX 5090@12G; ctx
/// 32768; drafter` for one GPU given 12 GiB, `0:NVIDIA GeForce RTX 5090@auto,1:NVIDIA GeForce RTX 3090@auto; ctx 32768; drafter` for two left to `auto`.
fn placement_key(gpus: &[(usize, String)], vram: &str, context: usize, drafter: bool) -> String {
    let budgets: Vec<String> = if vram == "auto" {
        vec!["auto".into(); gpus.len()]
    } else {
        vram.split(',').map(|part| part.parse::<u64>().map_or_else(|_| part.to_string(), budget_label)).collect()
    };
    let gpus: Vec<String> = gpus.iter().enumerate()
        .map(|(index, (ordinal, name))| format!("{ordinal}:{name}@{}", budgets.get(index).map_or("?", String::as_str)))
        .collect();
    format!("{}; ctx {context}; {}", gpus.join(","), if drafter { "drafter" } else { "no drafter" })
}

pub fn main(args: WorkerArgs) -> Result<(), String> {
    // (the machine's memory as every start finds it, before it reads or places anything: a start beside another model's file cache read and
    // checked 3.3 times slower, 11-25)
    eprintln!("Straydog memory at the start: {}", straydog_engine::host::machine_memory_note(None));
    straydog_engine::host::set_prefetch_memory_limits(args.host_memory_limit_files.clone());
    // (Windows: a worker has no window, so the system may count it as background and lower its clocks: it asks not to be)
    if !straydog_engine::host::full_speed() {
        eprintln!("WARN Straydog could not turn off the system's power throttling of its worker");
    }
    let output = Output::to_stdout();
    let loading = Loading { output: output.clone(), last: Mutex::new((String::new(), Instant::now())) };
    #[cfg(all(windows, feature = "cuda"))]
    memory_diagnostic(&args.devices, false);
    let plan = plan(&args, &|stage, done, total| loading.report(stage, done, total))?;
    #[cfg(feature = "cuda")]
    {
        let devices = args.devices.iter().map(|&ordinal| {
            let name = straydog_gpu::device_info(ordinal).map(|(name, _, _)| name)
                .unwrap_or_else(|_| "unknown GPU".into());
            let supported = match straydog_gpu::host_register_read_only_supported(ordinal) {
                Ok(true) => "supported".into(),
                Ok(false) => "not supported".into(),
                Err(error) => format!("unknown ({error})"),
            };
            format!("GPU {ordinal} ({name}): {supported}")
        }).collect::<Vec<String>>();
        eprintln!("Straydog GPU read-only host registration: {}", devices.join(", "));
    }
    let id = args.bundle()?;
    if id.is_on_demand() {
        return crate::worker_on_demand::main(&args, &plan, output, &|stage, done, total| loading.report(stage, done, total));
    }
    if args.lora.len() != args.lora_strength.len() {
        return Err("each --lora must have its --lora-strength".into());
    }
    let qwen_shape = straydog_engine::shape::of_model(id.model)
        .ok_or_else(|| format!("{id} is not a qwen4exp model"))?;
    let head_lora = if args.lora.is_empty() {
        None
    } else {
        let specs: Vec<(PathBuf, f32)> = args.lora.iter().cloned().zip(args.lora_strength.iter().copied()).collect();
        Some(straydog_engine::head_lora::HeadLora::load(&specs, id.model, qwen_shape.hidden, straydog_engine::model::VOCABULARY)?)
    };
    let lora_placement = head_lora.as_ref().map(|lora| {
        lora.entries.iter().map(|e| json!({
            "file": e.file,
            "sha256": e.sha256,
            "rank": e.rank,
            "weights": e.weights,
            "strength": e.strength,
        })).collect::<Vec<_>>()
    });
    // The first Qwen prefill GEMM otherwise loads the BLAS code while the ready-time warm-up holds
    // the engine. Prime each device beside the model's reading and placement, when FP16 GEMM is used.
    #[cfg(any(feature = "cuda", feature = "hip"))]
    let gemm_primes = if args.gemm == "fp16" && plan.batch as u64 >= args.gemm_min_batch {
        args.devices.iter().copied().filter_map(|ordinal| {
            let tokens = plan.batch;
            match std::thread::Builder::new().name(format!("straydog-gemm-prime-{ordinal}")).spawn(move || {
                let started = Instant::now();
                let result = straydog_gpu::prime_qwen_prefill_gemm(ordinal, tokens);
                (started.elapsed(), result)
            }) {
                Ok(handle) => Some((ordinal, handle)),
                Err(error) => {
                    eprintln!("WARN Straydog warm code: GPU {ordinal} prefill GEMM priming could not start: {error}");
                    None
                }
            }
        }).collect::<Vec<_>>()
    } else { Vec::new() };
    let split = plan.split;
    let drafter = args.drafter.as_deref().filter(|_| args.speculative > 0);
    let report = |stage: &str, done, total| loading.report(stage, done, total);
    let opened = Instant::now();
    // The model files open while the GPUs initialize, and the vision encoder's is hashed (it is read through the page cache:
    // none of it stays in this process until an image comes).
    let (group, weights, vision) = std::thread::scope(|scope| {
        let weights = scope.spawn(|| Weights::open(&args.model, id, drafter, args.host_memory_bytes, &report));
        let vision = scope.spawn(|| match &args.mmproj {
            Some(path) => bundle_vision(id.model).and_then(|pin| Encoder::open(path, &pin)),
            None => Err(NO_VISION_FILE.to_string()),
        });
        let group = straydog_engine::shape::of_model(id.model).ok_or_else(|| format!("{id} is not a qwen4exp model"))
            .and_then(|shape| Group::new(&args.devices, &plan.budgets, split, shape))
            .and_then(|mut group| group.configure_gemm(args.gemm_min_batch, args.gemm == "fp16").map(|()| group));
        (group, weights.join().unwrap(), vision.join().unwrap())
    });
    let (group, mut weights) = (group.map_err(|error| plan.startup_error(error))?, weights?);
    // (the model serves text all the same)
    if let (Err(reason), Some(_)) = (&vision, &args.mmproj) {
        eprintln!("WARN Straydog reads no images: {reason}");
    }
    // With the shards' verity trees, what is read again after loading is checked block by block.
    if let Some(data_dir) = &args.data_dir {
        let marks: std::collections::HashMap<String, String> = args.file_marks.iter()
            .filter_map(|entry| entry.split_once('=')).map(|(name, mark)| (name.to_string(), mark.to_string())).collect();
        weights.open_trees_with_marks(data_dir, &marks)?;
        // (their leaf levels into the system's cache behind the load, for the first request's checks)
        weights.warm_trees();
    }
    // (the files this start reads through and checks: the server marks them once they are loaded, for the next start to read them unhashed)
    let read_through = weights.read_through();
    let open_seconds = opened.elapsed().as_secs_f64();
    loading.report("prepare", 0, 0);
    let resource = |name: &str| weights.resources.get(name).cloned().ok_or(format!("missing resource {name}"));
    let tokenizer = resource("tokenizer.json")?;
    let template = String::from_utf8(resource("chat_template.jinja")?).map_err(|exc| exc.to_string())?;
    let reminders = template.contains("latest_reminder");
    let template = ChatTemplate::new(&template).map_err(|exc| exc.0)?;
    let system_after_first = template.takes_system_after_first();
    let settings = Settings {
        context: args.context,
        state_budget_bytes: args.state_ram_bytes,
        // (a derived batch is the engine's to derive and narrow; `plan.batch` is what it will derive, for warming the GEMM code)
        prefill_batch_size: if plan.derived { straydog_engine::model::DERIVED_BATCH } else { plan.batch },
        speculative: args.speculative,
        cpu_threads: 0,
        row_cache_bytes: args.row_cache_bytes,
    };
    let parallel_mode = ParallelMode::parse(&args.parallel)?;
    let vision_enabled = vision.is_ok() && vision_on_device();
    // The tokenizer builds while the model loads.
    let (text, model) = std::thread::scope(|scope| {
        let text = scope.spawn(move || Text::new(&tokenizer).map_err(|exc| exc.to_string()));
        let model = Model::new_with_parallel_lora_and_vision(
            weights, group, &settings, parallel_mode, head_lora, vision_enabled, &report,
        );
        (text.join().unwrap(), model)
    });
    #[cfg(any(feature = "cuda", feature = "hip"))]
    for (ordinal, gemm_prime) in gemm_primes {
        match gemm_prime.join() {
            Ok((elapsed, Ok(()))) => eprintln!("Straydog warm code: GPU {ordinal} prefill GEMM primed in {:.1} s", elapsed.as_secs_f64()),
            Ok((_, Err(error))) => eprintln!("WARN Straydog warm code: GPU {ordinal} prefill GEMM priming failed: {error}"),
            Err(_) => eprintln!("WARN Straydog warm code: GPU {ordinal} prefill GEMM priming panicked"),
        }
    }
    let model = model.map_err(|error| plan.startup_error(auto_too_small(error, &args.vram_bytes, &plan.budgets)));
    let (text, model) = (Arc::new(text?), model?);
    #[cfg(windows)]
    let (model, vram_limits, vram_growth_holds, vram_caps, ready_budgets) = {
        let mut model = model;
        let caps = plan.original_vram_caps.clone();
        let devices = model.vram_budgets()?;
        validate_vram_caps(caps.as_deref(), devices.len())?;
        let mut limits = vec![None; devices.len()];
        let mut growth_holds = vec![None; devices.len()];
        if model.partial {
            adjust_windows_vram(&mut model, &mut limits, &mut growth_holds, &[], caps.as_deref(), 0, false, "ready")
                .map_err(|error| plan.startup_error(error))?;
        }
        let (actual, adjusted) = if model.partial {
            let actual = model.vram_budgets()?;
            let adjusted = actual.iter().zip(&devices).any(|(after, before)| after.2 != before.2);
            (actual, adjusted)
        } else { (devices, false) };
        validate_vram_caps(caps.as_deref(), actual.len())?;
        if plan.startup_vram_reduced() || adjusted {
            plan.report_startup_vram(&actual.iter().map(|&(ordinal, _, budget)| (ordinal, budget)).collect::<Vec<_>>())?;
        }
        let budgets = actual.into_iter().map(|(_, _, budget)| budget).collect::<Vec<_>>();
        (model, limits, growth_holds, caps, budgets)
    };
    #[cfg(not(windows))]
    let ready_budgets = &plan.budgets;
    // The GPU code's warm-up and the page-locking of the banks come behind "ready" ([`behind`]): "plans" and "warm" are what they cost before it.
    let warming = Instant::now();
    behind::WARMING.store(true, Ordering::SeqCst);
    let mut seconds = serde_json::Map::new();
    seconds.insert("open".into(), open_seconds.into());
    for (step, value) in &model.load_seconds {
        seconds.insert(step.to_string(), (*value).into());
    }
    seconds.insert("warm".into(), warming.elapsed().as_secs_f64().into());
    let total_slots = model.total_slots();
    let slot_layout = model.slot_layout();
    let ready = json!({
        "event": "ready", "protocol": 1, "engine": "Straydog", "model": id.model, "provider": id.provider,
        "architecture": straydog_engine::bundle::architecture_of(id).unwrap_or_else(|_| "qwen4exp".into()),
        "quantization": id.quant, "context": model.context, "state_bytes": model.state_bytes,
        "parallel": total_slots,
        "effective_parallel": total_slots,
        "slot_layout": slot_layout.as_str(),
        "slot_context": model.context,
        "concurrency_mode": if total_slots > 1 { "timeslice" } else { "serial" },
        "speculative_drafts": model.speculative,
        "speculation": if model.speculative > 0 {
            json!([{"kind": if model.weights.dflash2 { "dflash2" } else { "mtp" }, "drafts": model.speculative}])
        } else { json!([]) },
        // (what a system block's state a start may be handed must match: its layout, to the byte)
        "prefix": {"version": straydog_engine::prefix::VERSION, "layout": model.prefix_layout()},
        "vision": vision.is_ok(),
        "latest_reminder": reminders,
        "system_after_first": system_after_first,
        // (the engram table read: its precision and file, Unsloth's Qwen3.8)
        "engram": straydog_engine::bundle::table_in(&args.model, id).ok().flatten()
            .map(|(table, path)| json!({"precision": table.precision, "file": path.file_name().map(|name| name.to_string_lossy().into_owned())})),
        "vision_refusal": vision.as_ref().err(),
        "placement": {"resident": model.resident, "partial": model.partial, "host_kv": model.host_kv,
                      "prefill_batch_size": model.prefill_batch_size, "vram_budgets": ready_budgets,
                      // (a long read's wider batches: their rows, from how many new tokens, and what they lacked when they were not made)
                      "prefill_wide_rows": model.wide_batch_size, "prefill_wide_from": straydog_engine::model::wide_read_tokens(),
                      "prefill_wide_note": model.wide_note,
                      "split_mode": if split == SplitMode::Layer { "layer" } else { "experts" },
                      "lora": lora_placement,
                      "expert_keep": model.expert_keep_info().map(|(keep, table, compact)| json!({"keep": keep, "table": table, "compact": compact})),
                      "note": model.placement_note},
        "load_seconds": seconds,
        "gpu": model.info()?,
        // (for the dashboard alone, as beside a request's "gpu" and the warm-up state: the server takes it off the frame)
        "overview": model.overview(true),
        "verified": read_through.iter().map(|(name, stamp)| json!({"name": name, "stamp": stamp})).collect::<Vec<_>>(),
    });
    let gpus: Vec<(usize, String)> = args.devices.iter()
        .map(|&ordinal| (ordinal, straydog_gpu::device_info(ordinal).map_or_else(|_| "unknown GPU".into(), |(name, _, _)| name)))
        .collect();
    let placement = placement_key(&gpus, &args.vram_bytes, model.context, model.weights.has_drafter());
    let engine = Arc::new_cyclic(|me| Mutex::new(Engine { model, template, vision, encoded: Vec::new(), earlier: None, earlier_drafts: BTreeMap::new(), placement,
                                                       requests: 0, me: me.clone(),
                                                       #[cfg(not(windows))] vram_auto: args.vram_bytes == "auto",
                                                       #[cfg(windows)] vram_limits,
                                                       #[cfg(windows)] vram_caps,
                                                       #[cfg(windows)] vram_growth_holds,
                                                       #[cfg(windows)] vram_timed_out: Vec::new(),
                                                       #[cfg(windows)] vram_poison: ExplicitVramPoison::default() }));
    #[cfg(all(windows, feature = "cuda"))]
    memory_diagnostic(&args.devices, true);
    output.send(&ready);
    let ready_at = Instant::now();
    behind_ready(&engine, ready_at);
    let result = if total_slots > 1 {
        serve_qwen_multi(engine, text, output.clone())
    } else {
        serve(engine, text, output.clone())
    };
    output.finish();
    result
}

/// The warm-up and then the locking of the banks, on a thread of their own, from "ready" on ([`behind`]). One INFO line each says how it went and
/// when it ended, in seconds after ready.
fn behind_ready(engine: &Arc<Mutex<Engine>>, ready_at: Instant) {
    let weak = Arc::downgrade(engine);
    let spawned = std::thread::Builder::new().name("straydog-behind".into()).spawn(move || {
        let began = Instant::now();
        // What is made of the engine while it is in hand: a warm start asked for meanwhile begins, so that the layers it counts the host's routes of
        // are locked first, and the locking is planned. Both are done under the lock the warm-up holds, so that no request takes the engine first
        // and the locking, which a request would otherwise keep waiting for the plan, begins as soon as the warm-up ends.
        let plan = |engine: &mut Engine, state: Option<Value>| {
            if engine.vram_ready().is_err() { return (None, None); }
            let started = state.and_then(|state| match engine.warm_begin(&state) {
                Ok(start) => start.map(|start| (start, engine.requests)),
                Err(message) => {
                    eprintln!("Straydog cannot warm up: {message}");
                    None
                }
            });
            (started, engine.model.bank_locks(engine.earlier.as_ref()).map(|job| (job, engine.requests)))
        };
        let mut planned = (None, None);
        let outcome = behind::warm_up_behind(&weak, &behind::ARRIVED, |engine: &mut Engine, cancelled| {
            let result = engine.vram_ready().and_then(|()| warm_up(&mut engine.model, cancelled, &behind::ARRIVED));
            planned = plan(engine, behind::warm_up_over());
            result
        });
        // (the engine is let go: how long the request that cut the warm-up short waited for it, from the moment it came)
        let waited = behind::waited_ms().unwrap_or(0);
        if outcome == behind::WarmedUp::Skipped {
            // (a request had the engine first, and is waited for: the plan is made when it lets go)
            let state = behind::warm_up_over();
            if let Some(alive) = weak.upgrade() {
                if let Ok(mut engine) = alive.lock() {
                    planned = plan(&mut engine, state);
                }
            }
        }
        let (seconds, after) = (began.elapsed().as_secs_f64(), ready_at.elapsed().as_secs_f64());
        match &outcome {
            behind::WarmedUp::Done => eprintln!("Straydog warm-up: done in {seconds:.1} s, {after:.1} s after ready"),
            behind::WarmedUp::CutShort => eprintln!("Straydog warm-up: cut short by a request after {seconds:.1} s, {after:.1} s after ready, {waited} ms after the request came"),
            behind::WarmedUp::Skipped => eprintln!("Straydog warm-up: not run, a request had the engine first ({after:.1} s after ready)"),
            behind::WarmedUp::Failed(message) => eprintln!("WARN Straydog warm-up failed after {seconds:.1} s: {message}"),
            behind::WarmedUp::Gone => return,
        }
        let (started, job) = planned;
        if let Some((start, requests)) = started {
            if let Err(message) = spawn_warm_start(&weak, start, requests, Instant::now()) {
                eprintln!("Straydog cannot warm up: {message}");
            }
        }
        lock_banks_behind(&weak, job, ready_at, "behind ready", "after ready");
    });
    if let Err(error) = spawned {
        behind::warm_up_over();
        eprintln!("WARN Straydog cannot warm up or lock the banks behind ready: {error}");
    }
}

/// Lock the banks of `job` layer by layer behind the requests ([`behind::lock_behind`]), with their pages read ahead of the locking: the start's plan
/// behind "ready", or the layers that memory freed since allows ([`Engine::lock_more`]). The log's line says `what` it was, and the seconds
/// since `ready_at` (`since`).
fn lock_banks_behind(weak: &Weak<Mutex<Engine>>, job: Option<(straydog_engine::banks::BankLocks, u64)>, ready_at: Instant, what: &str, since: &str) {
    // The pages of the layers to be locked are read meanwhile, ahead of the locking, so that a request that comes before the locking is done finds them
    // in memory ([`behind::read_ahead_behind`]).
    let progress = Arc::new(behind::Progress::default());
    if let Some((job, _)) = &job {
        spawn_read_ahead(weak, job, &progress, ready_at);
    }
    behind::lock_behind(weak, |engine: &Engine| engine.requests, behind::YIELDING, job,
        |job| job.remaining() > 0,
        // (the memory available now, less the layer: the plan's margin and the K/V the first 64K tokens have yet to grow stay free)
        |job| job.room_for_next(straydog_engine::host::available_bytes()).map(|short| short.message()),
        |job| {
            // SAFETY: `lock_behind` calls this with a strong reference to the engine held, which keeps the weights the plan was made from mapped.
            // (the turn works at a lower priority, on fewer cores: a request that generates meanwhile needs them)
            let next = unsafe { job.lock_next_behind() };
            // (the read-ahead follows the locking: a turn done, or the locking over)
            match &next {
                Some(Ok(_)) => {
                    progress.turns.fetch_add(1, Ordering::SeqCst);
                }
                _ => progress.over.store(true, Ordering::SeqCst),
            }
            let next = next?;
            Some(match next {
                Ok(locked) => {
                    let (layer, bytes) = (locked.layer, locked.bytes);
                    Ok((locked, layer, bytes))
                }
                Err(stop) => Err(behind::Stopped {
                    unverified: matches!(stop, straydog_engine::banks::Stop::Unverified { .. }), message: stop.message(),
                }),
            })
        },
        |engine: &mut Engine, locked: straydog_engine::banks::Locked| {
            if let Err(error) = engine.vram_ready() {
                // SAFETY: the engine still owns the mappings; these new locks never reached a GPU plan.
                unsafe { locked.unlock() };
                return Err(error);
            }
            engine.model.banks_locked(locked).map(drop)
        },
        |locked| {
            // SAFETY: as above, the engine is held while a layer that was locked is given up.
            unsafe { locked.unlock() }
        },
        |engine: &mut Engine, locking| engine.model.banks_lock_ended(locking.unverified.then(|| locking.stopped.clone()).flatten()),
        |locking| {
            let (after, gib) = (ready_at.elapsed().as_secs_f64(), locking.bytes as f64 / (1u64 << 30) as f64);
            let ran = if locking.requests == 0 { "no request ran meanwhile".to_string() } else { format!("{} request(s) ran meanwhile", locking.requests) };
            let stopped = locking.stopped.as_ref().map(|why| format!(", stopped because {why}")).unwrap_or_default();
            // (the turns wait for a request that has the engine: how long in all, and whether a wait reached the guard's time)
            let guard = if locking.guard_fired { "fired" } else { "did not fire" };
            let waited = format!("waited {:.1} s for requests, the {} s guard {guard}", locking.waited.as_secs_f64(), behind::YIELDING.at_most.as_secs());
            if locking.layers > 0 || locking.stopped.is_some() {
                eprintln!("Straydog host banks locked {what}: {} layers, {gib:.1} GiB, in {:.1} s, {after:.1} s {since}; {ran}; {waited}{stopped}",
                          locking.layers, locking.seconds);
            }
        });
    // (whatever ended it, the pages ahead of it are not wanted)
    progress.over.store(true, Ordering::SeqCst);
}

/// Read the banks the locking is planned for, ahead of it, on a thread of its own ([`behind::read_ahead_behind`]): the pieces of the plan in the order they will be
/// locked, asked of the system a few hundred MB at a time at a priority below a request's own faults and reads (Windows' background mode for the thread, the idle I/O
/// class on Linux). The locking and a request that comes first then find the pages in memory, where a cold page cache left them to be read by faulting, one
/// fault after another. One line in the log says how it went when it ends.
fn spawn_read_ahead(engine: &Weak<Mutex<Engine>>, job: &straydog_engine::banks::BankLocks, progress: &Arc<behind::Progress>, ready_at: Instant) {
    let (pieces, margin) = (job.read_ahead(), job.margin());
    if pieces.is_empty() {
        return;
    }
    let (engine, progress) = (engine.clone(), progress.clone());
    let spawned = std::thread::Builder::new().name("straydog-ahead".into()).spawn(move || {
        // (Windows: its memory priority stays normal, or the pages it reads in are the first the system takes back, the next it reads among them)
        let _lowered = straydog_engine::host::Lowered::begin_reading(straydog_engine::host::Priority::Background);
        // SAFETY (all of them): `read_ahead_behind` calls them with a strong reference to the engine held, which keeps the weights the pieces lie in mapped.
        // (Linux: `madvise` returns once the reads are queued, and a piece is in when its pages are in the page cache; Windows: the call returns when they are in)
        let done = behind::read_ahead_behind(&engine, &pieces, &progress, margin, behind::READING, |piece| unsafe { piece.resident() },
                                             |piece| cfg!(target_os = "linux") && unsafe { piece.resident() } < 0.98,
                                             straydog_engine::host::available_bytes, |piece| unsafe { piece.ask() });
        eprintln!("{}", behind::ahead_line(&done, ready_at.elapsed().as_secs_f64()));
    });
    if let Err(error) = spawned {
        eprintln!("WARN Straydog cannot read the banks ahead of the locking: {error}");
    }
}

/// A placement's refusal under `auto`, which no one chose the budget of: what it took and what to do.
fn auto_too_small(error: String, given: &str, budgets: &[u64]) -> String {
    match error.strip_suffix("; raise --vram") {
        Some(reason) if given == "auto" => {
            let taken: Vec<String> = budgets.iter().map(|&bytes| format!("{:.2}", bytes as f64 / (1u64 << 30) as f64)).collect();
            format!("{reason}: `auto` took {} GiB, what the GPU had free less a margin for the desktop; close what holds its memory, or give --vram", taken.join(", "))
        }
        _ => error,
    }
}

fn bundle_vision(model: &str) -> Result<straydog_engine::bundle::Asset, String> {
    straydog_engine::bundle::qwen_vision_source(model).map(|source| source.asset)
}

impl Engine {
    /// The rows of the placed images (by index; none for an image the prompt does not hold): those encoded lately kept, the
    /// others encoded. None when the request was cancelled meanwhile.
    fn image_rows(&mut self, images: &[images::QwenImage], spans: &[(usize, usize)], cancel: &AtomicBool)
                  -> Result<Option<Vec<Option<Arc<Vec<f32>>>>>, Failure> {
        let encoder = self.vision.as_ref().map_err(|reason| refused(format!("this model reads no images: {reason}")))?;
        let mut rows: Vec<Option<Arc<Vec<f32>>>> = vec![None; images.len()];
        // The kept ones first, all of them: encoding a new one lets the oldest kept ones go past ENCODED_BYTES, and one the prompt holds after it
        // would then have none.
        let mut missing: Vec<usize> = Vec::new();
        for &(index, _) in spans {
            if rows[index].is_some() || missing.contains(&index) {
                continue;
            }
            let digest = images[index].digest;
            if let Some(at) = self.encoded.iter().position(|(kept, _, _)| *kept == digest) {
                let kept = self.encoded.remove(at);
                rows[index] = Some(kept.1.clone());
                self.encoded.push(kept);
                continue;
            }
            missing.push(index);
        }
        if missing.is_empty() {
            return Ok(Some(rows));
        }
        // (an image taken as known had its rows above: one with nothing to encode here would be a mistake of this worker's, said and not served)
        let prepared: Vec<&straydog_engine::qwen_vision::Prepared> = missing.iter()
            .map(|&index| images[index].prepared.as_ref().ok_or_else(|| refused("an image's kept rows went before they were read")))
            .collect::<Result<_, _>>()?;
        let cancelled = || cancel.load(Ordering::SeqCst);
        // The first device's, all of them in one stay there, where it can (a screenshot in about half a second, against eight and a half on the
        // CPU); else the CPU's.
        let on_device = if vision_on_device() { self.model.first_device().map(|gpu| encoder.encode_all_on(gpu, &prepared, &cancelled)) } else { None };
        let encoded = match on_device {
            Some(Ok(rows)) => rows,
            other => {
                if let Some(Err(reason)) = other {
                    if let Err(health) = self.model.check_device_health() {
                        return Err(engine_lost(format!("the vision encoder: {reason} (device health check failed: {health})")));
                    }
                    eprintln!("Straydog vision: on the CPU, as the GPU could not: {reason}");
                }
                let mut all = Vec::with_capacity(prepared.len());
                for image in &prepared {
                    // (a refusal: nothing of the model's state has moved, and the worker reads on; whatever an image does in there, the worker reads on)
                    let one = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| encoder.encode(image, &cancelled)))
                        .unwrap_or_else(|_| Err("it failed on this image".to_string()))
                        .map_err(|message| rejected(format!("the vision encoder: {message}")))?;
                    straydog_engine::progress::touch();
                    let Some(one) = one else { return Ok(None) };
                    all.push(one);
                }
                Some(all)
            }
        };
        let Some(encoded) = encoded else { return Ok(None) };
        for (index, values) in missing.into_iter().zip(encoded) {
            let values = Arc::new(values);
            rows[index] = Some(values.clone());
            self.encoded.push((images[index].digest, values, images[index].grid));
        }
        while self.encoded.iter().map(|(_, values, _)| values.len() * 4).sum::<usize>() > ENCODED_BYTES && self.encoded.len() > 1 {
            self.encoded.remove(0);
        }
        Ok(Some(rows))
    }
}

/// Whether Qwen3.8's vision encoder runs on the first device (STRAYDOG_VISION_GPU=0: on the CPU, as it did before).
fn vision_on_device() -> bool {
    std::env::var("STRAYDOG_VISION_GPU").map_or(true, |value| value != "0")
}

/// Shared lock-free cancellation, active-job counter, and pressure/admission telemetry shared
/// between the stdin reader, the heartbeat thread, and the dedicated model thread.
#[derive(Default)]
pub(crate) struct JobTracker {
    cancels: Mutex<HashMap<String, Arc<AtomicBool>>>,
    active: AtomicUsize,
    /// 0 = "none", 1 = "ram", 2 = "vram_experts".
    pressure: AtomicU8,
    /// Currently admitted concurrent slots (0 means unset / default 1).
    effective_parallel: AtomicUsize,
}

impl JobTracker {
    pub(crate) fn new() -> Arc<Self> {
        Arc::new(Self::default())
    }

    pub(crate) fn register(&self, id: &str) -> Arc<AtomicBool> {
        let flag = Arc::new(AtomicBool::new(false));
        self.cancels.lock().unwrap_or_else(|p| p.into_inner()).insert(id.to_string(), Arc::clone(&flag));
        self.active.fetch_add(1, Ordering::SeqCst);
        behind::inc_active_load();
        straydog_engine::progress::touch();
        flag
    }

    pub(crate) fn cancel(&self, id: &str) {
        if let Some(flag) = self.cancels.lock().unwrap_or_else(|p| p.into_inner()).get(id) {
            flag.store(true, Ordering::SeqCst);
        }
    }

    pub(crate) fn cancel_all(&self) {
        for flag in self.cancels.lock().unwrap_or_else(|p| p.into_inner()).values() {
            flag.store(true, Ordering::SeqCst);
        }
    }

    pub(crate) fn finish(&self, id: &str) {
        if self.cancels.lock().unwrap_or_else(|p| p.into_inner()).remove(id).is_some() {
            self.active.fetch_sub(1, Ordering::SeqCst);
            behind::dec_active_load();
        }
    }

    /// Remove and return every currently tracked job ID (used when the model thread panics so
    /// every in-flight client receives an immediate `fatal: true` error instead of hanging).
    pub(crate) fn drain_all_ids(&self) -> Vec<String> {
        let ids: Vec<String> = self
            .cancels
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .drain()
            .map(|(id, _)| id)
            .collect();
        for _ in 0..ids.len() {
            let _ = self.active.fetch_update(Ordering::SeqCst, Ordering::SeqCst, |v| Some(v.saturating_sub(1)));
            behind::dec_active_load();
        }
        ids
    }

    pub(crate) fn active_count(&self) -> usize {
        self.active.load(Ordering::SeqCst)
    }

    pub(crate) fn set_ram_pressure(&self, pressured: bool) {
        self.pressure.store(u8::from(pressured), Ordering::SeqCst);
    }

    pub(crate) fn set_pressure_str(&self, pressure: &str) {
        let code = match pressure {
            "ram" => 1,
            "vram_experts" => 2,
            _ => 0,
        };
        self.pressure.store(code, Ordering::SeqCst);
    }

    pub(crate) fn pressure_str(&self) -> &'static str {
        match self.pressure.load(Ordering::SeqCst) {
            1 => "ram",
            2 => "vram_experts",
            _ => "none",
        }
    }

    pub(crate) fn set_effective_parallel(&self, n: usize) {
        self.effective_parallel.store(n.max(1), Ordering::SeqCst);
    }

    pub(crate) fn effective_parallel(&self) -> Option<usize> {
        let n = self.effective_parallel.load(Ordering::SeqCst);
        (n > 0).then_some(n)
    }
}

/// Drop guard installed on every dedicated model thread so a panic (whether during a request or
/// during idle maintenance) immediately emits `fatal: true` (`EngineLost`) to every active job
/// and signals the runtime to restart the worker instead of hanging until `HEARTBEAT_HANG`.
pub(crate) struct ModelThreadGuard {
    tracker: Arc<JobTracker>,
    output: Output,
}

impl ModelThreadGuard {
    pub(crate) fn new(tracker: Arc<JobTracker>, output: Output) -> Self {
        Self { tracker, output }
    }
}

impl Drop for ModelThreadGuard {
    fn drop(&mut self) {
        if std::thread::panicking() {
            let ids = self.tracker.drain_all_ids();
            if ids.is_empty() {
                self.output.send(&json!({
                    "id": "",
                    "event": "error",
                    "message": "Straydog model thread panicked",
                    "fatal": true,
                }));
            } else {
                for id in ids {
                    self.output.send(&json!({
                        "id": id,
                        "event": "error",
                        "message": "Straydog model thread panicked",
                        "fatal": true,
                    }));
                }
            }
        }
    }
}

/// Non-blocking sink from the lock-free stdin reader to the dedicated model thread.
pub(crate) trait WorkerSink {
    fn chat(&self, id: String, body: pyjson::Value, cancel: Arc<AtomicBool>, started: Instant) -> Result<(), String>;
    fn warm_state(&self, id: String) -> Result<(), String>;
    fn warm(&self, state: Value) -> Result<(), String>;
    fn prefix_state(&self, id: String, digest: Option<String>) -> Result<(), String>;
    fn conversation_state(&self, id: String, limit: u64) -> Result<(), String>;
    fn prefix(&self, state: Vec<u8>, read_seconds: f64, arrived: Instant) -> Result<(), String>;
    fn conversation_chunk(&self, for_id: Option<String>, arrived_at: Instant);
    fn conversation_ready(&self, for_id: Option<String>, result: Result<(Vec<u8>, f64), String>);
}

const WORKER_HEARTBEAT_INTERVAL: Duration = Duration::from_secs(15);
const WORKER_PROGRESS_FRESH_MS: u64 = 45_000;

/// Lock-free stdin reader loop driving any [`WorkerSink`] (both `qwen4exp` and on-demand engines).
/// Never acquires an engine mutex: `cancel` flips per-job atomics immediately and large binary
/// frames are reassembled from 4 MiB chunks without blocking control messages.
pub(crate) fn serve_sink<W: WorkerSink>(
    sink: W,
    text: Arc<Text>,
    output: Output,
    tracker: Arc<JobTracker>,
) -> Result<(), String> {
    let stdin = std::io::stdin();
    let reader = stdin.lock();
    serve_sink_reader(sink, text, output, tracker, reader)
}

fn serve_sink_reader<W: WorkerSink, R: BufRead>(
    sink: W,
    text: Arc<Text>,
    output: Output,
    tracker: Arc<JobTracker>,
    mut reader: R,
) -> Result<(), String> {
    let hb_stop = Arc::new(AtomicBool::new(false));
    let hb_thread = {
        let stop = Arc::clone(&hb_stop);
        let tracker = Arc::clone(&tracker);
        let output = output.clone();
        std::thread::Builder::new()
            .name("straydog-heartbeat".into())
            .spawn(move || {
                let mut last_seq = straydog_engine::progress::seq();
                let mut since_beat = Instant::now();
                while !stop.load(Ordering::Relaxed) {
                    std::thread::sleep(Duration::from_millis(500));
                    if stop.load(Ordering::Relaxed) {
                        break;
                    }
                    if since_beat.elapsed() < WORKER_HEARTBEAT_INTERVAL {
                        continue;
                    }
                    since_beat = Instant::now();
                    let active = tracker.active_count();
                    if active == 0 {
                        continue;
                    }
                    let seq = straydog_engine::progress::seq();
                    if seq != last_seq || (seq > 0 && straydog_engine::progress::idle_ms() < WORKER_PROGRESS_FRESH_MS) {
                        last_seq = seq;
                        let mut hb = json!({
                            "event": "heartbeat",
                            "active": active,
                            "pressure": tracker.pressure_str(),
                        });
                        if let Some(eff) = tracker.effective_parallel() {
                            hb["effective_parallel"] = eff.into();
                        }
                        output.send(&hb);
                    }
                }
            })
            .ok()
    };

    let mut chunks = crate::frames::ChunkAssembler::new();
    let mut line = Vec::new();
    let result = loop {
        for stale_key in chunks.expire_stale(Instant::now(), KEPT_INTER_CHUNK_PATIENCE) {
            if let Some(rest) = stale_key.strip_prefix("conversation:") {
                let for_id = if rest.is_empty() { None } else { Some(rest.to_string()) };
                sink.conversation_ready(for_id, Err("chunk transfer stalled".into()));
            }
        }
        line.clear();
        let read = (&mut reader).take(FRAME_BYTES as u64 + 1).read_until(b'\n', &mut line);
        match read {
            Ok(0) => break Ok(()),
            Ok(_) if line.len() > FRAME_BYTES || !line.ends_with(b"\n") => break Err("invalid Straydog IPC frame".into()),
            Ok(_) => {}
            Err(exc) => break Err(exc.to_string()),
        }
        let request = std::str::from_utf8(&line).ok().and_then(|text| pyjson::parse(text).ok());
        let Some(request @ pyjson::Value::Object(_)) = request else { break Err("invalid Straydog request".into()) };
        let Some(id) = request.get("id").and_then(pyjson::Value::as_str).map(str::to_string) else {
            break Err("invalid Straydog request".into());
        };
        if id.len() > 64 {
            break Err("invalid Straydog request id".into());
        }
        match request.get("command").and_then(pyjson::Value::as_str) {
            Some("shutdown") => break Ok(()),
            Some("cancel") => {
                tracker.cancel(&id);
            }
            Some("tokenize") => {
                let Some(content) = request.get("text").and_then(pyjson::Value::as_str) else {
                    break Err("Straydog tokenize needs text".into());
                };
                match text.encode(content) {
                    Ok(ids) => output.send(&json!({"id": id, "event": "count", "tokens": ids.len()})),
                    Err(exc) => output.send(&json!({"id": id, "event": "error", "message": exc.to_string(), "fatal": false})),
                }
            }
            Some("warm_state") => {
                behind::arrive();
                if let Err(message) = sink.warm_state(id.clone()) {
                    output.send(&json!({"id": id, "event": "error", "message": message, "fatal": false}));
                }
            }
            Some("warm") => {
                let state = request
                    .get("state")
                    .and_then(|state| serde_json::from_str(&pyjson::dumps(state)).ok())
                    .unwrap_or(Value::Null);
                if let Err(message) = sink.warm(state) {
                    eprintln!("Straydog cannot warm up: {message}");
                }
            }
            Some("prefix_state") => {
                behind::arrive();
                let digest = request.get("digest").and_then(pyjson::Value::as_str).map(str::to_string);
                if let Err(message) = sink.prefix_state(id.clone(), digest) {
                    output.send(&json!({"id": id, "event": "error", "message": message, "fatal": false}));
                }
            }
            Some("conversation_state") => {
                behind::arrive();
                let limit = match request.get("limit") {
                    Some(pyjson::Value::Int(limit)) if *limit >= 0 => (*limit as u64).min(crate::frames::BODY_LIMIT),
                    _ => crate::frames::BODY_LIMIT,
                };
                if let Err(message) = sink.conversation_state(id.clone(), limit) {
                    output.send(&json!({"id": id, "event": "conversation_state", "bytes": 0, "reason": message}));
                }
            }
            Some("conversation_tokens") => {
                let ch = match crate::frames::ChunkHeader::from_pyjson(&request) {
                    Ok(ch) => ch,
                    Err(message) => break Err(message),
                };
                let body = match crate::frames::read_body(&mut reader, ch.bytes) {
                    Ok(body) => body,
                    Err(message) => break Err(message),
                };
                let slot = match request.get("slot") {
                    Some(pyjson::Value::Int(slot)) if *slot >= 0 => *slot as usize,
                    _ => 0,
                };
                let key = format!("kept-tokens:{slot}");
                let reason = request.get("reason").and_then(pyjson::Value::as_str).map(str::to_string);
                match chunks.push(&key, ch, body, reason, Instant::now()) {
                    Ok(Some(crate::frames::Assembled::Complete { data, .. })) => {
                        if let Err(message) = keep_tokens(&data, slot) {
                            eprintln!("Straydog conversation: not kept ({message})");
                        }
                    }
                    Ok(Some(crate::frames::Assembled::Aborted { .. })) | Ok(None) => {}
                    Err(message) => break Err(message),
                }
            }
            Some("conversation") => {
                let ch = match crate::frames::ChunkHeader::from_pyjson(&request) {
                    Ok(ch) => ch,
                    Err(message) => break Err(message),
                };
                // (the body is read whatever it is for: the pipe stays in step)
                let body = match crate::frames::read_body(&mut reader, ch.bytes) {
                    Ok(body) => body,
                    Err(message) => break Err(message),
                };
                let arrived_at = Instant::now();
                let reason = request
                    .get("reason")
                    .and_then(pyjson::Value::as_str)
                    .unwrap_or("the server sent no state")
                    .to_string();
                let read_seconds = match request.get("read_seconds") {
                    Some(pyjson::Value::Float(seconds)) => *seconds,
                    _ => 0.0,
                };
                let for_id = request.get("for_id").and_then(pyjson::Value::as_str).map(str::to_string);
                let transfer_key = format!("conversation:{}", for_id.as_deref().unwrap_or(&id));
                if !ch.abort {
                    sink.conversation_chunk(for_id.clone(), arrived_at);
                }
                match chunks.push(&transfer_key, ch, body, Some(reason.clone()), arrived_at) {
                    Ok(Some(crate::frames::Assembled::Complete { data, .. })) => {
                        let outcome = if !data.is_empty() { Ok((data, read_seconds)) } else { Err(reason) };
                        sink.conversation_ready(for_id, outcome);
                    }
                    Ok(Some(crate::frames::Assembled::Aborted { reason })) => {
                        sink.conversation_ready(for_id, Err(reason.unwrap_or_else(|| "the server aborted the transfer".into())));
                    }
                    Ok(None) => {}
                    Err(message) => break Err(message),
                }
            }
            Some("prefix") => {
                let arrived = Instant::now();
                let ch = match crate::frames::ChunkHeader::from_pyjson(&request) {
                    Ok(ch) => ch,
                    Err(message) => break Err(message),
                };
                let body = match crate::frames::read_body(&mut reader, ch.bytes) {
                    Ok(body) => body,
                    Err(message) => break Err(message),
                };
                let read_seconds = match request.get("read_seconds") {
                    Some(pyjson::Value::Float(seconds)) => *seconds,
                    _ => 0.0,
                };
                let reason = request.get("reason").and_then(pyjson::Value::as_str).map(str::to_string);
                let transfer_key = format!("prefix:{id}");
                match chunks.push(&transfer_key, ch, body, reason, arrived) {
                    Ok(Some(crate::frames::Assembled::Complete { data, started })) => {
                        let _ = sink.prefix(data, read_seconds, started);
                    }
                    Ok(Some(crate::frames::Assembled::Aborted { reason })) => {
                        eprintln!("Straydog prefix: aborted ({})", reason.unwrap_or_else(|| "cancelled".into()));
                    }
                    Ok(None) => {}
                    Err(message) => break Err(message),
                }
            }
            Some("chat") if matches!(request.get("body"), Some(pyjson::Value::Object(_))) => {
                behind::arrive();
                let started = Instant::now();
                let cancel = tracker.register(&id);
                let body = request.get("body").unwrap().clone();
                if let Err(message) = sink.chat(id.clone(), body, cancel, started) {
                    tracker.finish(&id);
                    output.send(&json!({"id": id, "event": "error", "message": message, "fatal": true}));
                    break Err(message);
                }
            }
            _ => break Err("unsupported Straydog command".into()),
        }
    };
    tracker.cancel_all();
    hb_stop.store(true, Ordering::SeqCst);
    drop(sink);
    if let Some(hb) = hb_thread {
        let _ = hb.join();
    }
    result
}

enum ServedCmd {
    Chat { id: String, body: pyjson::Value, cancel: Arc<AtomicBool>, started: Instant },
    WarmState { id: String },
    Warm(Value),
    PrefixState { id: String, digest: Option<String> },
    ConversationState { id: String, limit: u64 },
}

struct ServedSink<S: Served + 'static> {
    tx: mpsc::Sender<ServedCmd>,
    engine: Arc<Mutex<S>>,
}

impl<S: Served + 'static> WorkerSink for ServedSink<S> {
    fn chat(&self, id: String, body: pyjson::Value, cancel: Arc<AtomicBool>, started: Instant) -> Result<(), String> {
        self.tx.send(ServedCmd::Chat { id, body, cancel, started }).map_err(|_| "the Straydog model thread has stopped".into())
    }
    fn warm_state(&self, id: String) -> Result<(), String> {
        self.tx.send(ServedCmd::WarmState { id }).map_err(|_| "the Straydog model thread has stopped".into())
    }
    fn warm(&self, state: Value) -> Result<(), String> {
        self.tx.send(ServedCmd::Warm(state)).map_err(|_| "the Straydog model thread has stopped".into())
    }
    fn prefix_state(&self, id: String, digest: Option<String>) -> Result<(), String> {
        self.tx.send(ServedCmd::PrefixState { id, digest }).map_err(|_| "the Straydog model thread has stopped".into())
    }
    fn conversation_state(&self, id: String, limit: u64) -> Result<(), String> {
        self.tx.send(ServedCmd::ConversationState { id, limit }).map_err(|_| "the Straydog model thread has stopped".into())
    }
    fn prefix(&self, state: Vec<u8>, read_seconds: f64, arrived: Instant) -> Result<(), String> {
        S::prefix_in_background(&self.engine, state, read_seconds, arrived);
        Ok(())
    }
    fn conversation_chunk(&self, for_id: Option<String>, _arrived_at: Instant) {
        notify_kept_chunk(for_id.as_deref());
    }
    fn conversation_ready(&self, for_id: Option<String>, result: Result<(Vec<u8>, f64), String>) {
        deliver_kept(for_id.as_deref(), result);
    }
}

/// Drive a [`Served`] engine on a single dedicated model thread behind the lock-free stdin reader.
pub(crate) fn serve<S: Served + 'static>(engine: Arc<Mutex<S>>, text: Arc<Text>, output: Output) -> Result<(), String> {
    let tracker = JobTracker::new();
    let (tx, rx) = mpsc::channel::<ServedCmd>();
    let model_thread = {
        let engine = Arc::clone(&engine);
        let text = Arc::clone(&text);
        let output = output.clone();
        let tracker = Arc::clone(&tracker);
        std::thread::Builder::new()
            .name("straydog-model".into())
            .spawn(move || {
                let _panic_guard = ModelThreadGuard::new(Arc::clone(&tracker), output.clone());
                for cmd in rx {
                    match cmd {
                        ServedCmd::Chat { id, body, cancel, started } => {
                            let terminal = generate_at(&engine, &text, &output, &id, &body, &cancel, started);
                            tracker.finish(&id);
                            output.send(&terminal);
                            if terminal["event"] == "done" {
                                if let Ok(mut eng) = engine.lock() {
                                    eng.after_request();
                                }
                            }
                        }
                        ServedCmd::WarmState { id } => {
                            let mut eng = engine.lock().unwrap();
                            match eng.warm_state() {
                                Ok(state) => output.send(&json!({"id": id, "event": "warm_state", "state": state, "overview": eng.overview()})),
                                Err(message) => output.send(&json!({"id": id, "event": "error", "message": message, "fatal": false})),
                            }
                        }
                        ServedCmd::Warm(state) => {
                            if let Err(message) = S::warm_in_background(&engine, &state) {
                                eprintln!("Straydog cannot warm up: {message}");
                            }
                        }
                        ServedCmd::PrefixState { id, digest } => {
                            let state = engine.lock().unwrap().prefix_state(digest.as_deref());
                            match state {
                                Ok(Some((_, bytes))) if bytes.len() as u64 > crate::frames::BODY_LIMIT => {
                                    output.send(&json!({"id": id, "event": "prefix_state", "bytes": 0, "reason": "too large"}));
                                }
                                Ok(Some((mut header, bytes))) => {
                                    header["id"] = id.clone().into();
                                    header["event"] = "prefix_state".into();
                                    output.send_with_body(&header, bytes);
                                }
                                Ok(None) => output.send(&json!({"id": id, "event": "prefix_state", "bytes": 0})),
                                Err(message) => output.send(&json!({"id": id, "event": "error", "message": message, "fatal": false})),
                            }
                        }
                        ServedCmd::ConversationState { id, limit } => {
                            let state = engine.lock().unwrap().conversation_state(limit);
                            match state {
                                Ok(Some((mut header, bytes))) => {
                                    header["id"] = id.clone().into();
                                    header["event"] = "conversation_state".into();
                                    output.send_with_body(&header, bytes);
                                }
                                Ok(None) => output.send(&json!({"id": id, "event": "conversation_state", "bytes": 0, "reason": "the model holds no conversation to keep"})),
                                Err(message) => output.send(&json!({"id": id, "event": "conversation_state", "bytes": 0, "reason": message})),
                            }
                        }
                    }
                }
            })
            .map_err(|exc| exc.to_string())?
    };
    let sink = ServedSink { tx, engine };
    let result = serve_sink(sink, text, output, tracker);
    let _ = model_thread.join();
    result
}

fn qwen_decode_quantum() -> usize {
    std::env::var("STRAYDOG_DECODE_QUANTUM")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .map_or(DEFAULT_DECODE_QUANTUM, |n| n.clamp(1, 1024))
}

struct QwenQueuedRun {
    id: String,
    body: pyjson::Value,
    cancel: Arc<AtomicBool>,
    started: Instant,
    prompt_len: usize,
    max_new: usize,
    skip_kept: bool,
    kept_ready: Option<(usize, Result<(Vec<u8>, f64), String>, Instant)>,
    bypass_count: usize,
    /// Last Host Park slab size that could not be allocated due to RAM floor (`0` = not deferred).
    slab_defer_bytes: u64,
    park_slab: Option<Box<[u32]>>,
}

struct QwenWaitingKept {
    q: QwenQueuedRun,
    kept_slot: usize,
    prompt_len: usize,
    encode_seconds: f64,
    rx: mpsc::Receiver<KeptEvent>,
    requested_at: Instant,
    first_chunk_seen: bool,
    last_chunk_at: Instant,
}

enum QwenStartOutcome<'t> {
    Started(QwenActiveTask<'t>),
    Cancelled,
    WaitingKept(QwenWaitingKept),
    /// Overcommitted admission needs a Host Park slab of `slab_bytes`, allocated & page-touched
    /// outside `engine.lock()` before re-entering `start_qwen_active_task`.
    NeedParkSlab {
        q: QwenQueuedRun,
        slab_bytes: u64,
    },
    /// This candidate did not fit in current VRAM / Host Park budget; try subsequent candidates
    /// within the bounded bypass window.
    DeferredKvOrSlab(QwenQueuedRun),
    /// Host RAM pressure (`HOST_NO_MEMORY`) with another active slot; clamp parallel to 1 and break.
    RequeueRam(QwenQueuedRun),
}

/// Phase D: Preempted `SharedPaged` task whose VRAM state is parked in its task-owned `park_slab`.
struct QwenPreemptedTask<'t> {
    active: QwenActiveTask<'t>,
    parked: straydog_engine::model::ParkedSlotRecord,
    /// Number of newer queued requests allowed to bypass this parked task (capped at `MAX_BYPASS_SKIPS`).
    bypass_count: usize,
}

/// Maximum number of younger queued candidates allowed to bypass a blocked head request.
const MAX_BYPASS_SKIPS: usize = 8;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum QueueCandidateAction {
    TryAdmit,
    SkipCandidate,
    StopScan,
}

/// Candidate-level admission decision preserving the `ram_low` solo-1 guarantee (`HIGH-2`):
/// - Under `pressure == "ram"`, stops scanning once `active_len >= effective_parallel` (`1`),
///   while ALWAYS admitting the 1st solo request when `active_len == 0`.
/// - Under non-RAM pressure (e.g. `"vram"`), skips only the oversized candidate so smaller queued
///   requests can bypass within `MAX_BYPASS_SKIPS`.
fn decide_queue_candidate_action(
    active_len: usize,
    pressure: &str,
    effective_parallel: usize,
) -> QueueCandidateAction {
    if pressure == "ram" {
        if active_len >= effective_parallel {
            QueueCandidateAction::StopScan
        } else {
            QueueCandidateAction::TryAdmit
        }
    } else if active_len >= effective_parallel {
        QueueCandidateAction::SkipCandidate
    } else {
        QueueCandidateAction::TryAdmit
    }
}

/// Candidate scan window enforcing the `MAX_BYPASS_SKIPS = 8` anti-starvation barrier on queue head.
fn queue_bypass_window(queue_len: usize, head_bypass_count: usize) -> usize {
    if queue_len == 0 {
        0
    } else if head_bypass_count >= MAX_BYPASS_SKIPS {
        1
    } else {
        queue_len.min(MAX_BYPASS_SKIPS + 1)
    }
}

/// Re-evaluate whether a previously slab-deferred candidate still needs to be skipped without
/// re-tokenizing: if `current_needed_slab == 0` (e.g. active tasks finished and candidate is now
/// solo), NEVER skip even if host RAM has not increased (`HIGH-1`).
fn should_skip_deferred_slab(defer_slab: u64, current_needed_slab: u64, avail_bytes: u64) -> bool {
    if defer_slab == 0 || current_needed_slab == 0 {
        return false;
    }
    avail_bytes > 0
        && avail_bytes.saturating_sub(current_needed_slab)
            < straydog_engine::paged_kv::HOST_PARK_FREE_FLOOR_BYTES
}

/// Allocate and page-touch a 4-byte-aligned Host Park slab (`Box<[u32]>`) OUTSIDE `engine.lock()`,
/// verifying `avail - slab_bytes >= TEND_FLOOR_BYTES + 2 GiB` (`HOST_PARK_FREE_FLOOR_BYTES`).
fn allocate_host_park_slab(slab_bytes: u64) -> Option<Box<[u32]>> {
    if slab_bytes == 0 {
        return None;
    }
    let avail = straydog_engine::host::available_bytes();
    if avail > 0 && avail.saturating_sub(slab_bytes) < straydog_engine::paged_kv::HOST_PARK_FREE_FLOOR_BYTES {
        return None;
    }
    let words = usize::try_from(slab_bytes.div_ceil(4)).ok()?;
    let mut buf = Vec::new();
    buf.try_reserve_exact(words).ok()?;
    buf.resize(words, 0u32);
    Some(buf.into_boxed_slice())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum QwenStepStatus {
    Continue,
    Done,
    NeedPagedPreempt,
}

struct QwenActiveTask<'t> {
    id: String,
    slot: usize,
    admit_seq: u64,
    park_slab: Option<Box<[u32]>>,
    body: pyjson::Value,
    cancel: Arc<AtomicBool>,
    started: Instant,
    encode_seconds: f64,
    image_seconds: f64,
    kept_seconds: Option<f64>,
    prompt_len: usize,
    image_count: usize,
    agreed: Vec<u32>,
    image_spans: Vec<ImageSpan>,
    max_new: usize,
    sampling: Sampling,
    seed: u64,
    checkpoint: bool,
    thinking: bool,
    think_close: Option<u32>,
    any_close: Option<u32>,
    tool_open: Option<u32>,
    tool_close: Option<u32>,
    stream: Option<straydog_engine::text::Detokenizer<'t>>,
    generated: usize,
    first_text: Option<f64>,
    decode_error: Option<Failure>,
    read: (usize, usize),
    guarding: bool,
    guard: LoopGuard,
    reply: Vec<u32>,
    waiting: Vec<u32>,
    sent: usize,
    found_loop: Option<(usize, usize)>,
    loops: usize,
    loop_dropped: usize,
    constraint: Option<Constraint>,
    task: QwenTask,
    first_metrics: Option<serde_json::Map<String, Value>>,
}

fn emit_qwen_live_token(
    id: &str,
    started: Instant,
    generated: &mut usize,
    first_text: &mut Option<f64>,
    think_close: &mut Option<u32>,
    any_close: Option<u32>,
    stream: &mut Option<straydog_engine::text::Detokenizer<'_>>,
    decode_error: &mut Option<Failure>,
    output: &Output,
    token: u32,
) {
    *generated += 1;
    let Some(detok) = stream.as_mut() else { return };
    match detok.push(token) {
        Ok(delta) => {
            let ended = *think_close == Some(token);
            let delta = reply_text(delta, token, any_close);
            if !delta.is_empty() {
                first_text.get_or_insert_with(|| started.elapsed().as_secs_f64());
                output.send(&json!({"id": id, "event": "delta", "content": delta, "tokens": *generated}));
            }
            if ended {
                *think_close = None;
                output.send(&json!({"id": id, "event": "reasoning_end", "tokens": *generated}));
            }
        }
        Err(exc) => {
            decode_error.get_or_insert_with(|| session_lost(exc.to_string()));
        }
    }
}

fn qwen_failure_event(id: &str, failure: Failure) -> Value {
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

fn start_qwen_active_task<'t>(
    engine: &mut Engine,
    text: &'t Text,
    output: &Output,
    q: QwenQueuedRun,
    has_other_active: bool,
) -> Result<QwenStartOutcome<'t>, (String, Failure)> {
    use pyjson::Value as Py;
    let QwenQueuedRun {
        id,
        body,
        cancel,
        started,
        skip_kept,
        kept_ready,
        bypass_count,
        slab_defer_bytes,
        park_slab,
        ..
    } = q;
    if cancel.load(Ordering::SeqCst) {
        let done = json!({
            "id": id, "event": "done", "finish_reason": "cancelled",
            "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0, "cached_tokens": 0},
            "gpu": gpu_info_or_null(engine.model.info(), "qwen_multi.cancel"),
            "timings": {"encode_seconds": started.elapsed().as_secs_f64()},
        });
        output.send(&done);
        return Ok(QwenStartOutcome::Cancelled);
    }
    let fail = |f: Failure| (id.clone(), f);
    engine
        .vram_ready()
        .map_err(|message| fail(engine_lost(format!("{message}. Restart the worker before retrying."))))?;
    engine.requests += 1;
    engine
        .more_vram(false, "request")
        .map_err(|message| fail(engine_failed(message, "adjusting the GPU memory budget")))?;

    let messages = body.get("messages").ok_or_else(|| fail(refused("'messages'")))?;
    let (messages, images) = images::take(messages).map_err(|e| fail(refused(e)))?;
    if !images.is_empty() {
        if let Err(reason) = &engine.vision {
            return Err(fail(refused(format!("this model reads no images: {reason}"))));
        }
        if engine.model.prefill_batch_size < 2 {
            return Err(fail(refused("this model reads no images with a prefill batch of one token: raise --batch-size")));
        }
    }
    let tools = body.get("tools").cloned().unwrap_or(Py::Null);
    let thinking = body.get("thinking").is_some_and(Py::truthy);
    let effort = match body.get("reasoning_effort") {
        None => "medium",
        Some(Py::Str(effort)) => effort.as_str(),
        Some(_) => return Err(fail(refused("invalid Straydog reasoning effort"))),
    };
    let defuse = |own: &str, assistant: bool| text.defuse_own(own, assistant).into_owned();
    let (messages_defused, tools_defused) = (chat::defuse_messages(&messages, &defuse), chat::defuse_tools(&tools, &defuse));
    let prompt = if images.is_empty() {
        engine.template.render(&messages_defused, &tools_defused, thinking, effort)
    } else {
        engine.template.render_parts(&messages_defused, &tools_defused, thinking, effort)
    }
    .map_err(|exc| fail(refused(exc.0)))?;
    let unreasoned = thinking && matches!(body.get("reasoning"), Some(Py::Bool(false)));
    let (prompt, thinking) = match unreasoned.then(|| reasoning_closed(&prompt)).flatten() {
        Some(closed) => (closed, false),
        None => (prompt, thinking),
    };
    let (ids, prepared, spans) = if images.is_empty() {
        let ids = text.encode(&prompt).map_err(|e| fail(Failure::from(e)))?;
        (ids, Vec::new(), Vec::new())
    } else {
        let pieces = images::pieces(&prompt, images.len()).map_err(|e| fail(refused(e)))?;
        let kept_grid = |digest: &[u8; 32]| engine.encoded.iter().find(|(kept, _, _)| kept == digest).map(|&(_, _, grid)| grid);
        let gone: Vec<[u8; 32]> = images
            .iter()
            .filter_map(|image| match image {
                images::Taken::Held(digest) if kept_grid(digest).is_none() => Some(*digest),
                _ => None,
            })
            .collect();
        if !gone.is_empty() {
            return Err(fail(not_held(&gone)));
        }
        let prepared: Vec<images::QwenImage> = images
            .iter()
            .map(|image| match image {
                images::Taken::Held(digest) => Ok(images::known_qwen(*digest, kept_grid(digest).expect("a kept image"))),
                images::Taken::Bytes(bytes) => {
                    let digest = images::digest(bytes);
                    match kept_grid(&digest) {
                        Some(grid) => Ok(images::known_qwen(digest, grid)),
                        None => images::prepare_qwen(bytes),
                    }
                }
            })
            .collect::<Result<_, _>>()
            .map_err(|e| fail(refused(e)))?;
        let (ids, spans) = images::qwen_ids(text, &pieces, &prepared).map_err(|e| fail(Failure::from(e)))?;
        (ids, prepared, spans)
    };
    let encode_seconds = started.elapsed().as_secs_f64();
    let context = engine.model.context;
    let max_new = match body.get("max_tokens") {
        None => 512,
        Some(Py::Null) => context as i128 - ids.len() as i128,
        Some(Py::Int(value)) => *value,
        Some(_) => return Err(fail(refused("Straydog max_tokens must be an integer"))),
    };
    let checkpoint = match body.get("checkpoint") {
        None => true,
        Some(Py::Bool(value)) => *value,
        Some(_) => return Err(fail(refused("Straydog checkpoint must be a boolean"))),
    };
    let temperature = match body.get("temperature") {
        None => 0.0,
        Some(Py::Int(value)) => *value as f64,
        Some(Py::Float(value)) => *value,
        Some(Py::Bool(value)) => f64::from(u8::from(*value)),
        Some(_) => return Err(fail(refused("invalid Straydog temperature"))),
    };
    let number = |key: &str, neutral: f64| match body.get(key) {
        None | Some(Py::Null) => Ok(neutral),
        Some(Py::Int(value)) => Ok(*value as f64),
        Some(Py::Float(value)) => Ok(*value),
        Some(_) => Err(fail(refused(format!("invalid Straydog {key}")))),
    };
    let top_k = match body.get("top_k") {
        None | Some(Py::Null) => 0,
        Some(Py::Int(value)) if (0..=1_000_000).contains(value) => *value as usize,
        Some(_) => return Err(fail(refused("invalid Straydog top_k"))),
    };
    let sampling = Sampling {
        temperature,
        top_k,
        top_p: number("top_p", 1.0)?,
        min_p: number("min_p", 0.0)?,
        presence_penalty: number("presence_penalty", 0.0)?,
    };
    let seed = match body.get("seed") {
        None => 0,
        Some(Py::Int(value)) if *value >= 0 => *value as u64,
        Some(_) => return Err(fail(refused("invalid Straydog seed"))),
    };
    let max_new = fitted_max_new(ids.len(), max_new, context);
    if ids.is_empty() || max_new < 1 || max_new > context as i128 || ids.len() as i128 + max_new > context as i128 {
        return Err(fail(refused("Straydog prompt plus output exceeds the allocated context")));
    }
    sampling.check().map_err(|e| fail(refused(e)))?;
    let constraint = Constraint::from_request(body.get("constraint").unwrap_or(&Py::Null), text.token_bytes(), &END_TOKENS, thinking)
        .map_err(|e| fail(refused(e)))?;
    let constraint = Constraint::suppressing(constraint, body.get("suppress").unwrap_or(&Py::Null), text.token_bytes())
        .map_err(|e| fail(refused(e)))?;
    let image_started = Instant::now();
    let image_rows = if spans.is_empty() {
        Vec::new()
    } else {
        let Some(rows) = engine.image_rows(&prepared, &spans, &cancel).map_err(fail)? else {
            let done = json!({
                "id": id, "event": "done", "finish_reason": "cancelled",
                "usage": {"prompt_tokens": ids.len(), "completion_tokens": 0, "total_tokens": ids.len(), "cached_tokens": 0},
                "gpu": gpu_info_or_null(engine.model.info(), "qwen_multi.image_cancel"),
                "timings": {"encode_seconds": encode_seconds, "images": spans.len()},
            });
            output.send(&done);
            return Ok(QwenStartOutcome::Cancelled);
        };
        rows
    };
    let image_seconds = image_started.elapsed().as_secs_f64();
    let turn = match &messages_defused {
        Py::Array(items) => items.last().and_then(|last| last.get("role")).and_then(Py::as_str) != Some("tool"),
        _ => true,
    };
    let max_new = max_new as usize;
    // Align prompt tokens against the best candidate slot (read-only) and check whether a kept
    // conversation state must be fetched BEFORE acquiring a slot or blocking under `engine.lock()` (P1-3).
    let peek_slot = engine.model.peek_slot_for_prompt(&ids);
    let align_for_slot = |model: &Model, slot_opt: Option<usize>| -> Result<Vec<u32>, Failure> {
        let held = slot_opt.map_or(&[][..], |s| model.held_slot(s));
        let mut aligned = if spans.is_empty() {
            let sh = ids.iter().zip(held).take_while(|(a, b)| a == b).count();
            let mut aligned = if sh < held.len() && sh < ids.len() {
                let (count, at) = text.reach(held, &prompt);
                if count > sh {
                    let mut kept = held[..count].to_vec();
                    let tail = text.encode(&prompt[at..]).map_err(Failure::from)?;
                    kept.extend(tail);
                    kept
                } else {
                    ids.clone()
                }
            } else {
                ids.clone()
            };
            if let Some(s) = slot_opt {
                aligned = model.agree_with_held_slot(s, &aligned, &text.token_bytes());
            }
            if aligned.len() >= context { ids.clone() } else { aligned }
        } else if let Some(s) = slot_opt {
            let aligned = model.agree_with_held_slot(s, &ids, &text.token_bytes());
            if aligned.len() >= context { ids.clone() } else { aligned }
        } else {
            ids.clone()
        };
        for kept in kept_tokens() {
            if !aligned.starts_with(&kept) {
                let candidate = model.agree_with(&aligned, &kept, &text.token_bytes());
                if candidate.len() > kept.len() && candidate.len() < context && candidate.starts_with(&kept) {
                    aligned = candidate;
                    break;
                }
            }
        }
        Ok(aligned)
    };
    let pre_agreed = align_for_slot(&engine.model, peek_slot).map_err(fail)?;
    if !skip_kept && kept_ready.is_none() {
        if let Some((kept_slot, wanted)) = check_kept_needed(&engine.model, &pre_agreed) {
            let peek_held = peek_slot.map_or(&[][..], |s| engine.model.held_slot(s));
            let peek_common = peek_held.iter().zip(&pre_agreed).take_while(|(a, b)| a == b).count();
            if peek_common >= wanted {
                drop_kept_slot(kept_slot);
            } else {
                let now = Instant::now();
                let (sender, receiver) = mpsc::channel();
                kept().waiting.insert(id.clone(), sender);
                output.send(&json!({"id": id, "event": "conversation_wanted", "tokens": wanted, "slot": kept_slot}));
                return Ok(QwenStartOutcome::WaitingKept(QwenWaitingKept {
                    q: QwenQueuedRun {
                        id,
                        body,
                        cancel,
                        started,
                        prompt_len: ids.len(),
                        max_new,
                        skip_kept: false,
                        kept_ready: None,
                        bypass_count,
                        slab_defer_bytes,
                        park_slab,
                    },
                    kept_slot,
                    prompt_len: ids.len(),
                    encode_seconds,
                    rx: receiver,
                    requested_at: now,
                    first_chunk_seen: false,
                    last_chunk_at: now,
                }));
            }
        }
    }
    // Align prompt tokens against the peeked slot's held sequence BEFORE `acquire_slot` so
    // SharedPaged KV preserves every reused prefix page (even when re-tokenization shifts
    // boundaries) and reserves the exact aligned `agreed.len() + max_new` budget up front.
    let peeked_slot = engine.model.peek_slot_for_prompt(&ids);
    let pre_agreed = match align_for_slot(&engine.model, peeked_slot) {
        Ok(aligned) => aligned,
        Err(failure) => return Err(fail(failure)),
    };
    let (pre_agreed, pre_placed) = match images::spans_in(&spans, &ids, &pre_agreed) {
        Some(placed) => (pre_agreed, placed),
        None => (ids.clone(), spans.clone()),
    };
    let pre_max_new = max_new.min(context.saturating_sub(pre_agreed.len()));

    // Phase D: If admitting this overcommitted request requires a Host Park slab that we have not
    // allocated yet, return `NeedParkSlab` so the caller allocates and page-touches `Box<[u32]>`
    // outside `engine.lock()` without stalling active decoding.
    let needed_slab_bytes = engine.model.required_park_slab_bytes(pre_agreed.len(), pre_max_new);
    let held_slab_bytes = park_slab.as_ref().map_or(0u64, |b| (b.len() as u64) * 4);
    if needed_slab_bytes > 0 && held_slab_bytes < needed_slab_bytes {
        return Ok(QwenStartOutcome::NeedParkSlab {
            q: QwenQueuedRun {
                id,
                body,
                cancel,
                started,
                prompt_len: pre_agreed.len(),
                max_new: pre_max_new,
                skip_kept,
                kept_ready,
                bypass_count,
                slab_defer_bytes: 0,
                park_slab,
            },
            slab_bytes: needed_slab_bytes,
        });
    }

    let slot = match engine.model.acquire_slot(&pre_agreed, pre_max_new) {
        Ok(Some(slot)) => slot,
        Ok(None) if has_other_active => {
            // H1 / Phase D / LOW-5: Defer this candidate and drop any unattached slab so deferred
            // queued candidates never hold untracked host RAM while waiting.
            return Ok(QwenStartOutcome::DeferredKvOrSlab(QwenQueuedRun {
                id,
                body,
                cancel,
                started,
                prompt_len: pre_agreed.len(),
                max_new: pre_max_new,
                skip_kept,
                kept_ready,
                bypass_count,
                slab_defer_bytes: 0,
                park_slab: None,
            }));
        }
        Ok(None) => return Err(fail(refused("no free S1 slot available"))),
        Err(err) => return Err(fail(engine_failed(err, "acquire_slot"))),
    };
    if let Err(err) = engine.model.switch_slot(slot) {
        let _ = engine.model.finish_slot(slot, false);
        if has_other_active && err.ends_with(straydog_engine::gpu::HOST_NO_MEMORY) {
            // P1-4: Do not fail the incoming request when saving another Active slot hits host RAM
            // limits; requeue it so active task(s) can finish and free memory.
            return Ok(QwenStartOutcome::RequeueRam(QwenQueuedRun {
                id,
                body,
                cancel,
                started,
                prompt_len: pre_agreed.len(),
                max_new: pre_max_new,
                skip_kept,
                kept_ready,
                bypass_count,
                slab_defer_bytes: 0,
                park_slab: None,
            }));
        }
        return Err(fail(engine_failed(err, "switch_slot")));
    }
    let _ = take_prefix(&mut engine.model, &pre_agreed);
    let (agreed, placed) = (pre_agreed, pre_placed);
    let max_new = pre_max_new;
    let kept_seconds = kept_ready.and_then(|(kept_slot, arrived, requested_at)| {
        apply_kept_result(&mut engine.model, kept_slot, &agreed, arrived, requested_at)
    });
    let image_spans: Vec<ImageSpan> = placed
        .iter()
        .map(|&(index, start)| ImageSpan {
            start,
            grid: prepared[index].grid,
            rows: image_rows[index].clone().unwrap_or_default(),
        })
        .collect();
    engine.model.set_images(image_spans.clone());
    let task = match engine.model.start_task_on_slot(slot, &agreed, max_new, &sampling, seed, turn, checkpoint) {
        Ok(task) => task,
        Err(err) => {
            let _ = engine.model.finish_slot(slot, false);
            return Err(fail(engine_failed(err, "start_task_on_slot")));
        }
    };
    let (admit_seq, park_ticket) = engine.model.slot_admit_info(slot);
    let owned_slab = if park_ticket.is_some() { park_slab } else { None };
    let think_close = if thinking { text.added_token(THINK_CLOSE) } else { None };
    let any_close = text.added_token(THINK_CLOSE);
    let tool_open = text.added_token(TOOL_OPEN);
    let tool_close = text.added_token(TOOL_CLOSE);
    Ok(QwenStartOutcome::Started(QwenActiveTask {
        id,
        slot,
        admit_seq,
        park_slab: owned_slab,
        body,
        cancel,
        started,
        encode_seconds,
        image_seconds,
        kept_seconds,
        prompt_len: ids.len(),
        image_count: spans.len(),
        agreed,
        image_spans,
        max_new,
        sampling,
        seed,
        checkpoint,
        thinking,
        think_close,
        any_close,
        tool_open,
        tool_close,
        stream: Some(text.stream()),
        generated: 0,
        first_text: None,
        decode_error: None,
        read: (0, 0),
        guarding: loop_guarding(),
        guard: LoopGuard::new(),
        reply: Vec::new(),
        waiting: Vec::new(),
        sent: 0,
        found_loop: None,
        loops: 0,
        loop_dropped: 0,
        constraint,
        task,
        first_metrics: None,
    }))
}

fn step_qwen_active_task(
    engine: &mut Engine,
    text: &Text,
    output: &Output,
    active: &mut QwenActiveTask<'_>,
    budget: StepBudget,
    prefill_cap: Option<usize>,
    has_waiters: &dyn Fn() -> bool,
    should_yield_decode: &dyn Fn() -> bool,
) -> Result<QwenStepStatus, Failure> {
    if active.cancel.load(Ordering::SeqCst) {
        return Ok(QwenStepStatus::Done);
    }
    engine
        .model
        .switch_slot(active.slot)
        .map_err(|e| engine_failed(e, "switch_slot"))?;
    engine.model.set_images(active.image_spans.clone());

    let token_bytes = text.token_bytes();
    let looped_flag = AtomicBool::new(active.found_loop.is_some());
    let cancel_ref = &active.cancel;
    let stop = || cancel_ref.load(Ordering::SeqCst) || looped_flag.load(Ordering::SeqCst);
    let (mut reasoning, mut in_tool) = reply_places(&active.reply, active.think_close, active.tool_open, active.tool_close);

    let step_res = {
        let QwenActiveTask {
            ref id,
            started,
            ref mut think_close,
            any_close,
            tool_open,
            tool_close,
            ref mut stream,
            ref mut generated,
            ref mut first_text,
            ref mut decode_error,
            ref mut read,
            guarding,
            ref mut guard,
            ref mut reply,
            ref mut waiting,
            ref mut sent,
            ref mut found_loop,
            ref mut constraint,
            ref mut task,
            ..
        } = *active;
        let reasoning_close = *think_close;
        let cached = task.prefill_cached();
        let mut on_progress = |done: usize, total: usize| {
            *read = (done, total);
            output.send(&json!({"id": id, "event": "progress", "done": done, "total": total, "cached": cached}));
        };
        let mut on_token = |token: u32| {
            if found_loop.is_some() || decode_error.is_some() {
                return;
            }
            reply.push(token);
            let bounds = if reasoning { loop_guard::REASONING } else { loop_guard::ANSWER };
            let seen = guard.push(token, bounds, loop_guard::word(token_bytes.bytes_of(token)));
            if Some(token) == reasoning_close {
                reasoning = false;
            }
            if Some(token) == tool_open {
                in_tool = true;
            } else if Some(token) == tool_close {
                in_tool = false;
            }
            match seen {
                Seen::Loop { keep, period } if guarding && !in_tool => {
                    *found_loop = Some((keep, period));
                    looped_flag.store(true, Ordering::SeqCst);
                }
                Seen::Repeating if guarding && !in_tool => {
                    waiting.push(token);
                }
                _ => {
                    for waited in waiting.drain(..).chain([token]) {
                        *sent += 1;
                        emit_qwen_live_token(
                            id, started, generated, first_text, think_close, any_close,
                            stream, decode_error, output, waited,
                        );
                    }
                }
            }
        };
        task.step_with_prefill_cap_and_decode_yield(
            &mut engine.model,
            budget,
            prefill_cap,
            &stop,
            has_waiters,
            should_yield_decode,
            &mut on_progress,
            &mut on_token,
            constraint.as_mut(),
        )
    };
    if let Some(failure) = active.decode_error.take() {
        return Err(failure);
    }
    let outcome = match step_res {
        Ok(outcome) => outcome,
        Err(message) => {
            let failure = engine_failed(message, concat!(file!(), ":", line!(), " model.step"));
            if failure.fatal {
                eprintln!("Straydog failure place: {}", failure_place(active.read, active.generated, active.agreed.len(), &engine.model));
            }
            return Err(failure);
        }
    };
    if let Some((keep, period)) = active.found_loop.take() {
        return handle_qwen_loop_restart(engine, text, active, keep, period)
            .map(|cont| if cont { QwenStepStatus::Continue } else { QwenStepStatus::Done });
    }
    match outcome {
        StepOutcome::Yield { .. } => Ok(QwenStepStatus::Continue),
        StepOutcome::NeedPagedPreempt => Ok(QwenStepStatus::NeedPagedPreempt),
        StepOutcome::Done => {
            for waited in active.waiting.drain(..) {
                active.sent += 1;
                emit_qwen_live_token(
                    &active.id, active.started, &mut active.generated, &mut active.first_text,
                    &mut active.think_close, active.any_close, &mut active.stream, &mut active.decode_error,
                    output, waited,
                );
            }
            if let Some(failure) = active.decode_error.take() {
                return Err(failure);
            }
            Ok(QwenStepStatus::Done)
        }
    }
}

/// Handle a detected repetition loop on `active` (shared by E1 `step_qwen_active_task` and E2
/// `step_qwen_e2_batch`). Returns `Ok(true)` if the task was restarted with a ban constraint, or
/// `Ok(false)` if the reply should terminate now.
fn handle_qwen_loop_restart(
    engine: &mut Engine,
    text: &Text,
    active: &mut QwenActiveTask<'_>,
    keep: usize,
    period: usize,
) -> Result<bool, Failure> {
    if active.first_metrics.is_none() {
        active.task.finalize_profile(&mut engine.model, true);
        active.first_metrics = Some(active.task.take_metrics());
    }
    let cut = keep.max(active.sent);
    let refused_tok = active.reply.get(cut).copied();
    active.loops += 1;
    active.loop_dropped += active.reply.len().saturating_sub(cut);
    eprintln!(
        "Straydog loop guard: a loop of {period}-token blocks from token {} of the reply; {} tokens let go{}",
        keep.saturating_sub(period),
        active.reply.len().saturating_sub(cut),
        if active.loops == LOOPS_ENDING { ", the reply ends" } else { "" }
    );
    active.reply.truncate(cut);
    active.waiting.clear();
    active.guard.truncate(cut);
    if active.loops == LOOPS_ENDING || cut >= active.max_new || active.cancel.load(Ordering::SeqCst) {
        return Ok(false);
    }
    use pyjson::Value as Py;
    let rebuilt = Constraint::from_request(
        active.body.get("constraint").unwrap_or(&Py::Null),
        text.token_bytes(),
        &END_TOKENS,
        active.thinking,
    )
    .and_then(|held| Constraint::suppressing(held, active.body.get("suppress").unwrap_or(&Py::Null), text.token_bytes()))
    .map_err(refused)?;
    active.constraint = rebuilt;
    if let Some(held) = active.constraint.as_mut() {
        for &tok in &active.reply {
            held.advance(tok);
        }
    }
    if let Some(tok) = refused_tok {
        let steps = (2 * period).max(32) as u32;
        match active.constraint.as_mut() {
            Some(held) => held.ban(tok, steps),
            None => active.constraint = Some(Constraint::banning(text.token_bytes(), tok, steps)),
        }
    }
    let next_prompt: Vec<u32> = active.agreed.iter().chain(&active.reply).copied().collect();
    let remaining = active.max_new.saturating_sub(active.reply.len());
    if remaining == 0 {
        return Ok(false);
    }
    active.task = engine
        .model
        .start_task_on_slot(active.slot, &next_prompt, remaining, &active.sampling, active.seed, false, active.checkpoint)
        .map_err(|e| engine_failed(e, "loop_restart"))?;
    Ok(true)
}

/// Phase 4C: Run one shared multi-request batched prefill pass across all eligible prefill tasks.
/// Returns `(fatal_exit, ran_batch, need_paged_preempt)`.
fn step_qwen_prefill_batch(
    engine: &Arc<Mutex<Engine>>,
    output: &Output,
    tracker: &JobTracker,
    active_tasks: &mut Vec<QwenActiveTask<'_>>,
    active_decode_count: usize,
) -> (bool, bool, bool) {
    use straydog_engine::model::QwenPrefillBatchEntry;

    let eligible_mask: Vec<bool> = active_tasks
        .iter()
        .map(|a| !a.cancel.load(Ordering::SeqCst) && a.task.prefill_batch_eligible(!a.image_spans.is_empty()))
        .collect();
    let eligible_indices: Vec<usize> = eligible_mask
        .iter()
        .enumerate()
        .filter_map(|(idx, &ok)| ok.then_some(idx))
        .collect();
    if eligible_indices.len() < 2 {
        return (false, false, false);
    }

    let res = {
        let mut eng = engine.lock().unwrap();
        let _running = straydog_engine::banks::RequestRunning::begin();
        let mut callbacks: Vec<(Box<dyn Fn() -> bool + '_>, Box<dyn FnMut(usize, usize) + '_>)> =
            Vec::with_capacity(eligible_indices.len());
        let mut task_refs: Vec<&mut straydog_engine::model::QwenTask> = Vec::with_capacity(eligible_indices.len());

        for (active, &eligible) in active_tasks.iter_mut().zip(eligible_mask.iter()) {
            if !eligible {
                continue;
            }
            let cached = active.task.prefill_cached();
            let QwenActiveTask {
                ref id,
                ref cancel,
                ref mut read,
                ref mut task,
                ..
            } = *active;
            let cancel_fn: Box<dyn Fn() -> bool + '_> = Box::new(move || cancel.load(Ordering::SeqCst));
            let on_progress: Box<dyn FnMut(usize, usize) + '_> = Box::new(move |done: usize, total: usize| {
                *read = (done, total);
                output.send(&json!({"id": id, "event": "progress", "done": done, "total": total, "cached": cached}));
            });
            callbacks.push((cancel_fn, on_progress));
            task_refs.push(task);
        }

        let mut entries: Vec<QwenPrefillBatchEntry<'_>> = task_refs
            .into_iter()
            .zip(callbacks.iter_mut())
            .map(|(task, (cancel_fn, on_progress))| QwenPrefillBatchEntry {
                task,
                cancelled: &**cancel_fn,
                on_progress: &mut **on_progress,
            })
            .collect();

        eng.model.step_prefill_batch_tasks(&mut entries, active_decode_count)
    };

    match res {
        Ok(outcome) => {
            let ran = outcome.ran_batch;
            let need_preempt = outcome.need_paged_preempt;
            let mut failed_by_active: std::collections::HashMap<usize, String> = outcome
                .failed_entries
                .into_iter()
                .filter_map(|(entry_idx, msg)| eligible_indices.get(entry_idx).copied().map(|ai| (ai, msg)))
                .collect();
            let mut fatal_exit = false;
            for idx in (0..active_tasks.len()).rev() {
                if let Some(err_msg) = failed_by_active.remove(&idx) {
                    let failure = engine_failed(err_msg, concat!(file!(), ":", line!(), " model.step_prefill_batch_tasks"));
                    let mut fatal = failure.fatal || failure.class == ErrorClass::EngineLost;
                    let failed = active_tasks.remove(idx);
                    let slot = failed.slot;
                    let id = failed.id;
                    {
                        let mut eng = engine.lock().unwrap();
                        if let Err(exc) = eng.model.finish_slot(slot, false) {
                            eprintln!("Straydog could not release slot {slot} after prefill post-process error: {exc}");
                            fatal = true;
                        }
                        let adm = eng.model.admission_check(0);
                        tracker.set_pressure_str(adm.pressure);
                        tracker.set_effective_parallel(adm.effective_parallel);
                    }
                    tracker.finish(&id);
                    output.send(&qwen_failure_event(&id, failure));
                    if fatal {
                        fatal_exit = true;
                    }
                    continue;
                }
                if active_tasks[idx].task.phase().is_none() {
                    let finished = active_tasks.remove(idx);
                    let keep = !finished.cancel.load(Ordering::SeqCst);
                    let slot = finished.slot;
                    let id = finished.id.clone();
                    let (done_or_err, adm) = {
                        let mut eng = engine.lock().unwrap();
                        let done = build_qwen_active_done(&mut eng, finished, output);
                        let _ = eng.model.finish_slot(slot, keep);
                        let adm = eng.model.admission_check(0);
                        (done, adm)
                    };
                    tracker.set_pressure_str(adm.pressure);
                    tracker.set_effective_parallel(adm.effective_parallel);
                    match done_or_err {
                        Ok(mut done) => {
                            done["pressure"] = adm.pressure.into();
                            done["effective_parallel"] = adm.effective_parallel.into();
                            tracker.finish(&id);
                            output.send(&done);
                        }
                        Err(failure) => {
                            let fatal = failure.fatal || failure.class == ErrorClass::EngineLost;
                            tracker.finish(&id);
                            output.send(&qwen_failure_event(&id, failure));
                            if fatal {
                                fatal_exit = true;
                            }
                        }
                    }
                }
            }
            (fatal_exit, ran, need_preempt)
        }
        Err(message) => {
            let failure = engine_failed(message, concat!(file!(), ":", line!(), " model.step_prefill_batch_tasks"));
            let mut fatal = failure.fatal || failure.class == ErrorClass::EngineLost;
            let msg = failure.message.clone();
            if fatal {
                for active in active_tasks.drain(..) {
                    let slot = active.slot;
                    let id = active.id;
                    if let Ok(mut eng) = engine.lock() {
                        let _ = eng.model.finish_slot(slot, false);
                    }
                    tracker.finish(&id);
                    output.send(&qwen_failure_event(
                        &id,
                        Failure {
                            message: msg.clone(),
                            class: failure.class,
                            fatal: true,
                            kind: failure.kind,
                        },
                    ));
                }
                return (true, true, false);
            }
            // Non-fatal error: fail only participating prefill tasks so active decode tasks survive.
            for idx in (0..active_tasks.len()).rev() {
                if !eligible_mask[idx] {
                    continue;
                }
                let active = active_tasks.remove(idx);
                let slot = active.slot;
                let id = active.id;
                {
                    let mut eng = engine.lock().unwrap();
                    if let Err(exc) = eng.model.finish_slot(slot, false) {
                        eprintln!("Straydog could not release slot {slot} after prefill batch error: {exc}");
                        fatal = true;
                    }
                    let adm = eng.model.admission_check(0);
                    tracker.set_pressure_str(adm.pressure);
                    tracker.set_effective_parallel(adm.effective_parallel);
                }
                tracker.finish(&id);
                output.send(&qwen_failure_event(
                    &id,
                    Failure {
                        message: msg.clone(),
                        class: failure.class,
                        fatal,
                        kind: failure.kind,
                    },
                ));
            }
            (fatal, true, false)
        }
    }
}

/// Run one E2 Continuous Slot Batching round across all eligible decode tasks in `active_tasks`.
/// Returns `(fatal_exit, ran_batch, need_paged_preempt)`.
fn step_qwen_e2_batch(
    engine: &Arc<Mutex<Engine>>,
    text: &Text,
    output: &Output,
    tracker: &JobTracker,
    active_tasks: &mut Vec<QwenActiveTask<'_>>,
    rr_cursor: usize,
) -> (bool, bool, bool) {
    use straydog_engine::model::{QwenBatchEntry, QwenBatchTaskOutcome};

    let token_bytes = text.token_bytes();
    let eligible_mask: Vec<bool> = active_tasks
        .iter()
        .map(|a| {
            !a.cancel.load(Ordering::SeqCst)
                && a.task.e2_eligible(!a.image_spans.is_empty(), a.constraint.is_some())
        })
        .collect();
    let looped_flags: Vec<AtomicBool> = active_tasks
        .iter()
        .map(|a| AtomicBool::new(a.found_loop.is_some()))
        .collect();

    let batch_res = {
        let mut eng = engine.lock().unwrap();
        let _running = straydog_engine::banks::RequestRunning::begin();
        // Build per-task closures referencing disjoint fields of each `QwenActiveTask`.
        let mut callbacks: Vec<(
            Box<dyn Fn() -> bool + '_>,
            Box<dyn FnMut(u32) + '_>,
        )> = Vec::with_capacity(active_tasks.len());
        let mut task_refs: Vec<(
            &mut straydog_engine::model::QwenTask,
            Option<&mut Constraint>,
        )> = Vec::with_capacity(active_tasks.len());

        for (active, looped_flag) in active_tasks.iter_mut().zip(looped_flags.iter()) {
            let (mut reasoning, mut in_tool) =
                reply_places(&active.reply, active.think_close, active.tool_open, active.tool_close);
            let QwenActiveTask {
                ref id,
                started,
                ref cancel,
                ref mut think_close,
                any_close,
                tool_open,
                tool_close,
                ref mut stream,
                ref mut generated,
                ref mut first_text,
                ref mut decode_error,
                guarding,
                ref mut guard,
                ref mut reply,
                ref mut waiting,
                ref mut sent,
                ref mut found_loop,
                ref mut constraint,
                ref mut task,
                ..
            } = *active;
            let reasoning_close = *think_close;
            let tb = Arc::clone(&token_bytes);
            let cancel_fn: Box<dyn Fn() -> bool + '_> =
                Box::new(move || cancel.load(Ordering::SeqCst) || looped_flag.load(Ordering::SeqCst));
            let on_token: Box<dyn FnMut(u32) + '_> = Box::new(move |token: u32| {
                if found_loop.is_some() || decode_error.is_some() {
                    return;
                }
                reply.push(token);
                let bounds = if reasoning { loop_guard::REASONING } else { loop_guard::ANSWER };
                let seen = guard.push(token, bounds, loop_guard::word(tb.bytes_of(token)));
                if Some(token) == reasoning_close {
                    reasoning = false;
                }
                if Some(token) == tool_open {
                    in_tool = true;
                } else if Some(token) == tool_close {
                    in_tool = false;
                }
                match seen {
                    Seen::Loop { keep, period } if guarding && !in_tool => {
                        *found_loop = Some((keep, period));
                        looped_flag.store(true, Ordering::SeqCst);
                    }
                    Seen::Repeating if guarding && !in_tool => {
                        waiting.push(token);
                    }
                    _ => {
                        for waited in waiting.drain(..).chain([token]) {
                            *sent += 1;
                            emit_qwen_live_token(
                                id, started, generated, first_text, think_close, any_close,
                                stream, decode_error, output, waited,
                            );
                        }
                    }
                }
            });
            callbacks.push((cancel_fn, on_token));
            task_refs.push((task, constraint.as_mut()));
        }

        let mut entries: Vec<QwenBatchEntry<'_>> = task_refs
            .into_iter()
            .zip(callbacks.iter_mut())
            .map(|((task, constraint), (cancel_fn, on_token))| QwenBatchEntry {
                task,
                constraint,
                cancelled: &**cancel_fn,
                on_token: &mut **on_token,
            })
            .collect();

        eng.model.step_batch_tasks(&mut entries, rr_cursor)
    };

    let batch = match batch_res {
        Ok(b) => b,
        Err(message) => {
            let failure = engine_failed(message, concat!(file!(), ":", line!(), " model.step_batch_tasks"));
            let mut fatal = failure.fatal || failure.class == ErrorClass::EngineLost;
            let msg = failure.message.clone();
            if fatal {
                if let Ok(eng) = engine.lock() {
                    if let Some(first) = active_tasks.first() {
                        eprintln!(
                            "Straydog failure place: {}",
                            failure_place(first.read, first.generated, first.agreed.len(), &eng.model)
                        );
                    }
                }
                for active in active_tasks.drain(..) {
                    let slot = active.slot;
                    let id = active.id;
                    if let Ok(mut eng) = engine.lock() {
                        let _ = eng.model.finish_slot(slot, false);
                    }
                    tracker.finish(&id);
                    output.send(&qwen_failure_event(&id, Failure {
                        message: msg.clone(),
                        class: failure.class,
                        fatal: true,
                        kind: failure.kind,
                    }));
                }
                return (true, true, false);
            }
            // Non-fatal error: fail ONLY E2-participating tasks; unrelated Prefill/image/constrained tasks survive (Claude P1-2).
            for idx in (0..active_tasks.len()).rev() {
                if !eligible_mask[idx] {
                    continue;
                }
                let active = active_tasks.remove(idx);
                let slot = active.slot;
                let id = active.id;
                {
                    let mut eng = engine.lock().unwrap();
                    if let Err(exc) = eng.model.finish_slot(slot, false) {
                        eprintln!("Straydog could not release slot {slot} after E2 batch error: {exc}");
                        fatal = true;
                    }
                    let adm = eng.model.admission_check(0);
                    tracker.set_pressure_str(adm.pressure);
                    tracker.set_effective_parallel(adm.effective_parallel);
                }
                tracker.finish(&id);
                output.send(&qwen_failure_event(&id, Failure {
                    message: msg.clone(),
                    class: failure.class,
                    fatal,
                    kind: failure.kind,
                }));
            }
            return (fatal, true, false);
        }
    };

    let ran_batch = batch.ran_batch;
    let need_preempt = batch.need_paged_preempt;
    let mut fatal_exit = false;
    // Process outcomes in reverse index order so removals preserve lower indices.
    for (idx, outcome) in batch.outcomes.into_iter().enumerate().rev() {
        if let Some(failure) = active_tasks[idx].decode_error.take() {
            let failed = active_tasks.remove(idx);
            let slot = failed.slot;
            let id = failed.id;
            let mut fatal = failure.fatal || failure.class == ErrorClass::EngineLost;
            {
                let mut eng = engine.lock().unwrap();
                if let Err(exc) = eng.model.finish_slot(slot, false) {
                    eprintln!("Straydog could not release slot {slot} after decode error: {exc}");
                    fatal = true;
                }
                let adm = eng.model.admission_check(0);
                tracker.set_pressure_str(adm.pressure);
                tracker.set_effective_parallel(adm.effective_parallel);
            }
            tracker.finish(&id);
            output.send(&qwen_failure_event(&id, failure));
            if fatal {
                fatal_exit = true;
            }
            continue;
        }
        if let QwenBatchTaskOutcome::Failed(message) = outcome {
            let failure = engine_failed(message, concat!(file!(), ":", line!(), " model.step_batch_tasks"));
            let failed = active_tasks.remove(idx);
            let slot = failed.slot;
            let id = failed.id;
            let mut fatal = failure.fatal || failure.class == ErrorClass::EngineLost;
            {
                let mut eng = engine.lock().unwrap();
                if fatal {
                    eprintln!(
                        "Straydog failure place: {}",
                        failure_place(failed.read, failed.generated, failed.agreed.len(), &eng.model)
                    );
                }
                if let Err(exc) = eng.model.finish_slot(slot, false) {
                    eprintln!("Straydog could not release slot {slot} after E2 batch failure: {exc}");
                    fatal = true;
                }
                let adm = eng.model.admission_check(0);
                tracker.set_pressure_str(adm.pressure);
                tracker.set_effective_parallel(adm.effective_parallel);
            }
            tracker.finish(&id);
            output.send(&qwen_failure_event(&id, failure));
            if fatal {
                fatal_exit = true;
            }
            continue;
        }
        if let Some((keep, period)) = active_tasks[idx].found_loop.take() {
            let restart_res = {
                let mut eng = engine.lock().unwrap();
                handle_qwen_loop_restart(&mut eng, text, &mut active_tasks[idx], keep, period)
            };
            match restart_res {
                Ok(true) => continue,
                Ok(false) => {
                    let finished = active_tasks.remove(idx);
                    let keep_slot = !finished.cancel.load(Ordering::SeqCst);
                    let slot = finished.slot;
                    let id = finished.id.clone();
                    let (done_or_err, adm) = {
                        let mut eng = engine.lock().unwrap();
                        let done = build_qwen_active_done(&mut eng, finished, output);
                        let _ = eng.model.finish_slot(slot, keep_slot);
                        let adm = eng.model.admission_check(0);
                        (done, adm)
                    };
                    tracker.set_pressure_str(adm.pressure);
                    tracker.set_effective_parallel(adm.effective_parallel);
                    match done_or_err {
                        Ok(mut done) => {
                            done["pressure"] = adm.pressure.into();
                            done["effective_parallel"] = adm.effective_parallel.into();
                            tracker.finish(&id);
                            output.send(&done);
                        }
                        Err(failure) => {
                            let fatal = failure.fatal || failure.class == ErrorClass::EngineLost;
                            tracker.finish(&id);
                            output.send(&qwen_failure_event(&id, failure));
                            if fatal {
                                fatal_exit = true;
                            }
                        }
                    }
                    continue;
                }
                Err(failure) => {
                    let failed = active_tasks.remove(idx);
                    let slot = failed.slot;
                    let id = failed.id;
                    let mut fatal = failure.fatal || failure.class == ErrorClass::EngineLost;
                    {
                        let mut eng = engine.lock().unwrap();
                        if let Err(exc) = eng.model.finish_slot(slot, false) {
                            eprintln!("Straydog could not release slot {slot} after loop restart error: {exc}");
                            fatal = true;
                        }
                        let adm = eng.model.admission_check(0);
                        tracker.set_pressure_str(adm.pressure);
                        tracker.set_effective_parallel(adm.effective_parallel);
                    }
                    tracker.finish(&id);
                    output.send(&qwen_failure_event(&id, failure));
                    if fatal {
                        fatal_exit = true;
                    }
                    continue;
                }
            }
        }
        match outcome {
            QwenBatchTaskOutcome::Skipped | QwenBatchTaskOutcome::Continue => {}
            QwenBatchTaskOutcome::Done => {
                let mut finished = active_tasks.remove(idx);
                for waited in finished.waiting.drain(..) {
                    finished.sent += 1;
                    emit_qwen_live_token(
                        &finished.id, finished.started, &mut finished.generated, &mut finished.first_text,
                        &mut finished.think_close, finished.any_close, &mut finished.stream,
                        &mut finished.decode_error, output, waited,
                    );
                }
                let decode_err = finished.decode_error.take();
                let keep_slot = decode_err.is_none() && !finished.cancel.load(Ordering::SeqCst);
                let slot = finished.slot;
                let id = finished.id.clone();
                if let Some(failure) = decode_err {
                    let mut fatal = failure.fatal || failure.class == ErrorClass::EngineLost;
                    {
                        let mut eng = engine.lock().unwrap();
                        if let Err(exc) = eng.model.finish_slot(slot, false) {
                            eprintln!("Straydog could not release slot {slot} after waiting flush error: {exc}");
                            fatal = true;
                        }
                        let adm = eng.model.admission_check(0);
                        tracker.set_pressure_str(adm.pressure);
                        tracker.set_effective_parallel(adm.effective_parallel);
                    }
                    tracker.finish(&id);
                    output.send(&qwen_failure_event(&id, failure));
                    if fatal {
                        fatal_exit = true;
                    }
                    continue;
                }
                let (done_or_err, adm) = {
                    let mut eng = engine.lock().unwrap();
                    let done = build_qwen_active_done(&mut eng, finished, output);
                    let _ = eng.model.finish_slot(slot, keep_slot);
                    let adm = eng.model.admission_check(0);
                    (done, adm)
                };
                tracker.set_pressure_str(adm.pressure);
                tracker.set_effective_parallel(adm.effective_parallel);
                match done_or_err {
                    Ok(mut done) => {
                        done["pressure"] = adm.pressure.into();
                        done["effective_parallel"] = adm.effective_parallel.into();
                        tracker.finish(&id);
                        output.send(&done);
                    }
                    Err(failure) => {
                        let fatal = failure.fatal || failure.class == ErrorClass::EngineLost;
                        tracker.finish(&id);
                        output.send(&qwen_failure_event(&id, failure));
                        if fatal {
                            fatal_exit = true;
                        }
                    }
                }
            }
            QwenBatchTaskOutcome::Failed(_) => unreachable!("handled before found_loop"),
        }
    }
    if active_tasks.is_empty() && !fatal_exit {
        if let Ok(mut eng) = engine.lock() {
            eng.after_request();
        }
    }
    (fatal_exit, ran_batch, need_preempt)
}

/// Preempt the youngest ticket-holding non-Pinned active task to Host Park (`preempted_tasks`),
/// freeing its physical `SharedPaged` VRAM pages so surviving task(s) can immediately retry.
/// Returns `(fatal_exit, preempted_any)`.
fn preempt_youngest_paged_victim<'t>(
    engine: &Arc<Mutex<Engine>>,
    output: &Output,
    tracker: &JobTracker,
    active_tasks: &mut Vec<QwenActiveTask<'t>>,
    preempted_tasks: &mut Vec<QwenPreemptedTask<'t>>,
) -> (bool, bool) {
    let victim_slot = {
        let eng = engine.lock().unwrap();
        eng.model.choose_paged_preempt_victim()
    };
    let Some(victim_slot) = victim_slot else {
        return (false, false);
    };
    let Some(v_idx) = active_tasks.iter().position(|t| t.slot == victim_slot) else {
        return (false, false);
    };
    let mut victim = active_tasks.remove(v_idx);
    let park_res = {
        let mut eng = engine.lock().unwrap();
        match victim.park_slab.as_deref_mut() {
            Some(slab) => eng.model.park_slot_to_host(victim_slot, slab),
            None => Err(format!("missing Host Park slab on ticket-holding slot {victim_slot}")),
        }
    };
    match park_res {
        Ok(parked) => {
            preempted_tasks.push(QwenPreemptedTask { active: victim, parked, bypass_count: 0 });
            (false, true)
        }
        Err(message) => {
            let failure = engine_failed(message, concat!(file!(), ":", line!(), " model.park_slot_to_host"));
            let mut fatal = failure.fatal || failure.class == ErrorClass::EngineLost;
            let id = victim.id;
            {
                let mut eng = engine.lock().unwrap();
                if let Err(exc) = eng.model.finish_slot(victim_slot, false) {
                    eprintln!("Straydog could not release slot {victim_slot} after failed Host Park: {exc}");
                    fatal = true;
                }
                let adm = eng.model.admission_check(0);
                tracker.set_pressure_str(adm.pressure);
                tracker.set_effective_parallel(adm.effective_parallel);
            }
            tracker.finish(&id);
            output.send(&qwen_failure_event(&id, failure));
            (fatal, true)
        }
    }
}

fn build_qwen_active_done(engine: &mut Engine, mut active: QwenActiveTask<'_>, output: &Output) -> Result<Value, Failure> {
    let ok = !active.cancel.load(Ordering::SeqCst);
    active.task.finalize_profile(&mut engine.model, ok);
    if let Some(detok) = active.stream.take() {
        let rest = detok.finish().map_err(|exc| session_lost(exc.to_string()))?;
        if !rest.is_empty() {
            output.send(&json!({"id": active.id, "event": "delta", "content": rest, "tokens": active.generated}));
        }
    }
    let finish_reason = if active.cancel.load(Ordering::SeqCst) {
        "cancelled"
    } else if active.generated == active.max_new {
        "length"
    } else {
        "stop"
    };
    let mut timings = active.first_metrics.take().unwrap_or_else(|| active.task.take_metrics());
    if engine.model.weights.dflash2 {
        timings.insert("engine_drafter".into(), json!("DFlash2"));
    } else if engine.model.weights.drafter {
        timings.insert("engine_drafter".into(), json!("MTP"));
    }
    timings.insert("encode_seconds".into(), json!(active.encode_seconds));
    if active.image_count > 0 {
        timings.insert("images".into(), json!(active.image_count));
        timings.insert("image_seconds".into(), json!(active.image_seconds));
    }
    if let Some(seconds) = active.kept_seconds {
        timings.insert("kept_seconds".into(), json!(seconds));
    }
    if active.loops > 0 {
        timings.insert("loops".into(), json!(active.loops));
        timings.insert("loop_dropped_tokens".into(), json!(active.loop_dropped));
    }
    timings.insert("first_text_seconds".into(), json!(active.first_text));
    timings.insert("request_seconds".into(), json!(active.started.elapsed().as_secs_f64()));
    let cached = timings.get("cached_tokens").and_then(Value::as_u64).unwrap_or(0);
    Ok(json!({
        "id": active.id,
        "event": "done",
        "finish_reason": finish_reason,
        "usage": {
            "prompt_tokens": active.prompt_len,
            "completion_tokens": active.generated,
            "total_tokens": active.prompt_len + active.generated,
            "cached_tokens": cached,
        },
        "gpu": gpu_info_or_null(engine.model.info(), "qwen_multi.done"),
        "overview": engine.model.overview(false),
        "timings": timings,
    }))
}

fn estimate_prompt_tokens(body: &pyjson::Value) -> usize {
    fn count_chars(v: &pyjson::Value) -> usize {
        match v {
            pyjson::Value::Str(s) => s.len(),
            pyjson::Value::Array(items) => items.iter().map(count_chars).sum(),
            pyjson::Value::Object(map) => map.iter().map(|(_, v)| count_chars(v)).sum(),
            _ => 0,
        }
    }
    let msg_bytes = body.get("messages").map_or(0, count_chars);
    let tool_bytes = body.get("tools").map_or(0, count_chars);
    (msg_bytes.saturating_add(tool_bytes) / 3).saturating_add(64)
}

/// Multi-slot `SessionPool` loop for `qwen4exp` (`Qwen3.8-Flash-Next` / `Qwen4-35B-A3B`) when
/// `total_slots > 1`. Supports prefill slice preemption and round-robin decode timeslicing while
/// preserving lock-free cancellation and immediate control command handling.
fn serve_qwen_multi(engine: Arc<Mutex<Engine>>, text: Arc<Text>, output: Output) -> Result<(), String> {
    let tracker = JobTracker::new();
    let (tx, rx) = mpsc::channel::<ServedCmd>();
    let model_thread = {
        let engine = Arc::clone(&engine);
        let text = Arc::clone(&text);
        let output = output.clone();
        let tracker = Arc::clone(&tracker);
        std::thread::Builder::new()
            .name("straydog-model".into())
            .spawn(move || {
                let _panic_guard = ModelThreadGuard::new(Arc::clone(&tracker), output.clone());
                let quantum = qwen_decode_quantum();
                let (context_limit, max_parallel_seats) = {
                    let eng = engine.lock().unwrap();
                    (eng.model.context, eng.model.total_slots().max(1))
                };
                let mut deferred_cmds: VecDeque<ServedCmd> = VecDeque::new();
                let mut waiting_kept: Vec<QwenWaitingKept> = Vec::new();
                let mut queued_runs: VecDeque<QwenQueuedRun> = VecDeque::new();
                let mut active_tasks: Vec<QwenActiveTask<'_>> = Vec::new();
                let mut preempted_tasks: Vec<QwenPreemptedTask<'_>> = Vec::new();
                // HIGH-1 anti-thrash latch: set after Host Park preemption and cleared once any
                // active task completes, fails, or cancels (or `active_tasks.is_empty()`),
                // preventing park -> immediate-restore livelock/thrashing before pages are freed.
                let mut defer_restore_until_release = false;
                let mut rr_cursor: usize = 0;

                let handle_control = |cmd: ServedCmd| {
                    match cmd {
                        ServedCmd::WarmState { id } => {
                            let mut eng = engine.lock().unwrap();
                            match eng.warm_state() {
                                Ok(state) => output.send(&json!({"id": id, "event": "warm_state", "state": state, "overview": eng.overview()})),
                                Err(message) => output.send(&json!({"id": id, "event": "error", "message": message, "fatal": false})),
                            }
                        }
                        ServedCmd::Warm(state) => {
                            if let Err(message) = Engine::warm_in_background(&engine, &state) {
                                eprintln!("Straydog cannot warm up: {message}");
                            }
                        }
                        ServedCmd::PrefixState { id, digest } => {
                            let state = engine.lock().unwrap().prefix_state(digest.as_deref());
                            match state {
                                Ok(Some((_, bytes))) if bytes.len() as u64 > crate::frames::BODY_LIMIT => {
                                    output.send(&json!({"id": id, "event": "prefix_state", "bytes": 0, "reason": "too large"}));
                                }
                                Ok(Some((mut header, bytes))) => {
                                    header["id"] = id.clone().into();
                                    header["event"] = "prefix_state".into();
                                    output.send_with_body(&header, bytes);
                                }
                                Ok(None) => output.send(&json!({"id": id, "event": "prefix_state", "bytes": 0})),
                                Err(message) => output.send(&json!({"id": id, "event": "error", "message": message, "fatal": false})),
                            }
                        }
                        ServedCmd::ConversationState { id, limit } => {
                            let state = engine.lock().unwrap().conversation_state(limit);
                            match state {
                                Ok(Some((mut header, bytes))) => {
                                    header["id"] = id.clone().into();
                                    header["event"] = "conversation_state".into();
                                    output.send_with_body(&header, bytes);
                                }
                                Ok(None) => output.send(&json!({"id": id, "event": "conversation_state", "bytes": 0, "reason": "the model holds no conversation to keep"})),
                                Err(message) => output.send(&json!({"id": id, "event": "conversation_state", "bytes": 0, "reason": message})),
                            }
                        }
                        ServedCmd::Chat { .. } => {}
                    }
                };

                loop {
                    if active_tasks.is_empty()
                        && preempted_tasks.is_empty()
                        && queued_runs.is_empty()
                        && deferred_cmds.is_empty()
                    {
                        if waiting_kept.is_empty() {
                            match rx.recv() {
                                Ok(cmd) => deferred_cmds.push_back(cmd),
                                Err(_) => break,
                            }
                        } else {
                            match rx.recv_timeout(Duration::from_millis(50)) {
                                Ok(cmd) => deferred_cmds.push_back(cmd),
                                Err(mpsc::RecvTimeoutError::Timeout) => {}
                                Err(mpsc::RecvTimeoutError::Disconnected) => break,
                            }
                        }
                    }
                    // Poll non-blocking kept-conversation transfers so active tasks keep decoding (P1-3).
                    if !waiting_kept.is_empty() {
                        let mut idx = 0;
                        while idx < waiting_kept.len() {
                            let mut ready: Option<Result<(Vec<u8>, f64), String>> = None;
                            let mut disconnected = false;
                            loop {
                                match waiting_kept[idx].rx.try_recv() {
                                    Ok(KeptEvent::Chunk) => {
                                        waiting_kept[idx].first_chunk_seen = true;
                                        waiting_kept[idx].last_chunk_at = Instant::now();
                                    }
                                    Ok(KeptEvent::Ready(arrived)) => {
                                        ready = Some(arrived);
                                        break;
                                    }
                                    Err(mpsc::TryRecvError::Empty) => break,
                                    Err(mpsc::TryRecvError::Disconnected) => {
                                        disconnected = true;
                                        break;
                                    }
                                }
                            }
                            if let Some(arrived) = ready {
                                let mut w = waiting_kept.remove(idx);
                                if w.q.cancel.load(Ordering::SeqCst) {
                                    tracker.finish(&w.q.id);
                                    output.send(&json!({
                                        "id": w.q.id, "event": "done", "finish_reason": "cancelled",
                                        "usage": {"prompt_tokens": w.prompt_len, "completion_tokens": 0, "total_tokens": w.prompt_len, "cached_tokens": 0},
                                        "timings": {"encode_seconds": w.encode_seconds},
                                    }));
                                } else {
                                    w.q.kept_ready = Some((w.kept_slot, arrived, w.requested_at));
                                    queued_runs.push_front(w.q);
                                }
                                continue;
                            }
                            let w = &waiting_kept[idx];
                            if w.q.cancel.load(Ordering::SeqCst) {
                                let w = waiting_kept.remove(idx);
                                kept().waiting.remove(&w.q.id);
                                tracker.finish(&w.q.id);
                                output.send(&json!({
                                    "id": w.q.id, "event": "done", "finish_reason": "cancelled",
                                    "usage": {"prompt_tokens": w.prompt_len, "completion_tokens": 0, "total_tokens": w.prompt_len, "cached_tokens": 0},
                                    "timings": {"encode_seconds": w.encode_seconds},
                                }));
                                continue;
                            }
                            if disconnected {
                                let mut w = waiting_kept.remove(idx);
                                kept().waiting.remove(&w.q.id);
                                w.q.skip_kept = true;
                                queued_runs.push_front(w.q);
                                continue;
                            }
                            if !w.first_chunk_seen && w.requested_at.elapsed() > KEPT_PATIENCE {
                                let mut w = waiting_kept.remove(idx);
                                kept().waiting.remove(&w.q.id);
                                eprintln!(
                                    "Straydog conversation: not loaded (the server sent nothing in {} s)",
                                    KEPT_PATIENCE.as_secs()
                                );
                                w.q.skip_kept = true;
                                queued_runs.push_front(w.q);
                                continue;
                            }
                            if w.first_chunk_seen && w.last_chunk_at.elapsed() > KEPT_INTER_CHUNK_PATIENCE {
                                let mut w = waiting_kept.remove(idx);
                                kept().waiting.remove(&w.q.id);
                                eprintln!(
                                    "Straydog conversation: not loaded (chunk transfer stalled for {} s)",
                                    KEPT_INTER_CHUNK_PATIENCE.as_secs()
                                );
                                w.q.skip_kept = true;
                                queued_runs.push_front(w.q);
                                continue;
                            }
                            idx += 1;
                        }
                    }
                    while let Ok(pending) = rx.try_recv() {
                        deferred_cmds.push_back(pending);
                    }
                    while matches!(deferred_cmds.front(), Some(ServedCmd::Chat { .. })) {
                        if let Some(ServedCmd::Chat { id, body, cancel, started }) = deferred_cmds.pop_front() {
                            let approx_prompt = estimate_prompt_tokens(&body);
                            let approx_max = match body.get("max_tokens") {
                                Some(pyjson::Value::Int(v)) => (*v).clamp(1, context_limit as i128) as usize,
                                Some(pyjson::Value::Null) => context_limit.saturating_sub(approx_prompt).max(1),
                                _ => 512,
                            };
                            queued_runs.push_back(QwenQueuedRun {
                                id,
                                body,
                                cancel,
                                started,
                                prompt_len: approx_prompt,
                                max_new: approx_max,
                                skip_kept: false,
                                kept_ready: None,
                                bypass_count: 0,
                                slab_defer_bytes: 0,
                                park_slab: None,
                            });
                        }
                    }
                    if active_tasks.is_empty() {
                        defer_restore_until_release = false;
                    }
                    // Phase D: Unconditionally sweep cancelled Host-Parked tasks and priority-restore
                    // parked tasks in `admit_seq` ascending order BEFORE admitting new `queued_runs`.
                    if !preempted_tasks.is_empty() {
                        let mut p_idx = 0usize;
                        while p_idx < preempted_tasks.len() {
                            if preempted_tasks[p_idx].active.cancel.load(Ordering::SeqCst) {
                                let p = preempted_tasks.remove(p_idx);
                                {
                                    let mut eng = engine.lock().unwrap();
                                    eng.model.release_preempted_ticket(p.parked.ticket.id);
                                    let adm = eng.model.admission_check(0);
                                    tracker.set_pressure_str(adm.pressure);
                                    tracker.set_effective_parallel(adm.effective_parallel);
                                }
                                tracker.finish(&p.active.id);
                                output.send(&json!({
                                    "id": p.active.id,
                                    "event": "done",
                                    "finish_reason": "cancelled",
                                    "usage": {
                                        "prompt_tokens": p.active.prompt_len,
                                        "completion_tokens": p.active.generated,
                                        "total_tokens": p.active.prompt_len + p.active.generated,
                                        "cached_tokens": 0,
                                    },
                                    "timings": {"encode_seconds": p.active.encode_seconds},
                                }));
                                continue;
                            }
                            p_idx += 1;
                        }
                        preempted_tasks.sort_by_key(|p| p.active.admit_seq);
                        if !defer_restore_until_release {
                            while !preempted_tasks.is_empty() && active_tasks.len() < max_parallel_seats {
                                let restore_res = {
                                    let mut eng = engine.lock().unwrap();
                                    let p = &mut preempted_tasks[0];
                                    match p.active.park_slab.as_deref_mut() {
                                        Some(slab) => eng.model.restore_parked_slot(&p.parked, slab),
                                        None => Err("missing Host Park slab during parked task restore".into()),
                                    }
                                };
                                match restore_res {
                                    Ok(Some(new_slot)) => {
                                        let mut restored = preempted_tasks.remove(0).active;
                                        restored.slot = new_slot;
                                        restored.task.set_slot(new_slot);
                                        active_tasks.push(restored);
                                    }
                                    Ok(None) => break,
                                    Err(message) => {
                                        let p = preempted_tasks.remove(0);
                                        let failure = engine_failed(message, concat!(file!(), ":", line!(), " model.restore_parked_slot"));
                                        let fatal = failure.fatal || failure.class == ErrorClass::EngineLost;
                                        {
                                            let mut eng = engine.lock().unwrap();
                                            eng.model.release_preempted_ticket(p.parked.ticket.id);
                                            let adm = eng.model.admission_check(0);
                                            tracker.set_pressure_str(adm.pressure);
                                            tracker.set_effective_parallel(adm.effective_parallel);
                                        }
                                        tracker.finish(&p.active.id);
                                        output.send(&qwen_failure_event(&p.active.id, failure));
                                        if fatal {
                                            return;
                                        }
                                    }
                                }
                            }
                        }
                    }
                    // Sweep cancelled queued runs and admit into S1/SharedPaged slots with candidate-level
                    // bounded bypass (`MAX_BYPASS_SKIPS = 8`) and `ram_low` solo-1 guarantee (`HIGH-2`).
                    // MEDIUM-1 & HIGH-1: Do not admit new queued work while recovery from a preemption is
                    // pending (`defer_restore_until_release`) or a parked task has hit `MAX_BYPASS_SKIPS`.
                    if !queued_runs.is_empty() {
                        let mut keep = VecDeque::with_capacity(queued_runs.len());
                        while let Some(q) = queued_runs.pop_front() {
                            if q.cancel.load(Ordering::SeqCst) {
                                tracker.finish(&q.id);
                                output.send(&json!({
                                    "id": q.id, "event": "done", "finish_reason": "cancelled",
                                    "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0, "cached_tokens": 0},
                                    "timings": {"encode_seconds": q.started.elapsed().as_secs_f64()},
                                }));
                            } else {
                                keep.push_back(q);
                            }
                        }
                        queued_runs = keep;
                        let parked_blocks_new = defer_restore_until_release
                            || preempted_tasks
                                .first()
                                .is_some_and(|p| p.bypass_count >= MAX_BYPASS_SKIPS);
                        'admit_scan: while !parked_blocks_new
                            && !queued_runs.is_empty()
                            && active_tasks.len() < max_parallel_seats
                        {
                            if preempted_tasks
                                .first()
                                .is_some_and(|p| p.bypass_count >= MAX_BYPASS_SKIPS)
                            {
                                break;
                            }
                            let window = queue_bypass_window(queued_runs.len(), queued_runs[0].bypass_count);
                            let mut idx = 0usize;
                            let mut admitted_any = false;
                            while idx < window && active_tasks.len() < max_parallel_seats {
                                // MEDIUM-2 & HIGH-1: Re-query `required_park_slab_bytes` (O(1), no
                                // tokenize) alongside `admission_check`. If `current_needed_slab == 0`
                                // (e.g. GPU drained and candidate is now solo), clear `slab_defer_bytes`
                                // and admit immediately even if host RAM did not grow!
                                let defer_slab = queued_runs[idx].slab_defer_bytes;
                                let cand_prompt = queued_runs[idx].prompt_len;
                                let cand_max = queued_runs[idx].max_new;
                                let expected = cand_prompt.saturating_add(cand_max);
                                let (current_needed_slab, adm) = {
                                    let mut eng = engine.lock().unwrap();
                                    let need = if defer_slab > 0 {
                                        eng.model.required_park_slab_bytes(cand_prompt, cand_max)
                                    } else {
                                        0
                                    };
                                    (need, eng.model.admission_check(expected))
                                };
                                if defer_slab > 0 {
                                    if should_skip_deferred_slab(
                                        defer_slab,
                                        current_needed_slab,
                                        straydog_engine::host::available_bytes(),
                                    ) {
                                        queued_runs[idx].slab_defer_bytes = current_needed_slab;
                                        idx += 1;
                                        continue;
                                    }
                                    queued_runs[idx].slab_defer_bytes = 0;
                                }
                                match decide_queue_candidate_action(active_tasks.len(), adm.pressure, adm.effective_parallel) {
                                    QueueCandidateAction::StopScan => {
                                        tracker.set_pressure_str(adm.pressure);
                                        tracker.set_effective_parallel(adm.effective_parallel);
                                        break 'admit_scan;
                                    }
                                    QueueCandidateAction::SkipCandidate => {
                                        if idx == 0 {
                                            tracker.set_pressure_str(adm.pressure);
                                            tracker.set_effective_parallel(adm.effective_parallel);
                                        }
                                        idx += 1;
                                        continue;
                                    }
                                    QueueCandidateAction::TryAdmit => {
                                        tracker.set_pressure_str(adm.pressure);
                                        tracker.set_effective_parallel(adm.effective_parallel);
                                    }
                                }
                                let mut cand = queued_runs.remove(idx).unwrap();
                                let q_id = cand.id.clone();
                                let has_other_active = !active_tasks.is_empty() || !preempted_tasks.is_empty();
                                let mut attempt = 0u8;
                                let started_task = loop {
                                    let res = {
                                        let mut eng = engine.lock().unwrap();
                                        let _running = straydog_engine::banks::RequestRunning::begin();
                                        start_qwen_active_task(&mut eng, &text, &output, cand, has_other_active)
                                    };
                                    match res {
                                        Ok(QwenStartOutcome::NeedParkSlab { mut q, slab_bytes }) if attempt < 2 => {
                                            attempt += 1;
                                            // Lock-free Host Park slab allocation & page-touch outside `engine.lock()`.
                                            match allocate_host_park_slab(slab_bytes) {
                                                Some(slab) => {
                                                    q.slab_defer_bytes = 0;
                                                    q.park_slab = Some(slab);
                                                    cand = q;
                                                    continue;
                                                }
                                                None => {
                                                    q.slab_defer_bytes = slab_bytes;
                                                    q.park_slab = None;
                                                    break Ok(QwenStartOutcome::DeferredKvOrSlab(q));
                                                }
                                            }
                                        }
                                        Ok(QwenStartOutcome::NeedParkSlab { mut q, slab_bytes }) => {
                                            q.slab_defer_bytes = slab_bytes;
                                            q.park_slab = None;
                                            break Ok(QwenStartOutcome::DeferredKvOrSlab(q));
                                        }
                                        other => break other,
                                    }
                                };
                                match started_task {
                                    Ok(QwenStartOutcome::Started(task)) => {
                                        if idx > 0 && !queued_runs.is_empty() {
                                            queued_runs[0].bypass_count = queued_runs[0].bypass_count.saturating_add(1);
                                        }
                                        if let Some(parked_head) = preempted_tasks.first_mut() {
                                            parked_head.bypass_count = parked_head.bypass_count.saturating_add(1);
                                        }
                                        active_tasks.push(task);
                                        admitted_any = true;
                                        break;
                                    }
                                    Ok(QwenStartOutcome::Cancelled) => {
                                        tracker.finish(&q_id);
                                        admitted_any = true;
                                        break;
                                    }
                                    Ok(QwenStartOutcome::WaitingKept(w)) => {
                                        waiting_kept.push(w);
                                        admitted_any = true;
                                        break;
                                    }
                                    Ok(QwenStartOutcome::DeferredKvOrSlab(q)) => {
                                        queued_runs.insert(idx, q);
                                        idx += 1;
                                    }
                                    Ok(QwenStartOutcome::RequeueRam(q)) => {
                                        queued_runs.insert(idx, q);
                                        tracker.set_pressure_str("ram");
                                        tracker.set_effective_parallel(1);
                                        break 'admit_scan;
                                    }
                                    Ok(QwenStartOutcome::NeedParkSlab { .. }) => unreachable!(),
                                    Err((id, failure)) => {
                                        let fatal = failure.fatal || failure.class == ErrorClass::EngineLost;
                                        tracker.finish(&id);
                                        output.send(&qwen_failure_event(&id, failure));
                                        if fatal {
                                            return;
                                        }
                                        admitted_any = true;
                                        break;
                                    }
                                }
                            }
                            if !admitted_any {
                                break;
                            }
                        }
                    }
                    // Process any waiting non-Chat control command immediately at this safe boundary.
                    if deferred_cmds.front().is_some_and(|c| !matches!(c, ServedCmd::Chat { .. })) {
                        if let Some(cmd) = deferred_cmds.pop_front() {
                            handle_control(cmd);
                        }
                        continue;
                    }
                    if active_tasks.is_empty() {
                        if !preempted_tasks.is_empty() {
                            if let Ok(cmd) = rx.recv_timeout(Duration::from_millis(5)) {
                                deferred_cmds.push_back(cmd);
                            }
                        }
                        continue;
                    }
                    // Phase 4C: Immediately flush any tasks that finished prefill and already have
                    // first-token logits ready (`needs_first_token_flush`). Each flush is pure CPU
                    // sampling (< 0.1 ms, zero GPU work), emitting TTFT immediately and allowing all
                    // freshly prefilled tasks to join the full N-seat E2 batch together without
                    // serial E1 turns or transitional 2..N-1 graph captures.
                    if active_tasks.len() > 1 {
                        let mut flush_idx = 0usize;
                        while flush_idx < active_tasks.len() {
                            if !active_tasks[flush_idx].cancel.load(Ordering::SeqCst)
                                && active_tasks[flush_idx].task.needs_first_token_flush()
                            {
                                let active_now = active_tasks.len();
                                let has_waiters = || tracker.active_count() > active_now;
                                let outcome = {
                                    let mut eng = engine.lock().unwrap();
                                    let _running = straydog_engine::banks::RequestRunning::begin();
                                    step_qwen_active_task(
                                        &mut eng,
                                        &text,
                                        &output,
                                        &mut active_tasks[flush_idx],
                                        StepBudget::Tokens(1),
                                        None,
                                        &has_waiters,
                                        &|| false,
                                    )
                                };
                                match outcome {
                                    Ok(QwenStepStatus::Continue) => {}
                                    Ok(QwenStepStatus::NeedPagedPreempt) => {
                                        let (fatal_exit, preempted) = preempt_youngest_paged_victim(
                                            &engine,
                                            &output,
                                            &tracker,
                                            &mut active_tasks,
                                            &mut preempted_tasks,
                                        );
                                        if fatal_exit {
                                            return;
                                        }
                                        if preempted {
                                            defer_restore_until_release = true;
                                            break;
                                        }
                                    }
                                    Ok(QwenStepStatus::Done) => {
                                        defer_restore_until_release = false;
                                        let finished = active_tasks.remove(flush_idx);
                                        let keep = !finished.cancel.load(Ordering::SeqCst);
                                        let slot = finished.slot;
                                        let id = finished.id.clone();
                                        let (done_or_err, adm) = {
                                            let mut eng = engine.lock().unwrap();
                                            let done = build_qwen_active_done(&mut eng, finished, &output);
                                            let _ = eng.model.finish_slot(slot, keep);
                                            let adm = eng.model.admission_check(0);
                                            (done, adm)
                                        };
                                        tracker.set_pressure_str(adm.pressure);
                                        tracker.set_effective_parallel(adm.effective_parallel);
                                        match done_or_err {
                                            Ok(mut done) => {
                                                done["pressure"] = adm.pressure.into();
                                                done["effective_parallel"] = adm.effective_parallel.into();
                                                tracker.finish(&id);
                                                output.send(&done);
                                            }
                                            Err(failure) => {
                                                let fatal = failure.fatal || failure.class == ErrorClass::EngineLost;
                                                tracker.finish(&id);
                                                output.send(&qwen_failure_event(&id, failure));
                                                if fatal {
                                                    return;
                                                }
                                            }
                                        }
                                        continue;
                                    }
                                    Err(failure) => {
                                        defer_restore_until_release = false;
                                        let fatal = failure.fatal || failure.class == ErrorClass::EngineLost;
                                        let failed = active_tasks.remove(flush_idx);
                                        let slot = failed.slot;
                                        let id = failed.id;
                                        {
                                            let mut eng = engine.lock().unwrap();
                                            let _ = eng.model.finish_slot(slot, false);
                                            let adm = eng.model.admission_check(0);
                                            tracker.set_pressure_str(adm.pressure);
                                            tracker.set_effective_parallel(adm.effective_parallel);
                                        }
                                        tracker.finish(&id);
                                        output.send(&qwen_failure_event(&id, failure));
                                        if fatal {
                                            return;
                                        }
                                        continue;
                                    }
                                }
                            }
                            flush_idx += 1;
                        }
                        if active_tasks.is_empty() {
                            rr_cursor = 0;
                            continue;
                        }
                    }
                    rr_cursor %= active_tasks.len();
                    let mut idx = rr_cursor;
                    // E2 Continuous Slot Batching: when >= 2 VRAM-resident decode tasks are ready and the
                    // current RR task is E2-eligible, run one shared E2 GPU pass across all eligible tasks.
                    // Non-E2 tasks (Prefill, images, constrained Plain) interleave 1:1 without starvation (Claude Note #3).
                    let e2_ready_count = active_tasks
                        .iter()
                        .filter(|t| {
                            !t.cancel.load(Ordering::SeqCst)
                                && t.task.e2_eligible(!t.image_spans.is_empty(), t.constraint.is_some())
                        })
                        .count();
                    let idx_e2_eligible = !active_tasks[idx].cancel.load(Ordering::SeqCst)
                        && active_tasks[idx]
                            .task
                            .e2_eligible(!active_tasks[idx].image_spans.is_empty(), active_tasks[idx].constraint.is_some());
                    let supports_e2 = engine.lock().unwrap().model.supports_e2_batch();
                    let supports_prefill_batch = engine.lock().unwrap().model.supports_prefill_batch();
                    let prefill_ready_count = active_tasks
                        .iter()
                        .filter(|t| {
                            !t.cancel.load(Ordering::SeqCst)
                                && t.task.prefill_batch_eligible(!t.image_spans.is_empty())
                        })
                        .count();
                    let active_decode_count = active_tasks
                        .iter()
                        .filter(|t| {
                            !t.cancel.load(Ordering::SeqCst)
                                && t.task.phase() == Some(StepPhase::Decode)
                        })
                        .count();
                    let idx_prefill_eligible = !active_tasks[idx].cancel.load(Ordering::SeqCst)
                        && active_tasks[idx]
                            .task
                            .prefill_batch_eligible(!active_tasks[idx].image_spans.is_empty());
                    if supports_prefill_batch && prefill_ready_count >= 2 && idx_prefill_eligible {
                        let active_before = active_tasks.len();
                        let (fatal_exit, ran_prefill, need_preempt) =
                            step_qwen_prefill_batch(&engine, &output, &tracker, &mut active_tasks, active_decode_count);
                        if active_tasks.len() < active_before {
                            defer_restore_until_release = false;
                        }
                        if fatal_exit {
                            return;
                        }
                        if active_tasks.is_empty() {
                            rr_cursor = 0;
                            continue;
                        }
                        if need_preempt {
                            let (p_fatal, preempted) = preempt_youngest_paged_victim(
                                &engine,
                                &output,
                                &tracker,
                                &mut active_tasks,
                                &mut preempted_tasks,
                            );
                            if p_fatal {
                                return;
                            }
                            if preempted {
                                defer_restore_until_release = true;
                                continue;
                            }
                        }
                        if ran_prefill {
                            let next_decode = active_tasks
                                .iter()
                                .position(|t| t.task.phase() == Some(StepPhase::Decode));
                            rr_cursor = next_decode.unwrap_or_else(|| (idx + 1) % active_tasks.len());
                            continue;
                        }
                        rr_cursor %= active_tasks.len();
                        idx = rr_cursor;
                    }
                    if supports_e2 && e2_ready_count >= 2 && idx_e2_eligible {
                        let active_before = active_tasks.len();
                        let (fatal_exit, ran_batch, need_preempt) =
                            step_qwen_e2_batch(&engine, &text, &output, &tracker, &mut active_tasks, idx);
                        if active_tasks.len() < active_before {
                            defer_restore_until_release = false;
                        }
                        if fatal_exit {
                            return;
                        }
                        if active_tasks.is_empty() {
                            rr_cursor = 0;
                            continue;
                        }
                        if need_preempt {
                            let (p_fatal, preempted) = preempt_youngest_paged_victim(
                                &engine,
                                &output,
                                &tracker,
                                &mut active_tasks,
                                &mut preempted_tasks,
                            );
                            if p_fatal {
                                return;
                            }
                            if preempted {
                                defer_restore_until_release = true;
                                continue;
                            }
                        }
                        // Give any waiting non-E2 task (Prefill, image, constrained Plain) the very next turn;
                        // otherwise rotate `rr_cursor` across E2 participants for fair row-cap remainder sharing.
                        let next_non_e2 = (1..=active_tasks.len())
                            .map(|off| (idx + off) % active_tasks.len())
                            .find(|&pos| {
                                !active_tasks[pos]
                                    .task
                                    .e2_eligible(!active_tasks[pos].image_spans.is_empty(), active_tasks[pos].constraint.is_some())
                            });
                        rr_cursor = next_non_e2.unwrap_or_else(|| (idx + 1) % active_tasks.len());
                        if ran_batch {
                            continue;
                        }
                        // E2 pre-check fell back cleanly to E1 (e.g. Plain END_TOKENS dropped count below 2):
                        // fall through immediately to E1 on the refreshed `idx`.
                        rr_cursor %= active_tasks.len();
                        idx = rr_cursor;
                    }
                    let adaptive_quantum = {
                        let sw = engine.lock().unwrap().model.last_switch_seconds();
                        // Keep slot-switch overhead <= 5% even on long concurrent conversations (P1-6).
                        quantum.max((sw * 800.0) as usize).min(512)
                    };
                    let budget = if active_tasks[idx].task.phase() == Some(StepPhase::Prefill) {
                        if active_tasks.len() == 1 && queued_runs.is_empty() {
                            // Solo task with empty queue: unsplit prefill for N=1 parity, yielding
                            // after 1 quantum if decode begins so arriving requests join promptly (P1-7).
                            StepBudget::Tokens(quantum)
                        } else {
                            StepBudget::Slice {
                                prefill_passes: 1,
                                decode_tokens: if active_tasks.len() > 1 { 1 } else { adaptive_quantum },
                            }
                        }
                    } else {
                        StepBudget::Tokens(adaptive_quantum)
                    };
                    let active_now = active_tasks.len();
                    let deferred_now = queued_runs.len() + preempted_tasks.len();
                    let waiting_kept_now = waiting_kept.len();
                    let vram_slots_cap = engine.lock().unwrap().model.vram_slots();
                    let has_waiters = || tracker.active_count() > active_now + preempted_tasks.len();
                    // Phase B.2: E2-only (`supports_e2`, i.e. `vram_slots >= 2`) decode pass-boundary yield.
                    // Yields after 1 decode pass (~8 ms) only when yielding can genuinely form/advance
                    // concurrent work:
                    //  (a) a sibling active task is in Prefill,
                    //  (b) siblings can form an E2 batch (`>= 1` E2 sibling if self is E2-eligible,
                    //      or `>= 2` E2 siblings if self is non-E2 so non-E2 tasks are never starved
                    //      by a single E2 sibling), OR
                    //  (c) a free VRAM seat exists and a newly arrived waiter (excluding deferred
                    //      `queued_runs` and in-flight `waiting_kept` transfers) can join immediately.
                    // `!supports_e2` keeps `adaptive_quantum` 100% unchanged.
                    let self_e2_eligible = active_tasks[idx]
                        .task
                        .e2_eligible(!active_tasks[idx].image_spans.is_empty(), active_tasks[idx].constraint.is_some());
                    let (mut sibling_prefill_count, mut sibling_e2_count) = (0usize, 0usize);
                    for (pos, t) in active_tasks.iter().enumerate() {
                        if pos == idx || t.cancel.load(Ordering::SeqCst) {
                            continue;
                        }
                        if t.task.phase() == Some(StepPhase::Prefill) {
                            sibling_prefill_count += 1;
                        } else if t.task.e2_eligible(!t.image_spans.is_empty(), t.constraint.is_some()) {
                            sibling_e2_count += 1;
                        }
                    }
                    let has_free_seat = active_now < vram_slots_cap;
                    let should_yield_decode = || {
                        should_yield_decode_pass(
                            supports_e2,
                            self_e2_eligible,
                            sibling_prefill_count,
                            sibling_e2_count,
                            has_free_seat,
                            tracker.active_count(),
                            active_now,
                            deferred_now,
                            waiting_kept_now,
                        )
                    };
                    let prefill_cap = if active_tasks[idx].task.phase() == Some(StepPhase::Prefill) && active_decode_count > 0 {
                        Some(1024)
                    } else {
                        None
                    };
                    let outcome = {
                        let mut eng = engine.lock().unwrap();
                        let _running = straydog_engine::banks::RequestRunning::begin();
                        step_qwen_active_task(
                            &mut eng,
                            &text,
                            &output,
                            &mut active_tasks[idx],
                            budget,
                            prefill_cap,
                            &has_waiters,
                            &should_yield_decode,
                        )
                    };
                    match outcome {
                        Ok(QwenStepStatus::Continue) => {
                            rr_cursor = idx + 1;
                        }
                        Ok(QwenStepStatus::NeedPagedPreempt) => {
                            let (p_fatal, preempted) = preempt_youngest_paged_victim(
                                &engine,
                                &output,
                                &tracker,
                                &mut active_tasks,
                                &mut preempted_tasks,
                            );
                            if p_fatal {
                                return;
                            }
                            if preempted {
                                defer_restore_until_release = true;
                            } else {
                                // No preemptible victim exists (e.g. solo task unexpectedly exhausted pool).
                                defer_restore_until_release = false;
                                let failed = active_tasks.remove(idx);
                                let slot = failed.slot;
                                let id = failed.id;
                                {
                                    let mut eng = engine.lock().unwrap();
                                    let _ = eng.model.finish_slot(slot, false);
                                    let adm = eng.model.admission_check(0);
                                    tracker.set_pressure_str(adm.pressure);
                                    tracker.set_effective_parallel(adm.effective_parallel);
                                }
                                tracker.finish(&id);
                                output.send(&qwen_failure_event(
                                    &id,
                                    session_lost(straydog_engine::paged_kv::PagedWriteError::Exhausted.to_string()),
                                ));
                            }
                            if !active_tasks.is_empty() {
                                rr_cursor %= active_tasks.len();
                            } else {
                                rr_cursor = 0;
                            }
                        }
                        Ok(QwenStepStatus::Done) => {
                            defer_restore_until_release = false;
                            let finished = active_tasks.remove(idx);
                            let keep = !finished.cancel.load(Ordering::SeqCst);
                            let slot = finished.slot;
                            let id = finished.id.clone();
                            let done_res = {
                                let mut eng = engine.lock().unwrap();
                                let done = build_qwen_active_done(&mut eng, finished, &output);
                                let _ = eng.model.finish_slot(slot, keep);
                                let adm = eng.model.admission_check(0);
                                (done, adm)
                            };
                            let (done_or_err, adm) = done_res;
                            tracker.set_pressure_str(adm.pressure);
                            tracker.set_effective_parallel(adm.effective_parallel);
                            match done_or_err {
                                Ok(mut done) => {
                                    done["pressure"] = adm.pressure.into();
                                    done["effective_parallel"] = adm.effective_parallel.into();
                                    tracker.finish(&id);
                                    output.send(&done);
                                    // Run after_request AFTER emitting `done` so client completion latency is not delayed (P2-4).
                                    if active_tasks.is_empty() {
                                        if let Ok(mut eng) = engine.lock() {
                                            eng.after_request();
                                        }
                                    }
                                }
                                Err(failure) => {
                                    let fatal = failure.fatal || failure.class == ErrorClass::EngineLost;
                                    tracker.finish(&id);
                                    output.send(&qwen_failure_event(&id, failure));
                                    if fatal {
                                        return;
                                    }
                                }
                            }
                            if !active_tasks.is_empty() {
                                rr_cursor = idx % active_tasks.len();
                            } else {
                                rr_cursor = 0;
                            }
                        }
                        Err(failure) => {
                            // P1-4: If switching away from another Active slot hit HOST_NO_MEMORY,
                            // avoid killing the incoming slot; let the other active slot run first.
                            if active_tasks.len() > 1
                                && failure.message.ends_with(straydog_engine::gpu::HOST_NO_MEMORY)
                            {
                                tracker.set_pressure_str("ram");
                                tracker.set_effective_parallel(1);
                                rr_cursor = (idx + 1) % active_tasks.len();
                                continue;
                            }
                            let failed = active_tasks.remove(idx);
                            defer_restore_until_release = false;
                            let slot = failed.slot;
                            let id = failed.id;
                            let mut fatal = failure.fatal || failure.class == ErrorClass::EngineLost;
                            #[cfg(windows)]
                            if !fatal && failure.message.ends_with(straydog_engine::gpu::HYBRID_WAIT_RECOVERED) {
                                if let Ok(mut eng) = engine.lock() {
                                    if let Err(err) = eng.backoff_vram() {
                                        eprintln!("Straydog backoff_vram failed: {err}");
                                        fatal = true;
                                    }
                                }
                            }
                            {
                                let mut eng = engine.lock().unwrap();
                                if let Err(exc) = eng.model.finish_slot(slot, false) {
                                    eprintln!("Straydog could not release slot {slot} after failed generation: {exc}");
                                    fatal = true;
                                }
                                let adm = eng.model.admission_check(0);
                                tracker.set_pressure_str(adm.pressure);
                                tracker.set_effective_parallel(adm.effective_parallel);
                            }
                            tracker.finish(&id);
                            output.send(&qwen_failure_event(&id, failure));
                            if fatal {
                                return;
                            }
                            if !active_tasks.is_empty() {
                                rr_cursor = idx % active_tasks.len();
                            } else {
                                rr_cursor = 0;
                            }
                        }
                    }
                }
                for w in waiting_kept.drain(..) {
                    kept().waiting.remove(&w.q.id);
                    tracker.finish(&w.q.id);
                }
                for q in queued_runs.drain(..) {
                    tracker.finish(&q.id);
                }
                for p in preempted_tasks.drain(..) {
                    if let Ok(mut eng) = engine.lock() {
                        eng.model.release_preempted_ticket(p.parked.ticket.id);
                    }
                    tracker.finish(&p.active.id);
                }
                for a in active_tasks.drain(..) {
                    tracker.finish(&a.id);
                }
            })
            .map_err(|exc| exc.to_string())?
    };
    let sink = ServedSink { tx, engine };
    let result = serve_sink(sink, text, output, tracker);
    let _ = model_thread.join();
    result
}

/// Three-tier error classification isolating state-preserving request rejections,
/// session-scoped failures, and worker-fatal engine/device faults.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ErrorClass {
    /// Refused before touching any session/engine state (400 / 503 / `IMAGE_NOT_HELD`).
    /// Never resets the engine or disturbs live/other sessions.
    Rejected,
    /// Failed after touching session/engine state while devices remain sound.
    /// Resets only the affected session state and stays non-fatal unless reset fails.
    SessionLost,
    /// Fatal device/engine/IPC/unclassified fault. Always fatal and restarts the worker.
    EngineLost,
}

/// One request's failure. `Rejected` leaves all session/engine state untouched; `SessionLost`
/// requires a successful reset; `EngineLost` stays fatal even where resetting host state succeeds.
pub(crate) struct Failure {
    pub message: String,
    pub class: ErrorClass,
    pub fatal: bool,
    /// What the client is told it is, where it can act on that: [`images::NOT_HELD`].
    pub kind: Option<&'static str>,
}

/// The tokens a reply may have: what was asked for, or the room the context leaves after the prompt when that is less. A prompt that
/// does not fit is left to be refused as it was. (Refused before, an agent with an output limit of its own lost its turn at a
/// 215,346-token prompt of 262,144 with max_tokens 65,536.)
pub(crate) fn fitted_max_new(prompt: usize, asked: i128, context: usize) -> i128 {
    if prompt < context { asked.min(context as i128 - prompt as i128) } else { asked }
}

pub(crate) fn rejected(message: impl Into<String>) -> Failure {
    Failure { message: message.into(), class: ErrorClass::Rejected, fatal: false, kind: None }
}

pub(crate) fn refused(message: impl Into<String>) -> Failure {
    rejected(message)
}

pub(crate) fn session_lost(message: impl Into<String>) -> Failure {
    Failure { message: message.into(), class: ErrorClass::SessionLost, fatal: false, kind: None }
}

pub(crate) fn engine_lost(message: impl Into<String>) -> Failure {
    Failure { message: message.into(), class: ErrorClass::EngineLost, fatal: true, kind: None }
}

/// A request that names by digest images the worker does not keep ([`images::not_held`]), refused before anything of it ran.
pub(crate) fn not_held(digests: &[[u8; 32]]) -> Failure {
    Failure { message: images::not_held(digests), class: ErrorClass::Rejected, fatal: false, kind: Some(images::NOT_HELD) }
}

/// Where a request was when its generation failed fatally, for a log line beside the failure's: a GPU fault is found at a later wait than the work that made it, so its file
/// and line say where it was found, and this says what the request was doing (the prompt's read or the reply, how far) and what the host had
/// given the GPUs by then (the layers whose banks it reads in place, each GPU's budget). An RTX 4060 PC's second message failed so six times
/// in a row with nothing in the log but the wait that found it.
fn failure_place(read: (usize, usize), generated: usize, prompt: usize, model: &Model) -> String {
    let gib = |bytes: u64| bytes as f64 / (1u64 << 30) as f64;
    let doing = if generated > 0 || (read.1 > 0 && read.0 >= read.1) {
        format!("in the reply after {generated} tokens")
    } else {
        format!("in the prompt's read after {} of {} new tokens", read.0, read.1)
    };
    let mut place = format!("{doing}, a prompt of {prompt} tokens");
    if model.partial {
        place += &format!(", {} of {} layers' banks locked", model.locked_layers(), model.weights.shape.layers);
    }
    for (ordinal, used, budget) in model.vram_budgets().unwrap_or_default() {
        place += &format!(", GPU {ordinal} {:.2} of {:.2} GiB", gib(used), gib(budget));
    }
    // (and what the GPUs' view of host memory held, Windows: page-locked memory past what the process may reserve faults the GPU's work)
    if let Some(view) = model.host_view() {
        place += &format!(", {view}");
    }
    place
}

pub(crate) fn engine_failed(message: impl Into<String>, site: &str) -> Failure {
    let message = message.into();
    // A void pass leaves the devices sound: the request fails and the engine resets, so the next
    // request restores from the checkpoints instead of waiting for a server restart. So does a
    // K/V that found no memory (host or VRAM) to grow into: only sequences that long are refused. Nor does a copy of the conversation's state that found none.
    // Nor does a prompt found too long before anything ran.
    let fatal = !message.ends_with(straydog_engine::arch::deepseek41::engine::VOID_PASS)
        && !message.ends_with(straydog_engine::arch::served::PART_LINK_VOID_SUFFIX)
        && !message.ends_with(straydog_engine::model::KV_NO_MEMORY)
        && !message.ends_with(straydog_engine::model::KV_NO_VRAM)
        && !message.ends_with(straydog_engine::model::VRAM_NO_MEMORY)
        && !message.ends_with(straydog_engine::gpu::HOST_NO_MEMORY)
        && !message.ends_with(straydog_engine::gpu::HYBRID_WAIT_RECOVERED)
        && !message.ends_with(straydog_engine::rows::ROW_READ_REFUSED)
        && !message.ends_with(straydog_engine::model::IMAGE_REFUSED)
        && !message.ends_with("exceeds the allocated context")
        && !message.ends_with("lacks free pages for admission")
        && !message.contains("Paged KV physical page pool exhausted")
        && !message.contains("insufficient host park RAM budget")
        && !message.contains("SharedPaged KV")
        && !message.ends_with("constraint left no token to choose");
    let class = if fatal { ErrorClass::EngineLost } else { ErrorClass::SessionLost };
    Failure { message: format!("{site}: {message}"), class, fatal, kind: None }
}

/// Telemetry must not turn a completed generation into a failed request.
pub(crate) fn gpu_info_or_null(info: Result<Value, String>, site: &str) -> Value {
    info.unwrap_or_else(|message| {
        eprintln!("WARN Straydog GPU info unavailable at {site}: {message}");
        Value::Null
    })
}

// Tokenization and detokenization use host state owned by this request. Neither can
// invalidate the device; generate still resets the model before accepting another request.
impl From<TextError> for Failure {
    fn from(error: TextError) -> Self {
        refused(error.to_string())
    }
}

/// Run one chat request; returns its terminal frame (`done` or `error`).
#[cfg(test)]
fn generate<S: Served>(engine: &Mutex<S>, text: &Arc<Text>, output: &Output, id: &str, body: &pyjson::Value,
                       cancel: &Arc<AtomicBool>) -> Value {
    generate_at(engine, text, output, id, body, cancel, Instant::now())
}

fn generate_at<S: Served>(engine: &Mutex<S>, text: &Arc<Text>, output: &Output, id: &str, body: &pyjson::Value,
                          cancel: &Arc<AtomicBool>, started: Instant) -> Value {
    let mut engine = engine.lock().unwrap();
    match engine.run(text, output, id, body, cancel, started) {
        Ok(done) => done,
        Err(failure) => {
            let mut fatal = failure.fatal || failure.class == ErrorClass::EngineLost;
            let mut message = failure.message;
            // `Rejected` failed before touching session/engine state, so live sessions stay untouched.
            // `SessionLost` resets the affected state (promoting to fatal if reset fails).
            // `EngineLost` attempts host cleanup reset while remaining fatal.
            if failure.class != ErrorClass::Rejected {
                if let Err(exc) = engine.reset() {
                    eprintln!("Straydog could not reset after a failed generation: {exc}; original failure: {message}");
                    fatal = true;
                    message = format!("The engine could not reset after this request failed: {exc}. Restart it before retrying.");
                }
            }
            let mut event = json!({"id": id, "event": "error", "message": message.chars().take(500).collect::<String>(), "fatal": fatal});
            if let Some(kind) = failure.kind.filter(|_| !fatal) {
                event["kind"] = kind.into();
            }
            event
        }
    }
}

fn run(engine: &mut Engine, text: &Text, output: &Output, id: &str, body: &pyjson::Value, cancel: &AtomicBool,
       started: Instant) -> Result<Value, Failure> {
    use pyjson::Value as Py;
    let messages = body.get("messages").ok_or_else(|| refused("'messages'"))?;
    // (each image part a marker of its own until the prompt is rendered)
    let (messages, images) = images::take(messages).map_err(refused)?;
    if !images.is_empty() {
        if let Err(reason) = &engine.vision {
            return Err(refused(format!("this model reads no images: {reason}")));
        }
        // (a pass over an image's rows is a batch of two at the least)
        if engine.model.prefill_batch_size < 2 {
            return Err(refused("this model reads no images with a prefill batch of one token: raise --batch-size"));
        }
    }
    let messages = &messages;
    let tools = body.get("tools").cloned().unwrap_or(Py::Null);
    let thinking = body.get("thinking").is_some_and(Py::truthy);
    let effort = match body.get("reasoning_effort") {
        None => "medium",
        Some(Py::Str(effort)) => effort.as_str(),
        Some(_) => return Err(refused("invalid Straydog reasoning effort")),
    };
    // (a message's own text never writes the template's tokens: see Text::defuse)
    let defuse = |own: &str, assistant: bool| text.defuse_own(own, assistant).into_owned();
    let (messages, tools) = (&chat::defuse_messages(messages, &defuse), chat::defuse_tools(&tools, &defuse));
    let prompt = if images.is_empty() { engine.template.render(messages, &tools, thinking, effort) } else { engine.template.render_parts(messages, &tools, thinking, effort) }
        .map_err(|exc| refused(exc.0))?;
    // A reply asked with no reasoning in a conversation that thinks (`"reasoning": false`): the prompt as it is, its reasoning closed empty where the
    // generation prompt opens it. Rendered with thinking off, the template would drop its effort's words from the system message, and all of the
    // conversation would be read again; closed so, it is what the template writes back of a reply that had none, and the next request goes on from it.
    let unreasoned = thinking && matches!(body.get("reasoning"), Some(Py::Bool(false)));
    let (prompt, thinking) = match unreasoned.then(|| reasoning_closed(&prompt)).flatten() {
        Some(closed) => (closed, false),
        None => (prompt, thinking),
    };
    let (ids, prepared, spans) = if images.is_empty() {
        // A reply sent back keeps the ids the model wrote it in, as far as its text is the prompt's (Text::reach): the same text
        // encoded again can be split otherwise, and the model then read the reply again from the first such place.
        let mut ids = text.encode(&prompt).map_err(Failure::from)?;
        let held = engine.model.held();
        let shared = ids.iter().zip(held).take_while(|(new, old)| new == old).count();
        if shared < held.len() && shared < ids.len() {
            let (count, at) = text.reach(held, &prompt);
            if count > shared {
                let mut kept = held[..count].to_vec();
                kept.extend(text.encode(&prompt[at..]).map_err(Failure::from)?);
                ids = kept;
            }
        }
        (ids, Vec::new(), Vec::new())
    } else {
        let pieces = images::pieces(&prompt, images.len()).map_err(refused)?;
        // (one whose rows are kept is not decoded again: its grid says how long its span is. Decoding each again was ~15 ms an image of
        // every request's first token, with an agent's screenshots all sent each time.)
        // (one named by its digest is one whose rows are kept, or the request is sent again with its bytes: refused before any is decoded)
        let kept_grid = |digest: &[u8; 32]| engine.encoded.iter().find(|(kept, _, _)| kept == digest).map(|&(_, _, grid)| grid);
        let gone: Vec<[u8; 32]> = images.iter().filter_map(|image| match image {
            images::Taken::Held(digest) if kept_grid(digest).is_none() => Some(*digest),
            _ => None,
        }).collect();
        if !gone.is_empty() {
            return Err(not_held(&gone));
        }
        let prepared: Vec<images::QwenImage> = images
            .iter()
            .map(|image| match image {
                images::Taken::Held(digest) => Ok(images::known_qwen(*digest, kept_grid(digest).expect("a kept image"))),
                images::Taken::Bytes(bytes) => {
                    let digest = images::digest(bytes);
                    match kept_grid(&digest) {
                        Some(grid) => Ok(images::known_qwen(digest, grid)),
                        None => images::prepare_qwen(bytes),
                    }
                }
            })
            .collect::<Result<_, _>>()
            .map_err(refused)?;
        let (ids, spans) = images::qwen_ids(text, &pieces, &prepared).map_err(Failure::from)?;
        (ids, prepared, spans)
    };
    let encode_seconds = started.elapsed().as_secs_f64();
    let context = engine.model.context;
    // Validate all request parameters, context bounds, and constraints before touching GPU vision/state.
    let max_new = match body.get("max_tokens") {
        None => 512,
        Some(Py::Null) => context as i128 - ids.len() as i128,
        Some(Py::Int(value)) => *value,
        Some(_) => return Err(refused("Straydog max_tokens must be an integer")),
    };
    let checkpoint = match body.get("checkpoint") {
        None => true,
        Some(Py::Bool(value)) => *value,
        Some(_) => return Err(refused("Straydog checkpoint must be a boolean")),
    };
    let temperature = match body.get("temperature") {
        None => 0.0,
        Some(Py::Int(value)) => *value as f64,
        Some(Py::Float(value)) => *value,
        Some(Py::Bool(value)) => f64::from(u8::from(*value)),
        Some(_) => return Err(refused("invalid Straydog temperature")),
    };
    // Absent, each control is off: the server's API fills in the model card's settings.
    let number = |key: &str, neutral: f64| match body.get(key) {
        None | Some(Py::Null) => Ok(neutral),
        Some(Py::Int(value)) => Ok(*value as f64),
        Some(Py::Float(value)) => Ok(*value),
        Some(_) => Err(refused(format!("invalid Straydog {key}"))),
    };
    let top_k = match body.get("top_k") {
        None | Some(Py::Null) => 0,
        Some(Py::Int(value)) if (0..=1_000_000).contains(value) => *value as usize,
        Some(_) => return Err(refused("invalid Straydog top_k")),
    };
    let sampling = Sampling {
        temperature,
        top_k,
        top_p: number("top_p", 1.0)?,
        min_p: number("min_p", 0.0)?,
        presence_penalty: number("presence_penalty", 0.0)?,
    };
    let seed = match body.get("seed") {
        None => 0,
        Some(Py::Int(value)) if *value >= 0 => *value as u64,
        Some(_) => return Err(refused("invalid Straydog seed")),
    };
    // (a max_tokens past the context gets the room there is, and the reply ends at the context as its length: refused, an agent with
    // an output limit of its own lost its turn at a 215,346-token prompt of 262,144 with max_tokens 65,536)
    let max_new = fitted_max_new(ids.len(), max_new, context);
    if ids.is_empty() || max_new < 1 || max_new > context as i128 || ids.len() as i128 + max_new > context as i128 {
        return Err(refused("Straydog prompt plus output exceeds the allocated context"));
    }
    sampling.check().map_err(refused)?;
    let constraint = Constraint::from_request(body.get("constraint").unwrap_or(&Py::Null), text.token_bytes(), &END_TOKENS, thinking)
        .map_err(refused)?;
    let mut constraint = Constraint::suppressing(constraint, body.get("suppress").unwrap_or(&Py::Null), text.token_bytes()).map_err(refused)?;
    let image_started = Instant::now();
    let image_rows = if spans.is_empty() {
        Vec::new()
    } else {
        let Some(rows) = engine.image_rows(&prepared, &spans, cancel)? else {
            return Ok(json!({"id": id, "event": "done", "finish_reason": "cancelled",
                             "usage": {"prompt_tokens": ids.len(), "completion_tokens": 0, "total_tokens": ids.len(), "cached_tokens": 0},
                             "gpu": gpu_info_or_null(engine.model.info(), concat!(file!(), ":", line!(), " model.info")),
                             "timings": {"encode_seconds": encode_seconds, "images": spans.len()}}));
        };
        rows
    };
    let image_seconds = image_started.elapsed().as_secs_f64();
    // A prompt ending in a tool result continues the same reply; one ending in a user message starts one.
    let turn = match messages {
        Py::Array(items) => items.last().and_then(|last| last.get("role")).and_then(Py::as_str) != Some("tool"),
        _ => true,
    };
    let max_new = max_new as usize;
    let mut stream = text.stream();
    let mut generated = 0usize;
    let mut first_text: Option<f64> = None;
    // (the prompt's progress as last reported, for a failure's line: where in the request it came)
    let mut read = (0usize, 0usize);
    let mut decode_error: Option<Failure> = None;
    let cancelled = || cancel.load(Ordering::SeqCst);
    // A reply that reasons ends it with the template's `</think>`, its one added token: the deltas go
    // without it and a reasoning_end event marks the place. The same text otherwise written (the
    // reasoning quoting a tag) stays the reasoning's.
    let mut think_close = if thinking { text.added_token(THINK_CLOSE) } else { None };
    let any_close = text.added_token(THINK_CLOSE);
    // The held tokens can be more than the tokenizer's for the same text, and with no `max_tokens` the reply's room was all that `ids` left: a
    // client that sends none, as some do, ended the worker on "exceeds the allocated context" on the first such reply.
    let _ = take_prefix(&mut engine.model, &ids);
    let mut agreed = engine.model.agree_with_held(&ids, &text.token_bytes());
    if agreed.len() >= context {
        agreed = ids.clone();
    }
    // After a restart, align to a kept conversation's written tokens so multi-turn resumption does not miss on a re-tokenization boundary.
    for kept in kept_tokens() {
        if !agreed.starts_with(&kept) {
            let aligned = engine.model.agree_with(&agreed, &kept, &text.token_bytes());
            if aligned.len() > kept.len() && aligned.len() < context && aligned.starts_with(&kept) {
                agreed = aligned;
                break;
            }
        }
    }
    // (the images past such a place have moved with it)
    let (agreed, placed) = match images::spans_in(&spans, &ids, &agreed) {
        Some(placed) => (agreed, placed),
        None => (ids.clone(), spans.clone()),
    };
    if !spans.is_empty() && agreed.len() != ids.len() {
        eprintln!("Straydog: a reply read back moves this request's images by {} tokens", agreed.len() as i64 - ids.len() as i64);
    }
    let max_new = max_new.min(context - agreed.len());
    // (a conversation an earlier run kept, which this prompt goes on from)
    let kept_seconds = take_kept(&mut engine.model, output, id, cancel, &agreed);
    // Apply image spans immediately before generation (Phase C).
    engine.model.set_images(placed.iter().map(|&(index, start)| ImageSpan {
        start, grid: prepared[index].grid, rows: image_rows[index].clone().unwrap_or_default(),
    }).collect());
    // A token's text and frame are made on a thread of their own, which the thread that drives the GPUs hands each token to and goes
    // on: a token is two decodes of the detokenizer's window, a frame's serialization and a write to the server's pipe, and they stood
    // between two passes (a tenth of the tokens-out and bookkeeping share of a pass on a host whose cores are shared and slow: 0.8 ms of
    // an 11.4 ms pass of two RTX 3090). Off Windows the emitter looks for tokens rather than sleeping on the channel, so that handing one
    // over is no wake-up call either. The frames keep their order: this thread sends none between the first token and the emitter's end.
    let (tokens_out, tokens_in) = std::sync::mpsc::channel::<u32>();
    // (what the loop guard needs of the reply: where it reasons, and where it writes a tool call)
    let (reasoning_close, tool_open, tool_close) = (think_close, text.added_token(TOOL_OPEN), text.added_token(TOOL_CLOSE));
    let (mut loops, mut loop_dropped) = (0usize, 0usize);
    let result = std::thread::scope(|scope| {
        let (stream, generated, first_text, decode_error, think_close) =
            (&mut stream, &mut generated, &mut first_text, &mut decode_error, &mut think_close);
        let emitter = scope.spawn(move || {
            loop {
                // (Windows' sleep is no finer than its timer, 15.6 ms unless raised: there the emitter waits on the channel)
                #[cfg(windows)]
                let token = match tokens_in.recv() {
                    Ok(token) => token,
                    Err(_) => break,
                };
                #[cfg(not(windows))]
                let token = match tokens_in.try_recv() {
                    Ok(token) => token,
                    Err(std::sync::mpsc::TryRecvError::Empty) => {
                        std::thread::sleep(std::time::Duration::from_micros(200));
                        continue;
                    }
                    Err(std::sync::mpsc::TryRecvError::Disconnected) => break,
                };
                *generated += 1;
                match stream.push(token) {
                    Ok(delta) => {
                        let ended = *think_close == Some(token);
                        let delta = reply_text(delta, token, any_close);
                        if !delta.is_empty() {
                            first_text.get_or_insert_with(|| started.elapsed().as_secs_f64());
                            output.send(&json!({"id": id, "event": "delta", "content": delta, "tokens": *generated}));
                        }
                        if ended {
                            *think_close = None;
                            output.send(&json!({"id": id, "event": "reasoning_end", "tokens": *generated}));
                        }
                    }
                    Err(exc) => {
                        decode_error.get_or_insert_with(|| session_lost(exc.to_string()));
                    }
                }
            }
        });
        // A reply that falls into a loop (crate::loop_guard) is sent none of its copies but the first: the tokens of a run that may
        // become one wait here, and once it is one the generation stops, the copies the reader has not had are let go, and the reply
        // goes on from there with the token they began with refused for a while. A third loop ends the reply. Until then nothing
        // changes what is generated, and a token waits only while a run repeats.
        let guarding = loop_guarding();
        let token_bytes = text.token_bytes();
        let mut guard = LoopGuard::new();
        let (mut reply, mut waiting, mut sent): (Vec<u32>, Vec<u32>, usize) = (Vec::new(), Vec::new(), 0);
        let (mut prompt, mut going_on) = (agreed.clone(), false);
        let looped = AtomicBool::new(false);
        let result = loop {
            let stop = || cancelled() || looped.load(Ordering::SeqCst);
            let (mut reasoning, mut in_tool) = reply_places(&reply, reasoning_close, tool_open, tool_close);
            let mut found: Option<(usize, usize)> = None;
            let attempt = engine.model.generate_constrained(
                &prompt, max_new - reply.len(), &sampling, seed, &stop,
                &mut |done, total| {
                    read = (done, total);
                    output.send(&json!({"id": id, "event": "progress", "done": done, "total": total}))
                },
                turn && !going_on, checkpoint,
                &mut |token| {
                    // (a pass's tokens after a loop's last: let go with it)
                    if found.is_some() {
                        return;
                    }
                    reply.push(token);
                    let bounds = if reasoning { loop_guard::REASONING } else { loop_guard::ANSWER };
                    let seen = guard.push(token, bounds, loop_guard::word(token_bytes.bytes_of(token)));
                    if Some(token) == reasoning_close {
                        reasoning = false;
                    }
                    if Some(token) == tool_open {
                        in_tool = true;
                    } else if Some(token) == tool_close {
                        in_tool = false;
                    }
                    match seen {
                        Seen::Loop { keep, period } if guarding && !in_tool => {
                            found = Some((keep, period));
                            looped.store(true, Ordering::SeqCst);
                        }
                        Seen::Repeating if guarding && !in_tool => waiting.push(token),
                        _ => {
                            for waited in waiting.drain(..).chain([token]) {
                                let _ = tokens_out.send(waited);
                                sent += 1;
                            }
                        }
                    }
                },
                constraint.as_mut(),
            );
            let Some((keep, period)) = found.filter(|_| attempt.is_ok()) else {
                for waited in waiting.drain(..) {
                    let _ = tokens_out.send(waited);
                }
                break attempt;
            };
            // The copies the reader has not had go; the reply goes on after what it has, the token they began with refused.
            let cut = keep.max(sent);
            let refused = reply.get(cut).copied();
            loops += 1;
            loop_dropped += reply.len() - cut;
            eprintln!("Straydog loop guard: a loop of {period}-token blocks from token {} of the reply; {} tokens let go{}",
                      keep - period, reply.len() - cut, if loops == LOOPS_ENDING { ", the reply ends" } else { "" });
            reply.truncate(cut);
            waiting.clear();
            guard.truncate(cut);
            looped.store(false, Ordering::SeqCst);
            if loops == LOOPS_ENDING || cut >= max_new || cancelled() {
                break Ok(());
            }
            let rebuilt = Constraint::from_request(body.get("constraint").unwrap_or(&Py::Null), text.token_bytes(), &END_TOKENS, thinking)
                .and_then(|held| Constraint::suppressing(held, body.get("suppress").unwrap_or(&Py::Null), text.token_bytes()));
            constraint = match rebuilt {
                Ok(held) => held,
                Err(message) => break Err(message),
            };
            if let Some(held) = constraint.as_mut() {
                for &token in &reply {
                    held.advance(token);
                }
            }
            if let Some(refused) = refused {
                let steps = (2 * period).max(32) as u32;
                match constraint.as_mut() {
                    Some(held) => held.ban(refused, steps),
                    None => constraint = Some(Constraint::banning(text.token_bytes(), refused, steps)),
                }
            }
            prompt = agreed.iter().chain(&reply).copied().collect();
            going_on = true;
        };
        // (every token handed over is out before anything after the generation is sent)
        drop(tokens_out);
        if emitter.join().is_err() {
            return Err("Straydog token emitter ended unexpectedly".to_string());
        }
        result
    });
    result.map_err(|message| {
        let failure = engine_failed(message, concat!(file!(), ":", line!(), " model.generate"));
        // (a line of its own: the message is left as it is, as what it ends with decides how the failure is taken)
        if failure.fatal {
            eprintln!("Straydog failure place: {}", failure_place(read, generated, agreed.len(), &engine.model));
        }
        failure
    })?;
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
    let mut timings = engine.model.last_metrics.clone();
    if engine.model.weights.dflash2 {
        timings.insert("engine_drafter".into(), json!("DFlash2"));
    } else if engine.model.weights.drafter {
        timings.insert("engine_drafter".into(), json!("MTP"));
    }
    timings.insert("encode_seconds".into(), json!(encode_seconds));
    if !spans.is_empty() {
        timings.insert("images".into(), json!(spans.len()));
        timings.insert("image_seconds".into(), json!(image_seconds));
    }
    if let Some(seconds) = kept_seconds {
        timings.insert("kept_seconds".into(), json!(seconds));
    }
    if loops > 0 {
        timings.insert("loops".into(), json!(loops));
        timings.insert("loop_dropped_tokens".into(), json!(loop_dropped));
    }
    timings.insert("first_text_seconds".into(), json!(first_text));
    timings.insert("request_seconds".into(), json!(started.elapsed().as_secs_f64()));
    let cached = timings.get("cached_tokens").and_then(Value::as_u64).unwrap_or(0);
    Ok(json!({
        "id": id, "event": "done", "finish_reason": finish_reason,
        "usage": {"prompt_tokens": ids.len(), "completion_tokens": generated, "total_tokens": ids.len() + generated,
                  "cached_tokens": cached},
        "gpu": gpu_info_or_null(engine.model.info(), concat!(file!(), ":", line!(), " model.info")),
        "overview": engine.model.overview(false),
        "timings": timings,
    }))
}

/// `prompt` with the reasoning its generation prompt opens closed empty, as the template writes back a reply with none: Qwen3.8's
/// `<think>\n` reasoning `\n</think>\n\n`, Qwen4's `<think>` reasoning `</think>` with no line ends; none for a prompt that does not end by
/// opening it.
fn reasoning_closed(prompt: &str) -> Option<String> {
    if prompt.ends_with("<think>\n") {
        Some(format!("{prompt}\n{THINK_CLOSE}\n\n"))
    } else if prompt.ends_with("<think>") {
        Some(format!("{prompt}{THINK_CLOSE}"))
    } else {
        None
    }
}

/// Pure decision helper for Phase B.2 E2-only decode pass-boundary yield.
#[allow(clippy::too_many_arguments)]
fn should_yield_decode_pass(
    supports_e2: bool,
    self_e2_eligible: bool,
    sibling_prefill_count: usize,
    sibling_e2_count: usize,
    has_free_seat: bool,
    tracker_active_count: usize,
    active_now: usize,
    deferred_now: usize,
    waiting_kept_now: usize,
) -> bool {
    if !supports_e2 {
        return false;
    }
    let sibling_can_form_e2 = if self_e2_eligible {
        sibling_e2_count >= 1
    } else {
        sibling_e2_count >= 2
    };
    let known_inflight = active_now
        .saturating_add(deferred_now)
        .saturating_add(waiting_kept_now);
    let has_new_arrived_waiter = has_free_seat && tracker_active_count > known_inflight;
    sibling_prefill_count > 0 || sibling_can_form_e2 || has_new_arrived_waiter
}

#[cfg(test)]
mod tests {
    /// Decides: a prompt goes on from the longest kept conversation it begins with, with a token left to run; none when it begins with none.
    #[test]
    fn a_prompt_takes_the_longest_kept_conversation_it_begins_with() {
        let kept = vec![(0, vec![1, 2, 3]), (2, vec![1, 2, 3, 4, 5]), (3, vec![1, 9])];
        assert_eq!(super::kept_for(&kept, &[1, 2, 3, 4, 5, 6]), Some((2, 5)));
        assert_eq!(super::kept_for(&kept, &[1, 2, 3, 4, 5]), Some((0, 3)), "a token is left to run");
        assert_eq!(super::kept_for(&kept, &[1, 9, 9]), Some((3, 2)));
        assert_eq!(super::kept_for(&kept, &[7, 8]), None);
        assert_eq!(super::kept_for(&[], &[1, 2]), None);
    }

    /// The template's `</think>` token is never a reply's text: dropped from its delta wherever it comes (the reasoning's end, or again
    /// after it), while another token's text that holds the same characters stays.
    #[test]
    fn the_think_close_token_is_never_reply_text() {
        let close = Some(7u32);
        assert_eq!(super::reply_text("you.</think>".to_string(), 7, close), "you.");
        assert_eq!(super::reply_text("</think>".to_string(), 7, close), "");
        assert_eq!(super::reply_text("a </think> b".to_string(), 8, close), "a </think> b");
        assert_eq!(super::reply_text("</think>".to_string(), 7, None), "</think>");
    }
    /// A kept conversation's token list may hold an image's positions (their ids from its digest), and nothing else past the vocabulary.
    #[test]
    fn a_kept_list_may_hold_image_positions() {
        let vocabulary = straydog_engine::gpu::VOCABULARY as u32;
        assert!(super::kept_token(0) && super::kept_token(vocabulary - 1));
        assert!(!super::kept_token(vocabulary) && !super::kept_token(straydog_engine::vision::IMAGE_TOKEN - 1));
        assert!(super::kept_token(straydog_engine::vision::IMAGE_TOKEN) && super::kept_token(u32::MAX));
    }

    /// A reply without reasoning is the generation prompt with its reasoning closed empty: the text the template writes back of a reply with none, so
    /// that the next request reads on from it.
    #[test]
    fn a_reply_without_reasoning_closes_it_as_the_template_writes_one_that_had_none() {
        let template = straydog_engine::chat::ChatTemplate::new(
            "{%- for m in messages %}<|im_start|>{{ m.role }}\n{% if m.role == 'assistant' %}<think>\n{{ m.reasoning_content|default('') }}\n</think>\n\n{% endif %}{{ m.content }}<|im_end|>\n{% endfor %}\
             {%- if add_generation_prompt %}<|im_start|>assistant\n{% if enable_thinking is defined and enable_thinking is false %}<think>\n\n</think>\n\n{% else %}<think>\n{% endif %}{% endif %}",
        )
        .unwrap();
        let parse = |text: &str| straydog_engine::pyjson::parse(text).unwrap();
        let prompt = template.render(&parse(r#"[{"role": "user", "content": "hi"}]"#), &parse("null"), true, "medium").unwrap();
        let closed = reasoning_closed(&prompt).unwrap();
        let answered = parse(r#"[{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}]"#);
        let next = template.render(&answered, &parse("null"), true, "medium").unwrap();
        assert!(next.starts_with(&format!("{closed}hello")), "{closed:?} then {next:?}");
        assert!(reasoning_closed("<|im_start|>assistant\n").is_none());
    }

    use super::*;

    const MIB: u64 = 1 << 20;

    #[test]
    fn autos_margin_scales_on_small_cards_and_stays_from_16_gb() {
        // Windows, as CUDA reports cards: an eighth of each and 256 MiB, in whole 256 MiB
        for (total, margin) in [(2048, 512), (4096, 768), (6144, 1024), (6078, 1024), (8188, 1280), (12288, 1792), (16303, 2048), (16376, 2048), (24564, 2048)] {
            assert_eq!(margin_on(true, total * MIB), margin * MIB, "{total} MiB");
        }
        // what f6362a9 left from 16 GB up: 2 GiB or 3%
        for total in [16303, 24564, 49140, 81920, 131072] {
            assert_eq!(margin_on(true, total * MIB), (2048 * MIB).max(total * MIB / 100 * 3), "{total} MiB");
        }
        // elsewhere, 512 MiB or 3%, whatever the card
        for total in [6144, 16303, 32624] {
            assert_eq!(margin_on(false, total * MIB), (512 * MIB).max(total * MIB / 100 * 3), "{total} MiB");
        }
        // the budget: whole 256 MiB as before from a 12 GB card, off Windows on any; finer on a small one under Windows
        assert_eq!(auto_budget(true, 13_384 * MIB, 16303 * MIB), 11_264 * MIB);
        assert_eq!(auto_budget(false, 6000 * MIB, 6144 * MIB), 5376 * MIB);
        assert_eq!(auto_budget(true, 5344 * MIB, 6144 * MIB), 4288 * MIB);
        assert_eq!(auto_budget(true, 500 * MIB, 6144 * MIB), 0);
    }

    #[test]
    fn signed_headroom_counts_over_budget_usage_and_keeps_the_runtime_margin() {
        let total = 16 << 30;
        assert_eq!(headroom_budget(13 << 30, -(2 << 30), true, total, None), 10 * (1 << 30) + 512 * MIB);
        assert_eq!(headroom_budget(1 << 30, -(2 << 30), true, total, None), 0);
        assert_eq!(headroom_budget(u64::MAX, i64::MAX, true, total, None), total - 512 * MIB);
        assert_eq!(headroom_budget(8 << 30, 3 << 30, false, total, None), auto_budget(true, 11 << 30, total));
        assert_eq!(headroom_budget(8 << 30, -1, false, total, None), auto_budget(true, 8 << 30, total));
        // Small cards keep 64 MiB granularity; larger ones keep 256 MiB and a 3% margin when greater.
        assert_eq!(headroom_budget(2000 * MIB, 0, true, 8 << 30, None), 1472 * MIB);
        assert_eq!(headroom_budget(2000 * MIB, 0, true, total, None), 1280 * MIB);
        let large = 80 << 30;
        assert_eq!(headroom_budget(70 << 30, 0, true, large, None), ((70 << 30) - margin_on(false, large)) / (256 * MIB) * (256 * MIB));
    }

    #[test]
    fn budget_reductions_ignore_cooldown_but_growth_waits_two_more_requests() {
        let budget = 8 << 30;
        let limit = VramLimit::new(budget, 0);
        assert_eq!(vram_target(budget, budget - MIB, 1, false, Some(limit), None), budget - MIB);
        assert_eq!(vram_target(budget, budget + (2 << 30), 3, false, Some(limit), None), budget);
        for requests in [0, 1, 2] {
            assert_eq!(vram_target(budget, budget + (2 << 30), requests, true, Some(limit), None), budget);
        }
        let grown = vram_target(budget, budget + (2 << 30), 3, true, Some(limit), None);
        assert_eq!(grown, budget + VRAM_GROWTH);
        // The retry limit follows the actual resulting budget, even if it was less than requested.
        let actual = grown - 64 * MIB;
        let next = VramLimit::new(actual, 3);
        assert_eq!(next.retry_after, 5);
        assert_eq!(vram_target(actual, budget + (2 << 30), 5, true, Some(next), None), actual);
        assert_eq!(vram_target(actual, budget + (2 << 30), 6, true, Some(next), None), actual + VRAM_GROWTH);
        assert_eq!(vram_target(budget, budget + VRAM_GROWTH - 1, 10, true, None, None), budget);
        assert_eq!(vram_target(budget, budget + (4 << 30), 10, true, None, None), budget + VRAM_GROWTH);
        assert_eq!(VramLimit::new(0, u64::MAX).retry_after, u64::MAX);
    }

    #[test]
    fn a_budget_a_wait_timeout_lowered_grows_no_further_but_still_shrinks() {
        let held = 4909273976;
        // (the growth that timed out again: 4.57 -> 5.07 GiB)
        assert_eq!(held_growth(held, held + VRAM_GROWTH, Some(held)), held);
        assert_eq!(held_growth(held, held - MIB, Some(held)), held - MIB);
        // a budget that shrank below it under pressure grows back as far as it, no further
        assert_eq!(held_growth(held - VRAM_GROWTH, held + VRAM_GROWTH, Some(held)), held);
        assert_eq!(held_growth(held, held + VRAM_GROWTH, None), held + VRAM_GROWTH);
    }

    #[test]
    fn explicit_vram_caps_bound_signed_headroom_and_keep_the_safety_margin() {
        let total = 16 << 30;
        assert_eq!(headroom_budget(8 << 30, 4 << 30, true, total, Some(10 << 30)), 10 << 30);
        assert_eq!(headroom_budget(8 << 30, 4 << 30, true, total, Some(12 << 30)), (11 << 30) + 512 * MIB);
        // Positive raw headroom can still leave too little room after the runtime reserve.
        assert_eq!(headroom_budget(8 << 30, 256 * MIB as i64, true, total, Some(8 << 30)), (7 << 30) + 768 * MIB);
        assert_eq!(headroom_budget(13 << 30, -(2 << 30), true, total, Some(12 << 30)), (10 << 30) + 512 * MIB);
        assert_eq!(headroom_budget(13 << 30, -(2 << 30), true, total, Some(8 << 30)), 8 << 30);
        assert_eq!(headroom_budget(1 << 30, -(2 << 30), true, total, Some(8 << 30)), 0);
    }

    #[test]
    fn explicit_vram_caps_keep_cooldowns_and_allow_only_the_final_small_growth() {
        let (budget, cap) = (8 << 30, 10 << 30);
        let limit = VramLimit::new(budget, 0);
        assert_eq!(vram_target(budget, 7 << 30, 1, false, Some(limit), Some(cap)), 7 << 30);
        for requests in [0, 1, 2] {
            assert_eq!(vram_target(budget, 20 << 30, requests, true, Some(limit), Some(cap)), budget);
        }
        assert_eq!(vram_target(budget, 20 << 30, 3, false, Some(limit), Some(cap)), budget);
        assert_eq!(vram_target(budget, 20 << 30, 3, true, Some(limit), Some(cap)), budget + VRAM_GROWTH);
        assert_eq!(vram_target(12 << 30, 20 << 30, 0, false, None, Some(cap)), cap);
        let near = cap - 128 * MIB;
        let last = VramLimit::new(near, 0);
        assert_eq!(vram_target(near, cap, 2, true, Some(last), Some(cap)), near);
        assert_eq!(vram_target(near, cap, 3, false, Some(last), Some(cap)), near);
        assert_eq!(vram_target(near, cap - 1, 3, true, Some(last), Some(cap)), near);
        assert_eq!(vram_target(near, cap, 3, true, Some(last), Some(cap)), cap);
        assert_eq!(vram_target(near, cap, 3, true, Some(last), None), near);
        assert_eq!(vram_target(cap, 20 << 30, 3, true, None, Some(cap)), cap);
    }

    #[test]
    fn explicit_vram_caps_stay_per_device_and_bound_every_target_path() {
        let caps = [6 << 30, 10 << 30];
        assert!(validate_vram_caps(Some(&caps), 2).is_ok());
        assert!(validate_vram_caps(None, 2).is_ok());
        for devices in [0, 1, 3] { assert!(validate_vram_caps(Some(&caps), devices).is_err()); }
        // Runtime free-memory fallback retains the larger desktop reserve, then each GPU's own ceiling.
        let wanted = caps.map(|cap| headroom_budget(8 << 30, 3 << 30, false, 16 << 30, Some(cap)));
        assert_eq!(wanted, [6 << 30, 9 << 30]);
        assert_eq!(headroom_budget(8 << 30, -1, false, 16 << 30, Some(caps[1])), auto_budget(true, 8 << 30, 16 << 30));
        for cap in [0, caps[0], caps[1]] {
            for budget in [0, 5 << 30, 12 << 30] {
                for wanted in [0, 9 << 30, 20 << 30] {
                    for allow_grow in [false, true] {
                        for limit in [None, Some(VramLimit::new(5 << 30, 0))] {
                            assert!(vram_target(budget, wanted, 3, allow_grow, limit, Some(cap)) <= cap);
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn explicit_startup_waits_at_most_ten_seconds_and_uses_the_available_budget() {
        let total = 16 << 30;
        assert_eq!(explicit_startup_budget(8 << 30, 9 << 30, total, Duration::ZERO), Some(8 << 30));
        assert_eq!(explicit_startup_budget(8 << 30, 8 << 30, total, Duration::ZERO), Some((7 << 30) + 512 * MIB));
        assert_eq!(explicit_startup_budget(8 << 30, 7 << 30, total, Duration::from_secs(9)), None);
        assert_eq!(explicit_startup_budget(8 << 30, 7 << 30, total, WINDOWS_EXPLICIT_WAIT), Some((6 << 30) + 512 * MIB));
        assert_eq!(explicit_startup_budget(20 << 30, total, total, WINDOWS_EXPLICIT_WAIT), Some((15 << 30) + 512 * MIB));
        // Below the old generic minimum is still a candidate for actual placement to judge.
        assert_eq!(explicit_startup_budget(8 << 30, 1 << 30, total, WINDOWS_EXPLICIT_WAIT), Some(512 * MIB));
        assert_eq!(explicit_startup_budget(8 << 30, 2000 * MIB, 8 << 30, WINDOWS_EXPLICIT_WAIT), Some(1472 * MIB));
    }

    #[test]
    fn explicit_startup_keeps_original_caps_and_reports_final_budgets_and_real_errors() {
        let caps = parse_explicit_vram_caps(&format!("{},{}", 8u64 << 30, 12u64 << 30), 2).unwrap();
        assert_eq!(caps, [8 << 30, 12 << 30]);
        assert!(parse_explicit_vram_caps("1,2", 1).is_err());
        let line = explicit_startup_line(3, caps[0], (6 << 30) + 256 * MIB).unwrap();
        assert!(line.contains("GPU 3") && line.contains("8.00 GiB") && line.contains("6.25 GiB") && line.contains("safety margin"));
        assert!(explicit_startup_line(3, caps[0], caps[0]).is_none());
        let reason = "the GPU budget cannot hold the model's dense weights; raise --vram";
        let error = startup_vram_error(reason.into(), Some(&caps[..1]), &[512 * MIB]);
        assert!(error.contains("8.00") && error.contains("0.50") && error.contains("still too small") && error.ends_with(reason));
        let fault = "an illegal memory access was encountered";
        let error = startup_vram_error(fault.into(), Some(&caps[..1]), &[512 * MIB]);
        assert!(error.ends_with(fault) && !error.contains("still too small"));
        assert!(engine_failed(error, "initialization").fatal);
        assert_eq!(startup_vram_error(reason.into(), None, &[512 * MIB]), reason);
        assert_eq!(startup_vram_error(reason.into(), Some(&caps), &caps), reason);
    }

    #[test]
    fn explicit_growth_requires_more_headroom_and_eight_further_requests_after_rollback() {
        let (total, delta) = (16 << 30, VRAM_GROWTH);
        let initial = 1_767_690_240;
        let hold = VramGrowthHold::failed(None, initial, Some(254_649_958), delta, total, 10);
        assert_eq!(hold, VramGrowthHold { needed: 2_586_782_106, retry_after: 18 });
        for requests in [10, 11, 18] {
            assert!(!explicit_growth_allowed(hold.needed + 1, delta, total, requests, Some(hold)));
        }
        assert!(!explicit_growth_allowed(initial, delta, total, 19, Some(hold)));
        assert!(!explicit_growth_allowed(hold.needed, delta, total, 19, Some(hold)));
        assert!(explicit_growth_allowed(hold.needed + 1, delta, total, 19, Some(hold)));
        let smaller_gap = VramGrowthHold::failed(Some(hold), 1 << 30, Some((1 << 30) - 1), delta, total, 20);
        assert_eq!(smaller_gap.needed, hold.needed);
        let saturated = VramGrowthHold::failed(Some(hold), i64::MAX, Some(i64::MIN), u64::MAX, total, u64::MAX);
        assert_eq!(saturated.needed, i64::MAX);
        assert_eq!(saturated.retry_after, u64::MAX);
        assert!(!explicit_growth_allowed(i64::MAX, delta, total, u64::MAX, Some(saturated)));
    }

    #[test]
    fn explicit_growth_checks_actual_delta_and_accepts_the_exact_post_growth_reserve() {
        let (total, before, delta) = (16 << 30, 8 << 30, 64 * MIB);
        let required = (margin_on(false, total) + delta) as i64;
        assert!(!explicit_growth_allowed(-1, delta, total, 0, None));
        assert!(!explicit_growth_allowed(required - 1, delta, total, 0, None));
        assert!(explicit_growth_allowed(required, delta, total, 0, None));
        let restored = std::cell::Cell::new(0);
        assert!(verify_explicit_growth(before, before + delta, total, Ok(required), || {
            restored.set(restored.get() + 1);
            Ok(before)
        }).unwrap().is_none());
        assert_eq!(restored.get(), 0);
        for post in [required - 1, -1] {
            let result = verify_explicit_growth(before, before + delta, total, Ok(post), || {
                restored.set(restored.get() + 1);
                Ok(before)
            }).unwrap();
            assert_eq!(result, Some((before, Ok(post))));
        }
        assert_eq!(restored.get(), 2);
    }

    #[test]
    fn explicit_growth_query_failure_still_rolls_back_and_rollback_errors_stay_fatal() {
        let (total, before) = (16 << 30, 8 << 30);
        let fault = "headroom query: an illegal memory access was encountered";
        let restored = std::cell::Cell::new(false);
        let result = verify_explicit_growth(before, before + VRAM_GROWTH, total, Err(fault.into()), || {
            restored.set(true);
            Ok(before)
        }).unwrap();
        assert!(restored.get());
        assert_eq!(result, Some((before, Err(fault.into()))));
        let error = verify_explicit_growth(before, before + VRAM_GROWTH, total, Err(fault.into()), || Err("rollback device fault".into())).unwrap_err();
        assert!(error.contains(fault) && error.contains("rollback device fault") && error.ends_with("unusable"));
        assert!(engine_failed(error, "rollback").fatal);
        let error = verify_explicit_growth(before, before + VRAM_GROWTH, total, Ok(0), || Ok(before + 1)).unwrap_err();
        assert!(error.ends_with("unusable") && engine_failed(error, "rollback").fatal);
    }

    #[test]
    fn an_after_request_rollback_fault_poison_blocks_all_later_gpu_callbacks() {
        let fault = verify_explicit_growth(8 << 30, (8 << 30) + VRAM_GROWTH, 16 << 30, Ok(0), || Err("rollback device fault".into())).unwrap_err();
        let mut poison = ExplicitVramPoison::default();
        let work = std::cell::Cell::new(0);
        let adjusted = Err(fault.clone());
        assert_eq!(poison.after_request(true, &adjusted, || work.set(work.get() + 1)), Err(fault.clone()));
        assert_eq!(work.get(), 0, "after_request must skip its remaining GPU work");
        for _entry in ["request", "reset", "state export", "warm fill"] {
            assert_eq!(poison.guard(|| work.set(work.get() + 1)), Err(fault.clone()));
        }
        assert!(poison.after_request(true, &Ok(()), || work.set(work.get() + 1)).is_err());
        assert_eq!(work.get(), 0, "a later successful status must not clear the poison");
    }

    #[test]
    fn the_after_request_poison_policy_preserves_auto_and_recoverable_explicit_work() {
        let work = std::cell::Cell::new(0);
        let mut auto = ExplicitVramPoison::default();
        assert!(auto.after_request(false, &Err("GPU memory state is unusable".into()), || work.set(work.get() + 1)).is_ok());
        assert!(auto.guard(|| work.set(work.get() + 1)).is_ok());
        let mut explicit = ExplicitVramPoison::default();
        let refusal = format!("minimum budget reached; {}", straydog_engine::model::VRAM_NO_MEMORY);
        assert!(explicit.after_request(true, &Err(refusal), || work.set(work.get() + 1)).is_ok());
        assert!(explicit.after_request(true, &Ok(()), || work.set(work.get() + 1)).is_ok());
        assert_eq!(work.get(), 4);
    }

    /// A model's side of a warm start's slot fill: its request count, and the swaps it still wants.
    struct Slots {
        requests: u64,
        wanted: u64,
        steps: u64,
    }

    fn fill(engine: &Arc<Mutex<Slots>>, longest: Duration, mut after: impl FnMut(&mut Slots)) -> Filled {
        fill_slots(&Arc::downgrade(engine), 0, |slots: &Slots| slots.requests, |slots: &mut Slots| {
            slots.steps += 1;
            slots.wanted = slots.wanted.saturating_sub(1);
            after(slots);
            Ok(slots.wanted > 0)
        }, Duration::ZERO, Duration::from_millis(100), longest)
    }

    /// Decides: the fill steps until the slots want nothing more, and a model that wants none is not stepped twice.
    #[test]
    fn the_slot_fill_steps_until_nothing_is_wanted() {
        let engine = Arc::new(Mutex::new(Slots { requests: 0, wanted: 5, steps: 0 }));
        assert_eq!(fill(&engine, Duration::from_secs(30), |_| {}), Filled::Done);
        assert_eq!(engine.lock().unwrap().steps, 5);
        let engine = Arc::new(Mutex::new(Slots { requests: 0, wanted: 0, steps: 0 }));
        assert_eq!(fill(&engine, Duration::from_secs(30), |_| {}), Filled::Done);
        assert_eq!(engine.lock().unwrap().steps, 1);
    }

    /// Decides: a request that began before, or between two steps, ends the fill before the next step; a step that fails ends it with its reason; a
    /// fill that wants more for longer than it may is over; and a worker that ended (nobody holds the engine) is the end of it.
    #[test]
    fn a_request_a_failure_the_time_and_the_engine_ending_each_end_the_slot_fill() {
        let engine = Arc::new(Mutex::new(Slots { requests: 1, wanted: 5, steps: 0 }));
        assert_eq!(fill(&engine, Duration::from_secs(30), |_| {}), Filled::CutShort);
        assert_eq!(engine.lock().unwrap().steps, 0, "a request that began first leaves the slots to itself");
        let engine = Arc::new(Mutex::new(Slots { requests: 0, wanted: 50, steps: 0 }));
        assert_eq!(fill(&engine, Duration::from_secs(30), |slots| if slots.steps == 3 { slots.requests += 1 }), Filled::CutShort);
        assert_eq!(engine.lock().unwrap().steps, 3, "the steps before it stand, none after");
        let engine = Arc::new(Mutex::new(Slots { requests: 0, wanted: 50, steps: 0 }));
        let failed = fill_slots(&Arc::downgrade(&engine), 0, |slots: &Slots| slots.requests, |_: &mut Slots| Err("the device said no".to_string()),
                                Duration::ZERO, Duration::from_millis(100), Duration::from_secs(30));
        assert_eq!(failed, Filled::Failed("the device said no".into()));
        let engine = Arc::new(Mutex::new(Slots { requests: 0, wanted: u64::MAX, steps: 0 }));
        assert_eq!(fill(&engine, Duration::from_millis(20), |_| std::thread::sleep(Duration::from_millis(5))), Filled::Done);
        let steps = engine.lock().unwrap().steps;
        assert!((1..100).contains(&steps), "{steps} steps in 20 ms");
        let weak = Arc::downgrade(&engine);
        drop(engine);
        assert_eq!(fill_slots(&weak, 0, |slots: &Slots| slots.requests, |_: &mut Slots| Ok(true), Duration::ZERO, Duration::from_millis(100),
                              Duration::from_secs(30)), Filled::Gone);
    }

    /// Decides: a request that comes while the fill steps takes the engine between two of them (the fill holds it for a step at a time) and ends the fill.
    #[test]
    fn a_request_that_comes_meanwhile_gets_the_engine_between_steps() {
        let engine = Arc::new(Mutex::new(Slots { requests: 0, wanted: u64::MAX, steps: 0 }));
        let filling = {
            let weak = Arc::downgrade(&engine);
            std::thread::spawn(move || fill_slots(&weak, 0, |slots: &Slots| slots.requests, |slots: &mut Slots| {
                slots.steps += 1;
                std::thread::sleep(Duration::from_millis(2));
                Ok(true)
            }, Duration::from_millis(1), Duration::from_millis(100), Duration::from_secs(60)))
        };
        std::thread::sleep(Duration::from_millis(50));
        let waited = Instant::now();
        {
            let mut engine = engine.lock().unwrap();
            engine.requests += 1;
        }
        let waited = waited.elapsed();
        assert_eq!(filling.join().unwrap(), Filled::CutShort);
        assert!(waited < Duration::from_secs(2), "the request waited {waited:?} for the engine");
        assert!(engine.lock().unwrap().steps >= 1);
    }

    /// Decides: a request that holds the engine (for seconds, as one does) ends the fill after the patience it was given, not when the request ends.
    #[test]
    fn a_request_that_keeps_the_engine_ends_the_fill_without_waiting_for_it() {
        let engine = Arc::new(Mutex::new(Slots { requests: 0, wanted: u64::MAX, steps: 0 }));
        let held = engine.lock().unwrap();
        let waited = Instant::now();
        let filled = fill_slots(&Arc::downgrade(&engine), 0, |slots: &Slots| slots.requests, |_: &mut Slots| Ok(true), Duration::ZERO,
                                Duration::from_millis(50), Duration::from_secs(60));
        assert_eq!(filled, Filled::CutShort);
        assert!(waited.elapsed() < Duration::from_secs(2), "{:?}", waited.elapsed());
        drop(held);
    }

    /// Decides: a placement's key names each GPU with its budget as it was given, the context and the drafter, so that no other placement of the model
    /// has it: another GPU, budget, `auto` against a size, context or drafter makes another key; the same placement makes the same.
    #[test]
    fn a_placements_key_names_what_the_placement_is() {
        let gib = |gib: u64| (gib << 30).to_string();
        let one = vec![(0, "NVIDIA GeForce RTX 5090".to_string())];
        let key = placement_key(&one, &gib(12), 32768, true);
        assert_eq!(key, "0:NVIDIA GeForce RTX 5090@12G; ctx 32768; drafter");
        assert_eq!(placement_key(&one, &gib(12), 32768, true), key);
        assert_eq!(placement_key(&one, "auto", 32768, true), "0:NVIDIA GeForce RTX 5090@auto; ctx 32768; drafter");
        assert_eq!(placement_key(&one, &gib(12), 32768, false), "0:NVIDIA GeForce RTX 5090@12G; ctx 32768; no drafter");
        let others = [placement_key(&one, &gib(11), 32768, true), placement_key(&one, "auto", 32768, true), placement_key(&one, &gib(12), 65536, true),
                      placement_key(&one, &gib(12), 32768, false), placement_key(&[(1, "NVIDIA GeForce RTX 5090".into())], &gib(12), 32768, true),
                      placement_key(&[(0, "NVIDIA GeForce RTX 3090".into())], &gib(12), 32768, true)];
        assert!(others.iter().all(|other| *other != key) && (0..others.len()).all(|at| (0..at).all(|before| others[at] != others[before])), "{others:?}");
        // (two GPUs, each with its own budget; a budget between whole GiB to hundredths; a budget that is not a number, or missing for a GPU, stays as it
        // is given, or is a mark: the worker has refused those before it comes to a key)
        let two = vec![(0, "NVIDIA GeForce RTX 5090".to_string()), (1, "NVIDIA GeForce RTX 3090".to_string())];
        let given = format!("{},{}", gib(12), (11.5 * (1u64 << 30) as f64) as u64);
        assert_eq!(placement_key(&two, &given, 8192, true), "0:NVIDIA GeForce RTX 5090@12G,1:NVIDIA GeForce RTX 3090@11.5G; ctx 8192; drafter");
        assert_eq!(placement_key(&two, "auto", 8192, true), "0:NVIDIA GeForce RTX 5090@auto,1:NVIDIA GeForce RTX 3090@auto; ctx 8192; drafter");
        assert_eq!(placement_key(&two, &gib(12), 8192, true), "0:NVIDIA GeForce RTX 5090@12G,1:NVIDIA GeForce RTX 3090@?; ctx 8192; drafter");
        assert_eq!(budget_label(10 << 30), "10G");
        assert_eq!(budget_label(0), "0G");
        assert_eq!(budget_label((6.25 * (1u64 << 30) as f64) as u64), "6.25G");
        assert_eq!(placement_key(&one, "lots", 1, true), "0:NVIDIA GeForce RTX 5090@lots; ctx 1; drafter");
    }

    #[test]
    fn a_refusal_under_auto_says_what_it_took() {
        let reason = "the GPU budget cannot hold the model's dense weights";
        let refused = auto_too_small(format!("{reason}; raise --vram"), "auto", &[3 << 30]);
        assert!(refused.starts_with(reason) && refused.contains("`auto` took 3.00 GiB") && refused.contains("close what holds"), "{refused}");
        assert_eq!(auto_too_small(format!("{reason}; raise --vram"), "5368709120", &[5 << 30]), format!("{reason}; raise --vram"));
        assert_eq!(auto_too_small("other".into(), "auto", &[3 << 30]), "other");
    }

    // No GPU or model: an actual tokenizer error goes through the production request
    // completion/reset path, followed by another request on the same served instance.
    struct TokenizerOnly {
        resets: usize,
        reset_fails: bool,
    }

    impl Served for TokenizerOnly {
        fn run(&mut self, text: &Arc<Text>, _output: &Output, id: &str, body: &pyjson::Value,
               _cancel: &Arc<AtomicBool>, _started: Instant) -> Result<Value, Failure> {
            let prompt = body.as_str().unwrap();
            if prompt == "device-fault" {
                return Err(engine_failed("an illegal memory access was encountered", concat!(file!(), ":", line!(), " device fault")));
            }
            if prompt == "recovered-wait" {
                return Err(session_lost("The GPU wait exceeded its limit. The GPU state was reset; you can retry with the next request."));
            }
            if prompt == "session-lost" {
                return Err(engine_failed(format!("row table read failed: os error 1453; {}", straydog_engine::rows::ROW_READ_REFUSED), "test"));
            }
            if prompt == "not-held" {
                return Err(not_held(&[[0xab; 32], [1; 32]]));
            }
            if prompt == "gpu-info-error" {
                return Ok(json!({"id": id, "event": "done", "gpu": gpu_info_or_null(Err("injected info error".into()), "test")}));
            }
            let tokens = text.encode(prompt).map_err(Failure::from)?;
            Ok(json!({"id": id, "event": "done", "tokens": tokens}))
        }

        fn reset(&mut self) -> Result<(), String> {
            self.resets += 1;
            if self.reset_fails { Err("device reset failed".into()) } else { Ok(()) }
        }
    }

    fn tokenizer() -> Arc<Text> {
        // Unknown text fails because the declared unknown token is absent. Known text
        // still encodes, so this exercises a failure and then real successful encoding.
        Arc::new(Text::new(br#"{"version":"1.0","model":{"type":"WordLevel","vocab":{"ok":0},"unk_token":"[UNK]"}}"#).unwrap())
    }

    fn request(engine: &Mutex<TokenizerOnly>, text: &Arc<Text>, prompt: &str, id: &str) -> Value {
        let sink = Arc::new(Mutex::new(Vec::new()));
        let output = Output::for_test_sink(sink);
        let res = generate(engine, text, &output, id, &pyjson::Value::Str(prompt.into()), &Arc::new(AtomicBool::new(false)));
        output.finish();
        res
    }

    #[test]
    fn rejected_tokenizer_failure_preserves_state_without_reset_and_next_succeeds() {
        let engine = Mutex::new(TokenizerOnly { resets: 0, reset_fails: true });
        let text = tokenizer();
        let failed = request(&engine, &text, "unknown", "first");
        assert_eq!(failed["event"], "error");
        assert_eq!(failed["fatal"], false);
        assert!(failed["message"].as_str().unwrap().starts_with("Straydog tokenizer:"));
        // Rejected errors never touch session/engine state and must not invoke reset().
        assert_eq!(engine.lock().unwrap().resets, 0);
        let next = request(&engine, &text, "ok", "second");
        assert_eq!(next["event"], "done");
        assert_eq!(next["id"], "second");
        assert_eq!(next["tokens"], json!([0]));
    }

    #[test]
    fn session_lost_resets_and_next_request_succeeds() {
        let engine = Mutex::new(TokenizerOnly { resets: 0, reset_fails: false });
        let text = tokenizer();
        let failed = request(&engine, &text, "session-lost", "first");
        assert_eq!(failed["event"], "error");
        assert_eq!(failed["fatal"], false);
        assert_eq!(engine.lock().unwrap().resets, 1);
        let next = request(&engine, &text, "ok", "second");
        assert_eq!(next["event"], "done");
        assert_eq!(next["id"], "second");
        assert_eq!(next["tokens"], json!([0]));
    }

    /// A request that names images by digest the worker does not keep ran nothing: the client is told which kind of error it is, to send
    /// their bytes, and the conversation it goes on is not reset under it.
    #[test]
    fn images_not_held_are_said_so_and_reset_nothing() {
        let engine = Mutex::new(TokenizerOnly { resets: 0, reset_fails: true });
        let failed = request(&engine, &tokenizer(), "not-held", "named");
        assert_eq!((&failed["event"], &failed["fatal"], &failed["kind"]), (&json!("error"), &json!(false), &json!(straydog_api::IMAGE_NOT_HELD)));
        let message = failed["message"].as_str().unwrap();
        assert!(message.contains(&format!("2 of the images named by digest (sha256:{} and others)", "ab".repeat(32))), "{message}");
        assert_eq!(engine.lock().unwrap().resets, 0);
        // (no other failure has a kind)
        assert!(request(&engine, &tokenizer(), "unknown", "other").get("kind").is_none());
    }

    #[test]
    fn reset_failure_makes_a_session_lost_error_fatal() {
        let engine = Mutex::new(TokenizerOnly { resets: 0, reset_fails: true });
        assert_eq!(request(&engine, &tokenizer(), "session-lost", "reset-fails")["fatal"], true);
        assert_eq!(engine.lock().unwrap().resets, 1);
    }

    #[test]
    fn reset_failure_replaces_a_recovered_waits_retry_message() {
        let engine = Mutex::new(TokenizerOnly { resets: 0, reset_fails: true });
        let failed = request(&engine, &tokenizer(), "recovered-wait", "reset-fails");
        assert_eq!(failed["fatal"], true);
        let message = failed["message"].as_str().unwrap();
        assert!(message.contains("device reset failed") && message.contains("Restart it before retrying"));
        assert!(!message.contains("next request"));
        assert_eq!(engine.lock().unwrap().resets, 1);
    }

    #[test]
    fn device_failure_stays_fatal_after_a_successful_host_reset() {
        let engine = Mutex::new(TokenizerOnly { resets: 0, reset_fails: false });
        let failed = request(&engine, &tokenizer(), "device-fault", "device-fails");
        assert_eq!(failed["fatal"], true);
        assert!(failed["message"].as_str().unwrap().contains("device fault: an illegal memory access"));
        assert_eq!(engine.lock().unwrap().resets, 1);
    }

    #[test]
    fn a_void_pass_is_not_fatal_but_other_engine_failures_are() {
        let void = straydog_engine::arch::deepseek41::engine::VOID_PASS;
        let failed = engine_failed(void, "site");
        assert!(!failed.fatal);
        assert_eq!(failed.class, ErrorClass::SessionLost);
        assert_eq!(failed.message, format!("site: {void}"));
        let fatal_fault = engine_failed("an illegal memory access was encountered", "site");
        assert!(fatal_fault.fatal && fatal_fault.class == ErrorClass::EngineLost);
        // (a K/V that found no memory to grow into, and a copy of the conversation that found none: the devices are sound)
        for known in [
            format!("Muse-Glimmer two-GPU {}", straydog_engine::arch::served::PART_LINK_VOID_SUFFIX),
            format!("NemoChonk two-GPU {}", straydog_engine::arch::served::PART_LINK_VOID_SUFFIX),
            format!("site: {}", straydog_engine::model::KV_NO_MEMORY),
            format!("site: {}", straydog_engine::model::KV_NO_VRAM),
            format!("GPU 0 could not reduce its budget; {}", straydog_engine::model::VRAM_NO_MEMORY),
            format!("site: {}", straydog_engine::gpu::HOST_NO_MEMORY),
            format!("site: {}", straydog_engine::gpu::HYBRID_WAIT_RECOVERED),
            format!("row table read failed: os error 1453; {}", straydog_engine::rows::ROW_READ_REFUSED),
            format!("no memory for its positions {}", straydog_engine::model::IMAGE_REFUSED),
            "Straydog prompt plus output exceeds the allocated context".to_string(),
        ] {
            let f = engine_failed(known.clone(), "site");
            assert!(!f.fatal && f.class == ErrorClass::SessionLost, "{known}: {:?}", f.class);
        }
        // Unclassified errors default to EngineLost (fatal).
        let bare = engine_failed("row table read failed: os error 1453", "site");
        assert!(bare.fatal && bare.class == ErrorClass::EngineLost);
    }

    /// A max_tokens past the context gets the room left; one that fits, or a prompt that does not fit, is as asked.
    #[test]
    fn a_max_tokens_past_the_context_gets_the_room_left() {
        assert_eq!(super::fitted_max_new(215_346, 65_536, 262_144), 46_798);
        assert_eq!(super::fitted_max_new(1_000, 500, 262_144), 500);
        assert_eq!(super::fitted_max_new(262_144, 100, 262_144), 100, "a prompt that fills the context is refused as before");
        assert_eq!(super::fitted_max_new(37, 300_000, 262_144), 262_107);
    }

    #[test]
    fn gpu_info_failure_preserves_done_and_the_next_request() {
        let engine = Mutex::new(TokenizerOnly { resets: 0, reset_fails: false });
        let text = tokenizer();
        let done = request(&engine, &text, "gpu-info-error", "no-info");
        assert_eq!(done["event"], "done");
        assert!(done.get("gpu").unwrap().is_null());
        assert_eq!(request(&engine, &text, "ok", "next")["event"], "done");
        assert_eq!(engine.lock().unwrap().resets, 0);
        let info = json!({"free_bytes": 0});
        assert_eq!(gpu_info_or_null(Ok(info.clone()), "test"), info);
    }

    /// Regression test (P0-2): when the dedicated model thread panics, `ModelThreadGuard` immediately
    /// emits `fatal: true` (`EngineLost`) for all active jobs, and any subsequent `chat` on a dead
    /// sink also returns `fatal: true` and terminates `serve_sink` with `Err`.
    #[test]
    fn model_thread_panic_emits_fatal_error_and_exits_reader() {
        let sink_buf = Arc::new(Mutex::new(Vec::new()));
        let output = Output::for_test_sink(Arc::clone(&sink_buf));
        let tracker = JobTracker::new();
        let _flag = tracker.register("active-job");

        let panic_tracker = Arc::clone(&tracker);
        let panic_output = output.clone();
        let handle = std::thread::spawn(move || {
            let _guard = ModelThreadGuard::new(panic_tracker, panic_output);
            panic!("simulated model thread panic");
        });
        assert!(handle.join().is_err());

        // Subsequent chat into a disconnected channel must emit fatal: true and exit with Err.
        struct DeadSink;
        impl WorkerSink for DeadSink {
            fn chat(&self, _: String, _: pyjson::Value, _: Arc<AtomicBool>, _: Instant) -> Result<(), String> {
                Err("the Straydog model thread has stopped".into())
            }
            fn warm_state(&self, _: String) -> Result<(), String> { Err("stopped".into()) }
            fn warm(&self, _: Value) -> Result<(), String> { Err("stopped".into()) }
            fn prefix_state(&self, _: String, _: Option<String>) -> Result<(), String> { Err("stopped".into()) }
            fn conversation_state(&self, _: String, _: u64) -> Result<(), String> { Err("stopped".into()) }
            fn prefix(&self, _: Vec<u8>, _: f64, _: Instant) -> Result<(), String> { Err("stopped".into()) }
            fn conversation_chunk(&self, _: Option<String>, _: Instant) {}
            fn conversation_ready(&self, _: Option<String>, _: Result<(Vec<u8>, f64), String>) {}
        }
        let input = b"{\"id\":\"after-panic\",\"command\":\"chat\",\"body\":{\"messages\":[]}}\n";
        let res = serve_sink_reader(
            DeadSink,
            tokenizer(),
            output.clone(),
            Arc::clone(&tracker),
            std::io::Cursor::new(&input[..]),
        );
        assert!(res.is_err(), "serve_sink must return Err when model thread is dead");
        output.finish();

        let text_out = String::from_utf8(sink_buf.lock().unwrap().clone()).unwrap();
        let events: Vec<Value> = text_out
            .lines()
            .map(|l| serde_json::from_str(l).unwrap())
            .collect();
        assert!(
            events.iter().any(|e| e["id"] == "active-job" && e["event"] == "error" && e["fatal"] == true),
            "active job must receive fatal: true on model panic: {events:?}"
        );
        assert!(
            events.iter().any(|e| e["id"] == "after-panic" && e["event"] == "error" && e["fatal"] == true),
            "subsequent chat must receive fatal: true when model thread is dead: {events:?}"
        );
        assert_eq!(tracker.active_count(), 0);
    }

    #[test]
    fn estimate_prompt_tokens_scales_with_messages_and_tools() {
        let small = pyjson::parse(r#"{"messages":[{"role":"user","content":"hi"}]}"#).unwrap();
        let large_text = "x".repeat(9000);
        let large = pyjson::parse(&format!(
            r#"{{"messages":[{{"role":"user","content":"{large_text}"}}],"tools":[{{"name":"t","desc":"{large_text}"}}]}}"#
        ))
        .unwrap();
        let est_small = super::estimate_prompt_tokens(&small);
        let est_large = super::estimate_prompt_tokens(&large);
        assert!(est_small >= 64 && est_small < 200, "small={est_small}");
        assert!(est_large >= 6000, "large={est_large}");
    }

    #[test]
    fn job_tracker_cancel_and_finish_is_idempotent_and_returns_to_zero() {
        let tracker = JobTracker::new();
        let flag = tracker.register("req-cancel");
        assert_eq!(tracker.active_count(), 1);
        tracker.cancel("req-cancel");
        assert!(flag.load(Ordering::SeqCst));
        tracker.finish("req-cancel");
        assert_eq!(tracker.active_count(), 0);
        // Double finish must not underflow.
        tracker.finish("req-cancel");
        assert_eq!(tracker.active_count(), 0);
    }

    #[test]
    fn should_yield_decode_pass_guards_non_e2_fairness_and_waiting_kept() {
        // !supports_e2 never yields regardless of siblings or waiters.
        assert!(!super::should_yield_decode_pass(false, true, 1, 2, true, 5, 1, 0, 0));

        // H1 regression: non-E2 task (e.g. image decode) alongside only ONE E2-eligible sibling
        // cannot form an E2 batch by yielding, so it must keep its full adaptive quantum.
        assert!(!super::should_yield_decode_pass(true, false, 0, 1, true, 2, 2, 0, 0));
        // Non-E2 task alongside TWO E2-eligible siblings yields so the pair can batch in E2.
        assert!(super::should_yield_decode_pass(true, false, 0, 2, true, 3, 3, 0, 0));
        // E2-eligible task alongside ONE E2-eligible sibling yields so they batch together.
        assert!(super::should_yield_decode_pass(true, true, 0, 1, true, 2, 2, 0, 0));
        // Any task yields when a sibling is in Prefill so prefill completes and joins E2 promptly.
        assert!(super::should_yield_decode_pass(true, true, 1, 0, false, 2, 2, 0, 0));

        // M1 regression: in-flight `waiting_kept` transfers must not trigger continuous 1-pass yield.
        assert!(!super::should_yield_decode_pass(true, true, 0, 0, true, 2, 1, 0, 1));
        assert!(!super::should_yield_decode_pass(true, true, 0, 0, true, 3, 1, 1, 1));
        // A newly arrived waiter beyond `active + deferred + waiting_kept` triggers yield iff a seat is free.
        assert!(super::should_yield_decode_pass(true, true, 0, 0, true, 4, 1, 1, 1));
        assert!(!super::should_yield_decode_pass(true, true, 0, 0, false, 4, 1, 1, 1));
    }

    #[test]
    fn high2_ram_low_admits_solo_first_and_bounded_bypass_stops_at_8() {
        use super::{decide_queue_candidate_action, queue_bypass_window, QueueCandidateAction, MAX_BYPASS_SKIPS};

        // Round-5 HIGH-2 regression: under `ram_low` (`pressure == "ram"`, `effective_parallel == 1`),
        // when `active_tasks.is_empty()` (`active_len == 0`), the 1st request MUST be admitted solo!
        assert_eq!(decide_queue_candidate_action(0, "ram", 1), QueueCandidateAction::TryAdmit);
        // Once 1 request is active under `ram_low`, the 2nd request stops the scan cleanly.
        assert_eq!(decide_queue_candidate_action(1, "ram", 1), QueueCandidateAction::StopScan);
        assert_eq!(decide_queue_candidate_action(2, "ram", 1), QueueCandidateAction::StopScan);

        // Under non-RAM pressure (e.g. "vram" when head has `max_tokens: null`), head is skipped
        // so smaller queued candidates behind it can be evaluated without blocking the queue.
        assert_eq!(decide_queue_candidate_action(1, "vram", 1), QueueCandidateAction::SkipCandidate);
        assert_eq!(decide_queue_candidate_action(1, "none", 8), QueueCandidateAction::TryAdmit);

        // Bounded bypass anti-starvation barrier: up to MAX_BYPASS_SKIPS (8) skips allowed, then
        // window collapses to 1 (strict head-only) so the head request is never starved.
        assert_eq!(MAX_BYPASS_SKIPS, 8);
        assert_eq!(queue_bypass_window(0, 0), 0);
        assert_eq!(queue_bypass_window(12, 0), 9);
        assert_eq!(queue_bypass_window(12, 7), 9);
        assert_eq!(queue_bypass_window(12, 8), 1);
        assert_eq!(queue_bypass_window(12, 99), 1);

        // Slab-defer regression (Phase D HIGH-1):
        // 1. While still overcommitted (`current_needed_slab > 0`) and RAM below `floor + slab`, skip without re-tokenizing.
        let floor = straydog_engine::paged_kv::HOST_PARK_FREE_FLOOR_BYTES;
        let slab = 512 << 20;
        assert!(super::should_skip_deferred_slab(slab, slab, floor + (128 << 20)));
        // 2. Once active tasks finish (`current_needed_slab == 0`), candidate MUST admit immediately even though RAM stayed low!
        assert!(!super::should_skip_deferred_slab(slab, 0, floor + (128 << 20)));
        // 3. When RAM rises above `floor + slab`, candidate also stops skipping.
        assert!(!super::should_skip_deferred_slab(slab, slab, floor + slab));
    }
}
