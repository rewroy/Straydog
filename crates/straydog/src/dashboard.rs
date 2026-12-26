//! The browser dashboard at `/dashboard`: the engine's state and speed, the GPUs, the host,
//! the settings and the log, next to a chat. The page and its assets need no key; the data
//! behind them needs the API key once one is configured.

use std::collections::VecDeque;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime};

use axum::extract::{Query, RawQuery, State};
use axum::http::header::{CACHE_CONTROL, CONTENT_TYPE};
use axum::http::{HeaderMap, HeaderName, HeaderValue};
use axum::response::{IntoResponse, Json, Redirect, Response};
use axum::routing::get;
use axum::Router;
use serde::Deserialize;
use serde_json::{json, Value};
use tokio::sync::Notify;

use crate::config::{Effort, Gemm, Settings, SplitMode, Vram};
use crate::monitor::{Host, LogBuffer};
use crate::runtime::Runtime;

const PAGE: &str = include_str!("../dashboard/index.html");
const SCRIPT: &str = include_str!("../dashboard/app.js");
const STYLE: &str = include_str!("../dashboard/app.css");
const ICON: &str = include_str!("../dashboard/icon.svg");

/// Every asset is the server's own: no inline code, no other origin.
const POLICY: &str = "default-src 'none'; script-src 'self'; style-src 'self'; img-src 'self'; connect-src 'self'; \
                      base-uri 'none'; form-action 'none'; frame-ancestors 'none'";

/// The most log lines one read returns.
const LOG_READ: usize = 500;
/// Samples kept for the charts: two minutes, one a second.
const HISTORY: usize = 120;
/// How long sampling goes on after a dashboard last asked for the status.
const WATCHED: Duration = Duration::from_secs(15);

pub struct Dashboard {
    runtime: Arc<Runtime>,
    logs: Arc<LogBuffer>,
    monitor: Arc<Monitor>,
    api_key: Option<String>,
    server: Value,
}

/// What the sampler keeps while a dashboard is open: the latest host snapshot and the last two
/// minutes of samples. `state` pairs `viewed` and `sampler` under one lock to prevent TOCTOU races
/// when `WATCHED` expires right as a new `/dashboard/status` request arrives.
#[derive(Default)]
struct Monitor {
    host: Host,
    latest: Mutex<Value>,
    history: Mutex<VecDeque<Value>>,
    state: Mutex<MonitorState>,
    ready: Notify,
}

#[derive(Default)]
struct MonitorState {
    sampler: Option<tokio::task::JoinHandle<()>>,
    viewed: Option<Instant>,
}

impl Dashboard {
    pub fn new(runtime: Arc<Runtime>, logs: Arc<LogBuffer>, settings: &Settings) -> Dashboard {
        Dashboard { runtime, logs, monitor: Arc::default(), api_key: settings.api_key.clone(), server: describe(settings) }
    }

    /// Sample the host and the engine every second while a dashboard is open: from a status
    /// request until none came for [`WATCHED`]. Nothing is read, and nothing kept, otherwise.
    /// Between samples the sampler holds no reference to the engine.
    fn watch(&self) {
        let mut state = self.monitor.state.lock().unwrap();
        state.viewed = Some(Instant::now());
        if state.sampler.as_ref().is_some_and(|task| !task.is_finished()) {
            return;
        }
        let (monitor, runtime) = (self.monitor.clone(), Arc::downgrade(&self.runtime));
        state.sampler = Some(tokio::spawn(async move {
            let mut interval = tokio::time::interval(Duration::from_secs(1));
            interval.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
            let mut rates = Rates::new(
                runtime.upgrade().map_or(0, |rt| rt.completed_prefills().0),
            );
            loop {
                interval.tick().await;
                {
                    let mut state = monitor.state.lock().unwrap();
                    if state.viewed.is_none_or(|viewed| viewed.elapsed() > WATCHED) {
                        *monitor.latest.lock().unwrap() = Value::Null;
                        monitor.history.lock().unwrap().clear();
                        state.sampler = None;
                        return;
                    }
                }
                let reader = monitor.clone();
                let Ok(host) = tokio::task::spawn_blocking(move || reader.host.snapshot()).await else { continue };
                let Some((live, (_, completed_prefills))) = runtime.upgrade().map(|rt| (rt.live(), rt.completed_prefills())) else {
                    let mut state = monitor.state.lock().unwrap();
                    state.sampler = None;
                    return;
                };
                let (decode, prefill) = rates.update(&live, &completed_prefills);
                let sample = sample(&host, decode, prefill);
                *monitor.latest.lock().unwrap() = host;
                let mut history = monitor.history.lock().unwrap();
                if history.len() == HISTORY {
                    history.pop_front();
                }
                history.push_back(sample);
                drop(history);
                monitor.ready.notify_waiters();
            }
        }));
    }

    /// Stop sampling and wait until the sampler has ended (before the engine closes).
    pub async fn stop(&self) {
        let task = self.monitor.state.lock().unwrap().sampler.take();
        if let Some(task) = task {
            task.abort();
            let _ = task.await;
        }
    }
}

fn unix_now() -> f64 {
    SystemTime::now().duration_since(SystemTime::UNIX_EPOCH).map_or(0.0, |time| time.as_secs_f64())
}

/// Aggregate speed across all currently running generations (`live` array or legacy single object):
/// decode in tokens per second over the last second, prefill on average since each prompt began
/// (plus any sub-second prefill completed since the last sample that was not already drawn live).
#[derive(Default)]
struct Rates {
    /// Per-session `(age_seconds, tokens, at)` and `(prefill_start, base_done)`.
    sessions: std::collections::HashMap<String, ((f64, u64, Instant), Option<(Instant, u64)>)>,
    /// Bounded set of session IDs that already emitted a live prefill bar, so first-token completion
    /// never double-counts a long prefill.
    live_prefill_drawn: VecDeque<String>,
    /// Last `prefill_seq` already consumed from `completed_prefills`.
    last_prefill_seq: u64,
}

impl Rates {
    fn new(initial_prefill_seq: u64) -> Self {
        Self {
            sessions: std::collections::HashMap::new(),
            live_prefill_drawn: VecDeque::new(),
            last_prefill_seq: initial_prefill_seq,
        }
    }

    fn mark_live_prefill(&mut self, id: &str) {
        if !self.live_prefill_drawn.iter().any(|seen| seen == id) {
            if self.live_prefill_drawn.len() >= 64 {
                self.live_prefill_drawn.pop_front();
            }
            self.live_prefill_drawn.push_back(id.to_string());
        }
    }

    fn update(&mut self, live: &Value, completed_prefills: &[(u64, String, f64)]) -> (f64, f64) {
        let items: Vec<&Value> = match live {
            Value::Array(arr) => arr.iter().collect(),
            Value::Object(_) => vec![live],
            _ => Vec::new(),
        };
        let (mut total_decode, mut total_prefill) = (0.0, 0.0);
        if items.is_empty() {
            self.sessions.clear();
        } else {
            let now = Instant::now();
            let mut seen = std::collections::HashSet::with_capacity(items.len());
            for (idx, item) in items.iter().enumerate() {
                let Some(seconds) = item["seconds"].as_f64() else { continue };
                let id = item["id"].as_str().map_or_else(|| format!("#{idx}"), str::to_string);
                seen.insert(id.clone());
                let cached_opt = item["prefill_cached"].as_u64();
                let (tokens, done, cached) = (
                    item["tokens"].as_u64().unwrap_or(0),
                    item["prefill_done"].as_u64().unwrap_or(0),
                    cached_opt.unwrap_or(0),
                );
                let prev = self.sessions.get(&id).copied();
                let (prev_sample, mut prefill_start) = match prev {
                    Some((sample, ps)) if seconds >= sample.0 => (Some(sample), ps),
                    _ => (None, None),
                };
                if let Some((_, before, at)) = prev_sample {
                    if tokens > before {
                        let dt = now.duration_since(at).as_secs_f64();
                        if dt > 0.0 {
                            total_decode += (tokens - before) as f64 / dt;
                        }
                    }
                }
                if tokens == 0 {
                    let entry = prefill_start.get_or_insert((now, done.max(cached)));
                    if cached_opt.is_none() && entry.1 == 0 && done > 0 {
                        // Legacy single-slot progress omits `cached`: rebase at the first reported
                        // progress so cached prefix tokens are never counted as freshly computed.
                        *entry = (now, done);
                    } else {
                        entry.1 = entry.1.max(cached);
                    }
                    let (start, base) = *entry;
                    let elapsed = now.duration_since(start).as_secs_f64();
                    if done > base && elapsed > 0.0 {
                        total_prefill += (done - base) as f64 / elapsed;
                        self.mark_live_prefill(&id);
                    }
                }
                self.sessions.insert(id, ((seconds, tokens, now), prefill_start));
            }
            self.sessions.retain(|id, _| seen.contains(id));
        }
        for (seq, id, rate) in completed_prefills {
            if *seq <= self.last_prefill_seq {
                continue;
            }
            self.last_prefill_seq = *seq;
            if !self.live_prefill_drawn.iter().any(|seen| seen == id) && rate.is_finite() && *rate > 0.0 {
                total_prefill += *rate;
            }
        }
        (total_decode, total_prefill)
    }
}

/// One point of every chart.
fn sample(host: &Value, decode: f64, prefill: f64) -> Value {
    let total = host["memory_total"].as_f64().unwrap_or(0.0).max(1.0);
    let used = total - host["memory_available"].as_f64().unwrap_or(0.0);
    let gpus: Vec<Value> = host["gpus"].as_array().into_iter().flatten().map(|gpu| {
        let hottest = gpu["temperatures"].as_array().into_iter().flatten()
            .filter_map(|reading| reading["celsius"].as_f64())
            .fold(None, |hottest: Option<f64>, celsius| Some(hottest.map_or(celsius, |hottest| hottest.max(celsius))));
        let power = match (gpu["power_watts"].as_f64(), gpu["power_cap_watts"].as_f64()) {
            (Some(watts), Some(cap)) if cap > 0.0 => Some(100.0 * watts / cap),
            _ => None,
        };
        json!({"pci": gpu["pci"], "busy": gpu["busy_percent"], "temperature": hottest, "power": power})
    }).collect();
    json!({
        "time": unix_now(),
        "cpu": host["cpu_usage"],
        "cpu_temperature": host["cpu_temperature"],
        "memory": 100.0 * used / total,
        "server_memory": 100.0 * host["server"]["memory"].as_f64().unwrap_or(0.0) / total,
        "disk_read": host["disk_read_bytes_per_second"].as_f64().map(|rate| rate / 1_048_576.0),
        "server_read_io": host["server_read_io_bytes_per_second"].as_f64().map(|rate| rate / 1_048_576.0),
        "gpus": gpus,
        "decode": decode,
        "prefill": prefill,
    })
}

/// The settings as the dashboard shows them; never the key itself.
fn describe(settings: &Settings) -> Value {
    let started = unix_now();
    json!({
        "version": env!("CARGO_PKG_VERSION"),
        // (the build's commit: a development build repeats its release's version)
        "commit": env!("STRAYDOG_COMMIT"),
        "backend": if cfg!(feature = "cuda") { "CUDA" } else { "HIP" },
        "started": started,
        "alias": settings.alias,
        "model_name": settings.bundle.model, "provider": settings.bundle.provider, "quantization": settings.bundle.quant,
        "model": settings.model.display().to_string(),
        "model_draft": settings.model_draft.as_ref().map(|path| path.display().to_string()),
        "model_vision": settings.model_vision.as_ref().map(|path| path.display().to_string()),
        "lora": settings.lora.iter().map(|(path, strength)| json!({"path": path.display().to_string(), "strength": strength})).collect::<Vec<_>>(),
        "draft_max": settings.draft_max,
        // (whether the model has an MTP drafter to give: the Qwen3.8 bundles)
        "mtp": !settings.bundle.is_on_demand(),
        "context": settings.ctx_size,
        "batch_size": settings.batch_size,
        "parallel": settings.parallel.as_arg(),
        "engram": settings.engram,
        "expert_keep": settings.expert_keep,
        "expert_floor": settings.expert_floor,
        "prefix_cache": settings.prefix_cache,
        "keep_conversation": settings.keep_conversation,
        "devices": settings.gpu,
        "split_mode": match settings.split_mode { SplitMode::Experts => "experts", SplitMode::Layer => "layer" },
        // (null: sized from each GPU's free memory)
        "vram_gib": match &settings.vram { Vram::Auto => None, Vram::Gib(gib) => Some(gib) },
        "state_ram_gib": settings.state_ram,
        "gemm": match settings.gemm { Gemm::Fp16 => "fp16", Gemm::Fp32 => "fp32" },
        "gemm_min_batch": settings.gemm_min_batch,
        "address": format!("{}:{}", settings.host, settings.port),
        "api_key": settings.api_key.is_some(),
        "temperature": settings.temp,
        "top_k": settings.top_k,
        "top_p": settings.top_p,
        "min_p": settings.min_p,
        "presence_penalty": settings.presence_penalty,
        "seed": settings.seed,
        "reasoning_effort": match settings.reasoning_effort {
            Effort::None => "none",
            Effort::Low => "low",
            Effort::Medium => "medium",
            Effort::High => "high",
            Effort::Max => "max",
        },
        "startup_timeout": settings.startup_timeout,
    })
}

pub fn router(dashboard: Arc<Dashboard>) -> Router {
    Router::new()
        .route("/dashboard", get(|| async { asset(PAGE, "text/html; charset=utf-8") }))
        .route("/dashboard/", get(|RawQuery(raw): RawQuery| async move {
            let target = match raw {
                Some(q) if !q.is_empty() => format!("/dashboard?{q}"),
                _ => "/dashboard".to_string(),
            };
            let mut resp = Redirect::temporary(&target).into_response();
            secure(resp.headers_mut());
            resp
        }))
        .route("/dashboard/app.js", get(|| async { asset(SCRIPT, "text/javascript; charset=utf-8") }))
        .route("/dashboard/app.css", get(|| async { asset(STYLE, "text/css; charset=utf-8") }))
        .route("/dashboard/icon.svg", get(|| async { asset(ICON, "image/svg+xml") }))
        .route("/dashboard/status", get(status))
        .route("/dashboard/model", get(model))
        .route("/dashboard/logs", get(logs))
        .with_state(dashboard)
}

fn asset(body: &'static str, kind: &'static str) -> Response {
    let mut response = body.into_response();
    let headers = response.headers_mut();
    headers.insert(CONTENT_TYPE, HeaderValue::from_static(kind));
    headers.insert(CACHE_CONTROL, HeaderValue::from_static("no-cache"));
    secure(headers);
    response
}

fn secure(headers: &mut HeaderMap) {
    headers.insert(HeaderName::from_static("content-security-policy"), HeaderValue::from_static(POLICY));
    headers.insert(HeaderName::from_static("x-content-type-options"), HeaderValue::from_static("nosniff"));
    headers.insert(HeaderName::from_static("referrer-policy"), HeaderValue::from_static("no-referrer"));
}

fn data(value: Value) -> Response {
    let mut response = Json(value).into_response();
    response.headers_mut().insert(CACHE_CONTROL, HeaderValue::from_static("no-store"));
    secure(response.headers_mut());
    response
}

async fn status(State(dashboard): State<Arc<Dashboard>>, headers: HeaderMap, Query(query): Query<StatusQuery>) -> Response {
    if !straydog_api::authorized(dashboard.api_key.as_deref(), &headers) {
        return straydog_api::unauthorized();
    }
    // Enable waiter registration before starting/checking so we never miss the first sample's wakeup.
    let notified = dashboard.monitor.ready.notified();
    tokio::pin!(notified);
    notified.as_mut().enable();
    dashboard.watch();
    if dashboard.monitor.latest.lock().unwrap().is_null() {
        let _ = tokio::time::timeout(Duration::from_millis(1500), notified).await;
    }
    let host = dashboard.monitor.latest.lock().unwrap().clone();
    let samples: Vec<Value> = dashboard.monitor.history.lock().unwrap().iter()
        .filter(|sample| sample["time"].as_f64().is_some_and(|time| time > query.since))
        .cloned()
        .collect();
    data(json!({"now": unix_now(), "server": dashboard.server, "engine": dashboard.runtime.snapshot(), "host": host,
                "samples": samples}))
}

/// How the model is built and where its experts are: some hundred kilobytes for a large one, which the page asks for only where it shows
/// them, when the status says their version changed.
async fn model(State(dashboard): State<Arc<Dashboard>>, headers: HeaderMap) -> Response {
    if !straydog_api::authorized(dashboard.api_key.as_deref(), &headers) {
        return straydog_api::unauthorized();
    }
    data(dashboard.runtime.overview())
}

#[derive(Deserialize)]
struct StatusQuery {
    /// Samples after this time (Unix seconds) only.
    #[serde(default)]
    since: f64,
}

#[derive(Deserialize)]
struct LogQuery {
    #[serde(default)]
    after: u64,
}

async fn logs(State(dashboard): State<Arc<Dashboard>>, headers: HeaderMap, Query(query): Query<LogQuery>) -> Response {
    if !straydog_api::authorized(dashboard.api_key.as_deref(), &headers) {
        return straydog_api::unauthorized();
    }
    let (next, lines) = dashboard.logs.read(query.after, LOG_READ);
    data(json!({"next": next, "lines": lines}))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rates_emits_subsecond_completed_prefill_once_skips_live_drawn_and_sums_parallel() {
        let mut rates = Rates::new(0);
        // Sub-second completed prefills in the same tick are summed once (even if multiple finished).
        let (d0, p0) = rates.update(&json!([]), &[(1, "fast-a".into(), 4200.0), (2, "fast-b".into(), 3800.0)]);
        assert_eq!(d0, 0.0);
        assert_eq!(p0, 8000.0);
        // Same sequence numbers must not be emitted a second time.
        let (d1, p1) = rates.update(&json!([]), &[(1, "fast-a".into(), 4200.0), (2, "fast-b".into(), 3800.0)]);
        assert_eq!((d1, p1), (0.0, 0.0));
        // A long prefill that was already drawn live must NOT emit a duplicate bar when its first token arrives.
        let _ = rates.update(&json!([{"id": "long-1", "seconds": 0.5, "tokens": 0, "prefill_done": 1000}]), &[]);
        std::thread::sleep(Duration::from_millis(20));
        let (_, p_live) = rates.update(&json!([{"id": "long-1", "seconds": 1.0, "tokens": 0, "prefill_done": 5000}]), &[]);
        assert!(p_live > 0.0, "long prefill should draw live");
        let (_, p_dup) = rates.update(&json!([{"id": "long-1", "seconds": 1.2, "tokens": 1, "prefill_done": 5000}]), &[(3, "long-1".into(), 4500.0)]);
        assert_eq!(p_dup, 0.0, "live-drawn prefill must not draw a duplicate bar at first-token completion");
        // Live prefill sampled before first progress (`done=0`) then jumping to `cached + fresh`
        // must subtract `prefill_cached` instead of counting reused tokens as freshly computed.
        let _ = rates.update(&json!([{"id": "reuse-jump", "seconds": 0.05, "tokens": 0, "prefill_done": 0, "prefill_cached": null}]), &[]);
        std::thread::sleep(Duration::from_millis(50));
        let (_, p_reuse) = rates.update(&json!([{"id": "reuse-jump", "seconds": 0.15, "tokens": 0, "prefill_done": 82500, "prefill_cached": 82000}]), &[]);
        // 500 fresh tokens over >=50ms is <= 10,000 tok/s (whereas 82,500 would be > 1,000,000 tok/s).
        assert!(p_reuse > 0.0 && p_reuse < 25_000.0, "expected fresh-only live prefill rate, got {p_reuse}");
        // Two parallel decode streams aggregate their token deltas.
        let _ = rates.update(&json!([
            {"id": "a", "seconds": 1.0, "tokens": 10, "prefill_done": 100},
            {"id": "b", "seconds": 1.0, "tokens": 20, "prefill_done": 100}
        ]), &[]);
        std::thread::sleep(Duration::from_millis(20));
        let (d2, p2) = rates.update(&json!([
            {"id": "a", "seconds": 1.05, "tokens": 15, "prefill_done": 100},
            {"id": "b", "seconds": 1.05, "tokens": 30, "prefill_done": 100}
        ]), &[]);
        assert!(d2 > 0.0, "expected aggregated parallel decode rate, got {d2}");
        assert_eq!(p2, 0.0);
    }
}
