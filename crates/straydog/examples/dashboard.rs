//! The dashboard and the API over a simulated engine, for working on the page without a GPU
//! or a model: `cargo run -p straydog --features hip --example dashboard [-- PORT]`, then
//! open http://127.0.0.1:18090/dashboard. The worker is this program again; it speaks the
//! worker protocol with made-up text and timings (no inference happens). It plays Qwen3.8 with
//! its MTP drafter, partially resident (the CPU computes the experts VRAM lacks); with
//! `DASHBOARD_MODEL=deepseek` it plays DeepSeek-V4.1 (DSpark and prompt lookup, experts in VRAM, in
//! host memory and on the drive), with `DASHBOARD_MODEL=muse` Muse-Glimmer (no experts).

use std::io::{BufRead, Write};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use serde_json::{json, Value};
use straydog::config::{Effort, Gemm, Settings, SplitMode, Vram};
use straydog::dashboard::{self, Dashboard};
use straydog::monitor::{LogBuffer, LogSink};
use straydog::runtime::Runtime;
use tracing_subscriber::fmt;
use tracing_subscriber::prelude::*;

const GIB: u64 = 1 << 30;

/// Whether to play this model rather than Qwen3.8: asked for by the variable, and told to the
/// worker (which the server starts with an environment of its own) as its argument.
fn plays(name: &str) -> bool {
    std::env::var("DASHBOARD_MODEL").is_ok_and(|model| model == name) || std::env::args().skip(2).any(|arg| arg == name)
}

fn deepseek() -> bool {
    plays("deepseek")
}

fn muse() -> bool {
    plays("muse")
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.first().map(String::as_str) == Some("simulate-worker") {
        simulate();
        return;
    }
    let port: u16 = args.first().and_then(|port| port.parse().ok()).unwrap_or(18090);
    let logs = Arc::new(LogBuffer::default());
    let sink = logs.clone();
    tracing_subscriber::registry()
        .with(tracing_subscriber::EnvFilter::new("info"))
        .with(fmt::layer().with_target(false).with_writer(std::io::stderr))
        .with(fmt::layer().with_target(false).with_ansi(false).with_writer(move || LogSink(sink.clone())))
        .init();
    let (model, quant, model_draft, draft_max) = if deepseek() {
        (straydog_engine::bundle::DEEPSEEK, "IQ2_XXS", None, 0)
    } else if muse() {
        (straydog_engine::bundle::MUSE_GLIMMER, "UD-Q4_K_XL", None, 0)
    } else {
        (straydog_engine::bundle::MODEL, "IQ3_S", Some(PathBuf::from("/simulated/Qwen3.8-Flash-Next-MTP")), 3)
    };
    let settings = Settings {
        model: PathBuf::from("/simulated").join(quant),
        bundle: straydog_engine::bundle::Id::find(Some(model), None, quant).unwrap(),
        engram: None,
        expert_floor: None,
        expert_keep: None,
        model_draft,
        model_vision: None,
        lora: Vec::new(),
        draft_max,
        no_drafts: false,
        ctx_size: 262_144,
        batch_size: Some(4096),
        batch_derived: true,
        gpu: vec![0, 1],
        split_mode: SplitMode::Experts,
        vram: Vram::Gib(vec![30.0]),
        state_ram: 0.0,
        row_cache: None,
        gemm: Gemm::Fp16,
        gemm_min_batch: 2,
        host: "127.0.0.1".into(),
        port,
        api_key: None,
        api_key_file: None,
        alias: format!("simulated-{quant}"),
        temp: None,
        top_k: None,
        top_p: None,
        min_p: None,
        presence_penalty: None,
        seed: None,
        reasoning_effort: Effort::High,
        startup_timeout: 60.0,
        log_file: None,
        verbose: false,
        data_dir: PathBuf::from("/nonexistent/.straydog"),
        expert_ram: None,
        prefix_cache: false,
        keep_conversation: false,
        stop_on_stdin: false,
        parallel: straydog_engine::arch::served::ParallelMode::Auto,
    };
    let mut worker_args = vec!["simulate-worker".into()];
    worker_args.extend(["deepseek", "muse"].into_iter().filter(|name| plays(name)).map(Into::into));
    let command = (std::env::current_exe().unwrap(), worker_args);
    tokio::runtime::Runtime::new().unwrap().block_on(async move {
        let engine = Arc::new(Runtime::start(&settings, command));
        let api = straydog_api::ApiConfig {
            model_id: settings.alias.clone(),
            context: u64::from(settings.ctx_size),
            quantization: settings.bundle.quant.to_string(),
            api_key: None,
            sampling: straydog_api::SamplingDefaults::default(),
            seed: None,
            reasoning_effort: straydog_api::ReasoningEffort::High,
            created: 0,
            markup: straydog_api::Markup::Qwen,
        };
        let monitor = Arc::new(Dashboard::new(engine.clone(), logs, &settings));
        let router = straydog_api::router(engine.clone(), api).merge(dashboard::router(monitor));
        let listener = tokio::net::TcpListener::bind(("127.0.0.1", port)).await.unwrap();
        tracing::info!("Simulated Straydog: http://127.0.0.1:{port}/dashboard");
        axum::serve(listener, router).await.unwrap();
    });
}

/// The simulated worker: JSON lines in, JSON lines out.
fn simulate() {
    let output = Arc::new(Mutex::new(std::io::stdout()));
    let send = {
        let output = output.clone();
        move |value: Value| {
            let mut output = output.lock().unwrap();
            writeln!(output, "{value}").unwrap();
            output.flush().unwrap();
        }
    };
    for (stage, total, steps) in [("authenticate", 83_600_000_000u64, 12), ("drafter", 889_021_728, 3), ("prepare", 0, 1)] {
        for step in 0..=steps {
            send(json!({"event": "loading", "stage": stage, "done": total * step / steps, "total": total}));
            std::thread::sleep(Duration::from_millis(250));
        }
    }
    let gpu = gpu_info();
    if deepseek() {
        send(json!({
            "event": "ready", "protocol": 1, "engine": "Straydog", "model": "DeepSeek-V4.1-Flash-1017", "provider": "ISTA-DASLab", "quantization": "IQ2_XXS",
            "context": 262_144, "state_bytes": 3 * GIB, "speculative_drafts": 0,
            "speculation": [{"kind": "dspark", "resident": [87, 50, 29]}, {"kind": "lookup"}],
            "placement": {"expert_slots": [2916, 2916], "layers": [[0, 40]], "devices": [[0, 1]], "host_expert_bytes": 100 * GIB,
                          "prefill_batch_size": 4096, "dspark": {"engine": 0, "resident": [87, 50, 29]}},
            "gpu": gpu, "overview": overview(0),
        }));
    } else if muse() {
        send(json!({
            "event": "ready", "protocol": 1, "engine": "Straydog", "model": "Muse-Glimmer-1.5-30B", "provider": "Unsloth", "quantization": "UD-Q4_K_XL",
            "context": 131_072, "state_bytes": 2 * GIB, "speculative_drafts": 11, "vision": true,
            "speculation": [{"kind": "dflash2", "drafts": 11}],
            "placement": {"host_kv": true, "kv_q8": true, "host_ffn_layers": 10, "prefill_batch_size": 1024},
            "gpu": gpu, "overview": overview(0),
        }));
    } else {
        send(json!({
            "event": "ready", "protocol": 1, "engine": "Straydog", "model": "Qwen3.8-Flash-Next", "provider": "ISTA-DASLab", "quantization": "IQ3_S",
            "context": 262_144, "state_bytes": 7 * GIB, "speculative_drafts": 3,
            "speculation": [{"kind": "mtp", "drafts": 3}],
            "placement": {"resident": false, "partial": true, "host_kv": true, "prefill_batch_size": 4096},
            "gpu": gpu, "overview": overview(0),
        }));
    }
    let cancel = Arc::new(AtomicBool::new(false));
    let mut generation: Option<std::thread::JoinHandle<()>> = None;
    for line in std::io::stdin().lock().lines() {
        let Ok(line) = line else { break };
        let Ok(frame) = serde_json::from_str::<Value>(&line) else { continue };
        match frame["command"].as_str() {
            Some("chat") => {
                if let Some(previous) = generation.take() {
                    previous.join().unwrap();
                }
                cancel.store(false, Ordering::SeqCst);
                let (send, cancel) = (send.clone(), cancel.clone());
                generation = Some(std::thread::spawn(move || answer(&frame, &send, &cancel)));
            }
            Some("cancel") => cancel.store(true, Ordering::SeqCst),
            Some("warm_state") => send(json!({"id": frame["id"], "event": "warm_state", "state": null, "overview": overview(ANSWERED.load(Ordering::SeqCst))})),
            Some("shutdown") => break,
            _ => {}
        }
    }
    if let Some(generation) = generation {
        generation.join().unwrap();
    }
}

/// The host's AMD GPUs, so that the simulated devices meet real sensors on the dashboard.
fn pci_addresses() -> Vec<String> {
    let mut addresses: Vec<String> = std::fs::read_dir("/sys/class/drm").into_iter().flatten().flatten()
        .filter(|card| card.file_name().to_string_lossy().starts_with("card") && !card.file_name().to_string_lossy().contains('-'))
        .filter_map(|card| std::fs::canonicalize(card.path().join("device")).ok())
        .filter(|device| std::fs::read_to_string(device.join("vendor")).is_ok_and(|vendor| vendor.trim() == "0x1002"))
        .filter_map(|device| Some(device.file_name()?.to_string_lossy().to_lowercase()))
        .collect();
    addresses.sort();
    addresses
}

fn gpu_info() -> Value {
    let addresses = pci_addresses();
    let device = |ordinal: u64| json!({"name": "Simulated GPU", "device": ordinal,
                                       "pci": addresses.get(ordinal as usize).cloned().unwrap_or_else(|| format!("0000:{:02x}:00.0", ordinal + 1)),
                                       "free_bytes": 3 * GIB, "total_bytes": 32 * GIB, "allocated_bytes": 28 * GIB, "budget_bytes": 30 * GIB});
    json!({"name": "Simulated GPU + Simulated GPU", "device": 0, "free_bytes": 6 * GIB, "total_bytes": 64 * GIB,
           "allocated_bytes": 56 * GIB, "budget_bytes": 60 * GIB, "devices": [device(0), device(1)]})
}

/// The requests answered so far.
static ANSWERED: AtomicU64 = AtomicU64::new(0);

/// A repeatable number below `range` for these places.
fn made_up(layer: usize, expert: usize, range: u64) -> u64 {
    let seed = (layer as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ (expert as u64 + 1).wrapping_mul(0xC2B2_AE3D_27D4_EB4F);
    (seed ^ (seed >> 29)).wrapping_mul(0xBF58_476D_1CE4_E5B9) % range
}

/// What the played model's memory holds and where its experts are after so many requests; before the first, how it is built too.
fn overview(requests: u64) -> Value {
    let (layers, experts) = if deepseek() { (40, 384) } else if muse() { (52, 0) } else { (48, 256) };
    let part = |mib: u64| mib << 20;
    let mut shown = if deepseek() {
        let parts = json!({"weights": part(6200), "experts": part(16_900), "drafter": part(1700), "kv": part(1500), "work": part(2300)});
        json!({"memory": {"devices": [{"used": part(28_600), "budget": 30 * GIB, "parts": parts}, {"used": part(28_600), "budget": 30 * GIB, "parts": parts}],
                          "host": {"experts": part(98_000), "kv": part(1100)}}})
    } else if muse() {
        let parts = json!({"weights": part(11_700), "drafter": part(1790), "kv": part(120), "work": part(980)});
        json!({"memory": {"devices": [{"used": part(14_590), "budget": 15 * GIB, "parts": parts}], "host": {"weights": part(2140), "kv": part(1870)}}})
    } else {
        let parts = json!({"weights": part(3900), "experts": part(20_100), "drafter": part(870), "kv": part(410), "work": part(2100)});
        json!({"memory": {"devices": [{"used": part(27_380), "budget": 30 * GIB, "parts": parts}, {"used": part(27_380), "budget": 30 * GIB, "parts": parts}],
                          "host": {"experts": part(73_000), "kv": part(7100)}}})
    };
    if experts > 0 {
        // (a few experts of a layer take most of its uses)
        let uses = |layer: usize| (0..experts).map(|expert| (requests + 1) * 40_000 / (made_up(layer, expert, experts as u64 * 4) + 12)).collect::<Vec<_>>();
        let place = |uses: u64| match uses / (requests + 1) {
            140.. => 'v',
            34.. => 'h',
            _ if deepseek() => 'd',
            _ => 'h',
        };
        let all: Vec<Vec<u64>> = (0..layers).map(uses).collect();
        let places: Vec<String> = all.iter().map(|uses| uses.iter().map(|&uses| place(uses)).collect()).collect();
        let served: Vec<Option<u64>> = all.iter()
            .map(|uses| (!deepseek()).then(|| uses.iter().filter(|&&uses| place(uses) == 'v').sum::<u64>() * 9 / 10)).collect();
        shown["experts"] = json!({"layer": (0..layers).collect::<Vec<_>>(), "places": places, "uses": all, "served": served});
    }
    if requests == 0 {
        let each = |bytes: u64| vec![bytes; layers];
        shown["structure"] = json!({
            "architecture": "simulated", "layers": layers, "width": 2048, "heads": 32, "kv_heads": 4, "ffn": 8192, "window": if muse() { json!(2048) } else { Value::Null },
            "experts": (experts > 0).then_some(experts), "experts_used": (experts > 0).then_some(8), "vocabulary": 151_936, "context": 1_048_576,
            "tensors": 1200, "bytes": 84_500_000_000u64, "types": [["Q3_K", 61_000_000_000u64], ["Q4_K", 19_000_000_000u64], ["Q8_0", 4_300_000_000u64], ["F32", 200_000_000]],
            "layer": (0..layers).collect::<Vec<_>>(), "attention_bytes": each(part(31)), "ffn_bytes": each(if muse() { part(214) } else { part(3) }),
            "expert_bytes": each(if experts > 0 { part(1540) } else { 0 }),
        });
        if muse() {
            let full = |layer: usize| layer % 4 == 3;
            shown["layers"] = json!({"kv_bytes": (0..layers).map(|layer| part(if full(layer) { 144 } else { 3 })).collect::<Vec<_>>(),
                                     "kv_host": (0..layers).map(full).collect::<Vec<_>>(), "ffn_host": (0..layers).map(|layer| layer >= 42).collect::<Vec<_>>()});
        }
    }
    shown
}

const REASONING: &str = "The user asked something; this simulated engine thinks out loud for a moment, \
                         weighing nothing in particular, before it answers.";
const ANSWER: &str = "This answer comes from the simulated engine of the dashboard example. No model ran: the \
                      text, the token counts and the timings are made up so that the page can be developed \
                      without a GPU.\n\n```rust\nfn main() {\n    println!(\"Straydog\");\n}\n```\n\nEach word \
                      arrives as one token at a steady pace, with a short pause for prefill first.";

fn answer(frame: &Value, send: &(impl Fn(Value) + ?Sized), cancel: &AtomicBool) {
    let id = frame["id"].clone();
    let body = &frame["body"];
    let started = Instant::now();
    let prompt = body["messages"].to_string().len() as u64 / 4 + 16;
    // The first turn is computed in full; later turns reuse the conversation so far.
    let cached = if body["messages"].as_array().is_some_and(|messages| messages.len() > 1) { prompt * 4 / 5 } else { 0 };
    let fresh = prompt - cached;
    for step in 1..=4 {
        send(json!({"id": id, "event": "progress", "done": cached + fresh * step / 4, "total": prompt, "cached": cached}));
        std::thread::sleep(Duration::from_millis(fresh / 8 + 20));
    }
    let prefill_seconds = started.elapsed().as_secs_f64();
    let ttft = started.elapsed().as_secs_f64();
    let thinking = body["thinking"] == true;
    let text = if thinking { format!("{REASONING}\n</think>\n\n{ANSWER}") } else { ANSWER.to_string() };
    // A long request gets the answer again until its limit (at most 400 tokens).
    let limit = body["max_tokens"].as_u64().unwrap_or(u64::MAX);
    let repeats = if limit == u64::MAX { 1 } else { (limit.min(400) / 60).max(1) as usize };
    let text = vec![text; repeats].join("\n\n");
    let decode_started = Instant::now();
    let mut tokens = 0u64;
    let mut finish = "stop";
    for piece in text.split_inclusive(' ') {
        if cancel.load(Ordering::SeqCst) {
            finish = "cancelled";
            break;
        }
        if tokens == limit {
            finish = "length";
            break;
        }
        tokens += 1;
        send(json!({"id": id, "event": "delta", "content": piece, "tokens": tokens}));
        std::thread::sleep(Duration::from_millis(9 + tokens % 5));
    }
    let decode_seconds = decode_started.elapsed().as_secs_f64();
    let drafted = tokens * 3 / 4;
    let requests = ANSWERED.fetch_add(1, Ordering::SeqCst) + 1;
    let varied = |least: f64, most: f64| least + (most - least) * made_up(requests as usize, least as usize, 1000) as f64 / 1000.0;
    let mut timings = json!({"cached_tokens": cached, "resumed_from": if cached > 0 { "live" } else { "none" },
                             "prefill_tokens": fresh, "prefill_seconds": prefill_seconds,
                             "prefill_tokens_per_second": fresh as f64 / prefill_seconds, "ttft_seconds": ttft,
                             "decode_seconds": decode_seconds, "decode_tokens_per_second": tokens as f64 / decode_seconds,
                             "generated_tokens": tokens, "request_seconds": started.elapsed().as_secs_f64()});
    if deepseek() {
        // (DSpark's drafts are most of them, prompt lookup's the rest)
        let dspark = drafted * 2 / 3;
        timings["draft_tokens"] = drafted.into();
        timings["accepted_drafts"] = (dspark * 3 / 4 + (drafted - dspark) * 19 / 20).into();
        timings["engine_draft_tokens"] = dspark.into();
        timings["accepted_engine_drafts"] = (dspark * 3 / 4).into();
        timings["decode_passes"] = (tokens / 3).max(1).into();
        timings["experts_per_token"] = json!({"vram": varied(220.0, 240.0), "host": varied(18.0, 30.0), "drive": varied(1.0, 3.0), "cpu": 0.0});
        timings["prefill_experts"] = json!({"vram": 9120, "host": 4180 * requests, "drive": 315 * requests});
    } else if muse() {
        timings["draft_tokens"] = (drafted * 2).into();
        timings["accepted_drafts"] = drafted.into();
        timings["engine_draft_tokens"] = (drafted * 2).into();
        timings["accepted_engine_drafts"] = drafted.into();
        timings["engine_drafter"] = "DFlash2".into();
        timings["decode_passes"] = (tokens / 3).max(1).into();
    } else {
        timings["drafted_tokens"] = drafted.into();
        timings["accepted_tokens"] = (drafted * 7 / 10).into();
        timings["partial_detail"] = json!({"wait_ms": varied(4.0, 5.0), "cpu_ms": varied(3.0, 4.0), "gpu_routes": varied(290.0, 330.0),
                                           "assisted_routes": varied(18.0, 24.0), "cpu_routes": varied(40.0, 60.0), "swaps": varied(2.0, 6.0),
                                           "passes": [tokens / 4, tokens / 4]});
    }
    send(json!({
        "id": id, "event": "done", "finish_reason": finish,
        "usage": {"prompt_tokens": prompt, "completion_tokens": tokens, "total_tokens": prompt + tokens, "cached_tokens": cached},
        "gpu": gpu_info(),
        "overview": overview(requests),
        "timings": timings,
    }));
}
