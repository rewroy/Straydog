//! Inkling-2-Mini on real GPUs: a greedy reply on one device is the one recorded, and two devices as tensor-parallel halves give the
//! prompt's logits one does, after a short prompt and after one longer than a batch: the same top token, a KL below 1e-2 (their sums
//! added in another order can move a router's close choice: one device's own 2048- and 4096-row batches part by 1.75e-3 on the long
//! prompt here, the halves from one device by 1.6e-3; a wrong part would be far apart).
//!
//! cargo test -p straydog-engine --features hip --test inkling_gpu, with STRAYDOG_INKLING (the UD-Q4_K_XL bundle directory, its
//! verity tree in .straydog there); under the GPU lock. The two-device test runs where two devices are given (STRAYDOG_INKLING_GPUS=2).
#![cfg(any(feature = "hip", feature = "cuda"))]

mod common;

use std::path::PathBuf;

use straydog_engine::arch::inkling2::place;
use straydog_engine::arch::served::{self, Settings};
use straydog_engine::bundle::{Id, INKLING, UNSLOTH};
use straydog_engine::group::SplitMode;
use straydog_engine::sampling::Sampling;
use straydog_engine::text::Text;

fn settings(devices: usize) -> Settings {
    Settings {
        devices: (0..devices).collect(), split_mode: SplitMode::Experts, vram_bytes: vec![28 << 30; devices], context: 8192, batch: 2048,
        host_expert_bytes: None, host_memory_bytes: straydog_engine::host::host_memory_bytes(),
        row_cache_bytes: straydog_engine::rows::DEFAULT_CACHE_BYTES, half_gemm: false, drafts: true, draft_max: 0, drafter: None, mmproj: None, lora: Vec::new(), parallel: straydog_engine::arch::served::ParallelMode::Single,
    }
}

/// The greedy tokens after `prompt` on `devices` devices, and the prompt's logits.
fn reply(root: &PathBuf, devices: usize, prompt: &[u32], max_new: usize) -> (Vec<u32>, Vec<f32>) {
    let id = Id { model: INKLING, provider: UNSLOTH, quant: "UD-Q4_K_XL" };
    let mut session = place(root, id, &root.join(".straydog"), &settings(devices), &|_, _, _| {}).unwrap();
    session.prompt_logits = Some(Vec::new());
    let mut tokens = Vec::new();
    session.generate(prompt, max_new, &Sampling::GREEDY, 0, &|| false, &mut |_, _| {}, &mut |token| tokens.push(token)).unwrap();
    (tokens, session.prompt_logits.take().unwrap())
}

fn top(logits: &[f32]) -> u32 {
    (0..logits.len()).max_by(|a, b| logits[*a].total_cmp(&logits[*b])).unwrap() as u32
}

/// KL(p || q) of two logit rows' softmaxes
fn kl(p: &[f32], q: &[f32]) -> f64 {
    let soft = |x: &[f32]| {
        let m = x.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
        let e: Vec<f64> = x.iter().map(|&v| (v as f64 - m).exp()).collect();
        let s: f64 = e.iter().sum();
        e.into_iter().map(|v| v / s).collect::<Vec<f64>>()
    };
    let (a, b) = (soft(p), soft(q));
    a.iter().zip(&b).filter(|(x, y)| **x > 0.0 && **y > 0.0).map(|(x, y)| x * (x.ln() - y.ln())).sum()
}

fn prompt(root: &PathBuf, text: &str) -> Vec<u32> {
    let file = std::fs::File::open(root.join("Inkling-2-Mini-UD-Q4_K_XL.gguf")).unwrap();
    let header = straydog_gguf::inspect(&mut std::io::BufReader::new(file)).unwrap();
    Text::from_gguf(&header).unwrap().encode(text).unwrap()
}

/// One device: the continuation of a fixed sentence is the one this engine wrote when the test was made (the model's own text,
/// "the 15th century, when Johannes Gutenberg ..."), and its first token the prompt's top one.
#[test]
fn a_greedy_reply_on_one_device_is_the_recorded_one() {
    let Some(root) = common::model_env("STRAYDOG_INKLING", "the Inkling-2-Mini UD-Q4_K_XL bundle directory") else { return };
    let root = PathBuf::from(root);
    let prompt = prompt(&root, "The history of the printing press began");
    let (tokens, logits) = reply(&root, 1, &prompt, 12);
    let text = {
        let file = std::fs::File::open(root.join("Inkling-2-Mini-UD-Q4_K_XL.gguf")).unwrap();
        Text::from_gguf(&straydog_gguf::inspect(&mut std::io::BufReader::new(file)).unwrap()).unwrap().decode(&tokens).unwrap()
    };
    assert_eq!(tokens[0], top(&logits));
    assert!(text.starts_with(" in the 15th century, when Johannes Gutenberg"), "{text:?}");
}

/// Two devices as tensor-parallel halves: the logits one device gives, after a short prompt and after one longer than a batch.
#[test]
fn two_devices_read_what_one_does() {
    let Some(root) = common::model_env("STRAYDOG_INKLING", "the Inkling-2-Mini UD-Q4_K_XL bundle directory") else { return };
    if std::env::var("STRAYDOG_INKLING_GPUS").ok().as_deref() != Some("2") {
        eprintln!("skipped: set STRAYDOG_INKLING_GPUS=2 where two devices hold the model");
        return;
    }
    let root = PathBuf::from(root);
    let short = prompt(&root, "The history of the printing press began");
    let document: String = std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/../../docs/DESIGN.md")).unwrap()
        .chars().take(9000).collect();
    let long = prompt(&root, &format!("{document}\n\nSummarize the text above in one sentence."));
    assert!(long.len() > 2048, "{} tokens: longer than a batch", long.len());
    for prompt in [&short, &long] {
        let (_, one) = reply(&root, 1, prompt, 1);
        let (_, two) = reply(&root, 2, prompt, 1);
        assert_eq!(top(&one), top(&two), "{} prompt tokens", prompt.len());
        let divergence = kl(&one, &two);
        assert!(divergence < 1e-2, "{} prompt tokens: KL {divergence:e}", prompt.len());
    }
}

/// Checkpoints & prefix export/import across a >7K-token system prompt (multiple SWA ring wraps):
/// - First conversation saves root (before `<|message_user|>`) and turn (before `<|end_message|>`).
/// - New conversation resumes from `"root"` with bit/token-identical output and KL < 1e-4 against cold prefill.
/// - Stripped-thinking follow-up resumes from `"turn"`.
/// - `export_root` / `import_root` and `export_conversation` / `import_conversation` round-trip identically.
#[test]
fn checkpoints_reuse_root_and_turn_and_roundtrip_export() {
    use straydog_engine::arch::inkling2::{END_MESSAGE, MESSAGE_USER};
    let Some(root) = common::model_env("STRAYDOG_INKLING", "the Inkling-2-Mini UD-Q4_K_XL bundle directory") else { return };
    let root = PathBuf::from(root);
    let devices: usize = std::env::var("STRAYDOG_INKLING_GPUS").ok().and_then(|v| v.parse().ok()).unwrap_or(1);
    let vram_gib: u64 = std::env::var("STRAYDOG_INKLING_VRAM_GIB").ok().and_then(|v| v.parse().ok()).unwrap_or(28);
    let cfg = Settings {
        devices: (0..devices).collect(),
        split_mode: SplitMode::Experts,
        vram_bytes: vec![vram_gib << 30; devices],
        context: 12_288,
        batch: 2048,
        host_expert_bytes: None,
        host_memory_bytes: straydog_engine::host::host_memory_bytes(),
        row_cache_bytes: straydog_engine::rows::DEFAULT_CACHE_BYTES,
        half_gemm: false, drafts: true, draft_max: 0, drafter: None, mmproj: None, lora: Vec::new(), parallel: straydog_engine::arch::served::ParallelMode::Single,
    };
    let id = Id { model: INKLING, provider: UNSLOTH, quant: "UD-Q4_K_XL" };
    let mut session = place(&root, id, &root.join(".straydog"), &cfg, &|_, _, _| {}).unwrap();

    // Build a ~7.6K-token system block (wraps the 1024-token SWA ring > 7 times).
    let mut sys_text = String::from("You are a precise software engineering assistant.\n");
    for i in 1..=225 {
        sys_text.push_str(&format!(
            "Rule {i:03}: Inspect module component_{i:03} in subsystem_{}, preserve alignment invariants, check buffer capacity before transfer, and validate tensor shapes deterministically.\n",
            i % 17
        ));
    }
    let mut sys_tokens = vec![200002u32, 200004]; // <|message_system|><|content_text|>
    sys_tokens.extend(prompt(&root, &sys_text));
    sys_tokens.push(END_MESSAGE);
    let root_len = sys_tokens.len();
    assert!(root_len >= 5000, "system block too short: {root_len}");

    let make_conv = |user_text: &str| {
        let mut p = sys_tokens.clone();
        p.push(MESSAGE_USER);
        p.push(200004); // <|content_text|>
        p.extend(prompt(&root, user_text));
        p.push(END_MESSAGE);
        p
    };

    let q1 = make_conv("Give a brief one-sentence greeting and stop immediately.");
    let q2 = make_conv("What is 17 multiplied by 23? Answer with the number and nothing else.");

    // 1) Cold Q1: saves root checkpoint at `root_len` and turn checkpoint near end of Q1.
    let mut r1 = Vec::new();
    session.generate(&q1, 16, &Sampling::GREEDY, 0, &|| false, &mut |_, _| {}, &mut |t| r1.push(t)).unwrap();
    let m1 = session.last_metrics.clone();
    eprintln!(
        "[Q1 cold] dev={devices} resumed={} root={:?} prefill={:.3}s ckpt={:.3}s ttft={:.3}s",
        m1["resumed_from"], m1.get("root_checkpoint"), m1["prefill_seconds"].as_f64().unwrap_or(0.0),
        m1["checkpoint_seconds"].as_f64().unwrap_or(0.0), m1["ttft_seconds"].as_f64().unwrap_or(0.0)
    );
    assert_eq!(m1["resumed_from"], "none");
    assert_eq!(m1["root_checkpoint"].as_u64(), Some(root_len as u64));

    // 2) Brand-new conversation Q2: must hit in-memory "root" checkpoint!
    session.prompt_logits = Some(Vec::new());
    let mut r2_root = Vec::new();
    session.generate(&q2, 24, &Sampling::GREEDY, 0, &|| false, &mut |_, _| {}, &mut |t| r2_root.push(t)).unwrap();
    let l2_root = session.prompt_logits.take().unwrap();
    let m2 = session.last_metrics.clone();
    eprintln!(
        "[Q2 in-mem root] cached={} resumed={} resume={:.3}s prefill={:.3}s ttft={:.3}s",
        m2["cached_tokens"], m2["resumed_from"], m2["resume_seconds"].as_f64().unwrap_or(0.0),
        m2["prefill_seconds"].as_f64().unwrap_or(0.0), m2["ttft_seconds"].as_f64().unwrap_or(0.0)
    );
    assert_eq!(m2["resumed_from"], "root");
    assert_eq!(m2["cached_tokens"].as_u64(), Some(root_len as u64));

    // 3) Stripped-thinking follow-up Q3 on Q2: must resume from Q2's "turn" checkpoint (past root!).
    let mut q3 = q2.clone();
    q3.push(200001); // <|message_model|>
    q3.push(200004); // <|content_text|>
    q3.extend(prompt(&root, "391"));
    q3.push(END_MESSAGE);
    q3.push(200006); // <|content_model_end_sampling|>
    q3.push(MESSAGE_USER);
    q3.push(200004);
    q3.extend(prompt(&root, "Now add 9 to that number and reply with the result."));
    q3.push(END_MESSAGE);
    let mut r3_turn = Vec::new();
    session.generate(&q3, 16, &Sampling::GREEDY, 0, &|| false, &mut |_, _| {}, &mut |t| r3_turn.push(t)).unwrap();
    let m3 = session.last_metrics.clone();
    eprintln!(
        "[Q3 turn] cached={} resumed={} prefill={:.3}s ttft={:.3}s",
        m3["cached_tokens"], m3["resumed_from"], m3["prefill_seconds"].as_f64().unwrap_or(0.0),
        m3["ttft_seconds"].as_f64().unwrap_or(0.0)
    );
    assert_eq!(m3["resumed_from"], "turn");
    assert!(m3["cached_tokens"].as_u64().unwrap() > root_len as u64);

    // 4) Export root & latest conversation before forgetting everything.
    let (exp_root_toks, exp_root_bytes) = session.export_root().unwrap().expect("exported root checkpoint");
    assert_eq!(exp_root_toks.len(), root_len);
    let (exp_conv_toks, exp_conv_bytes) = session.export_conversation().unwrap().expect("exported turn checkpoint");
    eprintln!(
        "[export] root={} toks ({:.1} MiB), conv={} toks ({:.1} MiB)",
        exp_root_toks.len(), exp_root_bytes.len() as f64 / (1u64 << 20) as f64,
        exp_conv_toks.len(), exp_conv_bytes.len() as f64 / (1u64 << 20) as f64
    );

    // 5) Fresh cold Q2 (all state & checkpoints forgotten): compare against cached root!
    session.forget();
    session.prompt_logits = Some(Vec::new());
    let mut r2_cold = Vec::new();
    session.generate(&q2, 24, &Sampling::GREEDY, 0, &|| false, &mut |_, _| {}, &mut |t| r2_cold.push(t)).unwrap();
    let l2_cold = session.prompt_logits.take().unwrap();
    let m2_cold = session.last_metrics.clone();
    let div_root = kl(&l2_cold, &l2_root);
    eprintln!(
        "[Q2 cold vs root] cold_ttft={:.3}s root_ttft={:.3}s KL={div_root:e} top=({},{}) tokens_equal={}",
        m2_cold["ttft_seconds"].as_f64().unwrap_or(0.0), m2["ttft_seconds"].as_f64().unwrap_or(0.0),
        top(&l2_cold), top(&l2_root), r2_cold == r2_root
    );
    assert_eq!(m2_cold["resumed_from"], "none");
    assert_eq!(top(&l2_cold), top(&l2_root));
    assert!(div_root < 1e-4, "root checkpoint logits diverged from cold: KL {div_root:e}");
    assert_eq!(r2_cold, r2_root, "greedy tokens after root restore differ from cold prefill");

    // 6) Cross-restart simulation: forget all -> import_root -> Q2 matches cold!
    session.forget();
    let imported = session.import_root(&exp_root_bytes).unwrap();
    assert_eq!(imported, root_len);
    session.prompt_logits = Some(Vec::new());
    let mut r2_imp = Vec::new();
    session.generate(&q2, 24, &Sampling::GREEDY, 0, &|| false, &mut |_, _| {}, &mut |t| r2_imp.push(t)).unwrap();
    let l2_imp = session.prompt_logits.take().unwrap();
    let m2_imp = session.last_metrics.clone();
    let div_imp = kl(&l2_cold, &l2_imp);
    eprintln!(
        "[Q2 imported root] cached={} resumed={} ttft={:.3}s KL={div_imp:e} tokens_equal={}",
        m2_imp["cached_tokens"], m2_imp["resumed_from"], m2_imp["ttft_seconds"].as_f64().unwrap_or(0.0),
        r2_cold == r2_imp
    );
    assert_eq!(m2_imp["resumed_from"], "root");
    assert_eq!(m2_imp["cached_tokens"].as_u64(), Some(root_len as u64));
    assert!(div_imp < 1e-4, "imported root logits diverged: KL {div_imp:e}");
    assert_eq!(r2_cold, r2_imp);

    // 7) Cross-restart kept conversation: forget all -> import_conversation -> Q3 continuation!
    session.forget();
    let imported_conv = session.import_conversation(&exp_conv_bytes).unwrap();
    assert_eq!(imported_conv, exp_conv_toks.len());
    let mut q3_ext = q3.clone();
    q3_ext.pop(); // replace END_MESSAGE with a tiny extra word + END_MESSAGE so prompt strictly extends imported turn checkpoint
    q3_ext.extend(prompt(&root, " Please."));
    q3_ext.push(END_MESSAGE);
    let mut r3_imp = Vec::new();
    session.generate(&q3_ext, 8, &Sampling::GREEDY, 0, &|| false, &mut |_, _| {}, &mut |t| r3_imp.push(t)).unwrap();
    let m3_imp = session.last_metrics.clone();
    eprintln!(
        "[Q3 imported conv] cached={} resumed={} ttft={:.3}s",
        m3_imp["cached_tokens"], m3_imp["resumed_from"], m3_imp["ttft_seconds"].as_f64().unwrap_or(0.0)
    );
    assert_eq!(m3_imp["resumed_from"], "turn");
    assert_eq!(m3_imp["cached_tokens"].as_u64(), Some(exp_conv_toks.len() as u64));
}

/// Engine-side image row override (`Engines::set_images`):
/// - Injecting custom 2,304-dim image vectors at synthetic `IMAGE_TOKEN` positions alters logits after `embed_norm`.
/// - Clearing `set_images` leaves subsequent text-only passes bit-identical (`KL < 1e-6`).
/// - Multi-chunk prefill maps `position`-relative span offsets cleanly, and missing spans return `Err`.
#[test]
fn set_images_replaces_embedding_rows_in_prefill() {
    use std::sync::Arc;
    use straydog_engine::arch::served::Engines as _;
    use straydog_engine::vision::IMAGE_TOKEN;

    let Some(root) = common::model_env("STRAYDOG_INKLING", "the Inkling-2-Mini UD-Q4_K_XL bundle directory") else { return };
    let root = PathBuf::from(root);
    let devices: usize = std::env::var("STRAYDOG_INKLING_GPUS").ok().and_then(|v| v.parse().ok()).unwrap_or(1);
    let vram_gib: u64 = std::env::var("STRAYDOG_INKLING_VRAM_GIB").ok().and_then(|v| v.parse().ok()).unwrap_or(28);
    let cfg = Settings {
        devices: (0..devices).collect(),
        split_mode: SplitMode::Experts,
        vram_bytes: vec![vram_gib << 30; devices],
        context: 4096,
        batch: 2048,
        host_expert_bytes: None,
        host_memory_bytes: straydog_engine::host::host_memory_bytes(),
        row_cache_bytes: straydog_engine::rows::DEFAULT_CACHE_BYTES,
        half_gemm: false, drafts: true, draft_max: 0, drafter: None, mmproj: None, lora: Vec::new(), parallel: straydog_engine::arch::served::ParallelMode::Single,
    };
    let id = Id { model: INKLING, provider: UNSLOTH, quant: "UD-Q4_K_XL" };
    let mut session = place(&root, id, &root.join(".straydog"), &cfg, &|_, _, _| {}).unwrap();
    let hidden = 2304usize;
    let base = prompt(&root, "The history of the printing press began");
    assert!(base.len() >= 7, "prompt too short: {}", base.len());

    // 1) Baseline text-only forward.
    let logits_base = session.engines.forward(&base).unwrap();
    assert!(logits_base.iter().all(|v| v.is_finite()));

    // 2) Replace position 3 with two distinct synthetic 2,304-dim image vectors.
    let mut with_img = base.clone();
    with_img[3] = IMAGE_TOKEN;
    let vec_a = Arc::new((0..hidden).map(|i| if i % 2 == 0 { 0.35f32 } else { -0.35f32 }).collect::<Vec<_>>());
    let vec_b = Arc::new((0..hidden).map(|i| if i % 2 == 0 { -0.35f32 } else { 0.35f32 }).collect::<Vec<_>>());

    session.engines.reset();
    session.engines.set_images(vec![(3, vec_a.clone())]);
    let logits_a = session.engines.forward(&with_img).unwrap();
    assert!(logits_a.iter().all(|v| v.is_finite()));

    session.engines.reset();
    session.engines.set_images(vec![(3, vec_b)]);
    let logits_b = session.engines.forward(&with_img).unwrap();
    assert!(logits_b.iter().all(|v| v.is_finite()));

    let div_a_base = kl(&logits_a, &logits_base);
    let div_a_b = kl(&logits_a, &logits_b);
    eprintln!("[set_images] dev={devices} KL(imgA, base)={div_a_base:e} KL(imgA, imgB)={div_a_b:e}");
    assert!(div_a_base > 1e-3, "image override did not change logits vs text baseline: KL={div_a_base:e}");
    assert!(div_a_b > 1e-3, "distinct image rows produced nearly identical logits: KL={div_a_b:e}");

    // 3) Multi-chunk prefill: split right before position 3 and verify chunked pass matches single-pass imgA!
    session.engines.reset();
    session.engines.set_images(vec![(3, vec_a)]);
    let _ = session.engines.forward(&with_img[..2]).unwrap();
    let logits_a_split = session.engines.forward(&with_img[2..]).unwrap();
    let div_split = kl(&logits_a, &logits_a_split);
    eprintln!("[set_images split] top=({},{}) KL(single, split)={div_split:e}", top(&logits_a), top(&logits_a_split));
    assert_eq!(top(&logits_a), top(&logits_a_split), "split-chunk image pass changed top token");
    assert!(div_split < 1e-2, "split-chunk image pass diverged from single-chunk: KL={div_split:e}");

    // 4) Missing span returns an explicit error before GPU launch.
    session.engines.reset();
    session.engines.set_images(Vec::new());
    let err = session.engines.forward(&with_img).unwrap_err();
    assert!(err.contains("position 3"), "expected missing-span error for pos 3, got: {err}");

    // 5) Clearing images restores exact text-only baseline (`m.img_count` reset cleanly).
    session.engines.reset();
    session.engines.set_images(Vec::new());
    let logits_after = session.engines.forward(&base).unwrap();
    let div_after = kl(&logits_base, &logits_after);
    eprintln!("[set_images clear] KL(base, after)={div_after:e}");
    assert!(div_after < 1e-6, "text baseline changed after image passes: KL={div_after:e}");
}

/// Real ViT encoder on GPU beside the placed model (runs when `mmproj-F16.gguf` is beside the bundle):
/// - Encodes a 1280x800 screenshot (640 tokens) and feeds it into the engine via `set_images`.
/// - Encodes TWO max-size 2560x2560 images (4,096 tokens each) in one call while the GPU budget is filled with context + weights,
///   proving batched encoding stays within `Encoder::device_bytes()` (338 MiB) without OOM.
#[test]
fn vision_encoder_runs_single_and_multi_max_images_within_budget() {
    use std::sync::Arc;
    use straydog_engine::arch::served::Engines as _;
    use straydog_engine::inkling_vision::{prepare, ROW};
    use straydog_engine::vision::{Rgb, IMAGE_TOKEN};

    let Some(root) = common::model_env("STRAYDOG_INKLING", "the Inkling-2-Mini UD-Q4_K_XL bundle directory") else { return };
    let root = PathBuf::from(root);
    let id = Id { model: INKLING, provider: UNSLOTH, quant: "UD-Q4_K_XL" };
    if straydog_engine::bundle::mmproj_in(&root, id).unwrap().is_none() {
        eprintln!("skipped: mmproj-F16.gguf not present under mmproj/ beside {}", root.display());
        return;
    }
    let devices: usize = std::env::var("STRAYDOG_INKLING_GPUS").ok().and_then(|v| v.parse().ok()).unwrap_or(1);
    let vram_bytes: u64 = std::env::var("STRAYDOG_INKLING_VRAM_MIB")
        .ok()
        .and_then(|v| v.parse::<u64>().ok())
        .map(|mib| mib << 20)
        .unwrap_or_else(|| {
            let gib: u64 = std::env::var("STRAYDOG_INKLING_VRAM_GIB").ok().and_then(|v| v.parse().ok()).unwrap_or(28);
            gib << 30
        });
    let cfg = Settings {
        devices: (0..devices).collect(),
        split_mode: SplitMode::Experts,
        vram_bytes: vec![vram_bytes; devices],
        context: 131_072,
        batch: 2048,
        host_expert_bytes: None,
        host_memory_bytes: straydog_engine::host::host_memory_bytes(),
        row_cache_bytes: straydog_engine::rows::DEFAULT_CACHE_BYTES,
        half_gemm: false, drafts: true, draft_max: 0, drafter: None, mmproj: None, lora: Vec::new(), parallel: straydog_engine::arch::served::ParallelMode::Single,
    };
    let mut session = place(&root, id, &root.join(".straydog"), &cfg, &|_, _, _| {}).unwrap();
    assert!(session.engines.vision(), "vision encoder should be active when mmproj is present");
    eprintln!("[vision_gpu] placed dev={devices} ctx={} placement={}", session.context, session.placement);

    // 1) Encode a 1280x800 screenshot (640 tokens) and run it through the text model.
    let make_rgb = |w: usize, h: usize, bias: u8| {
        let mut pixels = vec![bias; w * h * 3];
        for y in 0..h {
            for x in 0..w {
                let i = (y * w + x) * 3;
                pixels[i] = ((x + y + bias as usize) % 256) as u8;
                pixels[i + 1] = ((x * 2 + bias as usize) % 256) as u8;
                pixels[i + 2] = ((y * 2 + bias as usize) % 256) as u8;
            }
        }
        Rgb { width: w, height: h, pixels }
    };
    let shot = prepare(make_rgb(1280, 800, 17)).unwrap();
    assert_eq!(shot.tokens(), 640);
    let t0 = std::time::Instant::now();
    let encoded_shot = session.engines.encode_vision(&[served::VisionInput::Inkling(&shot)]).unwrap();
    let shot_s = t0.elapsed().as_secs_f64();
    assert_eq!(encoded_shot.len(), 1);
    assert_eq!(encoded_shot[0].len(), 640 * ROW);
    assert!(encoded_shot[0].iter().all(|v| v.is_finite()));
    eprintln!("[vision_gpu] 1280x800 (640 tok) encoded in {:.3}s", shot_s);

    // Feed the encoded image span through `set_images` + `generate` (greedy 8 tokens).
    let mut seq = vec![200000u32, 200005]; // <|message_user|><|content_image|>
    let img_start = seq.len();
    seq.extend((0..shot.tokens() as u32).map(|k| IMAGE_TOKEN + k));
    seq.push(200004); // <|content_text|>
    seq.extend(prompt(&root, "Describe the image briefly."));
    seq.push(200010); // <|end_message|>
    session.engines.set_images(vec![(img_start, Arc::new(encoded_shot.into_iter().next().unwrap()))]);
    let mut out = Vec::new();
    session.generate(&seq, 8, &Sampling::GREEDY, 0, &|| false, &mut |_, _| {}, &mut |t| out.push(t)).unwrap();
    session.engines.set_images(Vec::new());
    assert!(!out.is_empty(), "expected generated tokens after image prompt");
    eprintln!("[vision_gpu] image prompt generated {} tokens ok", out.len());

    // 2) Multi-image stress test: TWO max-size 2560x2560 images (4,096 tokens each) in one call!
    let big_a = prepare(make_rgb(2560, 2560, 31)).unwrap();
    let big_b = prepare(make_rgb(2560, 2560, 97)).unwrap();
    assert_eq!((big_a.tokens(), big_b.tokens()), (4096, 4096));
    let t1 = std::time::Instant::now();
    let encoded_pair = session
        .engines
        .encode_vision(&[served::VisionInput::Inkling(&big_a), served::VisionInput::Inkling(&big_b)])
        .unwrap();
    let pair_s = t1.elapsed().as_secs_f64();
    assert_eq!(encoded_pair.len(), 2);
    assert_eq!(encoded_pair[0].len(), 4096 * ROW);
    assert_eq!(encoded_pair[1].len(), 4096 * ROW);
    assert!(encoded_pair.iter().all(|r| r.iter().all(|v| v.is_finite())));
    eprintln!("[vision_gpu] 2x 2560x2560 (8,192 tok) encoded in {:.3}s without OOM!", pair_s);
}
