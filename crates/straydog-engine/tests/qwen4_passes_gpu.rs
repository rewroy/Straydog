//! Qwen4-35B-A3B's verification passes leave the bits of one-token decoding (DESIGN: drafts never change an answer), the passes of five
//! to eight rows a long match's copy takes too. Until 2026-12-09 a pass of one to four rows ran the router and shared expert fused
//! (moe_qwen4_router_shared) and a wider one unfused, whose sums are in another order: a copy's pass left the sequence's state other than
//! decoding's, and the next turn of a served conversation at temperature 0 answered otherwise with drafts than without.
//!
//! cargo test --release --features hip -p straydog-engine --test qwen4_passes_gpu, with STRAYDOG_MODEL naming Qwen4-35B-A3B's UD-Q4_K_XL
//! bundle directory; two GPUs of 30 GiB, under the GPU lock. The model is placed as a server places it on two such GPUs (fully resident,
//! every layer split between them) and drafts with the MTP layer its GGUF holds.
#![cfg(any(feature = "hip", feature = "cuda"))]

mod common;

use std::path::PathBuf;

use straydog_engine::group::{Group, SplitMode};
use straydog_engine::model::{Model, Settings};
use straydog_engine::sampling::Sampling;
use straydog_engine::text::Text;
use straydog_engine::weights::Weights;

/// A passage the reply repeats word for word: its copy is verified in passes of up to eight rows.
const PASSAGE: &str = "The lighthouse stood on a spur of black rock where the river met the sea. Every evening at dusk the keeper climbed \
the one hundred and twelve steps of the tower, trimmed the wick, wound the clockwork that turned the lens, and wrote three lines in the \
log: the time the light was lit, the state of the weather, and the ships that had passed since noon. In winter the storms came from the \
north-east and the spray reached the gallery rail; in summer the fog rolled in from the open water and the horn sounded every thirty \
seconds until morning. The keeper's daughter learned to read from the log, and later to keep it herself, in the same careful hand.";

/// The chat template's user turn of `content` and the assistant's header, thinking off.
fn user_turn(text: &Text, before: &[u32], content: &str) -> Vec<u32> {
    let mut prompt = before.to_vec();
    prompt.extend([248045, 846, 198]);
    prompt.extend(text.encode(content).unwrap());
    prompt.extend([248046, 198, 248045, 74455, 198, 248068, 271, 248069, 271]);
    prompt
}

struct Run {
    tokens: Vec<u32>,
    passes: u64,
    hidden: Vec<u32>,
    state: Vec<String>,
    next: Vec<String>,
}

fn run(root: &PathBuf, drafts: usize) -> Run {
    let bundle = straydog_engine::bundle::Id::find(Some(straydog_engine::bundle::QWEN4), None, "UD-Q4_K_XL").unwrap();
    // (the drafter is the model's folder, as a server starting the bundle with -m alone has it: the MTP layer its GGUF holds)
    let mut weights = Weights::open(root, bundle, Some(root), straydog_engine::host::host_memory_bytes(), &|_, _, _| {}).unwrap();
    assert!(weights.drafter, "Qwen4-35B-A3B's GGUF must hold its MTP layer");
    let trees = root.join(".straydog");
    if trees.is_dir() {
        weights.open_trees(&trees).unwrap();
    }
    let text = Text::new(weights.resources.get("tokenizer.json").unwrap()).unwrap();
    let mtp = format!(":blk.{}.", weights.shape.mtp_layer());
    let budget = 30u64 << 30;
    let mut group = Group::new(&[0, 1], &[budget, budget], SplitMode::Experts, weights.shape).unwrap();
    group.configure_gemm(2, true).unwrap();
    let settings = Settings { context: 32768, state_budget_bytes: 14 << 30, prefill_batch_size: straydog_engine::model::DERIVED_BATCH,
                              speculative: 3, cpu_threads: 0, row_cache_bytes: None };
    let mut model = Model::new(weights, group, &settings, &|_, _, _| {}).unwrap();
    assert!(!model.partial, "the model must be fully resident on the two GPUs");
    // (placed alike either way: only the drafting differs)
    model.speculative = drafts;
    let prompt = user_turn(&text, &[], &format!("{PASSAGE}\n\nRepeat the passage above word for word, twice."));
    let mut tokens = Vec::new();
    model.generate(&prompt, 320, &Sampling::GREEDY, 0, &|| false, &mut |_, _| {}, true, true, &mut |token| tokens.push(token)).unwrap();
    let passes = model.last_metrics.get("speculative_passes").and_then(|value| value.as_u64()).unwrap_or(0);
    let hidden = model.final_hidden().map(|row| row.iter().map(|value| value.to_bits()).collect()).unwrap_or_default();
    let state = model.state_digest().unwrap().into_iter().filter(|line| !line.contains(&mtp)).collect();
    // (the next turn, resumed from what the reply left: its first logits)
    let mut next = prompt.clone();
    next.extend(&tokens);
    next.extend([248046, 198]);
    let next = user_turn(&text, &next, "Now say in one sentence what the keeper wrote each evening.");
    model.logits_digests = Some(Vec::new());
    model.generate(&next, 1, &Sampling::GREEDY, 0, &|| false, &mut |_, _| {}, true, true, &mut |_| {}).unwrap();
    Run { tokens, passes, hidden, state, next: model.logits_digests.take().unwrap() }
}

static GPU_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

#[test]
fn qwen4_passes_leave_the_target_as_decoding() {
    let _guard = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let Some(root) = common::model_env("STRAYDOG_MODEL", "Qwen4-35B-A3B's UD-Q4_K_XL bundle directory") else { return };
    let root = PathBuf::from(root);
    let drafted = run(&root, 3);
    let decoded = run(&root, 0);
    let per_pass = drafted.tokens.len() as f64 / drafted.passes.max(1) as f64;
    eprintln!("with drafts: {} tokens in {} passes ({per_pass:.2} a pass)", drafted.tokens.len(), drafted.passes);
    // (more than the MTP layer's three drafts and its bonus can give: the copy's passes of five to eight rows ran)
    assert!(per_pass > 4.5, "{per_pass:.2} tokens a pass: the copy did not take passes of more than four rows");
    let differing = drafted.state.iter().zip(&decoded.state).filter(|(a, b)| a != b).count();
    for (a, b) in drafted.state.iter().zip(&decoded.state).filter(|(a, b)| a != b).take(12) {
        eprintln!("with drafts: {a} (without {})", b.rsplit(' ').next().unwrap());
    }
    assert_eq!(drafted.tokens, decoded.tokens, "tokens");
    assert!(drafted.hidden == decoded.hidden, "final hidden");
    assert!(differing == 0 && drafted.state.len() == decoded.state.len(), "target state ({differing} parts differ)");
    assert_eq!(drafted.next, decoded.next, "the next turn's logits");
}

#[test]
fn qwen4_grouped_moe_matches_v1_bit_for_bit() {
    let _guard = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let Some(_) = common::model_env("STRAYDOG_MODEL", "Qwen4-35B-A3B's UD-Q4_K_XL bundle directory") else { return };
    if std::env::var_os("STRAYDOG_MOE_GROUPED_DECODE").is_some() {
        return;
    }
    let exe = std::env::current_exe().expect("current test binary");
    let status = std::process::Command::new(exe)
        .env("STRAYDOG_MOE_GROUPED_DECODE", "1")
        .args(["--exact", "qwen4_passes_leave_the_target_as_decoding", "--nocapture"])
        .status()
        .expect("spawn grouped MoE 0-ULP child test");
    assert!(status.success(), "STRAYDOG_MOE_GROUPED_DECODE=1 0-ULP parity failed: {status}");
}

#[test]
fn qwen4_tp2_prefill_254_255_256_rows_no_deadlock() {
    let _guard = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let Some(root) = common::model_env("STRAYDOG_MODEL", "Qwen4-35B-A3B's UD-Q4_K_XL bundle directory") else { return };
    let root = PathBuf::from(root);
    let bundle = straydog_engine::bundle::Id::find(Some(straydog_engine::bundle::QWEN4), None, "UD-Q4_K_XL").unwrap();
    let mut weights = Weights::open(&root, bundle, None, straydog_engine::host::host_memory_bytes(), &|_, _, _| {}).unwrap();
    let trees = root.join(".straydog");
    if trees.is_dir() {
        weights.open_trees(&trees).unwrap();
    }
    let budget = 30u64 << 30;
    let mut group = Group::new(&[0, 1], &[budget, budget], SplitMode::Experts, weights.shape).unwrap();
    group.configure_gemm(2, true).unwrap();
    let settings = Settings {
        context: 4096,
        state_budget_bytes: 4 << 30,
        prefill_batch_size: straydog_engine::model::DERIVED_BATCH,
        speculative: 0,
        cpu_threads: 0,
        row_cache_bytes: None,
    };
    let mut model = Model::new_with_parallel(
        weights,
        group,
        &settings,
        straydog_engine::arch::served::ParallelMode::Fixed(2),
        &|_, _, _| {},
    )
    .unwrap();
    assert!(!model.partial, "TP=2 prefill boundary test requires fully resident placement");
    // 1) Single-request TP=2 prefill across the 127/128 and 254/255/256 per-GPU `moe_rows` thresholds.
    for len in [127usize, 128, 254, 255, 256] {
        model.release_slot(0).unwrap();
        model.switch_slot(0).unwrap();
        let mut prompt: Vec<u32> = (0..len).map(|i| 1000u32 + ((i + len * 7) % 500) as u32).collect();
        prompt[0] = 248045;
        let mut out = Vec::new();
        model
            .generate(&prompt, 2, &Sampling::GREEDY, 0, &|| false, &mut |_, _| {}, true, false, &mut |t| out.push(t))
            .unwrap_or_else(|e| panic!("TP=2 prefill len={len} failed: {e}"));
        assert!(!out.is_empty(), "TP=2 prefill len={len} produced no tokens");
    }
    // 2) Multi-slot batched TP=2 prefill (`prefill_layer_part_multi`) across balanced and imbalanced 127/128 boundaries.
    for (len_a, len_b) in [(127usize, 127usize), (128, 127), (128, 128), (200, 55)] {
        model.release_slot(0).unwrap();
        model.release_slot(1).unwrap();
        let mut pa: Vec<u32> = (0..len_a).map(|i| 2000u32 + ((i + len_b * 3) % 500) as u32).collect();
        let mut pb: Vec<u32> = (0..len_b).map(|i| 3000u32 + ((i + len_a * 5) % 500) as u32).collect();
        pa[0] = 248045;
        pb[0] = 248045;
        let mut ta = model.start_task_on_slot(0, &pa, 2, &Sampling::GREEDY, 0, true, false).unwrap();
        let mut tb = model.start_task_on_slot(1, &pb, 2, &Sampling::GREEDY, 0, true, false).unwrap();
        let mut entries = [
            straydog_engine::model::QwenPrefillBatchEntry { task: &mut ta, cancelled: &|| false, on_progress: &mut |_, _| {} },
            straydog_engine::model::QwenPrefillBatchEntry { task: &mut tb, cancelled: &|| false, on_progress: &mut |_, _| {} },
        ];
        let res = model.step_prefill_batch_tasks(&mut entries, 0).unwrap();
        assert!(res.ran_batch, "TP=2 multi-slot prefill ({len_a}+{len_b}) must run batched");
        assert!(res.failed_entries.is_empty(), "TP=2 multi-slot prefill ({len_a}+{len_b}) failed: {:?}", res.failed_entries);
    }
}
