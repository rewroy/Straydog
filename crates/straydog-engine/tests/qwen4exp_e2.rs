//! Real-GPU E2 continuous slot batching parity & edge-case tests for `qwen4exp`
//! (`Qwen3.8-Flash-Next` and `Qwen4-35B-A3B`).
//!
//! Skipped unless `STRAYDOG_QWEN_E2` points to a local Qwen3.8 or Qwen4 GGUF bundle directory.
//! Optional env vars:
//! - `STRAYDOG_QWEN_E2_MODEL`: `"qwen38"` or `"qwen4"` (default: auto-detected from path)
//! - `STRAYDOG_QWEN_E2_QUANT`: bundle quant tag (default: `"UD-Q4_K_XL"` for Qwen4, `"UD-IQ3_XXS"` for Qwen3.8)
//! - `STRAYDOG_QWEN_E2_DRAFTER`: optional path to DFlash2 or MTP drafter directory
//! - `STRAYDOG_QWEN_E2_DEVICES`: comma-separated GPU ordinals (default: `"0,1"`)
//! - `STRAYDOG_QWEN_E2_VRAM_GIB`: per-GPU VRAM budget in GiB (default: `30`)
#![cfg(any(feature = "hip", feature = "cuda"))]

mod common;

use std::path::PathBuf;

use straydog_engine::arch::served::{ParallelMode, StepBudget, StepOutcome};
use straydog_engine::bundle;
use straydog_engine::group::{Group, SplitMode};
use straydog_engine::model::{
    fail_next_e2_ple_for_test, Model, QwenBatchEntry, QwenBatchTaskOutcome, QwenTask, Settings,
};
use straydog_engine::qwen_vision::ImageSpan;
use straydog_engine::sampling::Sampling;
use straydog_engine::text::Text;
use straydog_engine::weights::Weights;

const PROMPT_A: &str = "Problem: A baker makes 18 loaves every morning and 24 loaves every afternoon for 5 days. \
Each loaf sells for 4 dollars. Calculate the total revenue step by step.";

const PROMPT_B: &str = "Write a concise three-bullet summary explaining how TCP congestion control \
uses slow start, congestion avoidance, and fast recovery.";

const PROMPT_C: &str = "List the first six prime numbers and compute both their sum and their product step by step.";

fn qwen_e2_devices() -> (Vec<usize>, Vec<u64>) {
    let devs = match std::env::var("STRAYDOG_QWEN_E2_DEVICES") {
        Ok(s) => s
            .split(',')
            .filter_map(|p| p.trim().parse::<usize>().ok())
            .collect::<Vec<_>>(),
        Err(_) => vec![0, 1],
    };
    let devs = if devs.is_empty() { vec![0, 1] } else { devs };
    let vram_gib = std::env::var("STRAYDOG_QWEN_E2_VRAM_GIB")
        .ok()
        .and_then(|s| s.trim().parse::<u64>().ok())
        .filter(|&g| g >= 6)
        .unwrap_or(30);
    let vram = vec![vram_gib << 30; devs.len()];
    (devs, vram)
}

fn open_qwen_e2_model(speculative: usize) -> Option<(Model, Text)> {
    open_qwen_e2_model_with_parallel(speculative, ParallelMode::Fixed(2))
}

fn open_qwen_e2_model_with_parallel(speculative: usize, parallel: ParallelMode) -> Option<(Model, Text)> {
    let root = common::model_env("STRAYDOG_QWEN_E2", "a Qwen3.8 or Qwen4 GGUF bundle directory")?;
    let root = PathBuf::from(&root);
    let lower = root.to_string_lossy().to_ascii_lowercase();
    let model_kind = std::env::var("STRAYDOG_QWEN_E2_MODEL")
        .unwrap_or_else(|_| if lower.contains("qwen4") { "qwen4".into() } else { "qwen38".into() });
    let (model_id, default_quant) = if model_kind.eq_ignore_ascii_case("qwen4") {
        (bundle::QWEN4, "UD-Q4_K_XL")
    } else {
        (bundle::MODEL, "UD-IQ3_XXS")
    };
    let quant = std::env::var("STRAYDOG_QWEN_E2_QUANT").unwrap_or_else(|_| default_quant.into());
    let id = bundle::Id::find(Some(model_id), None, &quant)
        .or_else(|_| bundle::register_local(&root))
        .expect("resolve Qwen bundle");
    let drafter = std::env::var_os("STRAYDOG_QWEN_E2_DRAFTER")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from);
    let mut weights = Weights::open(
        &root,
        id,
        drafter.as_deref(),
        straydog_engine::host::host_memory_bytes(),
        &|_, _, _| {},
    )
    .expect("open Qwen weights");
    let trees = root.join(".straydog");
    if trees.is_dir() {
        weights.open_trees(&trees).expect("open verity trees");
    }
    let text = Text::new(weights.resources.get("tokenizer.json").unwrap()).unwrap();
    let (devices, vram) = qwen_e2_devices();
    let mut group = Group::new(&devices, &vram, SplitMode::Experts, weights.shape).unwrap();
    group.configure_gemm(2, true).unwrap();
    let settings = Settings {
        context: 16384,
        state_budget_bytes: 14 << 30,
        prefill_batch_size: straydog_engine::model::DERIVED_BATCH,
        speculative,
        cpu_threads: 0,
        row_cache_bytes: None,
    };
    let model = Model::new_with_parallel(weights, group, &settings, parallel, &|_, _, _| {})
        .expect("place Qwen E2 model");
    Some((model, text))
}

fn encode_chat(text: &Text, user: &str) -> Vec<u32> {
    let mut prompt = vec![248045, 846, 198];
    prompt.extend(text.encode(user).unwrap());
    prompt.extend([248046, 198, 248045, 74455, 198, 248068, 271, 248069, 271]);
    prompt
}

fn run_solo_greedy(model: &mut Model, prompt: &[u32], max_new: usize) -> Vec<u32> {
    model.release_slot(0).unwrap();
    model.switch_slot(0).unwrap();
    let mut out = Vec::with_capacity(max_new);
    model
        .generate(
            prompt,
            max_new,
            &Sampling::GREEDY,
            0,
            &|| false,
            &mut |_, _| {},
            true,
            false,
            &mut |tok| out.push(tok),
        )
        .unwrap();
    model.release_slot(0).unwrap();
    out
}

fn prefill_to_decode(model: &mut Model, task: &mut QwenTask, out: &mut Vec<u32>) -> bool {
    loop {
        match task
            .step(
                model,
                StepBudget::Slice { prefill_passes: 1, decode_tokens: 1 },
                &|| false,
                &|| false,
                &mut |_, _| {},
                &mut |tok| out.push(tok),
                None,
            )
            .unwrap()
        {
            StepOutcome::Done => return false,
            StepOutcome::Yield { .. } | StepOutcome::NeedPagedPreempt => {
                if task.e2_eligible(false, false) {
                    return true;
                }
            }
        }
    }
}

#[test]
fn e2_speculative_parity_abort_ple_failure_and_rope_sync() {
    let Some((mut model, text)) = open_qwen_e2_model(straydog_engine::dflash2::MAX_DRAFTS) else {
        return;
    };
    assert!(
        model.supports_e2_batch(),
        "resident Qwen with Fixed(2) must activate E2 VRAM slots (vram_slots={})",
        model.vram_slots()
    );

    let prompt_a = encode_chat(&text, PROMPT_A);
    let prompt_b = encode_chat(&text, PROMPT_B);
    let prompt_c = encode_chat(&text, PROMPT_C);
    const LEN_A: usize = 48;
    const LEN_B: usize = 36;
    const LEN_C: usize = 24;

    let solo_a = run_solo_greedy(&mut model, &prompt_a, LEN_A);
    let solo_b = run_solo_greedy(&mut model, &prompt_b, LEN_B);
    let solo_c = run_solo_greedy(&mut model, &prompt_c, LEN_C);
    assert!(solo_a.len() >= 16 && solo_b.len() >= 16 && solo_c.len() >= 12);

    // 1. 2-slot E2 speculative parity + rr_cursor rotation + E2 -> E1 transition when B finishes early.
    model.release_slot(0).unwrap();
    model.release_slot(1).unwrap();
    let mut task_a = model
        .start_task_on_slot(0, &prompt_a, LEN_A, &Sampling::GREEDY, 0, true, false)
        .unwrap();
    let mut task_b = model
        .start_task_on_slot(1, &prompt_b, LEN_B, &Sampling::GREEDY, 0, true, false)
        .unwrap();
    let mut out_a = Vec::new();
    let mut out_b = Vec::new();
    assert!(prefill_to_decode(&mut model, &mut task_a, &mut out_a));
    assert!(prefill_to_decode(&mut model, &mut task_b, &mut out_b));

    let mut a_done = false;
    let mut b_done = false;
    let mut e2_rounds = 0usize;
    let mut rr = 0usize;
    while !a_done || !b_done {
        if !a_done && !b_done {
            let mut entries = [
                QwenBatchEntry {
                    task: &mut task_a,
                    constraint: None,
                    cancelled: &|| false,
                    on_token: &mut |tok| out_a.push(tok),
                },
                QwenBatchEntry {
                    task: &mut task_b,
                    constraint: None,
                    cancelled: &|| false,
                    on_token: &mut |tok| out_b.push(tok),
                },
            ];
            let res = model.step_batch_tasks(&mut entries, rr).unwrap();
            assert!(res.ran_batch, "expected E2 batch round to execute");
            e2_rounds += 1;
            rr = (rr + 1) % 2;
            if matches!(res.outcomes[0], QwenBatchTaskOutcome::Done) {
                a_done = true;
            }
            if matches!(res.outcomes[1], QwenBatchTaskOutcome::Done) {
                b_done = true;
            }
            assert!(!matches!(res.outcomes[0], QwenBatchTaskOutcome::Failed(_)));
            assert!(!matches!(res.outcomes[1], QwenBatchTaskOutcome::Failed(_)));
        } else if !a_done {
            match task_a
                .step(&mut model, StepBudget::Tokens(4), &|| false, &|| false, &mut |_, _| {}, &mut |t| out_a.push(t), None)
                .unwrap()
            {
                StepOutcome::Done => a_done = true,
                StepOutcome::Yield { .. } | StepOutcome::NeedPagedPreempt => {}
            }
        } else {
            match task_b
                .step(&mut model, StepBudget::Tokens(4), &|| false, &|| false, &mut |_, _| {}, &mut |t| out_b.push(t), None)
                .unwrap()
            {
                StepOutcome::Done => b_done = true,
                StepOutcome::Yield { .. } | StepOutcome::NeedPagedPreempt => {}
            }
        }
    }
    assert!(e2_rounds >= 2, "expected multiple E2 batch rounds, got {e2_rounds}");
    assert_eq!(out_a, solo_a, "E2 slot 0 speculative output must match Solo exactly");
    assert_eq!(out_b, solo_b, "E2 slot 1 speculative output must match Solo exactly");
    eprintln!("PASS [1] E2 speculative parity + E2->E1 transition ({e2_rounds} rounds, A={} B={})", out_a.len(), out_b.len());

    // 2. Full-batch PLE failure (`ROW_READ_REFUSED`) aborts both slots cleanly and clears batch_pending_mask.
    model.release_slot(0).unwrap();
    model.release_slot(1).unwrap();
    let mut task_a = model
        .start_task_on_slot(0, &prompt_a, 16, &Sampling::GREEDY, 0, true, false)
        .unwrap();
    let mut task_b = model
        .start_task_on_slot(1, &prompt_b, 16, &Sampling::GREEDY, 0, true, false)
        .unwrap();
    let mut tmp_a = Vec::new();
    let mut tmp_b = Vec::new();
    assert!(prefill_to_decode(&mut model, &mut task_a, &mut tmp_a));
    assert!(prefill_to_decode(&mut model, &mut task_b, &mut tmp_b));

    fail_next_e2_ple_for_test(true);
    {
        let mut entries = [
            QwenBatchEntry {
                task: &mut task_a,
                constraint: None,
                cancelled: &|| false,
                on_token: &mut |t| tmp_a.push(t),
            },
            QwenBatchEntry {
                task: &mut task_b,
                constraint: None,
                cancelled: &|| false,
                on_token: &mut |t| tmp_b.push(t),
            },
        ];
        let res = model.step_batch_tasks(&mut entries, 0).unwrap();
        assert!(res.ran_batch);
        assert!(
            matches!(&res.outcomes[0], QwenBatchTaskOutcome::Failed(m) if m.contains(straydog_engine::rows::ROW_READ_REFUSED)),
            "slot 0 must fail with ROW_READ_REFUSED: {:?}",
            res.outcomes[0]
        );
        assert!(
            matches!(&res.outcomes[1], QwenBatchTaskOutcome::Failed(m) if m.contains(straydog_engine::rows::ROW_READ_REFUSED)),
            "slot 1 must fail with ROW_READ_REFUSED: {:?}",
            res.outcomes[1]
        );
    }
    eprintln!("PASS [2] Full-batch PLE failure aborted both slots cleanly");

    // 3. Recovery after full-batch abort + `reset_vram_slot(1)` isolation + `release_slot` reuse + `sync_rope` after image slot.
    model.release_slot(0).unwrap();
    model.release_slot(1).unwrap();
    let mut task_a = model
        .start_task_on_slot(0, &prompt_a, LEN_A, &Sampling::GREEDY, 0, true, false)
        .unwrap();
    let mut task_b = model
        .start_task_on_slot(1, &prompt_b, LEN_B, &Sampling::GREEDY, 0, true, false)
        .unwrap();
    let mut out_a2 = Vec::new();
    let mut out_b2 = Vec::new();
    assert!(prefill_to_decode(&mut model, &mut task_a, &mut out_a2));
    assert!(prefill_to_decode(&mut model, &mut task_b, &mut out_b2));

    // Run 2 E2 rounds after full-batch abort (proves `batch_pending_mask == 0`).
    for r in 0..2 {
        let mut entries = [
            QwenBatchEntry {
                task: &mut task_a,
                constraint: None,
                cancelled: &|| false,
                on_token: &mut |t| out_a2.push(t),
            },
            QwenBatchEntry {
                task: &mut task_b,
                constraint: None,
                cancelled: &|| false,
                on_token: &mut |t| out_b2.push(t),
            },
        ];
        let res = model.step_batch_tasks(&mut entries, r).unwrap();
        assert!(res.ran_batch);
    }

    // Simulate an image span (`rope_delta > 0`) on slot 1 WHILE slot 1 has non-empty history!
    // Switching 1 -> 0 -> 1 pushes non-zero `d.rope_delta > 0` to GPU on `0 -> 1`, then `1 -> 0`
    // MUST clear GPU `d.rope_delta` back to 0 via `sync_rope()` (Claude P2 fix: non-zero GPU round-trip!).
    model.switch_slot(1).unwrap();
    assert!(model.held_slot(1).len() > 4, "slot 1 must have non-empty history so rope_delta > 0");
    model.set_images(vec![ImageSpan {
        start: 0,
        grid: (2, 2),
        rows: std::sync::Arc::new(Vec::new()),
    }]);
    model.switch_slot(0).unwrap();
    model.switch_slot(1).unwrap(); // sync_rope() pushes `rope_delta > 0` to GPU!
    model.switch_slot(0).unwrap(); // sync_rope() MUST push `rope_delta == 0` back to GPU!
    model.reset_vram_slot(1).unwrap();

    // Finish slot 0 on E1 and verify zero corruption from resetting slot 1 or touching image rope_delta.
    while !matches!(
        task_a
            .step(&mut model, StepBudget::Tokens(8), &|| false, &|| false, &mut |_, _| {}, &mut |t| out_a2.push(t), None)
            .unwrap(),
        StepOutcome::Done
    ) {}
    assert_eq!(out_a2, solo_a, "slot 0 must remain intact after reset_vram_slot(1) and image rope_delta sync");

    // 3c. Heterogeneous sampling mix (`top_p` + `top_k` + `presence_penalty`) & variable row-cap transitions.
    model.release_slot(0).unwrap();
    model.release_slot(1).unwrap();
    let samp_topp = Sampling { temperature: 0.7, top_k: 0, top_p: 0.9, min_p: 0.0, presence_penalty: 0.0 };
    let samp_topk_pen = Sampling { temperature: 0.7, top_k: 40, top_p: 1.0, min_p: 0.0, presence_penalty: 0.5 };
    let mut task_p = model
        .start_task_on_slot(0, &prompt_a, 18, &samp_topp, 42, true, false)
        .unwrap();
    let mut task_k = model
        .start_task_on_slot(1, &prompt_b, 18, &samp_topk_pen, 99, true, false)
        .unwrap();
    let mut out_p = Vec::new();
    let mut out_k = Vec::new();
    assert!(prefill_to_decode(&mut model, &mut task_p, &mut out_p));
    assert!(prefill_to_decode(&mut model, &mut task_k, &mut out_k));
    for r in 0..4 {
        let mut entries = [
            QwenBatchEntry {
                task: &mut task_p,
                constraint: None,
                cancelled: &|| false,
                on_token: &mut |t| out_p.push(t),
            },
            QwenBatchEntry {
                task: &mut task_k,
                constraint: None,
                cancelled: &|| false,
                on_token: &mut |t| out_k.push(t),
            },
        ];
        let res = model.step_batch_tasks(&mut entries, r % 2).unwrap();
        if !res.ran_batch {
            break;
        }
        assert!(!matches!(res.outcomes[0], QwenBatchTaskOutcome::Failed(_)));
        assert!(!matches!(res.outcomes[1], QwenBatchTaskOutcome::Failed(_)));
    }
    assert!(out_p.len() >= 4 && out_k.len() >= 4, "heterogeneous TopZ+penalty E2 batch must produce tokens");
    eprintln!("PASS [3c] Heterogeneous sampler mix (top_p + top_k/penalty) succeeded (p={}, k={})", out_p.len(), out_k.len());

    // 4. Single-slot non-fatal sampling failure (exhausted constraint on slot 0) aborts slot 0 ONLY
    //    while sibling slot 1 commits cleanly and finishes matching Solo B!
    model.release_slot(0).unwrap();
    model.release_slot(1).unwrap();
    let mut task_bad = model
        .start_task_on_slot(0, &prompt_a, 16, &Sampling::GREEDY, 0, true, false)
        .unwrap();
    let mut task_ok = model
        .start_task_on_slot(1, &prompt_b, LEN_B, &Sampling::GREEDY, 0, true, false)
        .unwrap();
    let mut bad_out = Vec::new();
    let mut ok_out = Vec::new();
    assert!(prefill_to_decode(&mut model, &mut task_bad, &mut bad_out));
    assert!(prefill_to_decode(&mut model, &mut task_ok, &mut ok_out));
    let mut dead_constraint = straydog_engine::constraint::Constraint::from_request(
        &straydog_engine::pyjson::parse(r#"{"alternatives":[{"prefix":"ZXQ_IMPOSSIBLE_98765"}]}"#).unwrap(),
        text.token_bytes(),
        &straydog_engine::model::END_TOKENS,
        false,
    )
    .unwrap()
    .unwrap();
    // Ban every token matching the prefix so `allows(tok)` is false for the entire vocabulary ->
    // `accept_rows` deterministically returns non-fatal `"Straydog's constraint left no token to choose"`.
    let allowed: Vec<u32> = (0..248_320u32).filter(|&t| dead_constraint.allows(t)).collect();
    for tok in allowed {
        dead_constraint.ban(tok, 100);
    }
    {
        let mut entries = [
            QwenBatchEntry {
                task: &mut task_bad,
                constraint: Some(&mut dead_constraint),
                cancelled: &|| false,
                on_token: &mut |t| bad_out.push(t),
            },
            QwenBatchEntry {
                task: &mut task_ok,
                constraint: None,
                cancelled: &|| false,
                on_token: &mut |t| ok_out.push(t),
            },
        ];
        let res = model.step_batch_tasks(&mut entries, 0).unwrap();
        assert!(res.ran_batch);
        assert!(
            matches!(&res.outcomes[0], QwenBatchTaskOutcome::Failed(m) if m.contains("constraint left no token to choose")),
            "slot 0 must fail non-fatally with constraint error: {:?}",
            res.outcomes[0]
        );
        assert!(
            matches!(&res.outcomes[1], QwenBatchTaskOutcome::Continue | QwenBatchTaskOutcome::Done),
            "sibling slot 1 must commit cleanly despite slot 0 abort: {:?}",
            res.outcomes[1]
        );
    }
    while !matches!(
        task_ok
            .step(&mut model, StepBudget::Tokens(8), &|| false, &|| false, &mut |_, _| {}, &mut |t| ok_out.push(t), None)
            .unwrap(),
        StepOutcome::Done
    ) {}
    assert_eq!(ok_out, solo_b, "sibling slot 1 must match Solo B after slot 0 single-slot abort");
    eprintln!("PASS [3b] Single-slot constraint abort isolated cleanly while sibling slot 1 matched Solo B");

    // Reuse released slot 1 for brand-new prompt C and verify zero residual DeltaNet/PLE/DFlash2 state.
    model.release_slot(1).unwrap();
    let mut task_c = model
        .start_task_on_slot(1, &prompt_c, LEN_C, &Sampling::GREEDY, 0, true, false)
        .unwrap();
    let mut out_c = Vec::new();
    while !matches!(
        task_c
            .step(&mut model, StepBudget::Tokens(8), &|| false, &|| false, &mut |_, _| {}, &mut |t| out_c.push(t), None)
            .unwrap(),
        StepOutcome::Done
    ) {}
    assert_eq!(out_c, solo_c, "reused slot 1 after release_slot must match Solo C exactly");
    eprintln!("PASS [3] Recovery + slot isolation + image sync_rope + release_slot reuse verified");
}

#[test]
fn e2_plain_parity_and_e2_to_e1_transition() {
    let Some((mut model, text)) = open_qwen_e2_model(0) else {
        return;
    };
    assert!(model.supports_e2_batch(), "resident Qwen Plain with Fixed(2) must activate E2");

    let prompt_a = encode_chat(&text, PROMPT_A);
    let prompt_b = encode_chat(&text, PROMPT_B);
    const LEN_A: usize = 12;
    const LEN_B: usize = 24;

    let solo_a = run_solo_greedy(&mut model, &prompt_a, LEN_A);
    let solo_b = run_solo_greedy(&mut model, &prompt_b, LEN_B);

    model.release_slot(0).unwrap();
    model.release_slot(1).unwrap();
    let mut task_a = model
        .start_task_on_slot(0, &prompt_a, LEN_A, &Sampling::GREEDY, 0, true, false)
        .unwrap();
    let mut task_b = model
        .start_task_on_slot(1, &prompt_b, LEN_B, &Sampling::GREEDY, 0, true, false)
        .unwrap();
    let mut out_a = Vec::new();
    let mut out_b = Vec::new();
    assert!(prefill_to_decode(&mut model, &mut task_a, &mut out_a));
    assert!(prefill_to_decode(&mut model, &mut task_b, &mut out_b));

    let mut a_done = false;
    let mut b_done = false;
    let mut e2_rounds = 0usize;
    let mut fallback_seen = false;
    while !a_done || !b_done {
        if !a_done && !b_done {
            let mut entries = [
                QwenBatchEntry {
                    task: &mut task_a,
                    constraint: None,
                    cancelled: &|| false,
                    on_token: &mut |t| out_a.push(t),
                },
                QwenBatchEntry {
                    task: &mut task_b,
                    constraint: None,
                    cancelled: &|| false,
                    on_token: &mut |t| out_b.push(t),
                },
            ];
            // Start with `rr_cursor = 1` so B emits BEFORE A hits `max_new`, exercising `pending_emitted = true` E2 -> E1 fallback!
            let res = model.step_batch_tasks(&mut entries, 1).unwrap();
            if res.ran_batch {
                e2_rounds += 1;
            } else {
                fallback_seen = true;
            }
            if matches!(res.outcomes[0], QwenBatchTaskOutcome::Done) {
                a_done = true;
            }
            if matches!(res.outcomes[1], QwenBatchTaskOutcome::Done) {
                b_done = true;
            }
        } else if !a_done {
            match task_a
                .step(&mut model, StepBudget::Tokens(4), &|| false, &|| false, &mut |_, _| {}, &mut |t| out_a.push(t), None)
                .unwrap()
            {
                StepOutcome::Done => a_done = true,
                StepOutcome::Yield { .. } | StepOutcome::NeedPagedPreempt => {}
            }
        } else {
            match task_b
                .step(&mut model, StepBudget::Tokens(4), &|| false, &|| false, &mut |_, _| {}, &mut |t| out_b.push(t), None)
                .unwrap()
            {
                StepOutcome::Done => b_done = true,
                StepOutcome::Yield { .. } | StepOutcome::NeedPagedPreempt => {}
            }
        }
    }
    assert!(e2_rounds >= 8, "expected Plain E2 rounds, got {e2_rounds}");
    assert!(fallback_seen, "expected Plain E2->E1 pre-emit fallback when A hit max_new after B emitted");
    assert_eq!(out_a, solo_a, "Plain E2 slot 0 must match Solo A (zero double-emit/drop)");
    assert_eq!(out_b, solo_b, "Plain E2 slot 1 must match Solo B after pending_emitted E2->E1 fallback");
    eprintln!("PASS [4] Plain E2 parity + pending_emitted E2->E1 fallback ({e2_rounds} rounds)");
}

#[test]
fn e2_64row_8slot_parity_and_same_bucket_seat_mutation() {
    let Some((mut model, text)) =
        open_qwen_e2_model_with_parallel(straydog_engine::dflash2::MAX_DRAFTS, ParallelMode::Fixed(8))
    else {
        return;
    };
    assert!(
        model.supports_e2_batch() && model.vram_slots() >= 8,
        "8-slot Qwen4 E2 test requires >= 8 VRAM slots (got {})",
        model.vram_slots()
    );

    const PROMPTS: [&str; 8] = [
        PROMPT_A,
        PROMPT_B,
        PROMPT_C,
        "Explain the difference between stack and heap memory allocation in Rust in four short sentences.",
        "Compute the first eight Fibonacci numbers starting from 1, 1 and show their sum.",
        "Describe three key advantages of B-tree indexes over hash indexes in relational databases.",
        "List the planets of the solar system in order from the sun and name the largest one.",
        "Write a four-line explanation of how HTTPS uses asymmetric and symmetric encryption together.",
    ];
    // Staggered generation lengths exercise 8 -> 7 -> 6 -> 5 -> 4 -> 3 -> 2 -> 1 active seats
    // across all B_pad buckets {64, 48, 32, 24, 16}.
    const LENS: [usize; 8] = [56, 48, 44, 36, 32, 28, 20, 16];

    let encoded: Vec<Vec<u32>> = PROMPTS.iter().map(|p| encode_chat(&text, p)).collect();
    let solos: Vec<Vec<u32>> = encoded
        .iter()
        .zip(LENS.iter())
        .map(|(p, &len)| run_solo_greedy(&mut model, p, len))
        .collect();

    // 1. 8-slot 64-row E2 parity across dynamic seat shrinkage.
    for slot in 0..8 {
        model.release_slot(slot).unwrap();
    }
    let mut tasks: Vec<QwenTask> = (0..8)
        .map(|slot| {
            model
                .start_task_on_slot(slot, &encoded[slot], LENS[slot], &Sampling::GREEDY, 0, true, false)
                .unwrap()
        })
        .collect();
    let mut outs: Vec<Vec<u32>> = (0..8).map(|_| Vec::new()).collect();
    let mut done = [false; 8];
    for slot in 0..8 {
        if !prefill_to_decode(&mut model, &mut tasks[slot], &mut outs[slot]) {
            done[slot] = true;
        }
    }

    let mut rounds_8 = 0usize;
    let mut total_rounds = 0usize;
    let mut rr = 0usize;
    while done.iter().any(|&d| !d) {
        let active: Vec<usize> = (0..8).filter(|&i| !done[i]).collect();
        if active.len() >= 2 {
            if active.len() == 8 {
                rounds_8 += 1;
            }
            // Split mutable borrows for active indices via Option extraction.
            let mut held_tasks: Vec<Option<QwenTask>> = tasks.into_iter().map(Some).collect();
            let mut active_tasks: Vec<QwenTask> =
                active.iter().map(|&i| held_tasks[i].take().unwrap()).collect();
            let mut active_outs: Vec<Vec<u32>> = active.iter().map(|_| Vec::new()).collect();
            let res = {
                let mut cbs: Vec<Box<dyn FnMut(u32) + '_>> = active_outs
                    .iter_mut()
                    .map(|out_buf| Box::new(move |tok| out_buf.push(tok)) as Box<dyn FnMut(u32) + '_>)
                    .collect();
                let mut entries: Vec<QwenBatchEntry<'_>> = active_tasks
                    .iter_mut()
                    .zip(cbs.iter_mut())
                    .map(|(task, cb)| QwenBatchEntry {
                        task,
                        constraint: None,
                        cancelled: &|| false,
                        on_token: cb.as_mut(),
                    })
                    .collect();
                model.step_batch_tasks(&mut entries, rr).unwrap()
            };
            assert!(res.ran_batch, "expected E2 batch round for {} active seats", active.len());
            total_rounds += 1;
            rr = (rr + 1) % active.len();
            for ((&idx, outcome), buf) in active.iter().zip(res.outcomes.iter()).zip(active_outs.into_iter()) {
                outs[idx].extend_from_slice(&buf);
                assert!(
                    !matches!(outcome, QwenBatchTaskOutcome::Failed(_)),
                    "E2 slot {idx} failed: {outcome:?}"
                );
                if matches!(outcome, QwenBatchTaskOutcome::Done) {
                    done[idx] = true;
                }
            }
            for (&idx, task) in active.iter().zip(active_tasks.into_iter()) {
                held_tasks[idx] = Some(task);
            }
            tasks = held_tasks.into_iter().map(|t| t.unwrap()).collect();
        } else {
            let idx = active[0];
            match tasks[idx]
                .step(&mut model, StepBudget::Tokens(8), &|| false, &|| false, &mut |_, _| {}, &mut |t| outs[idx].push(t), None)
                .unwrap()
            {
                StepOutcome::Done => done[idx] = true,
                StepOutcome::Yield { .. } | StepOutcome::NeedPagedPreempt => {}
            }
        }
    }
    assert!(rounds_8 >= 2, "expected multiple 8-slot 64-row E2 rounds, got {rounds_8}");
    for slot in 0..8 {
        assert_eq!(outs[slot], solos[slot], "64-row E2 slot {slot} must match Solo bit-for-bit");
    }
    eprintln!("PASS [5] 8-slot 64-row E2 parity ({rounds_8} 8-seat rounds, {total_rounds} total E2 rounds)");

    // 2. Same-B_pad seat-mutation stress (`2 seats -> 8 seats -> 4 seats -> 2 seats` on fixed-grid graphs):
    // verifies zero stale `num_slots` / `total_groups` / `total_pairs` baked into captured graphs.
    for slot in 0..8 {
        model.release_slot(slot).unwrap();
    }
    let mut tasks: Vec<QwenTask> = (0..8)
        .map(|slot| {
            model
                .start_task_on_slot(slot, &encoded[slot], LENS[slot], &Sampling::GREEDY, 0, true, false)
                .unwrap()
        })
        .collect();
    let mut outs: Vec<Vec<u32>> = (0..8).map(|_| Vec::new()).collect();
    let mut done = [false; 8];
    for slot in 0..8 {
        if !prefill_to_decode(&mut model, &mut tasks[slot], &mut outs[slot]) {
            done[slot] = true;
        }
    }
    let patterns: [&[usize]; 7] = [
        &[0, 1],
        &[0, 1, 2, 3, 4, 5, 6],
        &[0, 1, 2, 3, 4, 5, 6, 7],
        &[0, 2, 4],
        &[0, 2, 4, 6],
        &[1, 3, 5, 7],
        &[0, 1],
    ];
    for (step_idx, pat) in patterns.iter().enumerate() {
        let active: Vec<usize> = pat.iter().copied().filter(|&i| !done[i]).collect();
        assert_eq!(
            active.len(),
            pat.len(),
            "seat-mutation step {step_idx} ({pat:?}) must not silently skip finished slots"
        );
        let mut held_tasks: Vec<Option<QwenTask>> = tasks.into_iter().map(Some).collect();
        let mut active_tasks: Vec<QwenTask> = active.iter().map(|&i| held_tasks[i].take().unwrap()).collect();
        let mut active_outs: Vec<Vec<u32>> = active.iter().map(|_| Vec::new()).collect();
        let res = {
            let mut cbs: Vec<Box<dyn FnMut(u32) + '_>> = active_outs
                .iter_mut()
                .map(|out_buf| Box::new(move |tok| out_buf.push(tok)) as Box<dyn FnMut(u32) + '_>)
                .collect();
            let mut entries: Vec<QwenBatchEntry<'_>> = active_tasks
                .iter_mut()
                .zip(cbs.iter_mut())
                .map(|(task, cb)| QwenBatchEntry {
                    task,
                    constraint: None,
                    cancelled: &|| false,
                    on_token: cb.as_mut(),
                })
                .collect();
            model.step_batch_tasks(&mut entries, step_idx % active.len()).unwrap()
        };
        assert!(res.ran_batch, "seat-mutation step {step_idx} ({pat:?}) must run E2 batch");
        for ((&idx, outcome), buf) in active.iter().zip(res.outcomes.iter()).zip(active_outs.into_iter()) {
            outs[idx].extend_from_slice(&buf);
            assert!(!matches!(outcome, QwenBatchTaskOutcome::Failed(_)));
            if matches!(outcome, QwenBatchTaskOutcome::Done) {
                done[idx] = true;
            }
        }
        for (&idx, task) in active.iter().zip(active_tasks.into_iter()) {
            held_tasks[idx] = Some(task);
        }
        tasks = held_tasks.into_iter().map(|t| t.unwrap()).collect();
    }
    // Finish remaining tokens per slot and assert exact parity on all 8 slots.
    for slot in 0..8 {
        while !done[slot] {
            match tasks[slot]
                .step(&mut model, StepBudget::Tokens(8), &|| false, &|| false, &mut |_, _| {}, &mut |t| outs[slot].push(t), None)
                .unwrap()
            {
                StepOutcome::Done => done[slot] = true,
                StepOutcome::Yield { .. } | StepOutcome::NeedPagedPreempt => {}
            }
        }
        assert_eq!(outs[slot], solos[slot], "seat-mutation E2 slot {slot} must match Solo bit-for-bit");
    }
    eprintln!("PASS [6] Same-B_pad fixed-grid seat-mutation parity across 2->8->4->4->2 seats");
}

#[test]
fn qwen4exp_host_park_preempt_and_restore_parity() {
    let Some((mut model, text)) = open_qwen_e2_model_with_parallel(7, ParallelMode::Fixed(6)) else {
        return;
    };
    assert!(model.vram_slots() >= 6, "expected >= 6 SharedPaged VRAM seats, got {}", model.vram_slots());

    // Build 6 distinct ~230-token prompts (1 page each -> init_commit = 2/slot -> 6 slots fit in 16 pages!),
    // with MAX_NEW = 280 so crossing 512 tokens during decode requires 6 * 3 = 18 pages > 16 pages,
    // deterministically triggering real Host Park preemption (including via E2 `step_batch_tasks`),
    // slot reuse, priority restore in `admit_seq` order, Pinned promotion, and 0-ULP Solo parity!
    let base_topics = [
        "Write a detailed technical essay explaining lock-free ring buffers, memory ordering, false sharing, wrap-around arithmetic, and batch producers. Include numbered sections and concrete code-level mechanics.",
        "Write a detailed technical essay explaining PostgreSQL MVCC snapshots, visibility maps, HOT updates, autovacuum freeze horizons, and WAL crash recovery. Include numbered sections and concrete mechanics.",
        "Write a detailed technical essay explaining transonic swept-wing aerodynamics, shock-induced separation, wave drag divergence, supercritical airfoils, and area ruling. Include numbered sections.",
        "Write a detailed technical essay explaining lithium iron phosphate cathode intercalation, phase boundaries, SEI formation, and thermal stability. Include numbered sections and concrete chemistry.",
        "Write a detailed technical essay explaining B-tree vs LSM-tree storage engines, write amplification, leveled compaction, bloom filters, and range scans. Include numbered sections.",
        "Write a detailed technical essay explaining GPU warp scheduling, register file banking, shared memory bank conflicts, coalesced global loads, and occupancy. Include numbered sections.",
    ];
    let encoded: Vec<Vec<u32>> = base_topics
        .iter()
        .enumerate()
        .map(|(i, topic)| {
            let suffix = "\nWrite a comprehensive 1,000-word technical reference chapter covering every topic in extreme depth with code examples and proofs.<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n";
            let suffix_ids = text.encode(suffix).expect("encode suffix");
            let mut body = String::from("<|im_start|>user\n");
            for rep in 0..10 {
                body.push_str(&format!("Context {i}.{rep}: {topic} "));
            }
            let mut ids = text.encode(&body).expect("encode body");
            let keep = 250usize.saturating_sub(suffix_ids.len());
            ids.truncate(keep);
            ids.extend_from_slice(&suffix_ids);
            assert!(
                (244..=254).contains(&ids.len()),
                "prompt {i} length {} must sit right below 1-page (256) boundary",
                ids.len()
            );
            ids
        })
        .collect();
    const MAX_NEW: usize = 520;

    // 1. Collect Solo greedy ground truth for all 6 prompts.
    let mut solos: Vec<Vec<u32>> = Vec::with_capacity(6);
    for (i, prompt) in encoded.iter().enumerate() {
        model.release_slot(0).unwrap();
        let mut out = Vec::new();
        let mut task = model
            .start_task_on_slot(0, prompt, MAX_NEW, &Sampling::GREEDY, 0, true, false)
            .unwrap();
        loop {
            match task
                .step(&mut model, StepBudget::Tokens(64), &|| false, &|| false, &mut |_, _| {}, &mut |t| out.push(t), None)
                .unwrap()
            {
                StepOutcome::Done => break,
                StepOutcome::Yield { .. } | StepOutcome::NeedPagedPreempt => {}
            }
        }
        assert!(out.len() >= 450, "solo prompt {i} stopped too early ({} tokens < 450)", out.len());
        solos.push(out);
    }

    // 2. Shrink pool to 14 pages with 3 GiB Host Park budget: all 6 prompts (~250 tok = 1 page,
    // init_commit = 2 -> 6 * 2 = 12 <= 14, worst_pages = 5 -> 6 * 5 = 30 > 14) admit immediately,
    // slots 3..5 mint ParkTickets, and crossing 512 tokens during E2 batched decode (15+ > 14 pages)
    // guarantees real Host Park preemption + restore + 0-ULP Solo parity!
    model.shrink_paged_kv_pool_for_test(14, 3u64 << 30).unwrap();

    struct LiveEntry {
        req_idx: usize,
        slot: usize,
        admit_seq: u64,
        slab: Option<Box<[u32]>>,
        task: QwenTask,
    }
    struct ParkedEntry {
        live: LiveEntry,
        record: straydog_engine::model::ParkedSlotRecord,
    }

    let mut active: Vec<LiveEntry> = Vec::new();
    let mut parked: Vec<ParkedEntry> = Vec::new();
    let mut pending_reqs: std::collections::VecDeque<usize> = (0..6).collect();
    let mut outs: Vec<Vec<u32>> = vec![Vec::new(); 6];
    let mut preempt_count = 0usize;
    let mut e2_preempt_count = 0usize;
    let mut restore_count = 0usize;
    let mut ticket_count = 0usize;
    let mut defer_restore_until_release = false;

    let mut guard_iters = 0usize;
    while !pending_reqs.is_empty() || !active.is_empty() || !parked.is_empty() {
        guard_iters += 1;
        assert!(guard_iters < 3000, "Host Park parity loop exceeded 3000 iterations");
        if active.is_empty() {
            defer_restore_until_release = false;
        }

        // Priority-restore parked tasks in admit_seq ascending order once survivors release pages.
        parked.sort_by_key(|p| p.live.admit_seq);
        if !defer_restore_until_release {
            while !parked.is_empty() {
                let restored_slot = {
                    let ParkedEntry { live, record } = &mut parked[0];
                    let slab = live.slab.as_deref_mut().expect("parked task must own slab");
                    model.restore_parked_slot(record, slab).unwrap()
                };
                match restored_slot {
                    Some(new_slot) => {
                        let mut p = parked.remove(0);
                        p.live.slot = new_slot;
                        p.live.task.set_slot(new_slot);
                        active.push(p.live);
                        restore_count += 1;
                    }
                    None => break,
                }
            }
        }

        // Admit new pending requests via `acquire_slot` -> `start_task_on_slot`.
        if !defer_restore_until_release {
            while let Some(&req_idx) = pending_reqs.front() {
                let prompt = &encoded[req_idx];
                let slab_bytes = model.required_park_slab_bytes(prompt.len(), MAX_NEW);
                let slab = if slab_bytes > 0 {
                    Some(vec![0u32; (slab_bytes as usize).div_ceil(4)].into_boxed_slice())
                } else {
                    None
                };
                let Some(slot) = model.acquire_slot(prompt, MAX_NEW).unwrap() else {
                    break;
                };
                pending_reqs.pop_front();
                model.switch_slot(slot).unwrap();
                let task = model
                    .start_task_on_slot(slot, prompt, MAX_NEW, &Sampling::GREEDY, 0, true, false)
                    .unwrap();
                let (admit_seq, ticket) = model.slot_admit_info(slot);
                if ticket.is_some() {
                    ticket_count += 1;
                }
                active.push(LiveEntry {
                    req_idx,
                    slot,
                    admit_seq,
                    slab: if ticket.is_some() { slab } else { None },
                    task,
                });
            }
        }

        assert!(!active.is_empty(), "deadlock: active empty while parked/pending non-empty");

        // Advance any task still in Prefill / first-token flush first so all admitted tasks join
        // the concurrent E2 decode pool together (matching `serve_qwen_multi` round-robin fairness).
        let needs_non_e2 = active.iter().position(|e| !e.task.e2_eligible(false, false));

        // Exercise E2 batched decode once all active tasks are E2-ready (testing batch preemption!).
        let e2_ready = active.iter().filter(|e| e.task.e2_eligible(false, false)).count();
        if needs_non_e2.is_none() && e2_ready >= 2 {
            let mut active_outs: Vec<Vec<u32>> = vec![Vec::new(); active.len()];
            let res = {
                let mut cbs: Vec<Box<dyn FnMut(u32) + '_>> = active_outs
                    .iter_mut()
                    .map(|buf| Box::new(move |tok| buf.push(tok)) as Box<dyn FnMut(u32) + '_>)
                    .collect();
                let mut entries: Vec<QwenBatchEntry<'_>> = active
                    .iter_mut()
                    .zip(cbs.iter_mut())
                    .map(|(live, cb)| QwenBatchEntry {
                        task: &mut live.task,
                        constraint: None,
                        cancelled: &|| false,
                        on_token: cb.as_mut(),
                    })
                    .collect();
                let rr = guard_iters % entries.len();
                model.step_batch_tasks(&mut entries, rr).unwrap()
            };
            for (i, buf) in active_outs.into_iter().enumerate() {
                outs[active[i].req_idx].extend_from_slice(&buf);
            }
            for i in (0..active.len()).rev() {
                assert!(!matches!(res.outcomes[i], QwenBatchTaskOutcome::Failed(_)), "E2 failed: {:?}", res.outcomes[i]);
                if matches!(res.outcomes[i], QwenBatchTaskOutcome::Done) {
                    let finished = active.remove(i);
                    model.finish_slot(finished.slot, true).unwrap();
                    defer_restore_until_release = false;
                }
            }
            if res.need_paged_preempt {
                let victim_slot = model
                    .choose_paged_preempt_victim()
                    .expect("E2 NeedPagedPreempt must have a ticket-holding victim");
                let v_pos = active.iter().position(|e| e.slot == victim_slot).unwrap();
                let mut victim = active.remove(v_pos);
                let slab = victim.slab.as_deref_mut().expect("victim must own Host Park slab");
                let record = model.park_slot_to_host(victim_slot, slab).unwrap();
                parked.push(ParkedEntry { live: victim, record });
                preempt_count += 1;
                e2_preempt_count += 1;
                defer_restore_until_release = true;
                continue;
            }
            if res.ran_batch {
                continue;
            }
        }

        // Otherwise step one task (prefill / first-token flush / solo decode).
        let idx = active
            .iter()
            .position(|e| !e.task.e2_eligible(false, false))
            .unwrap_or(0);
        let slot = active[idx].slot;
        let req_idx = active[idx].req_idx;
        model.switch_slot(slot).unwrap();
        let budget = if active[idx].task.phase() == Some(straydog_engine::arch::served::StepPhase::Prefill) {
            StepBudget::Slice { prefill_passes: 1, decode_tokens: 1 }
        } else {
            StepBudget::Tokens(8)
        };
        let outcome = active[idx]
            .task
            .step(&mut model, budget, &|| false, &|| false, &mut |_, _| {}, &mut |t| outs[req_idx].push(t), None)
            .unwrap();
        match outcome {
            StepOutcome::Done => {
                let finished = active.remove(idx);
                model.finish_slot(finished.slot, true).unwrap();
                defer_restore_until_release = false;
            }
            StepOutcome::Yield { .. } => {}
            StepOutcome::NeedPagedPreempt => {
                let victim_slot = model
                    .choose_paged_preempt_victim()
                    .expect("PagedWriteError::Exhausted must have a ticket-holding victim");
                let v_pos = active.iter().position(|e| e.slot == victim_slot).unwrap();
                let mut victim = active.remove(v_pos);
                let slab = victim.slab.as_deref_mut().expect("victim must own Host Park slab");
                let record = model.park_slot_to_host(victim_slot, slab).unwrap();
                parked.push(ParkedEntry { live: victim, record });
                preempt_count += 1;
                defer_restore_until_release = true;
            }
        }
    }

    assert!(ticket_count >= 2, "expected >= 2 overcommit ParkTickets, got {ticket_count}");
    assert!(preempt_count >= 2, "expected >= 2 real GPU Host Park preemptions on 16-page pool, got {preempt_count}");
    assert!(e2_preempt_count >= 1, "expected at least 1 preemption triggered from E2 batch decode");
    assert_eq!(restore_count, preempt_count, "every parked task must be restored cleanly");
    assert_eq!(model.paged_kv_oob_check().unwrap(), 0, "Paged KV OOB sentinel must remain 0");
    assert_eq!(model.paged_kv_host_park_used_bytes(), 0, "all Host Park tickets must be released after completion");
    for i in 0..6 {
        assert_eq!(
            outs[i], solos[i],
            "Host-Parked/restored request {i} must match Solo bit-for-bit (0-ULP parity)"
        );
    }
    eprintln!(
        "PASS [7] Real GPU Host Park preemption ({preempt_count} preempts [{e2_preempt_count} via E2 batch], {restore_count} restores, {ticket_count} tickets) 0-ULP parity across 6 concurrent requests"
    );
}
