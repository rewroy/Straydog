//! Qwen4-35B-A3B's DFlash2 drafter is accepted as its card says (greedy, block 8: 5.8 tokens a pass on GSM8K, 4.9 on HumanEval) when it is
//! fed what it was trained on: a tapped layer's feature is the next layer's attention input (its hyperconnection's mix of the normed
//! streams, `DFlash2Shape::next_input`). Fed the mean of the tapped layers' output streams instead, as Straydog fed it from 2026-12-06 to
//! 2026-12-09, it drafted on and was accepted at 3.9 tokens a pass on step-by-step math at seven drafts (2.9 under the width policy on
//! this test's reply), and nothing failed.
//!
//! cargo test --release --features hip -p straydog-engine --test dflash2_accept_gpu, with STRAYDOG_MODEL naming Qwen4-35B-A3B's
//! UD-Q4_K_XL bundle directory and STRAYDOG_DRAFTER its DFlash2 drafter's directory; two GPUs of 30 GiB, under the GPU lock. The model is
//! placed as a server places it on two such GPUs (fully resident, every layer split between them).
#![cfg(any(feature = "hip", feature = "cuda"))]

mod common;

use std::path::PathBuf;

use straydog_engine::group::{Group, SplitMode};
use straydog_engine::model::{Model, Settings};
use straydog_engine::sampling::Sampling;
use straydog_engine::text::Text;
use straydog_engine::weights::Weights;

/// Step-by-step arithmetic: what the drafter's card measures best (GSM8K), and the text where a wrong feature shows most.
const PROBLEMS: &str = "Problem 1. A bakery sells muffins for $3 each and cookies for $1.50 each. On Monday it sold 42 muffins and 68 cookies. \
On Tuesday it sold twice as many muffins as on Monday and 20 fewer cookies. How much money did the bakery make on the two days together?
Problem 2. Maria reads 18 pages of her book every weekday and 30 pages on each day of the weekend. Her book has 420 pages. How many full \
weeks does she need to finish it, and how many pages are left for the week after?
Problem 3. A train leaves at 9:40 and travels 210 km at an average speed of 84 km/h. It then waits 25 minutes and travels another 96 km \
at 72 km/h. At what time does it arrive?

Solve each problem above step by step, one after the other, showing every calculation.";

/// Tokens a pass the reply must reach under the width policy: between the output streams' mean (2.88 on this reply) and the next
/// layer's input (4.30), measured on 2x R9700.
const LEAST_TOKENS_A_PASS: f64 = 3.5;

#[test]
fn qwen4_dflash2_drafts_are_accepted_as_its_card_says() {
    let (Some(root), Some(drafter)) = (common::model_env("STRAYDOG_MODEL", "Qwen4-35B-A3B's UD-Q4_K_XL bundle directory"),
                                       common::model_env("STRAYDOG_DRAFTER", "Qwen4-35B-A3B's DFlash2 drafter directory")) else { return };
    let root = PathBuf::from(root);
    let bundle = straydog_engine::bundle::Id::find(Some(straydog_engine::bundle::QWEN4), None, "UD-Q4_K_XL").unwrap();
    let mut weights = Weights::open(&root, bundle, Some(&PathBuf::from(drafter)), straydog_engine::host::host_memory_bytes(), &|_, _, _| {})
        .unwrap();
    assert!(weights.dflash2, "the drafter directory must hold Qwen4-35B-A3B's DFlash2 drafter");
    let trees = root.join(".straydog");
    if trees.is_dir() {
        weights.open_trees(&trees).unwrap();
    }
    // (the chat template's user turn and the assistant's header, thinking off)
    let text = Text::new(weights.resources.get("tokenizer.json").unwrap()).unwrap();
    let mut prompt = vec![248045, 846, 198];
    prompt.extend(text.encode(PROBLEMS).unwrap());
    prompt.extend([248046, 198, 248045, 74455, 198, 248068, 271, 248069, 271]);
    let budget = 30u64 << 30;
    let mut group = Group::new(&[0, 1], &[budget, budget], SplitMode::Experts, weights.shape).unwrap();
    group.configure_gemm(2, true).unwrap();
    let settings = Settings { context: 32768, state_budget_bytes: 14 << 30, prefill_batch_size: straydog_engine::model::DERIVED_BATCH,
                              speculative: straydog_engine::dflash2::MAX_DRAFTS, cpu_threads: 0, row_cache_bytes: None };
    let mut model = Model::new(weights, group, &settings, &|_, _, _| {}).unwrap();
    assert!(!model.partial, "the model must be fully resident on the two GPUs");
    const NEW: usize = 400;
    let mut tokens = Vec::new();
    model.generate(&prompt, NEW, &Sampling::GREEDY, 0, &|| false, &mut |_, _| {}, true, false, &mut |token| tokens.push(token)).unwrap();
    let count = |key: &str| model.last_metrics.get(key).and_then(|value| value.as_u64()).unwrap_or(0);
    let (drafted, accepted, passes) = (count("drafted_tokens"), count("accepted_tokens"), count("speculative_passes"));
    let per_pass = tokens.len() as f64 / passes.max(1) as f64;
    eprintln!("{} tokens in {passes} passes ({per_pass:.2} a pass), {drafted} drafted, {accepted} accepted", tokens.len());
    assert_eq!(tokens.len(), NEW, "the reply's length");
    assert!(per_pass >= LEAST_TOKENS_A_PASS, "{per_pass:.2} tokens a pass: the drafter is not fed what it was trained on");
}
