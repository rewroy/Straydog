//! Qwen3.8's rope positions on real GPUs: the table a batch of a sequence with images reads, and the delta its
//! decode rows read, against each other and against the text path.
//!
//! cargo test -p straydog-engine --features hip --test qwen_vision_gpu -- --test-threads=1, with STRAYDOG_MODEL (a bundle
//! directory), STRAYDOG_QUANT (its quantization) and optionally STRAYDOG_VRAM_GIB; under the GPU lock. STRAYDOG_PROMPT_CPU=0 also
//! checks the table's row to the bit.
#![cfg(any(feature = "hip", feature = "cuda"))]

mod common;

use std::path::PathBuf;
use std::sync::Arc;

use straydog_engine::group::{Group, SplitMode};
use straydog_engine::model::{Model, Settings};
use straydog_engine::qwen_vision::{ImageSpan, VISION_END, VISION_START};

/// Qwen3.8's width, the model this test runs: a merged image token's row.
const ROW: usize = straydog_engine::shape::QWEN38.hidden;
use straydog_engine::sampling::Sampling;
use straydog_engine::text::Text;
use straydog_engine::vision::IMAGE_TOKEN;
use straydog_engine::weights::Weights;

fn open() -> Option<Model> {
    let root = common::model_env("STRAYDOG_MODEL", "the model bundle directory")?;
    let quant = common::model_env("STRAYDOG_QUANT", "the bundle's quantization")?;
    let gib: f64 = std::env::var("STRAYDOG_VRAM_GIB").ok().and_then(|value| value.parse().ok()).unwrap_or(8.5);
    let mut group = Group::new(&[0], &[(gib * (1u64 << 30) as f64) as u64], SplitMode::Experts, straydog_engine::shape::QWEN38).unwrap();
    group.configure_gemm(2, true).unwrap();
    let weights = Weights::open(&PathBuf::from(root), straydog_engine::bundle::Id::find(Some(straydog_engine::bundle::MODEL), None, quant.to_str().unwrap()).unwrap(), None, straydog_engine::host::host_memory_bytes(), &|_, _, _| {}).unwrap();
    let settings = Settings { context: 32768, state_budget_bytes: 14 << 30, prefill_batch_size: 1024, speculative: 0, cpu_threads: 0, row_cache_bytes: None };
    Some(Model::new(weights, group, &settings, &|_, _, _| {}).unwrap())
}

/// A greedy reply from nothing held, with its logits.
fn reply(model: &mut Model, prompt: &[u32], count: usize) -> (Vec<u32>, Vec<Vec<f32>>) {
    model.reset().unwrap();
    model.logits_capture = Some(Vec::new());
    let mut tokens = Vec::new();
    model.generate(prompt, count, &Sampling::GREEDY, 0, &|| false, &mut |_, _| {}, true, false, &mut |token| tokens.push(token)).unwrap();
    (tokens, model.logits_capture.take().unwrap())
}

/// Token ids of ordinary text.
fn text(count: usize, seed: u32) -> Vec<u32> {
    (0..count as u32).map(|index| 1000 + (index * 37 + seed) % 40_000).collect()
}

fn close(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max)
}

/// How far the greatest of `logits` is above the next.
fn margin(logits: &[f32]) -> f32 {
    let (mut first, mut second) = (f32::NEG_INFINITY, f32::NEG_INFINITY);
    for &value in logits {
        if value > first { second = first; first = value; } else if value > second { second = value; }
    }
    first - second
}

#[test]
fn rope_positions_agree_on_every_path() {
    let Some(mut model) = open() else { return };
    let prompt = text(300, 5);
    // (CUDA's first reply after a start is not deterministic: from the second)
    reply(&mut model, &prompt, 4);

    // Text through a table of its own positions: the same kernels' arithmetic, bit for bit (the empty span turns the table on).
    let (plain, plain_logits) = reply(&mut model, &prompt, 4);
    model.set_images(vec![ImageSpan { start: 0, grid: (0, 0), rows: Arc::new(Vec::new()) }]);
    let (table, table_logits) = reply(&mut model, &prompt, 4);
    assert_eq!(table, plain);
    // (to the bit only with the CPU's share of a prompt batch fixed: partly resident, it is learned from the passes' times, and two
    // replies differ in the last bits with or without the table)
    if std::env::var("STRAYDOG_PROMPT_CPU").is_ok_and(|value| value == "0") {
        assert_eq!(table_logits[0], plain_logits[0], "the prompt's last row through the table");
    }
    model.set_images(Vec::new());

    // A sequence with an image: the reply's decode rows (the delta) are what the same tokens in a batch (the table) are.
    let grid = (8, 8);
    let rows: Vec<f32> = (0..64 * ROW).map(|index| ((index * 2_654_435_761usize) % 1000) as f32 / 10_000.0 - 0.05).collect();
    // (a chat's prompt, for a reply that goes on: tokens at random end it at once)
    let tokenizer = Text::new(&std::fs::read(PathBuf::from(std::env::var_os("STRAYDOG_MODEL").unwrap()).join("tokenizer.json")).unwrap()).unwrap();
    let mut prompt = tokenizer.encode("<|im_start|>user\nLook at this picture of static on a screen.\n").unwrap();
    prompt.push(VISION_START);
    let start = prompt.len();
    prompt.extend((0..64u32).map(|offset| IMAGE_TOKEN | (12345 + offset)));
    prompt.push(VISION_END);
    prompt.extend(tokenizer.encode("\nWrite a long poem about the sea, in plain words.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n").unwrap());
    // What a batch's logits and a decode's differ by anyway, on the same text with no image: on HIP (FP16 batches, INT8 decode) 0.32
    // (00c53480) to 0.71. Printed beside the image's: its rows (out of the model's range, as these are) differ by more, 1.19 and 1.26
    // after the first token on v0.1.16 and 00c53480 alike, so it bounds nothing.
    model.set_images(Vec::new());
    let plain_prompt: Vec<u32> = prompt.iter().map(|token| if *token >= IMAGE_TOKEN { 2000 } else { *token }).collect();
    let (plain_tokens, plain_logits) = reply(&mut model, &plain_prompt, 12);
    let mut floor = 0.0f32;
    for kept in [1, 4, 7, 11] {
        let longer: Vec<u32> = plain_prompt.iter().chain(&plain_tokens[..kept]).copied().collect();
        floor = floor.max(close(&reply(&mut model, &longer, 1).1[0], &plain_logits[kept]));
    }
    // What the image's positions do: the same text past it read without their delta. A decode that took the wrong positions would be
    // about that far from the batch, so the batch and the decode must be much closer than that.
    let span = ImageSpan { start, grid, rows: Arc::new(rows) };
    model.set_images(vec![span.clone()]);
    let (tokens, logits) = reply(&mut model, &prompt, 12);
    assert_eq!(tokens.len(), 12);
    let without_delta: Vec<f32> = {
        let text_only: Vec<u32> = prompt.iter().map(|token| if *token >= IMAGE_TOKEN { 2000 } else { *token }).collect();
        model.set_images(Vec::new());
        reply(&mut model, &text_only, 1).1.remove(0)
    };
    let positions_do = close(&without_delta, &logits[0]);
    println!("plain text's batch and decode apart by {floor}; the image's positions move the logits by {positions_do}");
    assert!(positions_do > 0.0);
    model.set_images(vec![span.clone()]);
    for kept in [1, 4, 7, 11] {
        let longer: Vec<u32> = prompt.iter().chain(&tokens[..kept]).copied().collect();
        let (next, next_logits) = reply(&mut model, &longer, 1);
        let apart = close(&next_logits[0], &logits[kept]);
        let lead = margin(&next_logits[0]);
        println!("after {kept} tokens: the batch's logits apart from the decode's by {apart}, its first above its second by {lead}");
        // (logits no further apart than `apart` keep their greatest where it leads by more than twice that; where it leads by less, the two
        // paths' own difference, FP16 batches against INT8 decoding and the CPU's experts where the slots differ, may change it: 9117 against
        // 4034 after the first token once, 1.13 apart, as the slots' scores changed. The positions' bound below holds either way)
        if lead > 2.0 * apart {
            assert_eq!(next[0], tokens[kept], "after {kept} tokens read in a batch");
        } else {
            println!("after {kept} tokens: a near tie ({lead} against twice {apart}), the batch took {} and the decode {}", next[0], tokens[kept]);
        }
        assert!(apart < 0.5 * positions_do, "after {kept}: logits apart by {apart}, the positions' own effect {positions_do}");
    }
}
