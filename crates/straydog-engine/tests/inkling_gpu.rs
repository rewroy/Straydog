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
use straydog_engine::arch::served::Settings;
use straydog_engine::bundle::{Id, INKLING, UNSLOTH};
use straydog_engine::group::SplitMode;
use straydog_engine::sampling::Sampling;
use straydog_engine::text::Text;

fn settings(devices: usize) -> Settings {
    Settings {
        devices: (0..devices).collect(), split_mode: SplitMode::Experts, vram_bytes: vec![28 << 30; devices], context: 8192, batch: 2048,
        host_expert_bytes: None, host_memory_bytes: straydog_engine::host::host_memory_bytes(),
        row_cache_bytes: straydog_engine::rows::DEFAULT_CACHE_BYTES, half_gemm: false,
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
