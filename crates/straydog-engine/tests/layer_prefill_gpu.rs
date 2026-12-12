//! Layer-ordered prefill: the same logits and causal state as the batch order, including checkpoints, MTP and cancellation.
//! Run under the GPU lock with STRAYDOG_LAYER_MODEL, STRAYDOG_DRAFTER and STRAYDOG_REQUIRE_MODEL=1.
#![cfg(any(feature = "hip", feature = "cuda"))]
mod common;

use std::cell::Cell;
use std::path::Path;
use straydog_engine::group::{Group, SplitMode};
use straydog_engine::model::{Model, Settings};
use straydog_engine::sampling::Sampling;
use straydog_engine::text::Text;
use straydog_engine::weights::Weights;

struct Observed { logits: Vec<f32>, token: Option<u32>, state: Vec<String>, batch: u64, order: serde_json::Value }

fn open(root: &Path, drafter: &Path, layer: bool) -> (Model, Text) {
    let (model, text) = open_at(root, drafter, layer, 5.5);
    assert!(model.host_kv);
    (model, text)
}

/// [`open`] at a budget of `gib`, the K/V wherever the budget puts it.
fn open_at(root: &Path, drafter: &Path, layer: bool, gib: f64) -> (Model, Text) {
    let budget = (gib * (1u64 << 30) as f64) as u64;
    let mut group = Group::new(&[0], &[budget], SplitMode::Experts, straydog_engine::shape::QWEN38).unwrap();
    group.configure_gemm(2, true).unwrap();
    let quant = std::env::var("STRAYDOG_LAYER_QUANT").unwrap_or_else(|_| "UD-IQ2_XS".into());
    let id = straydog_engine::bundle::Id::find(Some(straydog_engine::bundle::MODEL), None, &quant).unwrap();
    let weights = Weights::open(root, id, Some(drafter), straydog_engine::host::host_memory_bytes(), &|_, _, _| {}).unwrap();
    let text = Text::new(weights.resources.get("tokenizer.json").unwrap()).unwrap();
    let settings = Settings { context: 262144, state_budget_bytes: 14 << 30, prefill_batch_size: 256,
                              speculative: 3, cpu_threads: 0, row_cache_bytes: None };
    let mut model = Model::new(weights, group, &settings, &|_, _, _| {}).unwrap();
    assert!(model.partial && model.speculative > 0);
    // Keep both arithmetic paths on the GPU during the prompt; decode's ordinary cache still gets restored.
    model.prompt_share(false).unwrap();
    model.layer_prefill(layer);
    (model, text)
}

fn observed(model: &mut Model, tokens: &[u32], keep: bool) -> Observed {
    model.logits_capture = Some(Vec::new());
    let mut emitted = Vec::new();
    model.generate(tokens, 1, &Sampling::GREEDY, 0, &|| false, &mut |_, _| {}, true, keep,
                   &mut |t| emitted.push(t)).unwrap();
    let logits = model.logits_capture.take().unwrap().remove(0);
    Observed { logits, token: emitted.first().copied(), state: model.state_digest().unwrap(),
               batch: model.last_metrics["prefill_batch_rows"].as_u64().unwrap_or(0), order: model.last_metrics.get("prefill_order").cloned().unwrap_or(serde_json::Value::Null) }
}

fn compare(name: &str, a: &Observed, b: &Observed) -> bool {
    assert_eq!(a.logits.len(), b.logits.len());
    let max_a = a.logits.iter().copied().map(f64::from).fold(f64::NEG_INFINITY, f64::max);
    let max_b = b.logits.iter().copied().map(f64::from).fold(f64::NEG_INFINITY, f64::max);
    let za: f64 = a.logits.iter().map(|x| (f64::from(*x) - max_a).exp()).sum();
    let zb: f64 = b.logits.iter().map(|x| (f64::from(*x) - max_b).exp()).sum();
    let mut max_abs = 0f64;
    let (mut diff, mut norm, mut kl) = (0f64, 0f64, 0f64);
    for (&x, &y) in a.logits.iter().zip(&b.logits) {
        assert!(x.is_finite() && y.is_finite());
        let (x, y) = (f64::from(x), f64::from(y));
        max_abs = max_abs.max((x - y).abs()); diff += (x - y).powi(2); norm += x * x;
        let logp = x - max_a - za.ln();
        let logq = y - max_b - zb.ln();
        kl += logp.exp() * (logp - logq);
    }
    let bitwise = a.logits.iter().zip(&b.logits).all(|(x, y)| x.to_bits() == y.to_bits());
    eprintln!("{}", serde_json::json!({"case":name,"bitwise":bitwise,"max_abs":max_abs,
        "relative_l2":(diff/norm.max(1e-30)).sqrt(),"kl":kl,"same_token":a.token==b.token,"same_state":a.state==b.state,
        "batch_a":a.batch,"batch_b":b.batch,"order_a":a.order,"order_b":b.order,
        "state_mismatches":a.state.iter().zip(&b.state).filter(|(x,y)| x!=y).take(16).collect::<Vec<_>>()}));
    a.token == b.token && bitwise && a.state == b.state
}

/// A pass's hidden rows held in VRAM move by device copies where they went to the host and back: the logits, the token and the state are
/// the host round trip's, bit for bit.
#[test]
fn layer_order_rows_held_in_vram_match_the_host_round_trip() {
    let (Some(root), Some(drafter)) = (common::model_env("STRAYDOG_LAYER_MODEL", "the Qwen model bundle directory"),
                                     common::model_env("STRAYDOG_DRAFTER", "the MTP bundle directory")) else { return };
    let mut runs = Vec::new();
    for held in [false, true] {
        let (mut model, text) = open(Path::new(&root), Path::new(&drafter), true);
        model.layer_rows_in_vram(held);
        let line = "A printed source lets readers compare the same words, check the evidence, and correct errors in the next edition. ";
        let mut plain = text.encode(&line.repeat(140)).unwrap();
        plain.truncate(1025);
        runs.push(observed(&mut model, &plain, false));
        assert_eq!(model.last_metrics["prefill_order"], "layer", "the candidate fell back");
        assert_eq!(model.last_metrics.get("prefill_rows_vram").is_some(), held, "{:?}", model.last_metrics.get("prefill_rows_host_reason"));
    }
    assert!(compare("rows held in VRAM against the host round trip", &runs[0], &runs[1]));
}

/// A pass's hidden rows that stay on the host and move to and from a ring of two chunk slots in VRAM beside the compute give the host round
/// trip's logits, token and state, bit for bit (the same kernels, chunks and order of the device stream's work; only where the rows wait
/// between layers differs). Where the layer-order batch is narrower than the prompt, the ring is fed from the host slot by slot, layer by layer.
/// The ring's room may narrow its pass's batch (a CUDA build's at 5.5 GiB: 704 rows where the round trip's took 1,024), and a pass's sums
/// depend on its width: the round trip is held to the ring's width.
#[test]
fn layer_order_rows_moved_beside_the_compute_match_the_host_round_trip() {
    let (Some(root), Some(drafter)) = (common::model_env("STRAYDOG_LAYER_MODEL", "the Qwen model bundle directory"),
                                     common::model_env("STRAYDOG_DRAFTER", "the MTP bundle directory")) else { return };
    let mut runs: Vec<Observed> = Vec::new();
    for overlapped in [true, false] {
        let (mut model, text) = open(Path::new(&root), Path::new(&drafter), true);
        model.layer_batch_at_most(runs.first().map_or(u64::MAX, |ring| ring.batch));
        // (on the host either way: the comparison is the two ways of moving them)
        model.layer_rows_in_vram(false);
        model.layer_rows_overlapped(overlapped);
        let line = "A printed source lets readers compare the same words, check the evidence, and correct errors in the next edition. ";
        let mut plain = text.encode(&line.repeat(140)).unwrap();
        plain.truncate(1025);
        runs.push(observed(&mut model, &plain, false));
        assert_eq!(model.last_metrics["prefill_order"], "layer", "the candidate fell back");
        assert_eq!(model.last_metrics.get("prefill_rows_overlap").is_some(), overlapped,
                   "{:?}", model.last_metrics.get("prefill_rows_overlap_reason"));
        assert!(model.last_metrics.get("prefill_rows_vram").is_none());
        if overlapped {
            assert!(model.last_metrics["prefill_rows_up_bytes"].as_f64().unwrap() > 0.0);
            assert!(model.last_metrics["prefill_rows_down_bytes"].as_f64().unwrap() > 0.0);
        }
    }
    assert!(compare("rows moved beside the compute against the host round trip", &runs[1], &runs[0]));
}

/// The MTP prologue's rows handed to the MTP layer on the device give the host round trip's logits, token and state (the MTP layer's K/V
/// among it), bit for bit, for a first prompt and for the next one.
#[test]
fn the_mtp_prologue_on_the_device_matches_the_host_round_trip() {
    let (Some(root), Some(drafter)) = (common::model_env("STRAYDOG_LAYER_MODEL", "the Qwen model bundle directory"),
                                     common::model_env("STRAYDOG_DRAFTER", "the MTP bundle directory")) else { return };
    let mut runs = Vec::new();
    for on in [false, true] {
        let (mut model, text) = open(Path::new(&root), Path::new(&drafter), true);
        model.layer_rows_in_vram(false);
        model.layer_rows_overlapped(true);
        model.mtp_prologue_on_device(on);
        for line in ["A printed source lets readers compare the same words, check the evidence, and correct errors in the next edition. ",
                     "Field notes from the river survey record the depth, the current and the colour of the water at every bend. "] {
            let mut plain = text.encode(&line.repeat(140)).unwrap();
            plain.truncate(1025);
            runs.push(observed(&mut model, &plain, false));
            assert_eq!(model.last_metrics["prefill_order"], "layer", "the candidate fell back");
            assert!(model.last_metrics.get("prefill_rows_overlap").is_some(), "{:?}", model.last_metrics.get("prefill_rows_overlap_reason"));
        }
    }
    assert!(compare("MTP prologue on the device, first prompt", &runs[0], &runs[2]));
    assert!(compare("MTP prologue on the device, second prompt", &runs[1], &runs[3]));
}

#[test]
fn layer_order_preserves_logits_checkpoints_and_cancelled_prefixes() {
    let (Some(root), Some(drafter)) = (common::model_env("STRAYDOG_LAYER_MODEL", "the Qwen model bundle directory"),
                                     common::model_env("STRAYDOG_DRAFTER", "the MTP bundle directory")) else { return };
    let mut runs = Vec::new();
    for layer in [false, true] {
        let (mut model, text) = open(Path::new(&root), Path::new(&drafter), layer);
        let line = "A printed source lets readers compare the same words, check the evidence, and correct errors in the next edition. ";
        let body = line.repeat(140);
        let mut plain = text.encode(&body).unwrap();
        plain.truncate(1025); // not a multiple of either temporary batch size
        assert_eq!(plain.len(), 1025);
        let mut cases = vec![observed(&mut model, &plain, false)];
        if layer { assert_eq!(model.last_metrics["prefill_order"], "layer", "the candidate fell back"); }
        model.reset().unwrap();
        let system = format!("<|im_start|>system\n{}<|im_end|>\n", line.repeat(170));
        assert!(text.encode(&system).unwrap().len() >= 2048);
        let first = format!("{system}<|im_start|>user\n{} What is the capital of France?<|im_end|>\n<|im_start|>assistant\n", line.repeat(40));
        let follow = format!("{first}Paris.<|im_end|>\n<|im_start|>user\nAnd of Japan?<|im_end|>\n<|im_start|>assistant\n");
        cases.push(observed(&mut model, &text.encode(&first).unwrap(), true));
        cases.push(observed(&mut model, &text.encode(&follow).unwrap(), true));
        assert!(model.last_metrics["cached_tokens"].as_u64().unwrap() > 2048, "the follow-up did not restore a checkpoint");
        model.reset().unwrap();
        let cancelled = Cell::new(false);
        model.generate(&plain, 1, &Sampling::GREEDY, 0, &|| cancelled.get(),
                       &mut |_, _| cancelled.set(true), true, false, &mut |_| {}).unwrap();
        assert!(cancelled.get() && !model.history.is_empty());
        // resume deliberately leaves at least one token to run: continue the cancelled prefix, rather than repeat it whole.
        let continued = [plain.clone(), plain[..512].to_vec()].concat();
        cases.push(observed(&mut model, &continued, false));
        assert_eq!(model.last_metrics["cached_tokens"].as_u64().unwrap(), plain.len() as u64);
        runs.push(cases);
    }
    if let Some(path) = std::env::var_os("STRAYDOG_LAYER_REPORT") {
        let report: Vec<Vec<_>> = runs.iter().map(|cases| cases.iter().map(|case| serde_json::json!({
            "logits":case.logits,"token":case.token,"state":case.state,"batch":case.batch,"order":case.order,
        })).collect()).collect();
        serde_json::to_writer(std::fs::File::create(path).unwrap(), &report).unwrap();
    }
    let mut exact = true;
    for (i, name) in ["odd-sized prompt", "root and turn checkpoint", "checkpoint continuation", "cancelled prefix continuation"].iter().enumerate() {
        exact &= compare(name, &runs[0][i], &runs[1][i]);
    }
    assert!(runs[0].iter().zip(&runs[1]).all(|(a,b)|a.token==b.token), "a first token changed");
    // A pass's sums depend on its rows on both backends (2048 batch-order rows against 512 layer-order ones: max_abs 1.2-1.6, KL at most
    // 0.0035, the same tokens, on an R9700 and an RTX card alike), and a later case goes on from an earlier one's state: the comparison is
    // to the bit only where every case ran at one width. The same width's strict check is layer_prefill_diagnostics'
    // fixed_width_and_layer_order (prefill-observer).
    let widths_match = runs[0].iter().zip(&runs[1]).all(|(a, b)| a.batch == b.batch);
    if !widths_match || std::env::var("STRAYDOG_LAYER_REPORT_ONLY").as_deref() == Ok("1") {
        eprintln!("different-width comparison reported: exact={exact}; matched-width strict validation is required separately");
    } else {
        assert!(exact, "inspect all reported logit and state differences before accepting");
    }
}

/// A layer-order pass after replies have filled the expert slots borrows only the VRAM it takes from the pool: the slots keep the experts that
/// score highest through it, the replies after it decode from them, and a second pass lends and takes back the pool again. Its first token is
/// the batch order's and its logits within the batch widths' difference (KL at most 0.0035 where the widths differ, as the test above says).
/// At 12 GiB, where the pool holds more than a pass takes (at the other tests' 5.5 GiB, 368 slots, the pass takes the whole pool).
#[test]
fn a_layer_order_pass_keeps_the_experts_the_replies_put_in_the_slots() {
    let (Some(root), Some(drafter)) = (common::model_env("STRAYDOG_LAYER_MODEL", "the Qwen model bundle directory"),
                                     common::model_env("STRAYDOG_DRAFTER", "the MTP bundle directory")) else { return };
    let line = "A printed source lets readers compare the same words, check the evidence, and correct errors in the next edition. ";
    let mut runs = Vec::new();
    for layer in [true, false] {
        let (mut model, text) = open_at(Path::new(&root), Path::new(&drafter), layer, 12.0);
        let warm = text.encode("<|im_start|>user\nWrite a short note on why printed books carry errata.<|im_end|>\n<|im_start|>assistant\n").unwrap();
        let mut replied = Vec::new();
        model.generate(&warm, 64, &Sampling::GREEDY, 0, &|| false, &mut |_, _| {}, true, false, &mut |t| replied.push(t)).unwrap();
        let (slots, held) = model.slot_counts();
        assert!(held > 0, "the replies filled none of the {slots} slots");
        let mut plain = text.encode(&line.repeat(140)).unwrap();
        plain.truncate(1025);
        runs.push(observed(&mut model, &plain, false));
        if layer {
            assert_eq!(model.last_metrics["prefill_order"], "layer", "the candidate fell back");
            let kept = model.last_metrics["prefill_slots_kept"].as_u64().unwrap_or(0);
            eprintln!("slots {slots}, held after the replies {held}, kept through the pass {kept}");
            assert!(kept > 0, "the pool was let go whole ({slots} slots, {held} held)");
            // (the reply after the pass decodes from the slots it kept, and a second pass lends the pool and takes it back again)
            let mut after = Vec::new();
            model.generate(&plain, 24, &Sampling::GREEDY, 0, &|| false, &mut |_, _| {}, true, false, &mut |t| after.push(t)).unwrap();
            assert_eq!(after.len(), 24, "the reply after the pass stopped early");
            let again = observed(&mut model, &plain, false);
            assert_eq!(again.token, runs[0].token, "a second pass's first token changed");
            assert!(model.last_metrics["prefill_slots_kept"].as_u64().unwrap_or(0) > 0, "the second pass let the pool go whole");
        }
    }
    let (a, b) = (&runs[0], &runs[1]);
    assert_eq!(a.token, b.token, "the first token changed");
    let max_a = a.logits.iter().copied().map(f64::from).fold(f64::NEG_INFINITY, f64::max);
    let max_b = b.logits.iter().copied().map(f64::from).fold(f64::NEG_INFINITY, f64::max);
    let za: f64 = a.logits.iter().map(|x| (f64::from(*x) - max_a).exp()).sum::<f64>().ln();
    let zb: f64 = b.logits.iter().map(|x| (f64::from(*x) - max_b).exp()).sum::<f64>().ln();
    let kl: f64 = a.logits.iter().zip(&b.logits).map(|(&x, &y)| {
        let (p, q) = (f64::from(x) - max_a - za, f64::from(y) - max_b - zb);
        p.exp() * (p - q)
    }).sum();
    eprintln!("{}", serde_json::json!({"kl": kl, "batch_a": a.batch, "batch_b": b.batch, "bitwise": a.logits.iter().zip(&b.logits).all(|(x, y)| x.to_bits() == y.to_bits())}));
    assert!(kl <= 0.0035, "KL {kl} between the layer order with the slots kept and the batch order");
}

/// A layer-order pass whose layer's banks fail to load mid-pass (as Windows' working-set quota refused a read of them, with the layers before it
/// queued and the rows moving beside the compute) ends the request with that error and leaves the model whole: no restore failure, the reset the
/// worker runs after a failed request succeeds, and the same prompt read again gives the logits, token and state of a model that never failed,
/// bit for bit. Early in the pass and late in it.
#[test]
fn a_failed_bank_load_in_a_layer_order_pass_leaves_the_model_whole() {
    let (Some(root), Some(drafter)) = (common::model_env("STRAYDOG_LAYER_MODEL", "the Qwen model bundle directory"),
                                     common::model_env("STRAYDOG_DRAFTER", "the MTP bundle directory")) else { return };
    let line = "A printed source lets readers compare the same words, check the evidence, and correct errors in the next edition. ";
    let open_moving = || {
        let (mut model, text) = open(Path::new(&root), Path::new(&drafter), true);
        model.layer_rows_in_vram(false);
        model.layer_rows_overlapped(true);
        (model, text)
    };
    let (mut clean, text) = open_moving();
    let mut plain = text.encode(&line.repeat(140)).unwrap();
    plain.truncate(1025);
    let expected = observed(&mut clean, &plain, false);
    assert_eq!(clean.last_metrics["prefill_order"], "layer", "the candidate fell back");
    assert!(clean.last_metrics.get("prefill_rows_overlap").is_some(), "{:?}", clean.last_metrics.get("prefill_rows_overlap_reason"));
    drop(clean);
    for loads in [2u64, 30] {
        let (mut model, _) = open_moving();
        straydog_engine::model::fail_layer_bank_after(loads);
        let failed = model.generate(&plain, 1, &Sampling::GREEDY, 0, &|| false, &mut |_, _| {}, true, false, &mut |_| {});
        straydog_engine::model::fail_layer_bank_after(u64::MAX);
        let error = failed.expect_err("the pass went on past a failed bank load");
        eprintln!("{}", serde_json::json!({"case":"failed bank load","after_loads":loads,"error":error,
            "order":model.last_metrics.get("prefill_order"),"overlap":model.last_metrics.get("prefill_rows_overlap")}));
        assert!(error.contains("an injected failure"), "{error}");
        assert!(!error.contains("restoring layer prefill failed"), "{error}");
        // (as the worker does after a failed request, before it takes another)
        model.reset().expect("the reset after the failed request");
        let again = observed(&mut model, &plain, false);
        assert!(compare(&format!("read again after a failed bank load ({loads} loads in) against a model that never failed"), &expected, &again));
    }
}
