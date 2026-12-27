//! Real-GPU E2 continuous slot batching parity & edge-case tests for NemoChonk-Nano-95B.
//!
//! Skipped unless `STRAYDOG_NEMO` points to a local NemoChonk GGUF directory (e.g.
//! `/server/gguf-models/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL`).

mod common;

use std::path::PathBuf;

use straydog_engine::arch::nemochonk::serve::{place, Model};
use straydog_engine::arch::served::{
    BatchForwardSlot, BatchReadPayload, Engines as _, ParallelMode, Settings,
};
use straydog_engine::bundle;
use straydog_engine::group::SplitMode;
use straydog_engine::text::Text;

fn argmax(logits: &[f32]) -> u32 {
    logits
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map(|(i, _)| i as u32)
        .unwrap()
}

fn nemo_bundle_and_data(root: &PathBuf) -> (bundle::Id, PathBuf) {
    let quant = std::env::var("STRAYDOG_NEMO_QUANT").unwrap_or_else(|_| "UD-Q4_K_XL".into());
    let id = bundle::Id::find(Some(bundle::NEMOCHONK), None, &quant)
        .or_else(|_| bundle::register_local(root))
        .expect("resolve NemoChonk bundle");
    let data = std::env::var_os("STRAYDOG_DATA")
        .map(PathBuf::from)
        .unwrap_or_else(|| root.join(".straydog"));
    (id, data)
}

fn nemo_devices() -> (Vec<usize>, Vec<u64>) {
    let devs = match std::env::var("STRAYDOG_NEMO_DEVICES") {
        Ok(s) => s
            .split(',')
            .filter_map(|p| p.trim().parse::<usize>().ok())
            .collect::<Vec<_>>(),
        Err(_) => vec![0, 1],
    };
    let devs = if devs.is_empty() { vec![0, 1] } else { devs };
    let vram_gib = std::env::var("STRAYDOG_NEMO_VRAM_GIB")
        .ok()
        .and_then(|s| s.trim().parse::<u64>().ok())
        .filter(|&g| g >= 8)
        .unwrap_or(30);
    let vram = vec![vram_gib << 30; devs.len()];
    (devs, vram)
}

fn solo_greedy(model: &mut Model, prompt: &[u32], steps: usize) -> Vec<u32> {
    model.engines.select_slot(0).unwrap();
    model.engines.reset_slot(0);
    let mut out = Vec::with_capacity(steps);
    let mut next = argmax(&model.engines.forward(prompt).unwrap());
    out.push(next);
    for _ in 1..steps {
        next = argmax(&model.engines.forward(&[next]).unwrap());
        out.push(next);
    }
    model.engines.reset_slot(0);
    out
}

#[test]
fn e2_batch_parity_mtp_deferred_non_anchor_and_mixed_readback() {
    let Some(root) = common::model_env("STRAYDOG_NEMO", "a NemoChonk-Nano-95B GGUF directory") else {
        return;
    };
    let root = PathBuf::from(root);
    let (id, data) = nemo_bundle_and_data(&root);
    let (devices, vram_bytes) = nemo_devices();
    let is_tp = devices.len() >= 2;
    let settings = Settings {
        devices,
        split_mode: SplitMode::Experts,
        vram_bytes,
        context: 16384,
        batch: 1024,
        host_expert_bytes: None,
        host_memory_bytes: straydog_engine::host::host_memory_bytes(),
        row_cache_bytes: straydog_engine::rows::DEFAULT_CACHE_BYTES,
        half_gemm: true,
        drafts: true,
        draft_max: 3,
        drafter: None,
        mmproj: None,
        lora: Vec::new(),
        parallel: ParallelMode::Fixed(2),
    };
    let mut model = place(&root, id, &data, &settings, &|_, _, _| {}).unwrap();
    assert!(
        model.engines.supports_batch_decode(),
        "NemoChonk TP resident with Fixed(2) must enable E2 batch decode"
    );
    assert_eq!(model.engines.batch_max_total_rows(), 6);

    let text = Text::from_gguf(model.header()).unwrap();
    let p0 = text.encode("List three primary colors in one short sentence.").unwrap();
    let p1 = text.encode("What is the square root of 144? Answer briefly.").unwrap();
    assert!(!p0.is_empty() && !p1.is_empty());

    // Warm E2 slots and verify slot alignment & clean reset.
    model.engines.warm_all_slots(&p0).unwrap();

    // Baseline Solo E1 greedy tokens (14 steps each) + E1 reference MTP draft after verify/rewind(2) on p1.
    let solo0 = solo_greedy(&mut model, &p0, 14);
    let solo1 = solo_greedy(&mut model, &p1, 14);
    let expected_prop1 = {
        model.engines.select_slot(0).unwrap();
        model.engines.reset_slot(0);
        let t0 = argmax(&model.engines.forward(&p1).unwrap());
        assert_eq!(t0, solo1[0]);
        let _ = model.engines.draft(t0, 2, None).unwrap();
        let _ = model.engines.verify(&[solo1[0], solo1[1]]).unwrap();
        model.engines.rewind(2).unwrap();
        let p = model
            .engines
            .draft(solo1[2], 2, None)
            .unwrap()
            .expect("E1 MTP must propose tokens")
            .tokens;
        model.engines.reset_slot(0);
        p
    };

    // Prefill slot 0 and slot 1.
    model.engines.select_slot(0).unwrap();
    let tok0 = argmax(&model.engines.forward(&p0).unwrap());
    model.engines.select_slot(1).unwrap();
    let tok1 = argmax(&model.engines.forward(&p1).unwrap());
    assert_eq!(tok0, solo0[0], "slot 0 prefill token mismatch");
    assert_eq!(tok1, solo1[0], "slot 1 prefill token mismatch");

    // Trigger MTP draft on both slots so `drafted_anchor` is armed on both slots.
    model.engines.select_slot(0).unwrap();
    let _ = model.engines.draft(tok0, 2, None).unwrap();
    model.engines.select_slot(1).unwrap();
    let _ = model.engines.draft(tok1, 2, None).unwrap();

    // Round 1 (5 total rows): slot 0 feeds 3 rows with a wrong 3rd draft (partial accept keep=2 -> GDP rewind
    // + deferred MTP pending_ingest!) with TopKZ readback; slot 1 feeds 2 rows (keep=2 -> deferred MTP
    // pending_ingest!) with TopK readback.
    let wrong = (solo0[2] + 1) % model.vocabulary() as u32;
    let feed0 = [solo0[0], solo0[1], wrong];
    let feed1 = [solo1[0], solo1[1]];
    let outs = model
        .engines
        .forward_batch(&[
            BatchForwardSlot { slot: 0, tokens: &feed0, tree: None, top_k: Some((8, Some(0.7))) },
            BatchForwardSlot { slot: 1, tokens: &feed1, tree: None, top_k: Some((4, None)) },
        ])
        .unwrap();
    assert_eq!(outs.len(), 2);
    match &outs[0].read {
        BatchReadPayload::TopK { rows, totals } => {
            assert_eq!(rows.len(), 3);
            assert!(totals.as_ref().is_some_and(|t| t.len() == 3 && t.iter().all(|z| z.is_finite() && *z > 0.0)));
            assert_eq!(rows[0][0].1, solo0[1], "slot 0 row 0 TopKZ argmax mismatch");
            assert_eq!(rows[1][0].1, solo0[2], "slot 0 row 1 TopKZ argmax mismatch");
        }
        _ => panic!("expected TopK+Z for slot 0"),
    }
    match &outs[1].read {
        BatchReadPayload::TopK { rows, totals } => {
            assert_eq!(rows.len(), 2);
            assert!(totals.is_none());
            assert_eq!(rows[0][0].1, solo1[1], "slot 1 row 0 TopK argmax mismatch");
            assert_eq!(rows[1][0].1, solo1[2], "slot 1 row 1 TopK argmax mismatch");
        }
        _ => panic!("expected TopK for slot 1"),
    }
    // Also verify read_batch_logits_slice on BOTH slot 0 (row_off=0) and slot 1 (row_off=3 > 0, P0 regression!).
    let vocab = model.vocabulary();
    let slice0 = model.engines.read_batch_logits_slice(outs[0].row_off, outs[0].rows).unwrap();
    assert_eq!(argmax(&slice0[0..vocab]), solo0[1]);
    assert_eq!(argmax(&slice0[vocab..2 * vocab]), solo0[2]);
    assert!(outs[1].row_off > 0, "slot 1 must exercise row_off > 0");
    let slice1 = model.engines.read_batch_logits_slice(outs[1].row_off, outs[1].rows).unwrap();
    assert_eq!(argmax(&slice1[0..vocab]), solo1[1], "slot 1 row_off > 0 slice row 0 mismatch");
    assert_eq!(argmax(&slice1[vocab..2 * vocab]), solo1[2], "slot 1 row_off > 0 slice row 1 mismatch");

    // Partial commit slot 0 (keep=2 of 3) + full commit slot 1 (keep=2 of 2).
    // Both slots now hold deferred MTP `pending_ingest_tokens` in their per-slot `slot_pending_h_buf`!
    model
        .engines
        .commit_batch_slot(0, outs[0].row_off, outs[0].rows, outs[0].pos0, &[0, 1], &feed0[..2])
        .unwrap();
    model
        .engines
        .commit_batch_slot(1, outs[1].row_off, outs[1].rows, outs[1].pos0, &[0, 1], &feed1)
        .unwrap();
    model.engines.sync_batch_slot();

    // Verify exact MTP draft parity on slot 1 right after E2 commit (exercises `row_off > 0` in
    // `ingest_verified_from` plus deferred `slot_pending_h_buf` fusion on slot 1!).
    model.engines.select_slot(1).unwrap();
    let prop1 = model.engines.draft(solo1[2], 2, None).unwrap().expect("MTP must be active on slot 1");
    assert!(!prop1.tokens.is_empty(), "slot 1 MTP draft after E2 commit must propose >= 1 token");
    assert_eq!(
        prop1.tokens, expected_prop1,
        "slot 1 MTP draft after E2 commit (row_off > 0) must match E1 verify+rewind+draft token-for-token"
    );

    // Round 2 (P0 regression tests):
    // 1. DO NOT call `draft()` on slot 0! Feed a non-anchor batch (simulating n-gram LONG_MATCH after a
    //    2+ accepted draft) on slot 0 -> `commit_batch_slot` MUST flush `pending_ingest` before non-anchor ingest!
    // 2. Slot 1 requests FullLogits at `row_off = 1 > 0` (P0 regression for 1-GPU element vs byte offset!).
    let mut cur0 = solo0[2];
    let mut cur1 = solo1[2];
    {
        let f0 = [cur0];
        let f1 = [cur1];
        let outs = model
            .engines
            .forward_batch(&[
                BatchForwardSlot { slot: 0, tokens: &f0, tree: None, top_k: Some((1, None)) },
                BatchForwardSlot { slot: 1, tokens: &f1, tree: None, top_k: None },
            ])
            .unwrap();
        let n0 = match &outs[0].read {
            BatchReadPayload::TopK { rows, .. } => rows[0][0].1,
            _ => panic!("expected TopK for slot 0"),
        };
        let n1 = match &outs[1].read {
            BatchReadPayload::FullLogits(l) => argmax(l.as_slice()),
            _ => panic!("expected FullLogits for slot 1 at row_off > 0"),
        };
        assert_eq!(n0, solo0[3], "slot 0 non-anchor step mismatch");
        assert_eq!(n1, solo1[3], "slot 1 FullLogits (row_off > 0) step mismatch");
        model
            .engines
            .commit_batch_slot(0, outs[0].row_off, outs[0].rows, outs[0].pos0, &[0], &f0)
            .unwrap();
        model
            .engines
            .commit_batch_slot(1, outs[1].row_off, outs[1].rows, outs[1].pos0, &[0], &f1)
            .unwrap();
        model.engines.sync_batch_slot();
        cur0 = n0;
        cur1 = n1;
    }

    // Rounds 3..=10: warmup (Round 1 warm_all_slots + Round 2 = 2 eager runs for (0:1,1:1)) -> Round 3 captures
    // the 1+1 graph, Rounds 4..=10 replay it!
    // - At step 5: inject 1x NEMO_VOID_PASS (must restore pre-pass GDP and retry inline with exact parity!).
    // - At step 7: inject 1x cached graph replay miss (must mutate GDP, restore pre-pass GDP, run eagerly with exact parity!).
    for step in 4..12 {
        if is_tp && step == 5 {
            model.engines.void_next_passes(1);
        }
        if is_tp && step == 7 {
            model.engines.inject_e2_graph_miss_once();
        }
        let f0 = [cur0];
        let f1 = [cur1];
        let outs = model
            .engines
            .forward_batch(&[
                BatchForwardSlot { slot: 0, tokens: &f0, tree: None, top_k: Some((1, None)) },
                BatchForwardSlot { slot: 1, tokens: &f1, tree: None, top_k: Some((1, None)) },
            ])
            .unwrap();
        let n0 = match &outs[0].read {
            BatchReadPayload::TopK { rows, .. } => rows[0][0].1,
            _ => unreachable!(),
        };
        let n1 = match &outs[1].read {
            BatchReadPayload::TopK { rows, .. } => rows[0][0].1,
            _ => unreachable!(),
        };
        assert_eq!(n0, solo0[step], "slot 0 diverged at step {step}");
        assert_eq!(n1, solo1[step], "slot 1 diverged at step {step}");
        model
            .engines
            .commit_batch_slot(0, outs[0].row_off, outs[0].rows, outs[0].pos0, &[0], &f0)
            .unwrap();
        model
            .engines
            .commit_batch_slot(1, outs[1].row_off, outs[1].rows, outs[1].pos0, &[0], &f1)
            .unwrap();
        model.engines.sync_batch_slot();
        cur0 = n0;
        cur1 = n1;
    }

    // Active-slot failure isolation + sibling MTP protection + P1-1 (`reset()` must not zero `last_batch_rows`):
    // Run one more 1+1 pass, deliberately fail commit on active slot 0 (invalid path), reset slot 0,
    // then verify slot 1 can STILL read its FullLogits slice, commit cleanly, and match solo1[12] + draft!
    {
        model.engines.select_slot(0).unwrap();
        let f0 = [cur0];
        let f1 = [cur1];
        let outs = model
            .engines
            .forward_batch(&[
                BatchForwardSlot { slot: 0, tokens: &f0, tree: None, top_k: Some((1, None)) },
                BatchForwardSlot { slot: 1, tokens: &f1, tree: None, top_k: Some((1, None)) },
            ])
            .unwrap();
        assert!(
            model
                .engines
                .commit_batch_slot(0, outs[0].row_off, outs[0].rows, outs[0].pos0, &[1], &f0)
                .is_err(),
            "non-contiguous path on active slot 0 must fail"
        );
        model.engines.reset_slot(0);
        // P1-1 regression: sibling slot 1 MUST still be able to read its FullLogits slice after slot 0 reset!
        let s1_logits = model
            .engines
            .read_batch_logits_slice(outs[1].row_off, outs[1].rows)
            .expect("sibling slot 1 FullLogits fallback must survive active slot 0 reset");
        assert_eq!(argmax(&s1_logits), solo1[12], "sibling slot 1 logits after slot 0 reset mismatch");
        model
            .engines
            .commit_batch_slot(1, outs[1].row_off, outs[1].rows, outs[1].pos0, &[0], &f1)
            .unwrap();
        model.engines.sync_batch_slot();
        model.engines.select_slot(1).unwrap();
        let prop1_after = model.engines.draft(solo1[12], 2, None).unwrap().expect("slot 1 MTP intact");
        assert!(!prop1_after.tokens.is_empty());
        assert_eq!(argmax(&model.engines.forward(&[solo1[12]]).unwrap()), solo1[13]);
    }

    // Exhausted 2x NEMO_VOID_PASS test on TP PartLink (re-prefill slot 0 so both slots are valid for E2):
    if is_tp {
        model.engines.select_slot(0).unwrap();
        let _ = model.engines.forward(&p0).unwrap();
        model.engines.void_next_passes(2);
        let err = model
            .engines
            .forward_batch(&[
                BatchForwardSlot { slot: 0, tokens: &[solo0[0]], tree: None, top_k: Some((1, None)) },
                BatchForwardSlot { slot: 1, tokens: &[solo1[13]], tree: None, top_k: Some((1, None)) },
            ])
            .err()
            .expect("2x consecutive VOID passes must exhaust retry and return Err");
        assert!(err.ends_with(straydog_engine::arch::served::PART_LINK_VOID_SUFFIX), "unexpected error: {err}");
    }
    eprintln!("NemoChonk E2 GPU parity PASS (MTP on: partial rewind, deferred->non-anchor P0, row_off>0 FullLogits, 1x/2x VOID, graph miss recovery, active-slot failure isolation)");
}

#[test]
fn e2_batch_no_mtp_tp2_pre_backup_and_parity() {
    let Some(root) = common::model_env("STRAYDOG_NEMO", "a NemoChonk-Nano-95B GGUF directory") else {
        return;
    };
    let root = PathBuf::from(root);
    let (id, data) = nemo_bundle_and_data(&root);
    let (devices, vram_bytes) = nemo_devices();
    let is_tp = devices.len() >= 2;
    let settings = Settings {
        devices,
        split_mode: SplitMode::Experts,
        vram_bytes,
        context: 16384,
        batch: 1024,
        host_expert_bytes: None,
        host_memory_bytes: straydog_engine::host::host_memory_bytes(),
        row_cache_bytes: straydog_engine::rows::DEFAULT_CACHE_BYTES,
        half_gemm: true,
        drafts: false,
        draft_max: 0,
        drafter: None,
        mmproj: None,
        lora: Vec::new(),
        parallel: ParallelMode::Fixed(2),
    };
    let mut model = place(&root, id, &data, &settings, &|_, _, _| {}).unwrap();
    assert!(
        model.engines.supports_batch_decode(),
        "NemoChonk TP resident without MTP must still enable E2 batch decode"
    );

    let text = Text::from_gguf(model.header()).unwrap();
    let p0 = text.encode("Name two planets in the solar system.").unwrap();
    let p1 = text.encode("What is 7 multiplied by 8?").unwrap();

    model.engines.warm_all_slots(&p0).unwrap();

    let solo0 = solo_greedy(&mut model, &p0, 8);
    let solo1 = solo_greedy(&mut model, &p1, 8);

    model.engines.select_slot(0).unwrap();
    let mut cur0 = argmax(&model.engines.forward(&p0).unwrap());
    model.engines.select_slot(1).unwrap();
    let mut cur1 = argmax(&model.engines.forward(&p1).unwrap());
    assert_eq!(cur0, solo0[0]);
    assert_eq!(cur1, solo1[0]);

    for step in 1..8 {
        if is_tp && step == 3 {
            // Exercise MTP-absent dedicated pre-pass GDP backup + 1x NEMO_VOID_PASS inline retry!
            model.engines.void_next_passes(1);
        }
        if is_tp && step == 5 {
            // Exercise MTP-absent cached graph replay miss recovery!
            model.engines.inject_e2_graph_miss_once();
        }
        let f0 = [cur0];
        let f1 = [cur1];
        let outs = model
            .engines
            .forward_batch(&[
                BatchForwardSlot { slot: 0, tokens: &f0, tree: None, top_k: Some((1, None)) },
                BatchForwardSlot { slot: 1, tokens: &f1, tree: None, top_k: if step == 2 { None } else { Some((1, None)) } },
            ])
            .unwrap();
        let n0 = match &outs[0].read {
            BatchReadPayload::TopK { rows, .. } => rows[0][0].1,
            _ => unreachable!(),
        };
        let n1 = match &outs[1].read {
            BatchReadPayload::TopK { rows, .. } => rows[0][0].1,
            BatchReadPayload::FullLogits(l) => argmax(l.as_slice()),
        };
        assert_eq!(n0, solo0[step], "no-MTP slot 0 diverged at step {step}");
        assert_eq!(n1, solo1[step], "no-MTP slot 1 diverged at step {step}");
        model
            .engines
            .commit_batch_slot(0, outs[0].row_off, outs[0].rows, outs[0].pos0, &[0], &f0)
            .unwrap();
        model
            .engines
            .commit_batch_slot(1, outs[1].row_off, outs[1].rows, outs[1].pos0, &[0], &f1)
            .unwrap();
        model.engines.sync_batch_slot();
        cur0 = n0;
        cur1 = n1;
    }
    eprintln!("NemoChonk E2 GPU parity PASS (MTP off: TP pre-pass GDP backup, 1x VOID retry, graph miss recovery, row_off>0 FullLogits)");
}
