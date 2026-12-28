//! Real-GPU E2 continuous slot batching parity tests for Muse-Glimmer-1.5-30B.
//!
//! Skipped unless `STRAYDOG_MUSE` points to a local Muse-Glimmer GGUF directory (e.g.
//! `/server/gguf-models/Muse-Glimmer-1.5-30B-GGUF/UD-Q4_K_XL`).

mod common;

use std::path::PathBuf;

use straydog_engine::arch::muse_glimmer::serve::{place, Model};
use straydog_engine::arch::served::{
    BatchCommitSlot, BatchDraftSlot, BatchForwardSlot, BatchReadPayload, Engines as _, ParallelMode, Settings,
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

fn muse_bundle_and_data(root: &PathBuf) -> (bundle::Id, PathBuf) {
    let quant = std::env::var("STRAYDOG_MUSE_QUANT").unwrap_or_else(|_| "UD-Q4_K_XL".into());
    let id = bundle::Id::find(Some(bundle::MUSE_GLIMMER), None, &quant)
        .or_else(|_| bundle::register_local(root))
        .expect("resolve Muse-Glimmer bundle");
    let data = std::env::var_os("STRAYDOG_DATA")
        .map(PathBuf::from)
        .unwrap_or_else(|| root.join(".straydog"));
    (id, data)
}

fn muse_devices() -> (Vec<usize>, Vec<u64>) {
    let devs = match std::env::var("STRAYDOG_MUSE_DEVICES") {
        Ok(s) => s
            .split(',')
            .filter_map(|p| p.trim().parse::<usize>().ok())
            .collect::<Vec<_>>(),
        Err(_) => vec![0, 1],
    };
    let devs = if devs.is_empty() { vec![0, 1] } else { devs };
    let vram_gib = std::env::var("STRAYDOG_MUSE_VRAM_GIB")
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

fn linear_tree(tokens: &[u32]) -> (Vec<u32>, Vec<u8>) {
    let n = tokens.len();
    let depths: Vec<u32> = (0..n as u32).collect();
    let mut ancestors = vec![0u8; n * 16];
    for r in 0..n {
        for d in 0..=r {
            ancestors[r * 16 + d] = d as u8;
        }
    }
    (depths, ancestors)
}

#[test]
fn e2_batch_parity_tree_commit_and_mixed_readback() {
    let Some(root) = common::model_env("STRAYDOG_MUSE", "a Muse-Glimmer-1.5-30B GGUF directory") else {
        return;
    };
    let root = PathBuf::from(root);
    let (id, data) = muse_bundle_and_data(&root);
    let (devices, vram_bytes) = muse_devices();
    let settings = Settings {
        devices,
        split_mode: SplitMode::Experts,
        vram_bytes,
        context: 131_072,
        batch: 1024,
        host_expert_bytes: None,
        host_memory_bytes: straydog_engine::host::host_memory_bytes(),
        row_cache_bytes: straydog_engine::rows::DEFAULT_CACHE_BYTES,
        half_gemm: true,
        drafts: true,
        draft_max: 11,
        drafter: None,
        mmproj: None,
        lora: Vec::new(),
        parallel: ParallelMode::Fixed(4),
    };
    let mut model = place(&root, id, &data, &settings, &|_, _, _| {}).unwrap();
    assert!(
        model.engines.supports_batch_decode(),
        "Muse-Glimmer TP resident with Fixed(4) must enable E2 batch decode"
    );
    assert_eq!(model.engines.total_slots(), 4, "explicit Fixed(4) must allocate all 4 slots");
    assert_eq!(model.engines.batch_max_total_rows(), 16);

    let text = Text::from_gguf(model.header()).unwrap();
    let p0 = text.encode("List three primary colors in one short sentence.").unwrap();
    let p1 = text.encode("What is the square root of 144? Answer briefly.").unwrap();
    assert!(!p0.is_empty() && !p1.is_empty());

    let solo0 = solo_greedy(&mut model, &p0, 12);
    let solo1 = solo_greedy(&mut model, &p1, 12);

    // Prefill slot 0 and slot 1 independently.
    model.engines.select_slot(0).unwrap();
    model.engines.reset_slot(0);
    let tok0 = argmax(&model.engines.forward(&p0).unwrap());
    model.engines.select_slot(1).unwrap();
    model.engines.reset_slot(1);
    let tok1 = argmax(&model.engines.forward(&p1).unwrap());
    assert_eq!(tok0, solo0[0], "slot 0 prefill token mismatch");
    assert_eq!(tok1, solo1[0], "slot 1 prefill token mismatch");

    // Round 1 (mixed tree verify + partial accept on slot 0, full accept on slot 1, mixed TopKZ / TopK readback).
    let wrong = (solo0[2] + 1) % model.vocabulary() as u32;
    let feed0 = [solo0[0], solo0[1], wrong, solo0[3]];
    let feed1 = [solo1[0], solo1[1], solo1[2]];
    let (d0, a0) = linear_tree(&feed0);
    let (d1, a1) = linear_tree(&feed1);
    let outs = model
        .engines
        .forward_batch(&[
            BatchForwardSlot {
                slot: 0,
                tokens: &feed0,
                tree: Some((&d0, &a0)),
                top_k: Some((8, Some(0.7))),
            },
            BatchForwardSlot {
                slot: 1,
                tokens: &feed1,
                tree: Some((&d1, &a1)),
                top_k: Some((4, None)),
            },
        ])
        .unwrap();
    assert_eq!(outs.len(), 2);
    match &outs[0].read {
        BatchReadPayload::TopK { rows, totals } => {
            assert_eq!(rows.len(), feed0.len());
            assert!(totals.as_ref().is_some_and(|t| t.len() == feed0.len() && t.iter().all(|z| z.is_finite() && *z > 0.0)));
            assert_eq!(rows[0][0].1, solo0[1], "slot 0 row 0 argmax mismatch");
            assert_eq!(rows[1][0].1, solo0[2], "slot 0 row 1 argmax mismatch");
        }
        _ => panic!("expected TopK+Z for slot 0"),
    }
    match &outs[1].read {
        BatchReadPayload::TopK { rows, totals } => {
            assert_eq!(rows.len(), feed1.len());
            assert!(totals.is_none());
            assert_eq!(rows[0][0].1, solo1[1], "slot 1 row 0 argmax mismatch");
            assert_eq!(rows[1][0].1, solo1[2], "slot 1 row 1 argmax mismatch");
            assert_eq!(rows[2][0].1, solo1[3], "slot 1 row 2 argmax mismatch");
        }
        _ => panic!("expected TopK for slot 1"),
    }
    // Verify full-logit readback slice parity on both slot 0 (row_off=0) and slot 1 (row_off=4).
    let vocab = model.vocabulary();
    let s0_logits = model.engines.read_batch_logits_slice(outs[0].row_off, outs[0].rows).unwrap();
    let s1_logits = model.engines.read_batch_logits_slice(outs[1].row_off, outs[1].rows).unwrap();
    assert_eq!(argmax(&s0_logits[..vocab]), solo0[1]);
    assert_eq!(argmax(&s0_logits[vocab..2 * vocab]), solo0[2]);
    assert_eq!(argmax(&s1_logits[..vocab]), solo1[1]);
    assert_eq!(argmax(&s1_logits[2 * vocab..3 * vocab]), solo1[3]);

    // Commit accepted paths: slot 0 keeps [0, 1] (2 tokens), slot 1 keeps [0, 1, 2] (3 tokens).
    model
        .engines
        .commit_batch_slot(0, outs[0].row_off, outs[0].rows, outs[0].pos0, &[0, 1], &solo0[..2])
        .unwrap();
    model
        .engines
        .commit_batch_slot(1, outs[1].row_off, outs[1].rows, outs[1].pos0, &[0, 1, 2], &solo1[..3])
        .unwrap();

    // Round 2 (plain 1-row batch step on both slots) must match solo greedy exactly after partial rewind!
    let outs2 = model
        .engines
        .forward_batch(&[
            BatchForwardSlot { slot: 0, tokens: &[solo0[2]], tree: None, top_k: Some((1, None)) },
            BatchForwardSlot { slot: 1, tokens: &[solo1[3]], tree: None, top_k: Some((1, None)) },
        ])
        .unwrap();
    match &outs2[0].read {
        BatchReadPayload::TopK { rows, .. } => assert_eq!(rows[0][0].1, solo0[3], "slot 0 post-rewind mismatch"),
        _ => panic!("expected TopK"),
    }
    match &outs2[1].read {
        BatchReadPayload::TopK { rows, .. } => assert_eq!(rows[0][0].1, solo1[4], "slot 1 post-commit mismatch"),
        _ => panic!("expected TopK"),
    }
    model
        .engines
        .commit_batch_slot(0, outs2[0].row_off, outs2[0].rows, outs2[0].pos0, &[0], &[solo0[2]])
        .unwrap();
    model
        .engines
        .commit_batch_slot(1, outs2[1].row_off, outs2[1].rows, outs2[1].pos0, &[0], &[solo1[3]])
        .unwrap();

    // Follow-up E1 single-slot decode on both slots must stay bit-exact with solo_greedy.
    model.engines.select_slot(0).unwrap();
    assert_eq!(argmax(&model.engines.forward(&[solo0[3]]).unwrap()), solo0[4]);
    model.engines.select_slot(1).unwrap();
    assert_eq!(argmax(&model.engines.forward(&[solo1[4]]).unwrap()), solo1[5]);

    // 4-slot concurrent E2 parity (total 12 rows <= 16: 4 slots x 3-node trees, mixed partial/full accepts).
    let p2 = text.encode("Name two planets closer to the Sun than Mars.").unwrap();
    let p3 = text.encode("Write the first five prime numbers separated by commas.").unwrap();
    let solo2 = solo_greedy(&mut model, &p2, 10);
    let solo3 = solo_greedy(&mut model, &p3, 10);
    let prompts = [&p0, &p1, &p2, &p3];
    let solos = [&solo0, &solo1, &solo2, &solo3];
    for s in 0..4 {
        model.engines.select_slot(s).unwrap();
        model.engines.reset_slot(s);
        let tok = argmax(&model.engines.forward(prompts[s]).unwrap());
        assert_eq!(tok, solos[s][0], "4-slot prefill mismatch on slot {s}");
    }
    let f0 = [solo0[0], solo0[1], solo0[2]];
    let f1 = [solo1[0], (solo1[1] + 1) % vocab as u32, solo1[2]];
    let f2 = [solo2[0], solo2[1], solo2[2]];
    let f3 = [solo3[0], solo3[1], (solo3[2] + 1) % vocab as u32];
    let (td0, ta0) = linear_tree(&f0);
    let (td1, ta1) = linear_tree(&f1);
    let (td2, ta2) = linear_tree(&f2);
    let (td3, ta3) = linear_tree(&f3);
    let outs4 = model
        .engines
        .forward_batch(&[
            BatchForwardSlot { slot: 0, tokens: &f0, tree: Some((&td0, &ta0)), top_k: Some((4, None)) },
            BatchForwardSlot { slot: 1, tokens: &f1, tree: Some((&td1, &ta1)), top_k: Some((4, None)) },
            BatchForwardSlot { slot: 2, tokens: &f2, tree: Some((&td2, &ta2)), top_k: Some((4, None)) },
            BatchForwardSlot { slot: 3, tokens: &f3, tree: Some((&td3, &ta3)), top_k: Some((4, None)) },
        ])
        .unwrap();
    assert_eq!(outs4.len(), 4);
    let keeps: [(usize, &[usize], &[u32]); 4] = [
        (0, &[0, 1, 2], &solo0[..3]),
        (1, &[0], &solo1[..1]),
        (2, &[0, 1, 2], &solo2[..3]),
        (3, &[0, 1], &solo3[..2]),
    ];
    for (idx, (s, path, _)) in keeps.iter().enumerate() {
        match &outs4[idx].read {
            BatchReadPayload::TopK { rows, .. } => {
                for (step, &node) in path.iter().enumerate() {
                    assert_eq!(rows[node][0].1, solos[*s][step + 1], "4-slot slot {s} step {step} mismatch");
                }
            }
            _ => panic!("expected TopK on slot {s}"),
        }
    }
    let commit_items: Vec<BatchCommitSlot<'_>> = keeps
        .iter()
        .enumerate()
        .map(|(idx, &(s, path, acc))| BatchCommitSlot {
            slot: s,
            row_off: outs4[idx].row_off,
            rows_fed: outs4[idx].rows,
            pos0: outs4[idx].pos0,
            path,
            accepted_tokens: acc,
        })
        .collect();
    let commit_res = model.engines.commit_batch_slots(&commit_items);
    assert_eq!(commit_res.len(), 4);
    for (s, r) in commit_res.into_iter().enumerate() {
        r.unwrap_or_else(|e| panic!("4-slot batch commit failed on slot {s}: {e}"));
    }
    // Next plain 4-slot batch step after mixed commits/rewinds must remain bit-exact on all 4 slots.
    let next_in = [solo0[3], solo1[1], solo2[3], solo3[2]];
    let expected_next = [solo0[4], solo1[2], solo2[4], solo3[3]];
    let outs4_next = model
        .engines
        .forward_batch(&[
            BatchForwardSlot { slot: 0, tokens: &next_in[0..1], tree: None, top_k: Some((1, None)) },
            BatchForwardSlot { slot: 1, tokens: &next_in[1..2], tree: None, top_k: Some((1, None)) },
            BatchForwardSlot { slot: 2, tokens: &next_in[2..3], tree: None, top_k: Some((1, None)) },
            BatchForwardSlot { slot: 3, tokens: &next_in[3..4], tree: None, top_k: Some((1, None)) },
        ])
        .unwrap();
    for s in 0..4 {
        match &outs4_next[s].read {
            BatchReadPayload::TopK { rows, .. } => {
                assert_eq!(rows[0][0].1, expected_next[s], "4-slot post-commit mismatch on slot {s}");
            }
            _ => panic!("expected TopK"),
        }
    }

    // Batched 4-slot DFlash2 drafting (S2-3): verify parity with single-slot draft_tree and deterministic graph replay.
    let mut solo_trees = Vec::with_capacity(4);
    let mut greedy = straydog_engine::sampling::Sampling::recommended(false);
    greedy.temperature = 0.0;
    for s in 0..4 {
        model.engines.select_slot(s).unwrap();
        let st = model.engines.draft_tree(expected_next[s], 4, 3, &greedy).unwrap().expect("solo draft tree");
        solo_trees.push(st);
    }
    let draft_reqs: Vec<BatchDraftSlot> = (0..4)
        .map(|s| BatchDraftSlot {
            slot: s,
            anchor: expected_next[s],
            max_nodes: 4,
            max_depth: 3,
            temperature: 0.0,
        })
        .collect();
    let batch_t0 = model.engines.draft_trees_batch(&draft_reqs).unwrap().expect("DFlash2 batch draft enabled");
    let batch_t1 = model.engines.draft_trees_batch(&draft_reqs).unwrap().expect("DFlash2 batch draft enabled");
    let batch_t2 = model.engines.draft_trees_batch(&draft_reqs).unwrap().expect("DFlash2 batch draft enabled");
    let batch_t3 = model.engines.draft_trees_batch(&draft_reqs).unwrap().expect("DFlash2 batch draft enabled");
    assert_eq!(batch_t0.len(), 4);
    for s in 0..4 {
        let t0 = batch_t0[s].as_ref().expect("slot produced draft tree");
        let t1 = batch_t1[s].as_ref().expect("slot produced draft tree");
        let t2 = batch_t2[s].as_ref().expect("slot produced draft tree");
        let t3 = batch_t3[s].as_ref().expect("slot produced draft tree");
        eprintln!("slot {s}: solo={:?} batch={:?}", solo_trees[s].tokens, t0.tokens);
        assert_eq!(t0.tokens.len(), 4);
        assert_eq!(t0.tokens[0], expected_next[s]);
        assert!(t0.tokens.iter().all(|&tok| (tok as usize) < vocab));
        assert_eq!(t0.tokens, solo_trees[s].tokens, "slot {s} batched vs solo draft mismatch");
        // Eager (calls 0,1) -> Graph capture+replay (call 2) -> Graph replay (call 3) must be bitwise identical.
        assert_eq!(t0.tokens, t1.tokens, "slot {s} eager determinism mismatch");
        assert_eq!(t0.tokens, t2.tokens, "slot {s} graph capture mismatch");
        assert_eq!(t0.tokens, t3.tokens, "slot {s} graph replay mismatch");
    }
}

#[test]
fn s4_shared_paged_real_gpu_4slot_reset_snapshot_restore_parity() {
    use straydog_engine::arch::muse_glimmer::engine::{Engine, Settings as EngSettings};
    use straydog_engine::arch::muse_glimmer::Hparams;
    use straydog_engine::arch::served::SlotLayout;
    use straydog_engine::pinned::Pinned;

    let Some(root) = common::model_env("STRAYDOG_MUSE", "a Muse-Glimmer-1.5-30B GGUF directory") else {
        return;
    };
    let root = PathBuf::from(root);
    let (id, data) = muse_bundle_and_data(&root);
    let (devices, vram_bytes) = muse_devices();
    let pins = bundle::on_demand(id).expect("pins");
    let files = Pinned::open(&root, &data, &pins).expect("pinned");
    let hp = Hparams::from_header(&files.header).expect("hparams");
    let text = Text::from_gguf(&files.header).expect("tokenizer");

    let dev_pairs: Vec<(usize, u64)> = devices.into_iter().zip(vram_bytes).collect();
    // Use a non-256-multiple context (8000 -> base_pages=32, physical rows=8192) to verify
    // zero-copy in-place reuse of Full KV buffers (P1-2) before testing expanded pools!
    let eng_settings = EngSettings {
        context: 8000,
        batch: 1024,
        host_kv: false,
        kv_q8: true,
        host_ffn_layers: 0,
        scratch_bytes: 256 << 20,
        expansion_bytes: 0,
        half_gemm: true,
    };
    let mut eng = Engine::new(hp.clone(), &files, &dev_pairs, eng_settings, &|_, _, _| {}).expect("open Engine");
    let base_k_ptr = eng.first_full_kv_k_ptr().expect("full kv ptr");
    // Step 0 (P1-2): base_pages = 8000.div_ceil(256) = 32 MUST reuse base Full KV buffer in-place!
    eng.configure_slots(4, SlotLayout::SharedPaged, 32).expect("configure SharedPaged base pool in-place");
    assert_eq!(eng.slot_layout(), SlotLayout::SharedPaged);
    assert_eq!(eng.slot_context(), 8000);
    assert_eq!(
        eng.first_full_kv_k_ptr(),
        Some(base_k_ptr),
        "SharedPaged base pool with non-256-multiple context MUST reuse Full KV buffer in-place!"
    );
    // Re-open or test expanded 40-page pool on top of non-256-multiple context (8000):
    // Configure 4 SharedPaged slots over 40 physical pages (> base 32 pages -> exercises expanded pool!).
    drop(eng);
    let mut eng = Engine::new(hp, &files, &dev_pairs, EngSettings {
        context: 8000,
        batch: 1024,
        host_kv: false,
        kv_q8: true,
        host_ffn_layers: 0,
        scratch_bytes: 256 << 20,
        expansion_bytes: 0,
        half_gemm: true,
    }, &|_, _, _| {}).expect("re-open Engine");
    eng.configure_slots(4, SlotLayout::SharedPaged, 40).expect("configure SharedPaged expanded pool");
    assert_eq!(eng.slot_layout(), SlotLayout::SharedPaged);
    assert_eq!(eng.slot_context(), 8000);
    assert_eq!(eng.paged_pool_stats().unwrap().0, 40);

    // Build 2 prompts > 256 tokens each so both cross a 256-token page boundary!
    let mk_prompt = |tag: &str| -> Vec<u32> {
        let mut s = format!("Topic {tag}: ");
        for i in 0..45 {
            s.push_str(&format!("segment {i} in {tag} verifies paged KV memory isolation across 256-token blocks. "));
        }
        text.encode(&s).expect("encode")
    };
    let p0 = mk_prompt("Alpha");
    let p1 = mk_prompt("Beta");
    assert!(p0.len() > 260 && p1.len() > 260, "prompts must span >= 2 pages");

    // 1. Solo greedy reference on slot 0 for p1.
    eng.select_slot(0).unwrap();
    eng.reset_slot(0);
    let mut next_ref = argmax(&eng.forward(&p1).unwrap());
    let mut ref_p1 = vec![next_ref];
    for _ in 0..4 {
        next_ref = argmax(&eng.forward(&[next_ref]).unwrap());
        ref_p1.push(next_ref);
    }
    eng.reset_slot(0);

    // 2. Prefill slot 0 (p0) and slot 1 (p1) into the shared pool, then reset slot 0!
    //    Resetting slot 0 MUST NOT disturb slot 1's pages!
    eng.select_slot(0).unwrap();
    let _ = eng.forward(&p0).unwrap();
    eng.select_slot(1).unwrap();
    let tok1_0 = argmax(&eng.forward(&p1).unwrap());
    assert_eq!(tok1_0, ref_p1[0], "SharedPaged slot 1 first token diverged from solo");

    // Reset slot 0 while slot 1 is live!
    eng.reset_slot(0);
    // Continue slot 1 for 4 decode steps -> must match solo reference identically!
    eng.select_slot(1).unwrap();
    let mut got_p1 = vec![tok1_0];
    let mut cur = tok1_0;
    for _ in 0..4 {
        cur = argmax(&eng.forward(&[cur]).unwrap());
        got_p1.push(cur);
    }
    assert_eq!(got_p1, ref_p1, "Resetting slot 0 corrupted live slot 1 in SharedPaged pool!");

    // 3. Snapshot slot 1 (coalesced DMA across 2+ pages!), reset slot 1, restore into slot 2,
    //    and verify next token matches identically!
    let snap = eng.snapshot().expect("snapshot SharedPaged slot 1");
    let next_before = argmax(&eng.forward(&[cur]).unwrap());
    eng.reset_slot(1);
    eng.select_slot(2).unwrap();
    eng.restore(&snap).expect("restore SharedPaged snapshot into slot 2");
    let next_after = argmax(&eng.forward(&[cur]).unwrap());
    assert_eq!(next_before, next_after, "SharedPaged snapshot->restore diverged!");

    // 4. Real-engine E2 `forward_batch` + `commit_batch_slots` across two live SharedPaged slots
    //    (slot 0 with p0 and slot 2 restored from p1's snapshot) must match solo greedy exactly!
    use straydog_engine::arch::muse_glimmer::engine::{BatchSlotInput, BatchSlotRead};
    use straydog_engine::arch::served::BatchCommitSlot;
    eng.select_slot(0).unwrap();
    eng.reset_slot(0);
    let p0_tok0 = argmax(&eng.forward(&p0).unwrap());
    let p0_tok1_ref = argmax(&eng.forward(&[p0_tok0]).unwrap());
    // Re-prefill slot 0 to p0 so both slot 0 and slot 2 step together via E2 `forward_batch`.
    eng.reset_slot(0);
    let p0_tok0_b = argmax(&eng.forward(&p0).unwrap());
    assert_eq!(p0_tok0_b, p0_tok0);
    // Solo reference for slot 2's next token after `next_after`.
    eng.select_slot(3).unwrap();
    eng.reset_slot(3);
    eng.restore(&snap).expect("restore SharedPaged snapshot into slot 3");
    let _ = eng.forward(&[cur]).unwrap();
    let p1_after2_ref = argmax(&eng.forward(&[next_after]).unwrap());
    eng.reset_slot(3);

    let batch_outs = eng
        .forward_batch(&[
            BatchSlotInput { slot: 0, tokens: &[p0_tok0], tree: None, top_k: Some((1, None)) },
            BatchSlotInput { slot: 2, tokens: &[next_after], tree: None, top_k: Some((1, None)) },
        ])
        .expect("SharedPaged E2 forward_batch");
    assert_eq!(batch_outs.len(), 2);
    let got_s0 = match &batch_outs[0].read {
        BatchSlotRead::TopK { rows, .. } => rows[0][0].1,
        _ => panic!("expected TopK"),
    };
    let got_s2 = match &batch_outs[1].read {
        BatchSlotRead::TopK { rows, .. } => rows[0][0].1,
        _ => panic!("expected TopK"),
    };
    assert_eq!(got_s0, p0_tok1_ref, "SharedPaged E2 forward_batch slot 0 mismatch");
    assert_eq!(got_s2, p1_after2_ref, "SharedPaged E2 forward_batch slot 2 mismatch");
    let commits = eng.commit_batch_slots(&[
        BatchCommitSlot {
            slot: 0,
            row_off: batch_outs[0].row_off,
            rows_fed: batch_outs[0].rows,
            pos0: batch_outs[0].pos0,
            path: &[0],
            accepted_tokens: &[p0_tok0],
        },
        BatchCommitSlot {
            slot: 2,
            row_off: batch_outs[1].row_off,
            rows_fed: batch_outs[1].rows,
            pos0: batch_outs[1].pos0,
            path: &[0],
            accepted_tokens: &[next_after],
        },
    ]);
    for (idx, r) in commits.into_iter().enumerate() {
        r.unwrap_or_else(|e| panic!("SharedPaged E2 commit_batch_slots[{idx}] failed: {e}"));
    }
    eprintln!(
        "S4 SharedPaged real-GPU test PASSED: p1_len={} ref={:?} next_after_restore={} e2=({},{})",
        p1.len(),
        ref_p1,
        next_after,
        got_s0,
        got_s2
    );
}
