use super::*;

#[cfg(test)]
mod root_tests {
    use super::{keep_root_before, root_resumed, stem_of, ROOT_BEFORE, STEM_BACK};

    /// Decides: a system prompt that shares its beginning with one read before and ends otherwise is checkpointed at that beginning, a
    /// little before the place the two part and at a multiple of four; not a new one, the same one, one already resumed from its
    /// stem, or a short beginning. Saved as a root before the system prompt's own root, the stem stays through the conversations.
    #[test]
    fn a_system_prompt_with_another_end_is_checkpointed_at_its_stem_which_stays() {
        assert_eq!(stem_of(5003, 0, 5400), Some((5003 - STEM_BACK) / 4 * 4));
        assert_eq!(stem_of(0, 0, 5400), None, "a new system prompt");
        assert_eq!(stem_of(5400, 0, 5400), None, "the same system prompt");
        assert_eq!(stem_of(5010, 4984, 5400), None, "resumed from the stem already");
        assert_eq!(stem_of(2050, 0, 5400), None, "too short");
        let (stem, first, second, third) = (vec![1u32, 1], vec![1u32, 1, 5], vec![1u32, 1, 6], vec![1u32, 1, 7]);
        let mut held: IndexMap<&'static str, Vec<u32>> = IndexMap::new();
        save(&mut held, &first);
        // the second conversation: read from nothing, its stem and then its own root
        save(&mut held, &stem);
        save(&mut held, &second);
        assert_eq!(roots(&held), (Some(second.clone()), Some(stem.clone())));
        // the third starts from the stem (the root before), which is the root again, and saves its own
        root_resumed(&mut held, ROOT_BEFORE);
        assert_eq!(save(&mut held, &third), Some(second));
        assert_eq!(roots(&held), (Some(third), Some(stem)));
    }
    use indexmap::IndexMap;

    /// The roots held, by kind, as their tokens.
    fn roots(held: &IndexMap<&'static str, Vec<u32>>) -> (Option<Vec<u32>>, Option<Vec<u32>>) {
        (held.get("root").cloned(), held.get(ROOT_BEFORE).cloned())
    }

    /// A root saved, as `save_checkpoint` saves one: the root before kept, and what it gives up.
    fn save(held: &mut IndexMap<&'static str, Vec<u32>>, tokens: &[u32]) -> Option<Vec<u32>> {
        let given_up = keep_root_before(held, |tokens| tokens, tokens);
        held.insert("root", tokens.to_vec());
        given_up
    }

    /// Decides: one client's system prompt saved again keeps one root, as before; two clients taking turns each keep theirs; the root a
    /// prompt resumes from becomes the root, so that a third system prompt gives up the root used least lately.
    #[test]
    fn the_last_two_system_prompts_keep_their_roots_and_the_one_used_least_lately_goes() {
        let (first, second, third) = (vec![1u32, 1], vec![2u32, 2], vec![3u32, 3]);
        let mut held: IndexMap<&'static str, Vec<u32>> = IndexMap::new();
        held.insert("turn", vec![1, 1, 5]);
        // one client
        assert_eq!(save(&mut held, &first), None);
        assert_eq!(save(&mut held, &first), None, "the same system prompt again moves nothing");
        assert_eq!(roots(&held), (Some(first.clone()), None));
        assert_eq!(held.get("turn"), Some(&vec![1, 1, 5]), "and the conversation's checkpoints are as they were");
        // a second client
        assert_eq!(save(&mut held, &second), None);
        assert_eq!(roots(&held), (Some(second.clone()), Some(first.clone())));
        // the first client's next conversation resumes from its root, which is the root again
        root_resumed(&mut held, ROOT_BEFORE);
        assert_eq!(roots(&held), (Some(first.clone()), Some(second.clone())));
        root_resumed(&mut held, "root");
        root_resumed(&mut held, "turn");
        assert_eq!(roots(&held), (Some(first.clone()), Some(second.clone())), "resuming from another checkpoint moves no root");
        // a third system prompt gives up the second, used least lately
        assert_eq!(save(&mut held, &third), Some(second.clone()));
        assert_eq!(roots(&held), (Some(third), Some(first)));
        assert_eq!(held.len(), 3);
    }
}

#[cfg(test)]
mod device_failure_tests {
    use super::finish_device_work;
    use crate::gpu::HYBRID_WAIT_RECOVERED;

    #[test]
    fn a_device_fault_wins_over_a_recovered_wait_in_either_order() {
        let fault = "an illegal memory access was encountered";
        assert_eq!(finish_device_work::<()>(Err(HYBRID_WAIT_RECOVERED.into()), Err(fault.into())), Err(fault.into()));
        assert_eq!(finish_device_work::<()>(Err(fault.into()), Err(HYBRID_WAIT_RECOVERED.into())), Err(fault.into()));
        let closed = "the first device's thread ended without the device";
        assert_eq!(finish_device_work::<()>(Err(HYBRID_WAIT_RECOVERED.into()), Err(closed.into())), Err(closed.into()));
    }

    #[test]
    fn a_clean_finish_preserves_the_recovered_wait_or_the_work() {
        assert_eq!(finish_device_work::<()>(Err(HYBRID_WAIT_RECOVERED.into()), Ok(())), Err(HYBRID_WAIT_RECOVERED.into()));
        assert_eq!(finish_device_work(Ok(42), Ok(())), Ok(42));
        assert_eq!(finish_device_work(Ok(42), Err(HYBRID_WAIT_RECOVERED.into())), Err(HYBRID_WAIT_RECOVERED.into()));
    }
}

#[cfg(all(test, any(feature = "hip", feature = "cuda")))]
mod wait_recovery_gpu {
    use super::*;

    #[test]
    #[ignore = "requires model files and an exclusive GPU"]
    fn a_recovered_hybrid_wait_keeps_the_checkpoints_below_the_request_and_serves_the_next_one_from_there() {
        let root = std::env::var_os("STRAYDOG_MODEL").expect("STRAYDOG_MODEL must name the model directory");
        let quant = std::env::var("STRAYDOG_MODEL_QUANT").unwrap_or_else(|_| "UD-IQ1_S".into());
        let drafter = std::env::var_os("STRAYDOG_DRAFTER").map(std::path::PathBuf::from);
        let bundle = crate::bundle::Id::find(Some(crate::bundle::MODEL), None, &quant).expect("a known Qwen bundle");
        let budget = 6 << 30;
        let mut group = Group::new(&[0], &[budget], crate::group::SplitMode::Experts, crate::shape::QWEN38).unwrap();
        group.configure_gemm(2, true).unwrap();
        let weights = Weights::open(&std::path::PathBuf::from(root), bundle, drafter.as_deref(),
                                    crate::host::host_memory_bytes(), &|_, _, _| {}).unwrap();
        let text = crate::text::Text::new(weights.resources.get("tokenizer.json").unwrap()).unwrap();
        let settings = Settings { context: 65536, state_budget_bytes: 8 << 30, prefill_batch_size: 256,
                                  speculative: if drafter.is_some() { 3 } else { 0 }, cpu_threads: 8, row_cache_bytes: None };
        let mut model = Model::new(weights, group, &settings, &|_, _, _| {}).unwrap();
        assert!(model.partial);
        if drafter.is_some() { assert!(model.speculative > 0, "the test must keep its MTP layer"); }
        model.prompt_share(false).unwrap();
        // A display GPU prelaunches waits only for spans containing mapped banks.
        assert!(model.lock_layers_for_test(&[0]).unwrap() > 0);
        let prompt = text.encode("<|im_start|>user\nCount from one to thirty in English.<|im_end|>\n<|im_start|>assistant\n").unwrap();
        let written = |model: &mut Model, tokens: &[u32]| {
            let mut out = Vec::new();
            model.generate(tokens, 32, &Sampling::GREEDY, 0, &|| false, &mut |_, _| {}, true, true, &mut |token| out.push(token)).map(|()| out)
        };
        let generate = |model: &mut Model, tokens: &[u32]| written(model, tokens).map(drop);
        generate(&mut model, &prompt).unwrap();
        assert!(!model.history.is_empty());
        let held = model.history.clone();
        model.save_checkpoint("root").unwrap();
        model.save_checkpoint("turn").unwrap();
        if let Some(old) = model.parked.take() { model.discard(old).unwrap(); }
        model.parked = Some(model.park(0, PARK_SLOTS[0]).unwrap());
        let mut next = held.clone();
        next.extend(text.encode("\nContinue counting: ").unwrap());
        // What `next` writes from the turn's state with no timeout: the request after the timeout must write the same.
        let expected = written(&mut model, &next).unwrap();
        struct ClearFault;
        impl Drop for ClearFault {
            fn drop(&mut self) { unsafe { straydog_gpu::ffi::sd_test_hybrid_timeout(0); } }
        }
        let _clear = ClearFault;
        // SAFETY: a development-only counter; one GPU job holds the test's process.
        unsafe { straydog_gpu::ffi::sd_test_hybrid_timeout(1); }
        let error = generate(&mut model, &next).unwrap_err();
        unsafe { straydog_gpu::ffi::sd_test_hybrid_timeout(0); }
        assert!(error.ends_with(crate::gpu::HYBRID_WAIT_RECOVERED), "{error}");
        // (the request resumed from the checkpoints at `held`: they stay, and the live sequence is theirs again)
        assert_eq!(model.history, held);
        assert!(model.checkpoints.contains_key("root") && model.checkpoints.contains_key("turn"));
        assert!(model.parked.is_none());
        assert_eq!(model.mtp_kept, 0);
        assert!(model.draft_pending.is_empty() && model.recovery_failure.is_none());
        assert_eq!(model.recoverable, (0, Vec::new()));
        let after = written(&mut model, &next).unwrap();
        assert_eq!(model.last_metrics["cached_tokens"], json!(held.len()));
        assert_eq!(after, expected, "after the timeout {:?}, without {:?}", text.decode(&after), text.decode(&expected));
        // A request that resumed from nothing keeps nothing.
        model.reset().unwrap();
        for (_, checkpoint) in std::mem::take(&mut model.checkpoints) { model.release_checkpoint(checkpoint).unwrap(); }
        unsafe { straydog_gpu::ffi::sd_test_hybrid_timeout(1); }
        let error = generate(&mut model, &prompt).unwrap_err();
        unsafe { straydog_gpu::ffi::sd_test_hybrid_timeout(0); }
        assert!(error.ends_with(crate::gpu::HYBRID_WAIT_RECOVERED), "{error}");
        assert!(model.history.is_empty() && model.final_hidden.is_none() && model.checkpoints.is_empty());
        generate(&mut model, &prompt).unwrap();
        assert!(model.history.starts_with(&prompt));
        let before = model.vram_budgets().unwrap()[0].2;
        model.resize_vram(0, before - (512 << 20)).unwrap();
        let after = model.vram_budgets().unwrap()[0].2;
        assert!(after < before, "the budget must actually fall");
        generate(&mut model, &next).unwrap();
        model.raise_vram(0, before).unwrap();
        generate(&mut model, &prompt).unwrap();
    }

    /// Decides whether a request after a recovered wait that writes other tokens than one without it (one run in three on an RTX 5070 Ti)
    /// shows a state the recovery broke or the numbers of a partially resident pass: the same request from the same checkpoint, twice with
    /// no timeout, then once after one and once more. Where the two without differ as well, the comparison is with the numbers.
    #[test]
    #[ignore = "requires model files and an exclusive GPU"]
    fn a_request_from_one_checkpoint_writes_the_same_tokens_each_time_with_or_without_a_timeout() {
        let root = std::env::var_os("STRAYDOG_MODEL").expect("STRAYDOG_MODEL must name the model directory");
        let quant = std::env::var("STRAYDOG_MODEL_QUANT").unwrap_or_else(|_| "UD-IQ1_S".into());
        let drafter = std::env::var_os("STRAYDOG_DRAFTER").map(std::path::PathBuf::from);
        let bundle = crate::bundle::Id::find(Some(crate::bundle::MODEL), None, &quant).expect("a known Qwen bundle");
        let mut group = Group::new(&[0], &[6 << 30], crate::group::SplitMode::Experts, crate::shape::QWEN38).unwrap();
        group.configure_gemm(2, true).unwrap();
        let weights = Weights::open(&std::path::PathBuf::from(root), bundle, drafter.as_deref(),
                                    crate::host::host_memory_bytes(), &|_, _, _| {}).unwrap();
        let text = crate::text::Text::new(weights.resources.get("tokenizer.json").unwrap()).unwrap();
        let settings = Settings { context: 65536, state_budget_bytes: 8 << 30, prefill_batch_size: 256,
                                  speculative: if drafter.is_some() { 3 } else { 0 }, cpu_threads: 8, row_cache_bytes: None };
        let mut model = Model::new(weights, group, &settings, &|_, _, _| {}).unwrap();
        model.prompt_share(false).unwrap();
        assert!(model.lock_layers_for_test(&[0]).unwrap() > 0);
        let prompt = text.encode("<|im_start|>user\nCount from one to thirty in English.<|im_end|>\n<|im_start|>assistant\n").unwrap();
        let written = |model: &mut Model, tokens: &[u32]| {
            let mut out = Vec::new();
            model.generate(tokens, 32, &Sampling::GREEDY, 0, &|| false, &mut |_, _| {}, true, true, &mut |token| out.push(token)).map(|()| out)
        };
        written(&mut model, &prompt).unwrap();
        let held = model.history.clone();
        model.save_checkpoint("root").unwrap();
        model.save_checkpoint("turn").unwrap();
        let mut next = held.clone();
        next.extend(text.encode("\nContinue counting: ").unwrap());
        let first = written(&mut model, &next).unwrap();
        let second = written(&mut model, &next).unwrap();
        struct ClearFault;
        impl Drop for ClearFault {
            fn drop(&mut self) { unsafe { straydog_gpu::ffi::sd_test_hybrid_timeout(0); } }
        }
        let _clear = ClearFault;
        // SAFETY: a development-only counter; one GPU job holds the test's process.
        unsafe { straydog_gpu::ffi::sd_test_hybrid_timeout(1); }
        let error = written(&mut model, &next).unwrap_err();
        unsafe { straydog_gpu::ffi::sd_test_hybrid_timeout(0); }
        assert!(error.ends_with(crate::gpu::HYBRID_WAIT_RECOVERED), "{error}");
        assert_eq!(model.history, held);
        let after = written(&mut model, &next).unwrap();
        let again = written(&mut model, &next).unwrap();
        let split = |a: &[u32], b: &[u32]| a.iter().zip(b).position(|(x, y)| x != y).map_or("same".to_string(), |at| format!("first differs at {at}"));
        eprintln!("checkpoint runs: second against first {}; after the timeout against second {}; again against after {}",
                  split(&second, &first), split(&after, &second), split(&again, &after));
        assert_eq!(second, first, "the baseline: two runs with no timeout differ, {:?} against {:?}", text.decode(&second), text.decode(&first));
        assert_eq!(after, second, "after the timeout {:?}, without {:?}", text.decode(&after), text.decode(&second));
        assert_eq!(again, after);
    }
}

#[cfg(test)]
mod placement_candidate_tests {
    use super::{context_state_bytes, kv_fits_budget, partial_drafter_requirements, partial_requirements, placement_candidates, resident_batch, derived_batch, state_per_token,
                KV_POSITION_BYTES};
    use crate::gpu::KvFormat;

    #[test]
    fn a_whole_contexts_q8_kv_uses_its_actual_bytes_and_keeps_the_budgets_quarter() {
        // At 262144 positions Q8 needs 3.1875 GiB, or 3.453125 GiB with MTP.
        // FP16 still needs 6 / 6.5 GiB. Budgets here are totals, also for a pair of GPUs.
        for (budget_gib, q8, f16) in [
            (8, [false, false], [false, false]),
            (10, [false, false], [false, false]),
            (16, [true, true], [false, false]),
            (20, [true, true], [false, false]),
            (24, [true, true], [true, false]),
            (32, [true, true], [true, true]),
            (48, [true, true], [true, true]),
        ] {
            for (index, drafting) in [false, true].into_iter().enumerate() {
                assert_eq!(kv_fits_budget(262144, drafting, KvFormat::Q8, budget_gib << 30, crate::shape::QWEN38), q8[index], "Q8, {budget_gib} GiB, MTP={drafting}");
                assert_eq!(kv_fits_budget(262144, drafting, KvFormat::F16, budget_gib << 30, crate::shape::QWEN38), f16[index], "FP16, {budget_gib} GiB, MTP={drafting}");
            }
        }
    }

    #[test]
    fn the_kv_quarter_includes_its_exact_threshold_but_not_one_byte_less() {
        // Whole-context byte counts times four: Q8's 272-byte rows, FP16's 512.
        for (format, drafting, threshold) in [
            (KvFormat::Q8, false, 13_690_208_256),
            (KvFormat::Q8, true, 14_831_058_944),
            (KvFormat::F16, false, 24u64 << 30),
            (KvFormat::F16, true, 26u64 << 30),
        ] {
            assert!(!kv_fits_budget(262144, drafting, format, threshold - 1, crate::shape::QWEN38));
            assert!(kv_fits_budget(262144, drafting, format, threshold, crate::shape::QWEN38));
            assert!(kv_fits_budget(262144, drafting, format, threshold + 1, crate::shape::QWEN38));
        }
    }

    #[test]
    fn a_small_budget_still_has_host_candidates_after_the_vram_candidate() {
        // The former host-only 5.5 GiB / 64K placement now admits Q8 in VRAM.
        // Full residency still tries host K/V after it; this does not promise the partial gate fits.
        let budget = 11u64 << 29;
        for drafting in [false, true] {
            assert!(kv_fits_budget(65536, drafting, KvFormat::Q8, budget, crate::shape::QWEN38));
            assert_eq!(placement_candidates(256, kv_fits_budget(65536, drafting, KvFormat::Q8, budget, crate::shape::QWEN38)),
                       [(false, 256), (true, 256)]);
            // 128K retains the host-only candidate on the same card.
            assert!(!kv_fits_budget(131072, drafting, KvFormat::Q8, budget, crate::shape::QWEN38));
            assert_eq!(placement_candidates(256, kv_fits_budget(131072, drafting, KvFormat::Q8, budget, crate::shape::QWEN38)), [(true, 256)]);
        }
    }

    #[test]
    fn empty_kv_costs_nothing_and_nonempty_kv_never_fits_a_zero_budget() {
        for format in [KvFormat::Q8, KvFormat::F16] {
            for drafting in [false, true] {
                assert!(kv_fits_budget(0, drafting, format, 0, crate::shape::QWEN38));
                assert!(!kv_fits_budget(1, drafting, format, 0, crate::shape::QWEN38));
                assert!(!kv_fits_budget(u64::MAX, drafting, format, u64::MAX, crate::shape::QWEN38));
            }
        }
        // Four planes, one position, twelve layers: quarter-budget rounding is exact.
        assert!(!kv_fits_budget(1, false, KvFormat::Q8, 52_223, crate::shape::QWEN38));
        assert!(kv_fits_budget(1, false, KvFormat::Q8, 52_224, crate::shape::QWEN38));
    }

    #[test]
    fn the_conservative_host_estimate_keeps_its_fp16_kv_subtraction() {
        assert_eq!(state_per_token(false, crate::shape::QWEN38), 26_112);
        assert_eq!(state_per_token(true, crate::shape::QWEN38), 28_288);
        // Indexers, convolution and PLE remain in the host estimate after VRAM KV and recurrence are removed.
        let recurrence = 36 * 48 * 128 * 128 * 4;
        assert_eq!(context_state_bytes(262144, false, crate::shape::QWEN38) - 12 * 262144 * KV_POSITION_BYTES - recurrence, 409_016_320);
        assert_eq!(context_state_bytes(262144, true, crate::shape::QWEN38) - 13 * 262144 * KV_POSITION_BYTES - recurrence, 442_575_360);
    }

    #[test]
    fn the_partial_preflight_keeps_the_same_dense_weights_and_largest_staging_requirement() {
        let dense = vec![("blk.0.attn_qkv.weight".into(), 12345), ("output.weight".into(), 67890)];
        // IQ2_S gate/up + IQ4_NL down is 1971200 bytes; IQ4_XS gate/up raises it to 2662400.
        assert_eq!(partial_requirements(dense.clone(), &[[22, 22, 20], [23, 23, 20]], 0, crate::shape::QWEN38),
                   [dense[0].clone(), dense[1].clone(), ("@hybrid:staging".into(), 219_414_528)]);
        // Wide reads retain their extra staging slots in the new preflight as in the partial gate.
        assert_eq!(partial_requirements(dense.clone(), &[[22, 22, 20], [23, 23, 20]], 192, crate::shape::QWEN38),
                   [dense[0].clone(), dense[1].clone(), ("@hybrid:staging".into(), 730_595_328)]);
    }

    #[test]
    fn the_partial_drafter_gate_keeps_dense_weights_and_verification_room_without_its_routed_banks() {
        let target = vec![("output.weight".into(), 67890)];
        let drafter = vec![("mtp.fc_hidden.weight".into(), 4096), ("blk.48.ffn_gate_exps.weight".into(), 1u64 << 30)];
        assert_eq!(partial_drafter_requirements(target.clone(), drafter),
                   [target[0].clone(), ("mtp.fc_hidden.weight".into(), 4096),
                    ("@verify:buffers".into(), 167_772_160), ("@hybrid:slots".into(), 134_217_728)]);
    }

    /// The same real placement gate used before reserve: a short context newly eligible for
    /// Q8 in VRAM would crowd out dense weights that the old host path can still keep.
    #[cfg(any(feature = "hip", feature = "cuda"))]
    #[test]
    #[ignore = "requires a GPU; run under the GPU lock with Q8 K/V"]
    fn a_partial_vram_kv_refusal_keeps_the_old_host_path_with_small_indexers() {
        use crate::gpu::Backend;
        use crate::group::{Group, SplitMode};

        assert_eq!(KvFormat::selected(), KvFormat::Q8, "this regression exercises Q8 placement");
        let budget = 4u64 << 30;
        let group = Group::new(&[0], &[budget], SplitMode::Layer, crate::shape::QWEN38).unwrap();
        let (used, _) = group.memory().unwrap();
        let kinds = [[22, 22, 20]; 48];
        let staging = partial_requirements(Vec::new(), &kinds, 0, crate::shape::QWEN38)[0].1;
        for drafting in [false, true] {
            // The old FP16 estimate rejected VRAM; Q8 makes it a candidate at this budget.
            assert!(!kv_fits_budget(65536, drafting, KvFormat::F16, budget, crate::shape::QWEN38));
            assert!(kv_fits_budget(65536, drafting, KvFormat::Q8, budget, crate::shape::QWEN38));
            let vram = group.planned_state_bytes(65536, 256, drafting, false).unwrap();
            let host_start = group.planned_state_bytes(32768, 256, drafting, true).unwrap();
            let host_full = group.planned_state_bytes(65536, 256, drafting, true).unwrap();
            // Fill the old host path's exact available dense room, not an arbitrary safety margin.
            let dense = budget.checked_sub(used + Backend::slack(budget) + host_start[0] + staging).unwrap();
            let requirements = partial_requirements(vec![("blk.0.attn_qkv.weight".into(), dense)], &kinds, 0, crate::shape::QWEN38);
            assert!(group.can_pin_model(&requirements, Some(&host_start)).unwrap());
            assert!(!group.can_pin_model(&requirements, Some(&vram)).unwrap());
            // Checking the fallback at full context would wrongly refuse the old viable start.
            assert!(!group.can_pin_model(&requirements, Some(&host_full)).unwrap());
        }
        // A separate boundary: target dense weights fit with VRAM K/V, but a requested
        // drafter only fits on the old host path. The preflight must include its dense gate too.
        let vram = group.planned_state_bytes(65536, 256, true, false).unwrap();
        let host_start = group.planned_state_bytes(32768, 256, true, true).unwrap();
        let dense = budget.checked_sub(used + Backend::slack(budget) + vram[0] + staging).unwrap();
        let target = partial_requirements(vec![("blk.0.attn_qkv.weight".into(), dense)], &kinds, 0, crate::shape::QWEN38);
        let with_drafter = partial_drafter_requirements(target.clone(), vec![("mtp.fc_hidden.weight".into(), 16 << 20)]);
        assert!(group.can_pin_model(&target, Some(&vram)).unwrap());
        assert!(!group.can_pin_model(&with_drafter, Some(&vram)).unwrap());
        assert!(group.can_pin_model(&with_drafter, Some(&host_start)).unwrap());
    }

    /// A real model exercises the newly admitted KV placement, not just the byte gate.
    /// STRAYDOG_MODEL_QUANT defaults to UD-IQ1_S; STRAYDOG_DRAFTER optionally adds MTP.
    #[cfg(any(feature = "hip", feature = "cuda"))]
    #[test]
    #[ignore = "requires STRAYDOG_MODEL and a GPU; run under the GPU lock with Q8 K/V"]
    fn a_partial_model_keeps_vram_kv_and_the_requested_drafter_across_requests() {
        use std::path::PathBuf;
        use super::{starting_kv, Model, Settings};
        use crate::group::{Group, SplitMode};
        use crate::sampling::Sampling;
        use crate::text::Text;
        use crate::weights::Weights;

        assert_eq!(KvFormat::selected(), KvFormat::Q8, "this regression requires Q8 K/V");
        let root = PathBuf::from(std::env::var_os("STRAYDOG_MODEL").expect("STRAYDOG_MODEL must name the model bundle directory"));
        let quant = std::env::var("STRAYDOG_MODEL_QUANT").unwrap_or_else(|_| "UD-IQ1_S".into());
        let drafter = std::env::var_os("STRAYDOG_DRAFTER").map(PathBuf::from);
        let drafting = drafter.is_some();
        let (budget, context) = (8u64 << 30, 131072);
        assert!(!kv_fits_budget(context, drafting, KvFormat::F16, budget, crate::shape::QWEN38), "the old FP16 estimate excludes this placement");
        assert!(kv_fits_budget(context, drafting, KvFormat::Q8, budget, crate::shape::QWEN38), "the held Q8 rows fit a quarter of the budget");
        let id = crate::bundle::Id::find(Some(crate::bundle::MODEL), None, &quant).unwrap();
        let weights = Weights::open(&root, id, drafter.as_deref(), crate::host::host_memory_bytes(), &|_, _, _| {}).unwrap();
        let text = Text::new(weights.resources.get("tokenizer.json").unwrap()).unwrap();
        let mut group = Group::new(&[0], &[budget], SplitMode::Experts, crate::shape::QWEN38).unwrap();
        group.configure_gemm(2, true).unwrap();
        let settings = Settings { context: context as usize, state_budget_bytes: 8 << 30, prefill_batch_size: 256,
                                  speculative: if drafting { 3 } else { 0 }, cpu_threads: 0, row_cache_bytes: None };
        let mut model = Model::new(weights, group, &settings, &|_, _, _| {}).unwrap();
        assert!(model.partial && !model.resident && !model.host_kv,
                "8 GiB / 128K must keep partial VRAM K/V: partial={} resident={} host={}", model.partial, model.resident, model.host_kv);
        assert_eq!(model.kv_positions(), starting_kv(settings.context), "partial VRAM K/V starts small and grows with the sequence");
        assert_eq!(model.speculative, settings.speculative, "the requested MTP drafter must not be dropped");
        if drafting { assert!(model.weights.drafter, "the requested drafter remains authenticated and in use"); }
        eprintln!("{}", serde_json::json!({"case":"partial_vram_kv_placement", "quant":quant, "budget":budget,
            "context":context, "mtp_requested":drafting, "speculative":model.speculative, "partial":model.partial,
            "kv_host":model.host_kv, "kv_positions":model.kv_positions(), "devices":model.group.info().unwrap()}));

        let mut prompt = text.encode("<|im_start|>user\nWrite one complete sentence about why printed books are useful.<|im_end|>\n<|im_start|>assistant\n").unwrap();
        for request in 0..2 {
            let mut tokens = Vec::new();
            model.generate(&prompt, 8, &Sampling::GREEDY, 1, &|| false, &mut |_, _| {}, true, false, &mut |token| tokens.push(token)).unwrap();
            assert!(!tokens.is_empty(), "request {request} must emit at least one token");
            assert!(model.history.starts_with(&prompt), "request {request} keeps its prompt in the live sequence");
            assert!(model.final_hidden().is_some_and(|row| row.iter().all(|value| value.is_finite())), "request {request} leaves finite hidden state");
            assert!(!model.host_kv && model.speculative == settings.speculative, "request {request} keeps the tested placement");
            eprintln!("{}", serde_json::json!({"case":"partial_vram_kv_request", "request":request,
                "prompt_tokens":prompt.len(), "tokens":tokens, "metrics":model.last_metrics}));
            if request == 0 {
                prompt.extend_from_slice(&tokens);
                prompt.extend(text.encode("<|im_end|>\n<|im_start|>user\nGive another use for printed books.<|im_end|>\n<|im_start|>assistant\n").unwrap());
            }
        }
    }

    #[test]
    fn the_k_v_in_vram_comes_first_at_the_asked_batch_then_host_k_v_at_batches_halved() {
        // (the batch derived for a resident Qwen3.8 on two R9700s, 4096: K/V in VRAM at 4096, then K/V in host memory at 4096 before any narrower)
        assert_eq!(placement_candidates(4096, true), [(false, 4096), (true, 4096), (true, 2048), (true, 1024)]);
        assert_eq!(placement_candidates(4096, false), [(true, 4096), (true, 2048), (true, 1024)]);
        assert_eq!(placement_candidates(3000, true), [(false, 3000), (true, 3000), (true, 1500), (true, 1024)]);
        assert_eq!(placement_candidates(2048, true), [(false, 2048), (true, 2048), (true, 1024)]);
        assert_eq!(placement_candidates(2048, false), [(true, 2048), (true, 1024)]);
        assert_eq!(placement_candidates(1024, true), [(false, 1024), (true, 1024)]);
        assert_eq!(placement_candidates(256, true), [(false, 256), (true, 256)]);
    }

    #[test]
    fn the_derived_batch_is_the_widest_from_48_gib_of_budgets() {
        assert_eq!((resident_batch(5 << 30), resident_batch(8 << 30)), (256, 1024), "a small card's batches rest narrow");
        assert_eq!((resident_batch(40 << 30), resident_batch((48 << 30) - 1), resident_batch(48 << 30), resident_batch(64 << 30)),
                   (1024, 1024, 4096, 4096));
    }

    #[test]
    fn qwen4_alone_on_one_rdna4_gpu_derives_batches_of_2048() {
        use crate::shape::{QWEN38, QWEN4};
        let one = if cfg!(feature = "hip") { 2048 } else { 1024 };
        assert_eq!(derived_batch(QWEN4, 1, 30 << 30), one, "one R9700");
        assert_eq!(derived_batch(QWEN4, 1, 20 << 30), resident_batch(20 << 30), "a smaller card keeps the budget's batch");
        assert_eq!(derived_batch(QWEN4, 2, 60 << 30), 4096, "two R9700");
        assert_eq!(derived_batch(QWEN38, 1, 30 << 30), 1024, "Qwen3.8 keeps the budget's batch");
    }
}

#[cfg(test)]
mod overlap_tests {
    use super::{overlap_batches, overlap_segment, overlap_split_ok, overlap_stopped};

    /// Decides: which batches of a segment two devices take at once. All of them in batches of the given rows, but a last of one row, which is
    /// the decode path's, and a segment of one batch is nothing to overlap.
    #[test]
    fn a_last_row_alone_stays_serial() {
        assert_eq!(overlap_batches(0, 10, 4), vec![(0, 4), (4, 8), (8, 10)]);
        assert_eq!(overlap_batches(0, 9, 4), vec![(0, 4), (4, 8)]);
        assert_eq!(overlap_batches(100, 100, 4096), vec![]);
        assert_eq!(overlap_batches(0, 4096, 4096).len(), 1);
        assert_eq!(overlap_batches(5, 12, 4), vec![(5, 9), (9, 12)]);
        assert_eq!(overlap_batches(0, 1, 4096), vec![]);
    }

    /// Decides: a read in batches of fewer than two rows takes none of them at once (a batch of one row is the decode path's, and the first
    /// device's span call takes two rows or more), where a batch of two rows is overlapped as any other, its odd last row apart.
    #[test]
    fn batches_of_one_row_stay_serial() {
        assert_eq!(overlap_batches(0, 5, 1), vec![]);
        assert_eq!(overlap_batches(3, 100, 1), vec![]);
        assert_eq!(overlap_batches(0, 5, 0), vec![]);
        assert_eq!(overlap_batches(0, 5, 2), vec![(0, 2), (2, 4)]);
        assert_eq!(overlap_batches(0, 4, 2), vec![(0, 2), (2, 4)]);
        assert_eq!(overlap_batches(0, 3, 2), vec![(0, 2)]);
    }

    /// Decides: where the overlap cannot be taken (HIP, one GPU, the layers in parts) no list of the segment's batches is built, whatever its size
    /// (the serial loop asks at each of its batches: a list of what remains each time was a quadratic cost on paths that must not change). A segment of
    /// 2^60 rows in batches of 2 would not fit in memory as a list; where the overlap is eligible the list is the segment's batches, and a segment of
    /// fewer than two batches is nothing to overlap.
    #[test]
    fn an_ineligible_segment_builds_no_list() {
        assert_eq!(overlap_segment(false, 0, 1usize << 60, 2), None);
        assert_eq!(overlap_segment(false, 0, 10, 4), None);
        assert_eq!(overlap_segment(true, 0, 10, 4), Some(vec![(0, 4), (4, 8), (8, 10)]));
        assert_eq!(overlap_segment(true, 0, 4, 4), None);
        assert_eq!(overlap_segment(true, 0, 10, 1), None);
    }

    /// Decides: a cancel that comes after the first device's loop has ended (while the second device drains the last batches) stops the read, as
    /// one before a batch does: the closure of a request that turns true after a number of looks.
    #[test]
    fn a_cancel_during_the_drain_is_seen() {
        let looks = std::cell::Cell::new(0);
        let cancelled = || { looks.set(looks.get() + 1); looks.get() > 2 };
        assert!(!overlap_stopped(false, &cancelled));
        assert!(!overlap_stopped(false, &cancelled));
        assert!(overlap_stopped(false, &cancelled));
        assert!(overlap_stopped(true, &|| false));
        assert!(!overlap_stopped(false, &|| false));
    }

    /// Decides: the overlap needs layer 0 and the PLE layer (layer 1) on the first device, so the second device's first layer is the second or
    /// later; a split at layer 1 or none (one device) reads serially.
    #[test]
    fn the_first_device_holds_layer_one() {
        assert!(!overlap_split_ok(None));
        assert!(!overlap_split_ok(Some(0)));
        assert!(!overlap_split_ok(Some(1)));
        assert!(overlap_split_ok(Some(2)));
        assert!(overlap_split_ok(Some(26)));
    }
}

#[cfg(test)]
mod partial_pair_tests {
    use super::{partial_pair, PRESTAGE_BATCH, PARTIAL_PAIR_BATCH, WIDE_BATCH_BUDGET};

    /// Decides: the wide batch and the prestage are for two NVIDIA GPUs with 40 to 48 GiB of budget in all (two 24 GB cards); one GPU,
    /// three, a smaller or a larger pair (which keeps its 2048-row batch), and a build for another vendor keep what they had.
    #[test]
    fn two_cards_of_24_gb_only() {
        const G: u64 = 1 << 30;
        assert!(partial_pair(true, 2, 45 * G));
        assert!(partial_pair(true, 2, 40 * G));
        assert!(!partial_pair(true, 2, 40 * G - 1));
        assert!(!partial_pair(true, 2, WIDE_BATCH_BUDGET));
        assert!(!partial_pair(true, 1, 45 * G));
        assert!(!partial_pair(true, 3, 45 * G));
        assert!(!partial_pair(false, 2, 45 * G));
        assert!(PARTIAL_PAIR_BATCH >= PRESTAGE_BATCH);
    }
}

#[cfg(test)]
mod layer_prefill_policy_tests {
    use super::{layer_prefill_fit_halves, layer_prefill_needed, layer_prefill_room, layer_prefill_scarce};
    const G:u64=1<<30;
    // The T284 cases: RAM `memory` with `pinned` state and nothing else taking memory (`now` unknown), Linux (no fit rule).
    fn needed(new:usize,batch:usize,ordinary:usize,banks:u64,memory:u64,pinned:u64)->bool{
        layer_prefill_needed(new,batch,ordinary,banks,layer_prefill_room(memory,pinned,None),512,0)
    }
    #[test]
    fn a_small_shortage_takes_layer_order_past_one_ordinary_batch_as_a_large_one_does() {
        // 32 GiB less 1 pinned and 4 left free: a room of 27 GiB for 31 GiB of banks
        let needed=|n,b|needed(n,b,4096,31*G,32*G,G);
        assert!(!needed(4096,256));assert!(needed(4097,256));
        assert!(!needed(8192,8192));assert!(needed(8193,8192));
        // the RTX 5070 Ti PC's 2,076-token prompt at a room of 33.3 GB for 42.3 GB of banks, ordinary batches of 2048 rows
        assert!(layer_prefill_needed(2076,2048,2048,42283827200,Some(33_300_000_000),256,3));
    }
    #[test]
    fn a_large_shortage_keeps_long_iq2_and_a_follow_up_that_spans_two_actual_batches() {
        assert!(needed(14937,256,4096,39*G,32*G,G));
        assert!(needed(3232,256,2048,39*G,32*G,G));
        assert!(!needed(2048,256,2048,39*G,32*G,G));
        assert!(!needed(3232,256,4096,39*G,32*G,G));
        // any shortage takes it, and none does not: 16-2-4 = 10 GiB usable
        assert!(needed(2049,256,2048,10*G+1,16*G,2*G));
        assert!(!needed(2049,256,2048,10*G,16*G,2*G));
    }
    #[test]
    fn fitting_banks_and_unknown_ram_keep_the_ordinary_path() {
        assert!(!needed(30000,256,4096,39*G,64*G,G));
        let usable=32*G-G-4*G;
        assert!(!needed(30000,256,4096,usable,32*G,G));
        assert!(needed(30000,256,4096,usable+1,32*G,G));
        assert!(!needed(30000,256,4096,39*G,0,G));
        assert!(!needed(30000,0,0,0,32*G,G));
    }
    #[test]
    fn scarce_slots_take_layer_order_for_a_short_follow_up_on_windows_only() {
        // Qwen4-35B-A3B UD-Q4_K_XL at --vram 5.5: 1,240 slots for 40 layers of 256 experts, layer batches of 2048 rows
        assert!(layer_prefill_scarce(1820,1240,10240,2048,true));
        assert!(layer_prefill_scarce(3735,1240,10240,2048,true));
        assert!(layer_prefill_scarce(1603,1240,10240,2048,true));
        // (a small pool: from 1,536 new tokens)
        assert!(!layer_prefill_scarce(1383,1081,10240,2048,true));
        assert!(layer_prefill_scarce(1536,1081,10240,2048,true));
        assert!(layer_prefill_scarce(1079,3584,10240,2048,true));
        assert!(!layer_prefill_scarce(1000,3584,10240,2048,true));
        assert!(!layer_prefill_scarce(3735,1240,10240,2048,false));
        // at --vram 8.5, 2,605 slots
        assert!(layer_prefill_scarce(1820,2605,10240,2048,true));
        // at VRAM auto on the RTX 5070 Ti, 3,061-4,454 slots: layer order keeps most of the pool where ordinary drops it
        assert!(layer_prefill_scarce(3082,3061,10240,2048,true));
        assert!(layer_prefill_scarce(3650,3683,10240,2048,true));
        assert!(layer_prefill_scarce(3735,3900,10240,2048,true));
        assert!(layer_prefill_scarce(1616,4454,10240,2048,true));
        // layer batches too narrow to win, or empty model
        assert!(!layer_prefill_scarce(3735,1240,10240,256,true));
        assert!(!layer_prefill_scarce(3735,1240,0,2048,true));
    }
    #[test]
    fn memory_another_program_takes_counts_as_a_shortage() {
        // The RTX 5070 Ti at 62 GiB, IQ2_XS banks of 39.4 GiB. Under pressure (4.2 GiB available) the room was 7.9 GiB for a 32.6K prompt,
        // 20.0 GiB for its 3.8K follow-up: layer order 72.7 and 12.7 s at 256 rows, the ordinary path 161.2 and 16.0 s.
        let banks=42283827200;
        for (new,room) in [(32646,8472035328),(3832,21448052736)] {
            let room=layer_prefill_room(62*G,2*G,Some(room));
            assert!(layer_prefill_needed(new,2048,2048,banks,room,256,3));
            assert!(layer_prefill_needed(new,2048,2048,banks,room,256,0));
            // narrower than 128 rows its MoE loses what the drive costs the ordinary path
            assert!(layer_prefill_needed(new,2048,2048,banks,room,128,0));
            assert!(!layer_prefill_needed(new,2048,2048,banks,room,64,0));
        }
        // Unpressured the room was 46 GiB: the banks fit, and only Windows' fit rule takes layer order (8.2K at 512 rows: 17.5 s against
        // 25.4 s); 32.6K at 256 rows and 3.8K at 128 rows stayed ordinary (74.5 and 9.0 s; layer order 73.7 and 16.1 s).
        let room=layer_prefill_room(62*G,2*G,Some(49839136768));
        assert!(layer_prefill_needed(8210,2048,2048,banks,room,512,3));
        assert!(!layer_prefill_needed(32646,2048,2048,banks,room,256,3));
        assert!(!layer_prefill_needed(3832,2048,2048,banks,room,128,3));
        // what the system says never raises what the RAM leaves
        assert_eq!(layer_prefill_room(32*G,G,Some(100*G)),Some(32*G-G-4*G));
        assert_eq!(layer_prefill_room(0,G,Some(100*G)),None);
    }
    #[test]
    fn fitting_banks_take_layer_order_from_one_ordinary_batch_at_the_fit_rows_on_windows() {
        // Windows, banks in RAM, ordinary batch 2048: 8.2K new at 512 rows layer order, 3.8K follow-up at 128 rows and 32.6K at 256 rows
        // ordinary.
        let room=Some(60*G);
        assert!(layer_prefill_needed(8210,2048,2048,50*G,room,512,2));
        assert!(!layer_prefill_needed(3832,2048,2048,50*G,room,128,2));
        assert!(!layer_prefill_needed(32646,2048,2048,50*G,room,256,2));
        assert!(layer_prefill_needed(32646,2048,2048,50*G,room,1024,2));
        assert!(!layer_prefill_needed(2048-1,2048,2048,50*G,room,512,2));
        assert!(layer_prefill_needed(2048,2048,2048,50*G,room,512,2));
        // the RTX 5070 Ti at 10 GiB, ordinary batches of 4096 rows, layer order at 2048, banks 33.0 GiB in a room of 38 to 42 GiB: 8981 and
        // 6357 new take layer order (8.4 against 10.4 to 12.4 s, 7.3 to 7.7 against 7.9 to 8.5)
        let banks=33*G;
        assert!(layer_prefill_needed(8981,4096,4096,banks,Some(38*G),2048,2));
        assert!(layer_prefill_needed(6357,4096,4096,banks,Some(40*G),2048,2));
        // Qwen4-35B-A3B UD-Q4_K_XL on the RTX 5070 Ti at 9.5 and 5.2 GiB, ordinary batches of 4096 rows, layer order at 2048, banks 19.9 GiB
        // in a room of 42 GiB: a second ordinary batch streams the experts again, so 4608 and 5364 new take layer order (1,851 against 1,490
        // tok/s, 2,118 against 1,530; at 5.2 GiB 1,860 against 1,436); 3584 new fits one and stays ordinary (1,571 against 1,334)
        let banks=21_390_950_400;
        assert!(layer_prefill_needed(4608,4096,4096,banks,Some(42*G),2048,2));
        assert!(layer_prefill_needed(5364,4096,4096,banks,Some(42*G),2048,2));
        assert!(!layer_prefill_needed(3584,4096,4096,banks,Some(42*G),2048,2));
        // Linux with the round trip keeps the ordinary path for banks that fit (14.9K new at 512 rows: 22.4 s against 23.6 s, 3.7K 10.5 against 6.4).
        assert!(!layer_prefill_needed(14937,2048,2048,50*G,Some(98*G),512,0));
        assert!(!layer_prefill_needed(30000,0,0,0,None,0,2));
    }
    #[test]
    fn fitting_banks_take_layer_order_from_two_and_a_half_ordinary_batches_on_linux_with_the_rows_beside_the_compute() {
        // A Radeon AI PRO R9700 at 5.5 GiB, UD-IQ1_S, banks in RAM, ordinary batches of 4096 rows, layer order at 2048: 8045 new stays
        // ordinary (5.53 s against 5.86), 11980, 15897, 31859 and 95204 new take layer order (7.50 against 8.12 s, 9.42 against 10.88,
        // 17.41 against 20.41, 53.63 against 61.97).
        let (banks,room)=(10*G,Some(100*G));
        let linux=5;
        assert!(!layer_prefill_needed(8045,4096,4096,banks,room,2048,linux));
        assert!(!layer_prefill_needed(5*2048-1,4096,4096,banks,room,2048,linux));
        assert!(layer_prefill_needed(5*2048,4096,4096,banks,room,2048,linux));
        assert!(layer_prefill_needed(11980,4096,4096,banks,room,2048,linux));
        assert!(layer_prefill_needed(15897,4096,4096,banks,room,2048,linux));
        assert!(layer_prefill_needed(31859,4096,4096,banks,room,2048,linux));
        assert!(layer_prefill_needed(95204,4096,4096,banks,room,2048,linux));
        // narrower than the fit rows the ordinary path stays
        assert!(!layer_prefill_needed(95204,4096,4096,banks,room,256,linux));
        // the platform's halves: Windows two whatever the copies; Linux five with the rows beside the compute, none with the round trip
        if cfg!(windows) {
            assert_eq!((layer_prefill_fit_halves(true),layer_prefill_fit_halves(false)),(2,2));
        } else {
            assert_eq!((layer_prefill_fit_halves(true),layer_prefill_fit_halves(false)),(5,0));
        }
    }
}

#[cfg(test)]
mod saved_width_tests {
    use super::chooser_started_at;
    use crate::width::{Chooser, Plan};

    /// One pass of a machine whose pass costs 16 ms and 4 more for each row past the first, every draft kept.
    fn pass(chooser: &mut Chooser) {
        let plan = chooser.plan();
        let rows = plan.drafts + 1;
        chooser.record(plan, plan.drafts, rows, plan.drafts, 0.016 + 0.004 * (rows - 1) as f64);
    }

    /// Decides: a chooser that has made no choice and begun no probe starts at the saved width, whatever passes it has seen (the warm-up's two among
    /// them), and the new one is as a chooser built at that width at the load: nothing seen, nothing chosen, that width in force.
    #[test]
    fn a_chooser_that_has_chosen_nothing_starts_at_the_saved_width() {
        let mut current = Chooser::new(3, 1);
        let started = chooser_started_at(&current, 3, false, 2).expect("a new chooser takes it");
        assert_eq!((started.drafts(), started.passes(), started.decided()), (2, (0, 0), false));
        assert_eq!(chooser_started_at(&current, 3, false, 1).map(|chooser| chooser.drafts()), Some(1), "the width it has");
        // (the warm-up: two requests of two tokens, a pass of one row and no draft each, the first pass of a request left out of the windows)
        for _ in 0..2 {
            current.begin_request();
            pass(&mut current);
        }
        assert_eq!(current.passes(), (2, 0));
        let started = chooser_started_at(&current, 3, false, 3).expect("the warm-up's passes are not a choice");
        assert_eq!((started.drafts(), started.passes()), (3, (0, 0)));
        // (a request's passes that came before the warm start, short of a probe: nothing chosen yet either)
        for _ in 0..100 {
            pass(&mut current);
        }
        assert_eq!(current.passes(), (102, 0));
        assert!(chooser_started_at(&current, 3, false, 2).is_some());
    }

    /// Decides: nothing is taken where the drafts are held, where the saved width is not one the model offers (1 to its most), or once the chooser
    /// has begun a probe or made its first choice, which the saved width would throw away.
    #[test]
    fn a_saved_width_is_not_taken_where_it_would_replace_what_is_held_or_chosen() {
        let current = Chooser::new(3, 1);
        assert!(chooser_started_at(&current, 3, true, 2).is_none(), "held");
        assert!(chooser_started_at(&current, 3, false, 0).is_none(), "no drafts is not a width to start at");
        assert!(chooser_started_at(&current, 3, false, 4).is_none(), "more than the model offers");
        assert!(chooser_started_at(&current, 0, false, 1).is_none(), "a model that offers none");
        let mut probing = Chooser::new(3, 1);
        probing.record(Plan { drafts: 2, probe: true }, 2, 3, 2, 0.02);
        assert_eq!(probing.passes(), (1, 1));
        assert!(chooser_started_at(&probing, 3, false, 2).is_none(), "a probe has begun");
        let mut chosen = Chooser::new(3, 1);
        let mut passes = 0;
        while !chosen.decided() && passes < 20_000 {
            pass(&mut chosen);
            passes += 1;
        }
        assert!(chosen.decided(), "the machine's passes were not enough to choose by");
        assert!(chooser_started_at(&chosen, 3, false, 2).is_none(), "the first choice was made");
        assert!(chosen.passes().1 > 0 && chosen.passes().0 >= crate::width::FIRST_PROBE_AFTER);
    }
}

#[cfg(test)]
mod warm_stop_tests {
    use super::{is_warm_stop, prefill_spans, WARM_STOPPED};

    /// Spans of four are the spans a prompt has always run in, on one device and on two.
    #[test]
    fn a_prompt_runs_in_spans_of_four_layers() {
        assert_eq!(prefill_spans(&[(1, 48)], 4).len(), 1 + 12);
        let spans = prefill_spans(&[(1, 30), (30, 48)], 4);
        assert_eq!(spans[..4], [(0, 1), (1, 5), (5, 9), (9, 13)]);
        assert_eq!(spans[7..], [(25, 29), (29, 30), (30, 34), (34, 38), (38, 42), (42, 46), (46, 48)]);
        // (every layer once, in order)
        let layers: Vec<usize> = spans.iter().flat_map(|(first, last)| *first..*last).collect();
        assert_eq!(layers, (0..48).collect::<Vec<_>>());
    }

    /// While the warm-up can be stopped, each layer is a span of its own, so that a request is seen at every layer.
    #[test]
    fn a_warm_up_pass_runs_in_spans_of_one_layer() {
        let spans = prefill_spans(&[(1, 30), (30, 48)], 1);
        assert_eq!(spans.len(), 48);
        assert!(spans.iter().enumerate().all(|(layer, span)| *span == (layer, layer + 1)));
        assert_eq!(prefill_spans(&[(1, 48)], 1).last(), Some(&(47, 48)));
    }

    /// The stop is known by its words, joined to another error or not, and no other error is taken for it.
    #[test]
    fn a_stopped_warm_up_pass_is_known_by_its_error() {
        assert!(is_warm_stop(WARM_STOPPED));
        assert!(is_warm_stop(&format!("{WARM_STOPPED}; restoring expert slots failed: no memory")));
        assert!(!is_warm_stop("Straydog token or context is out of range"));
        assert!(!is_warm_stop(""));
    }
}

#[cfg(test)]
mod profile_tests {
    use super::{decode_part, decode_steps, Profile};
    use std::collections::BTreeMap;

    /// Without DS41_PROFILE a partially resident model's profile keeps the phases the request line names, from a lone row or a pass of drafts.
    #[test]
    fn a_profile_without_every_phase_keeps_the_steps_parts_alone() {
        let timed = [("step: head", 1.5), ("step: first layer", 1.0), ("step: PLE rows wait", 0.5), ("step: PLE layer", 0.25),
                     ("step: layers (first device)", 30.0), ("verify: head", 2.0), ("draft: next draft", 3.0), ("accept", 0.125),
                     ("note: not a part", 4.0)];
        let kept = |every: bool| {
            let mut profile = Profile::new(every);
            for (name, seconds) in timed {
                profile.add(name, seconds);
            }
            profile.end_pass(1, 0.0);
            profile.phases.into_iter().collect::<Vec<_>>()
        };
        let parts = kept(false);
        assert_eq!(parts.iter().map(|(name, _)| *name).collect::<Vec<_>>(),
                   ["accept", "draft: next draft", "step: PLE layer", "step: PLE rows wait", "step: first layer", "step: head",
                    "step: layers (first device)", "verify: head"]);
        assert!(parts.iter().all(|(name, _)| decode_part(name).is_some()));
        assert_eq!(kept(true).len(), timed.len());
    }

    /// The parts of "other": a lone row and a pass of drafts fold into the same few names. Both devices' layers are one part.
    #[test]
    fn the_steps_phases_are_the_lines_parts() {
        assert_eq!(decode_part("draft: embeddings"), Some("draft"));
        assert_eq!(decode_part("draft: catch-up and first draft"), Some("draft"));
        assert_eq!(decode_part("draft: next draft"), Some("draft"));
        assert_eq!(decode_part("step: head"), Some("head"));
        assert_eq!(decode_part("verify: head"), Some("head"));
        for phase in ["step: first layer", "step: PLE rows wait", "step: PLE layer", "verify: protect, PLE prefetch, embeddings",
                      "verify: first layer", "verify: PLE rows wait", "verify: PLE layer", "PLE prefetch"] {
            assert_eq!(decode_part(phase), Some("first/PLE"), "{phase}");
        }
        assert_eq!(decode_part("accept"), Some("accept"));
        assert_eq!(decode_part("commit: DeltaNet replay"), Some("accept"));
        assert_eq!(decode_part("commit: PLE replay"), Some("accept"));
        for phase in ["step: layers (first device)", "step: layers (second device)", "verify: layers (queued)",
                      "verify: layers (first device)", "verify: layers (second device)"] {
            assert_eq!(decode_part(phase), Some("layers"), "{phase}");
        }
        assert_eq!(decode_part("note: not a part"), None);
    }

    /// A pass of drafts fills the same `steps_ms` parts. The fold does not look at whether the request verified drafts.
    #[test]
    fn a_pass_of_drafts_folds_into_the_same_few_parts() {
        let mut phases = BTreeMap::new();
        for (name, seconds) in [("draft: embeddings", 0.001), ("draft: next draft", 0.002), ("verify: head", 0.0015),
                                ("verify: first layer", 0.0004), ("verify: PLE rows wait", 0.0003), ("PLE prefetch", 0.0002),
                                ("accept", 0.0008), ("commit: DeltaNet replay", 0.0002), ("verify: layers (first device)", 0.004),
                                ("note: not a part", 9.0)] {
            phases.insert(name, seconds);
        }
        let steps = decode_steps(&phases, 2.0);
        let close = |part: &str, ms: f64| assert!((steps[part] - ms).abs() < 1e-9, "{part} {}", steps[part]);
        close("draft", 1.5);
        close("head", 0.75);
        close("first/PLE", 0.45);
        close("accept", 0.5);
        close("layers", 2.0);
        assert_eq!(steps.len(), 5);
    }
}

#[cfg(test)]
mod cut_tests {
    use super::{drawn_cut, PARTIAL_DRAFT_CUT};

    /// The first draft's cut is the one the second row's cost has always given, in passes of one row: c 1.5 gives a quarter, c 1.65 two
    /// thirds, c 1.36 (or less, a row nearly free) none.
    #[test]
    fn the_first_drafts_cut_is_that_of_the_second_rows_cost() {
        let cut = |one: f64, two: f64| drawn_cut(&[one, two, 0.0, 0.0], 1);
        assert!((cut(20.0, 30.0) - 0.25).abs() < 1e-6, "{}", cut(20.0, 30.0));
        assert!((cut(20.0, 33.0) - 0.6625).abs() < 1e-6, "{}", cut(20.0, 33.0));
        assert_eq!(cut(20.0, 27.2), 0.0);
        assert_eq!(cut(20.0, 20.0), 0.0);
        assert_eq!(cut(20.0, 60.0), 0.9);
    }

    /// A later draft is cut by what its own row costs over the row before it, in passes of one row.
    #[test]
    fn a_later_drafts_cut_is_that_of_its_own_rows_cost() {
        // 20 ms a pass of one row, 30 of two (the first draft's row costs half a pass), 32 of three (the second's a tenth), 52 of four (a whole one)
        let seconds = [20.0, 30.0, 32.0, 52.0];
        assert!((drawn_cut(&seconds, 1) - 0.25).abs() < 1e-6);
        assert_eq!(drawn_cut(&seconds, 2), 0.0);
        assert_eq!(drawn_cut(&seconds, 3), 0.9);
    }

    /// Until a draft's row has been timed it is cut as the draft before it, and the first as the fixed cut.
    #[test]
    fn a_draft_whose_row_is_not_timed_is_cut_as_the_one_before() {
        assert_eq!(drawn_cut(&[0.0; 4], 1), PARTIAL_DRAFT_CUT);
        assert_eq!(drawn_cut(&[20.0, 0.0, 0.0, 0.0], 1), PARTIAL_DRAFT_CUT);
        assert_eq!(drawn_cut(&[20.0, 0.0, 0.0, 0.0], 3), PARTIAL_DRAFT_CUT);
        let seconds = [20.0, 30.0, 0.0, 0.0];
        assert_eq!(drawn_cut(&seconds, 2), drawn_cut(&seconds, 1));
        assert_eq!(drawn_cut(&seconds, 3), drawn_cut(&seconds, 1));
    }
}

#[cfg(test)]
mod same_text_tests {
    use super::same_text;

    fn spelled(token: u32) -> Option<&'static [u8]> {
        match token {
            1 => Some(b"ab"),
            2 => Some(b"a"),
            3 => Some(b"b"),
            4 => Some(b"c"),
            5 => Some(b"abc"),
            _ => None,
        }
    }

    #[test]
    fn a_reply_tokenized_anew_keeps_the_tokens_it_was_written_in() {
        // (held "ab" where the prompt has "a" "b", and "a" "b" "c" where it has "abc")
        assert_eq!(same_text(&[4, 2, 3, 4, 5, 4], &[4, 1, 4, 2, 3, 4], &spelled), [4, 1, 4, 2, 3, 4, 4]);
    }

    #[test]
    fn other_text_and_special_tokens_part_the_two() {
        assert_eq!(same_text(&[4, 2, 4], &[4, 1, 4], &spelled), [4, 2, 4]);
        // (9 spells nothing: it is a special token)
        assert_eq!(same_text(&[9, 4], &[2, 4], &spelled), [9, 4]);
        assert_eq!(same_text(&[4, 2], &[4, 1], &spelled), [4, 2]);
    }

    #[test]
    fn what_follows_the_held_sequence_stays() {
        assert_eq!(same_text(&[1, 4, 5], &[1], &spelled), [1, 4, 5]);
        assert_eq!(same_text(&[2, 3, 5], &[1], &spelled), [1, 5]);
    }
}
#[cfg(test)]
mod layer_prefill_tests {
    use super::{layer_prefill_chunks, layer_prefill_rows_for, layer_prefill_rows_named, layer_prefill_split, layer_prefill_stops, layer_tail_capture_range, LAYER_PREFILL_MIN, LAYER_PREFILL_ROWS as N};

    fn layer_prefill_stops_default(begin: usize, end: usize, checkpoints: &[usize]) -> Vec<usize> {
        layer_prefill_stops(begin, end, checkpoints, N)
    }

    fn layer_prefill_split_default(begin: usize, end: usize, plan: &[(usize, Vec<&'static str>)]) -> (usize, bool) {
        layer_prefill_split(begin, end, plan, N)
    }

    #[test]
    fn body_and_draft_share_the_same_odd_tail() {
        assert_eq!(layer_prefill_chunks(0, 1025, 512), [(0,512),(512,1023),(1023,1025)]);
        assert_eq!(layer_prefill_chunks(7, 16, 8), [(7,14),(14,16)]);
        assert_eq!(layer_prefill_chunks(0, 1024, 512), [(0,512),(512,1024)]);
    }

    /// Decides: where a layer's banks come from. A copy read ahead is used; else a layer the model's marks hold registered is read from the
    /// mapping its locks keep checked; one whose registration was given up between the reader passing it by and its load is read now as a
    /// checked copy, never from the mapping it no longer keeps; with no reader, the mapping as before.
    #[test]
    fn a_layer_whose_registration_went_after_it_was_passed_by_is_read_as_a_checked_copy() {
        use super::{bank_source, BankSource};
        use crate::banks::Registered;
        assert_eq!(bank_source(true, true, true), BankSource::Copy);
        assert_eq!(bank_source(true, false, true), BankSource::Copy);
        assert_eq!(bank_source(false, true, true), BankSource::Registered);
        assert_eq!(bank_source(false, true, false), BankSource::Registered);
        assert_eq!(bank_source(false, false, true), BankSource::ReadNow);
        assert_eq!(bank_source(false, false, false), BankSource::Mapping);
        // (the race: registered when the reader passes it by, given up before its load)
        let registered = std::sync::Arc::new(Registered::default());
        registered.mark(9);
        let passed_by = registered.is_registered(9);
        registered.release(9);
        let held = registered.read(9);
        assert!(passed_by && held.is_none());
        assert_eq!(bank_source(false, held.is_some(), true), BankSource::ReadNow);
    }

    /// Decides: a K/V starts at 32768 positions (the context if that is smaller), at STRAYDOG_KV_START's in whole thousands of them, and at the whole
    /// context where it says 0 or a number of positions the context does not have; a value that is no number is not one.
    #[test]
    fn the_kv_starts_at_32768_unless_the_variable_names_another_start() {
        use super::{starting_kv_named, STARTING_KV};
        assert_eq!(starting_kv_named(None, 262_144), STARTING_KV);
        assert_eq!(starting_kv_named(None, 16_384), 16_384);
        assert_eq!(starting_kv_named(Some("65536"), 262_144), 65_536);
        assert_eq!(starting_kv_named(Some(" 40000 "), 262_144), 40_960);
        assert_eq!(starting_kv_named(Some("0"), 262_144), 262_144);
        assert_eq!(starting_kv_named(Some("999999"), 262_144), 262_144);
        assert_eq!(starting_kv_named(Some("many"), 262_144), STARTING_KV);
    }

    /// Decides: a level no one named is the tuner's on an AMD build and on two NVIDIA GPUs; one NVIDIA GPU holds its start unless
    /// STRAYDOG_ASSIST=tune asks for the tuner (a number is not this function's: it holds that level on any build).
    #[test]
    fn one_nvidia_gpu_holds_its_assist_level_unless_the_tuner_is_asked_for() {
        use super::assist_tuned;
        assert!(assist_tuned(false, 1, None) && assist_tuned(false, 2, None) && assist_tuned(false, 1, Some("tune")));
        assert!(assist_tuned(true, 2, None) && assist_tuned(true, 2, Some("tune")));
        assert!(!assist_tuned(true, 1, None));
        assert!(assist_tuned(true, 1, Some("tune")));
        assert!(!assist_tuned(true, 1, Some("auto")) && !assist_tuned(true, 1, Some("")));
    }

    /// Decides: the order in which a pass makes its calls on the ring of two chunk slots keeps the protocol the native side checks and its
    /// events order. A slot's rows come up only when it is free (its last rows have been queued out), are loaded after they came up, computed
    /// after they were loaded, and every chunk of every layer is loaded and computed once, in order; the first two chunks of a layer come up
    /// before its banks load (and only they), and the chunk after the next one comes up behind each span, so that no more than two chunks are
    /// ever in the ring. Whatever the number of chunks, one included.
    #[test]
    fn the_ring_of_two_slots_is_fed_in_an_order_that_keeps_every_slot_free_when_rows_come_up() {
        use super::{layer_prefill_chunks, rows_overlap_after_span, rows_overlap_prime};
        #[derive(Clone, Copy, PartialEq, Debug)]
        enum Slot { Free, Uploaded, Loaded }
        for (rows, batch) in [(512usize, 2048usize), (2048, 2048), (2049, 2048), (4096, 2048), (6000, 2048), (16384, 2048), (16384, 256), (5000, 7)] {
            let chunks = layer_prefill_chunks(0, rows, batch);
            let n = chunks.len();
            let mut slots = [Slot::Free; 2];
            let mut computed = Vec::new();
            let mut in_ring = 0;
            for layer in 0..3 {
                let up = |chunk: usize, slots: &mut [Slot; 2], in_ring: &mut usize| {
                    assert_eq!(slots[chunk % 2], Slot::Free, "{rows}/{batch}: chunk {chunk} of layer {layer} comes up into a slot in use");
                    slots[chunk % 2] = Slot::Uploaded;
                    *in_ring += 1;
                    assert!(*in_ring <= 2);
                };
                for chunk in rows_overlap_prime(n) {
                    up(chunk, &mut slots, &mut in_ring);
                }
                assert_eq!(rows_overlap_prime(n).count(), n.min(2));
                for chunk in 0..n {
                    assert_eq!(slots[chunk % 2], Slot::Uploaded, "{rows}/{batch}: chunk {chunk} of layer {layer} is loaded before its rows came up");
                    slots[chunk % 2] = Slot::Loaded;
                    assert_eq!(slots[chunk % 2], Slot::Loaded);
                    slots[chunk % 2] = Slot::Free;
                    in_ring -= 1;
                    computed.push((layer, chunk));
                    if let Some(ahead) = rows_overlap_after_span(n, chunk) {
                        assert_eq!(ahead, chunk + 2);
                        up(ahead, &mut slots, &mut in_ring);
                    }
                }
                assert_eq!(slots, [Slot::Free; 2], "{rows}/{batch}: a chunk is left in the ring at the layer's end");
            }
            let expected: Vec<(usize, usize)> = (0..3).flat_map(|layer| (0..n).map(move |chunk| (layer, chunk))).collect();
            assert_eq!(computed, expected, "{rows}/{batch}");
        }
        assert_eq!(rows_overlap_after_span(1, 0), None);
        assert_eq!(rows_overlap_after_span(2, 0), None);
        assert_eq!(rows_overlap_after_span(3, 0), Some(2));
        assert_eq!(rows_overlap_after_span(3, 1), None);
    }

    /// Decides: STRAYDOG_LAYER_PREFILL_ROWS sets the rows a pass takes, a count from the least a layer-order segment takes to the
    /// context's limit; anything else keeps what the host's memory gives.
    #[test]
    fn the_rows_a_pass_takes_are_the_variables_within_bounds() {
        let memory = 16u64 << 30;
        assert_eq!(layer_prefill_rows_named(None, memory, crate::shape::QWEN38), N);
        assert_eq!(layer_prefill_rows_named(Some("65536"), memory, crate::shape::QWEN38), 65_536);
        assert_eq!(layer_prefill_rows_named(Some("131_072"), memory, crate::shape::QWEN38), 131_072);
        assert_eq!(layer_prefill_rows_named(Some(" 262144 "), memory, crate::shape::QWEN38), 262_144);
        assert_eq!(layer_prefill_rows_named(Some(&LAYER_PREFILL_MIN.to_string()), memory, crate::shape::QWEN38), LAYER_PREFILL_MIN);
        for refused in ["511", "0", "262145", "many", "", "-1"] {
            assert_eq!(layer_prefill_rows_named(Some(refused), memory, crate::shape::QWEN38), N, "{refused}");
            assert_eq!(layer_prefill_rows_named(Some(refused), 64 << 30, crate::shape::QWEN38), 98_304, "{refused}");
        }
    }

    /// Decides: without the variable, a pass's hidden rows (40 KB a row) take a 16th of the host's memory in whole 16,384s, never fewer
    /// than 16,384 rows nor more than the context's limit: 16 GB keeps 16,384, 32 GB takes 49,152, 62 and 64 GB 98,304, 128 GB 196,608,
    /// and 1 TB the limit.
    #[test]
    fn a_host_with_more_memory_takes_a_prompt_in_fewer_passes() {
        assert_eq!(layer_prefill_rows_for(8 << 30, crate::shape::QWEN38), N);
        assert_eq!(layer_prefill_rows_for(16 << 30, crate::shape::QWEN38), N);
        assert_eq!(layer_prefill_rows_for(32 << 30, crate::shape::QWEN38), 49_152);
        assert_eq!(layer_prefill_rows_for(62 << 30, crate::shape::QWEN38), 98_304);
        assert_eq!(layer_prefill_rows_for(64 << 30, crate::shape::QWEN38), 98_304);
        assert_eq!(layer_prefill_rows_for(128 << 30, crate::shape::QWEN38), 196_608);
        assert_eq!(layer_prefill_rows_for(1 << 40, crate::shape::QWEN38), crate::shape::QWEN38.context);
        assert_eq!(layer_prefill_rows_named(None, 64 << 30, crate::shape::QWEN38), 98_304);
    }

    #[test]
    fn layer_ples_are_read_ahead_as_far_as_half_the_row_cache_keeps() {
        use super::layer_ple_ahead;
        // (a gigabyte's cache of 2.7 KB rows, some 390,000 of them, and chunks of 2,048 tokens: five chunks ahead)
        assert_eq!(layer_ple_ahead(390_000, 2048), 5);
        assert_eq!(layer_ple_ahead(4_000_000, 2048), 61);
        assert_eq!(layer_ple_ahead(0, 2048), 1);
        assert_eq!(layer_ple_ahead(10_000, 2048), 1);
    }

    #[test]
    fn a_pass_narrows_to_the_rows_that_may_be_page_locked() {
        use super::layer_prefill_rows_lockable;
        const WIDTH: usize = crate::shape::QWEN38.hc_width();
        let row = WIDTH as u64 * 4;
        // (a 95K prompt's 95,000 rows, 3.46 GiB, with 2.53 GiB lockable: 65,536 rows a pass, two passes)
        assert_eq!(layer_prefill_rows_lockable(95_000, (2.53 * (1u64 << 30) as f64) as u64, crate::shape::QWEN38), 65_536);
        assert_eq!(layer_prefill_rows_lockable(95_000, 95_000 * row, crate::shape::QWEN38), 95_000);
        assert_eq!(layer_prefill_rows_lockable(20_000, 16_384 * row, crate::shape::QWEN38), 16_384);
        // (not even 16,384 rows: as many a pass as before)
        assert_eq!(layer_prefill_rows_lockable(95_000, 16_383 * row, crate::shape::QWEN38), 95_000);
        assert_eq!(layer_prefill_rows_lockable(95_000, 0, crate::shape::QWEN38), 95_000);
    }

    /// Decides: with the banks' lock under the GPUs' view of host memory (Windows), a 99K prompt's pass takes the rows whose page-locks fit
    /// what the lock left them (ROWS_VISIBLE): 49,152 rows (1.9 GiB) a pass where one pass of 98,304 page-locked 3.75 GiB; with no cap, as before.
    #[test]
    fn a_pass_s_page_locked_rows_fit_what_the_banks_left_of_the_gpus_view() {
        use super::layer_prefill_rows_lockable;
        const WIDTH: usize = crate::shape::QWEN38.hc_width();
        use crate::banks::{rows_visible_room, visible_lock_cap, ROWS_VISIBLE};
        let row = WIDTH as u64 * 4;
        let cap = visible_lock_cap(Some(22 << 30), 2 << 30);
        assert_eq!(rows_visible_room(cap), ROWS_VISIBLE);
        let rows = layer_prefill_rows_lockable(98_304, rows_visible_room(cap), crate::shape::QWEN38);
        assert_eq!(rows, 49_152);
        assert!(rows as u64 * row <= ROWS_VISIBLE);
        assert_eq!(rows_visible_room(visible_lock_cap(None, 2 << 30)), u64::MAX);
        assert_eq!(layer_prefill_rows_lockable(98_304, rows_visible_room(u64::MAX), crate::shape::QWEN38), 98_304);
    }

    /// Decides: a pass of more rows takes a long prompt in fewer passes, each still stopping at a checkpoint: 249,925 tokens in 16 at 16,384,
    /// 4 at 65,536 and 1 at 262,144; a checkpoint inside a pass splits it there; the short last segment is left to the ordinary path the same.
    #[test]
    fn more_rows_a_pass_take_a_long_prompt_in_fewer_passes() {
        let passes = |rows: usize| layer_prefill_stops(0, 249_925, &[], rows).len();
        assert_eq!((passes(N), passes(65_536), passes(131_072), passes(262_144)), (16, 4, 2, 1));
        assert_eq!(layer_prefill_stops(0, 249_925, &[], 65_536), [65_536, 131_072, 196_608, 249_925]);
        assert_eq!(layer_prefill_stops(0, 200_000, &[100_000], 65_536), [65_536, 100_000, 165_536, 200_000]);
        assert_eq!(layer_prefill_stops(1_000, 250_000, &[249_800], 262_144), [249_800, 250_000]);
        let at = |stops: &[usize]| stops.iter().map(|at| (*at, Vec::new())).collect::<Vec<(usize, Vec<&'static str>)>>();
        assert_eq!(layer_prefill_split(1_000, 250_000, &at(&[249_800]), 262_144), (249_800, false));
        assert_eq!(layer_prefill_split(0, 65_537, &at(&[]), 65_536), (65_536, false));
        assert_eq!(layer_prefill_split(0, 70_000, &at(&[]), 65_536), (70_000, false));
        // (each pass covers its rows once and the passes cover the prompt)
        for rows in [LAYER_PREFILL_MIN, N, 65_536, 262_144] {
            let stops = layer_prefill_stops(5, 249_930, &[], rows);
            let starts: Vec<usize> = [5].into_iter().chain(stops.iter().copied()).collect();
            assert!(stops.iter().zip(&starts).all(|(stop, start)| stop > start && stop - start <= rows), "{rows}");
            assert_eq!(*stops.last().unwrap(), 249_930);
        }
    }

    #[test]
    fn layer_segments_bound_work_without_crossing_a_checkpoint() {
        assert_eq!(layer_prefill_stops_default(0, N, &[]), [N]);
        assert_eq!(layer_prefill_stops_default(0, N + 1, &[]), [N, N + 1]);
        assert_eq!(layer_prefill_stops_default(0, 2 * N, &[N]), [N, 2 * N]);
        assert_eq!(layer_prefill_stops_default(0, N + 1, &[N]), [N, N + 1]);
        assert_eq!(layer_prefill_stops_default(0, N + 2, &[N + 1]), [N, N + 1, N + 2]);
        // a short last segment is left to the ordinary path after the layer order; a short segment before a long one keeps the staging slots
        let at = |stops: &[usize]| stops.iter().map(|at| (*at, Vec::new())).collect::<Vec<(usize, Vec<&'static str>)>>();
        assert_eq!(layer_prefill_split_default(0, 2 * N, &at(&[N])), (2 * N, false));
        assert_eq!(layer_prefill_split_default(0, N + 1, &at(&[])), (N, false));
        assert_eq!(layer_prefill_split_default(0, 32646, &at(&[32640])), (32640, false));
        assert_eq!(layer_prefill_split_default(100, 5000, &at(&[400])), (5000, true));
        assert_eq!(layer_prefill_split_default(100, 5000, &at(&[612])), (5000, false));
        assert_eq!(layer_prefill_split_default(0, 5000, &at(&[4600])), (4600, false));
        assert_eq!(layer_prefill_split_default(0, 5000, &at(&[4488, 9000])), (5000, false));
        assert_eq!(layer_prefill_split_default(0, 5000, &at(&[300, 4990])), (5000, true));
        // (short last segments, fewer than LAYER_PREFILL_MIN tokens in all, are left to the ordinary path as one is; more keep the slots)
        assert_eq!(layer_prefill_split_default(0, 34_659, &at(&[34_648, 34_652])), (34_648, false));
        assert_eq!(layer_prefill_split_default(0, 35_910, &at(&[35_900])), (35_900, false));
        assert_eq!(layer_prefill_split_default(0, 5000, &at(&[4000, 4300, 4600])), (5000, true));
        assert!(layer_prefill_stops_default(7, 7, &[7]).is_empty());
        assert_eq!(layer_prefill_stops_default(100, 2 * N + 100, &[N + 100]), [N + 100, 2 * N + 100]);
        assert_eq!(layer_prefill_stops_default(0, 20000, &[1000, 1000]), [1000, 17384, 20000]);
    }

    #[test]
    fn layer_tail_capture_absorbs_multiple_short_tail_checkpoints() {
        let plan = |stops: &[usize]| stops.iter().map(|at| (*at, vec!["turn"])).collect::<Vec<(usize, Vec<&'static str>)>>();
        // Single tail checkpoint (standard turn before generation prompt).
        assert_eq!(layer_tail_capture_range(0, 5375, 5368, &plan(&[5368]), N), Some(0..1));
        // Two tail checkpoints within < LAYER_PREFILL_MIN (e.g. system root + user turn).
        assert_eq!(layer_tail_capture_range(0, 5375, 5200, &plan(&[5200, 5368]), N), Some(0..2));
        // Earlier checkpoint well before tail + two tail checkpoints.
        assert_eq!(layer_tail_capture_range(0, 5375, 5200, &plan(&[2000, 5200, 5368]), N), Some(1..3));
        // Three tail checkpoints (e.g. stem + root + turn) all inside < LAYER_PREFILL_MIN.
        assert_eq!(layer_tail_capture_range(0, 5375, 5100, &plan(&[5100, 5200, 5368]), N), Some(0..3));
        // Trailing entry >= end is ignored while valid tail checkpoints are kept.
        assert_eq!(layer_tail_capture_range(0, 5375, 5200, &plan(&[5200, 5368, 9000]), N), Some(0..2));
        // Reject when total tail >= LAYER_PREFILL_MIN.
        assert_eq!(layer_tail_capture_range(0, 5375, 5375 - LAYER_PREFILL_MIN, &plan(&[5375 - LAYER_PREFILL_MIN, 5368]), N), None);
        // Reject when any adjacent interval has < 2 rows (would create a 1-row prefill chunk).
        assert_eq!(layer_tail_capture_range(0, 5375, 5200, &plan(&[5200, 5201, 5368]), N), None);
        assert_eq!(layer_tail_capture_range(0, 5375, 5200, &plan(&[5200, 5374]), N), None);
        // Reject when layer_end is a segment boundary rather than a checkpoint in plan.
        assert_eq!(layer_tail_capture_range(0, N + 10, N, &plan(&[]), N), None);
        // Reject when absorbing the tail would cross the segment limit into a short extra pass.
        assert_eq!(layer_tail_capture_range(0, 5375, 5200, &plan(&[5200, 5368]), 5300), None);
        // Reject when prefix before layer_end is shorter than LAYER_PREFILL_MIN.
        assert_eq!(layer_tail_capture_range(0, 600, 400, &plan(&[400, 590]), N), None);
        // Reject more than MAX_LAYER_TAIL_CAPTURES checkpoints.
        assert_eq!(layer_tail_capture_range(0, 5375, 5100, &plan(&[5100, 5120, 5140, 5160, 5368]), N), None);
    }
}

#[cfg(test)]
mod interleave_tests {
    use super::InterleaveChoice;

    /// Decides: the rows are interleaved where the CPU's experts outlast the GPU's work with the rows split, and not where the GPU is the
    /// longer side; a machine where the first guess of the split's cost was wrong turns it off after one request and does not turn it on
    /// again on the same times (ms a token, as measured).
    #[test]
    fn the_cpu_s_longer_side_turns_it_on_and_a_wrong_guess_is_paid_once() {
        // one RTX 5070 Ti at 5.5 GiB without its assist: CPU 17.9, layer work 4.6, experts 1.2 -> on, and on it stays (CPU 18.0, split 7.9 + 1.5)
        let mut pc = InterleaveChoice::default();
        assert!(pc.observe(17.9, 4.6, 1.2));
        assert!(pc.observe(18.0, 7.9, 1.5));
        // one R9700 at 5.5 GiB with its in-place assist: CPU 15.5, layer work 6.2, experts 12.4 -> off
        assert!(!InterleaveChoice::default().observe(15.5, 6.2, 12.4));
        // one RTX 5070 Ti at 9 GiB: CPU 14.3, layer work 4.4, experts 1.5 -> on
        assert!(InterleaveChoice::default().observe(14.3, 4.4, 1.5));
        // one R9700 at --vram 9 with the assist off (01:08 today, where it lost): CPU 12.5, layer 5.2, experts 1.7 stays off
        assert!(!InterleaveChoice::default().observe(12.5, 5.2, 1.7));
        // a wrong guess all the same (CPU 14.0): on, split 13.9 + 4.5 against CPU 11.0 -> off, and the same times then stay off
        let mut wrong = InterleaveChoice::default();
        assert!(wrong.observe(14.0, 5.2, 1.7));
        assert!(!wrong.observe(11.0, 13.9, 4.5));
        assert!(!wrong.observe(14.0, 5.2, 1.7));
        assert!(!wrong.observe(13.2, 5.7, 1.8));
    }
}

#[cfg(test)]
mod paged_headroom_tests {
    use super::{
        paged_per_gpu_min_usable, paged_vram_slot_headroom, ParallelMode, PAGED_GRAPH_HEADROOM,
        PAGED_PHYSICAL_FRAG_MARGIN, VRAM_SLOT_HEADROOM,
    };

    #[test]
    fn r9700_single_gpu_unlocks_8_seats_both_text_only_and_with_vision() {
        let shape = crate::shape::QWEN4;
        // 1xR9700 (31.86 GiB): budget ~30.5 GiB, effective free after weights + slot 0 fixed ~6.74 GiB.
        let min_budget = (30.5 * (1u64 << 30) as f64) as u64;
        let eff_free_raw = (6.74 * (1u64 << 30) as f64) as u64;
        let verify_reserve_est = (206 << 20) + PAGED_PHYSICAL_FRAG_MARGIN;
        let qsa_layers = shape.attention_layers();
        let page_bytes = crate::paged_kv::paged_kv_page_bytes_per_gpu(
            qsa_layers,
            4,
            crate::gpu::KvFormat::Q8.row_bytes(),
        );
        let fixed_slot_bytes = crate::paged_kv::paged_fixed_slot_bytes_per_gpu(shape, false, true);

        for mode in [ParallelMode::Auto, ParallelMode::Fixed(8)] {
            // Text-only (no GPU Vision): 4% runtime slack (~1.22 GiB) + 256 MiB frag -> 8 seats + 350K+ tok.
            let usable_text = paged_per_gpu_min_usable(
                mode,
                shape,
                &[(eff_free_raw, min_budget, true)],
                verify_reserve_est,
                false,
            );
            let plan_text = crate::paged_kv::plan_qwen_paged_kv(
                mode,
                262_144,
                usable_text,
                0,
                page_bytes,
                fixed_slot_bytes,
            )
            .expect("1xR9700 text-only must fit SharedPaged cleanly");
            assert_eq!(plan_text.seats, 8, "1xR9700 text-only {mode:?} must unlock 8 seats");
            assert!(
                plan_text.total_pages * crate::paged_kv::PAGE_TOKENS >= 350_000,
                "1xR9700 text-only {mode:?} pool {} tok must be >= 350K",
                plan_text.total_pages * crate::paged_kv::PAGE_TOKENS
            );

            // Vision enabled (`mmproj-BF16.gguf` on GPU 0): full Vision reserve protected on BOTH
            // Auto and Fixed(8), STILL unlocking 8 full seats + 275K+ tok pool on 1xR9700.
            let usable_vis = paged_per_gpu_min_usable(
                mode,
                shape,
                &[(eff_free_raw, min_budget, true)],
                verify_reserve_est,
                true,
            );
            let plan_vis = crate::paged_kv::plan_qwen_paged_kv(
                mode,
                262_144,
                usable_vis,
                0,
                page_bytes,
                fixed_slot_bytes,
            )
            .expect("1xR9700 with Vision must fit SharedPaged cleanly");
            assert_eq!(plan_vis.seats, 8, "1xR9700 with Vision {mode:?} must unlock 8 seats");
            assert!(
                plan_vis.total_pages * crate::paged_kv::PAGE_TOKENS >= 275_000,
                "1xR9700 with Vision {mode:?} pool {} tok must be >= 275K",
                plan_vis.total_pages * crate::paged_kv::PAGE_TOKENS
            );
        }
        assert_eq!(PAGED_PHYSICAL_FRAG_MARGIN, 256 << 20);
    }

    #[test]
    fn tp2_applies_vision_reserve_only_to_gpu0_and_fallback_headroom_invariants() {
        let shape = crate::shape::QWEN4;
        let min_budget = 30u64 << 30;
        let vision_res = crate::qwen_vision::auto_vram_reserve_bytes(shape.hidden);
        assert!(vision_res > 0);
        let runtime_slack = PAGED_GRAPH_HEADROOM.max(min_budget * 4 / 100);
        let vis_headroom = runtime_slack.max(PAGED_GRAPH_HEADROOM.saturating_add(vision_res));
        // TP=2: GPU 0 has 18 GiB free, GPU 1 has 16 GiB free; Vision reserve applies ONLY to GPU 0,
        // so usable is min(18 GiB - vis_headroom, 16 GiB - runtime_slack) = 16 GiB - runtime_slack.
        let min_usable_tp2 = paged_per_gpu_min_usable(
            ParallelMode::Auto,
            shape,
            &[(18 << 30, min_budget, true), (16 << 30, min_budget, true)],
            0,
            true,
        );
        assert_eq!(min_usable_tp2, (16 << 30) - runtime_slack);

        let fallback_base = VRAM_SLOT_HEADROOM
            .max(crate::gpu::Backend::slack(min_budget))
            .saturating_add(512 << 20);
        for mode in [ParallelMode::Auto, ParallelMode::Fixed(8), ParallelMode::Fixed(4)] {
            assert_eq!(
                paged_vram_slot_headroom(mode, shape, min_budget, false, true),
                runtime_slack
            );
            assert_eq!(
                paged_vram_slot_headroom(mode, shape, min_budget, true, true),
                vis_headroom,
                "Vision reserve must apply to {mode:?}"
            );
            assert_eq!(
                paged_vram_slot_headroom(mode, shape, min_budget, false, false),
                fallback_base,
                "Physical probe failure must fall back conservatively for {mode:?}"
            );
            assert_eq!(
                paged_vram_slot_headroom(mode, shape, min_budget, true, false),
                fallback_base.saturating_add(vision_res)
            );
        }
    }

    #[test]
    fn experts_both_fixed_parallel_reserve_uses_paged_fixed_state_not_continuous_kv() {
        use super::{experts_both_fixed_parallel_reserve, is_paged_candidate, vram_slot_bytes_per_gpu};
        const GIB: u64 = 1 << 30;
        let shape = crate::shape::QWEN4;
        let gpu_budget = (30.5 * GIB as f64) as u64;
        let context64 = 262_144u64;

        // SharedPaged candidate matches all conditions cleanly.
        assert!(is_paged_candidate(true, false, false, false, 2, true, ParallelMode::Fixed(8), 256));
        assert!(!is_paged_candidate(true, false, false, true, 2, true, ParallelMode::Fixed(8), 256));
        assert!(!is_paged_candidate(true, true, false, false, 2, true, ParallelMode::Fixed(8), 256));
        assert!(!is_paged_candidate(true, false, false, false, 2, true, ParallelMode::Single, 256));

        // On 2xR9700 Qwen4 --parallel 8 (Q8, 256K): SharedPaged reserve must be small (~1.13 GiB), NOT ~12.7 GiB!
        let paged_res = experts_both_fixed_parallel_reserve(
            true,
            8,
            false,
            shape,
            context64,
            true,
            crate::gpu::KvFormat::Q8,
            false,
            true,
            gpu_budget,
            false,
            true,
            0,
        );
        let legacy_res = experts_both_fixed_parallel_reserve(
            false,
            8,
            false,
            shape,
            context64,
            true,
            crate::gpu::KvFormat::Q8,
            false,
            true,
            gpu_budget,
            false,
            true,
            0,
        );
        assert!(paged_res < 2 * GIB, "SharedPaged reserve should be < 2 GiB, got {paged_res}");
        assert!(legacy_res > 12 * GIB, "Legacy continuous-KV reserve should be > 12 GiB, got {legacy_res}");
        assert_eq!(
            legacy_res,
            7 * vram_slot_bytes_per_gpu(shape, context64, true, crate::gpu::KvFormat::Q8, false, true)
                + VRAM_SLOT_HEADROOM
        );
        // Fixed(16) clamps to QWEN_PAGED_MAX_SEATS (=8) under SharedPaged; host=true reserves 0.
        assert_eq!(
            experts_both_fixed_parallel_reserve(
                true, 16, false, shape, context64, true, crate::gpu::KvFormat::Q8, false, true, gpu_budget, false, true, 0
            ),
            paged_res
        );
        assert_eq!(
            experts_both_fixed_parallel_reserve(
                true, 8, true, shape, context64, true, crate::gpu::KvFormat::Q8, false, true, gpu_budget, true, true, 0
            ),
            0
        );
        // Vision enabled on GPU 0 and physical_measured=false both raise the reservation conservatively.
        let paged_vis = experts_both_fixed_parallel_reserve(
            true, 8, false, shape, context64, true, crate::gpu::KvFormat::Q8, false, true, gpu_budget, true, true, 0
        );
        let paged_unmeasured = experts_both_fixed_parallel_reserve(
            true, 8, false, shape, context64, true, crate::gpu::KvFormat::Q8, false, true, gpu_budget, false, false, 0
        );
        assert!(paged_vis > paged_res, "vision reserve must raise paged_vis={paged_vis} > {paged_res}");
        assert!(paged_unmeasured > paged_res, "fallback headroom must raise paged_unmeasured={paged_unmeasured} > {paged_res}");

        // Physical VRAM deficit is folded directly into the SharedPaged reservation.
        let paged_res_deficit = experts_both_fixed_parallel_reserve(
            true,
            8,
            false,
            shape,
            context64,
            true,
            crate::gpu::KvFormat::Q8,
            false,
            true,
            gpu_budget,
            false,
            true,
            2 * GIB,
        );
        assert_eq!(paged_res_deficit, paged_res + 2 * GIB);

        // Shape-based slot0 verify reserve matches exact TP=1 / TP=2 DeltaNet geometry.
        let verify_tp2 = crate::paged_kv::shape_slot0_verify_reserve_bytes(shape, true);
        let verify_tp1 = crate::paged_kv::shape_slot0_verify_reserve_bytes(shape, false);
        assert_eq!(verify_tp2, 80_858_880);
        assert_eq!(verify_tp1, 161_713_920);
    }
}
