use super::*;

#[cfg(test)]
mod kv_format_tests {
    use super::*;

    /// Decides: the rows' sizes. Q8_0's row is 272 bytes, a multiple of 16 (the 16-byte pieces the kernels read and copy), a
    /// position of a whole layer 1,088 bytes against FP16's 2,048, and Qwen3.8's 262,144-position K/V of thirteen layers 3.45 GiB
    /// against 6.5. FP16 keeps the rows the K/V had (128 floats); STRAYDOG_KV=f16 selects it and anything else Q8_0.
    #[test]
    fn rows_are_sized_for_their_format() {
        assert_eq!((KvFormat::F16.row_bytes(), KvFormat::F16.row_floats()), (512, KV_ROW_FLOATS_F16));
        assert_eq!((KvFormat::Q8.row_bytes(), KvFormat::Q8.row_floats()), (272, 68));
        assert_eq!(KvFormat::Q8.row_bytes() % 16, 0);
        assert_eq!(4 * KvFormat::Q8.row_bytes(), 1088);
        assert_eq!(13 * 262_144 * 4 * KvFormat::F16.row_bytes(), 13 << 29);
        let q8 = 13 * 262_144 * 4 * KvFormat::Q8.row_bytes();
        assert_eq!(q8, 3_707_764_736);
        assert_eq!(format!("{:.2}", q8 as f64 / (1u64 << 30) as f64), "3.45");
        assert_eq!(KvFormat::named(Some("f16")), KvFormat::F16);
        assert_eq!(KvFormat::named(Some("fp16")), KvFormat::F16);
        assert_eq!(KvFormat::named(None), KvFormat::Q8);
        assert_eq!(KvFormat::named(Some("q8")), KvFormat::Q8);
    }

    fn row(seed: u32, magnitude: f32) -> [f32; 256] {
        let mut state = seed.wrapping_mul(2_654_435_761).max(1);
        std::array::from_fn(|_| {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            (state as f32 / u32::MAX as f32 * 2.0 - 1.0) * magnitude
        })
    }

    /// Decides: the layout. The int8 of column c is byte c; the eight F16 scales follow at 256 + 2 * block, little-endian; a
    /// block's largest magnitude is held as ±127 times its scale.
    #[test]
    fn a_q8_row_holds_its_values_then_its_scales() {
        let mut values = [0f32; 256];
        for (column, value) in values.iter_mut().enumerate() {
            *value = (column as f32 - 128.0) / 16.0;
        }
        let packed = kv_q8_row(&values);
        for block in 0..8 {
            let part = &values[block * 32..block * 32 + 32];
            let top = part.iter().fold(0f32, |top, value| top.max(value.abs()));
            let scale = u16::from_le_bytes([packed[256 + 2 * block], packed[257 + 2 * block]]);
            assert_eq!(scale, formats::f32_to_f16(top / 127.0), "block {block}'s scale");
            let largest = (0..32).map(|at| block * 32 + at).max_by(|a, b| values[*a].abs().total_cmp(&values[*b].abs())).unwrap();
            assert_eq!((packed[largest] as i8).unsigned_abs(), 127, "block {block}'s largest value");
            assert_eq!((packed[largest] as i8) < 0, values[largest] < 0.0);
        }
        assert_eq!(packed[128] as i8, 0, "the zero at column 128");
    }

    /// Decides: the round trip. Every value comes back within half its block's scale (and the F16 scale's own rounding), a block
    /// that is all zero comes back zero with a zero scale, and a large value in one block leaves the others' precision alone.
    #[test]
    fn q8_rows_come_back_within_half_a_scale() {
        for seed in 1..200 {
            let magnitude = [1e-3f32, 0.1, 1.0, 30.0, 600.0][seed as usize % 5];
            let values = row(seed, magnitude);
            let packed = kv_q8_row(&values);
            let back = kv_q8_values(&packed);
            for block in 0..8 {
                let scale = formats::f16_to_f32(u16::from_le_bytes([packed[256 + 2 * block], packed[257 + 2 * block]]));
                for column in block * 32..block * 32 + 32 {
                    let error = (back[column] - values[column]).abs();
                    assert!(error <= scale * 0.5 * 1.001 + values[column].abs() * 1e-3, "seed {seed} column {column}: {} -> {}",
                            values[column], back[column]);
                }
            }
        }
        let zero = kv_q8_values(&kv_q8_row(&[0f32; 256]));
        assert!(zero.iter().all(|value| *value == 0.0));
        assert!(kv_q8_row(&[0f32; 256]).iter().all(|byte| *byte == 0));
        let mut values = row(7, 1.0);
        let before = kv_q8_row(&values);
        values[3] = 500.0;
        let after = kv_q8_row(&values);
        assert_eq!(before[32..256], after[32..256], "the other blocks' values");
        assert_eq!(before[258..272], after[258..272], "the other blocks' scales");
        assert_eq!(after[3] as i8, 127);
    }
}

#[cfg(test)]
mod layer_rows_tests {
    use super::{layer_rows_refusal, layer_rows_room, ALLOCATION_TAIL};

    /// Decides: how many of a pass's hidden rows (40 KB each) the VRAM layer order leaves holds beside the slots' margin, and that a pass of
    /// more is refused with why: 65,536 rows (2.5 GiB) in 3.5 GiB, not 131,072 (5 GiB); nothing in less than the margin.
    #[test]
    fn a_pass_holds_its_rows_in_vram_where_they_fit() {
        const GIB: u64 = 1 << 30;
        let margin = 64 << 20;
        assert_eq!(layer_rows_room(GIB + margin + 2 * ALLOCATION_TAIL, margin, crate::shape::QWEN38.hc_width()), GIB / 40_960);
        assert_eq!(layer_rows_room(margin, margin, crate::shape::QWEN38.hc_width()), 0);
        assert!(layer_rows_refusal(65_536, 7 * GIB / 2, margin, crate::shape::QWEN38.hc_width()).is_none());
        let refused = layer_rows_refusal(131_072, 7 * GIB / 2, margin, crate::shape::QWEN38.hc_width()).unwrap();
        assert_eq!(refused, "5.00 GiB of rows, 3.50 GiB of VRAM free");
        assert!(layer_rows_refusal(16_384, 640 << 20, margin, crate::shape::QWEN38.hc_width()).is_some());
        assert!(layer_rows_refusal(16_384, (640 << 20) + margin + 2 * ALLOCATION_TAIL, margin, crate::shape::QWEN38.hc_width()).is_none());
    }
}


#[cfg(test)]
mod rows_overlap_tests {
    use super::{layer_rows_refusal, rows_lock_refusal, rows_ring_shape, PageAlignedFloats, ALLOCATION_TAIL};
    const WIDTH: usize = crate::shape::QWEN38.hc_width();

    /// Decides: the ring is two slots of the batch's rows where the pass has more rows than a batch, one slot where the pass is a single chunk
    /// (never more rows than the pass has), and it takes the VRAM budget by the rule the held rows follow: 2 x 2048 rows (160 MiB) fit in the
    /// 0.49 GiB that 16,384 rows (0.62 GiB) do not.
    #[test]
    fn the_ring_is_two_chunks_and_fits_where_the_whole_rows_do_not() {
        assert_eq!(rows_ring_shape(16_384, 2048), (2048, 2));
        assert_eq!(rows_ring_shape(2049, 2048), (2048, 2));
        assert_eq!(rows_ring_shape(2048, 2048), (2048, 1));
        assert_eq!(rows_ring_shape(700, 2048), (700, 1));
        let margin = 64 << 20;
        let free = (0.49 * (1u64 << 30) as f64) as u64;
        assert!(layer_rows_refusal(16_384, free, margin, crate::shape::QWEN38.hc_width()).is_some(), "the whole rows do not fit");
        let (slot, slots) = rows_ring_shape(16_384, 2048);
        assert!(layer_rows_refusal(slot * slots, free, margin, crate::shape::QWEN38.hc_width()).is_none(), "the ring does");
        // (and is refused, with why, where even it does not)
        let tight = (slot * slots * WIDTH as u64 * 4) + margin + 2 * ALLOCATION_TAIL - 1;
        assert!(layer_rows_refusal(slot * slots, tight, margin, crate::shape::QWEN38.hc_width()).is_some());
        assert!(layer_rows_refusal(slot * slots, tight + 1, margin, crate::shape::QWEN38.hc_width()).is_none());
    }

    /// Decides: the page-locked rows are refused, with how much was asked and how much may be locked, where they exceed what may be locked now;
    /// taken at exactly that.
    #[test]
    fn the_host_rows_are_page_locked_only_within_what_may_be_locked() {
        const GIB: u64 = 1 << 30;
        let rows = 16_384 * WIDTH as u64 * 4;
        assert!(rows_lock_refusal(rows, u64::MAX).is_none());
        assert!(rows_lock_refusal(rows, rows).is_none());
        assert!(rows_lock_refusal(rows, rows - 1).is_some());
        let refused = rows_lock_refusal(rows, GIB / 4).unwrap();
        assert!(refused.starts_with("0.6") && refused.ends_with(" GiB of rows to page-lock, 0.25 GiB lockable"), "{refused}");
        assert!(rows_lock_refusal(rows, 0).is_some());
    }

    /// Decides: the pass's rows begin on a page boundary and are all zero, in the number asked for, whatever the allocator's alignment, and
    /// whole rows end on one too (a row is ten pages), so the pages locked for them are theirs alone.
    #[test]
    fn the_rows_a_pass_locks_begin_on_a_page_and_are_zeroed() {
        let mut firsts = std::collections::HashSet::new();
        let mut held = Vec::new();
        for rows in [1usize, 3, 512, 2049] {
            let mut floats = PageAlignedFloats::zeroed(rows * WIDTH).unwrap();
            assert_eq!(floats.len(), rows * WIDTH);
            assert_eq!(floats.as_ptr() as usize % 4096, 0);
            assert_eq!((floats.as_ptr() as usize + floats.len() * 4) % 4096, 0);
            assert!(floats.iter().all(|value| *value == 0.0));
            floats[0] = 1.0;
            let last = floats.len() - 1;
            floats[last] = 2.0;
            assert_eq!((floats[0], floats[last]), (1.0, 2.0));
            firsts.insert(floats.as_ptr() as usize);
            held.push(floats);
        }
        assert_eq!(firsts.len(), 4, "four distinct allocations");
        assert!(PageAlignedFloats::zeroed(usize::MAX).is_none());
    }
}

#[cfg(test)]
mod tests {
    /// Decides: zeroed floats come zeroed and in the number asked for, and a size no machine has is refused where `vec![0f32; n]` would end the process.
    #[test]
    fn zeroed_floats_are_zero_and_a_size_no_machine_has_is_refused() {
        let floats = super::zeroed_floats(1 << 20).unwrap();
        assert_eq!(floats.len(), 1 << 20);
        assert!(floats.iter().all(|value| *value == 0.0));
        assert!(super::zeroed_floats(0).unwrap().is_empty());
        assert!(super::zeroed_floats(usize::MAX / 2).is_none(), "a layout that overflows");
        // (the result goes through black_box: an allocation that is only checked for null may be assumed to succeed, and never made)
        assert!(std::hint::black_box(super::zeroed_floats(std::hint::black_box(1 << 46))).is_none(), "a valid layout of 256 TiB, more than a process can address");
    }

    /// Code 2 halves the staging count down to 2, then the cache down to 0. Only the staging mirror's own refusal at
    /// stage 2 drops the mirror, and the cache stays. Any other refusal is not retried.
    #[test]
    fn an_expert_slot_pool_refused_with_code_2_shrinks_then_drops_its_mirror() {
        let refused = "out of memory (hybrid_slots.hpp:157, code 2)";
        let pin = "out of memory (expert slot staging mirror, code 2)";
        let next = super::next_slot_attempt;
        assert_eq!(next(32, 1000, true, refused), Some(super::SlotAttempt { stage: 16, cache: 1000, mirror: true, refit: true }));
        assert_eq!(next(4, 50, true, refused), Some(super::SlotAttempt { stage: 2, cache: 50, mirror: true, refit: true }));
        assert_eq!(next(2, 40, true, refused), Some(super::SlotAttempt { stage: 2, cache: 20, mirror: true, refit: false }));
        assert_eq!(next(2, 1, true, refused), Some(super::SlotAttempt { stage: 2, cache: 0, mirror: true, refit: false }));
        assert_eq!(next(2, 0, true, refused), None);
        assert_eq!(next(2, 40, true, pin), Some(super::SlotAttempt { stage: 2, cache: 40, mirror: false, refit: false }));
        assert_eq!(next(2, 40, false, refused), Some(super::SlotAttempt { stage: 2, cache: 20, mirror: false, refit: false }));
        assert_eq!(next(2, 0, false, pin), None);
        assert_eq!(next(32, 10, true, "invalid Straydog expert slot pool"), None);
        assert_eq!(next(1, 10, true, refused), None);
    }
}

#[cfg(test)]
mod ordinary_prefill_estimate_tests {
    use super::*;
    #[test]
    fn predicted_borrowed_batches_share_the_actual_workspace_boundaries() {
        let full=prefill_workspace_bytes(LONG_PREFILL_ROWS, false)+2*ALLOCATION_TAIL;
        assert_eq!(widened_prefill_rows(256,full,false),4096);
        assert_eq!(widened_prefill_rows(256,full-1,false),2048);
        let half=prefill_workspace_bytes(2048, false)+2*ALLOCATION_TAIL;
        assert_eq!(widened_prefill_rows(256,half-1,false),1024);
        assert_eq!(widened_prefill_rows(256,0,false),256);
        assert_eq!(widened_prefill_rows(8192,full,false),8192);
    }

    /// Decides: CUDA's grouped prompt experts take MOE_GROUPED_ROW floats a workspace row, so the VRAM of a 400-row batch of the F32 layout holds
    /// 512 of theirs; a decode pass's sixteen rows keep MOE_ROW, and without them (the F32 GEMMs, HIP) the rows are MOE_ROW as before.
    #[test]
    fn grouped_prompt_experts_take_a_narrower_workspace_row() {
        assert_eq!((MOE_ROW, MOE_GROUPED_ROW), (49_302, 33_702));
        assert_eq!(prefill_moe_floats(384, false), 384 * MOE_ROW + 65536);
        assert_eq!(prefill_moe_floats(384, true), 384 * MOE_GROUPED_ROW + 65536);
        assert_eq!(prefill_moe_floats(8, true), prefill_moe_floats(8, false), "a decode pass's rows keep their layout");
        assert!(prefill_workspace_bytes(512, true) < prefill_workspace_bytes(400, false));
        assert!(prefill_moe_floats(2048, true) >= 2048 * BATCH_SCRATCH_ROW, "the other stages' row scratch stays beneath it");
    }
}

#[cfg(test)]
mod wide_batch_workspace_tests {
    use super::*;

    #[test]
    fn the_experts_workspace_of_whole_layers_is_what_it_was_up_to_a_chunk() {
        for rows in [1, 256, 1024, 2048, 4095, 4096] {
            assert_eq!(moe_workspace_floats(rows, false), rows * MOE_ROW + 65536, "{rows} rows");
        }
        // (a chunk, 4096 rows, whatever the batch; the other stages' scratch a row beyond it)
        assert_eq!(moe_workspace_floats(6144, false), 4096 * MOE_ROW + 65536);
        assert_eq!(moe_workspace_floats(8192, false), 8192 * BATCH_SCRATCH_ROW);
    }

    #[test]
    fn a_layer_in_parts_takes_a_third_less_of_the_experts_workspace_and_none_more_for_a_wide_batch() {
        assert_eq!(MOE_PART_ROW, 32982);
        for rows in [96, 256, 1024, 2048, 4095, 4096] {
            assert_eq!(moe_workspace_floats(rows, true), rows * MOE_PART_ROW + 65536, "{rows} rows");
        }
        // (up to sixty-four rows keep the full decode layout for 64-row E2)
        for rows in 1..=64 {
            assert_eq!(moe_workspace_floats(rows, true), rows * MOE_ROW + 65536, "{rows} rows");
        }
        // (4096 rows' 808 MB are 540: the room a wide batch's rows take; 8192 and up to 10300 rows' other scratch is within the chunk's)
        assert_eq!(moe_workspace_floats(4096, true) * 4 >> 20, 515);
        for rows in [8192, 10_000, 10_300] {
            assert_eq!(moe_workspace_floats(rows, true), moe_workspace_floats(4096, true), "{rows} rows");
        }
        assert!(moe_workspace_floats(PREFILL_ROWS_MAX, true) > moe_workspace_floats(4096, true));
        // (a decode pass's eight rows keep token_moe's layout whatever the batch: 49302 floats a row)
        for rows in 1..=64 {
            assert!(moe_workspace_floats(rows, true) >= rows.min(8) * MOE_ROW + 65536, "{rows} rows");
        }
        // (the native sizes: whole layers 49302 and a layer in parts 32982 floats a row of the chunk, 65536 for the tables)
        assert_eq!((MOE_ROW, MOE_PART_ROW), (49302, 32982));
    }

    #[test]
    fn the_workspace_holds_the_experts_chunk_and_the_other_stages_rows_at_every_width() {
        for parts in [false, true] {
            let (row, scratch) = if parts { (MOE_PART_ROW, PART_SCRATCH_ROW) } else { (MOE_ROW, BATCH_SCRATCH_ROW) };
            for rows in (1..=PREFILL_ROWS_MAX).step_by(7).chain([PREFILL_ROWS_MAX]) {
                let floats = moe_workspace_floats(rows, parts);
                assert!(floats >= rows.min(MOE_CHUNK_ROWS) * row + 65536 && floats >= rows * scratch, "{rows} rows, parts {parts}");
            }
        }
    }
}

#[cfg(test)]
mod reserve_accounting_tests {
    use super::{after_lending_pool, MemoryAccounting};

    #[test]
    fn lending_returns_pool_reserve_but_keeps_kv_and_partial_charges() {
        // Raw fixed state=500, old pool=400; reserves: pool60, KV30 and CPU-partial10.
        // A100-byte stage with one20-byte reserve replaces the pool.
        assert_eq!(after_lending_pool(1000, 400, 60, 100, 20).unwrap(), 660);
        // Without staging, both the pool's raw bytes and its reserve are returned.
        assert_eq!(after_lending_pool(1000, 400, 60, 0, 0).unwrap(), 540);
    }

    #[test]
    fn lending_an_absent_pool_charges_the_new_stage() {
        assert_eq!(after_lending_pool(540, 0, 0, 100, 20).unwrap(), 660);
    }

    #[test]
    fn lending_rejects_unowned_bytes_and_overflow() {
        assert!(after_lending_pool(10, 11, 0, 0, 0).is_err());
        assert!(after_lending_pool(10, 5, 6, 0, 0).is_err());
        assert!(after_lending_pool(u64::MAX, 0, 0, 1, 0).is_err());
    }

    #[test]
    fn memory_snapshot_retains_raw_telemetry_and_disjoint_domains() {
        let snapshot = MemoryAccounting::from_words([900, 2000, 100, 5, 120, 256 << 20,
            400, 60, 3, 200, 20, 1, 100, 20, 1, 3]);
        assert_eq!(snapshot.requested_used, 900);
        assert_eq!(snapshot.effective_used().unwrap(), 1000);
        assert_eq!(snapshot.pool_reserve + snapshot.kv_reserve + snapshot.partial_reserve, snapshot.reserve);
        let record = snapshot.record();
        assert_eq!(record["requested_used_bytes"], 900);
        assert_eq!(record["cpu_partial_reserve_bytes"], 20);
        assert_eq!(record["requested"], true);
        assert_eq!(record["segmented"], true);
        assert_eq!(record["disabled"], false);
        let overflow = MemoryAccounting::from_words([u64::MAX, u64::MAX, 1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1]);
        assert!(overflow.effective_used().is_err());
    }
}

#[cfg(test)]
mod reserve_stage_retry_tests {
    use super::{next_slot_attempt, slot_plan_estimate, stage_only_minimum, Result, RETAINED_CACHE_OOM};

    fn stage_fixture(max_stage: u64, fatal: Option<&str>) -> Result<Vec<u64>> {
        let mut stage = 32;
        let mut attempted = Vec::new();
        loop {
            attempted.push(stage);
            let plan = if let Some(error) = fatal { Err(error.to_owned()) }
                else if stage <= max_stage { Ok(7) }
                else { Err(format!("Straydog GPU: {RETAINED_CACHE_OOM}")) };
            let cache = slot_plan_estimate(plan)?;
            if stage <= max_stage { return Ok(attempted); }
            // The native create repeats its exact fit before allocating and emits this refusal.
            let error = format!("Straydog GPU: {RETAINED_CACHE_OOM}");
            let Some(next) = next_slot_attempt(stage, cache, true, &error) else { return Err(error) };
            stage = next.stage;
        }
    }

    #[test]
    fn reserve_stage_refusal_reaches_the_existing_halving_retry() {
        assert_eq!(stage_fixture(8, None).unwrap(), [32, 16, 8]);
        assert_eq!(slot_plan_estimate(Err(RETAINED_CACHE_OOM.into())).unwrap(), 0);
        assert!(stage_fixture(1, None).is_err(), "stage2 must stop instead of retrying forever");
        assert!(next_slot_attempt(2, 0, true, RETAINED_CACHE_OOM).is_none());
    }

    #[test]
    fn reserve_stage_retry_does_not_swallow_non_oom_or_cleanup_errors() {
        for error in ["invalid expert slot capacity plan", "GPU copy failure", "another failure (code 2)",
                      "Straydog GPU: not enough VRAM for retained expert cache (code 2); cleanup failed"] {
            assert_eq!(stage_fixture(8, Some(error)).unwrap_err(), error);
            assert!(next_slot_attempt(32, 0, true, error).is_none());
        }
        assert!(next_slot_attempt(32, 0, true, "out of memory (file.hpp:1, code 2)").is_some());
    }

    #[test]
    fn reserve_stage_only_floor_keeps_legacy_allowance_and_fixed_reserve() {
        let fixed = 5000 + (4 << 20); // Includes live K/V and CPU-partial reserves already.
        let raw_floor = fixed + 2 * 65536 + 4096;
        assert_eq!(stage_only_minimum(fixed, 2, 65536, 4096, false), raw_floor);
        assert_eq!(stage_only_minimum(fixed, 2, 65536, 4096, true), raw_floor + 32768 + (2 << 20));
    }
}

#[cfg(test)]
mod output_head_z_tests {
    use super::{bytemuck_bytes, Backend, Operand, Scores, VERIFY_MAX};

    #[test]
    fn output_head_z_matches_cpu_and_handles_temp_replay_and_nan() {
        let Ok(mut gpu) = Backend::new(0, 512 << 20) else { return };
        let shape = crate::shape::QWEN38;
        gpu.set_shape(shape).unwrap();
        let h = shape.hidden;
        let s = shape.hc_width();
        let r = shape.hc_rank;
        let vocab = 1024usize;

        let norm = vec![1.0f32; s];
        let down: Vec<f32> = (0..r * s).map(|i| (((i * 37) % 19) as f32 - 9.0) * 1e-3).collect();
        let up: Vec<f32> = (0..s * r).map(|i| (((i * 29) % 17) as f32 - 8.0) * 1e-3).collect();
        let head: Vec<f32> = (0..vocab * h).map(|i| (((i * 53) % 23) as f32 - 11.0) * 2e-3).collect();
        let operands = vec![
            Operand::bytes("test.hc_norm", bytemuck_bytes(&norm), 0, 1, s as u64),
            Operand::bytes("test.hc_down", bytemuck_bytes(&down), 0, r as u64, s as u64),
            Operand::bytes("test.hc_up", bytemuck_bytes(&up), 0, s as u64, r as u64),
            Operand::bytes("test.output", bytemuck_bytes(&head), 0, vocab as u64, h as u64),
        ];

        // Build VERIFY_MAX distinct rows; test both steps=1 and steps=VERIFY_MAX, plus two temperatures
        // (verifying CUDA graph replay reads updated inv_temp from device memory).
        let rows_all: Vec<f32> = (0..VERIFY_MAX * s)
            .map(|i| (((i * 41 + 7) % 31) as f32 - 15.0) * 0.05)
            .collect();

        for &steps in &[1usize, VERIFY_MAX] {
            let input = &rows_all[..steps * s];
            let (full_tokens, full_scores, _) = gpu.output_head(&operands, input, true, 0, false, None, None).unwrap();
            let Some(Scores::Logits(full_logits)) = full_scores else { panic!("expected full logits") };
            for &temp in &[0.8f64, 1.4f64] {
                let inv_temp = (1.0 / temp) as f32;
                let (z_tokens, z_scores, _) =
                    gpu.output_head(&operands, input, true, 32, false, None, Some(inv_temp)).unwrap();
                assert_eq!(z_tokens, full_tokens);
                let Some(Scores::TopZ { rows, totals }) = z_scores else { panic!("expected TopZ") };
                assert_eq!(rows.len(), steps);
                assert_eq!(totals.len(), steps);
                for row_idx in 0..steps {
                    let row = &full_logits[row_idx * vocab..(row_idx + 1) * vocab];
                    let mut pairs: Vec<(f32, u32)> = row.iter().enumerate().map(|(i, &v)| (v, i as u32)).collect();
                    pairs.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
                    assert_eq!(rows[row_idx], pairs[..32]);
                    let peak = f64::from(pairs[0].0);
                    let ref_z: f64 = row.iter().map(|&v| ((f64::from(v) - peak) * f64::from(inv_temp)).exp()).sum();
                    let rel = (totals[row_idx] - ref_z).abs() / ref_z;
                    assert!(rel < 1e-4, "steps={steps} temp={temp} row={row_idx}: gpu={} ref={} rel={rel}", totals[row_idx], ref_z);
                }
            }
        }

        // Invalid inv_temp values must be rejected explicitly (never silently downgraded to Top).
        let one_row = &rows_all[..s];
        assert!(gpu.output_head(&operands, one_row, true, 32, false, None, Some(0.0)).is_err());
        assert!(gpu.output_head(&operands, one_row, true, 32, false, None, Some(f32::NAN)).is_err());
        assert!(gpu.output_head(&operands, one_row, true, 32, false, None, Some(f32::INFINITY)).is_err());
        assert!(gpu.output_head(&operands, one_row, true, 32, true, None, Some(1.0)).is_err());

        // Non-finite host input is rejected upfront; GPU-produced NaN logits (e.g. NaN head weight)
        // must not read out-of-bounds and must yield NaN Z.
        let nan_row = vec![f32::NAN; s];
        assert!(gpu.output_head(&operands, &nan_row, true, 16, false, None, Some(1.0)).is_err());

        let nan_head = vec![f32::NAN; vocab * h];
        let mut nan_operands = operands.clone();
        nan_operands[3] = Operand::bytes("test.output_nan", bytemuck_bytes(&nan_head), 0, vocab as u64, h as u64);
        let (_toks, nan_scores, _) = gpu.output_head(&nan_operands, one_row, true, 16, false, None, Some(1.0)).unwrap();
        let Some(Scores::TopZ { totals, .. }) = nan_scores else { panic!("expected TopZ") };
        assert!(totals[0].is_nan(), "expected NaN Z on NaN logits, got {}", totals[0]);
    }
}

#[cfg(test)]
mod wave4_gpu_tests {
    use super::{bytemuck_bytes, Backend, Operand, VisionResident};
    use crate::formats;

    #[test]
    fn vision_resident_releases_on_explicit_release_and_make_room() {
        let Ok(mut gpu) = Backend::new(0, 64 << 20) else { return };
        let used0 = gpu.memory().unwrap().0;
        let buf = gpu.buffer_unset(16 << 20).unwrap();
        gpu.vision_resident = Some(VisionResident {
            key: (1, None, 2560, "test".into()),
            buffer: buf,
            block_offsets: Vec::new(),
            merger_offsets: ([0; 2], [0; 4]),
        });
        assert!(gpu.memory().unwrap().0 >= used0 + (16 << 20));
        assert!(gpu.release_vision_resident().unwrap());
        assert!(gpu.vision_resident.is_none());
        assert_eq!(gpu.memory().unwrap().0, used0);
        assert!(!gpu.release_vision_resident().unwrap());

        // Re-attach and verify make_room drops resident cache when free VRAM is tight.
        let buf2 = gpu.buffer_unset(32 << 20).unwrap();
        gpu.vision_resident = Some(VisionResident {
            key: (2, None, 2560, "test2".into()),
            buffer: buf2,
            block_offsets: Vec::new(),
            merger_offsets: ([0; 2], [0; 4]),
        });
        let let_go = gpu.make_room(40 << 20).unwrap();
        assert!(!let_go, "evicting vision_resident alone should satisfy make_room");
        assert!(gpu.vision_resident.is_none());
    }

    #[test]
    fn dflash2_ring_save_restore_roundtrip_including_wraparound() {
        let Ok(mut gpu) = Backend::new(0, 512 << 20) else { return };
        gpu.set_shape(crate::shape::QWEN38).unwrap();

        let q8_bytes = |rows: usize, cols: usize, seed: usize| -> Vec<u8> {
            let mut vals = vec![0.0f32; rows * cols];
            for (i, v) in vals.iter_mut().enumerate().step_by(97) {
                *v = (((i + seed) % 13) as f32 - 6.0) * 0.05;
            }
            formats::quantize_q8_0(&vals)
        };
        let f32_bytes = |len: usize, val: f32| -> Vec<u8> {
            bytemuck_bytes(&vec![val; len]).to_vec()
        };

        let hidden = 2560usize;
        let feat = 5 * hidden;
        let q_dim = 4096usize;
        let kv_dim = 1024usize;
        let inter = 7680usize;
        let conv_proj = 640usize;

        let b_fc = q8_bytes(hidden, feat, 1);
        let b_hnorm = f32_bytes(hidden, 1.0);
        let b_norm = f32_bytes(hidden, 1.0);
        let b_hproj = q8_bytes(256, hidden, 2);
        let b_cbase = f32_bytes(4 * hidden, 0.25);
        let b_kproj = q8_bytes(conv_proj, hidden, 3);
        let b_q = q8_bytes(q_dim, hidden, 4);
        let b_k = q8_bytes(kv_dim, hidden, 5);
        let b_v = q8_bytes(kv_dim, hidden, 6);
        let b_o = q8_bytes(hidden, q_dim, 7);
        let b_qknorm = f32_bytes(128, 1.0);
        let b_gate = q8_bytes(inter, hidden, 8);
        let b_down = q8_bytes(hidden, inter, 9);

        let op_fc = Operand::bytes("df2.fc", &b_fc, 8, hidden as u64, feat as u64);
        let op_hnorm = Operand::bytes("df2.hnorm", &b_hnorm, 0, 1, hidden as u64);
        let op_norm = Operand::bytes("df2.norm", &b_norm, 0, 1, hidden as u64);
        let op_hproj = Operand::bytes("df2.hproj", &b_hproj, 8, 256, hidden as u64);
        let op_conv_base = Operand::bytes("df2.cbase", &b_cbase, 0, 1, (4 * hidden) as u64);
        let op_kproj = Operand::bytes("df2.kproj", &b_kproj, 8, conv_proj as u64, hidden as u64);
        let op_q = Operand::bytes("df2.q", &b_q, 8, q_dim as u64, hidden as u64);
        let op_k = Operand::bytes("df2.k", &b_k, 8, kv_dim as u64, hidden as u64);
        let op_v = Operand::bytes("df2.v", &b_v, 8, kv_dim as u64, hidden as u64);
        let op_o = Operand::bytes("df2.o", &b_o, 8, hidden as u64, q_dim as u64);
        let op_qknorm = Operand::bytes("df2.qknorm", &b_qknorm, 0, 1, 128);
        let op_gate = Operand::bytes("df2.gate", &b_gate, 8, inter as u64, hidden as u64);
        let op_down = Operand::bytes("df2.down", &b_down, 8, hidden as u64, inter as u64);

        let mut ops = Vec::with_capacity(crate::gpu::DFLASH2_GPU_OPERANDS);
        ops.extend([op_fc, op_hnorm.clone(), op_norm, op_hproj]);
        for _ in 0..crate::dflash2::LAYERS {
            ops.extend([
                op_hnorm.clone(), op_conv_base.clone(), op_kproj.clone(),
                op_q.clone(), op_k.clone(), op_v.clone(), op_o.clone(),
                op_qknorm.clone(), op_qknorm.clone(),
                op_hnorm.clone(), op_conv_base.clone(), op_kproj.clone(),
                op_gate.clone(), op_gate.clone(), op_down.clone(),
            ]);
        }
        gpu.dflash2_create(&ops).unwrap();

        // 1. Empty ring save/restore roundtrip.
        let empty = gpu.dflash2_save_ring().unwrap();
        assert_eq!((empty.ring_begin, empty.ring_end, empty.data.len()), (0, 0, 0));
        gpu.dflash2_restore_ring(&empty).unwrap();

        // 2. Wrap-around across the 2048-position boundary: [2040, 2060) spans slots 2040..2048 and 0..12.
        let rows = 20usize;
        let tap: Vec<f32> = (0..rows * feat).map(|i| (((i * 17 + 3) % 29) as f32 - 14.0) * 0.02).collect();
        gpu.dflash2_ingest_host(&tap, 2040, rows).unwrap();
        let snap1 = gpu.dflash2_save_ring().unwrap();
        assert_eq!((snap1.ring_begin, snap1.ring_end), (2040, 2060));
        assert_eq!(snap1.data.len(), crate::dflash2::LAYERS * 2 * rows * kv_dim * 2);
        assert!(snap1.data.iter().any(|&b| b != 0), "ingested KV ring should be non-zero");

        // Reset to different position, overwrite some slots, then restore snap1 and verify bit-exact match.
        gpu.dflash2_reset(0).unwrap();
        let other: Vec<f32> = vec![0.123; 4 * feat];
        gpu.dflash2_ingest_host(&other, 0, 4).unwrap();
        gpu.dflash2_restore_ring(&snap1).unwrap();
        let snap2 = gpu.dflash2_save_ring().unwrap();
        assert_eq!((snap2.ring_begin, snap2.ring_end), (2040, 2060));
        assert_eq!(snap2.data, snap1.data, "wrap-around DFlash2 ring restore must be bit-exact");

        // 3. Invalid buffer length must fail without corrupting ring bounds.
        let mut bad = snap1;
        bad.data.pop();
        assert!(gpu.dflash2_restore_ring(&bad).is_err());
    }

    #[test]
    fn moe_router_bias_validates_bounds_and_attaches_to_plan() {
        let Ok(mut gpu) = Backend::new(0, 512 << 20) else { return };
        let shape = crate::shape::QWEN38;
        gpu.set_shape(shape).unwrap();
        gpu.configure_gemm(2, true).unwrap();
        gpu.state("@moe:workspace", 16 * super::MOE_ROW + 65536, 1, false).unwrap();
        let (h, w, e) = (shape.hidden, shape.expert_width, shape.experts);
        let sh_gate = vec![0u8; w * h * 4];
        let sh_down = vec![0u8; h * w * 4];
        let router = vec![0u8; e * h * 4];
        let mix = vec![0u8; h * 4];
        let ops = [
            Operand::bytes("rb.sh_gate", &sh_gate, 0, w as u64, h as u64),
            Operand::bytes("rb.sh_up", &sh_gate, 0, w as u64, h as u64),
            Operand::bytes("rb.sh_down", &sh_down, 0, h as u64, w as u64),
            Operand::bytes("rb.router", &router, 0, e as u64, h as u64),
            Operand::bytes("rb.mix", &mix, 0, 1, h as u64),
        ];
        // Dummy host banks (valid length for 512 experts of IQ4_NL = 18 bytes / 32 vals).
        let bank_gu = vec![0u8; e * w * (h / 32) * 18];
        let bank_dn = vec![0u8; e * h * (w / 32) * 18];
        gpu.register_hybrid_moe("blk.0.", &ops, [&bank_gu, &bank_gu, &bank_dn], e as u64, [20, 20, 20]).unwrap();

        let keep = crate::model::ranking_qwen38::ExpertKeep::new(320).unwrap();
        let bias = keep.router_bias(0).unwrap();
        assert_eq!(gpu.set_moe_router_bias("blk.0.", &bias).unwrap(), 1);
        // Mismatched length must fail cleanly before mutating cache.
        assert!(gpu.set_moe_router_bias("blk.0.", &bias[..e - 1]).is_err());
        // Overwriting an already-attached bias with updated values succeeds cleanly.
        let keep256 = crate::model::ranking_qwen38::ExpertKeep::new(256).unwrap();
        let bias256 = keep256.router_bias(0).unwrap();
        assert_eq!(gpu.set_moe_router_bias("blk.0.", &bias256).unwrap(), 1);
        // Unknown prefix returns 0 attached plans.
        assert_eq!(gpu.set_moe_router_bias("blk.99.", &bias).unwrap(), 0);

        // Active mask validation: attach valid 320-expert mask, reject wrong length, reject < top_k active, overwrite cleanly.
        let mask320: Vec<u8> = (0..e).map(|ex| u8::from(keep.allows(0, ex))).collect();
        assert_eq!(gpu.set_moe_active_mask("blk.0.", &mask320).unwrap(), 1);
        assert!(gpu.set_moe_active_mask("blk.0.", &mask320[..e - 1]).is_err());
        let mut too_few = vec![0u8; e];
        for b in &mut too_few[..5] { *b = 1; }
        assert!(gpu.set_moe_active_mask("blk.0.", &too_few).is_err());
        let mask256: Vec<u8> = (0..e).map(|ex| u8::from(keep256.allows(0, ex))).collect();
        assert_eq!(gpu.set_moe_active_mask("blk.0.", &mask256).unwrap(), 1);
        assert_eq!(gpu.set_moe_active_mask("blk.99.", &mask256).unwrap(), 0);
    }

    #[test]
    fn resident_moe_compact_odd_keep_registers_and_matches_masked_routing() {
        let Ok(mut gpu) = Backend::new(0, 1024 << 20) else { return };
        let shape = crate::shape::QWEN38;
        gpu.set_shape(shape).unwrap();
        gpu.configure_gemm(2, true).unwrap();
        gpu.prefill_capacity = 16;
        gpu.state("@moe:workspace", 16 * super::MOE_ROW + 65536, 1, false).unwrap();
        let (h, w, full_e) = (shape.hidden, shape.expert_width, shape.experts);
        let keep_n = 321usize; // Odd keep count verifies dynamic non-even experts and TP=2 half geometry.
        let keep = crate::model::ranking_qwen38::ExpertKeep::new(keep_n).unwrap();
        let kept_ids = keep.kept_ids(0).unwrap();

        // Build deterministic F32 router weights (exact BF16 values) with intentional ties among kept experts.
        let mut router_f32 = vec![0.0f32; full_e * h];
        for e in 0..full_e {
            let v = if e % 17 == 0 { 0.5f32 } else { ((e as i32 * 37 % 61) - 30) as f32 * 0.03125 };
            for c in 0..h {
                router_f32[e * h + c] = if c % 8 == 0 { v } else { 0.0 };
            }
        }
        let mut compact_router_f32 = Vec::with_capacity(keep_n * h * 4);
        for &id in &kept_ids {
            compact_router_f32.extend_from_slice(bytemuck_bytes(&router_f32[id * h..(id + 1) * h]));
        }
        let compact_router_bf16 = super::narrow_bf16(&compact_router_f32, "test.compact_router").unwrap();

        // 1) Verify resident MoE registration with compacted 321-expert banks via multi-piece Data::Gather + Data::Inline router
        //    (both full single-GPU and TP=2 odd rank-1 slice count=161). Use Q2_0 (kind 42: 18 B / 64 vals) to stay compact.
        let q2_row_h = (h / 64) * 18;
        let q2_row_w = (w / 64) * 18;
        let per_gu = w * q2_row_h;
        let per_dn = h * q2_row_w;
        let bank_gu: Vec<u8> = (0..keep_n * per_gu).map(|i| ((i * 7 + 3) & 0xff) as u8).collect();
        let bank_dn: Vec<u8> = (0..keep_n * per_dn).map(|i| ((i * 11 + 5) & 0xff) as u8).collect();
        let sh_gu = vec![0u8; per_gu];
        let sh_dn = vec![0u8; per_dn];
        let mix = vec![0u8; h * 4];
        fn gather_split<'a>(key: &str, buf: &'a [u8], rows: u64, cols: u64, split: usize) -> Operand<'a> {
            Operand {
                key: key.into(),
                data: super::Data::Gather(vec![
                    super::Piece { source: &buf[..split], at: 0, columns: None },
                    super::Piece { source: &buf[split..], at: split as u64, columns: None },
                ]),
                kind: 42,
                rows,
                cols,
            }
        }
        let ops_full = [
            gather_split("c321.gate", &bank_gu, (keep_n * w) as u64, h as u64, 160 * per_gu),
            gather_split("c321.up", &bank_gu, (keep_n * w) as u64, h as u64, 160 * per_gu),
            gather_split("c321.down", &bank_dn, (keep_n * h) as u64, w as u64, 160 * per_dn),
            Operand::bytes("c321.sh_gate", &sh_gu, 42, w as u64, h as u64),
            Operand::bytes("c321.sh_up", &sh_gu, 42, w as u64, h as u64),
            Operand::bytes("c321.sh_down", &sh_dn, 42, h as u64, w as u64),
            Operand { key: "c321.router".into(), data: super::Data::Inline(&compact_router_bf16), kind: 30, rows: keep_n as u64, cols: h as u64 },
            Operand::bytes("c321.mix", &mix, 0, 1, h as u64),
        ];
        gpu.register_resident_moe("blk.0.", &ops_full, keep_n as u64, 0, keep_n as u64, true, false).unwrap();

        // Also validate odd TP=2 second half (first=160, count=161, experts=321) via Data::Gather + Data::Inline.
        let count1 = 161usize;
        let ops_part = [
            gather_split("c321p.gate", &bank_gu[..count1 * per_gu], (count1 * w) as u64, h as u64, 80 * per_gu),
            gather_split("c321p.up", &bank_gu[..count1 * per_gu], (count1 * w) as u64, h as u64, 80 * per_gu),
            gather_split("c321p.down", &bank_dn[..count1 * per_dn], (count1 * h) as u64, w as u64, 80 * per_dn),
            Operand::bytes("c321p.sh_gate", &sh_gu, 42, w as u64, h as u64),
            Operand::bytes("c321p.sh_up", &sh_gu, 42, w as u64, h as u64),
            Operand::bytes("c321p.sh_down", &sh_dn, 42, h as u64, w as u64),
            Operand { key: "c321p.router".into(), data: super::Data::Inline(&compact_router_bf16), kind: 30, rows: keep_n as u64, cols: h as u64 },
            Operand::bytes("c321p.mix", &mix, 0, 1, h as u64),
        ];
        gpu.register_resident_moe("blk.1.", &ops_part, keep_n as u64, 160, count1 as u64, true, false).unwrap();

        // 2) Verify routing parity: masked 512-expert router vs compacted 321-expert router (sorted original IDs)
        //    must select the exact same original expert IDs in identical order (including tie-breaking) and matching probs.
        let full_router_bf16 = super::narrow_bf16(bytemuck_bytes(&router_f32), "test.full_router").unwrap();
        let x: Vec<f32> = (0..h).map(|c| ((c * 13 % 17) as f32 - 8.0) * 0.125).collect();
        let mask: Vec<u8> = (0..full_e).map(|e| u8::from(keep.allows(0, e))).collect();
        let bias = keep.router_bias(0).unwrap();
        let masked_res = gpu.route_check_with_mask(
            (&full_router_bf16, 30),
            (&mix, 0),
            full_e as u64,
            &x,
            Some(&bias),
            Some(&mask),
            1,
            0,
        ).unwrap();
        let compact_res = gpu.route_check_with_mask(
            (&compact_router_bf16, 30),
            (&mix, 0),
            keep_n as u64,
            &x,
            None,
            None,
            1,
            0,
        ).unwrap();
        let mapped_compact_ids: Vec<i32> = compact_res.selected.iter().map(|&cid| kept_ids[cid as usize] as i32).collect();
        assert_eq!(mapped_compact_ids, masked_res.selected, "compacted routing must preserve exact selected expert IDs & tie-breaking");
        for (a, b) in compact_res.probabilities.iter().zip(&masked_res.probabilities) {
            assert!((a - b).abs() < 1e-6, "probability mismatch: compact={a} vs masked={b}");
        }
    }

    pub(super) fn random_blocks(seed: &mut u64, kind: u32, values: usize) -> Vec<u8> {
        let mut next = || {
            *seed ^= *seed << 13;
            *seed ^= *seed >> 7;
            *seed ^= *seed << 17;
            *seed
        };
        let (per, bytes) = match kind {
            8 => (32, 34),
            12 => (256, 144),
            13 => (256, 176),
            14 => (256, 210),
            17 => (256, 74),
            18 => (256, 98),
            20 => (32, 18),
            22 => (256, 82),
            42 => (64, 18),
            _ => panic!("unsupported test block kind {kind}"),
        };
        let mut out: Vec<u8> = (0..(values / per) * bytes).map(|_| next() as u8).collect();
        for blk in out.chunks_exact_mut(bytes) {
            match kind {
                12 | 13 => {
                    blk[..2].copy_from_slice(&0x2c00u16.to_le_bytes());
                    blk[2..4].copy_from_slice(&0x2800u16.to_le_bytes());
                }
                14 => {
                    blk[208..210].copy_from_slice(&0x2c00u16.to_le_bytes());
                }
                _ => {
                    blk[..2].copy_from_slice(&0x2c00u16.to_le_bytes());
                }
            }
        }
        out
    }

    #[test]
    fn track_c_q8_0_deferred_mark_uploaded_soa_repack_and_draft_vocabulary() {
        crate::gpu::load_iq_tables().unwrap();
        let Ok(mut gpu) = Backend::new(0, 512 << 20) else { return };
        gpu.set_shape(crate::shape::QWEN4).unwrap();
        gpu.wide_q8_decode().unwrap();

        let (rows, cols) = (2048usize, crate::shape::QWEN4.hidden);
        let split = rows / 2;
        assert_eq!(rows % 16, 0);
        assert_eq!(split % 16, 0);
        let mut seed = 0x7a1c_9e37_79b9_7f4au64;
        let head_bytes = random_blocks(&mut seed, 8, rows * cols);
        let lower_bytes = &head_bytes[..head_bytes.len() / 2];
        // Use the exact key convention produced by Model::projection("output.weight") and Group::pin_head.
        let head_op = Operand::bytes("output.weight:None", &head_bytes, 8, rows as u64, cols as u64);
        let lower_op = Operand::bytes("output.weight:None:rows0", lower_bytes, 8, split as u64, cols as u64);
        let unmarked_op = Operand::bytes("track_c.unmarked", &head_bytes, 8, rows as u64, cols as u64);

        // Deferred upload path (Model::open): allocate via pin(), fill via write(), then mark_uploaded() for head + split head only.
        gpu.defer_uploads();
        gpu.pin(&[head_op.clone(), lower_op.clone(), unmarked_op.clone()]).unwrap();
        let pending = gpu.take_pending();
        assert_eq!(pending.len(), 3);
        gpu.write(&pending[0], &head_bytes).unwrap();
        gpu.write(&pending[1], lower_bytes).unwrap();
        gpu.write(&pending[2], &head_bytes).unwrap();
        gpu.mark_uploaded(pending[0].pointer).unwrap();
        gpu.mark_uploaded(pending[1].pointer).unwrap();

        // Missing bare key must return None; unmarked allocation must fail closed (never repacked).
        assert_eq!(gpu.repack_q8_soa_key("output.weight").unwrap(), None);
        assert_eq!(gpu.repack_q8_soa_key("track_c.unmarked").unwrap(), Some(false));
        let repacked = gpu.repack_q8_soa_key("output.weight:None").unwrap();
        let repacked_low = gpu.repack_q8_soa_key("output.weight:None:rows0").unwrap();
        #[cfg(feature = "cuda")]
        {
            assert_eq!(repacked, Some(true), "CUDA must repack output.weight:None into Q8_0 16-row SoA");
            assert_eq!(repacked_low, Some(true), "CUDA must repack output.weight:None:rows0 into Q8_0 16-row SoA");
        }
        #[cfg(feature = "hip")]
        {
            eprintln!("track_c repack_q8_soa_key main={repacked:?} low={repacked_low:?}");
            if gpu.hybrid_supported().unwrap_or(false) {
                assert_eq!(repacked, Some(true), "RDNA4 HIP must repack output.weight:None into Q8_0 SoA");
                assert_eq!(repacked_low, Some(true), "RDNA4 HIP must repack output.weight:None:rows0 into Q8_0 SoA");
            }
        }

        // Compare repacked head & split-head projections against unmarked native Q8_0 head.
        let x: Vec<f32> = (0..cols).map(|c| (((c * 19 + 5) % 23) as f32 - 11.0) * 0.1).collect();
        let got_repacked = gpu.project_many(&[(head_op.clone(), &x[..])]).unwrap().remove(0);
        let got_lower = gpu.project_many(&[(lower_op, &x[..])]).unwrap().remove(0);
        let got_native = gpu.project_many(&[(unmarked_op, &x[..])]).unwrap().remove(0);
        assert_eq!(got_repacked.len(), rows);
        assert_eq!(got_lower.len(), split);
        for (r, (&a, &b)) in got_repacked.iter().zip(&got_native).enumerate() {
            assert!(a.is_finite() && b.is_finite(), "non-finite logit at row {r}");
            assert!((a - b).abs() <= 1e-4 * b.abs().max(1.0), "row {r} mismatch: repacked={a} vs native={b}");
        }
        for (r, (&a, &b)) in got_lower.iter().zip(&got_native[..split]).enumerate() {
            assert!((a - b).abs() <= 1e-4 * b.abs().max(1.0), "split row {r} mismatch: repacked_low={a} vs native={b}");
        }

        // Exercise draft_vocabulary (draft_gather_rows_q8_soa when repacked on RDNA4) on head_op.
        let extras = [1024u32, 1200, 1535, 2047];
        gpu.draft_vocabulary(&head_op, 1024, &extras, true).unwrap();
        let (v_rows, v_extras, _read_rows) = gpu.draft_vocabulary_info(rows as u64, 32).unwrap();
        assert_eq!((v_rows, v_extras), (1024, extras.len() as u64));
    }

    #[test]
    fn track_e_qwen4_iq2_xs_soa_and_iq_down_q8_decode_verify_prefill() {
        crate::gpu::load_iq_tables().unwrap();
        let shape = crate::shape::QWEN4;
        let (h, w, s, r) = (shape.hidden, shape.expert_width, shape.hc_width(), shape.hc_rank);
        let experts = 16usize;

        for down_kind in [22u32, 18u32] {
            let Ok(mut gpu) = Backend::new(0, 1024 << 20) else { return };
            gpu.set_shape(shape).unwrap();
            gpu.wide_q8_decode().unwrap();
            gpu.configure_gemm(2, true).unwrap();
            gpu.prefill_capacity = 16;
            gpu.state("@moe:workspace", 16 * super::MOE_ROW + 65536, 1, false).unwrap();
            gpu.state("@delta:blk.0.", shape.delta_value_heads as u64 * 128, 128, false).unwrap();
            gpu.state("@conv:blk.0.", 4, shape.delta_channels() as u64, false).unwrap();

            let mut seed = 0x517c_c1b7_2722_0a95u64 ^ u64::from(down_kind);
            let bank_gate = random_blocks(&mut seed, 17, experts * w * h);
            let bank_up = random_blocks(&mut seed, 17, experts * w * h);
            let bank_down = random_blocks(&mut seed, down_kind, experts * h * w);
            let sh_gate = random_blocks(&mut seed, 8, w * h);
            let sh_up = random_blocks(&mut seed, 8, w * h);
            let sh_down = random_blocks(&mut seed, 8, h * w);

            let router_f32: Vec<f32> = (0..experts * h).map(|i| (((i * 31 + 7) % 19) as f32 - 9.0) * 0.03125).collect();
            let router_bf16 = super::narrow_bf16(bytemuck_bytes(&router_f32), "te.router").unwrap();
            let mix_f32 = vec![0.25f32; h];
            let mix_bf16 = super::narrow_bf16(bytemuck_bytes(&mix_f32), "te.mix").unwrap();

            let moe_ops = [
                Operand::bytes("te.gate", &bank_gate, 17, (experts * w) as u64, h as u64),
                Operand::bytes("te.up", &bank_up, 17, (experts * w) as u64, h as u64),
                Operand::bytes("te.down", &bank_down, down_kind, (experts * h) as u64, w as u64),
                Operand::bytes("te.sh_gate", &sh_gate, 8, w as u64, h as u64),
                Operand::bytes("te.sh_up", &sh_up, 8, w as u64, h as u64),
                Operand::bytes("te.sh_down", &sh_down, 8, h as u64, w as u64),
                Operand::bytes("te.router", &router_bf16, 30, experts as u64, h as u64),
                Operand::bytes("te.mix", &mix_bf16, 30, 1, h as u64),
            ];
            gpu.register_resident_moe("blk.0.", &moe_ops, experts as u64, 0, experts as u64, true, false).unwrap();
            // Pack IQ2_XS (17) gate/up banks into SoA layout before running decode/verify/prefill.
            gpu.experts_finalize().unwrap();

            // Minimal Qwen4 DeltaNet layer 0 (attention projections zeroed so recurrent state stays 0 and MoE dominates).
            let ones_s = bytemuck_bytes(&vec![1.0f32; s]).to_vec();
            let hc_down_z = vec![0u8; r * (s / 32) * 34];
            let hc_up_z = vec![0u8; s * (r / 32) * 34];
            let mut hc_bias_f32 = vec![0.0f32; 4 * s];
            for stream in 0..4 {
                for c in 0..h {
                    // pre-mix (row 0) and post-mix (row 1) active so MoE input/output are non-trivial.
                    hc_bias_f32[stream * h + c] = 0.25;
                }
            }
            let hc_bias = bytemuck_bytes(&hc_bias_f32).to_vec();
            let q8_zero = |rows: usize, cols: usize| vec![0u8; rows * (cols / 32) * 34];
            let gd_qkv = q8_zero(shape.delta_channels(), h);
            let gd_gate = q8_zero(shape.delta_value_heads * 128, h);
            let gd_beta = vec![0u8; shape.delta_value_heads * h * 2];
            let gd_alpha = vec![0u8; shape.delta_value_heads * h * 2];
            let gd_out = q8_zero(h, shape.delta_value_heads * 128);
            let gd_conv = vec![0u8; shape.delta_channels() * 4 * 4];
            let gd_a = vec![0u8; shape.delta_value_heads * 4];
            let gd_dt = vec![0u8; shape.delta_value_heads * 4];
            let gd_norm = bytemuck_bytes(&vec![1.0f32; 128]).to_vec();

            let hc_ops = [
                Operand::bytes("te.hc_norm", &ones_s, 0, 1, s as u64),
                Operand::bytes("te.hc_down", &hc_down_z, 8, r as u64, s as u64),
                Operand::bytes("te.hc_up", &hc_up_z, 8, s as u64, r as u64),
                Operand::bytes("te.hc_bias", &hc_bias, 0, 4, s as u64),
            ];
            let layer_ops = [
                hc_ops[0].clone(), hc_ops[1].clone(), hc_ops[2].clone(), hc_ops[3].clone(),
                Operand::bytes("te.qkv", &gd_qkv, 8, shape.delta_channels() as u64, h as u64),
                Operand::bytes("te.z", &gd_gate, 8, (shape.delta_value_heads * 128) as u64, h as u64),
                Operand::bytes("te.beta", &gd_beta, 30, shape.delta_value_heads as u64, h as u64),
                Operand::bytes("te.alpha", &gd_alpha, 30, shape.delta_value_heads as u64, h as u64),
                Operand::bytes("te.out", &gd_out, 8, h as u64, (shape.delta_value_heads * 128) as u64),
                Operand::bytes("te.conv", &gd_conv, 0, shape.delta_channels() as u64, 4),
                Operand::bytes("te.a", &gd_a, 0, 1, shape.delta_value_heads as u64),
                Operand::bytes("te.dt", &gd_dt, 0, 1, shape.delta_value_heads as u64),
                Operand::bytes("te.gnorm", &gd_norm, 0, 1, 128),
                hc_ops[0].clone(), hc_ops[1].clone(), hc_ops[2].clone(), hc_ops[3].clone(),
            ];
            gpu.register_decoder_layer(0, &layer_ops, 256).unwrap();

            let rows4: Vec<f32> = (0..4 * s)
                .map(|i| (((i * 29 + 11) % 31) as f32 - 15.0) * 0.08)
                .collect();
            let mut alone = Vec::with_capacity(4 * s);
            for t in 0..4 {
                let out = gpu.decode_span(0, 1, &rows4[t * s..(t + 1) * s], 0).unwrap();
                alone.extend_from_slice(&out);
            }
            let verified = gpu.verify_span(0, 1, &rows4, 0).unwrap();
            let prefilled = gpu.prefill_layers(0, 1, Some(&rows4), 0, 4, 4).unwrap();

            // Verify non-trivial MoE delta happened (output differs from input) and V=1 vs V=4 is bit-exact.
            let changed = alone.iter().zip(&rows4).any(|(a, b)| (a - b).abs() > 1e-4);
            assert!(changed, "down_kind={down_kind}: MoE output must be non-trivial");
            assert_eq!(
                verified.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                alone.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "down_kind={down_kind}: verify_span (V=4) must match single-token decode_span (V=1) bit-for-bit"
            );
            // Prefill (IQ2_XS SoA GEMM + IQ down GEMM) must agree closely with decode.
            let (mut diff_sq, mut ref_sq) = (0.0f64, 0.0f64);
            for (&a, &p) in alone.iter().zip(&prefilled) {
                assert!(p.is_finite(), "down_kind={down_kind}: prefill produced non-finite value");
                diff_sq += f64::from(a - p).powi(2);
                ref_sq += f64::from(a).powi(2);
            }
            let rel_err = (diff_sq / ref_sq.max(1e-12)).sqrt();
            assert!(rel_err < 2e-2, "down_kind={down_kind}: prefill vs decode rel_err={rel_err:.4e} too large");

            // Also compare SoA-finalized decode against native (non-finalized) decode on the identical weights.
            let Ok(mut gpu_native) = Backend::new(0, 1024 << 20) else { return };
            gpu_native.set_shape(shape).unwrap();
            gpu_native.configure_gemm(2, true).unwrap();
            gpu_native.prefill_capacity = 16;
            gpu_native.state("@moe:workspace", 16 * super::MOE_ROW + 65536, 1, false).unwrap();
            gpu_native.state("@delta:blk.0.", shape.delta_value_heads as u64 * 128, 128, false).unwrap();
            gpu_native.state("@conv:blk.0.", 4, shape.delta_channels() as u64, false).unwrap();
            gpu_native.register_resident_moe("blk.0.", &moe_ops, experts as u64, 0, experts as u64, true, false).unwrap();
            gpu_native.register_decoder_layer(0, &layer_ops, 256).unwrap();
            let native_out = gpu_native.decode_span(0, 1, &rows4[..s], 0).unwrap();
            let (mut ndiff_sq, mut nref_sq) = (0.0f64, 0.0f64);
            for (&a, &n) in alone[..s].iter().zip(&native_out) {
                ndiff_sq += f64::from(a - n).powi(2);
                nref_sq += f64::from(n).powi(2);
            }
            let soa_vs_native = (ndiff_sq / nref_sq.max(1e-12)).sqrt();
            assert!(soa_vs_native < 2e-2, "down_kind={down_kind}: SoA Q8 vs native F32 rel_err={soa_vs_native:.4e} too large");
        }
    }

    fn random_q8_scaled(seed: &mut u64, values: usize, scale_f16: u16) -> Vec<u8> {
        let mut out = random_blocks(seed, 8, values);
        let sb = scale_f16.to_le_bytes();
        for blk in out.chunks_exact_mut(34) {
            blk[0..2].copy_from_slice(&sb);
        }
        out
    }

    fn dequant_q8_0_to_f32_bytes(raw: &[u8]) -> Vec<u8> {
        assert_eq!(raw.len() % 34, 0, "Q8_0 buffer must be a multiple of 34 bytes");
        let mut out = Vec::with_capacity((raw.len() / 34) * 32 * 4);
        for blk in raw.chunks_exact(34) {
            let d = formats::f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
            for &b in &blk[2..34] {
                out.extend_from_slice(&(d * f32::from(b as i8)).to_le_bytes());
            }
        }
        out
    }

    #[test]
    fn qwen4_decode_opt_hc_int8_router_1gpu_and_kq8_down_zero_ulp_parity() {
        // Exercises the Qwen4 decode optimizations end-to-end on real Qwen4 dimensions (E=256, H=2048, F=512, K=8):
        // - RDNA4 INT8 v_dot4_i32_iu8 hc_decode_finish_q8 (and CUDA hc_decode_finish_q8_cuda) on both no-inject and inject sites + graph replay.
        // - 1-GPU moe_qwen4_router_shared Grid=96 (F=512, Q8_0 and Q5_K shared experts).
        // - resident_expert_down_kq8 skipping unused xs accumulation for Q6_K/Q8_0, and active DeltaNet Q8 SoA (cols=4096) V=1..=8 parity.
        crate::gpu::load_iq_tables().unwrap();
        let shape = crate::shape::QWEN4;
        let (h, w, s, r) = (shape.hidden, shape.expert_width, shape.hc_width(), shape.hc_rank);
        let experts = shape.experts; // 256

        let cases: &[(u32, u32, u32, bool)] = &[
            (12, 14, 8, true),   // UD-Q4_K_XL normal layer (Q4_K gate/up, Q6_K down, Q8_0 shared) + active DeltaNet Q8 SoA (cols=4096)
            (13, 13, 13, false), // Q5_K gate/up + Q5_K down + Q5_K shared (e.g. MTP / blk.40)
        ];

        for &(gu_kind, down_kind, sh_kind, active_deltanet) in cases {
            let Ok(mut gpu) = Backend::new(0, 1792 << 20) else { return };
            gpu.set_shape(shape).unwrap();
            gpu.wide_q8_decode().unwrap();
            gpu.configure_gemm(2, true).unwrap();
            gpu.prefill_capacity = 16;
            gpu.state("@moe:workspace", 16 * super::MOE_ROW + 65536, 1, false).unwrap();
            gpu.state("@delta:blk.0.", shape.delta_value_heads as u64 * 128, 128, false).unwrap();
            gpu.state("@conv:blk.0.", 4, shape.delta_channels() as u64, false).unwrap();

            let mut seed = 0x9e37_79b9_7f4a_7c15u64 ^ (u64::from(gu_kind) << 8) ^ u64::from(down_kind);
            let bank_gate = random_blocks(&mut seed, gu_kind, experts * w * h);
            let bank_up = random_blocks(&mut seed, gu_kind, experts * w * h);
            let bank_down = random_blocks(&mut seed, down_kind, experts * h * w);
            let sh_gate = random_blocks(&mut seed, sh_kind, w * h);
            let sh_up = random_blocks(&mut seed, sh_kind, w * h);
            let sh_down = random_blocks(&mut seed, sh_kind, h * w);

            // Bias router weights on columns 0..2 with pseudo-random background weights so tokens share
            // hot experts while exercising diverse non-trivial top-8 routing across V=1..=8.
            let mut router_f32 = vec![0.0f32; experts * h];
            for e in 0..experts {
                for c in 0..h {
                    router_f32[e * h + c] = if e < 4 {
                        if c == 0 { 4.0 } else { 0.0 }
                    } else if e == 4 {
                        if c == 1 { 3.5 } else { 0.0 }
                    } else if e == 5 {
                        if c == 2 { 3.5 } else { 0.0 }
                    } else {
                        (((e * 17 + c * 31 + 5) % 23) as f32 - 11.0) * 0.015625
                    };
                }
            }
            let router_bf16 = super::narrow_bf16(bytemuck_bytes(&router_f32), "q4opt.router").unwrap();
            let mix_f32: Vec<f32> = (0..h).map(|i| (((i * 7 + 3) % 13) as f32 - 6.0) * 0.03125).collect();
            let mix_bf16 = super::narrow_bf16(bytemuck_bytes(&mix_f32), "q4opt.mix").unwrap();

            let moe_ops = [
                Operand::bytes("q4opt.gate", &bank_gate, gu_kind, (experts * w) as u64, h as u64),
                Operand::bytes("q4opt.up", &bank_up, gu_kind, (experts * w) as u64, h as u64),
                Operand::bytes("q4opt.down", &bank_down, down_kind, (experts * h) as u64, w as u64),
                Operand::bytes("q4opt.sh_gate", &sh_gate, sh_kind, w as u64, h as u64),
                Operand::bytes("q4opt.sh_up", &sh_up, sh_kind, w as u64, h as u64),
                Operand::bytes("q4opt.sh_down", &sh_down, sh_kind, h as u64, w as u64),
                Operand::bytes("q4opt.router", &router_bf16, 30, experts as u64, h as u64),
                Operand::bytes("q4opt.mix", &mix_bf16, 30, 1, h as u64),
            ];
            gpu.register_resident_moe("blk.0.", &moe_ops, experts as u64, 0, experts as u64, true, false).unwrap();

            // Non-trivial HC weights so hc_decode_q8_partial + hc_decode_finish_q8 exercise real norm/down/SiLU/up/bias/mix on both sites.
            let hc_norm_f32: Vec<f32> = (0..s).map(|i| 0.75 + ((i % 7) as f32) * 0.08).collect();
            let hc_norm = bytemuck_bytes(&hc_norm_f32).to_vec();
            let hc_down = random_blocks(&mut seed, 8, r * s);
            let hc_up = random_blocks(&mut seed, 8, s * r);
            let hc_bias_f32: Vec<f32> = (0..4 * s).map(|i| (((i * 11 + 3) % 19) as f32 - 9.0) * 0.05).collect();
            let hc_bias = bytemuck_bytes(&hc_bias_f32).to_vec();

            let q8_zero = |rows: usize, cols: usize| vec![0u8; rows * (cols / 32) * 34];
            let (gd_qkv, gd_gate, gd_out, gd_beta, gd_alpha, gd_conv, gd_a, gd_dt) = if active_deltanet {
                let qkv = random_blocks(&mut seed, 8, shape.delta_channels() * h);
                let gate = random_blocks(&mut seed, 8, shape.delta_value_heads * 128 * h);
                let out = random_blocks(&mut seed, 8, h * shape.delta_value_heads * 128);
                let beta_f32: Vec<f32> = (0..shape.delta_value_heads * h).map(|i| (((i * 5 + 1) % 11) as f32 - 5.0) * 0.015625).collect();
                let alpha_f32: Vec<f32> = (0..shape.delta_value_heads * h).map(|i| (((i * 7 + 2) % 11) as f32 - 5.0) * 0.015625).collect();
                let beta = super::narrow_bf16(bytemuck_bytes(&beta_f32), "q4opt.beta").unwrap();
                let alpha = super::narrow_bf16(bytemuck_bytes(&alpha_f32), "q4opt.alpha").unwrap();
                let conv = bytemuck_bytes(&vec![0.125f32; shape.delta_channels() * 4]).to_vec();
                let a = bytemuck_bytes(&vec![0.5f32; shape.delta_value_heads]).to_vec();
                let dt = bytemuck_bytes(&vec![-0.25f32; shape.delta_value_heads]).to_vec();
                (qkv, gate, out, beta, alpha, conv, a, dt)
            } else {
                (
                    q8_zero(shape.delta_channels(), h),
                    q8_zero(shape.delta_value_heads * 128, h),
                    q8_zero(h, shape.delta_value_heads * 128),
                    vec![0u8; shape.delta_value_heads * h * 2],
                    vec![0u8; shape.delta_value_heads * h * 2],
                    vec![0u8; shape.delta_channels() * 4 * 4],
                    vec![0u8; shape.delta_value_heads * 4],
                    vec![0u8; shape.delta_value_heads * 4],
                )
            };
            let gd_norm = bytemuck_bytes(&vec![1.0f32; 128]).to_vec();

            let op_qkv = Operand::bytes("q4opt.qkv", &gd_qkv, 8, shape.delta_channels() as u64, h as u64);
            let op_z = Operand::bytes("q4opt.z", &gd_gate, 8, (shape.delta_value_heads * 128) as u64, h as u64);
            let op_out = Operand::bytes("q4opt.out", &gd_out, 8, h as u64, (shape.delta_value_heads * 128) as u64);
            let hc_ops = [
                Operand::bytes("q4opt.hc_norm", &hc_norm, 0, 1, s as u64),
                Operand::bytes("q4opt.hc_down", &hc_down, 8, r as u64, s as u64),
                Operand::bytes("q4opt.hc_up", &hc_up, 8, s as u64, r as u64),
                Operand::bytes("q4opt.hc_bias", &hc_bias, 0, 4, s as u64),
            ];
            let layer_ops = [
                hc_ops[0].clone(), hc_ops[1].clone(), hc_ops[2].clone(), hc_ops[3].clone(),
                op_qkv.clone(), op_z.clone(),
                Operand::bytes("q4opt.beta", &gd_beta, 30, shape.delta_value_heads as u64, h as u64),
                Operand::bytes("q4opt.alpha", &gd_alpha, 30, shape.delta_value_heads as u64, h as u64),
                op_out.clone(),
                Operand::bytes("q4opt.conv", &gd_conv, 0, shape.delta_channels() as u64, 4),
                Operand::bytes("q4opt.a", &gd_a, 0, 1, shape.delta_value_heads as u64),
                Operand::bytes("q4opt.dt", &gd_dt, 0, 1, shape.delta_value_heads as u64),
                Operand::bytes("q4opt.gnorm", &gd_norm, 0, 1, 128),
                hc_ops[0].clone(), hc_ops[1].clone(), hc_ops[2].clone(), hc_ops[3].clone(),
            ];
            gpu.register_decoder_layer(0, &layer_ops, 256).unwrap();
            if active_deltanet {
                // Repack dense Q8_0 weights (including 2048x4096 o_proj) into Q8 SoA to exercise the kwave8 path across V=1..=8.
                gpu.repack_q8_soa_key("q4opt.qkv").unwrap();
                gpu.repack_q8_soa_key("q4opt.z").unwrap();
                gpu.repack_q8_soa_key("q4opt.out").unwrap();
            }

            let mut rows8: Vec<f32> = (0..8 * s)
                .map(|i| (((i * 29 + 11) % 31) as f32 - 15.0) * 0.04)
                .collect();
            for t in 0..8 {
                for stream in 0..4 {
                    rows8[t * s + stream * h] = 2.0;
                    rows8[t * s + stream * h + 1] = if matches!(t, 0 | 2 | 5) { 2.0 } else { -1.0 };
                    rows8[t * s + stream * h + 2] = if matches!(t, 1 | 6) { 2.0 } else { -1.0 };
                }
            }

            // Collect V=1 sequential reference for 1..=8 tokens (with recurrent state reset before run).
            gpu.reset_state().unwrap();
            let mut alone = Vec::with_capacity(8 * s);
            for t in 0..8 {
                let out = gpu.decode_span(0, 1, &rows8[t * s..(t + 1) * s], t as u64).unwrap();
                assert!(out.iter().all(|v| v.is_finite()), "V=1 step {t} produced non-finite value");
                alone.extend_from_slice(&out);
            }
            assert!(
                alone.iter().zip(&rows8).any(|(a, b)| (a - b).abs() > 1e-3),
                "case ({gu_kind},{down_kind},{sh_kind}): layer output must be non-trivial"
            );

            // Check every V = 1..=8 (and a second graph replay of V = 8) matches sequential V = 1 bit-for-bit (0-ULP)!
            for v in 1..=8 {
                gpu.reset_state().unwrap();
                let verified = gpu.verify_span(0, 1, &rows8[..v * s], 0).unwrap();
                assert_eq!(
                    verified.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                    alone[..v * s].iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                    "case ({gu_kind},{down_kind},{sh_kind}) active_dn={active_deltanet} V={v}: verify_span must match V=1 bit-for-bit"
                );
                if v == 8 {
                    gpu.reset_state().unwrap();
                    let replay = gpu.verify_span(0, 1, &rows8[..v * s], 0).unwrap();
                    assert_eq!(
                        replay.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                        alone[..v * s].iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                        "case ({gu_kind},{down_kind},{sh_kind}) V=8 graph replay must match V=1 bit-for-bit"
                    );
                }
            }
        }
    }

    #[test]
    fn qwen4_hc_int8_finish_matches_f32_reference() {
        // Directly checks numerical accuracy of the Q8_0 INT8-dot HyperConnection path
        // (hc_decode_q8_partial + hc_decode_finish_q8 on RDNA4 / hc_decode_finish_q8_cuda on CUDA)
        // against the exact F32 HC path (hc_decode_partial + hc_decode_finish) using dequantized F32
        // copies of the same hc_down and hc_up weights on both the no-inject (DeltaNet) and inject (MoE) sites.
        crate::gpu::load_iq_tables().unwrap();
        let shape = crate::shape::QWEN4;
        let (h, w, s, r) = (shape.hidden, shape.expert_width, shape.hc_width(), shape.hc_rank);
        let experts = shape.experts;

        let mut seed = 0x517c_c1b7_2722_0a95u64;
        // Use realistic weight scales across MoE, HC, and DeltaNet so the layer stays O(1) without
        // 1e5 synthetic amplification (Q4_K/Q6_K sub-block scales reach 63x) and directly measures
        // HC INT8 vs F32 accuracy.
        let mut bank_gate = random_blocks(&mut seed, 12, experts * w * h);
        let mut bank_up = random_blocks(&mut seed, 12, experts * w * h);
        let mut bank_down = random_blocks(&mut seed, 14, experts * h * w);
        for blk in bank_gate.chunks_exact_mut(144).chain(bank_up.chunks_exact_mut(144)) {
            blk[0..2].copy_from_slice(&0x0400u16.to_le_bytes());
            blk[2..4].copy_from_slice(&0x0400u16.to_le_bytes());
        }
        for blk in bank_down.chunks_exact_mut(210) {
            blk[208..210].copy_from_slice(&0x0400u16.to_le_bytes());
        }
        let sh_gate = random_q8_scaled(&mut seed, w * h, 0x0800);
        let sh_up = random_q8_scaled(&mut seed, w * h, 0x0800);
        let sh_down = random_q8_scaled(&mut seed, h * w, 0x0800);

        // Well-separated router scores for experts 0..8 so small HC rounding differences cannot flip top-8 selection.
        let mut router_f32 = vec![0.0f32; experts * h];
        for e in 0..8 {
            router_f32[e * h] = 10.0 - e as f32 * 0.5;
        }
        let router_bf16 = super::narrow_bf16(bytemuck_bytes(&router_f32), "q4hcref.router").unwrap();
        let mix_f32: Vec<f32> = (0..h).map(|i| (((i * 7 + 3) % 13) as f32 - 6.0) * 0.03125).collect();
        let mix_bf16 = super::narrow_bf16(bytemuck_bytes(&mix_f32), "q4hcref.mix").unwrap();

        let hc_norm_f32: Vec<f32> = (0..s).map(|i| 0.75 + ((i % 7) as f32) * 0.08).collect();
        let hc_norm = bytemuck_bytes(&hc_norm_f32).to_vec();
        // Realistic Q8_0 weight scale (f16 2^-10 ~= 9.77e-4 -> weights in [-0.125, 0.125]) so HC
        // pre-activations stay in the active sigmoid region rather than saturating at +/-1e4.
        let hc_down_q8 = random_q8_scaled(&mut seed, r * s, 0x1400);
        let hc_up_q8 = random_q8_scaled(&mut seed, s * r, 0x1400);
        let hc_down_f32 = dequant_q8_0_to_f32_bytes(&hc_down_q8);
        let hc_up_f32 = dequant_q8_0_to_f32_bytes(&hc_up_q8);
        let hc_bias_f32: Vec<f32> = (0..4 * s).map(|i| (((i * 11 + 3) % 19) as f32 - 9.0) * 0.01).collect();
        let hc_bias = bytemuck_bytes(&hc_bias_f32).to_vec();

        let gd_qkv = random_q8_scaled(&mut seed, shape.delta_channels() * h, 0x0800);
        let gd_gate = random_q8_scaled(&mut seed, shape.delta_value_heads * 128 * h, 0x0800);
        let gd_out = random_q8_scaled(&mut seed, h * shape.delta_value_heads * 128, 0x0800);
        let beta_f32: Vec<f32> = (0..shape.delta_value_heads * h).map(|i| (((i * 5 + 1) % 11) as f32 - 5.0) * 0.015625).collect();
        let alpha_f32: Vec<f32> = (0..shape.delta_value_heads * h).map(|i| (((i * 7 + 2) % 11) as f32 - 5.0) * 0.015625).collect();
        let gd_beta = super::narrow_bf16(bytemuck_bytes(&beta_f32), "q4hcref.beta").unwrap();
        let gd_alpha = super::narrow_bf16(bytemuck_bytes(&alpha_f32), "q4hcref.alpha").unwrap();
        let gd_conv = bytemuck_bytes(&vec![0.125f32; shape.delta_channels() * 4]).to_vec();
        let gd_a = bytemuck_bytes(&vec![0.5f32; shape.delta_value_heads]).to_vec();
        let gd_dt = bytemuck_bytes(&vec![-0.25f32; shape.delta_value_heads]).to_vec();
        let gd_norm = bytemuck_bytes(&vec![1.0f32; 128]).to_vec();

        let mut rows8: Vec<f32> = (0..8 * s)
            .map(|i| (((i * 29 + 11) % 31) as f32 - 15.0) * 0.04)
            .collect();
        for t in 0..8 {
            for stream in 0..4 {
                rows8[t * s + stream * h] = 2.0;
            }
        }

        let run_mode = |use_f32_hc: bool| -> Option<(Vec<f32>, Vec<f32>)> {
            let Ok(mut gpu) = Backend::new(0, 1792 << 20) else { return None };
            gpu.set_shape(shape).unwrap();
            gpu.wide_q8_decode().unwrap();
            gpu.configure_gemm(2, true).unwrap();
            gpu.prefill_capacity = 16;
            gpu.state("@moe:workspace", 16 * super::MOE_ROW + 65536, 1, false).unwrap();
            gpu.state("@delta:blk.0.", shape.delta_value_heads as u64 * 128, 128, false).unwrap();
            gpu.state("@conv:blk.0.", 4, shape.delta_channels() as u64, false).unwrap();

            let moe_ops = [
                Operand::bytes("q4hcref.gate", &bank_gate, 12, (experts * w) as u64, h as u64),
                Operand::bytes("q4hcref.up", &bank_up, 12, (experts * w) as u64, h as u64),
                Operand::bytes("q4hcref.down", &bank_down, 14, (experts * h) as u64, w as u64),
                Operand::bytes("q4hcref.sh_gate", &sh_gate, 8, w as u64, h as u64),
                Operand::bytes("q4hcref.sh_up", &sh_up, 8, w as u64, h as u64),
                Operand::bytes("q4hcref.sh_down", &sh_down, 8, h as u64, w as u64),
                Operand::bytes("q4hcref.router", &router_bf16, 30, experts as u64, h as u64),
                Operand::bytes("q4hcref.mix", &mix_bf16, 30, 1, h as u64),
            ];
            gpu.register_resident_moe("blk.0.", &moe_ops, experts as u64, 0, experts as u64, true, false).unwrap();

            let (hc_kind, down_bytes, up_bytes) = if use_f32_hc {
                (0u32, hc_down_f32.as_slice(), hc_up_f32.as_slice())
            } else {
                (8u32, hc_down_q8.as_slice(), hc_up_q8.as_slice())
            };
            let hc_ops = [
                Operand::bytes("q4hcref.hc_norm", &hc_norm, 0, 1, s as u64),
                Operand::bytes("q4hcref.hc_down", down_bytes, hc_kind, r as u64, s as u64),
                Operand::bytes("q4hcref.hc_up", up_bytes, hc_kind, s as u64, r as u64),
                Operand::bytes("q4hcref.hc_bias", &hc_bias, 0, 4, s as u64),
            ];
            let layer_ops = [
                hc_ops[0].clone(), hc_ops[1].clone(), hc_ops[2].clone(), hc_ops[3].clone(),
                Operand::bytes("q4hcref.qkv", &gd_qkv, 8, shape.delta_channels() as u64, h as u64),
                Operand::bytes("q4hcref.z", &gd_gate, 8, (shape.delta_value_heads * 128) as u64, h as u64),
                Operand::bytes("q4hcref.beta", &gd_beta, 30, shape.delta_value_heads as u64, h as u64),
                Operand::bytes("q4hcref.alpha", &gd_alpha, 30, shape.delta_value_heads as u64, h as u64),
                Operand::bytes("q4hcref.out", &gd_out, 8, h as u64, (shape.delta_value_heads * 128) as u64),
                Operand::bytes("q4hcref.conv", &gd_conv, 0, shape.delta_channels() as u64, 4),
                Operand::bytes("q4hcref.a", &gd_a, 0, 1, shape.delta_value_heads as u64),
                Operand::bytes("q4hcref.dt", &gd_dt, 0, 1, shape.delta_value_heads as u64),
                Operand::bytes("q4hcref.gnorm", &gd_norm, 0, 1, 128),
                hc_ops[0].clone(), hc_ops[1].clone(), hc_ops[2].clone(), hc_ops[3].clone(),
            ];
            gpu.register_decoder_layer(0, &layer_ops, 256).unwrap();

            gpu.reset_state().unwrap();
            let v1 = gpu.decode_span(0, 1, &rows8[..s], 0).unwrap();
            gpu.reset_state().unwrap();
            let v8 = gpu.verify_span(0, 1, &rows8, 0).unwrap();
            Some((v1, v8))
        };

        let Some((q8_v1, q8_v8)) = run_mode(false) else { return };
        let Some((f32_v1, f32_v8)) = run_mode(true) else { return };

        let rel_l2 = |a: &[f32], b: &[f32]| -> f64 {
            let (mut d2, mut r2) = (0.0f64, 0.0f64);
            for (&x, &y) in a.iter().zip(b) {
                d2 += f64::from(x - y).powi(2);
                r2 += f64::from(y).powi(2);
            }
            (d2 / r2.max(1e-12)).sqrt()
        };
        let err_v1 = rel_l2(&q8_v1, &f32_v1);
        let err_v8 = rel_l2(&q8_v8, &f32_v8);
        let delta_norm: f64 = f32_v1.iter().zip(&rows8[..s]).map(|(&a, &b)| f64::from(a - b).powi(2)).sum::<f64>().sqrt();
        let ref_norm: f64 = f32_v1.iter().map(|&a| f64::from(a).powi(2)).sum::<f64>().sqrt();
        eprintln!("Qwen4 HC Q8 vs F32 ref: V=1 rel_err={err_v1:.4e}, V=8 rel_err={err_v8:.4e} (ref_norm={ref_norm:.3e}, delta_norm={delta_norm:.3e})");
        assert!(
            delta_norm / ref_norm > 5e-2,
            "layer delta must be non-trivial relative to residual (delta_norm/ref_norm={:.4e})",
            delta_norm / ref_norm
        );
        assert!(err_v1 < 2e-2, "Qwen4 HC Q8 vs F32 ref V=1 rel_err={err_v1:.4e} exceeds 2e-2");
        assert!(err_v8 < 2e-2, "Qwen4 HC Q8 vs F32 ref V=8 rel_err={err_v8:.4e} exceeds 2e-2");
    }

    #[test]
    fn dflash2_validate_draft_and_tp2_sum_conv_add_parity() {
        let shape = crate::shape::QWEN4;
        let hidden = shape.hidden;
        let feat = 5 * hidden;
        let q_dim = 2048usize;
        let kv_dim = 256usize;
        let inter = 6144usize;
        let conv_proj = 512usize;

        // Use realistic Q8_0 scale (f16 2^-12 ~= 2.44e-4 -> weights in [-0.031, 0.031], std ~= 0.018)
        // matching real DFlash2 drafter weights so 5-layer activations stay well-conditioned.
        let mut seed = 0x4242_1337_cafe_babeu64;
        let b_fc = random_q8_scaled(&mut seed, hidden * feat, 0x0c00);
        let b_hnorm = bytemuck_bytes(&vec![1.0f32; hidden]).to_vec();
        let b_norm = bytemuck_bytes(&vec![1.0f32; hidden]).to_vec();
        let b_hproj = random_q8_scaled(&mut seed, 256 * hidden, 0x0c00);
        let b_cbase = bytemuck_bytes(&(0..4 * hidden).map(|i| 0.125 + ((i % 5) as f32) * 0.05).collect::<Vec<_>>()).to_vec();
        let b_kproj = random_q8_scaled(&mut seed, conv_proj * hidden, 0x0c00);
        let b_q = random_q8_scaled(&mut seed, q_dim * hidden, 0x0c00);
        let b_k = random_q8_scaled(&mut seed, kv_dim * hidden, 0x0c00);
        let b_v = random_q8_scaled(&mut seed, kv_dim * hidden, 0x0c00);
        let b_o = random_q8_scaled(&mut seed, hidden * q_dim, 0x0c00);
        let b_qknorm = bytemuck_bytes(&vec![1.0f32; 128]).to_vec();
        let b_gate = random_q8_scaled(&mut seed, inter * hidden, 0x0c00);
        let b_up = random_q8_scaled(&mut seed, inter * hidden, 0x0c00);
        let b_down = random_q8_scaled(&mut seed, hidden * inter, 0x0c00);

        let tap0: Vec<f32> = (0..4 * feat).map(|i| (((i * 11 + 3) % 23) as f32 - 11.0) * 0.03).collect();
        let tap1: Vec<f32> = (0..4 * feat).map(|i| (((i * 13 + 7) % 23) as f32 - 11.0) * 0.03).collect();
        let batch_slots = [
            super::DFlash2BatchSlot { slot: 0, start_pos: 4, block_size: 4 },
            super::DFlash2BatchSlot { slot: 1, start_pos: 4, block_size: 4 },
        ];
        let batch_noise: Vec<f32> = (0..8 * hidden).map(|i| (((i * 5 + 3) % 19) as f32 - 9.0) * 0.05).collect();

        // Run without wide_q8_decode (exact F32 activations in gemv) so TP=2 vs 1-GPU parity directly
        // isolates dflash2_sum_conv_add_kernel / dflash2_sum_conv_add_batch_kernel to < 1e-4 without
        // discontinuous INT8 rintf rounding flips across 5 layers.
        let mut _single_refs: Vec<(usize, Vec<f32>, Vec<f32>, Vec<f32>)> = Vec::new();
        let (_batch_ref_proj, _batch_ref_hidden);
        {
            let Ok(mut gpu) = Backend::new(0, 1536 << 20) else { return };
            gpu.set_shape(shape).unwrap();

            let op_fc = Operand::bytes("df2v.fc", &b_fc, 8, hidden as u64, feat as u64);
            let op_hnorm = Operand::bytes("df2v.hnorm", &b_hnorm, 0, 1, hidden as u64);
            let op_norm = Operand::bytes("df2v.norm", &b_norm, 0, 1, hidden as u64);
            let op_hproj = Operand::bytes("df2v.hproj", &b_hproj, 8, 256, hidden as u64);
            let op_conv_base = Operand::bytes("df2v.cbase", &b_cbase, 0, 1, (4 * hidden) as u64);
            let op_qknorm = Operand::bytes("df2v.qknorm", &b_qknorm, 0, 1, 128);

            // Give each layer distinct keys for Q8_0 matrices because dflash2_maybe_repack repacks
            // each layer's Q8_0 device buffer in-place when wide_q8_decode is enabled.
            let mut ops = Vec::with_capacity(crate::gpu::DFLASH2_GPU_OPERANDS);
            ops.extend([op_fc, op_hnorm.clone(), op_norm, op_hproj]);
            for l in 0..crate::dflash2::LAYERS {
                ops.extend([
                    op_hnorm.clone(),
                    op_conv_base.clone(),
                    Operand::bytes(format!("df2v.l{l}.akproj"), &b_kproj, 8, conv_proj as u64, hidden as u64),
                    Operand::bytes(format!("df2v.l{l}.q"), &b_q, 8, q_dim as u64, hidden as u64),
                    Operand::bytes(format!("df2v.l{l}.k"), &b_k, 8, kv_dim as u64, hidden as u64),
                    Operand::bytes(format!("df2v.l{l}.v"), &b_v, 8, kv_dim as u64, hidden as u64),
                    Operand::bytes(format!("df2v.l{l}.o"), &b_o, 8, hidden as u64, q_dim as u64),
                    op_qknorm.clone(),
                    op_qknorm.clone(),
                    op_hnorm.clone(),
                    op_conv_base.clone(),
                    Operand::bytes(format!("df2v.l{l}.fkproj"), &b_kproj, 8, conv_proj as u64, hidden as u64),
                    Operand::bytes(format!("df2v.l{l}.gate"), &b_gate, 8, inter as u64, hidden as u64),
                    Operand::bytes(format!("df2v.l{l}.up"), &b_up, 8, inter as u64, hidden as u64),
                    Operand::bytes(format!("df2v.l{l}.down"), &b_down, 8, hidden as u64, inter as u64),
                ]);
            }
            gpu.dflash2_create(&ops).unwrap();

            // Pre-validation boundary checks for single and batched draft helpers (Qwen4 limit = QWEN_VERIFY_MAX = 64).
            assert!(gpu.dflash2_validate_draft(1, &vec![0.0; hidden]).is_err());
            assert!(gpu.dflash2_validate_draft(65, &vec![0.0; 65 * hidden]).is_err());
            assert!(gpu.dflash2_validate_draft(4, &vec![0.0; 3 * hidden]).is_err());
            assert!(gpu.dflash2_validate_draft(4, &vec![0.0; 4 * hidden]).is_ok());
            assert!(gpu.dflash2_validate_batch_with_noise(&batch_slots, &vec![0.0; 7 * hidden]).is_err());

            gpu.configure_vram_slots(2).unwrap();
            gpu.select_vram_slot(0).unwrap();
            gpu.dflash2_ingest_host(&tap0, 0, 4).unwrap();
            gpu.select_vram_slot(1).unwrap();
            gpu.dflash2_ingest_host(&tap1, 0, 4).unwrap();
            gpu.select_vram_slot(0).unwrap();

            for block_size in [2usize, 4, 6, 8] {
                let noise: Vec<f32> = (0..block_size * hidden).map(|i| (((i * 7 + 5) % 19) as f32 - 9.0) * 0.05).collect();
                let (p1, h1) = gpu.dflash2_draft(4, block_size, &noise, true).unwrap();
                let (p2, h2) = gpu.dflash2_draft(4, block_size, &noise, true).unwrap();
                assert!(p1.iter().all(|v| v.is_finite()), "block_size={block_size}: non-finite proj");
                let h1 = h1.unwrap();
                let h2 = h2.unwrap();
                assert!(h1.iter().all(|v| v.is_finite()), "block_size={block_size}: non-finite hidden");
                assert_eq!(
                    p1.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    p2.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    "block_size={block_size}: repeated dflash2_draft proj must be bit-identical"
                );
                assert_eq!(
                    h1.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    h2.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    "block_size={block_size}: repeated dflash2_draft hidden must be bit-identical"
                );
                _single_refs.push((block_size, noise, p1, h1));
            }

            assert!(gpu.dflash2_validate_batch_with_noise(&batch_slots, &batch_noise).is_ok());
            let (bp, bh) = gpu.dflash2_draft_batch(&batch_slots, &batch_noise, true).unwrap();
            let bh = bh.unwrap();
            assert!(bp.iter().all(|v| v.is_finite()) && bh.iter().all(|v| v.is_finite()));
            (_batch_ref_proj, _batch_ref_hidden) = (bp, bh);
        }

        // On 2-GPU HIP systems, directly verify TP=2 dflash2_sum_conv_add_kernel (single) and
        // dflash2_sum_conv_add_batch_kernel (batched) against the 1-GPU reference above.
        #[cfg(feature = "hip")]
        {
            let Ok(mut g0) = Backend::new(0, 1024 << 20) else {
                eprintln!("skipping TP=2 DFlash2 check: GPU 0 unavailable");
                return;
            };
            let Ok(mut g1) = Backend::new(1, 1024 << 20) else {
                eprintln!("skipping TP=2 DFlash2 check: GPU 1 unavailable");
                return;
            };
            g0.set_shape(shape).unwrap();
            g1.set_shape(shape).unwrap();
            Backend::link_sums(&mut g0, &mut g1, (8 * hidden) as u64).unwrap();

            let slice_q8_rows = |raw: &[u8], cols: usize, row_start: usize, row_count: usize| -> Vec<u8> {
                let rb = (cols / 32) * 34;
                raw[row_start * rb..(row_start + row_count) * rb].to_vec()
            };
            let slice_q8_cols = |raw: &[u8], rows: usize, cols: usize, col_start: usize, col_count: usize| -> Vec<u8> {
                let rb = (cols / 32) * 34;
                let off = (col_start / 32) * 34;
                let sub_rb = (col_count / 32) * 34;
                let mut out = Vec::with_capacity(rows * sub_rb);
                for row in 0..rows {
                    out.extend_from_slice(&raw[row * rb + off..row * rb + off + sub_rb]);
                }
                out
            };

            let (q_half, kv_half, inter_half) = (q_dim / 2, kv_dim / 2, inter / 2);
            let setup_part = |g: &mut Backend, part: usize| {
                let pq = slice_q8_rows(&b_q, hidden, part * q_half, q_half);
                let pk = slice_q8_rows(&b_k, hidden, part * kv_half, kv_half);
                let pv = slice_q8_rows(&b_v, hidden, part * kv_half, kv_half);
                let po = slice_q8_cols(&b_o, hidden, q_dim, part * q_half, q_half);
                let pg = slice_q8_rows(&b_gate, hidden, part * inter_half, inter_half);
                let pu = slice_q8_rows(&b_up, hidden, part * inter_half, inter_half);
                let pd = slice_q8_cols(&b_down, hidden, inter, part * inter_half, inter_half);

                let op_fc = Operand::bytes("df2tp.fc", &b_fc, 8, hidden as u64, feat as u64);
                let op_hnorm = Operand::bytes("df2tp.hnorm", &b_hnorm, 0, 1, hidden as u64);
                let op_norm = Operand::bytes("df2tp.norm", &b_norm, 0, 1, hidden as u64);
                let op_hproj = Operand::bytes("df2tp.hproj", &b_hproj, 8, 256, hidden as u64);
                let op_cbase = Operand::bytes("df2tp.cbase", &b_cbase, 0, 1, (4 * hidden) as u64);
                let op_qknorm = Operand::bytes("df2tp.qknorm", &b_qknorm, 0, 1, 128);

                let mut ops = Vec::with_capacity(crate::gpu::DFLASH2_GPU_OPERANDS);
                ops.extend([op_fc, op_hnorm.clone(), op_norm, op_hproj]);
                for l in 0..crate::dflash2::LAYERS {
                    ops.extend([
                        op_hnorm.clone(),
                        op_cbase.clone(),
                        Operand::bytes(format!("df2tp.l{l}.akproj"), &b_kproj, 8, conv_proj as u64, hidden as u64),
                        Operand::bytes(format!("df2tp.l{l}.q"), &pq, 8, q_half as u64, hidden as u64),
                        Operand::bytes(format!("df2tp.l{l}.k"), &pk, 8, kv_half as u64, hidden as u64),
                        Operand::bytes(format!("df2tp.l{l}.v"), &pv, 8, kv_half as u64, hidden as u64),
                        Operand::bytes(format!("df2tp.l{l}.o"), &po, 8, hidden as u64, q_half as u64),
                        op_qknorm.clone(),
                        op_qknorm.clone(),
                        op_hnorm.clone(),
                        op_cbase.clone(),
                        Operand::bytes(format!("df2tp.l{l}.fkproj"), &b_kproj, 8, conv_proj as u64, hidden as u64),
                        Operand::bytes(format!("df2tp.l{l}.gate"), &pg, 8, inter_half as u64, hidden as u64),
                        Operand::bytes(format!("df2tp.l{l}.up"), &pu, 8, inter_half as u64, hidden as u64),
                        Operand::bytes(format!("df2tp.l{l}.down"), &pd, 8, hidden as u64, inter_half as u64),
                    ]);
                }
                g.dflash2_create_part(&ops, 2, part).unwrap();
                g.configure_vram_slots(2).unwrap();
                g.select_vram_slot(0).unwrap();
                g.dflash2_ingest_host(&tap0, 0, 4).unwrap();
                g.select_vram_slot(1).unwrap();
                g.dflash2_ingest_host(&tap1, 0, 4).unwrap();
                g.select_vram_slot(0).unwrap();
            };
            setup_part(&mut g0, 0);
            setup_part(&mut g1, 1);

            let rel_l2 = |a: &[f32], b: &[f32]| -> f64 {
                let (mut d2, mut r2) = (0.0f64, 0.0f64);
                for (&x, &y) in a.iter().zip(b) {
                    d2 += f64::from(x - y).powi(2);
                    r2 += f64::from(y).powi(2);
                }
                (d2 / r2.max(1e-12)).sqrt()
            };

            // Single-request TP=2 (dflash2_sum_conv_add_kernel) across block_size in [2, 4, 6, 8].
            for (block_size, noise, ref_p, ref_h) in &_single_refs {
                g0.dflash2_validate_draft(*block_size, noise).unwrap();
                g1.dflash2_validate_draft(*block_size, noise).unwrap();
                let (g0_mut, g1_mut) = (&mut g0, &mut g1);
                let (r0, r1) = std::thread::scope(|s| {
                    let t0 = s.spawn(move || g0_mut.dflash2_draft_async(4, *block_size, noise));
                    let t1 = s.spawn(move || g1_mut.dflash2_draft(4, *block_size, noise, true));
                    (t0.join().unwrap(), t1.join().unwrap())
                });
                r0.unwrap();
                let (tp_p, tp_h) = r1.unwrap();
                let tp_h = tp_h.unwrap();
                super::parts_settle(&g0, &g1).unwrap();
                let ep = rel_l2(&tp_p, ref_p);
                let eh = rel_l2(&tp_h, ref_h);
                eprintln!("TP=2 single block_size={block_size}: h_proj rel_l2={ep:.4e}, hidden rel_l2={eh:.4e}");
                assert!(ep < 1e-4, "TP=2 single block_size={block_size}: h_proj rel_l2={ep:.4e}");
                assert!(eh < 1e-4, "TP=2 single block_size={block_size}: hidden rel_l2={eh:.4e}");
            }

            // Batched multi-slot TP=2 (dflash2_sum_conv_add_batch_kernel) for (4, 4).
            g0.dflash2_validate_batch_with_noise(&batch_slots, &batch_noise).unwrap();
            g1.dflash2_validate_batch_with_noise(&batch_slots, &batch_noise).unwrap();
            let (g0_mut, g1_mut) = (&mut g0, &mut g1);
            let batch_slots_ref = &batch_slots[..];
            let batch_noise_ref = batch_noise.as_slice();
            let (r0, r1) = std::thread::scope(|s| {
                let t0 = s.spawn(move || g0_mut.dflash2_draft_batch_async(batch_slots_ref, batch_noise_ref));
                let t1 = s.spawn(move || g1_mut.dflash2_draft_batch(batch_slots_ref, batch_noise_ref, true));
                (t0.join().unwrap(), t1.join().unwrap())
            });
            r0.unwrap();
            let (tp_bp, tp_bh) = r1.unwrap();
            let tp_bh = tp_bh.unwrap();
            super::parts_settle(&g0, &g1).unwrap();
            let ep = rel_l2(&tp_bp, &_batch_ref_proj);
            let eh = rel_l2(&tp_bh, &_batch_ref_hidden);
            eprintln!("TP=2 batch (4,4): h_proj rel_l2={ep:.4e}, hidden rel_l2={eh:.4e}");
            assert!(ep < 1e-4, "TP=2 batch (4,4): h_proj rel_l2={ep:.4e}");
            assert!(eh < 1e-4, "TP=2 batch (4,4): hidden rel_l2={eh:.4e}");
        }
    }
}

#[cfg(all(test, any(feature = "hip", feature = "cuda")))]
mod head_lora_gpu_tests {
    use super::*;

    fn synthetic_head_operands(shape: crate::shape::Shape, vocab: usize) -> (Vec<u8>, Vec<u8>, Vec<u8>, Vec<u8>) {
        let h = shape.hidden;
        let s = shape.hc_width();
        let r = shape.hc_rank;
        let hc_norm = bytemuck_bytes(&vec![1.0f32; s]).to_vec();
        let hc_down = vec![0u8; r * (s / 32) * 34];
        let hc_up = vec![0u8; s * (r / 32) * 34];
        // Build Q8_0 output.weight [vocab, h] with deterministic non-zero values.
        let blocks_per_row = h / 32;
        let mut head = vec![0u8; vocab * blocks_per_row * 34];
        let mut seed = 0x1234_5678_9abc_def0u64;
        for row in 0..vocab {
            for b in 0..blocks_per_row {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                let off = (row * blocks_per_row + b) * 34;
                let scale = formats::f32_to_f16(0.015625 * ((seed & 7) as f32 + 1.0));
                head[off..off + 2].copy_from_slice(&scale.to_le_bytes());
                for k in 0..32 {
                    seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                    head[off + 2 + k] = (((seed >> 48) as i32 % 61) - 30) as i8 as u8;
                }
            }
        }
        (hc_norm, hc_down, hc_up, head)
    }

    fn make_hc_ops<'a>(shape: crate::shape::Shape, vocab: usize, hc_norm: &'a [u8], hc_down: &'a [u8], hc_up: &'a [u8], head: &'a [u8]) -> Vec<Operand<'a>> {
        let h = shape.hidden as u64;
        let s = shape.hc_width() as u64;
        let r = shape.hc_rank as u64;
        vec![
            Operand::bytes("hl.hc_norm", hc_norm, 0, 1, s),
            Operand::bytes("hl.hc_down", hc_down, 8, r, s),
            Operand::bytes("hl.hc_up", hc_up, 8, s, r),
            Operand::bytes("hl.head", head, 8, vocab as u64, h),
        ]
    }

    fn extract_logits(head: Head) -> Vec<f32> {
        match head.1 {
            Some(Scores::Logits(v)) => v,
            _ => panic!("expected Scores::Logits"),
        }
    }

    #[test]
    fn head_lora_f32_and_f16_match_f64_reference_with_zero_ulp_batch_and_decode_parity() {
        let Ok(mut gpu) = Backend::new(0, 1024 << 20) else {
            eprintln!("SKIPPED: head_lora_f32_and_f16 requires a CUDA/HIP GPU");
            return;
        };
        let shape = crate::shape::QWEN4;
        gpu.set_shape(shape).unwrap();
        let h = shape.hidden;
        let s = shape.hc_width();
        let vocab = 1024usize;
        let (hc_norm, hc_down, hc_up, head) = synthetic_head_operands(shape, vocab);
        let ops = make_hc_ops(shape, vocab, &hc_norm, &hc_down, &hc_up, &head);

        let rows8: Vec<f32> = (0..8 * s).map(|i| (((i * 19 + 5) % 29) as f32 - 11.0) * 0.05).collect();
        let base_logits = extract_logits(gpu.output_head(&ops, &rows8, true, 0, false, None, None).unwrap());
        let mixed_all = gpu.hyperconnection("hl.hc", &rows8, ops[0].clone(), &ops[1..3]).unwrap();

        for &(rank, b_f16) in &[(1usize, false), (37usize, true)] {
            let a_scaled: Vec<f32> = (0..rank * h)
                .map(|i| (((i * 13 + 7) % 23) as f32 - 10.5) * 0.01)
                .collect();
            let b_raw_f32: Vec<f32> = (0..rank * vocab)
                .map(|i| (((i * 17 + 3) % 19) as f32 - 9.0) * 0.03)
                .collect();
            let (b_bytes, b_eff): (Vec<u8>, Vec<f32>) = if b_f16 {
                let halves: Vec<u16> = b_raw_f32.iter().map(|&v| formats::f32_to_f16(v)).collect();
                let bytes: Vec<u8> = halves.iter().flat_map(|h| h.to_le_bytes()).collect();
                let eff: Vec<f32> = halves.iter().map(|&h| formats::f16_to_f32(h)).collect();
                (bytes, eff)
            } else {
                let bytes: Vec<u8> = b_raw_f32.iter().flat_map(|f| f.to_le_bytes()).collect();
                (bytes, b_raw_f32)
            };

            gpu.set_head_lora(&a_scaled, &b_bytes, b_f16, rank, h, vocab, vocab).unwrap();

            // 1) Collect V=1 reference for all 8 rows and check decode_head + F64 delta parity.
            let mut single_rows = Vec::with_capacity(8);
            for step in 0..8 {
                let one_logits = extract_logits(gpu.output_head(&ops, &rows8[step * s..(step + 1) * s], true, 0, false, None, None).unwrap());
                // decode_head MUST match output_head V=1 bit-for-bit!
                let mut dec = Vec::new();
                gpu.decode_head(&ops, &rows8[step * s..(step + 1) * s], &mut dec).unwrap();
                assert_eq!(
                    dec.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    one_logits.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    "rank={rank} b_f16={b_f16} step={step}: decode_head must match output_head bit-for-bit"
                );

                // Exact delta against F64 reference.
                let mix = &mixed_all[step * h..(step + 1) * h];
                let mut t_ref = vec![0.0f64; rank];
                for r_idx in 0..rank {
                    let mut sum = 0.0f64;
                    for k in 0..h {
                        sum += f64::from(mix[k]) * f64::from(a_scaled[r_idx * h + k]);
                    }
                    t_ref[r_idx] = sum;
                }
                let mut max_delta = 0.0f64;
                for tok in 0..vocab {
                    let mut delta_ref = 0.0f64;
                    for r_idx in 0..rank {
                        delta_ref += t_ref[r_idx] * f64::from(b_eff[r_idx * vocab + tok]);
                    }
                    max_delta = max_delta.max(delta_ref.abs());
                    let actual_delta = f64::from(one_logits[tok]) - f64::from(base_logits[step * vocab + tok]);
                    let tol = 1e-4 * (delta_ref.abs() + f64::from(base_logits[step * vocab + tok]).abs() + 1.0);
                    assert!(
                        (actual_delta - delta_ref).abs() <= tol,
                        "rank={rank} b_f16={b_f16} step={step} tok={tok}: actual_delta={actual_delta} ref={delta_ref}"
                    );
                }
                assert!(max_delta > 1e-2, "LoRA delta must be non-trivial");
                single_rows.push(one_logits);
            }

            // 2) Verify ALL V = 1..=8 batch sizes match V=1 bit-for-bit (0-ULP) and graph replay stability!
            for v_steps in 1..=8 {
                let slice = &rows8[..v_steps * s];
                let batch = extract_logits(gpu.output_head(&ops, slice, true, 0, false, None, None).unwrap());
                let replay = extract_logits(gpu.output_head(&ops, slice, true, 0, false, None, None).unwrap());
                assert_eq!(
                    batch.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    replay.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    "rank={rank} b_f16={b_f16} V={v_steps}: graph replay must be bit-identical"
                );
                for step in 0..v_steps {
                    assert_eq!(
                        batch[step * vocab..(step + 1) * vocab].iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                        single_rows[step].iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                        "rank={rank} b_f16={b_f16} V={v_steps} step={step}: V={v_steps} must match V=1 bit-for-bit"
                    );
                }
            }

            // 3) Verify top-k, confidence, and inv_temp (TopZ) paths reflect LoRA-adjusted logits exactly.
            let (top_tokens, top_scores, top_conf) = gpu.output_head(&ops, &rows8[..4 * s], true, 8, true, None, None).unwrap();
            let top_rows = match top_scores {
                Some(Scores::Top(rows)) => rows,
                _ => panic!("expected Scores::Top"),
            };
            let confs = top_conf.expect("expected confidence vector");
            let (_, topz_scores, _) = gpu.output_head(&ops, &rows8[..4 * s], true, 8, false, None, Some(1.0)).unwrap();
            let (topz_rows, topz_totals) = match topz_scores {
                Some(Scores::TopZ { rows, totals }) => (rows, totals),
                _ => panic!("expected Scores::TopZ"),
            };
            for step in 0..4 {
                let mut expected: Vec<(f32, u32)> = single_rows[step].iter().enumerate().map(|(i, &v)| (v, i as u32)).collect();
                expected.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
                assert_eq!(top_tokens[step], expected[0].1 as i32, "rank={rank} step={step}: argmax mismatch");
                assert_eq!(top_rows[step], expected[..8], "rank={rank} step={step}: top-8 mismatch");
                assert_eq!(topz_rows[step], expected[..8], "rank={rank} step={step}: TopZ top-8 mismatch");
                let max_l = f64::from(expected[0].0);
                let z_ref: f64 = single_rows[step].iter().map(|&l| (f64::from(l) - max_l).exp()).sum();
                let conf_ref = (1.0 / z_ref) as f32;
                assert!((confs[step] - conf_ref).abs() < 1e-4, "rank={rank} step={step}: conf={} ref={conf_ref}", confs[step]);
                assert!((topz_totals[step] - z_ref).abs() <= 1e-3 * z_ref, "rank={rank} step={step}: Z={} ref={z_ref}", topz_totals[step]);
            }
        }

        // 4) Failed native `sd_set_head_lora` calls (both C++ validation AND mid-allocation budget OOM)
        //    must preserve the previously attached LoRA intact (atomic swap guarantee).
        let before_err = extract_logits(gpu.output_head(&ops, &rows8[..s], true, 0, false, None, None).unwrap());
        // 4a) Valid Rust slice lengths with rank = 65 (> head_lora_rank_max = 64) reaches C++ `sd_set_head_lora`.
        let a_over = vec![0.0f32; 65 * h];
        let b_over = vec![0u8; 65 * vocab * 2];
        assert!(gpu.set_head_lora(&a_over, &b_over, true, 65, h, vocab, vocab).is_err());
        let after_val_err = extract_logits(gpu.output_head(&ops, &rows8[..s], true, 0, false, None, None).unwrap());
        assert_eq!(
            before_err.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            after_val_err.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "native validation failure in sd_set_head_lora must preserve previous LoRA"
        );
        // 4b) Tight-budget device where `dev_a` succeeds and `dev_b` hits budget OOM inside C++ `sd_set_head_lora`.
        // 320 MiB accommodates full 64-row device workspaces (~273.5 MiB) while leaving ~36 MiB free (< 63.6 MiB for B).
        if let Ok(mut tight) = Backend::new(0, 320 << 20) {
            tight.set_shape(shape).unwrap();
            let t_ops = make_hc_ops(shape, vocab, &hc_norm, &hc_down, &hc_up, &head);
            let a1 = vec![0.01f32; h];
            let b1_f32: Vec<f32> = (0..vocab).map(|i| ((i % 7) as f32 - 3.0) * 0.1).collect();
            let b1_bytes: Vec<u8> = b1_f32.iter().flat_map(|f| f.to_le_bytes()).collect();
            tight.set_head_lora(&a1, &b1_bytes, false, 1, h, vocab, vocab).unwrap();
            let tight_before = extract_logits(tight.output_head(&t_ops, &rows8[..s], true, 0, false, None, None).unwrap());
            // Rank-64 F32 over full 248320 vocab needs ~63.6 MiB for B alone -> guaranteed budget OOM after dev_a succeeds!
            let oom_vocab = crate::model::VOCABULARY;
            let a_oom = vec![0.0f32; 64 * h];
            let b_oom = vec![0u8; 64 * oom_vocab * 4];
            assert!(
                tight.set_head_lora(&a_oom, &b_oom, false, 64, h, oom_vocab, oom_vocab).is_err(),
                "expected native budget OOM in sd_set_head_lora"
            );
            let tight_after = extract_logits(tight.output_head(&t_ops, &rows8[..s], true, 0, false, None, None).unwrap());
            assert_eq!(
                tight_before.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                tight_after.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "native OOM mid-allocation in sd_set_head_lora must preserve previous LoRA"
            );
        }

        // 5) Clearing LoRA restores exact baseline logits (verifying graph invalidation on clear!).
        gpu.clear_head_lora().unwrap();
        let after_clear = extract_logits(gpu.output_head(&ops, &rows8, true, 0, false, None, None).unwrap());
        assert_eq!(
            after_clear.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            base_logits.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "clearing head LoRA must restore exact baseline logits"
        );
    }

    #[test]
    fn head_lora_split_two_gpus_matches_single_gpu_bit_for_bit() {
        if straydog_gpu::device_count().unwrap_or(0) < 2 {
            eprintln!("SKIPPED: head_lora_split_two_gpus requires >= 2 GPUs");
            return;
        }
        let shape = crate::shape::QWEN4;
        let h = shape.hidden;
        let s = shape.hc_width();
        // Use vocab >= 16384 (split >= 8192) so `gemv_lanes` selects identical lanes-per-row for both full and split heads.
        let vocab = 16384usize;
        let split = vocab / 2;
        let (hc_norm, hc_down, hc_up, head) = synthetic_head_operands(shape, vocab);
        let ops = make_hc_ops(shape, vocab, &hc_norm, &hc_down, &hc_up, &head);
        let rows4: Vec<f32> = (0..4 * s).map(|i| (((i * 23 + 3) % 31) as f32 - 15.0) * 0.04).collect();

        let rank = 12usize;
        let a_scaled: Vec<f32> = (0..rank * h).map(|i| (((i * 11 + 5) % 17) as f32 - 8.0) * 0.02).collect();
        let b_f16: Vec<u16> = (0..rank * vocab).map(|i| formats::f32_to_f16((((i * 7 + 1) % 13) as f32 - 6.0) * 0.05)).collect();
        let full_b: Vec<u8> = b_f16.iter().flat_map(|v| v.to_le_bytes()).collect();
        let mut low_b = Vec::with_capacity(rank * split * 2);
        for r_idx in 0..rank {
            for tok in 0..split {
                low_b.extend_from_slice(&b_f16[r_idx * vocab + tok].to_le_bytes());
            }
        }

        let Ok(mut peer) = Backend::new(0, 1024 << 20) else {
            eprintln!("SKIPPED: failed to initialize GPU 0");
            return;
        };
        let Ok(mut owner) = Backend::new(1, 1024 << 20) else {
            eprintln!("SKIPPED: failed to initialize GPU 1");
            return;
        };
        peer.set_shape(shape).unwrap();
        owner.set_shape(shape).unwrap();
        owner.link_peer(&mut peer, 256).unwrap();

        let lower_head_bytes = &head[..head.len() / 2];
        let lower_op = Operand::bytes("hl.head:rows0", lower_head_bytes, 8, split as u64, h as u64);
        peer.pin(std::slice::from_ref(&lower_op)).unwrap();
        let lower_ptr = peer.prepare(&lower_op).unwrap().pointer;

        // Fail-closed check: only owner has LoRA -> split head must reject!
        owner.set_head_lora(&a_scaled, &full_b, true, rank, h, vocab, vocab).unwrap();
        let mismatch = owner.output_head(&ops, &rows4, true, 0, false, Some((split as u64, lower_ptr)), None);
        assert!(mismatch.is_err(), "split head with LoRA on only one GPU must fail closed");

        // Single-GPU reference on owner (None for split).
        let single_logits = extract_logits(owner.output_head(&ops, &rows4, true, 0, false, None, None).unwrap());

        // Attach peer lower slice -> 2-GPU split logits MUST equal single-GPU logits bit-for-bit!
        peer.set_head_lora(&a_scaled, &low_b, true, rank, h, vocab, split).unwrap();
        let split_logits = extract_logits(owner.output_head(&ops, &rows4, true, 0, false, Some((split as u64, lower_ptr)), None).unwrap());
        assert_eq!(
            split_logits.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            single_logits.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "2-GPU split head with LoRA must match single-GPU head bit-for-bit"
        );
    }

    #[test]
    fn head_lora_dflash2_and_draft_extras_single_and_split() {
        let Ok(mut owner) = Backend::new(0, 1536 << 20) else {
            eprintln!("SKIPPED: head_lora_dflash2 requires a CUDA/HIP GPU");
            return;
        };
        let shape = crate::shape::QWEN38;
        owner.set_shape(shape).unwrap();
        let hidden = shape.hidden;
        let feat = 5 * hidden;
        let q_dim = 4096usize;
        let kv_dim = 1024usize;
        let inter = 7680usize;
        let conv_proj = 640usize;
        let vocab = 16384usize;
        let split = vocab / 2;

        let q8_bytes = |rows: usize, cols: usize, seed: u8| -> Vec<u8> {
            let blocks = cols / 32;
            let mut out = vec![0u8; rows * blocks * 34];
            let scale = formats::f32_to_f16(0.015625).to_le_bytes();
            for r in 0..rows {
                for b in 0..blocks {
                    let off = (r * blocks + b) * 34;
                    out[off..off + 2].copy_from_slice(&scale);
                    for j in 0..32 {
                        let v = (((r.wrapping_mul(3) ^ b.wrapping_mul(7) ^ j ^ seed as usize) % 15) as i32 - 7) as i8;
                        out[off + 2 + j] = v as u8;
                    }
                }
            }
            out
        };
        let f32_bytes = |count: usize, val: f32| -> Vec<u8> {
            let mut out = Vec::with_capacity(count * 4);
            for _ in 0..count {
                out.extend_from_slice(&val.to_le_bytes());
            }
            out
        };

        let b_fc = q8_bytes(hidden, feat, 1);
        let b_hnorm = f32_bytes(hidden, 1.0);
        let b_norm = f32_bytes(hidden, 1.0);
        let b_hproj = q8_bytes(256, hidden, 2);
        let b_cbase = f32_bytes(4 * hidden, 0.25);
        let b_kproj = q8_bytes(conv_proj, hidden, 3);
        let b_q = q8_bytes(q_dim, hidden, 4);
        let b_k = q8_bytes(kv_dim, hidden, 5);
        let b_v = q8_bytes(kv_dim, hidden, 6);
        let b_o = q8_bytes(hidden, q_dim, 7);
        let b_qknorm = f32_bytes(128, 1.0);
        let b_gate = q8_bytes(inter, hidden, 8);
        let b_down = q8_bytes(hidden, inter, 9);
        let (_, _, _, head_bytes) = synthetic_head_operands(shape, vocab);

        let op_fc = Operand::bytes("df2hl.fc", &b_fc, 8, hidden as u64, feat as u64);
        let op_hnorm = Operand::bytes("df2hl.hnorm", &b_hnorm, 0, 1, hidden as u64);
        let op_norm = Operand::bytes("df2hl.norm", &b_norm, 0, 1, hidden as u64);
        let op_hproj = Operand::bytes("df2hl.hproj", &b_hproj, 8, 256, hidden as u64);
        let op_conv_base = Operand::bytes("df2hl.cbase", &b_cbase, 0, 1, (4 * hidden) as u64);
        let op_kproj = Operand::bytes("df2hl.kproj", &b_kproj, 8, conv_proj as u64, hidden as u64);
        let op_q = Operand::bytes("df2hl.q", &b_q, 8, q_dim as u64, hidden as u64);
        let op_k = Operand::bytes("df2hl.k", &b_k, 8, kv_dim as u64, hidden as u64);
        let op_v = Operand::bytes("df2hl.v", &b_v, 8, kv_dim as u64, hidden as u64);
        let op_o = Operand::bytes("df2hl.o", &b_o, 8, hidden as u64, q_dim as u64);
        let op_qknorm = Operand::bytes("df2hl.qknorm", &b_qknorm, 0, 1, 128);
        let op_gate = Operand::bytes("df2hl.gate", &b_gate, 8, inter as u64, hidden as u64);
        let op_down = Operand::bytes("df2hl.down", &b_down, 8, hidden as u64, inter as u64);
        let head_op = Operand::bytes("df2hl.head", &head_bytes, 8, vocab as u64, hidden as u64);

        let mut ops = Vec::with_capacity(crate::gpu::DFLASH2_GPU_OPERANDS);
        ops.extend([op_fc, op_hnorm.clone(), op_norm, op_hproj]);
        for _ in 0..crate::dflash2::LAYERS {
            ops.extend([
                op_hnorm.clone(), op_conv_base.clone(), op_kproj.clone(),
                op_q.clone(), op_k.clone(), op_v.clone(), op_o.clone(),
                op_qknorm.clone(), op_qknorm.clone(),
                op_hnorm.clone(), op_conv_base.clone(), op_kproj.clone(),
                op_gate.clone(), op_gate.clone(), op_down.clone(),
            ]);
        }
        owner.dflash2_create(&ops).unwrap();
        owner.pin(std::slice::from_ref(&head_op)).unwrap();

        let tap: Vec<f32> = (0..4 * feat).map(|i| (((i * 11 + 3) % 23) as f32 - 11.0) * 0.03).collect();
        owner.dflash2_ingest_host(&tap, 0, 4).unwrap();
        let noise: Vec<f32> = (0..4 * hidden).map(|i| (((i * 7 + 5) % 19) as f32 - 9.0) * 0.05).collect();
        owner.dflash2_draft(4, 4, &noise, false).unwrap();

        // Baseline DFlash2 head top-8 (no LoRA).
        let base_top = owner.dflash2_head(&head_op, 3, 8, None).unwrap();

        // Build rank-1 F16 LoRA that strongly boosts extra token `boost_tok = 12345` (> split & > draft_rows=1024).
        let boost_tok = 12345usize;
        let a_scaled: Vec<f32> = (0..hidden).map(|i| if i % 2 == 0 { 0.25 } else { -0.125 }).collect();
        let mut b_f16 = vec![0u16; vocab];
        b_f16[boost_tok] = formats::f32_to_f16(50.0);
        // Also put a mild non-zero weight on a lower-half token to exercise split low-half LoRA too.
        b_f16[321] = formats::f32_to_f16(-2.0);
        let full_b: Vec<u8> = b_f16.iter().flat_map(|v| v.to_le_bytes()).collect();
        owner.set_head_lora(&a_scaled, &full_b, true, 1, hidden, vocab, vocab).unwrap();

        // Check full-vocab DFlash2 head: LoRA must shift logits on rows where dot(h, a) != 0.
        let lora_top = owner.dflash2_head(&head_op, 3, 8, None).unwrap();
        assert_ne!(lora_top, base_top, "DFlash2 head top-k must change when head LoRA is attached");

        // Now enable reduced `draft_vocabulary` (first 1024 rows + extras containing `boost_tok`).
        // The extra token's logit must match the full-vocab LoRA logit (proving `apply_head_lora` covers extras!).
        let extras = [boost_tok as u32, 14000u32];
        owner.draft_vocabulary(&head_op, 1024, &extras, true).unwrap();
        let reduced_top = owner.dflash2_head(&head_op, 3, 8, None).unwrap();
        let mut extras_hit_rows = 0usize;
        for row in 0..3 {
            let full_hit = lora_top[row].iter().find(|&&(_, t)| t == boost_tok as u32);
            let red_hit = reduced_top[row].iter().find(|&&(_, t)| t == boost_tok as u32);
            if let Some(&(full_s, _)) = full_hit {
                extras_hit_rows += 1;
                let &(red_s, _) = red_hit.expect("boosted extra token must appear in reduced DFlash2 head top-k");
                assert!(
                    (full_s - red_s).abs() < 1e-3,
                    "row={row}: reduced extras logit ({red_s}) must match full-vocab LoRA logit ({full_s})"
                );
            }
        }
        assert!(extras_hit_rows > 0, "at least one DFlash2 draft row must surface the LoRA-boosted extra token");

        // If 2 GPUs are available, also verify 2-GPU split `dflash2_head` (full + reduced extras) matches single GPU bit-for-bit!
        if straydog_gpu::device_count().unwrap_or(0) >= 2 {
            let Ok(mut peer) = Backend::new(1, 1024 << 20) else {
                eprintln!("SKIPPED: 2-GPU DFlash2 split sub-check could not initialize GPU 1");
                return;
            };
            peer.set_shape(shape).unwrap();
            owner.link_peer(&mut peer, 256).unwrap();
            let lower_head_bytes = &head_bytes[..head_bytes.len() / 2];
            let lower_op = Operand::bytes("df2hl.head:rows0", lower_head_bytes, 8, split as u64, hidden as u64);
            peer.pin(std::slice::from_ref(&lower_op)).unwrap();
            let lower_ptr = peer.prepare(&lower_op).unwrap().pointer;

            // Fail-closed if peer lacks LoRA.
            assert!(
                owner.dflash2_head(&head_op, 3, 8, Some((split as u64, lower_ptr))).is_err(),
                "DFlash2 split head must fail closed when only owner has LoRA"
            );

            // Attach lower B_T slice to peer -> split must match single-GPU bit-for-bit (reduced extras & full vocab).
            let low_b: Vec<u8> = b_f16[..split].iter().flat_map(|v| v.to_le_bytes()).collect();
            peer.set_head_lora(&a_scaled, &low_b, true, 1, hidden, vocab, split).unwrap();

            let split_reduced = owner.dflash2_head(&head_op, 3, 8, Some((split as u64, lower_ptr))).unwrap();
            for row in 0..3 {
                let red_hit = reduced_top[row].iter().find(|&&(_, t)| t == boost_tok as u32);
                let spl_hit = split_reduced[row].iter().find(|&&(_, t)| t == boost_tok as u32);
                assert_eq!(spl_hit.map(|&(s, t)| (s.to_bits(), t)), red_hit.map(|&(s, t)| (s.to_bits(), t)));
            }

            // Reset draft_vocabulary to full vocab and verify full 2-GPU split DFlash2 head matches single GPU bit-for-bit!
            owner.draft_vocabulary(&head_op, 0, &[], true).unwrap();
            let split_full = owner.dflash2_head(&head_op, 3, 8, Some((split as u64, lower_ptr))).unwrap();
            for row in 0..3 {
                let a_bits: Vec<(u32, u32)> = lora_top[row].iter().map(|&(s, t)| (s.to_bits(), t)).collect();
                let b_bits: Vec<(u32, u32)> = split_full[row].iter().map(|&(s, t)| (s.to_bits(), t)).collect();
                assert_eq!(a_bits, b_bits, "row={row}: 2-GPU split DFlash2 head must match single-GPU bit-for-bit");
            }
        }
    }

    #[test]
    fn draft_vocabulary_oom_leaves_full_vocabulary_intact() {
        // Tight budget (24 MiB) holds a small synthetic Q8_0 head (~2.2 MiB) but cannot hold the
        // 16384/24576-row draft extras buffer (~36-54 MiB). `draft_vocabulary` MUST fail with budget
        // exceeded and leave `draft_rows == 0` so callers fall back to full vocabulary cleanly.
        let Ok(mut gpu) = Backend::new(0, 24 << 20) else {
            eprintln!("SKIPPED: draft_vocabulary_oom requires a CUDA/HIP GPU");
            return;
        };
        let shape = crate::shape::QWEN4;
        gpu.set_shape(shape).unwrap();
        let vocab = 1024usize;
        let (_, _, _, head_bytes) = synthetic_head_operands(shape, vocab);
        let head_op = Operand::bytes("oom.head", &head_bytes, 8, vocab as u64, shape.hidden as u64);
        gpu.pin(std::slice::from_ref(&head_op)).unwrap();
        let err = gpu.draft_vocabulary(&head_op, 512, &[700, 800], true).unwrap_err();
        assert!(err.contains("exceeds the VRAM budget"), "expected VRAM budget error, got: {err}");
        let (rows, extras, _) = gpu.draft_vocabulary_info(vocab as u64, 16).unwrap();
        assert_eq!((rows, extras), (0, 0), "OOM in sd_draft_vocabulary must leave draft_rows=0 and extras=0");
    }

    /// Phase 3D GPU verification: Shared 256-token Paged KV (`SlotLayout::SharedPaged`) with
    /// scrambled non-contiguous physical pages must match continuous KV bit-for-bit across:
    /// - 255->256 KV page & 63->64 Indexer block boundaries
    /// - >2048 tokens (`complete > 512`) sparse indexer (`qsa_block_scores_tiled`,
    ///   `qsa_block_scores_hist_v`, `qsa_decode_parts`/`qsa_decode_parts_staged`, `qsa_flash*`)
    /// - `state_digest` SHA-256 identity
    /// - Shared tail page Copy-on-Write (`sd_paged_kv_cow_copy`) with zero corruption of source slot
    /// - `save_positions` / `restore_positions` round-trip onto fresh physical pages
    /// - `sd_paged_kv_oob_check() == 0` and fail-closed `sd_kv_grow` rejection.
    #[test]
    fn paged_kv_matches_continuous_bit_for_bit_across_boundaries_sparse_and_cow() {
        let Ok(mut gpu_ref) = Backend::new(0, 1024 << 20) else {
            eprintln!("SKIPPED: paged_kv GPU test requires a CUDA/HIP GPU");
            return;
        };
        let Ok(mut gpu_paged) = Backend::new(0, 1024 << 20) else {
            eprintln!("SKIPPED: paged_kv GPU test could not create second backend");
            return;
        };

        use super::wave4_gpu_tests::random_blocks;
        let shape = crate::shape::QWEN4;
        let (h, w, s, r) = (shape.hidden, shape.expert_width, shape.hc_width(), shape.hc_rank);
        let q_heads = shape.heads; // 16
        let kv_heads = crate::shape::KV_HEADS; // 2
        let experts = 16usize;
        let context = 3072u64; // 12 logical pages (exercises > 2048 sparse top-512 path!)
        let prefill_cap = 256u64;

        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let bank_gate = random_blocks(&mut seed, 8, experts * w * h);
        let bank_up = random_blocks(&mut seed, 8, experts * w * h);
        let bank_down = random_blocks(&mut seed, 8, experts * h * w);
        let sh_gate = random_blocks(&mut seed, 8, w * h);
        let sh_up = random_blocks(&mut seed, 8, w * h);
        let sh_down = random_blocks(&mut seed, 8, h * w);
        let router_f32: Vec<f32> = (0..experts * h).map(|i| (((i * 29 + 3) % 17) as f32 - 8.0) * 0.03125).collect();
        let router_bf16 = super::narrow_bf16(bytemuck_bytes(&router_f32), "pkv.router").unwrap();
        let mix_f32 = vec![0.25f32; h];
        let mix_bf16 = super::narrow_bf16(bytemuck_bytes(&mix_f32), "pkv.mix").unwrap();

        let ones_s = bytemuck_bytes(&vec![1.0f32; s]).to_vec();
        let hc_down_z = vec![0u8; r * (s / 32) * 34];
        let hc_up_z = vec![0u8; s * (r / 32) * 34];
        let hc_bias_f32 = vec![0.25f32; 4 * s];
        let hc_bias = bytemuck_bytes(&hc_bias_f32).to_vec();

        // Non-trivial Q8_0 QSA projections so attention, Q/K/V, and Indexer scores are active.
        let w_q = random_blocks(&mut seed, 8, q_heads * 512 * h);
        let w_k = random_blocks(&mut seed, 8, kv_heads * 256 * h);
        let w_v = random_blocks(&mut seed, 8, kv_heads * 256 * h);
        let w_iq = random_blocks(&mut seed, 8, 512 * h);
        let w_ik = random_blocks(&mut seed, 8, 128 * h);
        let w_o = random_blocks(&mut seed, 8, h * q_heads * 256);
        let norm256 = bytemuck_bytes(&vec![1.0f32; 256]).to_vec();
        let norm128 = bytemuck_bytes(&vec![1.0f32; 128]).to_vec();

        let moe_ops = [
            Operand::bytes("pkv.gate", &bank_gate, 8, (experts * w) as u64, h as u64),
            Operand::bytes("pkv.up", &bank_up, 8, (experts * w) as u64, h as u64),
            Operand::bytes("pkv.down", &bank_down, 8, (experts * h) as u64, w as u64),
            Operand::bytes("pkv.sh_gate", &sh_gate, 8, w as u64, h as u64),
            Operand::bytes("pkv.sh_up", &sh_up, 8, w as u64, h as u64),
            Operand::bytes("pkv.sh_down", &sh_down, 8, h as u64, w as u64),
            Operand::bytes("pkv.router", &router_bf16, 30, experts as u64, h as u64),
            Operand::bytes("pkv.mix", &mix_bf16, 30, 1, h as u64),
        ];
        let hc_ops = [
            Operand::bytes("pkv.hc_norm", &ones_s, 0, 1, s as u64),
            Operand::bytes("pkv.hc_down", &hc_down_z, 8, r as u64, s as u64),
            Operand::bytes("pkv.hc_up", &hc_up_z, 8, s as u64, r as u64),
            Operand::bytes("pkv.hc_bias", &hc_bias, 0, 4, s as u64),
        ];
        let layer3_ops = [
            hc_ops[0].clone(), hc_ops[1].clone(), hc_ops[2].clone(), hc_ops[3].clone(),
            Operand::bytes("pkv.q", &w_q, 8, (q_heads * 512) as u64, h as u64),
            Operand::bytes("pkv.k", &w_k, 8, (kv_heads * 256) as u64, h as u64),
            Operand::bytes("pkv.v", &w_v, 8, (kv_heads * 256) as u64, h as u64),
            Operand::bytes("pkv.iq", &w_iq, 8, 512, h as u64),
            Operand::bytes("pkv.ik", &w_ik, 8, 128, h as u64),
            Operand::bytes("pkv.o", &w_o, 8, h as u64, (q_heads * 256) as u64),
            Operand::bytes("pkv.qnorm", &norm256, 0, 1, 256),
            Operand::bytes("pkv.knorm", &norm256, 0, 1, 256),
            Operand::bytes("pkv.iqnorm", &norm128, 0, 1, 128),
            Operand::bytes("pkv.iknorm", &norm128, 0, 1, 128),
            hc_ops[0].clone(), hc_ops[1].clone(), hc_ops[2].clone(), hc_ops[3].clone(),
        ];

        // Configure continuous reference backend (layer 3 only).
        gpu_ref.set_shape(shape).unwrap();
        gpu_ref.wide_q8_decode().unwrap();
        gpu_ref.configure_gemm(2, true).unwrap();
        gpu_ref.reserve_model_state(context, &[3], prefill_cap, false).unwrap();
        gpu_ref.register_resident_moe("blk.3.", &moe_ops, experts as u64, 0, experts as u64, true, false).unwrap();
        gpu_ref.experts_finalize().unwrap();
        gpu_ref.register_decoder_layer(3, &layer3_ops, context).unwrap();

        // Configure Paged KV backend (layer 3 only, 28 physical pages, 4 slots).
        gpu_paged.set_shape(shape).unwrap();
        gpu_paged.wide_q8_decode().unwrap();
        gpu_paged.configure_gemm(2, true).unwrap();
        gpu_paged.reserve_model_state_ex(context, &[3], prefill_cap, false, true).unwrap();
        gpu_paged.register_resident_moe("blk.3.", &moe_ops, experts as u64, 0, experts as u64, true, false).unwrap();
        gpu_paged.experts_finalize().unwrap();
        gpu_paged.create_paged_kv(context, &[3], 28, 4).unwrap();
        gpu_paged.register_decoder_layer(3, &layer3_ops, context).unwrap();
        gpu_paged.configure_paged_vram_slots(4).unwrap();

        // Verify fail-closed rejection of sd_kv_grow when Paged KV is active.
        assert!(gpu_paged.grow_kv(context + 256, 0).is_err(), "sd_kv_grow must fail closed when Paged KV is active");

        // Map slot 0 with deliberately scrambled non-contiguous physical pages [0..12).
        let slot0_pages: [i32; 12] = [19, 3, 25, 8, 14, 1, 22, 6, 17, 11, 27, 4];
        gpu_paged.paged_kv_set_table(0, 0, &slot0_pages).unwrap();

        // Deterministic input rows for 2,310 positions (crosses 255->256, 511->512, ..., AND > 2048 sparse threshold!).
        let make_rows = |start: usize, count: usize, salt: usize| -> Vec<f32> {
            (0..count * s)
                .map(|i| {
                    let pos = start + i / s;
                    let col = i % s;
                    let v = ((pos.wrapping_mul(131) ^ col.wrapping_mul(17) ^ salt) % 37) as f32 - 18.0;
                    v * 0.04
                })
                .collect()
        };

        // 1. Prefill 2,300 tokens in chunks crossing 255->256 and 63->64 boundaries and >2048 sparse selection.
        let mut pos = 0usize;
        for chunk in [250usize, 30, 256, 256, 256, 256, 256, 256, 256, 228] {
            let inp = make_rows(pos, chunk, 0);
            let out_ref = gpu_ref.prefill_layers(3, 4, Some(&inp), pos as u64, chunk as u64, 4).unwrap();
            let out_pg = gpu_paged.prefill_layers(3, 4, Some(&inp), pos as u64, chunk as u64, 4).unwrap();
            assert_eq!(
                out_pg.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                out_ref.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "prefill chunk pos={pos} len={chunk} must match continuous KV bit-for-bit"
            );
            pos += chunk;
        }
        assert_eq!(pos, 2300);

        // Compare state_digest(2300) bit-for-bit (SHA-256 across all KV runs, indexer blocks, and rolling history).
        let digest_ref_2300 = gpu_ref.state_digest(2300).unwrap();
        let digest_pg_2300 = gpu_paged.state_digest(2300).unwrap();
        assert_eq!(digest_pg_2300, digest_ref_2300, "Paged KV state_digest(2300) must match continuous SHA-256");

        // 2. Decode (V=1) + Verify (V=4) past >2048 tokens AND crossing 2303->2304 (page boundary 9*256 = 2304!).
        let dec_in = make_rows(2300, 1, 0);
        let dec_ref = gpu_ref.decode_span(3, 4, &dec_in, 2300).unwrap();
        let dec_pg = gpu_paged.decode_span(3, 4, &dec_in, 2300).unwrap();
        assert_eq!(
            dec_pg.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            dec_ref.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "decode_span at pos=2300 (>2048 sparse) must match continuous bit-for-bit"
        );

        let ver_in = make_rows(2301, 4, 0); // covers 2301, 2302, 2303 (page 8), 2304 (page 9)!
        let ver_ref = gpu_ref.verify_span(3, 4, &ver_in, 2301).unwrap();
        let ver_pg = gpu_paged.verify_span(3, 4, &ver_in, 2301).unwrap();
        assert_eq!(
            ver_pg.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            ver_ref.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "verify_span crossing 2303->2304 page boundary must match continuous bit-for-bit"
        );
        let digest_ref_2305 = gpu_ref.state_digest(2305).unwrap();
        let digest_pg_2305 = gpu_paged.state_digest(2305).unwrap();
        assert_eq!(digest_pg_2305, digest_ref_2305, "state_digest(2305) after boundary verify must match continuous");

        // 3. Copy-on-Write on shared tail page: slot 1 shares logical page 0 (phys=19) and CoW-copies
        //    logical page 1 prefix [0..20) (tokens 256..276, 5 indexer blocks) from phys=3 to phys=26.
        gpu_paged.paged_kv_cow_copy(slot0_pages[1] as u32, 26, 20).unwrap();
        gpu_paged.paged_kv_set_table(1, 0, &[slot0_pages[0], 26]).unwrap();
        gpu_paged.select_vram_slot(1).unwrap();
        let fork_in = make_rows(276, 4, 999);
        let fork_out = gpu_paged.verify_span(3, 4, &fork_in, 276).unwrap();
        assert!(fork_out.iter().all(|v| v.is_finite()), "CoW forked slot 1 verify must be finite");

        // Verify slot 0 was NOT corrupted by slot 1's CoW writes!
        gpu_paged.select_vram_slot(0).unwrap();
        let digest_pg_2305_after = gpu_paged.state_digest(2305).unwrap();
        assert_eq!(digest_pg_2305_after, digest_ref_2305, "CoW write on slot 1 must not corrupt slot 0");

        // 4. save_positions / restore_positions round-trip onto fresh physical pages on slot 2.
        let mut saved = gpu_paged.save_positions(0, 300, true).unwrap();
        let slot0_digest_300 = gpu_paged.state_digest(300).unwrap();
        gpu_paged.paged_kv_set_table(2, 0, &[20, 21]).unwrap();
        gpu_paged.select_vram_slot(2).unwrap();
        gpu_paged.restore_positions(&mut saved).unwrap();
        let slot2_digest_300 = gpu_paged.state_digest(300).unwrap();
        assert_eq!(slot2_digest_300, slot0_digest_300, "save_positions/restore_positions round-trip must be bit-exact");

        // 5. Latched OOB sentinel flag must remain 0 throughout all tests.
        assert_eq!(gpu_paged.paged_kv_oob_check().unwrap(), 0, "Paged KV OOB sentinel must remain 0");
    }

    #[test]
    fn qwen4_16row_verify_and_head_lora_match_single_row_bit_for_bit() {
        use super::wave4_gpu_tests::random_blocks;
        let shape = crate::shape::QWEN4;
        let h = shape.hidden;
        let s = 4 * h;
        let r = shape.hc_rank;
        let q_heads = shape.heads;
        let kv_heads = 2usize;
        let w = shape.expert_width;
        let context = 4096u64;
        let prefill_cap = 256u64;
        let vocab = 1024usize;
        let rank = 8usize;
        let experts = 16usize;

        let mut seed = 0x517c_c1b7_2722_0a95u64;
        let bank_gate = random_blocks(&mut seed, 8, experts * w * h);
        let bank_up = random_blocks(&mut seed, 8, experts * w * h);
        let bank_down = random_blocks(&mut seed, 8, experts * h * w);
        let sh_gate = random_blocks(&mut seed, 8, w * h);
        let sh_up = random_blocks(&mut seed, 8, w * h);
        let sh_down = random_blocks(&mut seed, 8, h * w);
        let router_f32: Vec<f32> = (0..experts * h).map(|i| (((i * 29 + 3) % 17) as f32 - 8.0) * 0.03125).collect();
        let router_bf16 = super::narrow_bf16(bytemuck_bytes(&router_f32), "p4.router").unwrap();
        let mix_f32 = vec![0.25f32; h];
        let mix_bf16 = super::narrow_bf16(bytemuck_bytes(&mix_f32), "p4.mix").unwrap();

        let ones_s = bytemuck_bytes(&vec![1.0f32; s]).to_vec();
        let hc_down_q = random_blocks(&mut seed, 8, r * s);
        let hc_up_q = random_blocks(&mut seed, 8, s * r);
        let hc_bias = bytemuck_bytes(&vec![0.25f32; 4 * s]).to_vec();

        let w_q = random_blocks(&mut seed, 8, q_heads * 512 * h);
        let w_k = random_blocks(&mut seed, 8, kv_heads * 256 * h);
        let w_v = random_blocks(&mut seed, 8, kv_heads * 256 * h);
        let w_iq = random_blocks(&mut seed, 8, 512 * h);
        let w_ik = random_blocks(&mut seed, 8, 128 * h);
        let w_o = random_blocks(&mut seed, 8, h * q_heads * 256);
        let norm256 = bytemuck_bytes(&vec![1.0f32; 256]).to_vec();
        let norm128 = bytemuck_bytes(&vec![1.0f32; 128]).to_vec();
        let w_head = random_blocks(&mut seed, 8, vocab * h);

        let moe_ops = [
            Operand::bytes("p4.gate", &bank_gate, 8, (experts * w) as u64, h as u64),
            Operand::bytes("p4.up", &bank_up, 8, (experts * w) as u64, h as u64),
            Operand::bytes("p4.down", &bank_down, 8, (experts * h) as u64, w as u64),
            Operand::bytes("p4.sh_gate", &sh_gate, 8, w as u64, h as u64),
            Operand::bytes("p4.sh_up", &sh_up, 8, w as u64, h as u64),
            Operand::bytes("p4.sh_down", &sh_down, 8, h as u64, w as u64),
            Operand::bytes("p4.router", &router_bf16, 30, experts as u64, h as u64),
            Operand::bytes("p4.mix", &mix_bf16, 30, 1, h as u64),
        ];
        let hc_ops = [
            Operand::bytes("p4.hc_norm", &ones_s, 0, 1, s as u64),
            Operand::bytes("p4.hc_down", &hc_down_q, 8, r as u64, s as u64),
            Operand::bytes("p4.hc_up", &hc_up_q, 8, s as u64, r as u64),
            Operand::bytes("p4.hc_bias", &hc_bias, 0, 4, s as u64),
        ];
        let layer3_ops = [
            hc_ops[0].clone(), hc_ops[1].clone(), hc_ops[2].clone(), hc_ops[3].clone(),
            Operand::bytes("p4.q", &w_q, 8, (q_heads * 512) as u64, h as u64),
            Operand::bytes("p4.k", &w_k, 8, (kv_heads * 256) as u64, h as u64),
            Operand::bytes("p4.v", &w_v, 8, (kv_heads * 256) as u64, h as u64),
            Operand::bytes("p4.iq", &w_iq, 8, 512, h as u64),
            Operand::bytes("p4.ik", &w_ik, 8, 128, h as u64),
            Operand::bytes("p4.o", &w_o, 8, h as u64, (q_heads * 256) as u64),
            Operand::bytes("p4.qnorm", &norm256, 0, 1, 256),
            Operand::bytes("p4.knorm", &norm256, 0, 1, 256),
            Operand::bytes("p4.iqnorm", &norm128, 0, 1, 128),
            Operand::bytes("p4.iknorm", &norm128, 0, 1, 128),
            hc_ops[0].clone(), hc_ops[1].clone(), hc_ops[2].clone(), hc_ops[3].clone(),
        ];
        let head_ops = [
            hc_ops[0].clone(),
            hc_ops[1].clone(),
            hc_ops[2].clone(),
            Operand::bytes("p4.head", &w_head, 8, vocab as u64, h as u64),
        ];
        let det_vec = |len: usize, s0: usize, scale: f32| -> Vec<f32> {
            (0..len).map(|i| (((i.wrapping_mul(37).wrapping_add(s0 * 13)) % 29) as f32 - 14.0) * scale).collect()
        };
        let lora_a = det_vec(rank * h, 40, 0.02);
        let lora_b_f16: Vec<u16> = det_vec(rank * vocab, 41, 0.02).into_iter().map(crate::formats::f32_to_f16).collect();
        let lora_b_bytes: Vec<u8> = lora_b_f16.iter().flat_map(|v| v.to_le_bytes()).collect();

        let make_backend = || -> Backend {
            let mut b = Backend::new(0, 6 << 30).unwrap();
            b.set_shape(shape).unwrap();
            b.wide_q8_decode().unwrap();
            b.configure_gemm(2, true).unwrap();
            b.reserve_model_state_ex(context, &[3], prefill_cap, false, true).unwrap();
            b.register_resident_moe("blk.3.", &moe_ops, experts as u64, 0, experts as u64, true, false).unwrap();
            b.experts_finalize().unwrap();
            b.create_paged_kv(context, &[3], 32, 4).unwrap();
            b.register_decoder_layer(3, &layer3_ops, context).unwrap();
            b.configure_paged_vram_slots(4).unwrap();
            b.paged_kv_set_table(0, 0, &[5, 2, 9, 0]).unwrap();
            b.set_head_lora(&lora_a, &lora_b_bytes, true, rank, h, vocab, vocab).unwrap();
            b
        };

        let mut gpu_multi = make_backend();
        let mut gpu_single = make_backend();

        let make_rows = |start: usize, count: usize| -> Vec<f32> {
            (0..count * s)
                .map(|i| {
                    let pos = start + i / s;
                    let col = i % s;
                    (((pos.wrapping_mul(97) ^ col.wrapping_mul(19)) % 31) as f32 - 15.0) * 0.03
                })
                .collect()
        };

        // Prefill 32 tokens first, then run 14-row verify_span (8+6 split) vs 14 single-row calls.
        let pre = make_rows(0, 32);
        gpu_multi.prefill_layers(3, 4, Some(&pre), 0, 32, 4).unwrap();
        gpu_single.prefill_layers(3, 4, Some(&pre), 0, 32, 4).unwrap();

        let rows14 = make_rows(32, 14);
        let out_multi = gpu_multi.verify_span(3, 4, &rows14, 32).unwrap();
        let mut out_single = Vec::with_capacity(rows14.len());
        for r in 0..14 {
            let one = gpu_single.verify_span(3, 4, &rows14[r * s..(r + 1) * s], 32 + r as u64).unwrap();
            out_single.extend_from_slice(&one);
        }
        assert_eq!(
            out_multi.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            out_single.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "14-row Qwen4 verify_span (8+6 split) must match 1-row-at-a-time decode bit-for-bit"
        );

        // Test 16-row output_head + apply_head_lora (8+8 split) vs 16 single-row calls.
        let rows16 = make_rows(100, 16);
        let (toks16, scores16, conf16) = gpu_multi.output_head(&head_ops, &rows16, true, 16, true, None, None).unwrap();
        let conf16 = conf16.unwrap();
        let top16 = match scores16.unwrap() {
            Scores::Top(rows) => rows,
            _ => panic!("expected Scores::Top"),
        };
        assert_eq!(toks16.len(), 16);
        for r in 0..16 {
            let (tok1, sc1, c1) = gpu_single.output_head(&head_ops, &rows16[r * s..(r + 1) * s], true, 16, true, None, None).unwrap();
            let c1 = c1.unwrap();
            let top1 = match sc1.unwrap() {
                Scores::Top(rows) => rows,
                _ => panic!("expected Scores::Top"),
            };
            assert_eq!(toks16[r], tok1[0], "16-row head token mismatch at row {r}");
            assert_eq!(conf16[r].to_bits(), c1[0].to_bits(), "16-row head confidence mismatch at row {r}");
            assert_eq!(
                top16[r].iter().map(|&(l, t)| (l.to_bits(), t)).collect::<Vec<_>>(),
                top1[0].iter().map(|&(l, t)| (l.to_bits(), t)).collect::<Vec<_>>(),
                "16-row head top-16 mismatch at row {r}"
            );
        }
        assert_eq!(gpu_multi.paged_kv_oob_check().unwrap(), 0);
    }

    #[test]
    fn qwen4_e2_batch_8slots_16rows_matches_single_slot_bit_for_bit() {
        use super::wave4_gpu_tests::random_blocks;
        let shape = crate::shape::QWEN4;
        let h = shape.hidden;
        let s = 4 * h;
        let r = shape.hc_rank;
        let q_heads = shape.heads;
        let kv_heads = 2usize;
        let w = shape.expert_width;
        let context = 10240u64;
        let pages_per_slot = (context as usize) / 256; // 40
        let total_slots = 8usize;
        let total_pages = (total_slots * pages_per_slot) as u32; // 320
        let prefill_cap = 512u64;
        let vocab = 1024usize;
        let experts = 16usize;

        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let bank_gate = random_blocks(&mut seed, 8, experts * w * h);
        let bank_up = random_blocks(&mut seed, 8, experts * w * h);
        let bank_down = random_blocks(&mut seed, 8, experts * h * w);
        let sh_gate = random_blocks(&mut seed, 8, w * h);
        let sh_up = random_blocks(&mut seed, 8, w * h);
        let sh_down = random_blocks(&mut seed, 8, h * w);
        let router_f32: Vec<f32> = (0..experts * h).map(|i| (((i * 29 + 3) % 17) as f32 - 8.0) * 0.03125).collect();
        let router_bf16 = super::narrow_bf16(bytemuck_bytes(&router_f32), "e2b.router").unwrap();
        let mix_f32 = vec![0.25f32; h];
        let mix_bf16 = super::narrow_bf16(bytemuck_bytes(&mix_f32), "e2b.mix").unwrap();

        let ones_s = bytemuck_bytes(&vec![1.0f32; s]).to_vec();
        let hc_down_q = random_blocks(&mut seed, 8, r * s);
        let hc_up_q = random_blocks(&mut seed, 8, s * r);
        let hc_bias = bytemuck_bytes(&vec![0.25f32; 4 * s]).to_vec();

        // Non-trivial DeltaNet weights for layers 0..3.
        let gd_qkv = random_blocks(&mut seed, 8, shape.delta_channels() * h);
        let gd_gate = random_blocks(&mut seed, 8, shape.delta_value_heads * 128 * h);
        let gd_beta_f32: Vec<f32> = (0..shape.delta_value_heads * h).map(|i| (((i * 13 + 7) % 19) as f32 - 9.0) * 0.0078125).collect();
        let gd_beta = super::narrow_bf16(bytemuck_bytes(&gd_beta_f32), "e2b.beta").unwrap();
        let gd_alpha_f32: Vec<f32> = (0..shape.delta_value_heads * h).map(|i| (((i * 17 + 5) % 23) as f32 - 11.0) * 0.0078125).collect();
        let gd_alpha = super::narrow_bf16(bytemuck_bytes(&gd_alpha_f32), "e2b.alpha").unwrap();
        let gd_out = random_blocks(&mut seed, 8, h * shape.delta_value_heads * 128);
        let gd_conv_f32: Vec<f32> = (0..shape.delta_channels() * 4).map(|i| (((i * 11 + 1) % 15) as f32 - 7.0) * 0.01).collect();
        let gd_conv = bytemuck_bytes(&gd_conv_f32).to_vec();
        let gd_a = bytemuck_bytes(&vec![-4.0f32; shape.delta_value_heads]).to_vec();
        let gd_dt = bytemuck_bytes(&vec![0.5f32; shape.delta_value_heads]).to_vec();
        let gd_norm = bytemuck_bytes(&vec![1.0f32; 128]).to_vec();

        // Non-trivial QSA weights for layer 3.
        let w_q = random_blocks(&mut seed, 8, q_heads * 512 * h);
        let w_k = random_blocks(&mut seed, 8, kv_heads * 256 * h);
        let w_v = random_blocks(&mut seed, 8, kv_heads * 256 * h);
        let w_iq = random_blocks(&mut seed, 8, 512 * h);
        let w_ik = random_blocks(&mut seed, 8, 128 * h);
        let w_o = random_blocks(&mut seed, 8, h * q_heads * 256);
        let norm256 = bytemuck_bytes(&vec![1.0f32; 256]).to_vec();
        let norm128 = bytemuck_bytes(&vec![1.0f32; 128]).to_vec();
        let w_head = random_blocks(&mut seed, 8, vocab * h);

        let moe_ops = [
            Operand::bytes("e2b.gate", &bank_gate, 8, (experts * w) as u64, h as u64),
            Operand::bytes("e2b.up", &bank_up, 8, (experts * w) as u64, h as u64),
            Operand::bytes("e2b.down", &bank_down, 8, (experts * h) as u64, w as u64),
            Operand::bytes("e2b.sh_gate", &sh_gate, 8, w as u64, h as u64),
            Operand::bytes("e2b.sh_up", &sh_up, 8, w as u64, h as u64),
            Operand::bytes("e2b.sh_down", &sh_down, 8, h as u64, w as u64),
            Operand::bytes("e2b.router", &router_bf16, 30, experts as u64, h as u64),
            Operand::bytes("e2b.mix", &mix_bf16, 30, 1, h as u64),
        ];
        let hc_ops = [
            Operand::bytes("e2b.hc_norm", &ones_s, 0, 1, s as u64),
            Operand::bytes("e2b.hc_down", &hc_down_q, 8, r as u64, s as u64),
            Operand::bytes("e2b.hc_up", &hc_up_q, 8, s as u64, r as u64),
            Operand::bytes("e2b.hc_bias", &hc_bias, 0, 4, s as u64),
        ];
        let linear_ops = [
            hc_ops[0].clone(), hc_ops[1].clone(), hc_ops[2].clone(), hc_ops[3].clone(),
            Operand::bytes("e2b.qkv", &gd_qkv, 8, shape.delta_channels() as u64, h as u64),
            Operand::bytes("e2b.z", &gd_gate, 8, (shape.delta_value_heads * 128) as u64, h as u64),
            Operand::bytes("e2b.beta", &gd_beta, 30, shape.delta_value_heads as u64, h as u64),
            Operand::bytes("e2b.alpha", &gd_alpha, 30, shape.delta_value_heads as u64, h as u64),
            Operand::bytes("e2b.out", &gd_out, 8, h as u64, (shape.delta_value_heads * 128) as u64),
            Operand::bytes("e2b.conv", &gd_conv, 0, shape.delta_channels() as u64, 4),
            Operand::bytes("e2b.dt", &gd_dt, 0, 1, shape.delta_value_heads as u64),
            Operand::bytes("e2b.a", &gd_a, 0, 1, shape.delta_value_heads as u64),
            Operand::bytes("e2b.gnorm", &gd_norm, 0, 1, 128),
            hc_ops[0].clone(), hc_ops[1].clone(), hc_ops[2].clone(), hc_ops[3].clone(),
        ];
        let qsa_ops = [
            hc_ops[0].clone(), hc_ops[1].clone(), hc_ops[2].clone(), hc_ops[3].clone(),
            Operand::bytes("e2b.q", &w_q, 8, (q_heads * 512) as u64, h as u64),
            Operand::bytes("e2b.k", &w_k, 8, (kv_heads * 256) as u64, h as u64),
            Operand::bytes("e2b.v", &w_v, 8, (kv_heads * 256) as u64, h as u64),
            Operand::bytes("e2b.iq", &w_iq, 8, 512, h as u64),
            Operand::bytes("e2b.ik", &w_ik, 8, 128, h as u64),
            Operand::bytes("e2b.o", &w_o, 8, h as u64, (q_heads * 256) as u64),
            Operand::bytes("e2b.qnorm", &norm256, 0, 1, 256),
            Operand::bytes("e2b.knorm", &norm256, 0, 1, 256),
            Operand::bytes("e2b.iqnorm", &norm128, 0, 1, 128),
            Operand::bytes("e2b.iknorm", &norm128, 0, 1, 128),
            hc_ops[0].clone(), hc_ops[1].clone(), hc_ops[2].clone(), hc_ops[3].clone(),
        ];
        let head_ops = [
            hc_ops[0].clone(),
            hc_ops[1].clone(),
            hc_ops[2].clone(),
            Operand::bytes("e2b.head", &w_head, 8, vocab as u64, h as u64),
        ];

        let make_backend = || -> Backend {
            let mut b = Backend::new(0, 6 << 30).unwrap();
            b.set_shape(shape).unwrap();
            b.wide_q8_decode().unwrap();
            b.configure_gemm(2, true).unwrap();
            b.reserve_model_state_ex(context, &[0, 1, 2, 3], prefill_cap, false, true).unwrap();
            for l in 0..4 {
                b.register_resident_moe(&format!("blk.{l}."), &moe_ops, experts as u64, 0, experts as u64, true, false).unwrap();
            }
            b.experts_finalize().unwrap();
            b.create_paged_kv(context, &[3], total_pages, total_slots as u32).unwrap();
            for l in 0..3 {
                b.register_decoder_layer(l, &linear_ops, context).unwrap();
            }
            b.register_decoder_layer(3, &qsa_ops, context).unwrap();
            b.verify_reserve().unwrap();
            b.configure_paged_vram_slots(total_slots).unwrap();
            // Assign disjoint shuffled physical pages to all 8 slots.
            for slot in 0..total_slots {
                let table: Vec<i32> = (0..pages_per_slot)
                    .map(|p| (slot * pages_per_slot + (p * 7 + 3) % pages_per_slot) as i32)
                    .collect();
                b.paged_kv_set_table(slot, 0, &table).unwrap();
            }
            b
        };

        let mut gpu_batch = make_backend();
        let mut gpu_single = make_backend();

        let make_rows = |slot: usize, start: usize, count: usize| -> Vec<f32> {
            (0..count * s)
                .map(|i| {
                    let pos = start + i / s;
                    let col = i % s;
                    (((pos.wrapping_mul(97) ^ col.wrapping_mul(19) ^ slot.wrapping_mul(53)) % 31) as f32 - 15.0) * 0.01
                })
                .collect()
        };

        // Prefill each slot to a distinct length covering all 3 QSA branches:
        // - slots 0..6: small context (complete <= 512)
        // - slot 6: medium context (512 < complete <= 2048 -> qsa_select_row_small_pos radix path)
        // - slot 7: large context (complete > 2048 -> qsa_block_scores_hist_batch + qsa_select_finish_u16_batch u16 hist path)
        let mut slot_pos = [12usize, 16, 20, 24, 28, 32, 2100, 8240];
        for slot in 0..total_slots {
            gpu_batch.select_vram_slot(slot).unwrap();
            gpu_single.select_vram_slot(slot).unwrap();
            let total = slot_pos[slot];
            let mut off = 0usize;
            while off < total {
                let chunk = (total - off).min(prefill_cap as usize);
                let rows = make_rows(slot, off, chunk);
                gpu_batch.prefill_layers(0, 4, Some(&rows), off as u64, chunk as u64, 1).unwrap();
                gpu_single.prefill_layers(0, 4, Some(&rows), off as u64, chunk as u64, 1).unwrap();
                off += chunk;
            }
        }

        // Helper to run one E2 batch round and assert 0-ULP bit-exact parity vs per-slot verify_span.
        let run_round = |gpu_batch: &mut Backend,
                         gpu_single: &mut Backend,
                         slot_pos: &mut [usize; 8],
                         plan: &[(usize, usize, usize)]| {
            let mut batch_slots = Vec::with_capacity(plan.len());
            let mut batch_in = Vec::new();
            let mut single_out = Vec::new();
            let mut row_off = 0usize;
            for &(slot, nrows, kept) in plan {
                let pos = slot_pos[slot];
                let rows = make_rows(slot, pos, nrows);
                batch_slots.push(BatchSlot {
                    slot: slot as u32,
                    row_off: row_off as u32,
                    rows: nrows as u32,
                    position: pos as u32,
                    rope_delta: 0,
                });
                batch_in.extend_from_slice(&rows);
                row_off += nrows;

                gpu_single.select_vram_slot(slot).unwrap();
                let out = gpu_single.verify_span(0, 4, &rows, pos as u64).unwrap();
                gpu_single.verify_commit(0, 4, kept as u64).unwrap();
                single_out.extend_from_slice(&out);
            }
            let total_rows = row_off;
            gpu_batch.verify_batch_queue(0, 4, &batch_slots, Some(&batch_in)).unwrap();
            let (_head, batch_out) = gpu_batch
                .output_head_rows(&head_ops, Rows::Layer(3), total_rows, false, 0, false, None, None, None)
                .unwrap();
            for (&(slot, nrows, kept), bs) in plan.iter().zip(&batch_slots) {
                gpu_batch.verify_batch_commit(0, 4, slot, bs.row_off as usize, nrows, kept).unwrap();
                slot_pos[slot] += kept;
            }
            assert_eq!(
                batch_out.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                single_out.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "E2 meta-driven batch must match single-slot verify_span bit-for-bit (0-ULP)"
            );
        };

        // Round 1: 8 slots x 2 rows = 16 rows (all 3 QSA branches + partial DeltaNet rollback on odd slots).
        let plan_8x2: Vec<(usize, usize, usize)> = (0..8).map(|sl| (sl, 2, if sl % 2 == 0 { 2 } else { 1 })).collect();
        run_round(&mut gpu_batch, &mut gpu_single, &mut slot_pos, &plan_8x2);

        // Round 2: 2 slots x 8 rows = 16 rows (full 4-row groups + post-rollback DeltaNet continuation + >2048 hist).
        run_round(&mut gpu_batch, &mut gpu_single, &mut slot_pos, &[(1, 8, 5), (7, 8, 6)]);

        // Round 3: Repeat 8 slots x 2 rows = 16 rows to verify bounded LRU E2 graph cache hit & replay bit-exactness.
        let replays_before = gpu_batch.info().unwrap()["graph_replays"].as_u64().unwrap();
        run_round(&mut gpu_batch, &mut gpu_single, &mut slot_pos, &plan_8x2);
        let replays_after = gpu_batch.info().unwrap()["graph_replays"].as_u64().unwrap();
        assert!(
            replays_after > replays_before,
            "expected E2 LRU graph cache replay on repeated (8 slots, 16 rows) shape: before={replays_before}, after={replays_after}"
        );
        assert_eq!(gpu_batch.paged_kv_oob_check().unwrap(), 0);
    }

    fn prefill_span_multi_matches_single_slot_for(shape: crate::shape::Shape) {
        use super::wave4_gpu_tests::random_blocks;
        let h = shape.hidden;
        let s = 4 * h;
        let r = shape.hc_rank;
        let q_heads = shape.heads;
        let kv_heads = 2usize;
        let w = shape.expert_width;
        let context = 4096u64;
        let pages_per_slot = (context as usize) / 256; // 16
        let total_slots = 4usize;
        let total_pages = (total_slots * pages_per_slot) as u32;
        let prefill_cap = 256u64;
        let experts = 16usize;

        // Use realistic ~1/256 Q8_0 scales so activations stay O(1) across all 4 layers (preventing
        // unnormalized random-weight SiLU blowup from masking downstream PLE / QSA parity).
        let scaled_q8 = |seed: &mut u64, values: usize| -> Vec<u8> {
            let mut buf = random_blocks(seed, 8, values);
            for blk in buf.chunks_exact_mut(34) {
                blk[0] = 0x00;
                blk[1] = 0x1c; // FP16 2^-8 = 0.00390625 (Q8 values in [-128,127] -> weight ~ [-0.5, 0.5])
            }
            buf
        };

        let mut seed = 0x1234_5678_9abc_def0u64;
        let bank_gate = scaled_q8(&mut seed, experts * w * h);
        let bank_up = scaled_q8(&mut seed, experts * w * h);
        let bank_down = scaled_q8(&mut seed, experts * h * w);
        let sh_gate = scaled_q8(&mut seed, w * h);
        let sh_up = scaled_q8(&mut seed, w * h);
        let sh_down = scaled_q8(&mut seed, h * w);
        let router_f32: Vec<f32> = (0..experts * h)
            .map(|i| {
                let e = i / h;
                let col = i % h;
                (((col * 29 + e * 7 + 3) % 17) as f32 - 8.0) * 0.0078125 + (e as f32 - 7.5) * 0.0625
            })
            .collect();
        let router_bf16 = super::narrow_bf16(bytemuck_bytes(&router_f32), "pm.router").unwrap();
        let mix_f32 = vec![0.25f32; h];
        let mix_bf16 = super::narrow_bf16(bytemuck_bytes(&mix_f32), "pm.mix").unwrap();

        let ones_s = bytemuck_bytes(&vec![1.0f32; s]).to_vec();
        let hc_down_q = scaled_q8(&mut seed, r * s);
        let hc_up_q = scaled_q8(&mut seed, s * r);
        let hc_bias = bytemuck_bytes(&vec![0.25f32; 4 * s]).to_vec();

        let gd_qkv = scaled_q8(&mut seed, shape.delta_channels() * h);
        let gd_gate = scaled_q8(&mut seed, shape.delta_value_heads * 128 * h);
        let gd_beta_f32: Vec<f32> = (0..shape.delta_value_heads * h).map(|i| (((i * 13 + 7) % 19) as f32 - 9.0) * 0.0078125).collect();
        let gd_beta = super::narrow_bf16(bytemuck_bytes(&gd_beta_f32), "pm.beta").unwrap();
        let gd_alpha_f32: Vec<f32> = (0..shape.delta_value_heads * h).map(|i| (((i * 17 + 5) % 23) as f32 - 11.0) * 0.0078125).collect();
        let gd_alpha = super::narrow_bf16(bytemuck_bytes(&gd_alpha_f32), "pm.alpha").unwrap();
        let gd_out = scaled_q8(&mut seed, h * shape.delta_value_heads * 128);
        let gd_conv_f32: Vec<f32> = (0..shape.delta_channels() * 4).map(|i| (((i * 11 + 1) % 15) as f32 - 7.0) * 0.01).collect();
        let gd_conv = bytemuck_bytes(&gd_conv_f32).to_vec();
        let gd_a = bytemuck_bytes(&vec![-4.0f32; shape.delta_value_heads]).to_vec();
        let gd_dt = bytemuck_bytes(&vec![0.5f32; shape.delta_value_heads]).to_vec();
        let gd_norm = bytemuck_bytes(&vec![1.0f32; 128]).to_vec();

        let w_q = scaled_q8(&mut seed, q_heads * 512 * h);
        let w_k = scaled_q8(&mut seed, kv_heads * 256 * h);
        let w_v = scaled_q8(&mut seed, kv_heads * 256 * h);
        let w_iq = scaled_q8(&mut seed, 512 * h);
        let w_ik = scaled_q8(&mut seed, 128 * h);
        let w_o = scaled_q8(&mut seed, h * q_heads * 256);
        let norm256 = bytemuck_bytes(&vec![1.0f32; 256]).to_vec();
        let norm128 = bytemuck_bytes(&vec![1.0f32; 128]).to_vec();

        let ple_k = scaled_q8(&mut seed, s * h);
        let ple_v = scaled_q8(&mut seed, h * h);
        let ple_conv_f32: Vec<f32> = (0..s * 4).map(|i| (((i * 7 + 3) % 13) as f32 - 6.0) * 0.01).collect();
        let ple_conv = bytemuck_bytes(&ple_conv_f32).to_vec();
        let ple_ops = [
            Operand::bytes("pm.ple_k", &ple_k, 8, s as u64, h as u64),
            Operand::bytes("pm.ple_v", &ple_v, 8, h as u64, h as u64),
            Operand::bytes("pm.ple_kn", &ones_s, 0, 1, s as u64),
            Operand::bytes("pm.ple_qn", &ones_s, 0, 1, s as u64),
            Operand::bytes("pm.ple_cn", &ones_s, 0, 1, s as u64),
            Operand::bytes("pm.ple_conv", &ple_conv, 0, s as u64, 4),
        ];

        let moe_ops = [
            Operand::bytes("pm.gate", &bank_gate, 8, (experts * w) as u64, h as u64),
            Operand::bytes("pm.up", &bank_up, 8, (experts * w) as u64, h as u64),
            Operand::bytes("pm.down", &bank_down, 8, (experts * h) as u64, w as u64),
            Operand::bytes("pm.sh_gate", &sh_gate, 8, w as u64, h as u64),
            Operand::bytes("pm.sh_up", &sh_up, 8, w as u64, h as u64),
            Operand::bytes("pm.sh_down", &sh_down, 8, h as u64, w as u64),
            Operand::bytes("pm.router", &router_bf16, 30, experts as u64, h as u64),
            Operand::bytes("pm.mix", &mix_bf16, 30, 1, h as u64),
        ];
        let hc_ops = [
            Operand::bytes("pm.hc_norm", &ones_s, 0, 1, s as u64),
            Operand::bytes("pm.hc_down", &hc_down_q, 8, r as u64, s as u64),
            Operand::bytes("pm.hc_up", &hc_up_q, 8, s as u64, r as u64),
            Operand::bytes("pm.hc_bias", &hc_bias, 0, 4, s as u64),
        ];
        let linear_ops = [
            hc_ops[0].clone(), hc_ops[1].clone(), hc_ops[2].clone(), hc_ops[3].clone(),
            Operand::bytes("pm.qkv", &gd_qkv, 8, shape.delta_channels() as u64, h as u64),
            Operand::bytes("pm.z", &gd_gate, 8, (shape.delta_value_heads * 128) as u64, h as u64),
            Operand::bytes("pm.beta", &gd_beta, 30, shape.delta_value_heads as u64, h as u64),
            Operand::bytes("pm.alpha", &gd_alpha, 30, shape.delta_value_heads as u64, h as u64),
            Operand::bytes("pm.out", &gd_out, 8, h as u64, (shape.delta_value_heads * 128) as u64),
            Operand::bytes("pm.conv", &gd_conv, 0, shape.delta_channels() as u64, 4),
            Operand::bytes("pm.dt", &gd_dt, 0, 1, shape.delta_value_heads as u64),
            Operand::bytes("pm.a", &gd_a, 0, 1, shape.delta_value_heads as u64),
            Operand::bytes("pm.gnorm", &gd_norm, 0, 1, 128),
            hc_ops[0].clone(), hc_ops[1].clone(), hc_ops[2].clone(), hc_ops[3].clone(),
        ];
        let qsa_ops = [
            hc_ops[0].clone(), hc_ops[1].clone(), hc_ops[2].clone(), hc_ops[3].clone(),
            Operand::bytes("pm.q", &w_q, 8, (q_heads * 512) as u64, h as u64),
            Operand::bytes("pm.k", &w_k, 8, (kv_heads * 256) as u64, h as u64),
            Operand::bytes("pm.v", &w_v, 8, (kv_heads * 256) as u64, h as u64),
            Operand::bytes("pm.iq", &w_iq, 8, 512, h as u64),
            Operand::bytes("pm.ik", &w_ik, 8, 128, h as u64),
            Operand::bytes("pm.o", &w_o, 8, h as u64, (q_heads * 256) as u64),
            Operand::bytes("pm.qnorm", &norm256, 0, 1, 256),
            Operand::bytes("pm.knorm", &norm256, 0, 1, 256),
            Operand::bytes("pm.iqnorm", &norm128, 0, 1, 128),
            Operand::bytes("pm.iknorm", &norm128, 0, 1, 128),
            hc_ops[0].clone(), hc_ops[1].clone(), hc_ops[2].clone(), hc_ops[3].clone(),
        ];

        let make_backend = |half_gemm: bool| -> Backend {
            let mut b = Backend::new(0, 6 << 30).unwrap();
            b.set_shape(shape).unwrap();
            b.wide_q8_decode().unwrap();
            b.configure_gemm(2, half_gemm).unwrap();
            b.reserve_model_state_ex(context, &[0, 1, 2, 3], prefill_cap, false, true).unwrap();
            b.ensure_ple_slot0_buffers("blk.1.").unwrap();
            for l in 0..4 {
                b.register_resident_moe(&format!("blk.{l}."), &moe_ops, experts as u64, 0, experts as u64, true, false).unwrap();
            }
            b.experts_finalize().unwrap();
            b.create_paged_kv(context, &[3], total_pages, total_slots as u32).unwrap();
            for l in 0..3 {
                b.register_decoder_layer(l, &linear_ops, context).unwrap();
            }
            b.register_decoder_layer(3, &qsa_ops, context).unwrap();
            b.verify_reserve().unwrap();
            b.configure_paged_vram_slots(total_slots).unwrap();
            for slot in 0..total_slots {
                let table: Vec<i32> = (0..pages_per_slot)
                    .map(|p| (slot * pages_per_slot + (p * 5 + 1) % pages_per_slot) as i32)
                    .collect();
                b.paged_kv_set_table(slot, 0, &table).unwrap();
            }
            b
        };

        let make_emb = |slot: usize, count: usize, salt: usize| -> Vec<f32> {
            (0..count * h)
                .map(|i| {
                    let pos = i / h;
                    let col = i % h;
                    (((pos.wrapping_mul(73) ^ col.wrapping_mul(23) ^ slot.wrapping_mul(41) ^ salt) % 29) as f32 - 14.0) * 0.015
                })
                .collect()
        };

        let chunks: [([usize; 4], usize); 2] = [([17, 29, 43, 61], 1), ([13, 19, 23, 31], 2)];
        for &(half_gemm, max_rel_rms) in &[(false, 1e-4_f64), (true, 2e-3_f64)] {
            let mut gpu_multi = make_backend(half_gemm);
            let mut gpu_single = make_backend(half_gemm);
            let mut positions = [0usize; 4];

            for &(lens, salt_base) in &chunks {
                let mut all_emb = Vec::new();
                let mut all_ple = Vec::new();
                let mut slots = Vec::new();
                let mut single_l0 = Vec::new();
                let mut single_l1 = Vec::new();
                let mut single_l2 = Vec::new();
                let mut single_finals = Vec::new();
                let mut row_off = 0usize;

                for (slot, &len) in lens.iter().enumerate() {
                    let pos = positions[slot];
                    let emb = make_emb(slot, len, salt_base);
                    let ple = make_emb(slot, len, salt_base + 99);
                    all_emb.extend_from_slice(&emb);
                    all_ple.extend_from_slice(&ple);
                    slots.push(PrefillSlot {
                        slot: slot as u32,
                        row_off: row_off as u32,
                        rows: len as u32,
                        position: pos as u32,
                        tap_off: 0,
                        tap_rows: 0,
                        want_output: 1,
                        reserved: 0,
                    });
                    row_off += len;

                    gpu_single.select_vram_slot(slot).unwrap();
                    gpu_single.prefill_embed(0, &emb).unwrap();
                    single_l0.extend_from_slice(&gpu_single.prefill_layers(0, 1, None, pos as u64, len as u64, 1).unwrap());
                    gpu_single.prefill_ple("blk.1.", &ple, &ple_ops, 1).unwrap();
                    single_l1.extend_from_slice(&gpu_single.prefill_layers(1, 2, None, pos as u64, len as u64, 1).unwrap());
                    single_l2.extend_from_slice(&gpu_single.prefill_layers(2, 3, None, pos as u64, len as u64, 1).unwrap());
                    single_finals.extend_from_slice(&gpu_single.prefill_layers(3, 4, None, pos as u64, len as u64, 1).unwrap());
                }

                gpu_multi.prefill_embed(0, &all_emb).unwrap();
                let multi_l0 = gpu_multi.prefill_layers_multi(0, 1, &slots, None, lens.len() as u64).unwrap();
                gpu_multi.prefill_ple_multi("blk.1.", &slots, &all_ple, &ple_ops, 1).unwrap();
                let multi_l1 = gpu_multi.prefill_layers_multi(1, 2, &slots, None, lens.len() as u64).unwrap();
                let multi_l2 = gpu_multi.prefill_layers_multi(2, 3, &slots, None, lens.len() as u64).unwrap();
                let multi_finals = gpu_multi.prefill_layers_multi(3, 4, &slots, None, lens.len() as u64).unwrap();

                for (stage, (m_out, s_out)) in [
                    ("L0", (&multi_l0, &single_l0)),
                    ("PLE+L1", (&multi_l1, &single_l1)),
                    ("L2", (&multi_l2, &single_l2)),
                    ("L3(QSA)", (&multi_finals, &single_finals)),
                ] {
                    for slot in 0..lens.len() {
                        let lo = slot * s;
                        let hi = lo + s;
                        let mut sq_err = 0.0f64;
                        let mut sq_ref = 0.0f64;
                        for (&a, &b) in m_out[lo..hi].iter().zip(&s_out[lo..hi]) {
                            assert!(a.is_finite() && b.is_finite());
                            let d = (a - b) as f64;
                            sq_err += d * d;
                            sq_ref += (b as f64) * (b as f64);
                        }
                        let rel_rms = (sq_err / sq_ref.max(1e-12)).sqrt();
                        let rms_ref = (sq_ref / s as f64).sqrt();
                        eprintln!(
                            "[prefill_span_multi] half={half_gemm} chunk={salt_base} {stage:7} slot={slot} pos={} len={} rms_ref={rms_ref:.3e} rel_rms={rel_rms:.6e}",
                            positions[slot], lens[slot]
                        );
                        assert!(
                            rel_rms < max_rel_rms,
                            "prefill_span_multi parity drift (half_gemm={half_gemm}, chunk={salt_base}, stage={stage}, slot={slot}): rel_rms={rel_rms:.6e} >= {max_rel_rms:.6e}"
                        );
                    }
                }
                for slot in 0..4 {
                    positions[slot] += lens[slot];
                }
            }
            assert_eq!(gpu_multi.paged_kv_oob_check().unwrap(), 0);
        }
    }

    #[test]
    fn qwen4_prefill_span_multi_matches_single_slot() {
        prefill_span_multi_matches_single_slot_for(crate::shape::QWEN4);
    }

    #[test]
    fn qwen38_prefill_span_multi_matches_single_slot() {
        prefill_span_multi_matches_single_slot_for(crate::shape::QWEN38);
    }

    #[cfg(feature = "hip")]
    fn tp2_prefill_127_128_imbalanced_no_deadlock_for(shape: crate::shape::Shape) {
        use super::wave4_gpu_tests::random_blocks;
        if straydog_gpu::device_count().unwrap_or(0) < 2 {
            eprintln!("SKIPPED: tp2_prefill_127_128_imbalanced_no_deadlock ({}) requires >= 2 GPUs", shape.model);
            return;
        }
        let mut group = crate::group::Group::new(&[0, 1], &[8 << 30, 8 << 30], crate::group::SplitMode::Experts, shape).unwrap();
        // `configure_gemm(2, true)` MUST precede `enable_parts()` so `sd_hybrid_supported` sees `half_gemm == true`.
        group.configure_gemm(2, true).unwrap();
        assert!(group.enable_parts().unwrap(), "TP=2 enable_parts() must succeed on 2 HIP GPUs ({})", shape.model);
        group.set_experts_both(true);
        assert!(group.experts_both(), "TP=2 experts_both must stay active to exercise plan.moe_rows ({})", shape.model);

        let h = shape.hidden;
        let s = 4 * h;
        let r = shape.hc_rank;
        let q_heads = shape.heads / 2;
        let kv_heads = 1usize;
        let delta_ch = shape.delta_channels() / 2;
        let delta_vh = shape.delta_value_heads / 2;
        let w = shape.expert_width;
        let context = 4096u64;
        let pages_per_slot = (context as usize) / 256;
        let total_slots = 2usize;
        let total_pages = (total_slots * pages_per_slot) as u32;
        let prefill_cap = 256u64;
        let experts = 16usize;

        let scaled_q8 = |seed: &mut u64, values: usize| -> Vec<u8> {
            let mut buf = random_blocks(seed, 8, values);
            for blk in buf.chunks_exact_mut(34) {
                blk[0] = 0x00;
                blk[1] = 0x1c;
            }
            buf
        };

        let mut seed = 0x51a7_2026_1231_0001u64 ^ (h as u64);
        let bank_gate = scaled_q8(&mut seed, experts * w * h);
        let bank_up = scaled_q8(&mut seed, experts * w * h);
        let bank_down = scaled_q8(&mut seed, experts * h * w);
        let sh_gate = scaled_q8(&mut seed, w * h);
        let sh_up = scaled_q8(&mut seed, w * h);
        let sh_down = scaled_q8(&mut seed, h * w);
        let router_f32: Vec<f32> = (0..experts * h)
            .map(|i| {
                let e = i / h;
                let col = i % h;
                (((col * 29 + e * 7 + 3) % 17) as f32 - 8.0) * 0.0078125 + (e as f32 - 7.5) * 0.0625
            })
            .collect();
        let router_bf16 = super::narrow_bf16(bytemuck_bytes(&router_f32), "tp2.router").unwrap();
        let mix_f32 = vec![0.25f32; h];
        let mix_bf16 = super::narrow_bf16(bytemuck_bytes(&mix_f32), "tp2.mix").unwrap();

        let ones_s = bytemuck_bytes(&vec![1.0f32; s]).to_vec();
        let hc_down_q = scaled_q8(&mut seed, r * s);
        let hc_up_q = scaled_q8(&mut seed, s * r);
        let hc_bias = bytemuck_bytes(&vec![0.25f32; 4 * s]).to_vec();

        let gd_qkv = scaled_q8(&mut seed, delta_ch * h);
        let gd_gate = scaled_q8(&mut seed, delta_vh * 128 * h);
        let gd_beta_f32: Vec<f32> = (0..delta_vh * h).map(|i| (((i * 13 + 7) % 19) as f32 - 9.0) * 0.0078125).collect();
        let gd_beta = super::narrow_bf16(bytemuck_bytes(&gd_beta_f32), "tp2.beta").unwrap();
        let gd_alpha_f32: Vec<f32> = (0..delta_vh * h).map(|i| (((i * 17 + 5) % 23) as f32 - 11.0) * 0.0078125).collect();
        let gd_alpha = super::narrow_bf16(bytemuck_bytes(&gd_alpha_f32), "tp2.alpha").unwrap();
        let gd_out = scaled_q8(&mut seed, h * delta_vh * 128);
        let gd_conv_f32: Vec<f32> = (0..delta_ch * 4).map(|i| (((i * 11 + 1) % 15) as f32 - 7.0) * 0.01).collect();
        let gd_conv = bytemuck_bytes(&gd_conv_f32).to_vec();
        let gd_a = bytemuck_bytes(&vec![-4.0f32; delta_vh]).to_vec();
        let gd_dt = bytemuck_bytes(&vec![0.5f32; delta_vh]).to_vec();
        let gd_norm = bytemuck_bytes(&vec![1.0f32; 128]).to_vec();

        let w_q = scaled_q8(&mut seed, q_heads * 512 * h);
        let w_k = scaled_q8(&mut seed, kv_heads * 256 * h);
        let w_v = scaled_q8(&mut seed, kv_heads * 256 * h);
        let w_iq = scaled_q8(&mut seed, 512 * h);
        let w_ik = scaled_q8(&mut seed, 128 * h);
        let w_o = scaled_q8(&mut seed, h * q_heads * 256);
        let norm256 = bytemuck_bytes(&vec![1.0f32; 256]).to_vec();
        let norm128 = bytemuck_bytes(&vec![1.0f32; 128]).to_vec();

        let moe_ops = [
            Operand::bytes("tp2.gate", &bank_gate, 8, (experts * w) as u64, h as u64),
            Operand::bytes("tp2.up", &bank_up, 8, (experts * w) as u64, h as u64),
            Operand::bytes("tp2.down", &bank_down, 8, (experts * h) as u64, w as u64),
            Operand::bytes("tp2.sh_gate", &sh_gate, 8, w as u64, h as u64),
            Operand::bytes("tp2.sh_up", &sh_up, 8, w as u64, h as u64),
            Operand::bytes("tp2.sh_down", &sh_down, 8, h as u64, w as u64),
            Operand::bytes("tp2.router", &router_bf16, 30, experts as u64, h as u64),
            Operand::bytes("tp2.mix", &mix_bf16, 30, 1, h as u64),
        ];
        let hc_ops = [
            Operand::bytes("tp2.hc_norm", &ones_s, 0, 1, s as u64),
            Operand::bytes("tp2.hc_down", &hc_down_q, 8, r as u64, s as u64),
            Operand::bytes("tp2.hc_up", &hc_up_q, 8, s as u64, r as u64),
            Operand::bytes("tp2.hc_bias", &hc_bias, 0, 4, s as u64),
        ];
        let linear_ops = [
            hc_ops[0].clone(), hc_ops[1].clone(), hc_ops[2].clone(), hc_ops[3].clone(),
            Operand::bytes("tp2.qkv", &gd_qkv, 8, delta_ch as u64, h as u64),
            Operand::bytes("tp2.z", &gd_gate, 8, (delta_vh * 128) as u64, h as u64),
            Operand::bytes("tp2.beta", &gd_beta, 30, delta_vh as u64, h as u64),
            Operand::bytes("tp2.alpha", &gd_alpha, 30, delta_vh as u64, h as u64),
            Operand::bytes("tp2.out", &gd_out, 8, h as u64, (delta_vh * 128) as u64),
            Operand::bytes("tp2.conv", &gd_conv, 0, delta_ch as u64, 4),
            Operand::bytes("tp2.dt", &gd_dt, 0, 1, delta_vh as u64),
            Operand::bytes("tp2.a", &gd_a, 0, 1, delta_vh as u64),
            Operand::bytes("tp2.gnorm", &gd_norm, 0, 1, 128),
            hc_ops[0].clone(), hc_ops[1].clone(), hc_ops[2].clone(), hc_ops[3].clone(),
        ];
        let qsa_ops = [
            hc_ops[0].clone(), hc_ops[1].clone(), hc_ops[2].clone(), hc_ops[3].clone(),
            Operand::bytes("tp2.q", &w_q, 8, (q_heads * 512) as u64, h as u64),
            Operand::bytes("tp2.k", &w_k, 8, (kv_heads * 256) as u64, h as u64),
            Operand::bytes("tp2.v", &w_v, 8, (kv_heads * 256) as u64, h as u64),
            Operand::bytes("tp2.iq", &w_iq, 8, 512, h as u64),
            Operand::bytes("tp2.ik", &w_ik, 8, 128, h as u64),
            Operand::bytes("tp2.o", &w_o, 8, h as u64, (q_heads * 256) as u64),
            Operand::bytes("tp2.qnorm", &norm256, 0, 1, 256),
            Operand::bytes("tp2.knorm", &norm256, 0, 1, 256),
            Operand::bytes("tp2.iqnorm", &norm128, 0, 1, 128),
            Operand::bytes("tp2.iknorm", &norm128, 0, 1, 128),
            hc_ops[0].clone(), hc_ops[1].clone(), hc_ops[2].clone(), hc_ops[3].clone(),
        ];

        group.reserve_model_state_ex(context, prefill_cap, false, false, true).unwrap();
        for l in 0..4 {
            group.register_resident_moe(&format!("blk.{l}."), &moe_ops, experts as u64).unwrap();
        }
        group.experts_finalize().unwrap();
        group.create_paged_kv(context, false, total_pages, total_slots as u32).unwrap();
        for part in 0..2 {
            for l in 0..3 {
                group.register_decoder_part(l, part, &linear_ops, context).unwrap();
            }
            group.register_decoder_part(3, part, &qsa_ops, context).unwrap();
        }
        group.verify_reserve().unwrap();
        group.configure_paged_vram_slots(total_slots).unwrap();
        for slot in 0..total_slots {
            let table: Vec<i32> = (0..pages_per_slot)
                .map(|p| (slot * pages_per_slot + p) as i32)
                .collect();
            for backend in &mut group.backends {
                backend.paged_kv_set_table(slot, 0, &table).unwrap();
            }
        }

        let make_emb = |count: usize, salt: usize| -> Vec<f32> {
            (0..count * h)
                .map(|i| (((i.wrapping_mul(37) ^ salt.wrapping_mul(17)) % 29) as f32 - 14.0) * 0.015)
                .collect()
        };

        // 1) Single-slot TP=2 prefill across 127/128 and 254/255/256:
        //    GPU0/GPU1 split is `(steps+1)/2` vs `steps/2` (max 1-row GPU skew: 128 vs 127 at `steps=255` -> `least=127`,
        //    while `steps=256` hits 128 vs 128 -> `least=128` entering the `plan.moe_rows` fast path).
        for len in [127usize, 128, 254, 255, 256] {
            group.select_vram_slot(0).unwrap();
            let emb = make_emb(len, len);
            group.prefill_embed(0, &emb).unwrap();
            let out = group.prefill_layers(0, 4, None, 0, len as u64, 1).unwrap();
            assert_eq!(out.len(), s);
            assert!(out.iter().all(|v| v.is_finite()), "TP=2 single prefill ({}) len={len} produced non-finite output", shape.model);
        }

        // 2) Multi-slot TP=2 prefill (`prefill_layer_part_multi`) covering both the 254/255/256 total-row
        //    boundary (GPU split 127/127, 128/127, 128/128) and strongly skewed per-slot lengths `(200, 55)` / `(55, 200)`.
        for (len_a, len_b) in [(127usize, 127usize), (128, 127), (127, 128), (128, 128), (200, 55), (55, 200)] {
            let total = len_a + len_b;
            let emb = make_emb(total, len_a * 13 + len_b);
            let slots = [
                PrefillSlot { slot: 0, row_off: 0, rows: len_a as u32, position: 0, tap_off: 0, tap_rows: 0, want_output: 1, reserved: 0 },
                PrefillSlot { slot: 1, row_off: len_a as u32, rows: len_b as u32, position: 0, tap_off: 0, tap_rows: 0, want_output: 1, reserved: 0 },
            ];
            group.prefill_embed(0, &emb).unwrap();
            let out = group.prefill_layers_multi(0, 4, &slots, None, 2).unwrap();
            assert_eq!(out.len(), 2 * s);
            assert!(
                out.iter().all(|v| v.is_finite()),
                "TP=2 multi prefill ({}) ({len_a}+{len_b}) produced non-finite output",
                shape.model
            );
        }
        assert_eq!(group.paged_kv_oob_check().unwrap(), 0);
    }

    #[cfg(feature = "hip")]
    #[test]
    fn qwen4_tp2_prefill_127_128_imbalanced_no_deadlock() {
        tp2_prefill_127_128_imbalanced_no_deadlock_for(crate::shape::QWEN4);
    }

    #[cfg(feature = "hip")]
    #[test]
    fn qwen38_tp2_prefill_127_128_imbalanced_no_deadlock() {
        tp2_prefill_127_128_imbalanced_no_deadlock_for(crate::shape::QWEN38);
    }

    #[test]
    fn qwen38_e2_verify_8_16_32_64_rows_matches_single_slot_bit_for_bit() {
        use super::wave4_gpu_tests::random_blocks;
        let shape = crate::shape::QWEN38;
        let h = shape.hidden;
        let s = 4 * h;
        let r = shape.hc_rank;
        let q_heads = shape.heads;
        let kv_heads = 2usize;
        let w = shape.expert_width;
        let vocab = 2048usize;
        let context = 4096u64;
        let pages_per_slot = (context as usize) / 256;
        let total_slots = 8usize;
        let total_pages = (total_slots * pages_per_slot) as u32;
        let prefill_cap = 256u64;
        let experts = 16usize;

        let mut seed = 0x38e2_6400_cafe_babeu64;
        let bank_gate = random_blocks(&mut seed, 8, experts * w * h);
        let bank_up = random_blocks(&mut seed, 8, experts * w * h);
        let bank_down = random_blocks(&mut seed, 20, experts * h * w);
        let sh_gate = random_blocks(&mut seed, 8, w * h);
        let sh_up = random_blocks(&mut seed, 8, w * h);
        let sh_down = random_blocks(&mut seed, 8, h * w);
        let router_f32: Vec<f32> = (0..experts * h).map(|i| (((i * 29 + 3) % 17) as f32 - 8.0) * 0.03125).collect();
        let router_bf16 = super::narrow_bf16(bytemuck_bytes(&router_f32), "q38v.router").unwrap();
        let mix_f32 = vec![0.25f32; h];
        let mix_bf16 = super::narrow_bf16(bytemuck_bytes(&mix_f32), "q38v.mix").unwrap();

        let ones_s = bytemuck_bytes(&vec![1.0f32; s]).to_vec();
        let hc_down_q = random_blocks(&mut seed, 8, r * s);
        let hc_up_q = random_blocks(&mut seed, 8, s * r);
        let hc_bias = bytemuck_bytes(&vec![0.25f32; 4 * s]).to_vec();

        let gd_qkv = random_blocks(&mut seed, 8, shape.delta_channels() * h);
        let gd_gate = random_blocks(&mut seed, 8, shape.delta_value_heads * 128 * h);
        let gd_beta_f32: Vec<f32> = (0..shape.delta_value_heads * h).map(|i| (((i * 13 + 7) % 19) as f32 - 9.0) * 0.0078125).collect();
        let gd_beta = super::narrow_bf16(bytemuck_bytes(&gd_beta_f32), "q38v.beta").unwrap();
        let gd_alpha_f32: Vec<f32> = (0..shape.delta_value_heads * h).map(|i| (((i * 17 + 5) % 23) as f32 - 11.0) * 0.0078125).collect();
        let gd_alpha = super::narrow_bf16(bytemuck_bytes(&gd_alpha_f32), "q38v.alpha").unwrap();
        let gd_out = random_blocks(&mut seed, 8, h * shape.delta_value_heads * 128);
        let gd_conv_f32: Vec<f32> = (0..shape.delta_channels() * 4).map(|i| (((i * 11 + 1) % 15) as f32 - 7.0) * 0.01).collect();
        let gd_conv = bytemuck_bytes(&gd_conv_f32).to_vec();
        let gd_a = bytemuck_bytes(&vec![-4.0f32; shape.delta_value_heads]).to_vec();
        let gd_dt = bytemuck_bytes(&vec![0.5f32; shape.delta_value_heads]).to_vec();
        let gd_norm = bytemuck_bytes(&vec![1.0f32; 128]).to_vec();

        let w_q = random_blocks(&mut seed, 8, q_heads * 512 * h);
        let w_k = random_blocks(&mut seed, 8, kv_heads * 256 * h);
        let w_v = random_blocks(&mut seed, 8, kv_heads * 256 * h);
        let w_iq = random_blocks(&mut seed, 8, 512 * h);
        let w_ik = random_blocks(&mut seed, 8, 128 * h);
        let w_o = random_blocks(&mut seed, 8, h * q_heads * 256);
        let norm256 = bytemuck_bytes(&vec![1.0f32; 256]).to_vec();
        let norm128 = bytemuck_bytes(&vec![1.0f32; 128]).to_vec();
        let w_head = random_blocks(&mut seed, 8, vocab * h);

        let moe_ops = [
            Operand::bytes("q38v.gate", &bank_gate, 8, (experts * w) as u64, h as u64),
            Operand::bytes("q38v.up", &bank_up, 8, (experts * w) as u64, h as u64),
            Operand::bytes("q38v.down", &bank_down, 20, (experts * h) as u64, w as u64),
            Operand::bytes("q38v.sh_gate", &sh_gate, 8, w as u64, h as u64),
            Operand::bytes("q38v.sh_up", &sh_up, 8, w as u64, h as u64),
            Operand::bytes("q38v.sh_down", &sh_down, 8, h as u64, w as u64),
            Operand::bytes("q38v.router", &router_bf16, 30, experts as u64, h as u64),
            Operand::bytes("q38v.mix", &mix_bf16, 30, 1, h as u64),
        ];
        let hc_ops = [
            Operand::bytes("q38v.hc_norm", &ones_s, 0, 1, s as u64),
            Operand::bytes("q38v.hc_down", &hc_down_q, 8, r as u64, s as u64),
            Operand::bytes("q38v.hc_up", &hc_up_q, 8, s as u64, r as u64),
            Operand::bytes("q38v.hc_bias", &hc_bias, 0, 4, s as u64),
        ];
        let linear_ops = [
            hc_ops[0].clone(), hc_ops[1].clone(), hc_ops[2].clone(), hc_ops[3].clone(),
            Operand::bytes("q38v.qkv", &gd_qkv, 8, shape.delta_channels() as u64, h as u64),
            Operand::bytes("q38v.z", &gd_gate, 8, (shape.delta_value_heads * 128) as u64, h as u64),
            Operand::bytes("q38v.beta", &gd_beta, 30, shape.delta_value_heads as u64, h as u64),
            Operand::bytes("q38v.alpha", &gd_alpha, 30, shape.delta_value_heads as u64, h as u64),
            Operand::bytes("q38v.out", &gd_out, 8, h as u64, (shape.delta_value_heads * 128) as u64),
            Operand::bytes("q38v.conv", &gd_conv, 0, shape.delta_channels() as u64, 4),
            Operand::bytes("q38v.dt", &gd_dt, 0, 1, shape.delta_value_heads as u64),
            Operand::bytes("q38v.a", &gd_a, 0, 1, shape.delta_value_heads as u64),
            Operand::bytes("q38v.gnorm", &gd_norm, 0, 1, 128),
            hc_ops[0].clone(), hc_ops[1].clone(), hc_ops[2].clone(), hc_ops[3].clone(),
        ];
        let qsa_ops = [
            hc_ops[0].clone(), hc_ops[1].clone(), hc_ops[2].clone(), hc_ops[3].clone(),
            Operand::bytes("q38v.q", &w_q, 8, (q_heads * 512) as u64, h as u64),
            Operand::bytes("q38v.k", &w_k, 8, (kv_heads * 256) as u64, h as u64),
            Operand::bytes("q38v.v", &w_v, 8, (kv_heads * 256) as u64, h as u64),
            Operand::bytes("q38v.iq", &w_iq, 8, 512, h as u64),
            Operand::bytes("q38v.ik", &w_ik, 8, 128, h as u64),
            Operand::bytes("q38v.o", &w_o, 8, h as u64, (q_heads * 256) as u64),
            Operand::bytes("q38v.qnorm", &norm256, 0, 1, 256),
            Operand::bytes("q38v.knorm", &norm256, 0, 1, 256),
            Operand::bytes("q38v.iqnorm", &norm128, 0, 1, 128),
            Operand::bytes("q38v.iknorm", &norm128, 0, 1, 128),
            hc_ops[0].clone(), hc_ops[1].clone(), hc_ops[2].clone(), hc_ops[3].clone(),
        ];
        let head_ops = [
            hc_ops[0].clone(),
            hc_ops[1].clone(),
            hc_ops[2].clone(),
            Operand::bytes("q38v.head", &w_head, 8, vocab as u64, h as u64),
        ];

        let make_backend = || -> Backend {
            let mut b = Backend::new(0, 6 << 30).unwrap();
            b.set_shape(shape).unwrap();
            b.wide_q8_decode().unwrap();
            b.configure_gemm(2, true).unwrap();
            b.reserve_model_state_ex(context, &[0, 1, 2, 3], prefill_cap, false, true).unwrap();
            for l in 0..4 {
                b.register_resident_moe(&format!("blk.{l}."), &moe_ops, experts as u64, 0, experts as u64, true, false).unwrap();
            }
            b.experts_finalize().unwrap();
            b.create_paged_kv(context, &[3], total_pages, total_slots as u32).unwrap();
            for l in 0..3 {
                b.register_decoder_layer(l, &linear_ops, context).unwrap();
            }
            b.register_decoder_layer(3, &qsa_ops, context).unwrap();
            b.verify_reserve().unwrap();
            b.configure_paged_vram_slots(total_slots).unwrap();
            for slot in 0..total_slots {
                let table: Vec<i32> = (0..pages_per_slot)
                    .map(|p| (slot * pages_per_slot + p) as i32)
                    .collect();
                b.paged_kv_set_table(slot, 0, &table).unwrap();
            }
            b
        };

        let mut gpu_batch = make_backend();
        let mut gpu_single = make_backend();
        // Verify VRAM estimator parity (`paged_kv::shape_slot0_verify_reserve_bytes` vs `Backend::slot0_verify_reserve_bytes`).
        let est_full = crate::paged_kv::shape_slot0_verify_reserve_bytes(shape, false);
        let actual_3_delta = gpu_batch.slot0_verify_reserve_bytes(&[0, 1, 2, 3]);
        assert_eq!(actual_3_delta * (shape.delta_layers() as u64 / 3), est_full, "Qwen3.8 slot0 verify reserve mismatch");

        let make_rows = |slot: usize, start: usize, count: usize| -> Vec<f32> {
            (0..count * s)
                .map(|i| {
                    let pos = start + i / s;
                    let col = i % s;
                    (((pos.wrapping_mul(83) ^ col.wrapping_mul(17) ^ slot.wrapping_mul(47)) % 31) as f32 - 15.0) * 0.01
                })
                .collect()
        };

        let mut slot_pos = [12usize; 8];
        for slot in 0..total_slots {
            gpu_batch.select_vram_slot(slot).unwrap();
            gpu_single.select_vram_slot(slot).unwrap();
            let rows = make_rows(slot, 0, slot_pos[slot]);
            gpu_batch.prefill_layers(0, 4, Some(&rows), 0, slot_pos[slot] as u64, 1).unwrap();
            gpu_single.prefill_layers(0, 4, Some(&rows), 0, slot_pos[slot] as u64, 1).unwrap();
        }

        // Staged verification across 8 (8x1), 16 (8x2), 32 (8x4), and 64 (8x8) total rows.
        for rows_per_slot in [1usize, 2, 4, 8] {
            let mut batch_slots = Vec::with_capacity(total_slots);
            let mut batch_in = Vec::new();
            let mut single_out = Vec::new();
            let mut row_off = 0usize;
            for slot in 0..total_slots {
                let pos = slot_pos[slot];
                let rows = make_rows(slot, pos, rows_per_slot);
                let kept = (rows_per_slot.saturating_sub(slot % 2)).max(1);
                batch_slots.push(BatchSlot {
                    slot: slot as u32,
                    row_off: row_off as u32,
                    rows: rows_per_slot as u32,
                    position: pos as u32,
                    rope_delta: 0,
                });
                batch_in.extend_from_slice(&rows);
                row_off += rows_per_slot;

                gpu_single.select_vram_slot(slot).unwrap();
                let out = gpu_single.verify_span(0, 4, &rows, pos as u64).unwrap();
                gpu_single.verify_commit(0, 4, kept as u64).unwrap();
                single_out.extend_from_slice(&out);
            }
            gpu_batch.verify_batch_queue(0, 4, &batch_slots, Some(&batch_in)).unwrap();
            let (_head, batch_out) = gpu_batch
                .output_head_rows(&head_ops, Rows::Layer(3), row_off, false, 0, false, None, None, None)
                .unwrap();
            for (slot, bs) in batch_slots.iter().enumerate() {
                let kept = (rows_per_slot.saturating_sub(slot % 2)).max(1);
                gpu_batch.verify_batch_commit(0, 4, slot, bs.row_off as usize, rows_per_slot, kept).unwrap();
                slot_pos[slot] += kept;
            }
            assert_eq!(
                batch_out.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                single_out.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "Qwen3.8 E2 verify ({row_off} total rows = 8x{rows_per_slot}) must match single-slot verify_span bit-for-bit (0-ULP)"
            );
        }
        assert_eq!(gpu_batch.paged_kv_oob_check().unwrap(), 0);
    }

    #[cfg(feature = "hip")]
    fn qwen38_tp2_down_q8_parity_for_kind(down_kind: u32) {
        use super::wave4_gpu_tests::random_blocks;
        if straydog_gpu::device_count().unwrap_or(0) < 2 {
            eprintln!("SKIPPED: qwen38_tp2_down_q8_parity (kind={down_kind}) requires >= 2 GPUs");
            return;
        }
        let shape = crate::shape::QWEN38;
        let h = shape.hidden;
        let s = 4 * h;
        let r = shape.hc_rank;
        let q_heads = shape.heads / 2;
        let kv_heads = 1usize;
        let delta_ch = shape.delta_channels() / 2;
        let delta_vh = shape.delta_value_heads / 2;
        let w = shape.expert_width;
        let context = 4096u64;
        let pages_per_slot = (context as usize) / 256;
        let total_slots = 8usize;
        let total_pages = (total_slots * pages_per_slot) as u32;
        let prefill_cap = 256u64;
        let experts = 16usize;

        let mut seed = 0x38d8_2026_1231_9999u64 ^ (down_kind as u64);
        let bank_gate = random_blocks(&mut seed, 8, experts * w * h);
        let bank_up = random_blocks(&mut seed, 8, experts * w * h);
        // `down_kind` = 20 (IQ4_NL) or 42 (Q2_0) + Q8_0 (`kind = 8`) shared down exercises `down_q8`
        // on RDNA4 TP=2 across all E2 buckets `{8, 16, 24, 32, 48, 64}` for Qwen3.8 (`ffn = 640`).
        let bank_down = random_blocks(&mut seed, down_kind, experts * h * w);
        let sh_gate = random_blocks(&mut seed, 8, w * h);
        let sh_up = random_blocks(&mut seed, 8, w * h);
        let sh_down = random_blocks(&mut seed, 8, h * w);
        let router_f32: Vec<f32> = (0..experts * h).map(|i| (((i * 29 + 3) % 17) as f32 - 8.0) * 0.03125).collect();
        let router_bf16 = super::narrow_bf16(bytemuck_bytes(&router_f32), "q38tp2.router").unwrap();
        let mix_f32 = vec![0.25f32; h];
        let mix_bf16 = super::narrow_bf16(bytemuck_bytes(&mix_f32), "q38tp2.mix").unwrap();

        let ones_s = bytemuck_bytes(&vec![1.0f32; s]).to_vec();
        let hc_down_q = random_blocks(&mut seed, 8, r * s);
        let hc_up_q = random_blocks(&mut seed, 8, s * r);
        let hc_bias = bytemuck_bytes(&vec![0.25f32; 4 * s]).to_vec();

        let gd_qkv = random_blocks(&mut seed, 8, delta_ch * h);
        let gd_gate = random_blocks(&mut seed, 8, delta_vh * 128 * h);
        let gd_beta_f32: Vec<f32> = (0..delta_vh * h).map(|i| (((i * 13 + 7) % 19) as f32 - 9.0) * 0.0078125).collect();
        let gd_beta = super::narrow_bf16(bytemuck_bytes(&gd_beta_f32), "q38tp2.beta").unwrap();
        let gd_alpha_f32: Vec<f32> = (0..delta_vh * h).map(|i| (((i * 17 + 5) % 23) as f32 - 11.0) * 0.0078125).collect();
        let gd_alpha = super::narrow_bf16(bytemuck_bytes(&gd_alpha_f32), "q38tp2.alpha").unwrap();
        let gd_out = random_blocks(&mut seed, 8, h * delta_vh * 128);
        let gd_conv_f32: Vec<f32> = (0..delta_ch * 4).map(|i| (((i * 11 + 1) % 15) as f32 - 7.0) * 0.01).collect();
        let gd_conv = bytemuck_bytes(&gd_conv_f32).to_vec();
        let gd_a = bytemuck_bytes(&vec![-4.0f32; delta_vh]).to_vec();
        let gd_dt = bytemuck_bytes(&vec![0.5f32; delta_vh]).to_vec();
        let gd_norm = bytemuck_bytes(&vec![1.0f32; 128]).to_vec();

        let w_q = random_blocks(&mut seed, 8, q_heads * 512 * h);
        let w_k = random_blocks(&mut seed, 8, kv_heads * 256 * h);
        let w_v = random_blocks(&mut seed, 8, kv_heads * 256 * h);
        let w_iq = random_blocks(&mut seed, 8, 512 * h);
        let w_ik = random_blocks(&mut seed, 8, 128 * h);
        let w_o = random_blocks(&mut seed, 8, h * q_heads * 256);
        let norm256 = bytemuck_bytes(&vec![1.0f32; 256]).to_vec();
        let norm128 = bytemuck_bytes(&vec![1.0f32; 128]).to_vec();
        let vocab = 2048usize;
        let w_head = random_blocks(&mut seed, 8, vocab * h);

        let moe_ops = [
            Operand::bytes("q38tp2.gate", &bank_gate, 8, (experts * w) as u64, h as u64),
            Operand::bytes("q38tp2.up", &bank_up, 8, (experts * w) as u64, h as u64),
            Operand::bytes("q38tp2.down", &bank_down, down_kind, (experts * h) as u64, w as u64),
            Operand::bytes("q38tp2.sh_gate", &sh_gate, 8, w as u64, h as u64),
            Operand::bytes("q38tp2.sh_up", &sh_up, 8, w as u64, h as u64),
            Operand::bytes("q38tp2.sh_down", &sh_down, 8, h as u64, w as u64),
            Operand::bytes("q38tp2.router", &router_bf16, 30, experts as u64, h as u64),
            Operand::bytes("q38tp2.mix", &mix_bf16, 30, 1, h as u64),
        ];
        let hc_ops = [
            Operand::bytes("q38tp2.hc_norm", &ones_s, 0, 1, s as u64),
            Operand::bytes("q38tp2.hc_down", &hc_down_q, 8, r as u64, s as u64),
            Operand::bytes("q38tp2.hc_up", &hc_up_q, 8, s as u64, r as u64),
            Operand::bytes("q38tp2.hc_bias", &hc_bias, 0, 4, s as u64),
        ];
        let linear_ops = [
            hc_ops[0].clone(), hc_ops[1].clone(), hc_ops[2].clone(), hc_ops[3].clone(),
            Operand::bytes("q38tp2.qkv", &gd_qkv, 8, delta_ch as u64, h as u64),
            Operand::bytes("q38tp2.z", &gd_gate, 8, (delta_vh * 128) as u64, h as u64),
            Operand::bytes("q38tp2.beta", &gd_beta, 30, delta_vh as u64, h as u64),
            Operand::bytes("q38tp2.alpha", &gd_alpha, 30, delta_vh as u64, h as u64),
            Operand::bytes("q38tp2.out", &gd_out, 8, h as u64, (delta_vh * 128) as u64),
            Operand::bytes("q38tp2.conv", &gd_conv, 0, delta_ch as u64, 4),
            Operand::bytes("q38tp2.dt", &gd_dt, 0, 1, delta_vh as u64),
            Operand::bytes("q38tp2.a", &gd_a, 0, 1, delta_vh as u64),
            Operand::bytes("q38tp2.gnorm", &gd_norm, 0, 1, 128),
            hc_ops[0].clone(), hc_ops[1].clone(), hc_ops[2].clone(), hc_ops[3].clone(),
        ];
        let qsa_ops = [
            hc_ops[0].clone(), hc_ops[1].clone(), hc_ops[2].clone(), hc_ops[3].clone(),
            Operand::bytes("q38tp2.q", &w_q, 8, (q_heads * 512) as u64, h as u64),
            Operand::bytes("q38tp2.k", &w_k, 8, (kv_heads * 256) as u64, h as u64),
            Operand::bytes("q38tp2.v", &w_v, 8, (kv_heads * 256) as u64, h as u64),
            Operand::bytes("q38tp2.iq", &w_iq, 8, 512, h as u64),
            Operand::bytes("q38tp2.ik", &w_ik, 8, 128, h as u64),
            Operand::bytes("q38tp2.o", &w_o, 8, h as u64, (q_heads * 256) as u64),
            Operand::bytes("q38tp2.qnorm", &norm256, 0, 1, 256),
            Operand::bytes("q38tp2.knorm", &norm256, 0, 1, 256),
            Operand::bytes("q38tp2.iqnorm", &norm128, 0, 1, 128),
            Operand::bytes("q38tp2.iknorm", &norm128, 0, 1, 128),
            hc_ops[0].clone(), hc_ops[1].clone(), hc_ops[2].clone(), hc_ops[3].clone(),
        ];
        let head_ops = [
            hc_ops[0].clone(),
            hc_ops[1].clone(),
            hc_ops[2].clone(),
            Operand::bytes("q38tp2.head", &w_head, 8, vocab as u64, h as u64),
        ];

        let make_group = || -> crate::group::Group {
            let mut g = crate::group::Group::new(&[0, 1], &[10 << 30, 10 << 30], crate::group::SplitMode::Experts, shape).unwrap();
            for b in &mut g.backends {
                b.wide_q8_decode().unwrap();
            }
            g.configure_gemm(2, true).unwrap();
            assert!(g.enable_parts().unwrap(), "TP=2 enable_parts() must succeed on 2 HIP GPUs");
            g.reserve_model_state_ex(context, prefill_cap, false, false, true).unwrap();
            for l in 0..4 {
                g.register_resident_moe(&format!("blk.{l}."), &moe_ops, experts as u64).unwrap();
            }
            g.experts_finalize().unwrap();
            g.create_paged_kv(context, false, total_pages, total_slots as u32).unwrap();
            for part in 0..2 {
                for l in 0..3 {
                    g.register_decoder_part(l, part, &linear_ops, context).unwrap();
                }
                g.register_decoder_part(3, part, &qsa_ops, context).unwrap();
            }
            g.verify_reserve().unwrap();
            g.configure_paged_vram_slots(total_slots).unwrap();
            for slot in 0..total_slots {
                let table: Vec<i32> = (0..pages_per_slot)
                    .map(|p| (slot * pages_per_slot + p) as i32)
                    .collect();
                for b in &mut g.backends {
                    b.paged_kv_set_table(slot, 0, &table).unwrap();
                }
            }
            g
        };

        let make_rows = |slot: usize, start: usize, count: usize| -> Vec<f32> {
            (0..count * s)
                .map(|i| {
                    let pos = start + i / s;
                    let col = i % s;
                    (((pos.wrapping_mul(71) ^ col.wrapping_mul(29) ^ slot.wrapping_mul(31)) % 31) as f32 - 15.0) * 0.01
                })
                .collect()
        };

        // Covers all 6 E2 buckets `{8, 16, 24, 32, 48, 64}` including uneven per-slot row distributions.
        let rounds: [[usize; 8]; 6] = [
            [1, 1, 1, 1, 1, 1, 1, 1], // 8
            [2, 2, 2, 2, 2, 2, 2, 2], // 16
            [4, 3, 3, 3, 3, 3, 3, 2], // 24 (uneven)
            [4, 4, 4, 4, 4, 4, 4, 4], // 32
            [8, 7, 6, 6, 6, 5, 5, 5], // 48 (uneven)
            [8, 8, 8, 8, 8, 8, 8, 8], // 64
        ];

        // Run single-slot reference first, then drop `g_single` before allocating `g_batch` to stay well within VRAM.
        let mut ref_rounds: Vec<Vec<u32>> = Vec::new();
        {
            let mut g_single = make_group();
            let mut slot_pos = [12usize; 8];
            for slot in 0..total_slots {
                g_single.select_vram_slot(slot).unwrap();
                let rows = make_rows(slot, 0, slot_pos[slot]);
                g_single.prefill_layers(0, 4, Some(&rows), 0, slot_pos[slot] as u64, 1).unwrap();
            }
            for &per_slot in &rounds {
                let mut single_out = Vec::new();
                for slot in 0..total_slots {
                    let rows_per_slot = per_slot[slot];
                    let pos = slot_pos[slot];
                    let rows = make_rows(slot, pos, rows_per_slot);
                    let kept = (rows_per_slot.saturating_sub(slot % 2)).max(1);
                    g_single.select_vram_slot(slot).unwrap();
                    let out = g_single.verify_span(0, 4, &rows, pos as u64).unwrap();
                    g_single.verify_commit(0, 4, kept as u64).unwrap();
                    single_out.extend(out.iter().map(|v| v.to_bits()));
                    slot_pos[slot] += kept;
                }
                ref_rounds.push(single_out);
            }
        }

        let mut g_batch = make_group();
        let mut slot_pos = [12usize; 8];
        for slot in 0..total_slots {
            g_batch.select_vram_slot(slot).unwrap();
            let rows = make_rows(slot, 0, slot_pos[slot]);
            g_batch.prefill_layers(0, 4, Some(&rows), 0, slot_pos[slot] as u64, 1).unwrap();
        }
        for (round_idx, &per_slot) in rounds.iter().enumerate() {
            let mut batch_slots = Vec::with_capacity(total_slots);
            let mut batch_in = Vec::new();
            let mut row_off = 0usize;
            for slot in 0..total_slots {
                let rows_per_slot = per_slot[slot];
                let pos = slot_pos[slot];
                let rows = make_rows(slot, pos, rows_per_slot);
                batch_slots.push(BatchSlot {
                    slot: slot as u32,
                    row_off: row_off as u32,
                    rows: rows_per_slot as u32,
                    position: pos as u32,
                    rope_delta: 0,
                });
                batch_in.extend_from_slice(&rows);
                row_off += rows_per_slot;
            }
            g_batch.verify_batch_queue(0, 4, &batch_slots, Some(&batch_in)).unwrap();
            let (_head, batch_out) = g_batch.backends[1]
                .output_head_rows(&head_ops, Rows::Layer(3), row_off, false, 0, false, None, None, None)
                .unwrap();
            for (slot, bs) in batch_slots.iter().enumerate() {
                let rows_per_slot = per_slot[slot];
                let kept = (rows_per_slot.saturating_sub(slot % 2)).max(1);
                g_batch.verify_batch_commit(0, 4, slot, bs.row_off as usize, rows_per_slot, kept).unwrap();
                slot_pos[slot] += kept;
            }
            assert_eq!(
                batch_out.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                ref_rounds[round_idx],
                "Qwen3.8 TP=2 down_q8 (kind={down_kind}) E2 verify ({row_off} total rows = {per_slot:?}) must match single-slot verify_span bit-for-bit (0-ULP)"
            );
        }
        assert_eq!(g_batch.paged_kv_oob_check().unwrap(), 0);
    }

    #[cfg(feature = "hip")]
    #[test]
    fn qwen38_tp2_down_q8_8_16_32_64_rows_parity() {
        qwen38_tp2_down_q8_parity_for_kind(20); // IQ4_NL
        qwen38_tp2_down_q8_parity_for_kind(42); // Q2_0
    }

    #[test]
    fn qwen38_hybrid_and_small_batch_qsa_verify_matches_resident_bit_for_bit() {
        use super::wave4_gpu_tests::random_blocks;
        let shape = crate::shape::QWEN38;
        let h = shape.hidden;
        let s = 4 * h;
        let r = shape.hc_rank;
        let q_heads = shape.heads;
        let kv_heads = 2usize;
        let w = shape.expert_width;
        let context = 4096u64;
        let experts = 16usize;

        let scaled_q8 = |seed: &mut u64, values: usize| -> Vec<u8> {
            let mut buf = random_blocks(seed, 8, values);
            for blk in buf.chunks_exact_mut(34) {
                blk[0] = 0x00;
                blk[1] = 0x1c;
            }
            buf
        };

        let mut seed = 0x38ab_2026_1231_0019u64;
        let bank_gate = scaled_q8(&mut seed, experts * w * h);
        let bank_up = scaled_q8(&mut seed, experts * w * h);
        let bank_down = scaled_q8(&mut seed, experts * h * w);
        let sh_gate = scaled_q8(&mut seed, w * h);
        let sh_up = scaled_q8(&mut seed, w * h);
        let sh_down = scaled_q8(&mut seed, h * w);
        let router_f32: Vec<f32> = (0..experts * h).map(|i| (((i * 29 + 3) % 17) as f32 - 8.0) * 0.03125).collect();
        let router_bf16 = super::narrow_bf16(bytemuck_bytes(&router_f32), "q38hyb.router").unwrap();
        let mix_f32 = vec![0.25f32; h];
        let mix_bf16 = super::narrow_bf16(bytemuck_bytes(&mix_f32), "q38hyb.mix").unwrap();

        let ones_s = bytemuck_bytes(&vec![1.0f32; s]).to_vec();
        let hc_down_q = scaled_q8(&mut seed, r * s);
        let hc_up_q = scaled_q8(&mut seed, s * r);
        let hc_bias = bytemuck_bytes(&vec![0.25f32; 4 * s]).to_vec();

        let w_q = scaled_q8(&mut seed, q_heads * 512 * h);
        let w_k = scaled_q8(&mut seed, kv_heads * 256 * h);
        let w_v = scaled_q8(&mut seed, kv_heads * 256 * h);
        let w_iq = scaled_q8(&mut seed, 512 * h);
        let w_ik = scaled_q8(&mut seed, 128 * h);
        let w_o = scaled_q8(&mut seed, h * q_heads * 256);
        let norm256 = bytemuck_bytes(&vec![1.0f32; 256]).to_vec();
        let norm128 = bytemuck_bytes(&vec![1.0f32; 128]).to_vec();

        let res_moe_ops = [
            Operand::bytes("q38hyb.gate", &bank_gate, 8, (experts * w) as u64, h as u64),
            Operand::bytes("q38hyb.up", &bank_up, 8, (experts * w) as u64, h as u64),
            Operand::bytes("q38hyb.down", &bank_down, 8, (experts * h) as u64, w as u64),
            Operand::bytes("q38hyb.sh_gate", &sh_gate, 8, w as u64, h as u64),
            Operand::bytes("q38hyb.sh_up", &sh_up, 8, w as u64, h as u64),
            Operand::bytes("q38hyb.sh_down", &sh_down, 8, h as u64, w as u64),
            Operand::bytes("q38hyb.router", &router_bf16, 30, experts as u64, h as u64),
            Operand::bytes("q38hyb.mix", &mix_bf16, 30, 1, h as u64),
        ];
        let hyb_moe_ops = [
            res_moe_ops[3].clone(),
            res_moe_ops[4].clone(),
            res_moe_ops[5].clone(),
            res_moe_ops[6].clone(),
            res_moe_ops[7].clone(),
        ];
        let hc_ops = [
            Operand::bytes("q38hyb.hc_norm", &ones_s, 0, 1, s as u64),
            Operand::bytes("q38hyb.hc_down", &hc_down_q, 8, r as u64, s as u64),
            Operand::bytes("q38hyb.hc_up", &hc_up_q, 8, s as u64, r as u64),
            Operand::bytes("q38hyb.hc_bias", &hc_bias, 0, 4, s as u64),
        ];
        let qsa_ops = [
            hc_ops[0].clone(), hc_ops[1].clone(), hc_ops[2].clone(), hc_ops[3].clone(),
            Operand::bytes("q38hyb.q", &w_q, 8, (q_heads * 512) as u64, h as u64),
            Operand::bytes("q38hyb.k", &w_k, 8, (kv_heads * 256) as u64, h as u64),
            Operand::bytes("q38hyb.v", &w_v, 8, (kv_heads * 256) as u64, h as u64),
            Operand::bytes("q38hyb.iq", &w_iq, 8, 512, h as u64),
            Operand::bytes("q38hyb.ik", &w_ik, 8, 128, h as u64),
            Operand::bytes("q38hyb.o", &w_o, 8, h as u64, (q_heads * 256) as u64),
            Operand::bytes("q38hyb.qnorm", &norm256, 0, 1, 256),
            Operand::bytes("q38hyb.knorm", &norm256, 0, 1, 256),
            Operand::bytes("q38hyb.iqnorm", &norm128, 0, 1, 128),
            Operand::bytes("q38hyb.iknorm", &norm128, 0, 1, 128),
            hc_ops[0].clone(), hc_ops[1].clone(), hc_ops[2].clone(), hc_ops[3].clone(),
        ];

        let make_rows = |start: usize, count: usize| -> Vec<f32> {
            (0..count * s)
                .map(|i| {
                    let pos = start + i / s;
                    let col = i % s;
                    (((pos.wrapping_mul(67) ^ col.wrapping_mul(23)) % 29) as f32 - 14.0) * 0.015
                })
                .collect()
        };

        let prefix_len = 19usize;
        let prefix_rows = make_rows(0, prefix_len);
        let step1_rows = make_rows(prefix_len, 1);
        let step4_rows = make_rows(prefix_len + 1, 4);

        // Helper to build a single QSA layer (layer 3) in resident or hybrid mode with `prefill_cap`,
        // populate KV at 0..19, then verify steps=1 at pos=19 and steps=4 at pos=20.
        let run_qsa_mode = |prefill_cap: u64, hybrid: bool| -> (Vec<f32>, Vec<f32>) {
            let cpu = hybrid.then(|| crate::gpu::CpuExperts::new(4).unwrap());
            let mut b = Backend::new(0, 6 << 30).unwrap();
            b.set_shape(shape).unwrap();
            b.wide_q8_decode().unwrap();
            b.configure_gemm(2, true).unwrap();
            b.reserve_model_state_ex(context, &[3], prefill_cap, false, false).unwrap();
            if let Some(ref cpu_eng) = cpu {
                b.attach_cpu(cpu_eng).unwrap();
                b.register_hybrid_moe("blk.3.", &hyb_moe_ops, [&bank_gate, &bank_up, &bank_down], experts as u64, [8, 8, 8]).unwrap();
                b.create_expert_slots(2, 2 << 30).unwrap();
            } else {
                b.register_resident_moe("blk.3.", &res_moe_ops, experts as u64, 0, experts as u64, true, false).unwrap();
                b.experts_finalize().unwrap();
            }
            b.register_decoder_layer(3, &qsa_ops, context).unwrap();
            b.verify_reserve().unwrap();
            // Feed non-zero KV prefix [0..19) via verify_span in chunks of <= prefill_cap.
            let mut pos = 0usize;
            while pos < prefix_len {
                let take = (prefix_len - pos).min(prefill_cap as usize).min(4);
                let chunk = &prefix_rows[pos * s..(pos + take) * s];
                let _ = b.verify_span(3, 4, chunk, pos as u64).unwrap();
                b.verify_commit(3, 4, take as u64).unwrap();
                pos += take;
            }
            let out1 = b.verify_span(3, 4, &step1_rows, prefix_len as u64).unwrap();
            b.verify_commit(3, 4, 1).unwrap();
            let out4 = b.verify_span(3, 4, &step4_rows, (prefix_len + 1) as u64).unwrap();
            b.verify_commit(3, 4, 4).unwrap();
            (out1, out4)
        };

        let (ref1, ref4) = run_qsa_mode(256, false);
        // 1) Full-resident `--batch-size 4` (1..=6 compact layout) MUST match 256-row full layout bit-for-bit.
        let (small1, small4) = run_qsa_mode(4, false);
        assert_eq!(
            small1.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            ref1.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "Qwen3.8 compact layout (batch=4) steps=1 at pos=19 must match batch=256 bit-for-bit"
        );
        assert_eq!(
            small4.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            ref4.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "Qwen3.8 compact layout (batch=4) steps=4 at pos=20 must match batch=256 bit-for-bit"
        );

        // 2) Hybrid QSA verify (`hybrid_verify_span`, batch=4) at non-zero pos=19/20 MUST match resident RoPE & outputs.
        let (hyb1, hyb4) = run_qsa_mode(4, true);
        for (label, got, expected) in [("steps=1@pos19", &hyb1, &ref1), ("steps=4@pos20", &hyb4, &ref4)] {
            let mut sq_err = 0.0f64;
            let mut sq_ref = 0.0f64;
            for (&a, &b) in got.iter().zip(expected.iter()) {
                assert!(a.is_finite() && b.is_finite());
                let d = (a - b) as f64;
                sq_err += d * d;
                sq_ref += (b as f64) * (b as f64);
            }
            let rel_rms = (sq_err / sq_ref.max(1e-12)).sqrt();
            assert!(
                rel_rms < 1e-4,
                "Qwen3.8 hybrid QSA verify ({label}) diverged from resident (RoPE mismatch?): rel_rms={rel_rms:.6e}"
            );
        }
    }

    #[cfg(feature = "hip")]
    #[test]
    fn phase1_kquant_and_iq4_moe_gemm_parity_and_extreme_scale_non_nan() {
        crate::gpu::load_iq_tables().unwrap();
        let dev = straydog_gpu::Device::new(0, 2 << 30).unwrap();
        const HIDDEN: usize = 512;
        const FFN: usize = 256;
        const BANK: usize = 4;
        const TOP_K: usize = 2;
        const STEPS: usize = 16;

        let mut seed = 0x2027_0101_cafe_babe_u64;
        let next = |s: &mut u64| -> u64 {
            *s ^= *s << 13;
            *s ^= *s >> 7;
            *s ^= *s << 17;
            *s
        };

        let make_blocks = |s: &mut u64, kind: u32, rows: usize, cols: usize, extreme: bool| -> Vec<u8> {
            let (blk_elems, blk_bytes): (usize, usize) = match kind {
                12 => (256, 144),
                13 => (256, 176),
                14 => (256, 210),
                20 => (32, 18),
                23 => (256, 136),
                _ => unreachable!(),
            };
            let n_blocks = BANK * rows * (cols / blk_elems);
            let mut buf = vec![0u8; n_blocks * blk_bytes];
            for (bi, blk) in buf.chunks_exact_mut(blk_bytes).enumerate() {
                for (i, b) in blk.iter_mut().enumerate() {
                    *b = if kind == 20 || kind == 23 {
                        // Exercise all 16 nibble values systematically across bytes.
                        let lo = ((bi + i) & 15) as u8;
                        let hi = ((bi + i + 7) & 15) as u8;
                        lo | (hi << 4)
                    } else {
                        (next(s) >> 56) as u8
                    };
                }
                match kind {
                    12 | 13 => {
                        let d_bits: u16 = if extreme { 0x6c00 } else { 0x1c00 }; // 4096.0 or 0.00390625
                        let dm_bits: u16 = if extreme { 0x6c00 } else { 0x1800 };
                        blk[0..2].copy_from_slice(&d_bits.to_le_bytes());
                        blk[2..4].copy_from_slice(&dm_bits.to_le_bytes());
                        if extreme {
                            for s in &mut blk[4..16] {
                                *s = 0x3f;
                            }
                            if kind == 12 {
                                blk[16] = 0x00; // code = 0 exercises 0 * inf hazard
                            } else {
                                blk[16] = 0x00;
                                blk[48] = 0x00;
                            }
                        }
                    }
                    14 => {
                        let d_bits: u16 = if extreme { 0x5c00 } else { 0x1c00 }; // 256.0 -> ds64 = 256*127*64 > 65504
                        blk[208..210].copy_from_slice(&d_bits.to_le_bytes());
                        if extreme {
                            for s in &mut blk[192..208] {
                                *s = 127u8;
                            }
                            // Force q = 32 (lo = 0, hi = 2) to exercise inf * 0 = NaN hazard.
                            blk[0] = 0x00;
                            blk[128] = 0xaa;
                        }
                    }
                    20 => {
                        let d_bits: u16 = 0x1c00;
                        blk[0..2].copy_from_slice(&d_bits.to_le_bytes());
                    }
                    23 => {
                        let d_bits: u16 = 0x1c00;
                        blk[0..2].copy_from_slice(&d_bits.to_le_bytes());
                    }
                    _ => unreachable!(),
                }
            }
            buf
        };

        let input: Vec<f32> = (0..STEPS * HIDDEN)
            .map(|_| (((next(&mut seed) >> 40) as f32 / (1u64 << 24) as f32) - 0.5) * 0.5)
            .collect();
        let selected: Vec<i32> = (0..STEPS)
            .flat_map(|s| [(s % BANK) as i32, ((s + 1) % BANK) as i32])
            .collect();

        for (label, kinds, extreme) in [
            ("Q4_K/Q5_K", [12i32, 12, 13], false),
            ("Q5_K/Q6_K", [13i32, 13, 14], false),
            ("Q6_K/Q4_K", [14i32, 14, 12], false),
            ("Q4_K/Q5_K extreme", [12i32, 12, 13], true),
            ("Q5_K/Q6_K extreme", [13i32, 13, 14], true),
            ("Q6_K/Q4_K extreme", [14i32, 14, 12], true),
            ("IQ4_NL/IQ4_XS", [20i32, 20, 23], false),
        ] {
            let b_gate = make_blocks(&mut seed, kinds[0] as u32, FFN, HIDDEN, extreme);
            let b_up = make_blocks(&mut seed, kinds[1] as u32, FFN, HIDDEN, extreme);
            let b_down = make_blocks(&mut seed, kinds[2] as u32, HIDDEN, FFN, extreme);
            let a_gate = dev.upload(&b_gate).unwrap();
            let a_up = dev.upload(&b_up).unwrap();
            let a_down = dev.upload(&b_down).unwrap();
            let ptrs = [a_gate.pointer(), a_up.pointer(), a_down.pointer()];

            let mut out_gemm = vec![0f32; STEPS * TOP_K * HIDDEN];
            let mut timings = [0f64; 2];
            let rc = unsafe {
                straydog_gpu::ffi::sd_expert_rows(
                    dev.handle(),
                    ptrs.as_ptr(),
                    kinds.as_ptr(),
                    BANK as u64,
                    HIDDEN as u64,
                    FFN as u64,
                    STEPS as u64,
                    TOP_K as u64,
                    selected.as_ptr(),
                    1,
                    input.as_ptr(),
                    std::ptr::null(),
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    out_gemm.as_mut_ptr(),
                    timings.as_mut_ptr(),
                )
            };
            assert_eq!(rc, 0, "{label} path=1 failed: {}", straydog_gpu::last_error().0);
            let mut non_zero = 0usize;
            for (i, &v) in out_gemm.iter().enumerate() {
                assert!(v.is_finite(), "{label} path=1 produced non-finite value {v} at {i}");
                if v != 0.0 {
                    non_zero += 1;
                }
            }
            assert!(non_zero > 0, "{label} path=1 produced all-zero output");

            if !extreme {
                let mut out_ref = vec![0f32; STEPS * TOP_K * HIDDEN];
                let rc0 = unsafe {
                    straydog_gpu::ffi::sd_expert_rows(
                        dev.handle(),
                        ptrs.as_ptr(),
                        kinds.as_ptr(),
                        BANK as u64,
                        HIDDEN as u64,
                        FFN as u64,
                        STEPS as u64,
                        TOP_K as u64,
                        selected.as_ptr(),
                        0,
                        input.as_ptr(),
                        std::ptr::null(),
                        std::ptr::null_mut(),
                        std::ptr::null_mut(),
                        out_ref.as_mut_ptr(),
                        timings.as_mut_ptr(),
                    )
                };
                assert_eq!(rc0, 0, "{label} path=0 failed: {}", straydog_gpu::last_error().0);
                let (mut sq_err, mut sq_ref) = (0.0f64, 0.0f64);
                for (&a, &b) in out_gemm.iter().zip(&out_ref) {
                    assert!(b.is_finite());
                    sq_err += f64::from(a - b).powi(2);
                    sq_ref += f64::from(b).powi(2);
                }
                let rel_rms = (sq_err / sq_ref.max(1e-12)).sqrt();
                eprintln!("phase1 {label}: rel_rms={rel_rms:.4e}");
                assert!(rel_rms < 5e-3, "phase1 {label}: rel_rms={rel_rms:.4e} exceeded tolerance");
            }
        }
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn phase1_cuda_iq4_moe_prefill_matches_f32_reference() {
        // Exercises CUDA moe_gemm_cuda.hpp (moe_values16_of<20/23>) and moe_gemm_cuda_q8.hpp
        // (IQ4_NL / IQ4_XS branchless gemv_iq4() ^ 0x80808080u) on all 16 nibble values vs F32 prefill.
        crate::gpu::load_iq_tables().unwrap();
        let shape = crate::shape::QWEN4;
        let h = shape.hidden;
        let s = 4 * h;
        let r = shape.hc_rank;
        let w = shape.expert_width;
        let experts = 16usize;
        let steps = 16usize;

        let make_iq4 = |kind: u32, rows: usize, cols: usize| -> Vec<u8> {
            let (blk_elems, blk_bytes): (usize, usize) = if kind == 20 { (32, 18) } else { (256, 136) };
            let n_blocks = rows * (cols / blk_elems);
            let mut buf = vec![0u8; n_blocks * blk_bytes];
            for (bi, blk) in buf.chunks_exact_mut(blk_bytes).enumerate() {
                for (i, b) in blk.iter_mut().enumerate() {
                    let lo = ((bi + i) & 15) as u8;
                    let hi = ((bi + i + 7) & 15) as u8;
                    *b = lo | (hi << 4);
                }
                blk[0..2].copy_from_slice(&0x1c00u16.to_le_bytes()); // 0.00390625
            }
            buf
        };

        let make_q8 = |seed: &mut u64, values: usize| -> Vec<u8> {
            let mut buf = vec![0u8; (values / 32) * 34];
            for blk in buf.chunks_exact_mut(34) {
                blk[0..2].copy_from_slice(&0x1c00u16.to_le_bytes());
                for b in &mut blk[2..34] {
                    *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                    *b = (*seed >> 56) as u8;
                }
            }
            buf
        };

        let mut seed = 0x51a7_c0da_2027_0001u64;
        let sh_gu = make_q8(&mut seed, w * h);
        let sh_dn = make_q8(&mut seed, h * w);
        let router_f32: Vec<f32> = (0..experts * h).map(|i| (((i * 29 + 3) % 17) as f32 - 8.0) * 0.03125).collect();
        let router_bf16 = super::narrow_bf16(bytemuck_bytes(&router_f32), "p1iq4.router").unwrap();
        let mix_f32 = vec![0.25f32; h];
        let mix_bf16 = super::narrow_bf16(bytemuck_bytes(&mix_f32), "p1iq4.mix").unwrap();
        let ones_s = bytemuck_bytes(&vec![1.0f32; s]).to_vec();
        let hc_down_q = make_q8(&mut seed, r * s);
        let hc_up_q = make_q8(&mut seed, s * r);
        let hc_bias = bytemuck_bytes(&vec![0.25f32; 4 * s]).to_vec();
        let w_qkv = make_q8(&mut seed, shape.delta_channels() * h);
        let w_gate = make_q8(&mut seed, (shape.delta_value_heads * 128) * h);
        let w_beta = vec![0u8; shape.delta_value_heads * h * 2];
        let w_alpha = vec![0u8; shape.delta_value_heads * h * 2];
        let w_out = make_q8(&mut seed, h * (shape.delta_value_heads * 128));
        let conv_w = bytemuck_bytes(&vec![0.1f32; shape.delta_channels() * 4]).to_vec();
        let a_log = bytemuck_bytes(&vec![-1.0f32; shape.delta_value_heads]).to_vec();
        let dt_bias = bytemuck_bytes(&vec![0.0f32; shape.delta_value_heads]).to_vec();
        let d_norm = bytemuck_bytes(&vec![1.0f32; 128]).to_vec();
        let layer_ops = [
            Operand::bytes("p1iq4.hc_norm0", &ones_s, 0, 1, s as u64),
            Operand::bytes("p1iq4.hc_down0", &hc_down_q, 8, r as u64, s as u64),
            Operand::bytes("p1iq4.hc_up0", &hc_up_q, 8, s as u64, r as u64),
            Operand::bytes("p1iq4.hc_bias0", &hc_bias, 0, 4, s as u64),
            Operand::bytes("p1iq4.qkv", &w_qkv, 8, shape.delta_channels() as u64, h as u64),
            Operand::bytes("p1iq4.gate", &w_gate, 8, (shape.delta_value_heads * 128) as u64, h as u64),
            Operand::bytes("p1iq4.beta", &w_beta, 30, shape.delta_value_heads as u64, h as u64),
            Operand::bytes("p1iq4.alpha", &w_alpha, 30, shape.delta_value_heads as u64, h as u64),
            Operand::bytes("p1iq4.out", &w_out, 8, h as u64, (shape.delta_value_heads * 128) as u64),
            Operand::bytes("p1iq4.conv", &conv_w, 0, shape.delta_channels() as u64, 4),
            Operand::bytes("p1iq4.alog", &a_log, 0, 1, shape.delta_value_heads as u64),
            Operand::bytes("p1iq4.dtbias", &dt_bias, 0, 1, shape.delta_value_heads as u64),
            Operand::bytes("p1iq4.dnorm", &d_norm, 0, 1, 128),
            Operand::bytes("p1iq4.hc_norm1", &ones_s, 0, 1, s as u64),
            Operand::bytes("p1iq4.hc_down1", &hc_down_q, 8, r as u64, s as u64),
            Operand::bytes("p1iq4.hc_up1", &hc_up_q, 8, s as u64, r as u64),
            Operand::bytes("p1iq4.hc_bias1", &hc_bias, 0, 4, s as u64),
        ];

        let make_q4k = |seed: &mut u64, rows: usize, cols: usize| -> Vec<u8> {
            let n_blocks = rows * (cols / 256);
            let mut buf = vec![0u8; n_blocks * 144];
            for blk in buf.chunks_exact_mut(144) {
                for b in blk.iter_mut() {
                    *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                    *b = (*seed >> 56) as u8;
                }
                blk[0..2].copy_from_slice(&0x1c00u16.to_le_bytes());
                blk[2..4].copy_from_slice(&0x1800u16.to_le_bytes());
            }
            buf
        };

        let rows_in: Vec<f32> = (0..steps * s)
            .map(|i| (((i.wrapping_mul(37) ^ (i >> 3)) % 29) as f32 - 14.0) * 0.02)
            .collect();

        // Cover BOTH CUDA IQ4 paths:
        // - gate_kind=20/23 exercises moe_gemm_cuda.hpp (moe_values16_of<20/23>)
        // - gate_kind=12 + down_kind=20/23 exercises moe_gemm_cuda_q8.hpp (INT8 mma.sync IQ4_NL/IQ4_XS)
        for (label, gate_kind, down_kind) in [
            ("IQ4_NL/IQ4_XS (fp16)", 20u32, 23u32),
            ("IQ4_XS/IQ4_NL (fp16)", 23u32, 20u32),
            ("Q4_K/IQ4_NL (q8)", 12u32, 20u32),
            ("Q4_K/IQ4_XS (q8)", 12u32, 23u32),
        ] {
            let bank_gate = if gate_kind == 12 { make_q4k(&mut seed, experts * w, h) } else { make_iq4(gate_kind, experts * w, h) };
            let bank_up = if gate_kind == 12 { make_q4k(&mut seed, experts * w, h) } else { make_iq4(gate_kind, experts * w, h) };
            let bank_down = make_iq4(down_kind, experts * h, w);
            let moe_ops = [
                Operand::bytes("p1iq4.bg", &bank_gate, gate_kind, (experts * w) as u64, h as u64),
                Operand::bytes("p1iq4.bu", &bank_up, gate_kind, (experts * w) as u64, h as u64),
                Operand::bytes("p1iq4.bd", &bank_down, down_kind, (experts * h) as u64, w as u64),
                Operand::bytes("p1iq4.sg", &sh_gu, 8, w as u64, h as u64),
                Operand::bytes("p1iq4.su", &sh_gu, 8, w as u64, h as u64),
                Operand::bytes("p1iq4.sd", &sh_dn, 8, h as u64, w as u64),
                Operand::bytes("p1iq4.rt", &router_bf16, 30, experts as u64, h as u64),
                Operand::bytes("p1iq4.mx", &mix_bf16, 30, 1, h as u64),
            ];
            let run = |half_gemm: bool| -> Vec<f32> {
                let mut b = Backend::new(0, 512 << 20).unwrap();
                b.set_shape(shape).unwrap();
                b.configure_gemm(2, half_gemm).unwrap();
                b.reserve_model_state_ex(256, &[0], steps as u64, false, false).unwrap();
                b.register_resident_moe("blk.0.", &moe_ops, experts as u64, 0, experts as u64, true, false).unwrap();
                b.experts_finalize().unwrap();
                b.register_decoder_layer(0, &layer_ops, 256).unwrap();
                b.prefill_layers(0, 1, Some(&rows_in), 0, steps as u64, steps as u64).unwrap()
            };
            let got = run(true);
            let reference = run(false);
            let (mut sq_err, mut sq_ref) = (0.0f64, 0.0f64);
            for (&a, &b) in got.iter().zip(&reference) {
                assert!(a.is_finite() && b.is_finite(), "CUDA {label} non-finite output");
                sq_err += f64::from(a - b).powi(2);
                sq_ref += f64::from(b).powi(2);
            }
            let rel_rms = (sq_err / sq_ref.max(1e-12)).sqrt();
            eprintln!("phase1 CUDA {label} prefill vs F32: rel_rms={rel_rms:.4e}");
            let tol = if gate_kind == 12 { 2.5e-2 } else { 5e-3 };
            assert!(rel_rms < tol, "CUDA {label} prefill diverged from F32: rel_rms={rel_rms:.4e} (tol={tol:.1e})");
        }
    }

    #[test]
    fn phase2_1_kquant_marlin_k16_repack_expand_zero_ulp_and_fail_closed_guards() {
        let Ok(mut gpu) = Backend::new(0, 512 << 20) else { return };
        gpu.wide_q8_decode().unwrap();
        let rows: u64 = 64;
        let cols: u64 = 512;
        let steps: u64 = 20;

        let mut seed = 0x2026_1231_face_cafeu64;
        let x_host: Vec<f32> = (0..(steps * cols) as usize)
            .map(|i| (((i.wrapping_mul(29) ^ (i >> 2)) % 31) as f32 - 15.0) * 0.03125)
            .collect();
        let x_buf = gpu.buffer((x_host.len() * 4) as u64).unwrap();
        gpu.write_buffer(&x_buf, 0, &x_host).unwrap();
        let scratch = gpu.buffer(4 << 20).unwrap();
        let out_f16_native = gpu.buffer(rows * cols * 2).unwrap();
        let out_f16_k16 = gpu.buffer(rows * cols * 2).unwrap();
        let out_f16_soa_weight = gpu.buffer(rows * cols * 2).unwrap();
        let out_f16_store16 = gpu.buffer(rows * cols * 2).unwrap();
        let sentinel_f16 = vec![0xFFFFu16; (rows * cols) as usize];
        let out_f32_native = gpu.buffer(steps * rows * 4).unwrap();
        let out_f32_k16 = gpu.buffer(steps * rows * 4).unwrap();
        let out_f32_slice = gpu.buffer(steps * 32 * 4).unwrap();
        let out_h_native = gpu.buffer(steps * rows * 4).unwrap();
        let out_h_k16 = gpu.buffer(steps * rows * 4).unwrap();

        let rms_weight = gpu.buffer(cols * 4).unwrap();
        gpu.write_buffer(&rms_weight, 0, &vec![1.0f32; cols as usize]).unwrap();
        let normed = gpu.buffer(cols * 4).unwrap();
        let norm_out = gpu.buffer(rows * 4).unwrap();

        for (kind, blk_bytes, label) in [(12u32, 144usize, "Q4_K"), (13u32, 176usize, "Q5_K"), (14u32, 210usize, "Q6_K")] {
            let n_blocks = (rows as usize) * (cols as usize / 256);
            let mut raw = vec![0u8; n_blocks * blk_bytes];
            for (bi, blk) in raw.chunks_exact_mut(blk_bytes).enumerate() {
                for b in blk.iter_mut() {
                    seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    *b = (seed >> 56) as u8;
                }
                // Keep FP16 scales finite & non-subnormal across positive and negative signs.
                let d_bits: u16 = if bi % 3 == 0 { 0x9c00 } else { 0x1c00 };
                let dm_bits: u16 = if bi % 5 == 0 { 0x9800 } else { 0x1800 };
                if kind == 14 {
                    blk[208..210].copy_from_slice(&d_bits.to_le_bytes());
                } else {
                    blk[0..2].copy_from_slice(&d_bits.to_le_bytes());
                    blk[2..4].copy_from_slice(&dm_bits.to_le_bytes());
                }
            }

            let w_buf = gpu.upload_bytes(&raw).unwrap();

            // 1. Native baselines: FP16 expand, F32 GEMM (via F32 expand), FP16 GEMM.
            gpu.test_expand(&w_buf, kind, rows, cols, &out_f16_native, true).unwrap();
            gpu.linear_gemm(&w_buf, kind, rows, cols, 0, x_buf.at(0), 0, steps, out_f32_native.at(0), 0, &scratch, false).unwrap();
            gpu.linear_gemm(&w_buf, kind, rows, cols, 0, x_buf.at(0), 0, steps, out_h_native.at(0), 0, &scratch, true).unwrap();

            let mut ref_f16 = vec![0u16; (rows * cols) as usize];
            let mut ref_f32 = vec![0f32; (steps * rows) as usize];
            let mut ref_h = vec![0f32; (steps * rows) as usize];
            gpu.read_buffer(&out_f16_native, 0, &mut ref_f16).unwrap();
            gpu.read_buffer(&out_f32_native, 0, &mut ref_f32).unwrap();
            gpu.read_buffer(&out_h_native, 0, &mut ref_h).unwrap();

            // 2. Graph recording must suppress in-place repack (returns false, leaves data untouched).
            gpu.graph_begin().unwrap();
            let during_graph = gpu.test_repack_kquant_k16(&w_buf, kind, rows, cols).unwrap();
            gpu.graph_end(0x2100 + u64::from(kind), false).unwrap();
            assert!(!during_graph, "{label}: repack must be suppressed while graph recording is active");

            // 3. In-place Marlin-K16 repack (idempotent on second call).
            assert!(gpu.test_repack_kquant_k16(&w_buf, kind, rows, cols).unwrap(), "{label}: repack must succeed");
            assert!(gpu.test_repack_kquant_k16(&w_buf, kind, rows, cols).unwrap(), "{label}: second repack must be idempotent");

            // 4. Tier 0 0-ULP reversibility: FP16 expand, F32 GEMM, FP16 GEMM, and 16-row slice.
            gpu.test_expand(&w_buf, kind, rows, cols, &out_f16_k16, false).unwrap();
            let mut got_f16 = vec![0u16; (rows * cols) as usize];
            gpu.read_buffer(&out_f16_k16, 0, &mut got_f16).unwrap();
            assert_eq!(got_f16, ref_f16, "{label}: Marlin-K16 FP16 expand must match native 0-ULP");

            gpu.linear_gemm(&w_buf, kind, rows, cols, 0, x_buf.at(0), 0, steps, out_f32_k16.at(0), 0, &scratch, false).unwrap();
            let mut got_f32 = vec![0f32; (steps * rows) as usize];
            gpu.read_buffer(&out_f32_k16, 0, &mut got_f32).unwrap();
            assert_eq!(
                got_f32.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                ref_f32.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "{label}: Marlin-K16 F32 expand + SGEMM must match native 0-ULP"
            );

            gpu.linear_gemm(&w_buf, kind, rows, cols, 0, x_buf.at(0), 0, steps, out_h_k16.at(0), 0, &scratch, true).unwrap();
            let mut got_h = vec![0f32; (steps * rows) as usize];
            gpu.read_buffer(&out_h_k16, 0, &mut got_h).unwrap();
            assert_eq!(
                got_h.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                ref_h.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "{label}: Marlin-K16 FP16 expand + HGEMM must match native 0-ULP"
            );

            // 16-row-aligned slice [16..48] must work and match the corresponding slice of full F32 GEMM 0-ULP.
            gpu.linear_gemm(&w_buf, kind, 32, cols, 16, x_buf.at(0), 0, steps, out_f32_slice.at(0), 0, &scratch, false).unwrap();
            let mut got_slice = vec![0f32; (steps * 32) as usize];
            gpu.read_buffer(&out_f32_slice, 0, &mut got_slice).unwrap();
            for t in 0..steps as usize {
                for r in 0..32usize {
                    let a = got_slice[t * 32 + r].to_bits();
                    let b = ref_f32[t * rows as usize + 16 + r].to_bits();
                    assert_eq!(a, b, "{label}: 16-row slice mismatch at t={t} r={r}");
                }
            }

            // 5. Fail-closed host-side throw guards (with exact error-message assertions):
            // (a) Double-repack with mismatched shape or different kind must fail closed (H-2).
            let err_shape = gpu.test_repack_kquant_k16(&w_buf, kind, rows / 2, cols).unwrap_err();
            assert!(
                err_shape.contains("cannot double-repack"),
                "{label}: unexpected shape double-repack error: {err_shape}"
            );
            let other_kind = if kind == 12 { 13 } else { 12 };
            let other_rows = if kind == 12 { 48u64 } else { 64u64 }; // fits within allocation bytes
            let err_kind = gpu.test_repack_kquant_k16(&w_buf, other_kind, other_rows, cols).unwrap_err();
            assert!(
                err_kind.contains("cannot double-repack"),
                "{label}: unexpected kind double-repack error: {err_kind}"
            );

            // (b) Misaligned slice (first_row=1) in linear_gemm must fail closed.
            let err_slice = gpu
                .linear_gemm(&w_buf, kind, 16, cols, 1, x_buf.at(0), 0, steps, out_f32_slice.at(0), 0, &scratch, false)
                .unwrap_err();
            assert!(
                err_slice.contains("misaligned"),
                "{label}: unexpected misaligned slice error: {err_slice}"
            );
            // (c) Cross-kind mismatch in test_expand must fail closed.
            let wrong_kind = if kind == 12 { 13 } else { 12 };
            let err_xkind = gpu.test_expand(&w_buf, wrong_kind, rows, cols, &out_f16_k16, false).unwrap_err();
            assert!(
                err_xkind.contains("Marlin-K16 SoA matrix cannot fall back"),
                "{label}: unexpected cross-kind test_expand error: {err_xkind}"
            );
            // (d) Misaligned pointer in sd_test_expand must fail closed.
            let row_bytes = (cols as usize / 256) * blk_bytes;
            let rc_misaligned = unsafe {
                ffi::sd_test_expand(
                    gpu.handle(),
                    (w_buf.base() as *const u8).add(row_bytes).cast(),
                    kind as i32,
                    16,
                    cols,
                    out_f16_k16.base(),
                    0,
                )
            };
            assert!(rc_misaligned < 0, "{label}: misaligned pointer in sd_test_expand must fail closed");
            assert!(
                straydog_gpu::last_error().to_string().contains("Marlin-K16 SoA matrix cannot fall back"),
                "{label}: unexpected misaligned sd_test_expand error: {}",
                straydog_gpu::last_error()
            );

            // (e) Misaligned Marlin-K16 slices must ALWAYS fail closed in sd_matvec and sd_op_norm_linears
            //     (both HIP and CUDA). Aligned sd_op_norm_linears succeeds when Q8 decode is active (bypassing
            //     the row-major prologue cleanly) and fails closed when Q8 decode is off.
            let mut mv_out = vec![0f32; (rows * 2) as usize];
            let rc_mv = unsafe {
                ffi::sd_matvec(
                    gpu.handle(),
                    w_buf.base(),
                    kind as i32,
                    rows * 2, // identical byte size as (rows, cols) but wrong (rows, cols) -> must fail closed on K16
                    cols / 2,
                    x_host.as_ptr(),
                    mv_out.as_mut_ptr(),
                )
            };
            assert!(rc_mv < 0, "{label}: sd_matvec with mismatched shape must fail closed on Marlin-K16 matrix");
            assert!(
                straydog_gpu::last_error().to_string().contains("Marlin-K16 SoA matrix cannot fall back"),
                "{label}: unexpected sd_matvec error: {}",
                straydog_gpu::last_error()
            );

            for first_row in [0u64, 1u64] {
                let item = ffi::sd_linear {
                    weights: w_buf.base(),
                    kind: kind as i32,
                    rows: 16,
                    cols,
                    first_row,
                    input: normed.base().cast(),
                    output: norm_out.base().cast(),
                };
                let rc_nl = unsafe {
                    ffi::sd_op_norm_linears(
                        gpu.handle(),
                        x_buf.base().cast(),
                        rms_weight.base().cast(),
                        cols,
                        1e-6,
                        normed.base().cast(),
                        &item,
                        1,
                    )
                };
                if first_row == 1 {
                    assert!(rc_nl < 0, "{label}: sd_op_norm_linears(first_row=1) must fail closed");
                    let msg = straydog_gpu::last_error().to_string();
                    assert!(
                        msg.contains("misaligned or mismatched Marlin-K16"),
                        "{label}: unexpected misaligned norm_linears error: {msg}"
                    );
                } else {
                    // phase2_1 enables wide_q8_decode() on both HIP and CUDA -> aligned K16 bypasses prologue & succeeds.
                    assert_eq!(rc_nl, 0, "{label}: aligned norm_linears on K16 failed: {}", straydog_gpu::last_error());
                }
            }

            // (f) sd_expert_table must reject a slot overlapping a repacked Marlin-K16 buffer.
            let tbl_buf = gpu.buffer(64).unwrap();
            let slot_base = w_buf.base() as u64;
            let rc_tbl = unsafe {
                ffi::sd_expert_table(
                    gpu.handle(),
                    tbl_buf.base().cast(),
                    &slot_base,
                    1,
                    w_buf.bytes,
                )
            };
            assert!(rc_tbl < 0, "{label}: sd_expert_table must fail closed on overlapping Marlin-K16 buffer");
            assert!(
                straydog_gpu::last_error().to_string().contains("SoA matrix cannot be registered in sd_expert_table"),
                "{label}: unexpected sd_expert_table error: {}",
                straydog_gpu::last_error()
            );
            gpu.release_buffer(tbl_buf).unwrap();

            // (g) MoE layout==3 host guards + independent expert_soa_weight(layout=3) & CUDA moe_store16 0-ULP verification (M-4 / MEDIUM-2).
            // Pre-fill distinct output buffers with 0xFFFF sentinel so stale data or silent no-ops cannot pass.
            // Note: on RDNA4 HIP, LLVM folds `(a*b)` -> `__half` inside `expand_matrix` into `v_fma_mixlo_f16(..., +0.0)`
            // which canonicalizes `-0.0` (0x8000) to `+0.0` (0x0000), whereas non-fused `expert_soa_weight` preserves `-0.0`.
            // All non-zero values must match bit-for-bit (0-ULP); signed zeros are mathematically identical.
            let assert_f16_zero_ulp = |got: &[u16], expected: &[u16], what: &str| {
                assert_eq!(got.len(), expected.len(), "{what}: length mismatch");
                for (i, (&a, &b)) in got.iter().zip(expected.iter()).enumerate() {
                    let both_zero = (a & 0x7FFF) == 0 && (b & 0x7FFF) == 0;
                    assert!(
                        a == b || both_zero,
                        "{what}: mismatch at index {i}: got=0x{a:04x} expected=0x{b:04x}"
                    );
                }
            };
            gpu.write_buffer(&out_f16_soa_weight, 0, &sentinel_f16).unwrap();
            gpu.write_buffer(&out_f16_store16, 0, &sentinel_f16).unwrap();
            gpu.test_kquant_k16_moe_guards(&w_buf, kind, rows, cols, &out_f16_soa_weight, Some(&out_f16_store16)).unwrap();
            let mut got_soa_f16 = vec![0u16; (rows * cols) as usize];
            gpu.read_buffer(&out_f16_soa_weight, 0, &mut got_soa_f16).unwrap();
            assert_f16_zero_ulp(&got_soa_f16, &ref_f16, &format!("{label}: expert_soa_weight(layout=3)"));
            #[cfg(feature = "cuda")]
            {
                let mut got_store16_f16 = vec![0u16; (rows * cols) as usize];
                gpu.read_buffer(&out_f16_store16, 0, &mut got_store16_f16).unwrap();
                assert_f16_zero_ulp(&got_store16_f16, &ref_f16, &format!("{label}: CUDA moe_store16(layout=3)"));
            }

            // 6. sd_release cleanup: freeing the repacked buffer removes its SoA entry cleanly.
            gpu.release_buffer(w_buf).unwrap();
            let w_fresh = gpu.upload_bytes(&raw).unwrap();
            gpu.test_expand(&w_fresh, kind, rows, cols, &out_f16_k16, true).unwrap();
            gpu.read_buffer(&out_f16_k16, 0, &mut got_f16).unwrap();
            assert_eq!(got_f16, ref_f16, "{label}: fresh upload after sd_release must decode as native 0-ULP");
            gpu.release_buffer(w_fresh).unwrap();
        }

        // 7. M-3 + L-1: sd_draft_vocabulary must fail closed on non-Q6_K Marlin-K16 head (Q4_K kind=12)
        //    and must not mutate d.draft_rows when it fails. (Q6_K kind=14 is supported & tested in phase2_3.)
        {
            gpu.set_shape(crate::shape::QWEN4).unwrap();
            let head_rows: u64 = 64;
            let head_cols: u64 = crate::shape::QWEN4.hidden as u64; // 2048
            let head_blocks = (head_rows as usize) * (head_cols as usize / 256);
            let mut head_raw = vec![0u8; head_blocks * 144];
            for blk in head_raw.chunks_exact_mut(144) {
                blk[0..2].copy_from_slice(&0x1c00u16.to_le_bytes());
                blk[2..4].copy_from_slice(&0x1800u16.to_le_bytes());
            }
            let head_buf = gpu.upload_bytes(&head_raw).unwrap();
            assert!(gpu.test_repack_kquant_k16(&head_buf, 12, head_rows, head_cols).unwrap());
            let extras = [32i32, 48i32];
            let rc_dv = unsafe {
                ffi::sd_draft_vocabulary(
                    gpu.handle(),
                    head_buf.base(),
                    12,
                    head_rows,
                    32,
                    extras.as_ptr(),
                    extras.len() as u64,
                    1,
                )
            };
            assert!(rc_dv < 0, "Q4_K: sd_draft_vocabulary must fail closed on non-Q6_K Marlin-K16 head");
            let dv_err = straydog_gpu::last_error().to_string();
            assert!(
                dv_err.contains("Marlin-K16 SoA draft vocabulary"),
                "Q4_K: sd_draft_vocabulary must hit Marlin-K16 guard (not size check), got: {dv_err}"
            );
            let (v_rows, v_extras, _) = gpu.draft_vocabulary_info(head_rows, 0).unwrap();
            assert_eq!((v_rows, v_extras), (0, 0), "failed sd_draft_vocabulary must leave d.draft_rows untouched");

            // H-1: registering a K16-repacked buffer into create_resident_moe must fail closed before execution.
            let shape = crate::shape::QWEN4;
            let (h, w) = (shape.hidden, shape.expert_width);
            let experts = 8usize;
            let g_bytes = experts * w * (h / 256) * 144;
            let d_bytes = experts * h * (w / 256) * 210;
            let sh_g_bytes = w * (h / 256) * 144;
            let sh_d_bytes = h * (w / 256) * 210;
            let rt_bytes = experts * h * 2;
            let mx_bytes = h * 2;
            let b_g = gpu.upload_bytes(&vec![0u8; g_bytes]).unwrap();
            let b_u = gpu.upload_bytes(&vec![0u8; g_bytes]).unwrap();
            let b_d = gpu.upload_bytes(&vec![0u8; d_bytes]).unwrap();
            let s_g = gpu.upload_bytes(&vec![0u8; sh_g_bytes]).unwrap();
            let s_u = gpu.upload_bytes(&vec![0u8; sh_g_bytes]).unwrap();
            let s_d = gpu.upload_bytes(&vec![0u8; sh_d_bytes]).unwrap();
            let rt = gpu.upload_bytes(&vec![0u8; rt_bytes]).unwrap();
            let mx = gpu.upload_bytes(&vec![0u8; mx_bytes]).unwrap();
            let ws = gpu.buffer((16 * super::MOE_ROW + 65536) * 4).unwrap();
            // Repack routed gate bank into K16 first, then attempt to register it in a resident MoE plan.
            assert!(gpu.test_repack_kquant_k16(&b_g, 12, (experts * w) as u64, h as u64).unwrap());
            let mut ptrs = [
                b_g.base(), b_u.base(), b_d.base(),
                s_g.base(), s_u.base(), s_d.base(),
                rt.base(), mx.base(),
            ];
            let kinds = [12i32, 12, 14, 12, 12, 14, 30, 30];
            let moe_handle = unsafe {
                ffi::sd_resident_moe_create(
                    gpu.handle(),
                    ptrs.as_mut_ptr(),
                    kinds.as_ptr(),
                    experts as u64,
                    ws.base(),
                    16,
                )
            };
            assert!(moe_handle.is_null(), "sd_resident_moe_create must reject an already K16-repacked bank");
            let moe_err = straydog_gpu::last_error().to_string();
            assert!(
                moe_err.contains("SoA-repacked buffer"),
                "unexpected sd_resident_moe_create error on K16 bank: {moe_err}"
            );
            for buf in [b_g, b_u, b_d, s_g, s_u, s_d, rt, mx, ws, head_buf] {
                gpu.release_buffer(buf).unwrap();
            }

            // MEDIUM-1 regression (HIP RDNA4): calling sd_op_muse_wmma_linears on an already-repacked Q8_0 SoA
            // buffer with a non-16-row-aligned row count (same base & kind) must fail closed instead of silently
            // falling back to row-major dense_q_wmma_rdna4_kernel.
            #[cfg(feature = "hip")]
            {
                let q8_rows: u64 = 512;
                let q8_cols: u64 = 512;
                let q8_raw = vec![0u8; (q8_rows as usize) * (q8_cols as usize / 32) * 34];
                let q8_buf = gpu.upload_bytes(&q8_raw).unwrap();
                let rc_rq8 = unsafe { ffi::sd_repack_q8_soa(gpu.handle(), q8_buf.base(), q8_rows, q8_cols) };
                if rc_rq8 > 0 {
                    gpu.configure_gemm(2, true).unwrap();
                    let bad_out = gpu.buffer(24 * 4).unwrap();
                    let bad_item = ffi::sd_linear {
                        weights: q8_buf.base(),
                        kind: 8,
                        rows: 24, // not divisible by 16 -> q8_is_soa_range == false, q8_ptr_in_soa == true
                        cols: q8_cols,
                        first_row: 0,
                        input: x_buf.base().cast(),
                        output: bad_out.base().cast(),
                    };
                    let rc_mw = unsafe {
                        ffi::sd_op_muse_wmma_linears(
                            gpu.handle(),
                            &bad_item,
                            1,
                            1,
                            q8_cols,
                            24,
                            scratch.base().cast(),
                            scratch.bytes,
                        )
                    };
                    assert!(rc_mw < 0, "sd_op_muse_wmma_linears must fail closed on mismatched-shape Q8_0 SoA");
                    let mw_err = straydog_gpu::last_error().to_string();
                    assert!(
                        mw_err.contains("SoA matrix cannot fall back to row-major launch_dense_q_wmma_group"),
                        "unexpected sd_op_muse_wmma_linears error on mismatched Q8_0 SoA: {mw_err}"
                    );
                    gpu.release_buffer(bad_out).unwrap();
                }
                gpu.release_buffer(q8_buf).unwrap();
            }
        }
        eprintln!("phase2_1_kquant_marlin_k16_repack_expand_zero_ulp_and_fail_closed_guards: Q4_K, Q5_K, Q6_K all PASS (0-ULP + dense/MoE/draft/double-repack guards)");
    }

    // RAII env-var guard updating both OS env and Windows UCRT environ (so C++ std::getenv sees changes).
    #[cfg(windows)]
    unsafe extern "C" {
        fn _putenv_s(name: *const std::ffi::c_char, val: *const std::ffi::c_char) -> i32;
    }
    struct EnvGuard(&'static str, Option<String>);
    impl EnvGuard {
        fn set(k: &'static str, v: &str) -> Self {
            let prev = std::env::var(k).ok();
            unsafe { std::env::set_var(k, v) };
            #[cfg(windows)]
            {
                let ck = std::ffi::CString::new(k).unwrap();
                let cv = std::ffi::CString::new(v).unwrap();
                unsafe { _putenv_s(ck.as_ptr(), cv.as_ptr()) };
            }
            Self(k, prev)
        }
    }
    impl Drop for EnvGuard {
        fn drop(&mut self) {
            match &self.1 {
                Some(v) => unsafe { std::env::set_var(self.0, v) },
                None => unsafe { std::env::remove_var(self.0) },
            }
            #[cfg(windows)]
            {
                let ck = std::ffi::CString::new(self.0).unwrap();
                let cv = std::ffi::CString::new(self.1.as_deref().unwrap_or("")).unwrap();
                unsafe { _putenv_s(ck.as_ptr(), cv.as_ptr()) };
            }
        }
    }

    #[test]
    fn phase2_2_moe_marlin_k16_decode_e2_prefill_and_fallbacks() {
        // Exercises Phase 2-2 MoE Marlin-K16 (MatrixLayout::KQuantK16 = 3) across:
        // - Q4_K/Q6_K, Q5_K/Q5_K, and mixed (Q4_K K16 gate/up + ineligible Q4_K native down)
        // - Decode V=1, Verify V=4, Grouped E2 V=20 (HIP, experts=256 -> Tier 0 0-ULP V=1 == V=20)
        // - Prefill steps=16 (RDNA4 MoeUnitK16 FP16 WMMA / CUDA INT8 MMA K16 + CUDA FP16 fallback)
        // - Fallback resident_kquant_k16_launch: steps=1 prefill & STRAYDOG_EXPERT_Q8=0 / STRAYDOG_MOE_DOWN_Q8=0
        // - Extreme-scale (>= 65408) non-NaN verification & --gemm f32 native preservation
        crate::gpu::load_iq_tables().unwrap();
        let shape = crate::shape::QWEN4;
        let h = shape.hidden;
        let s = 4 * h;
        let r = shape.hc_rank;
        let w = shape.expert_width;
        #[cfg(feature = "hip")]
        let (experts, budget): (usize, u64) = (256, 2 << 30);
        #[cfg(not(feature = "hip"))]
        let (experts, budget): (usize, u64) = (16, 512 << 20);

        let repack_bytes = |handle: *mut std::ffi::c_void| -> u64 {
            let mut out = 0u64;
            let rc = unsafe { ffi::sd_expert_repack_bytes(handle, &mut out) };
            assert_eq!(rc, 0, "sd_expert_repack_bytes failed: {}", straydog_gpu::last_error());
            out
        };

        let make_kquant = |seed: &mut u64, kind: u32, rows: usize, cols: usize, extreme: bool| -> Vec<u8> {
            let blk_bytes: usize = match kind {
                12 => 144,
                13 => 176,
                14 => 210,
                _ => unreachable!(),
            };
            let n_blocks = rows * (cols / 256);
            let mut buf = vec![0u8; n_blocks * blk_bytes];
            for blk in buf.chunks_exact_mut(blk_bytes) {
                for b in blk.iter_mut() {
                    *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    *b = (*seed >> 56) as u8;
                }
                match kind {
                    12 | 13 => {
                        let d_bits: u16 = if extreme { 0x6c00 } else { 0x1c00 }; // 4096.0 or 2^-8
                        let dm_bits: u16 = if extreme { 0x6c00 } else { 0x1800 };
                        blk[0..2].copy_from_slice(&d_bits.to_le_bytes());
                        blk[2..4].copy_from_slice(&dm_bits.to_le_bytes());
                        if extreme {
                            for sc in &mut blk[4..16] {
                                *sc = 0x3f;
                            }
                            blk[16] = 0x00;
                            if kind == 13 {
                                blk[48] = 0x00;
                            }
                        }
                    }
                    14 => {
                        let d_bits: u16 = if extreme { 0x5c00 } else { 0x1c00 }; // 256.0 -> ds64 > 65408
                        blk[208..210].copy_from_slice(&d_bits.to_le_bytes());
                        if extreme {
                            for sc in &mut blk[192..208] {
                                *sc = 127u8;
                            }
                            blk[0] = 0x00;
                            blk[128] = 0xaa;
                        }
                    }
                    _ => unreachable!(),
                }
            }
            buf
        };

        let make_q8 = |seed: &mut u64, values: usize| -> Vec<u8> {
            let mut buf = vec![0u8; (values / 32) * 34];
            for blk in buf.chunks_exact_mut(34) {
                blk[0..2].copy_from_slice(&0x1c00u16.to_le_bytes());
                for b in &mut blk[2..34] {
                    *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                    *b = (*seed >> 56) as u8;
                }
            }
            buf
        };

        let rel_rms = |a: &[f32], b: &[f32], what: &str| -> f64 {
            assert_eq!(a.len(), b.len(), "{what}: length mismatch");
            let (mut sq_err, mut sq_ref) = (0.0f64, 0.0f64);
            for (i, (&x, &y)) in a.iter().zip(b.iter()).enumerate() {
                assert!(x.is_finite() && y.is_finite(), "{what}: non-finite at {i}: x={x} y={y}");
                let d = f64::from(x) - f64::from(y);
                sq_err += d * d;
                sq_ref += f64::from(y) * f64::from(y);
            }
            (sq_err / sq_ref.max(1e-12)).sqrt()
        };

        let mut seed = 0x2027_0222_a1b2_c3d4u64;
        let sh_gu = make_q8(&mut seed, w * h);
        let sh_dn = make_q8(&mut seed, h * w);
        let router_f32: Vec<f32> = (0..experts * h)
            .map(|i| {
                let e = i / h;
                let col = i % h;
                (((col * 29 + e * 7 + 3) % 17) as f32 - 8.0) * 0.015625 + ((e % 16) as f32 - 7.5) * 0.03125
            })
            .collect();
        let router_bf16 = super::narrow_bf16(bytemuck_bytes(&router_f32), "p22.router").unwrap();
        let mix_f32 = vec![0.25f32; h];
        let mix_bf16 = super::narrow_bf16(bytemuck_bytes(&mix_f32), "p22.mix").unwrap();
        let ones_s = bytemuck_bytes(&vec![1.0f32; s]).to_vec();
        let hc_down_q = make_q8(&mut seed, r * s);
        let hc_up_q = make_q8(&mut seed, s * r);
        let hc_bias = bytemuck_bytes(&vec![0.25f32; 4 * s]).to_vec();
        let w_qkv = make_q8(&mut seed, shape.delta_channels() * h);
        let w_gate = make_q8(&mut seed, (shape.delta_value_heads * 128) * h);
        let w_beta = vec![0u8; shape.delta_value_heads * h * 2];
        let w_alpha = vec![0u8; shape.delta_value_heads * h * 2];
        let w_out = make_q8(&mut seed, h * (shape.delta_value_heads * 128));
        let conv_w = bytemuck_bytes(&vec![0.1f32; shape.delta_channels() * 4]).to_vec();
        let a_log = bytemuck_bytes(&vec![-1.0f32; shape.delta_value_heads]).to_vec();
        let dt_bias = bytemuck_bytes(&vec![0.0f32; shape.delta_value_heads]).to_vec();
        let d_norm = bytemuck_bytes(&vec![1.0f32; 128]).to_vec();
        let layer_ops = [
            Operand::bytes("p22.hc_norm0", &ones_s, 0, 1, s as u64),
            Operand::bytes("p22.hc_down0", &hc_down_q, 8, r as u64, s as u64),
            Operand::bytes("p22.hc_up0", &hc_up_q, 8, s as u64, r as u64),
            Operand::bytes("p22.hc_bias0", &hc_bias, 0, 4, s as u64),
            Operand::bytes("p22.qkv", &w_qkv, 8, shape.delta_channels() as u64, h as u64),
            Operand::bytes("p22.gate", &w_gate, 8, (shape.delta_value_heads * 128) as u64, h as u64),
            Operand::bytes("p22.beta", &w_beta, 30, shape.delta_value_heads as u64, h as u64),
            Operand::bytes("p22.alpha", &w_alpha, 30, shape.delta_value_heads as u64, h as u64),
            Operand::bytes("p22.out", &w_out, 8, h as u64, (shape.delta_value_heads * 128) as u64),
            Operand::bytes("p22.conv", &conv_w, 0, shape.delta_channels() as u64, 4),
            Operand::bytes("p22.alog", &a_log, 0, 1, shape.delta_value_heads as u64),
            Operand::bytes("p22.dtbias", &dt_bias, 0, 1, shape.delta_value_heads as u64),
            Operand::bytes("p22.dnorm", &d_norm, 0, 1, 128),
            Operand::bytes("p22.hc_norm1", &ones_s, 0, 1, s as u64),
            Operand::bytes("p22.hc_down1", &hc_down_q, 8, r as u64, s as u64),
            Operand::bytes("p22.hc_up1", &hc_up_q, 8, s as u64, r as u64),
            Operand::bytes("p22.hc_bias1", &hc_bias, 0, 4, s as u64),
        ];

        let rows_in: Vec<f32> = (0..20 * s)
            .map(|i| (((i.wrapping_mul(37) ^ (i >> 3)) % 29) as f32 - 14.0) * 0.02)
            .collect();

        for &(label, gu_kind, dn_kind) in &[
            ("Q4_K/Q6_K", 12u32, 14u32),
            ("Q5_K/Q5_K", 13u32, 13u32),
            ("Q4_K/Q4_K(mixed K16+native)", 12u32, 12u32),
        ] {
            let bank_gate = make_kquant(&mut seed, gu_kind, experts * w, h, false);
            let bank_up = make_kquant(&mut seed, gu_kind, experts * w, h, false);
            let bank_down = make_kquant(&mut seed, dn_kind, experts * h, w, false);
            let moe_ops = [
                Operand::bytes("p22.bg", &bank_gate, gu_kind, (experts * w) as u64, h as u64),
                Operand::bytes("p22.bu", &bank_up, gu_kind, (experts * w) as u64, h as u64),
                Operand::bytes("p22.bd", &bank_down, dn_kind, (experts * h) as u64, w as u64),
                Operand::bytes("p22.sg", &sh_gu, 8, w as u64, h as u64),
                Operand::bytes("p22.su", &sh_gu, 8, w as u64, h as u64),
                Operand::bytes("p22.sd", &sh_dn, 8, h as u64, w as u64),
                Operand::bytes("p22.rt", &router_bf16, 30, experts as u64, h as u64),
                Operand::bytes("p22.mx", &mix_bf16, 30, 1, h as u64),
            ];

            let make_backend = |half_gemm: bool, k16_on: bool| -> Backend {
                let _g = EnvGuard::set("STRAYDOG_EXPERT_K16", if k16_on { "1" } else { "0" });
                let mut b = Backend::new(0, budget).unwrap();
                b.set_shape(shape).unwrap();
                b.wide_q8_decode().unwrap();
                b.configure_gemm(2, half_gemm).unwrap();
                b.reserve_model_state_ex(256, &[0], 24, false, false).unwrap();
                b.register_resident_moe("blk.0.", &moe_ops, experts as u64, 0, experts as u64, true, false).unwrap();
                if k16_on {
                    b.experts_finalize().unwrap();
                }
                let expected_repack = if k16_on && half_gemm {
                    let gu_bytes = (experts * w * (h / 256) * if gu_kind == 12 { 144 } else { 176 }) as u64;
                    let dn_bytes = if dn_kind == 13 || dn_kind == 14 {
                        (experts * h * (w / 256) * if dn_kind == 13 { 176 } else { 210 }) as u64
                    } else {
                        0u64
                    };
                    2 * gu_bytes + dn_bytes
                } else {
                    0u64
                };
                assert_eq!(
                    repack_bytes(b.handle()),
                    expected_repack,
                    "{label} (half_gemm={half_gemm}, k16_on={k16_on}): unexpected expert K16 repack byte count"
                );
                b.register_decoder_layer(0, &layer_ops, 256).unwrap();
                b.verify_reserve().unwrap();
                b
            };

            let run_step1 = |b: &mut Backend| -> Vec<f32> {
                let mut out = vec![0f32; s];
                let rc = unsafe {
                    ffi::sd_prefill_span(b.handle(), 0, 1, 0, 1, rows_in.as_ptr(), out.as_mut_ptr(), 1, std::ptr::null_mut())
                };
                assert_eq!(rc, 0, "{label}: sd_prefill_span(steps=1) failed: {}", straydog_gpu::last_error());
                out
            };

            // 1) Decode V=1 & Verify V=4: K16 vs Native parity.
            let (k16_v1, k16_v4, k16_step1, k16_prefill16) = {
                let mut b = make_backend(true, true);
                let v1 = b.verify_span(0, 1, &rows_in[..s], 0).unwrap();
                let v4 = b.verify_span(0, 1, &rows_in[..4 * s], 0).unwrap();
                let p1 = run_step1(&mut b);
                let p16 = b.prefill_layers(0, 1, Some(&rows_in[..16 * s]), 0, 16, 16).unwrap();
                (v1, v4, p1, p16)
            };
            let (nat_v1, nat_v4, nat_step1, nat_prefill16) = {
                let mut b = make_backend(true, false);
                let v1 = b.verify_span(0, 1, &rows_in[..s], 0).unwrap();
                let v4 = b.verify_span(0, 1, &rows_in[..4 * s], 0).unwrap();
                let p1 = run_step1(&mut b);
                let p16 = b.prefill_layers(0, 1, Some(&rows_in[..16 * s]), 0, 16, 16).unwrap();
                (v1, v4, p1, p16)
            };

            let err_v1 = rel_rms(&k16_v1, &nat_v1, &format!("{label} V=1"));
            let err_v4 = rel_rms(&k16_v4, &nat_v4, &format!("{label} V=4"));
            let err_p1 = rel_rms(&k16_step1, &nat_step1, &format!("{label} prefill steps=1"));
            let err_p16 = rel_rms(&k16_prefill16, &nat_prefill16, &format!("{label} prefill steps=16"));
            eprintln!(
                "phase2_2 {label}: V=1 rel_rms={err_v1:.4e}, V=4 rel_rms={err_v4:.4e}, steps=1 rel_rms={err_p1:.4e}, prefill16 rel_rms={err_p16:.4e}"
            );
            assert!(err_v1 < 1e-4, "{label} V=1 K16 vs native drift: {err_v1:.4e}");
            assert!(err_v4 < 1e-4, "{label} V=4 K16 vs native drift: {err_v4:.4e}");
            assert!(err_p1 < 1e-5, "{label} steps=1 K16 fallback vs native drift: {err_p1:.4e}");
            #[cfg(feature = "cuda")]
            assert_eq!(
                k16_prefill16.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                nat_prefill16.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "{label} CUDA prefill16 K16 must match native 0-ULP"
            );
            #[cfg(not(feature = "cuda"))]
            assert!(err_p16 < 2e-3, "{label} prefill16 K16 vs native drift: {err_p16:.4e}");

            // 2) Fallback paths: STRAYDOG_EXPERT_Q8=0 & STRAYDOG_MOE_DOWN_Q8=0 -> resident_kquant_k16_launch.
            {
                let _g1 = EnvGuard::set("STRAYDOG_EXPERT_Q8", "0");
                let _g2 = EnvGuard::set("STRAYDOG_MOE_DOWN_Q8", "0");
                let k16_fb = {
                    let mut b = make_backend(true, true);
                    b.verify_span(0, 1, &rows_in[..2 * s], 0).unwrap()
                };
                let nat_fb = {
                    let mut b = make_backend(true, false);
                    b.verify_span(0, 1, &rows_in[..2 * s], 0).unwrap()
                };
                let err_fb = rel_rms(&k16_fb, &nat_fb, &format!("{label} Q8=0 fallback"));
                eprintln!("phase2_2 {label}: Q8=0 fallback V=2 rel_rms={err_fb:.4e}");
                assert!(err_fb < 1e-5, "{label} Q8=0 fallback K16 vs native drift: {err_fb:.4e}");
            }

            // 3) HIP Grouped E2 (V=20 >= 17): Tier 0 strict 0-ULP across ALL 20 tokens between ungrouped
            //    V=1..16 K16 kernels (STRAYDOG_MOE_GROUPED_DECODE=0) and grouped V=17..64 K16 kernels
            //    (STRAYDOG_MOE_GROUPED_DECODE=1), plus K16 vs native parity on all 20 rows.
            #[cfg(feature = "hip")]
            if dn_kind != 12 {
                let k16_v20_grouped = {
                    let _gm = EnvGuard::set("STRAYDOG_MOE_GROUPED_DECODE", "1");
                    let mut b = make_backend(true, true);
                    b.verify_span(0, 1, &rows_in[..20 * s], 0).unwrap()
                };
                let k16_v20_ungrouped = {
                    let _gm = EnvGuard::set("STRAYDOG_MOE_GROUPED_DECODE", "0");
                    let mut b = make_backend(true, true);
                    b.verify_span(0, 1, &rows_in[..20 * s], 0).unwrap()
                };
                let nat_v20 = {
                    let _gm = EnvGuard::set("STRAYDOG_MOE_GROUPED_DECODE", "1");
                    let mut b = make_backend(true, false);
                    b.verify_span(0, 1, &rows_in[..20 * s], 0).unwrap()
                };
                let err_v20 = rel_rms(&k16_v20_grouped, &nat_v20, &format!("{label} grouped V=20"));
                eprintln!("phase2_2 {label}: HIP grouped V=20 rel_rms={err_v20:.4e} (checking 163840 floats 0-ULP grouped vs ungrouped)");
                assert!(err_v20 < 1e-4, "{label} grouped V=20 K16 vs native drift: {err_v20:.4e}");
                assert_eq!(
                    k16_v20_grouped.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    k16_v20_ungrouped.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    "{label}: HIP Marlin-K16 grouped E2 V=20 must be Tier 0 0-ULP identical to V=1..16 K16 across all 20 tokens"
                );
            }

            // 4) CUDA FP16 prefill fallback (STRAYDOG_PROMPT_Q8=0 -> moe_gate_up_pipe / moe_down_pipe moe_store16<Mode, true>).
            #[cfg(feature = "cuda")]
            {
                let _gp = EnvGuard::set("STRAYDOG_PROMPT_Q8", "0");
                let k16_fp16 = {
                    let mut b = make_backend(true, true);
                    b.prefill_layers(0, 1, Some(&rows_in[..16 * s]), 0, 16, 16).unwrap()
                };
                let nat_fp16 = {
                    let mut b = make_backend(true, false);
                    b.prefill_layers(0, 1, Some(&rows_in[..16 * s]), 0, 16, 16).unwrap()
                };
                let err_fp16 = rel_rms(&k16_fp16, &nat_fp16, &format!("{label} CUDA FP16 prefill"));
                eprintln!("phase2_2 {label}: CUDA FP16 prefill fallback rel_rms={err_fp16:.4e}");
                assert_eq!(
                    k16_fp16.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    nat_fp16.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    "{label} CUDA FP16 prefill K16 (moe_k16_decode16_kind) must match native 0-ULP"
                );
            }

            // 5) --gemm f32 native-only mode leaves banks native (repack_bytes == 0) and succeeds.
            if gu_kind == 12 && dn_kind == 14 {
                let mut b = make_backend(false, true);
                let out_f32 = b.prefill_layers(0, 1, Some(&rows_in[..4 * s]), 0, 4, 4).unwrap();
                assert!(out_f32.iter().all(|v| v.is_finite()), "{label} --gemm f32 non-finite");
            }
        }

        // 5b) M-2 (HIP RDNA4): Direct isolated MoE Tier 0 0-ULP check across V = 1, 4, 16, 17, 20, 64
        //     via sd_test_resident_moe_tokens (no upstream DeltaNet/QSA variation).
        #[cfg(feature = "hip")]
        for &(label, gu_kind, dn_kind) in &[("Q4_K/Q6_K", 12u32, 14u32), ("Q5_K/Q5_K", 13u32, 13u32)] {
            let bank_gate = make_kquant(&mut seed, gu_kind, experts * w, h, false);
            let bank_up = make_kquant(&mut seed, gu_kind, experts * w, h, false);
            let bank_down = make_kquant(&mut seed, dn_kind, experts * h, w, false);
            let _g = EnvGuard::set("STRAYDOG_EXPERT_K16", "1");
            let mut gpu = Backend::new(0, budget).unwrap();
            gpu.set_shape(shape).unwrap();
            gpu.wide_q8_decode().unwrap();
            gpu.configure_gemm(2, true).unwrap();
            let b_g = gpu.upload_bytes(&bank_gate).unwrap();
            let b_u = gpu.upload_bytes(&bank_up).unwrap();
            let b_d = gpu.upload_bytes(&bank_down).unwrap();
            let s_g = gpu.upload_bytes(&sh_gu).unwrap();
            let s_u = gpu.upload_bytes(&sh_gu).unwrap();
            let s_d = gpu.upload_bytes(&sh_dn).unwrap();
            let rt = gpu.upload_bytes(&router_bf16).unwrap();
            let mx = gpu.upload_bytes(&mix_bf16).unwrap();
            let ws = gpu.buffer((64 * super::MOE_ROW + 65536) * 4).unwrap();
            let mut ptrs = [b_g.base(), b_u.base(), b_d.base(), s_g.base(), s_u.base(), s_d.base(), rt.base(), mx.base()];
            let kinds = [gu_kind as i32, gu_kind as i32, dn_kind as i32, 8, 8, 8, 30, 30];
            let plan = unsafe { ffi::sd_resident_moe_create(gpu.handle(), ptrs.as_mut_ptr(), kinds.as_ptr(), experts as u64, ws.base(), 64) };
            assert!(!plan.is_null(), "{label}: sd_resident_moe_create failed: {}", straydog_gpu::last_error());
            gpu.experts_finalize().unwrap();
            assert!(repack_bytes(gpu.handle()) > 0, "{label}: direct MoE K16 repack must have executed");

            let stride = h + 4;
            let in_host: Vec<f32> = (0..64 * stride)
                .map(|i| {
                    let tok = i / stride;
                    let col = i % stride;
                    if col >= h { 0.25 } else { (((tok.wrapping_mul(53) ^ col.wrapping_mul(19)) % 29) as f32 - 14.0) * 0.02 }
                })
                .collect();
            let in_dev = gpu.buffer((in_host.len() * 4) as u64).unwrap();
            gpu.write_buffer(&in_dev, 0, &in_host).unwrap();
            let hid_dev = gpu.buffer((64 * s * 4) as u64).unwrap();
            let zeros_hid = vec![0f32; 64 * s];

            // Compute true V=1 reference for each of the 64 rows individually.
            let mut ref_v1 = vec![0f32; 64 * s];
            let one_in_dev = gpu.buffer((stride * 4) as u64).unwrap();
            for t in 0..64usize {
                gpu.write_buffer(&one_in_dev, 0, &in_host[t * stride..(t + 1) * stride]).unwrap();
                gpu.write_buffer(&hid_dev, 0, &zeros_hid[..s]).unwrap();
                let rc = unsafe {
                    ffi::sd_test_resident_moe_tokens(gpu.handle(), plan, 1, one_in_dev.base().cast(), stride as u64, hid_dev.base().cast())
                };
                assert_eq!(rc, 0, "{label}: V=1 token {t} failed: {}", straydog_gpu::last_error());
                gpu.read_buffer(&hid_dev, 0, &mut ref_v1[t * s..(t + 1) * s]).unwrap();
            }

            // Compare V = 4, 16, 17, 20, 64 row-by-row against V=1 strictly bit-for-bit (0-ULP).
            for &v in &[4usize, 16, 17, 20, 64] {
                gpu.write_buffer(&hid_dev, 0, &zeros_hid[..v * s]).unwrap();
                let rc = unsafe {
                    ffi::sd_test_resident_moe_tokens(gpu.handle(), plan, v as u64, in_dev.base().cast(), stride as u64, hid_dev.base().cast())
                };
                assert_eq!(rc, 0, "{label}: V={v} failed: {}", straydog_gpu::last_error());
                let mut got = vec![0f32; v * s];
                gpu.read_buffer(&hid_dev, 0, &mut got).unwrap();
                assert_eq!(
                    got.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                    ref_v1[..v * s].iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                    "{label}: direct MoE K16 V={v} must match V=1 bit-for-bit (Tier 0 0-ULP) across all {v} rows"
                );
            }
            eprintln!("phase2_2 {label}: direct MoE K16 Tier 0 0-ULP PASS across V=1,4,16,17,20,64");
        }

        // 5c) H-1 & M-3: Alias blocking (same-role different-kind Q4_K vs IQ4_NL of identical 144B/256 size,
        //     plus transitive atomic gate+up pair blocking across plans) AND M-1 (graph capture before finalize).
        {
            let small_e = 8usize;
            let mut q4k_gu = make_kquant(&mut seed, 12, small_e * w, h, false);
            // Clear bit 6 in Q4_K qs bytes so arbitrary 18B-strided slices also decode as finite FP16 scales when aliased as IQ4_NL.
            for blk in q4k_gu.chunks_exact_mut(144) {
                for b in &mut blk[16..] {
                    *b &= 0xbf;
                }
            }
            let q6k_dn = make_kquant(&mut seed, 14, small_e * h, w, false);
            let rt_small_f32: Vec<f32> = (0..small_e * h).map(|i| (((i * 29 + 3) % 17) as f32 - 8.0) * 0.015625).collect();
            let rt_small = super::narrow_bf16(bytemuck_bytes(&rt_small_f32), "p22a.rt").unwrap();
            let _g = EnvGuard::set("STRAYDOG_EXPERT_K16", "1");

            // (a) H-1 + transitive atomic gate+up blocking:
            //     Plan A: gate=g0 (Q4_K), up=u0 (Q4_K), down=d0 (Q6_K)
            //     Plan B: gate=u0 (Q4_K), up=u1 (Q4_K), down=d1 (Q6_K)
            //     Plan C: gate=g0 (IQ4_NL kind 20, identical byte size 18B/32 == 144B/256!), up=u2 (IQ4_NL), down=d1 (Q6_K)
            //   Expected: g0 is blocked by kind mismatch in Plan C -> u0 blocked by Plan A -> u1 blocked transitively by Plan B!
            //   Meanwhile d0 and d1 (both Q6_K down across all plans) pack cleanly!
            let mut gpu = Backend::new(0, budget).unwrap();
            gpu.set_shape(shape).unwrap();
            gpu.configure_gemm(2, true).unwrap();
            let g0 = gpu.upload_bytes(&q4k_gu).unwrap();
            let u0 = gpu.upload_bytes(&q4k_gu).unwrap();
            let u1 = gpu.upload_bytes(&q4k_gu).unwrap();
            let u2 = gpu.upload_bytes(&q4k_gu).unwrap();
            let d0 = gpu.upload_bytes(&q6k_dn).unwrap();
            let d1 = gpu.upload_bytes(&q6k_dn).unwrap();
            let sg = gpu.upload_bytes(&sh_gu).unwrap();
            let su = gpu.upload_bytes(&sh_gu).unwrap();
            let sd = gpu.upload_bytes(&sh_dn).unwrap();
            let rt = gpu.upload_bytes(&rt_small).unwrap();
            let mx = gpu.upload_bytes(&mix_bf16).unwrap();
            let ws = gpu.buffer((8 * super::MOE_ROW + 65536) * 4).unwrap();
            let mut ptrs_a = [g0.base(), u0.base(), d0.base(), sg.base(), su.base(), sd.base(), rt.base(), mx.base()];
            let mut ptrs_b = [u0.base(), u1.base(), d1.base(), sg.base(), su.base(), sd.base(), rt.base(), mx.base()];
            let mut ptrs_c = [g0.base(), u2.base(), d1.base(), sg.base(), su.base(), sd.base(), rt.base(), mx.base()];
            let k_q46 = [12i32, 12, 14, 8, 8, 8, 30, 30];
            let k_iq4 = [20i32, 20, 14, 8, 8, 8, 30, 30];
            let pa = unsafe { ffi::sd_resident_moe_create(gpu.handle(), ptrs_a.as_mut_ptr(), k_q46.as_ptr(), small_e as u64, ws.base(), 8) };
            let pb = unsafe { ffi::sd_resident_moe_create(gpu.handle(), ptrs_b.as_mut_ptr(), k_q46.as_ptr(), small_e as u64, ws.base(), 8) };
            let pc = unsafe { ffi::sd_resident_moe_create(gpu.handle(), ptrs_c.as_mut_ptr(), k_iq4.as_ptr(), small_e as u64, ws.base(), 8) };
            assert!(!pa.is_null() && !pb.is_null() && !pc.is_null(), "alias plans create failed");
            gpu.experts_finalize().unwrap();
            // Only d0 and d1 (2 * q6k_dn.len()) may be repacked; g0, u0, u1 MUST all be blocked!
            assert_eq!(
                repack_bytes(gpu.handle()),
                (2 * q6k_dn.len()) as u64,
                "H-1 + transitive pair block: g0, u0, u1 must all stay native while d0, d1 pack"
            );
            let x_one: Vec<f32> = (0..h).map(|i| (((i * 17 + 5) % 23) as f32 - 11.0) * 0.02).collect();
            let mut out_a = vec![0f32; h];
            let mut out_b = vec![0f32; h];
            let mut out_c = vec![0f32; h];
            for (name, p, o) in [("A", pa, &mut out_a), ("B", pb, &mut out_b), ("C", pc, &mut out_c)] {
                let rc = unsafe { ffi::sd_test_resident_moe_step(gpu.handle(), p, 1, x_one.as_ptr(), o.as_mut_ptr()) };
                assert_eq!(rc, 0, "alias plan {name} failed: {}", straydog_gpu::last_error());
                assert!(o.iter().all(|v| v.is_finite()), "alias plan {name} non-finite");
            }
            eprintln!("phase2_2 H-1 same-role kind-mismatch & transitive gate+up pair block: PASS");

            // (b) M-1: Graph captured BEFORE experts_finalize() must be invalidated upon repack (no stale native replay on K16 bytes).
            let mut gpu_m1 = Backend::new(0, budget).unwrap();
            gpu_m1.set_shape(shape).unwrap();
            gpu_m1.configure_gemm(2, true).unwrap();
            let mg = gpu_m1.upload_bytes(&q4k_gu).unwrap();
            let mu = gpu_m1.upload_bytes(&q4k_gu).unwrap();
            let md = gpu_m1.upload_bytes(&q6k_dn).unwrap();
            let sg2 = gpu_m1.upload_bytes(&sh_gu).unwrap();
            let su2 = gpu_m1.upload_bytes(&sh_gu).unwrap();
            let sd2 = gpu_m1.upload_bytes(&sh_dn).unwrap();
            let rt2 = gpu_m1.upload_bytes(&rt_small).unwrap();
            let mx2 = gpu_m1.upload_bytes(&mix_bf16).unwrap();
            let ws2 = gpu_m1.buffer((8 * super::MOE_ROW + 65536) * 4).unwrap();
            let mut ptrs_m1 = [mg.base(), mu.base(), md.base(), sg2.base(), su2.base(), sd2.base(), rt2.base(), mx2.base()];
            let pm1 = unsafe { ffi::sd_resident_moe_create(gpu_m1.handle(), ptrs_m1.as_mut_ptr(), k_q46.as_ptr(), small_e as u64, ws2.base(), 8) };
            assert!(!pm1.is_null());
            let mut out_before = vec![0f32; h];
            let mut out_after = vec![0f32; h];
            // Call twice before finalize so the resident-moe graph is definitely captured AND replayed.
            for _ in 0..2 {
                let rc = unsafe { ffi::sd_test_resident_moe_step(gpu_m1.handle(), pm1, 1, x_one.as_ptr(), out_before.as_mut_ptr()) };
                assert_eq!(rc, 0, "M-1 pre-finalize step failed: {}", straydog_gpu::last_error());
            }
            gpu_m1.experts_finalize().unwrap();
            assert_eq!(
                repack_bytes(gpu_m1.handle()),
                (2 * q4k_gu.len() + q6k_dn.len()) as u64,
                "M-1: finalize must pack gate, up, and down"
            );
            let rc_after = unsafe { ffi::sd_test_resident_moe_step(gpu_m1.handle(), pm1, 1, x_one.as_ptr(), out_after.as_mut_ptr()) };
            assert_eq!(rc_after, 0, "M-1 post-finalize step failed: {}", straydog_gpu::last_error());
            let err_m1 = rel_rms(&out_after, &out_before, "M-1 graph invalidation");
            eprintln!("phase2_2 M-1 graph invalidation before/after finalize rel_rms={err_m1:.4e}");
            assert!(err_m1 < 1e-5, "M-1: stale pre-finalize graph replayed on K16 bytes! rel_rms={err_m1:.4e}");
        }

        // 6) Extreme-scale (>= 65408) non-NaN verification on K16 prefill (exercises MoeUnitK16<12/13/14> saturated F32 fallback).
        for &(label, gu_kind, dn_kind) in &[("Q4_K/Q6_K extreme", 12u32, 14u32), ("Q5_K/Q5_K extreme", 13u32, 13u32)] {
            let bank_gate = make_kquant(&mut seed, gu_kind, experts * w, h, true);
            let bank_up = make_kquant(&mut seed, gu_kind, experts * w, h, true);
            let bank_down = make_kquant(&mut seed, dn_kind, experts * h, w, true);
            let moe_ops = [
                Operand::bytes("p22e.bg", &bank_gate, gu_kind, (experts * w) as u64, h as u64),
                Operand::bytes("p22e.bu", &bank_up, gu_kind, (experts * w) as u64, h as u64),
                Operand::bytes("p22e.bd", &bank_down, dn_kind, (experts * h) as u64, w as u64),
                Operand::bytes("p22e.sg", &sh_gu, 8, w as u64, h as u64),
                Operand::bytes("p22e.su", &sh_gu, 8, w as u64, h as u64),
                Operand::bytes("p22e.sd", &sh_dn, 8, h as u64, w as u64),
                Operand::bytes("p22e.rt", &router_bf16, 30, experts as u64, h as u64),
                Operand::bytes("p22e.mx", &mix_bf16, 30, 1, h as u64),
            ];
            let _g = EnvGuard::set("STRAYDOG_EXPERT_K16", "1");
            let mut b = Backend::new(0, budget).unwrap();
            b.set_shape(shape).unwrap();
            b.wide_q8_decode().unwrap();
            b.configure_gemm(2, true).unwrap();
            b.reserve_model_state_ex(256, &[0], 16, false, false).unwrap();
            b.register_resident_moe("blk.0.", &moe_ops, experts as u64, 0, experts as u64, true, false).unwrap();
            b.experts_finalize().unwrap();
            b.register_decoder_layer(0, &layer_ops, 256).unwrap();
            let out = b.prefill_layers(0, 1, Some(&rows_in[..16 * s]), 0, 16, 16).unwrap();
            assert!(out.iter().all(|v| v.is_finite()), "{label}: K16 prefill produced NaN/Inf on extreme scales");
        }
        eprintln!("phase2_2_moe_marlin_k16_decode_e2_prefill_and_fallbacks: ALL PASS");
    }

    #[test]
    fn phase2_3_dense_marlin_k16_and_cuda_q8_soa_zero_ulp() {
        // Exercises Phase 2-3 Dense Marlin-K16 (Q4_K/Q5_K/Q6_K, HIP + CUDA) and CUDA Q8_0 16-row SoA:
        // - Tier 0 0-ULP: V=1 == V=2..4 == V=5..64 (zero-LDS gemv_q8_wmma) == native AoS across shapes/LANES
        // - STRAYDOG_Q8_WMMA=0 4-vector chunked fallback 0-ULP & STRAYDOG_DENSE_K16=0 no-op
        // - Mixed layout list (K16 + native same kind), diff_input list, 16-row slice, and misaligned fail-closed
        // - Q6_K Marlin-K16 draft_vocabulary (draft_gather_rows_q6k_k16_soa)
        // - CUDA Q8_0 16-row SoA: V=1..64 Tier 0 0-ULP vs native AoS + sd_op_linear_relu2 parity
        use crate::ops::Linear;
        crate::gpu::load_iq_tables().unwrap();

        let make_dense = |seed: &mut u64, kind: u32, rows: usize, cols: usize| -> Vec<u8> {
            let (per, bb) = match kind {
                8 => (32usize, 34usize),
                12 => (256, 144),
                13 => (256, 176),
                14 => (256, 210),
                _ => unreachable!(),
            };
            let mut out = vec![0u8; rows * (cols / per) * bb];
            for blk in out.chunks_exact_mut(bb) {
                for b in blk.iter_mut() {
                    *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    *b = (*seed >> 56) as u8;
                }
                match kind {
                    8 => blk[0..2].copy_from_slice(&0x2400u16.to_le_bytes()),
                    12 | 13 => {
                        blk[0..2].copy_from_slice(&0x2000u16.to_le_bytes());
                        blk[2..4].copy_from_slice(&0x1c00u16.to_le_bytes());
                    }
                    14 => blk[208..210].copy_from_slice(&0x2000u16.to_le_bytes()),
                    _ => unreachable!(),
                }
            }
            out
        };

        let assert_zero_ulp = |got: &[f32], expected: &[f32], what: &str| {
            assert_eq!(got.len(), expected.len(), "{what}: length mismatch");
            for (i, (&a, &b)) in got.iter().zip(expected.iter()).enumerate() {
                assert!(a.is_finite() && b.is_finite(), "{what}: non-finite at {i}: a={a} b={b}");
                assert_eq!(a.to_bits(), b.to_bits(), "{what}: ULP mismatch at {i}: got={a} (0x{:08x}) expected={b} (0x{:08x})", a.to_bits(), b.to_bits());
            }
        };

        let mut seed = 0x2027_0223_dead_beefu64;
        let max_v = 64usize;
        let max_cols = 2048usize;
        let x_host: Vec<f32> = (0..max_v * max_cols)
            .map(|i| (((i.wrapping_mul(41) ^ (i >> 2)) % 31) as f32 - 15.0) * 0.03125)
            .collect();

        // 1) Dense Marlin-K16 (Q4_K / Q5_K / Q6_K) with WMMA ENABLED (wide_q8_wmma_decode -> q8_wmma=true!)
        //    across V = 1..16 (V=1..4 scalar K16 + V=5..16 zero-LDS gemv_q8_wmma_soa) and multiple LANES shapes.
        {
            let _g = EnvGuard::set("STRAYDOG_DENSE_K16", "1");
            let mut gpu = Backend::new(0, 512 << 20).unwrap();
            gpu.set_shape(crate::shape::QWEN4).unwrap();
            gpu.wide_q8_wmma_decode().unwrap();
            let scratch = gpu.buffer(64 << 20).unwrap();
            let x_buf = gpu.buffer((x_host.len() * 4) as u64).unwrap();
            gpu.write_buffer(&x_buf, 0, &x_host).unwrap();

            for &(label, kind) in &[("Q4_K", 12u32), ("Q5_K", 13u32), ("Q6_K", 14u32)] {
                for &(rows, cols) in &[(64usize, 2048usize), (512, 1024), (1024, 2048)] {
                    let raw = make_dense(&mut seed, kind, rows, cols);
                    let w_nat = gpu.upload_bytes(&raw).unwrap();
                    let w_k16 = gpu.upload_bytes(&raw).unwrap();
                    let ok = gpu.repack_kquant_soa(&w_k16, kind, rows as u64, cols as u64).unwrap();
                    assert!(ok, "{label} ({rows}x{cols}): repack_kquant_soa must succeed");
                    // Idempotent second call must return true.
                    assert!(gpu.repack_kquant_soa(&w_k16, kind, rows as u64, cols as u64).unwrap());

                    let out_nat = gpu.buffer((16 * rows * 4) as u64).unwrap();
                    let out_k16 = gpu.buffer((16 * rows * 4) as u64).unwrap();

                    // Verify V=1..4 (scalar K16) AND V=5..16 (zero-LDS gemv_q8_wmma_soa) match native AoS 0-ULP!
                    for &v in &[1usize, 2, 3, 4, 5, 8, 12, 16] {
                        let it_nat = Linear { weights: w_nat, kind, rows: rows as u64, cols: cols as u64, first_row: 0, input: x_buf.base(), output: out_nat.base() };
                        let it_k16 = Linear { weights: w_k16, kind, rows: rows as u64, cols: cols as u64, first_row: 0, input: x_buf.base(), output: out_k16.base() };
                        gpu.linears(&[it_nat], v as u64, cols as u64, rows as u64, &scratch).unwrap();
                        gpu.linears(&[it_k16], v as u64, cols as u64, rows as u64, &scratch).unwrap();
                        let mut got_nat = vec![0f32; v * rows];
                        let mut got_k16 = vec![0f32; v * rows];
                        gpu.read_buffer(&out_nat, 0, &mut got_nat).unwrap();
                        gpu.read_buffer(&out_k16, 0, &mut got_k16).unwrap();
                        assert_zero_ulp(&got_k16, &got_nat, &format!("{label} ({rows}x{cols}) V={v} WMMA K16 vs AoS"));
                    }

                    // M-3 regression: sd_op_linear (single op, steps=1) must use K16 GEMV directly without needing scratch.
                    if rows == 64 && cols == 2048 {
                        let rc_lin = unsafe {
                            ffi::sd_op_linear(
                                gpu.handle(), w_k16.base(), kind as i32, rows as u64, cols as u64, 0,
                                x_buf.base().cast(), cols as u64, 1, out_k16.base().cast(), rows as u64,
                                std::ptr::null_mut(), 0,
                            )
                        };
                        assert_eq!(rc_lin, 0, "{label}: sd_op_linear(steps=1, null scratch) must succeed via K16 GEMV: {}", straydog_gpu::last_error());
                        let mut got_lin = vec![0f32; rows];
                        let mut ref_lin = vec![0f32; rows];
                        gpu.read_buffer(&out_k16, 0, &mut got_lin).unwrap();
                        let it_nat = Linear { weights: w_nat, kind, rows: rows as u64, cols: cols as u64, first_row: 0, input: x_buf.base(), output: out_nat.base() };
                        gpu.linears(&[it_nat], 1, cols as u64, rows as u64, &scratch).unwrap();
                        gpu.read_buffer(&out_nat, 0, &mut ref_lin).unwrap();
                        assert_zero_ulp(&got_lin, &ref_lin, &format!("{label} M-3 sd_op_linear(steps=1) K16 vs AoS"));
                    }

                    // 16-row slice (first_row=16, rows=32) at V=4 and V=12 -> 0-ULP!
                    for &v in &[4usize, 12] {
                        let it_nat = Linear { weights: w_nat, kind, rows: 32, cols: cols as u64, first_row: 16, input: x_buf.base(), output: out_nat.base() };
                        let it_k16 = Linear { weights: w_k16, kind, rows: 32, cols: cols as u64, first_row: 16, input: x_buf.base(), output: out_k16.base() };
                        gpu.linears(&[it_nat], v as u64, cols as u64, 32, &scratch).unwrap();
                        gpu.linears(&[it_k16], v as u64, cols as u64, 32, &scratch).unwrap();
                        let mut got_nat = vec![0f32; v * 32];
                        let mut got_k16 = vec![0f32; v * 32];
                        gpu.read_buffer(&out_nat, 0, &mut got_nat).unwrap();
                        gpu.read_buffer(&out_k16, 0, &mut got_k16).unwrap();
                        assert_zero_ulp(&got_k16, &got_nat, &format!("{label} ({rows}x{cols}) slice V={v}"));
                    }

                    // Mixed layout list ([K16, native] same kind) & diff_input list ([K16 @ x0, K16 @ x1]) at V=4 and V=12!
                    if rows == 64 && cols == 2048 {
                        let out_mix = gpu.buffer((12 * 2 * rows * 4) as u64).unwrap();
                        let out_ref = gpu.buffer((12 * 2 * rows * 4) as u64).unwrap();
                        for &v in &[4usize, 12] {
                            let mix_items = [
                                Linear { weights: w_k16, kind, rows: rows as u64, cols: cols as u64, first_row: 0, input: x_buf.base(), output: out_mix.base() },
                                Linear { weights: w_nat, kind, rows: rows as u64, cols: cols as u64, first_row: 0, input: x_buf.base(), output: unsafe { out_mix.base().add(rows * 4) } },
                            ];
                            let ref_items = [
                                Linear { weights: w_nat, kind, rows: rows as u64, cols: cols as u64, first_row: 0, input: x_buf.base(), output: out_ref.base() },
                                Linear { weights: w_nat, kind, rows: rows as u64, cols: cols as u64, first_row: 0, input: x_buf.base(), output: unsafe { out_ref.base().add(rows * 4) } },
                            ];
                            gpu.linears(&mix_items, v as u64, cols as u64, (2 * rows) as u64, &scratch).unwrap();
                            gpu.linears(&ref_items, v as u64, cols as u64, (2 * rows) as u64, &scratch).unwrap();
                            let mut gm = vec![0f32; v * 2 * rows];
                            let mut gr = vec![0f32; v * 2 * rows];
                            gpu.read_buffer(&out_mix, 0, &mut gm).unwrap();
                            gpu.read_buffer(&out_ref, 0, &mut gr).unwrap();
                            assert_zero_ulp(&gm, &gr, &format!("{label} mixed K16+native list V={v}"));

                            // diff_input list (second item reads x + 16*cols floats offset)
                            let x_alt = unsafe { x_buf.base().add(16 * cols * 4) };
                            let diff_k16 = [
                                Linear { weights: w_k16, kind, rows: rows as u64, cols: cols as u64, first_row: 0, input: x_buf.base(), output: out_mix.base() },
                                Linear { weights: w_k16, kind, rows: rows as u64, cols: cols as u64, first_row: 0, input: x_alt, output: unsafe { out_mix.base().add(rows * 4) } },
                            ];
                            let diff_nat = [
                                Linear { weights: w_nat, kind, rows: rows as u64, cols: cols as u64, first_row: 0, input: x_buf.base(), output: out_ref.base() },
                                Linear { weights: w_nat, kind, rows: rows as u64, cols: cols as u64, first_row: 0, input: x_alt, output: unsafe { out_ref.base().add(rows * 4) } },
                            ];
                            gpu.linears(&diff_k16, v as u64, cols as u64, (2 * rows) as u64, &scratch).unwrap();
                            gpu.linears(&diff_nat, v as u64, cols as u64, (2 * rows) as u64, &scratch).unwrap();
                            gpu.read_buffer(&out_mix, 0, &mut gm).unwrap();
                            gpu.read_buffer(&out_ref, 0, &mut gr).unwrap();
                            assert_zero_ulp(&gm, &gr, &format!("{label} diff_input K16 list V={v}"));
                        }
                        gpu.release_buffer(out_mix).unwrap();
                        gpu.release_buffer(out_ref).unwrap();

                        // Misaligned first_row=1 must fail closed!
                        let bad_it = Linear { weights: w_k16, kind, rows: 16, cols: cols as u64, first_row: 1, input: x_buf.base(), output: out_k16.base() };
                        assert!(gpu.linears(&[bad_it], 1, cols as u64, 16, &scratch).is_err(), "{label}: misaligned K16 slice must fail closed");
                    }

                    gpu.release_buffer(out_nat).unwrap();
                    gpu.release_buffer(out_k16).unwrap();
                    gpu.release_buffer(w_nat).unwrap();
                    gpu.release_buffer(w_k16).unwrap();
                }
                eprintln!("phase2_3 Dense Marlin-K16 {label}: Tier 0 0-ULP PASS across V=1..64 & shapes");
            }

            // STRAYDOG_DENSE_K16=0 must be a clean no-op.
            {
                let _g0 = EnvGuard::set("STRAYDOG_DENSE_K16", "0");
                let raw = make_dense(&mut seed, 14, 64, 2048);
                let wb = gpu.upload_bytes(&raw).unwrap();
                assert!(!gpu.repack_kquant_soa(&wb, 14, 64, 2048).unwrap(), "STRAYDOG_DENSE_K16=0 must skip repack");
                gpu.release_buffer(wb).unwrap();
            }

            // M-4: Q6_K Marlin-K16 draft_vocabulary (draft_gather_rows_q6k_k16_soa) end-to-end logit verification:
            // Run dflash2_head on Q6_K K16 head + gathered native extras vs native Q6_K head + extras -> exact 0-ULP!
            {
                let shape = crate::shape::QWEN4;
                let dr = crate::dflash2::QWEN4;
                let hidden = dr.hidden;
                let vocab = 256usize;
                let feat = dr.target_feature_dim();
                let q_dim = dr.q_dim();
                let kv_dim = dr.kv_dim();
                let inter = dr.intermediate;
                let conv_proj = dr.conv_proj_dim();
                let b_fc = make_dense(&mut seed, 8, hidden, feat);
                let b_hnorm = bytemuck_bytes(&vec![1.0f32; hidden]).to_vec();
                let b_norm = bytemuck_bytes(&vec![1.0f32; hidden]).to_vec();
                let b_hproj = make_dense(&mut seed, 8, 256, hidden);
                let b_cbase = bytemuck_bytes(&vec![0.0f32; 4 * hidden]).to_vec();
                let b_kproj = make_dense(&mut seed, 8, conv_proj, hidden);
                let b_q = make_dense(&mut seed, 8, q_dim, hidden);
                let b_k = make_dense(&mut seed, 8, kv_dim, hidden);
                let b_v = make_dense(&mut seed, 8, kv_dim, hidden);
                let b_o = make_dense(&mut seed, 8, hidden, q_dim);
                let b_qknorm = bytemuck_bytes(&vec![1.0f32; 128]).to_vec();
                let b_gate = make_dense(&mut seed, 8, inter, hidden);
                let b_down = make_dense(&mut seed, 8, hidden, inter);
                let head_raw = make_dense(&mut seed, 14, vocab, hidden);
                let tap: Vec<f32> = (0..4 * feat).map(|i| (((i * 11 + 3) % 23) as f32 - 11.0) * 0.03).collect();
                let noise: Vec<f32> = (0..4 * hidden).map(|i| (((i * 7 + 5) % 19) as f32 - 9.0) * 0.05).collect();
                let extras = [64u32, 95, 128, 255];

                let run_dv = |repack_head: bool| -> Vec<Vec<(u32, u32)>> {
                    let mut b = Backend::new(0, 512 << 20).unwrap();
                    b.set_shape(shape).unwrap();
                    b.wide_q8_wmma_decode().unwrap();
                    let op_fc = Operand::bytes("p23dv.fc", &b_fc, 8, hidden as u64, feat as u64);
                    let op_hnorm = Operand::bytes("p23dv.hnorm", &b_hnorm, 0, 1, hidden as u64);
                    let op_norm = Operand::bytes("p23dv.norm", &b_norm, 0, 1, hidden as u64);
                    let op_hproj = Operand::bytes("p23dv.hproj", &b_hproj, 8, 256, hidden as u64);
                    let op_cbase = Operand::bytes("p23dv.cbase", &b_cbase, 0, 1, (4 * hidden) as u64);
                    let op_kproj = Operand::bytes("p23dv.kproj", &b_kproj, 8, conv_proj as u64, hidden as u64);
                    let op_q = Operand::bytes("p23dv.q", &b_q, 8, q_dim as u64, hidden as u64);
                    let op_k = Operand::bytes("p23dv.k", &b_k, 8, kv_dim as u64, hidden as u64);
                    let op_v = Operand::bytes("p23dv.v", &b_v, 8, kv_dim as u64, hidden as u64);
                    let op_o = Operand::bytes("p23dv.o", &b_o, 8, hidden as u64, q_dim as u64);
                    let op_qknorm = Operand::bytes("p23dv.qknorm", &b_qknorm, 0, 1, 128);
                    let op_gate = Operand::bytes("p23dv.gate", &b_gate, 8, inter as u64, hidden as u64);
                    let op_down = Operand::bytes("p23dv.down", &b_down, 8, hidden as u64, inter as u64);
                    let head_op = Operand::bytes("p23dv.head", &head_raw, 14, vocab as u64, hidden as u64);
                    let mut ops = Vec::with_capacity(crate::gpu::DFLASH2_GPU_OPERANDS);
                    ops.extend([op_fc, op_hnorm.clone(), op_norm, op_hproj]);
                    for _ in 0..crate::dflash2::LAYERS {
                        ops.extend([
                            op_hnorm.clone(), op_cbase.clone(), op_kproj.clone(),
                            op_q.clone(), op_k.clone(), op_v.clone(), op_o.clone(),
                            op_qknorm.clone(), op_qknorm.clone(),
                            op_hnorm.clone(), op_cbase.clone(), op_kproj.clone(),
                            op_gate.clone(), op_gate.clone(), op_down.clone(),
                        ]);
                    }
                    b.dflash2_create(&ops).unwrap();
                    b.pin(std::slice::from_ref(&head_op)).unwrap();
                    if repack_head {
                        assert_eq!(b.repack_kquant_soa_key("p23dv.head").unwrap(), Some(true));
                    }
                    b.draft_vocabulary(&head_op, 48, &extras, true).unwrap();
                    let (vr, ve, _) = b.draft_vocabulary_info(vocab as u64, 32).unwrap();
                    assert_eq!((vr, ve), (48, extras.len() as u64));
                    b.dflash2_ingest_host(&tap, 0, 4).unwrap();
                    b.dflash2_draft(4, 4, &noise, false).unwrap();
                    // top=52 covers ALL 48 K16 prefix rows + ALL 4 gathered native extra rows!
                    let top = b.dflash2_head(&head_op, 3, 52, None).unwrap();
                    top.into_iter().map(|row| row.into_iter().map(|(s, t)| (s.to_bits(), t)).collect()).collect()
                };
                let got_k16 = run_dv(true);
                let ref_nat = run_dv(false);
                assert_eq!(got_k16, ref_nat, "Q6_K K16 draft_vocabulary + dflash2_head must match native 0-ULP");
                for row in &got_k16 {
                    for &tok in &extras {
                        assert!(row.iter().any(|&(_, t)| t == tok), "extra token {tok} missing from dflash2_head output");
                    }
                }
                eprintln!("phase2_3 Q6_K Marlin-K16 draft_vocabulary + dflash2_head 0-ULP: PASS");
            }

            gpu.release_buffer(x_buf).unwrap();
            gpu.release_buffer(scratch).unwrap();
        }

        // 2) q8_wmma=false (wide_q8_decode) 4-vector chunked fallback (V=5, 6, 12) + H-2 regression (output_stride=0) -> 0-ULP!
        {
            let _gk = EnvGuard::set("STRAYDOG_DENSE_K16", "1");
            let mut gpu = Backend::new(0, 512 << 20).unwrap();
            gpu.set_shape(crate::shape::QWEN4).unwrap();
            gpu.wide_q8_decode().unwrap(); // q8_wmma == false -> exercises 4-vector chunked fallback!
            let scratch = gpu.buffer(64 << 20).unwrap();
            let x_buf = gpu.buffer((x_host.len() * 4) as u64).unwrap();
            gpu.write_buffer(&x_buf, 0, &x_host).unwrap();
            for &(label, kind) in &[("Q4_K", 12u32), ("Q6_K", 14u32), ("Q8_0", 8u32)] {
                let (rows, cols) = (64usize, 2048usize);
                let raw = make_dense(&mut seed, kind, rows, cols);
                let w_nat = gpu.upload_bytes(&raw).unwrap();
                let w_soa = gpu.upload_bytes(&raw).unwrap();
                let ok = if kind == 8 {
                    gpu.repack_q8_soa(&w_soa, rows as u64, cols as u64).unwrap()
                } else {
                    gpu.repack_kquant_soa(&w_soa, kind, rows as u64, cols as u64).unwrap()
                };
                assert!(ok, "{label}: repack failed in q8_wmma=false fallback test");
                let out_nat = gpu.buffer((12 * rows * 4) as u64).unwrap();
                let out_soa = gpu.buffer((12 * rows * 4) as u64).unwrap();
                // H-2 regression: output_stride = 0 with V = 6 (> 4 -> multi-chunk!) and q8_wmma = false!
                for &(v, out_stride) in &[(5usize, rows as u64), (6usize, 0u64), (12usize, rows as u64)] {
                    let it_nat = Linear { weights: w_nat, kind, rows: rows as u64, cols: cols as u64, first_row: 0, input: x_buf.base(), output: out_nat.base() };
                    let it_soa = Linear { weights: w_soa, kind, rows: rows as u64, cols: cols as u64, first_row: 0, input: x_buf.base(), output: out_soa.base() };
                    gpu.linears(&[it_nat], v as u64, cols as u64, out_stride, &scratch).unwrap();
                    gpu.linears(&[it_soa], v as u64, cols as u64, out_stride, &scratch).unwrap();
                    let mut gn = vec![0f32; v * rows];
                    let mut gs = vec![0f32; v * rows];
                    gpu.read_buffer(&out_nat, 0, &mut gn).unwrap();
                    gpu.read_buffer(&out_soa, 0, &mut gs).unwrap();
                    if kind != 8 || cfg!(feature = "cuda") {
                        assert_zero_ulp(&gs, &gn, &format!("{label} q8_wmma=false fallback V={v} out_stride={out_stride}"));
                    } else {
                        for (i, (&a, &b)) in gs.iter().zip(&gn).enumerate() {
                            assert!((a - b).abs() <= 1e-4 * b.abs().max(1.0), "{label} HIP Q8_0 V={v} out_stride={out_stride} mismatch at {i}: {a} vs {b}");
                        }
                    }
                }
                gpu.release_buffer(out_nat).unwrap();
                gpu.release_buffer(out_soa).unwrap();
                gpu.release_buffer(w_nat).unwrap();
                gpu.release_buffer(w_soa).unwrap();
            }
            eprintln!("phase2_3 q8_wmma=false 4-vec chunk fallback & H-2 (output_stride=0) regression: PASS");
            gpu.release_buffer(x_buf).unwrap();
            gpu.release_buffer(scratch).unwrap();
        }

        // 3) Q8_0 16-row SoA with WMMA ENABLED (wide_q8_wmma_decode -> zero-LDS gemv_q8_wmma_soa<8,2> on CUDA!)
        {
            let mut gpu = Backend::new(0, 512 << 20).unwrap();
            gpu.set_shape(crate::shape::QWEN4).unwrap();
            gpu.wide_q8_wmma_decode().unwrap();
            let scratch = gpu.buffer(64 << 20).unwrap();
            let x_buf = gpu.buffer((x_host.len() * 4) as u64).unwrap();
            gpu.write_buffer(&x_buf, 0, &x_host).unwrap();

            for &(rows, cols) in &[(64usize, 2048usize), (512, 1024)] {
                let raw = make_dense(&mut seed, 8, rows, cols);
                let w_nat = gpu.upload_bytes(&raw).unwrap();
                let w_soa = gpu.upload_bytes(&raw).unwrap();
                let repacked = gpu.repack_q8_soa(&w_soa, rows as u64, cols as u64).unwrap();
                assert!(repacked, "Q8_0 ({rows}x{cols}): repack_q8_soa must succeed on both CUDA and RDNA4 HIP");

                let out_nat = gpu.buffer((16 * rows * 4) as u64).unwrap();
                let out_soa = gpu.buffer((16 * rows * 4) as u64).unwrap();
                let mut ref_v1_soa = vec![0f32; 16 * rows];
                for t in 0..16 {
                    let x_t = unsafe { x_buf.base().add(t * cols * 4) };
                    let it = Linear { weights: w_soa, kind: 8, rows: rows as u64, cols: cols as u64, first_row: 0, input: x_t, output: out_soa.base() };
                    gpu.linears(&[it], 1, cols as u64, rows as u64, &scratch).unwrap();
                    gpu.read_buffer(&out_soa, 0, &mut ref_v1_soa[t * rows..(t + 1) * rows]).unwrap();
                }
                for &v in &[1usize, 2, 4, 5, 8, 12, 16] {
                    let it_nat = Linear { weights: w_nat, kind: 8, rows: rows as u64, cols: cols as u64, first_row: 0, input: x_buf.base(), output: out_nat.base() };
                    let it_soa = Linear { weights: w_soa, kind: 8, rows: rows as u64, cols: cols as u64, first_row: 0, input: x_buf.base(), output: out_soa.base() };
                    gpu.linears(&[it_nat], v as u64, cols as u64, rows as u64, &scratch).unwrap();
                    gpu.linears(&[it_soa], v as u64, cols as u64, rows as u64, &scratch).unwrap();
                    let mut gn = vec![0f32; v * rows];
                    let mut gs = vec![0f32; v * rows];
                    gpu.read_buffer(&out_nat, 0, &mut gn).unwrap();
                    gpu.read_buffer(&out_soa, 0, &mut gs).unwrap();
                    #[cfg(feature = "cuda")]
                    assert_zero_ulp(&gs, &gn, &format!("CUDA Q8_0 SoA ({rows}x{cols}) V={v} vs AoS"));
                    assert_zero_ulp(&gs, &ref_v1_soa[..v * rows], &format!("Q8_0 SoA ({rows}x{cols}) V={v} vs V=1"));
                }

                // sd_op_linear_relu2 on Q8_0 SoA (V=1 and V=4) matches clamped ReLU^2 of V=1 linear output.
                let clamp = 7.5f32;
                for &v in &[1usize, 4] {
                    let rc = unsafe {
                        ffi::sd_op_linear_relu2(
                            gpu.handle(),
                            w_soa.base(),
                            8,
                            rows as u64,
                            cols as u64,
                            x_buf.base().cast(),
                            cols as u64,
                            v as u64,
                            out_soa.base().cast(),
                            rows as u64,
                            clamp,
                        )
                    };
                    assert_eq!(rc, 0, "sd_op_linear_relu2 Q8_0 SoA ({rows}x{cols}) V={v} failed: {}", straydog_gpu::last_error());
                    let mut got = vec![0f32; v * rows];
                    gpu.read_buffer(&out_soa, 0, &mut got).unwrap();
                    for (i, (&g, &y)) in got.iter().zip(&ref_v1_soa[..v * rows]).enumerate() {
                        let exp = if y <= 0.0 { 0.0 } else { let c = clamp * (y / clamp).tanh(); c * c };
                        assert!((g - exp).abs() <= 1e-5 * exp.abs().max(1.0), "relu2 mismatch at {i}: got={g} exp={exp}");
                    }
                }

                // Misaligned first_row=1 on Q8_0 SoA must fail closed!
                let bad_it = Linear { weights: w_soa, kind: 8, rows: 16, cols: cols as u64, first_row: 1, input: x_buf.base(), output: out_soa.base() };
                assert!(gpu.linears(&[bad_it], 1, cols as u64, 16, &scratch).is_err(), "Q8_0 SoA misaligned slice must fail closed");

                gpu.release_buffer(out_nat).unwrap();
                gpu.release_buffer(out_soa).unwrap();
                gpu.release_buffer(w_nat).unwrap();
                gpu.release_buffer(w_soa).unwrap();
            }
            eprintln!("phase2_3 Q8_0 16-row SoA (V=1..64 + linear_relu2): PASS");
            gpu.release_buffer(x_buf).unwrap();
            gpu.release_buffer(scratch).unwrap();
        }

        // 4) Qwen4 E2 decoder_span auto-repack + gemv_qwen M_TILES=2..4 (V=1, 4, 20, 64) 0-ULP parity
        //    across Q4_K / Q5_K / Q6_K dense projections (exercises decoder_span.hpp auto-repack & gemv_q8_wide_try V>16).
        {
            let shape = crate::shape::QWEN4;
            let h = shape.hidden;
            let s = 4 * h;
            let r = shape.hc_rank;
            let w = shape.expert_width;
            let experts = 16usize;
            let ones_s = bytemuck_bytes(&vec![1.0f32; s]).to_vec();
            let hc_down_q = make_dense(&mut seed, 8, r, s);
            let hc_up_q = make_dense(&mut seed, 8, s, r);
            let hc_bias = bytemuck_bytes(&vec![0.25f32; 4 * s]).to_vec();
            let w_beta = vec![0u8; shape.delta_value_heads * h * 2];
            let w_alpha = vec![0u8; shape.delta_value_heads * h * 2];
            let conv_w = bytemuck_bytes(&vec![0.1f32; shape.delta_channels() * 4]).to_vec();
            let a_log = bytemuck_bytes(&vec![-1.0f32; shape.delta_value_heads]).to_vec();
            let dt_bias = bytemuck_bytes(&vec![0.0f32; shape.delta_value_heads]).to_vec();
            let d_norm = bytemuck_bytes(&vec![1.0f32; 128]).to_vec();
            let bank_gu = make_dense(&mut seed, 8, experts * w, h);
            let bank_dn = make_dense(&mut seed, 8, experts * h, w);
            let sh_gu = make_dense(&mut seed, 8, w, h);
            let sh_dn = make_dense(&mut seed, 8, h, w);
            let router_f32: Vec<f32> = (0..experts * h).map(|i| (((i * 29 + 3) % 17) as f32 - 8.0) * 0.015625).collect();
            let router_bf16 = super::narrow_bf16(bytemuck_bytes(&router_f32), "p23e2.rt").unwrap();
            let mix_bf16 = super::narrow_bf16(bytemuck_bytes(&vec![0.25f32; h]), "p23e2.mx").unwrap();
            let moe_ops = [
                Operand::bytes("p23e2.bg", &bank_gu, 8, (experts * w) as u64, h as u64),
                Operand::bytes("p23e2.bu", &bank_gu, 8, (experts * w) as u64, h as u64),
                Operand::bytes("p23e2.bd", &bank_dn, 8, (experts * h) as u64, w as u64),
                Operand::bytes("p23e2.sg", &sh_gu, 8, w as u64, h as u64),
                Operand::bytes("p23e2.su", &sh_gu, 8, w as u64, h as u64),
                Operand::bytes("p23e2.sd", &sh_dn, 8, h as u64, w as u64),
                Operand::bytes("p23e2.rt", &router_bf16, 30, experts as u64, h as u64),
                Operand::bytes("p23e2.mx", &mix_bf16, 30, 1, h as u64),
            ];
            let rows_e2: Vec<f32> = (0..64 * s).map(|i| (((i.wrapping_mul(37) ^ (i >> 3)) % 29) as f32 - 14.0) * 0.01).collect();

            for &(label, kind) in &[("Q4_K", 12u32), ("Q5_K", 13u32), ("Q6_K", 14u32), ("Q8_0", 8u32)] {
                let w_qkv = make_dense(&mut seed, kind, shape.delta_channels(), h);
                let w_gate = make_dense(&mut seed, kind, shape.delta_value_heads * 128, h);
                let w_out = make_dense(&mut seed, kind, h, shape.delta_value_heads * 128);
                let layer_ops = [
                    Operand::bytes("p23e2.hc_norm0", &ones_s, 0, 1, s as u64),
                    Operand::bytes("p23e2.hc_down0", &hc_down_q, 8, r as u64, s as u64),
                    Operand::bytes("p23e2.hc_up0", &hc_up_q, 8, s as u64, r as u64),
                    Operand::bytes("p23e2.hc_bias0", &hc_bias, 0, 4, s as u64),
                    Operand::bytes("p23e2.qkv", &w_qkv, kind, shape.delta_channels() as u64, h as u64),
                    Operand::bytes("p23e2.gate", &w_gate, kind, (shape.delta_value_heads * 128) as u64, h as u64),
                    Operand::bytes("p23e2.beta", &w_beta, 30, shape.delta_value_heads as u64, h as u64),
                    Operand::bytes("p23e2.alpha", &w_alpha, 30, shape.delta_value_heads as u64, h as u64),
                    Operand::bytes("p23e2.out", &w_out, kind, h as u64, (shape.delta_value_heads * 128) as u64),
                    Operand::bytes("p23e2.conv", &conv_w, 0, shape.delta_channels() as u64, 4),
                    Operand::bytes("p23e2.alog", &a_log, 0, 1, shape.delta_value_heads as u64),
                    Operand::bytes("p23e2.dtbias", &dt_bias, 0, 1, shape.delta_value_heads as u64),
                    Operand::bytes("p23e2.dnorm", &d_norm, 0, 1, 128),
                    Operand::bytes("p23e2.hc_norm1", &ones_s, 0, 1, s as u64),
                    Operand::bytes("p23e2.hc_down1", &hc_down_q, 8, r as u64, s as u64),
                    Operand::bytes("p23e2.hc_up1", &hc_up_q, 8, s as u64, r as u64),
                    Operand::bytes("p23e2.hc_bias1", &hc_bias, 0, 4, s as u64),
                ];
                let run_e2 = |k16_on: bool| -> Vec<Vec<f32>> {
                    let _g = EnvGuard::set("STRAYDOG_DENSE_K16", if k16_on { "1" } else { "0" });
                    let mut b = Backend::new(0, 512 << 20).unwrap();
                    b.set_shape(shape).unwrap();
                    b.wide_q8_wmma_decode().unwrap();
                    b.configure_gemm(2, true).unwrap();
                    b.reserve_model_state_ex(256, &[0], 64, false, false).unwrap();
                    b.register_resident_moe("blk.0.", &moe_ops, experts as u64, 0, experts as u64, true, false).unwrap();
                    b.register_decoder_layer(0, &layer_ops, 256).unwrap();
                    b.verify_reserve().unwrap();
                    let mut outs = Vec::new();
                    for &v in &[1usize, 4, 20, 64] {
                        outs.push(b.verify_span(0, 1, &rows_e2[..v * s], 0).unwrap());
                    }
                    outs
                };
                let outs_k16 = run_e2(true);
                let outs_nat = run_e2(false);
                for (idx, &v) in [1usize, 4, 20, 64].iter().enumerate() {
                    assert_zero_ulp(&outs_k16[idx], &outs_nat[idx], &format!("Qwen4 E2 decoder_span {label} V={v} SoA vs ref"));
                }
                eprintln!("phase2_3 Qwen4 E2 decoder_span {label} V=1,4,20,64 (M_TILES=2,4) 0-ULP: PASS");
            }
        }
        eprintln!("phase2_3_dense_marlin_k16_and_cuda_q8_soa_zero_ulp: ALL PASS");
    }
}
