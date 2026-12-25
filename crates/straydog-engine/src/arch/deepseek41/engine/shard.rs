//! Per-device shard initialization, dense weight placement, and primitive linear/norm ops.

use std::collections::HashMap;
use std::sync::Arc;
use crate::arch::Tensor;
use crate::experts::{DeviceExperts, Layout, Reader};
use crate::moe;
use super::super::Hparams;
use super::*;

impl Shard {
    pub(super) fn new(hp: &Hparams, settings: &Settings, device: usize, budget: u64, layout: Arc<Layout>, rows: Rows, parts: usize,
                      vision_arena: u64)
           -> Result<Shard> {
        let range = settings.layers.clone();
        let started = std::time::Instant::now();
        let mut gpu = Backend::new(device, budget)?;
        if std::env::var("DS41_FP16_CHECKS").is_ok_and(|value| value == "1") {
            gpu.enable_gemm_checks()?;
        }
        let initialized = started.elapsed().as_secs_f64();
        let scratch = gpu.buffer(settings.scratch_bytes)?;
        // (a prompt pass's attention weights expanded once a layer, not a batch: ATTENTION_ROWS)
        let expansions = if settings.half_gemm && settings.rows >= HALF_ROWS {
            let ring = gpu.buffer_unset(EXPANSIONS)?;
            gpu.keep_expansions_in(&ring)?;
            Some(ring)
        } else {
            None
        };
        // The normal four-token warm takes GEMV; move BLAS's lazy setup ahead of requests. Initialize both policies: batches below 32 still use F32.
        // Synthetic zero matrices touch no model, expert store or sequence state. Release
        // them before the long-lived buffers/cache are allocated (no residency change).
        let mut gemm_warm = [0.0; 2];
        if settings.half_gemm && settings.rows >= HALF_ROWS {
            let warming = std::time::Instant::now();
            let weights = gpu.buffer(256 * 256 * 4)?;
            let input = gpu.buffer(32 * 256 * 4)?;
            let output = gpu.buffer(32 * 256 * 4)?;
            let mut finished = [0.0f32];
            for (index, half) in [false, true].into_iter().enumerate() {
                let started = if index == 0 { warming } else { std::time::Instant::now() };
                gpu.linear_gemm(&weights, 0, 256, 256, 0, input.base(), 0, 32, output.base(), 0, &scratch, half)?;
                // This read waits for the stream; startup timing includes completed GPU work.
                gpu.read_buffer(&output, 0, &mut finished)?;
                gemm_warm[index] = started.elapsed().as_secs_f64();
            }
            for buffer in [weights, input, output] { gpu.release_buffer(buffer)?; }
        }
        let (b, hc, w) = (settings.batch, hp.hc, hp.width);
        // One table for every attention of this pass, before any graph records a pointer into it.
        if hp.rope_dims > 0 {
            gpu.attention_turns_reserve(b as u64, hp.rope_dims as u64)?;
        }
        let (r, k, ff) = (settings.rows.max(b), hp.experts_used, hp.expert_ff);
        // the buffers of every row for this device's own rows (a longer pass's in the arena)
        let own = OWN_ROWS.min(r);
        let ring = hp.window + b;
        let floats = |gpu: &mut Backend, count: usize| gpu.buffer((count.max(1) * 4) as u64);
        let halves = |gpu: &mut Backend, count: usize| gpu.buffer((count.max(1) * 2) as u64);
        let alloc_slot_state = |gpu: &mut Backend| -> Result<(BTreeMap<usize, Buffer>, BTreeMap<usize, SourceRows>)> {
            let rings = range
                .clone()
                .map(|layer| Ok((layer, floats(gpu, ring * hp.head_dim)?)))
                .collect::<Result<BTreeMap<_, _>>>()?;
            let mut sources = BTreeMap::new();
            for (layer, plan) in hp.layers.iter().enumerate().filter(|(layer, _)| range.contains(layer)) {
                if let Some(c) = plan.compressed.filter(|c| c.kv_source == layer) {
                    let groups = settings.context / c.ratio + 1;
                    sources.insert(layer, SourceRows {
                        rows: halves(gpu, groups * hp.head_dim)?,
                        keys: halves(gpu, groups * hp.index_dim)?,
                        tail_kv: floats(gpu, hp.head_dim)?,
                        tail_gate: floats(gpu, hp.head_dim)?,
                        pass_kv: floats(gpu, (VERIFY_ROWS + 1) * hp.head_dim)?,
                        pass_gate: floats(gpu, (VERIFY_ROWS + 1) * hp.head_dim)?,
                        mark_kv: floats(gpu, hp.head_dim)?,
                        mark_gate: floats(gpu, hp.head_dim)?,
                    });
                }
            }
            Ok((rings, sources))
        };
        let state_slots = settings.state_slots.max(1);
        gpu.charge(ledger::WORK);
        let (rings, sources) = alloc_slot_state(&mut gpu)?;
        let mut extra_slot_buffers = Vec::with_capacity(state_slots.saturating_sub(1));
        for _ in 1..state_slots {
            extra_slot_buffers.push(alloc_slot_state(&mut gpu)?);
        }
        gpu.charge(ledger::STATE);
        // A batch's new compressed rows and index keys in F32 before they are rounded into the state
        let staging = if sources.is_empty() { None } else { Some(floats(&mut gpu, (b + 2) * (hp.head_dim + hp.index_dim))?) };
        let identity: Vec<f32> = (0..r).flat_map(|_| (0..hc).map(|j| f32::from(u8::from(j == 0)))).collect();
        let all_rows: Vec<i32> = (0..b as i32).collect();
        let mut chosen = BTreeMap::new();
        let blocks = candidate_blocks(hp, range.clone())?;
        for (layer, plan) in hp.layers.iter().enumerate().filter(|(layer, _)| range.contains(layer)) {
            if plan.compressed.is_some_and(|c| c.index_source == layer) {
                chosen.insert(layer, floats(&mut gpu, own * hp.index_top_k)?);
            }
        }
        // with one device, no parts and no sums
        let split = if parts > 1 { own } else { 0 };
        // a wave's activations: at most the pass's routes and a wave's
        let routes = (own * k).min(r).max(own);
        // Four i32 vectors of a pass's own rows, contiguous so one upload fills them.
        let schedule_rows = own.max(1);
        let schedule = floats(&mut gpu, schedule_rows * 4)?;
        let segment = (schedule_rows * 4) as u64;
        let positions = schedule.slice(0, segment);
        let ring_rows = schedule.slice(segment, segment);
        let visible_1 = schedule.slice(segment * 2, segment);
        let visible_2 = schedule.slice(segment * 3, segment);
        let work = Work {
            stream: floats(&mut gpu, own * hc * w)?,
            stream2: floats(&mut gpu, own * hc * w)?,
            pre_a: floats(&mut gpu, own * hc)?,
            post_a: floats(&mut gpu, own * hc)?,
            comb_a: floats(&mut gpu, own * hc * hc)?,
            pre_f: [floats(&mut gpu, own * hc)?, floats(&mut gpu, own * hc)?],
            post_f: floats(&mut gpu, own * hc)?,
            comb_f: floats(&mut gpu, own * hc * hc)?,
            identity: floats(&mut gpu, r * hc)?,
            x: floats(&mut gpu, own * w)?,
            out: floats(&mut gpu, own * w)?,
            parts: [floats(&mut gpu, split * w)?, floats(&mut gpu, split * w)?],
            schedule,
            positions,
            ring_rows,
            visible: [floats(&mut gpu, own)?, visible_1, visible_2],
            chosen,
            candidates: floats(&mut gpu, own * blocks)?,
            ids: floats(&mut gpu, own * k + PREDICTED)?,
            weights: floats(&mut gpu, own * k)?,
            qr: floats(&mut gpu, b * hp.q_rank)?,
            qn: floats(&mut gpu, hp.q_rank)?,
            q: floats(&mut gpu, b * hp.heads * hp.head_dim)?,
            kv: floats(&mut gpu, b * hp.head_dim)?,
            attended: floats(&mut gpu, b * hp.heads * hp.head_dim)?,
            low: floats(&mut gpu, b * hp.out_groups * hp.out_rank)?,
            pool_kv: floats(&mut gpu, (b + 1) * hp.head_dim)?,
            pool_gate: floats(&mut gpu, (b + 1) * hp.head_dim)?,
            group_positions: floats(&mut gpu, b + 1)?,
            index_q: floats(&mut gpu, b * hp.index_heads * hp.index_dim)?,
            index_w: floats(&mut gpu, b * hp.index_heads)?,
            scores: gpu.buffer(score_bytes(b, settings.context))?,
            router: floats(&mut gpu, (b + 1) * hp.experts)?,
            all_rows: floats(&mut gpu, b)?,
            engram_rows: floats(&mut gpu, b * hp.engram_columns() * hp.engram.as_ref().map_or(1, |e| e.head_dim))?,
            engram_kv: floats(&mut gpu, b * (hc + 1) * w)?,
            // (and a part link status after the logits)
            head: floats(&mut gpu, if range.end == hp.layers.len() { VERIFY_ROWS * hp.vocabulary / parts + 1 } else { 1 })?,
            hc_workspace: floats(&mut gpu, b * w.div_ceil(64) * ((2 + hc) * hc + 2) + b)?,
            inbox: floats(&mut gpu, if parts == 2 { b * w } else { 0 })?,
            products: [floats(&mut gpu, SLOT_ROWS * (k + 1) * ff)?, floats(&mut gpu, SLOT_ROWS * (k + 1) * ff)?],
            product: floats(&mut gpu, SLOT_ROWS * (k + 1) * ff)?,
            hidden: floats(&mut gpu, SLOT_ROWS * k * ff)?,
            route_rows: floats(&mut gpu, own * k)?,
            route_weights: floats(&mut gpu, (own * k).max(PREDICTED))?,
            xe: floats(&mut gpu, own * w)?,
            gate: floats(&mut gpu, own * ff)?,
            up: floats(&mut gpu, own * ff)?,
            act: floats(&mut gpu, routes * ff)?,
            act_sum: floats(&mut gpu, if parts > 1 { routes } else { 0 } * ff)?,
            y: floats(&mut gpu, routes * w)?,
            xh: floats(&mut gpu, own * w / 2)?,
            ph: floats(&mut gpu, routes * ff / 2)?,
            ah: floats(&mut gpu, routes * ff / 2)?,
            by_row: floats(&mut gpu, BY_ROW_WAVES * (own + 1) + own * k)?,
            tables: gpu.buffer(SLOT_TABLE_BYTES)?,
            widths: (hc, w, k, hp.index_top_k, blocks),
        };
        gpu.write_buffer(&work.identity, 0, &identity)?;
        gpu.write_buffer(&work.all_rows, 0, &all_rows)?;
        let plain = frequencies(hp.rope_dims, &hp.rope);
        let compressed = frequencies(hp.rope_dims, &hp.compressed_rope);
        let plain_buffer = floats(&mut gpu, plain.len())?;
        gpu.write_buffer(&plain_buffer, 0, &plain)?;
        let compressed_buffer = floats(&mut gpu, compressed.len())?;
        gpu.write_buffer(&compressed_buffer, 0, &compressed)?;
        let building = std::time::Instant::now();
        let buffers = (building - started).as_secs_f64() - initialized - gemm_warm.iter().sum::<f64>();
        gpu.charge(ledger::WORK);
        let mut experts = DeviceExperts::new(&mut gpu, layout, Reader::shared(), settings.expert_slots * parts,
                                             settings.host_expert_bytes)?;
        let store = building.elapsed().as_secs_f64();
        gpu.charge(ledger::EXPERTS);
        let shape = RowShape {
            hc, w, k, ff, top_k: hp.index_top_k, chosen: work.chosen.keys().copied().collect(), blocks, split: parts > 1, capacity: r,
        };
        let arena_bytes = (if r > own { shape.bytes(r) } else { 0 }).max(vision_arena);
        let arena = if arena_bytes > 0 { Some(gpu.buffer(arena_bytes)?) } else { None };
        let arena_region = match arena {
            Some(arena) => Some(experts.lend_region(arena)?.0),
            None => None,
        };
        // The expansions' ring holds experts between prompt passes (paused until reclaimed by a multi-batch prompt).
        let expansion_region = match expansions {
            Some(ring) => {
                gpu.pause_expansions(true)?;
                Some(experts.lend_region(ring)?.0)
            }
            None => None,
        };
        // The tail of `scratch` past DECODE_SCRATCH (496 MiB/GPU on default 512 MiB scratch) holds
        // ~100 extra expert slots during decode/verify and is reclaimed only for prompt passes.
        let scratch_region = if scratch.bytes > DECODE_SCRATCH {
            Some(experts.lend_region(scratch.slice(DECODE_SCRATCH, scratch.bytes - DECODE_SCRATCH))?.0)
        } else {
            None
        };
        // The kv sources' compressed rows and index keys past each S1 slot's reach hold experts
        // too: every slot's full-length buffers are lent separately via `lend_region` so slots
        // never collide or fragment (Design §3.3 (A)).
        let lend_sources = |experts: &mut DeviceExperts, src: &BTreeMap<usize, SourceRows>| -> Result<Vec<StateRegion>> {
            let mut regions = Vec::new();
            for (&layer, rows) in src {
                let ratio = hp.layers[layer].compressed.map_or(1, |c| c.ratio);
                for (buffer, dim) in [(rows.rows, hp.head_dim), (rows.keys, hp.index_dim)] {
                    let (region, _) = experts.lend_region(buffer)?;
                    regions.push(StateRegion { region, ratio, row_bytes: (dim * 2) as u64, bytes: buffer.bytes, reclaimed: 0 });
                }
            }
            Ok(regions)
        };
        let state_regions = lend_sources(&mut experts, &sources)?;
        let mut inactive_slots: Vec<Option<ShardSlot>> = Vec::with_capacity(state_slots);
        inactive_slots.push(None);
        for (slot_rings, slot_sources) in extra_slot_buffers {
            let slot_regions = lend_sources(&mut experts, &slot_sources)?;
            inactive_slots.push(Some(ShardSlot {
                rings: slot_rings,
                sources: slot_sources,
                state_regions: slot_regions,
            }));
        }
        // The batch buffers are sized for ATTENTION_ROWS rows (the index scores for each row's groups of
        // the whole context), and a pass fills the first rows it has.
        let mut row_regions = Vec::new();
        for (buffer, by_groups) in [(work.scores, true), (work.q, false), (work.attended, false), (work.engram_kv, false),
                                    (work.low, false), (work.index_q, false)] {
            if buffer.bytes >= ROWS_LEAST {
                let (region, _) = experts.lend_region(buffer)?;
                row_regions.push(RowRegion { region, unit: if by_groups { 4 } else { buffer.bytes / b as u64 }, by_groups, bytes: buffer.bytes, reclaimed: 0 });
            }
        }
        let checks = match std::env::var_os("DS41_CHECK_SLOTS") {
            Some(_) => Some(SlotChecks { partials: gpu.buffer((CHECKS * 64 * 8) as u64)?, queued: Vec::new(), first: HashMap::new(), mismatches: 0 }),
            None => None,
        };
        Ok(Shard {
            startup: [initialized, buffers, store, gemm_warm[0], gemm_warm[1]],
            tap: None,
            checks,
            rows,
            gpu, dense: HashMap::new(), shared: HashMap::new(), scratch, rings, sources, inactive_slots, staging, plain: plain_buffer,
            compressed_rope: compressed_buffer, own: work.clone(), work, arena, shape, reclaimed: 0, arena_region, expansions, expansion_region,
            expansions_back: false, scratch_region, scratch_reclaimed: 0, state_regions, row_regions, experts,
            image_bias: None,
        })
    }

    /// This device's part of a resident tensor over `parts` devices (see [`divided`]), or all of it.
    pub(super) fn place(&mut self, part: usize, parts: usize, name: String, tensor: &Tensor<'_>) -> Result<()> {
        if parts == 1 || !divided(&name) {
            return self.upload(name, tensor.kind, tensor.dims.clone(), tensor.data);
        }
        // (rows: every dimension past the first; GGUFs that give wo_a as [cols, rank, groups] hold
        // its groups' rows one group after another, as [cols, groups x rank] does)
        let (cols, rows) = (tensor.dims[0], tensor.dims[1..].iter().product::<usize>().max(1));
        if name.ends_with(".attn_output_b.weight") {
            // its groups' columns: a part of every output
            let count = cols / parts;
            let data = columns(tensor.kind, rows, cols, tensor.data, part * count, count)?;
            self.upload(name, tensor.kind, vec![count, rows], &data)
        } else if name.ends_with(".attn_sinks.weight") {
            let count = cols / parts;
            self.upload(name, tensor.kind, vec![count], &tensor.data[part * count * 4..(part + 1) * count * 4])
        } else {
            // its rows: of q_b its heads, of wo_a its groups, of the head its tokens
            let (count, bytes) = (rows / parts, row_bytes(tensor.kind, cols)?);
            self.upload(name, tensor.kind, vec![cols, count], &tensor.data[part * count * bytes..(part + 1) * count * bytes])
        }
    }

    /// This device's rows of a layer's shared expert (gate, up and down) as a slot.
    pub(super) fn place_shared(&mut self, layer: usize, [gate, up, down]: &[Tensor<'_>; 3]) -> Result<()> {
        let rows = |tensor: &Tensor<'_>, (first, count): (usize, usize)| -> Result<Vec<u8>> {
            let bytes = row_bytes(tensor.kind, tensor.dims[0])?;
            Ok(tensor.data[first * bytes..(first + count) * bytes].to_vec())
        };
        let pieces = [rows(gate, self.rows.ffn)?, rows(up, self.rows.ffn)?, rows(down, self.rows.hidden)?];
        let offsets = [0, pieces[0].len() as u64, (pieces[0].len() + pieces[1].len()) as u64];
        let buffer = self.gpu.upload_bytes(&pieces.concat())?;
        self.shared.insert(layer, Slot { buffer, offsets, kinds: [gate.kind, up.kind, down.kind] });
        Ok(())
    }

    /// A routed expert of a layer as this device's slots hold it (see [`moe::Shape`]).
    pub(super) fn expert_shape(&self, hp: &Hparams, gate_bytes: u64, down_bytes: u64, kinds: [u32; 3]) -> moe::Shape {
        moe::Shape { gate_bytes, down_bytes, kinds, width: hp.width, ffn: hp.expert_ff, ffn_rows: self.rows.ffn, hidden_rows: self.rows.hidden }
    }

    pub(super) fn dense(&self, name: &str) -> Result<Dense> {
        self.dense.get(name).cloned().ok_or_else(|| format!("tensor {name} is not resident"))
    }

    /// Currently accessible prefix of `scratch` (excluding the tail lent to the expert store).
    pub(super) fn active_scratch(&self) -> Buffer {
        if self.scratch_region.is_some() {
            self.scratch.slice(0, (DECODE_SCRATCH + self.scratch_reclaimed).min(self.scratch.bytes))
        } else {
            self.scratch
        }
    }

    pub(super) fn upload(&mut self, name: String, kind: u32, dims: Vec<usize>, data: &[u8]) -> Result<()> {
        let buffer = self.gpu.upload_bytes(data)?;
        self.dense.insert(name, Dense { buffer, kind, dims });
        Ok(())
    }

    /// out = W . input over `steps` rows (a whole resident 2D tensor).
    pub(super) fn linear(&mut self, name: &str, input: P, steps: usize, out: M) -> Result<()> {
        let weight = self.dense(name)?;
        let scratch = self.active_scratch();
        self.gpu.linear(&weight.buffer, weight.kind, weight.dims[1] as u64, weight.dims[0] as u64, 0, input, 0, steps as u64, out, 0,
                        &scratch)
    }

    /// [`Shard::linear`] of a row into this device's part of a part link's sum on `channel`, sent as
    /// it forms.
    pub(super) fn linear_send(&mut self, channel: u32, name: &str, input: P, steps: usize, out: M) -> Result<()> {
        let weight = self.dense(name)?;
        self.gpu.linear_send(channel, &weight.buffer, weight.kind, weight.dims[1] as u64, weight.dims[0] as u64, input, steps as u64, out)
    }

    pub(super) fn norm(&mut self, name: &str, x: M, rows: usize, width: usize, eps: f32) -> Result<()> {
        let weight = self.dense(name)?;
        self.gpu.rms_norm(x, &weight.buffer, rows as u64, width as u64, eps, x)
    }
}
