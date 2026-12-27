//! Forward/verify passes, layer execution, multi-GPU reduction, Engram prefetch, and rewind.

use crate::ops;
use super::super::Tensors;
use super::*;

impl<'a, T: Tensors> Engine<'a, T> {
    /// With several devices: every device's `out` = the sum of the devices' parts `part`, of `rows`
    /// rows from row `first`. (The experts' part is each device's columns, the others zero: only the
    /// others' columns cross the bus.)
    pub(super) fn sum_parts(&mut self, part: usize, first: usize, rows: usize) -> Result<()> {
        if self.shards.len() == 1 || rows == 0 {
            return Ok(());
        }
        let w = self.hp.width;
        let devices: Vec<&Backend> = self.shards.iter().map(|shard| &shard.gpu).collect();
        let outs: Vec<M> = self.shards.iter().map(|shard| shard.work.out.at(first * w)).collect();
        let parts: Vec<P> = self.shards.iter().map(|shard| shard.work.parts[part].at(first * w) as P).collect();
        if part == 1 {
            let firsts: Vec<u64> = self.shards.iter().map(|shard| shard.rows.hidden.0 as u64).collect();
            return ops::gather_owned(&devices, &outs, &parts, &firsts, rows as u64, self.shards[0].rows.hidden.1 as u64, w as u64);
        }
        ops::sum_devices(&devices, &outs, &parts, (rows * w) as u64)
    }

    /// [`Engine::sum_parts`] of the attention's part of the rows `first..first + rows` (a batch's), in two halves
    /// ([`ops::sum_devices_start`]): the copies run while the devices go on.
    pub(super) fn sum_parts_start(&mut self, first: usize, rows: usize) -> Result<()> {
        let w = self.hp.width;
        let devices: Vec<&Backend> = self.shards.iter().map(|shard| &shard.gpu).collect();
        let parts: Vec<P> = self.shards.iter().map(|shard| shard.work.parts[0].at(first * w) as P).collect();
        let inboxes: Vec<M> = self.shards.iter().map(|shard| shard.work.inbox.base()).collect();
        ops::sum_devices_start(&devices, &parts, &inboxes, (rows * w) as u64)
    }

    pub(super) fn sum_parts_finish(&mut self, first: usize, rows: usize) -> Result<()> {
        let w = self.hp.width;
        let devices: Vec<&Backend> = self.shards.iter().map(|shard| &shard.gpu).collect();
        let outs: Vec<M> = self.shards.iter().map(|shard| shard.work.out.at(first * w)).collect();
        let parts: Vec<P> = self.shards.iter().map(|shard| shard.work.parts[0].at(first * w) as P).collect();
        let inboxes: Vec<M> = self.shards.iter().map(|shard| shard.work.inbox.base()).collect();
        ops::sum_devices_finish(&devices, &outs, &parts, &inboxes, (rows * w) as u64)
    }

    /// An overlapped batch's (rows `attending..end`) way into the FFN once its attention's sum started: the sum's finish, the FFN's
    /// hyper-connection step and the router, as a batch of a pass without graphs takes them.
    pub(super) fn ffn_entry(&mut self, layer: usize, n: usize, attending: usize, end: usize, predict: bool) -> Result<()> {
        let hp = self.hp.clone();
        let attended = end - attending;
        self.sum_parts_finish(attending, attended)?;
        let publish = self.publishes(layer, n, predict);
        if publish {
            self.shards[0].gpu.route_mailbox_clear()?;
        }
        for shard in &mut self.shards {
            let work = shard.work.view(attending);
            hc_ffn(shard, &work, &hp, layer, attended, false)?;
        }
        self.mark("hyper-connections")?;
        for (index, shard) in self.shards.iter_mut().enumerate() {
            let work = shard.work.view(attending);
            router_ops(shard, &work, &hp, layer, attended, predict && index == 0, publish && index == 0)?;
        }
        self.route_images(layer, attending, end)?;
        self.mark("router")
    }

    pub(super) fn flush_peers(&self) -> Result<()> {
        #[cfg(feature = "cuda")]
        if self.shards.len() > 1 {
            let devices: Vec<&Backend> = self.shards.iter().map(|shard| &shard.gpu).collect();
            ops::flush_devices(&devices)?;
        }
        Ok(())
    }

    /// Where a device's share of a sublayer's output for a view's rows goes: `out` itself on one
    /// device, else its part.
    pub(super) fn target(&self, work: &Work, part: usize) -> M {
        if self.shards.len() == 1 { work.out.base() } else { work.parts[part].base() }
    }

    /// Advance the sequence over `tokens` (at most the rows of a pass); the logits after the last
    /// one. The engine runs every layer.
    pub fn forward(&mut self, tokens: &[u32]) -> Result<Vec<f32>> {
        self.pass(tokens)?.ok_or_else(|| "this DeepSeek-V4.1 engine runs only some of the layers".into())
    }

    /// Run this engine's layers over `tokens`: the first engine embeds them, a later one continues
    /// the stream handed over to it ([`Engine::hand_over`]); the last returns the logits after the
    /// last token.
    pub fn pass(&mut self, tokens: &[u32]) -> Result<Option<Vec<f32>>> {
        self.run(tokens, 1)
    }

    /// Verify `tokens` (at most [`Engine::verify_rows`], continuing the sequence): one pass
    /// computing every row in every layer, the logits after each token, one row after another, each
    /// bit for bit those of a pass of that token alone. [`Engine::rewind`] takes back the tokens not
    /// accepted. The engine runs every layer.
    pub fn verify(&mut self, tokens: &[u32]) -> Result<Vec<f32>> {
        self.verify_pass(tokens)?.ok_or_else(|| "this DeepSeek-V4.1 engine runs only some of the layers".into())
    }

    /// [`Engine::verify`]'s pass of this engine's layers ([`Engine::pass`] otherwise).
    pub fn verify_pass(&mut self, tokens: &[u32]) -> Result<Option<Vec<f32>>> {
        let n = tokens.len();
        // If `hold_prefill_arena` is active on tight VRAM, restore arena BEFORE `verify_rows()`
        // checks `pass_limit()` so a verify pass is never spuriously rejected (Phase 3 P2-3).
        if n > 0 {
            self.restore_arena_if_needed(n.saturating_mul(self.hp.experts_used), 0)?;
        }
        // (a pass of more than a sequence's first token has compressed rows, and the first token's
        // attention would run over a selection of none of them, its sums split otherwise than with
        // none: not bit for bit)
        if n == 0 || n > self.verify_rows() || (self.position == 0 && n > 1) {
            return Err(format!("a DeepSeek-V4.1 verify pass takes 1-{} tokens continuing a sequence", self.verify_rows()));
        }
        self.run(tokens, n)
    }

    /// Keep DSpark's target features on every device from now on (the hyper-connections are alike
    /// on all): each pass's last [`TAP_ROWS`] rows of [`TAP_LAYERS`]' inputs, read through
    /// [`Engine::beside`]. Call before the first pass (a recorded decode graph holds whether it taps).
    pub fn enable_tap(&mut self) -> Result<()> {
        let bytes = (TAP_ROWS * TAP_LAYERS.len() * self.hp.width * 4) as u64;
        for shard in &mut self.shards {
            if shard.tap.is_none() {
                shard.tap = Some(shard.gpu.buffer(bytes)?);
            }
        }
        Ok(())
    }

    /// What a drafter beside this engine uses on each device, in device order (after
    /// [`Engine::enable_tap`]): the device, its tap and its rows of the head.
    pub fn beside(&mut self) -> Result<Vec<Beside<'_>>> {
        let mut devices = Vec::with_capacity(self.shards.len());
        for (part, shard) in self.shards.iter_mut().enumerate() {
            let tap = shard.tap.ok_or("no DeepSeek-V4.1 feature tap (Engine::enable_tap)")?;
            let head = shard.dense("output.weight")?;
            let rows = head.dims[1];
            devices.push(Beside { gpu: &mut shard.gpu, tap, head: head.buffer, head_kind: head.kind, head_first: part * rows, head_rows: rows });
        }
        Ok(devices)
    }

    /// Most tokens a verify pass takes: at most [`VERIFY_ROWS`], in a batch, and as many as the
    /// stores hold every route's expert for at once. Several devices acquire a pass's experts in
    /// waves (experts_split), each wave's down summed apart: a verify pass's routes must fit one
    /// wave, or a row's down would be summed otherwise than decode sums it. One device acquires
    /// them all together (routed).
    pub fn verify_rows(&self) -> usize {
        // A verify pass fits all of a layer's routes in one wave (no same-layer second wave), so
        // every class only needs pass_limit() >= VERIFY_ROWS * experts_used rather than half-class wave_limit().
        let experts = self.shards.iter()
            .map(|shard| shard.experts.pass_limit().min(WAVE.max(VERIFY_ROWS * self.hp.experts_used)))
            .min().unwrap_or(0);
        VERIFY_ROWS.min(self.settings.batch).min(experts / self.hp.experts_used).max(1)
    }

    /// Stable E2 batch row cap computed per size class assuming any temporarily reclaimed prefill
    /// `arena`, `expansions`, and `scratch` tail regions are restored to the expert stores.
    pub fn e2_stable_verify_rows(&self) -> usize {
        let experts = self
            .shards
            .iter()
            .map(|shard| {
                let mut restorable = [0usize; 3];
                let mut count = 0usize;
                for reg in [shard.arena_region, shard.expansion_region, shard.scratch_region].into_iter().flatten() {
                    restorable[count] = reg;
                    count += 1;
                }
                shard
                    .experts
                    .pass_limit_with_restored_regions(&restorable[..count])
                    .min(WAVE.max(VERIFY_ROWS * self.hp.experts_used))
            })
            .min()
            .unwrap_or(0);
        VERIFY_ROWS.min(self.settings.batch).min(experts / self.hp.experts_used)
    }

    /// Reclaim S1 slot `slot`'s kv source buffers up to `tokens + STATE_AHEAD` (never shrinking
    /// active/held regions mid-batch prep).
    pub(super) fn reserve_state_for_slot(&mut self, slot: usize, tokens: usize) -> Result<()> {
        let active = self.active_slot;
        for shard in &mut self.shards {
            let regions = if slot == active {
                &mut shard.state_regions
            } else {
                &mut shard.inactive_slots[slot]
                    .as_mut()
                    .ok_or("DS41 E2 reserve_state target S1 shard slot missing")?
                    .state_regions
            };
            for state in regions {
                let reach = |t: usize| ((t / state.ratio + 1) as u64 * state.row_bytes).min(state.bytes);
                let need = reach(tokens + STATE_AHEAD);
                if need > state.reclaimed {
                    shard.experts.reclaim_region(&mut shard.gpu, state.region, need)?;
                    state.reclaimed = need;
                }
            }
        }
        Ok(())
    }

    /// Like [`Engine::reserve_rows`], sizing group-indexed `row_regions` (`work.scores`) to
    /// `max_end` across all slots participating in an E2 batch.
    pub(super) fn reserve_rows_at(&mut self, n: usize, max_end: usize) -> Result<()> {
        let batch = self.settings.batch;
        let rows = n.min(batch).max(VERIFY_ROWS.min(batch)) as u64;
        let groups = ((max_end + STATE_AHEAD).min(self.settings.context) / self.index_ratio + 1) as u64;
        for shard in &mut self.shards {
            for region in &mut shard.row_regions {
                let need = region.need(rows, groups);
                if need > region.reclaimed {
                    shard.experts.reclaim_region(&mut shard.gpu, region.region, need)?;
                } else if need < region.reclaimed {
                    let after = shard.gpu.mark(Stream::Compute)?;
                    shard.experts.restore_region(region.region, after, need);
                } else {
                    continue;
                }
                region.reclaimed = need;
            }
            if let Some(region) = shard.scratch_region {
                let lendable = shard.scratch.bytes.saturating_sub(DECODE_SCRATCH);
                let need = if n <= VERIFY_ROWS {
                    0
                } else if n <= OWN_ROWS {
                    SHORT_PROMPT_SCRATCH.saturating_sub(DECODE_SCRATCH).min(lendable)
                } else {
                    lendable
                };
                if need > shard.scratch_reclaimed {
                    shard.experts.reclaim_region(&mut shard.gpu, region, need)?;
                } else if need < shard.scratch_reclaimed {
                    let after = shard.gpu.mark(Stream::Compute)?;
                    shard.experts.restore_region(region, after, need);
                }
                shard.scratch_reclaimed = need;
            }
        }
        Ok(())
    }

    /// Each device's kv source buffers taken back from its expert store as far as a sequence of
    /// `tokens` reaches and [`STATE_AHEAD`] more, before a pass writes or reads them (between
    /// passes: no slot held); past [`STATE_KEEP`] more, a shorter sequence's, given back (their
    /// fills waiting for the work queued so far, the last to touch those bytes).
    pub(super) fn reserve_state(&mut self, tokens: usize) -> Result<()> {
        // (rows a pending checkpoint copy still reads are not given back)
        let kept = tokens.max(self.held);
        for shard in &mut self.shards {
            for state in &mut shard.state_regions {
                let reach = |tokens: usize| ((tokens / state.ratio + 1) as u64 * state.row_bytes).min(state.bytes);
                let need = reach(tokens + STATE_AHEAD);
                if need > state.reclaimed {
                    shard.experts.reclaim_region(&mut shard.gpu, state.region, need)?;
                    state.reclaimed = need;
                } else if reach(kept + STATE_KEEP) < state.reclaimed {
                    let keep = reach(kept + STATE_KEEP);
                    let after = shard.gpu.mark(Stream::Compute)?;
                    shard.experts.restore_region(state.region, after, keep);
                    state.reclaimed = keep;
                }
            }
        }
        Ok(())
    }

    /// Each device's batch buffers taken back from its expert store as far as a pass of `n` tokens fills
    /// them: the first rows of the queries, attended rows and the like, a row of the index scores for each
    /// of the groups the sequence reaches (and [`STATE_AHEAD`] tokens more); the rest stays with the store.
    /// Given back as far as a later pass needs less (between passes: no slot held; their fills wait for the work queued so far).
    pub(super) fn reserve_rows(&mut self, n: usize) -> Result<()> {
        let batch = self.settings.batch;
        let rows = n.min(batch).max(VERIFY_ROWS.min(batch)) as u64;
        let groups = ((self.position + n + STATE_AHEAD).min(self.settings.context) / self.index_ratio + 1) as u64;
        for shard in &mut self.shards {
            for region in &mut shard.row_regions {
                let need = region.need(rows, groups);
                if need > region.reclaimed {
                    shard.experts.reclaim_region(&mut shard.gpu, region.region, need)?;
                } else if need < region.reclaimed {
                    let after = shard.gpu.mark(Stream::Compute)?;
                    shard.experts.restore_region(region.region, after, need);
                } else {
                    continue;
                }
                region.reclaimed = need;
            }
            if let Some(region) = shard.scratch_region {
                let lendable = shard.scratch.bytes.saturating_sub(DECODE_SCRATCH);
                let need = if n <= VERIFY_ROWS {
                    0
                } else if n <= OWN_ROWS {
                    SHORT_PROMPT_SCRATCH.saturating_sub(DECODE_SCRATCH).min(lendable)
                } else {
                    lendable
                };
                if need > shard.scratch_reclaimed {
                    shard.experts.reclaim_region(&mut shard.gpu, region, need)?;
                } else if need < shard.scratch_reclaimed {
                    let after = shard.gpu.mark(Stream::Compute)?;
                    shard.experts.restore_region(region, after, need);
                }
                shard.scratch_reclaimed = need;
            }
        }
        Ok(())
    }

    /// Restore any reclaimed prefill `arena` on shards where holding is disabled or would drop
    /// `pass_limit` / `wave_limit` below the required thresholds for the upcoming pass (Phase 3 P2-3/P2-4).
    pub(super) fn restore_arena_if_needed(&mut self, min_pass_limit: usize, min_wave_limit: usize) -> Result<()> {
        for shard in &mut self.shards {
            let can_hold = self.hold_prefill_arena
                && shard.experts.pass_limit() >= min_pass_limit
                && (min_wave_limit == 0 || shard.experts.wave_limit() >= min_wave_limit);
            if !can_hold {
                if let Some(region) = shard.arena_region.filter(|_| shard.reclaimed > 0) {
                    let after = shard.gpu.mark(Stream::Compute)?;
                    shard.experts.restore_region(region, after, 0);
                    shard.reclaimed = 0;
                }
            }
        }
        Ok(())
    }

    /// Each device's buffers for a pass of `n`: its own for at most [`OWN_ROWS`] (the arena given
    /// back to its expert store, whose fills into it wait for the passes before), else the arena's,
    /// laid out for `n`, the store giving back the lent slots as far as they reach.
    pub(super) fn select_work(&mut self, n: usize) -> Result<()> {
        let split = self.shards.len() > 1;
        if n <= OWN_ROWS {
            let min_wave = if n > VERIFY_ROWS { WAVE } else { 0 };
            self.restore_arena_if_needed(VERIFY_ROWS * self.hp.experts_used, min_wave)?;
            for shard in &mut self.shards {
                shard.work = shard.own.clone();
            }
            return Ok(());
        }
        for shard in &mut self.shards {
            match shard.arena {
                Some(arena) => {
                    let work = shard.own.in_arena(arena, n, &shard.shape)?;
                    let reach = shard.shape.bytes(n);
                    if let Some(region) = shard.arena_region.filter(|_| reach > shard.reclaimed) {
                        shard.experts.reclaim_region(&mut shard.gpu, region, reach)?;
                        shard.reclaimed = reach;
                    }
                    // With several devices, each writes only its columns of an expert's gate, up and
                    // output and of the experts' part, the others zero: the arena held other passes'
                    // buffers and lent slots' experts.
                    if split {
                        for buffer in [work.gate, work.up, work.y, work.parts[1]] {
                            shard.gpu.zero(&buffer)?;
                        }
                    }
                    shard.work = work;
                }
                None => {
                    shard.work = shard.own.clone();
                }
            }
        }
        Ok(())
    }

    /// A pass over `tokens` whose last `outputs` rows leave it: on the last engine, the logits
    /// after each of those tokens, one row after another.
    pub(super) fn run(&mut self, tokens: &[u32], outputs: usize) -> Result<Option<Vec<f32>>> {
        let n = tokens.len();
        if n == 0 || n > self.settings.rows.max(self.settings.batch) || self.position + n > self.settings.context {
            return Err("DeepSeek-V4.1 forward exceeds the rows of a pass or the context".into());
        }
        // (DS41_PROFILE: a long pass's seconds and phases are logged when it ends)
        let pass_began = (n >= 256).then(|| (std::time::Instant::now(), self.profile.as_ref().map(|(_, phases)| phases.clone())));
        // A short prompt is a single pass, so there was no earlier next-pass prefetch.
        // Start its rows before allocating and uploading the stream, keeping the embedding
        // hints ahead of the deep Engram read queue as prefetch_ahead does for longer prompts.
        if n > 1 && self.hp.layers[self.settings.layers.clone()].iter().any(|plan| plan.engram.is_some()) {
            self.prefetch_ahead(tokens, tokens.len())?;
        }
        self.reserve_state(self.position + n)?;
        self.reserve_rows(n)?;
        self.select_work(n)?;
        self.stamp_pass(n, 0)?;
        // A prompt pass's projections take FP16 operands as its FFN's do: in F32, its attention's
        // alone held each device ~6 of a 10.7K-token prompt's 36 s (F32 GEMMs and their weights
        // expanded to F32, every 256 rows).
        let half = self.settings.half_gemm && n >= HALF_ROWS;
        // Only multi-batch prompt passes reuse per-layer FP16 expansions across batches; short
        // single-batch prompts (n <= batch) keep the 512 MiB expansion ring lent to the expert
        // store (paused on the device) so turn-to-turn hot decode experts are not evicted.
        let need_expansions = half && n > self.settings.batch;
        for shard in &mut self.shards {
            let (Some(region), Some(ring)) = (shard.expansion_region, shard.expansions) else { continue };
            if need_expansions && !shard.expansions_back {
                shard.experts.reclaim_region(&mut shard.gpu, region, ring.bytes)?;
                shard.gpu.pause_expansions(false)?;
                shard.gpu.forget_expansions()?;
                shard.expansions_back = true;
            } else if !need_expansions && shard.expansions_back {
                shard.gpu.pause_expansions(true)?;
                let after = shard.gpu.mark(Stream::Compute)?;
                shard.experts.restore_region(region, after, 0);
                shard.expansions_back = false;
            }
        }
        if self.half_policy != Some(half) {
            for shard in &self.shards {
                shard.gpu.configure_gemm(GEMM_MIN_BATCH, half)?;
            }
            self.half_policy = Some(half);
        }
        let hp = self.hp.clone();
        let (hc, w) = (hp.hc, hp.width);
        let range = self.settings.layers.clone();
        self.outputs = outputs;
        self.views.reset_token();
        // (a pass of several rows sums with a kernel: its parts' values, stored one by one into the
        // other's inbox as they form, cost more than the sum's launch saves)
        self.link_pass = self.linked && n == 1;
        if self.link_pass && std::mem::replace(&mut self.link_dirty, true) {
            self.shards[0].gpu.part_reset()?;
        }
        if self.linked && std::mem::replace(&mut self.sums_dirty, true) {
            self.shards[0].gpu.link_reset()?;
        }
        if let Some((since, _)) = self.profile.as_mut() {
            // another engine's pass ran since this one's last mark
            *since = std::time::Instant::now();
        }
        let start = self.position;
        // A pass of a few tokens can be taken back (Engine::rewind): the state from before it.
        let rewind = self.rewindable(n).then(|| Rewind {
            start,
            rows: n,
            sources: self.sources.iter().map(|(&layer, source)| (layer, (source.groups, source.tail))).collect(),
        });
        self.rewind = None;
        self.batch_rewinds.clear();
        self.captured = None;
        // (a pass over the captured position keeps the state there: its first `keep` tokens' as a pass of those would leave it)
        self.pass_keep = self.capture.filter(|&at| at > start && at < start + n).map(|at| at - start);
        let before = self.pass_keep.map(|keep| (Rewind {
            start,
            rows: n,
            sources: self.sources.iter().map(|(&layer, source)| (layer, (source.groups, source.tail))).collect(),
        }, keep));
        let (positions, ring_rows, visible1, visible2) = pass_schedule(start, n, self.ring);
        // The previous pass queued this one-token schedule behind its logit copy.
        let skip = n == 1 && self.primed.take() == Some(start);
        for shard in &mut self.shards {
            if !(skip && schedule_is_packed(&shard.work, positions.len())) {
                upload_rows(shard, &positions, &ring_rows, &visible1, &visible2)?;
            }
        }
        // The embeddings repeated into the hc copies, a slab of tokens at a time (in the buffer kept
        // between passes): a pass of 8192 tokens would take 540 MB of the host's memory at once, and
        // on a machine with its memory full of pinned experts that pushed out what other passes held.
        let mut stream = std::mem::take(&mut self.stream_rows);
        if range.start == 0 {
            const SLAB: usize = 1024;
            let began = std::time::Instant::now();
            let mut decoding = 0.0f64;
            let embed = self.tensors.tensor("token_embd.weight")?;
            let bytes = row_bytes(embed.kind, embed.dims[0])?;
            let (kind, data) = (embed.kind, embed.data);
            let mut row = Vec::with_capacity(w);
            // A long pass sends one copy of each row and repeats them on the devices: the copies are a quarter of the bytes
            // (7.5 GB over the two GPUs' buses for a 45K prompt's three batches, 3.6 s with the GPUs idle).
            let repeated = tokens.len() >= REPEATED_ROWS;
            for (slab, piece) in tokens.chunks(SLAB).enumerate().filter(|_| repeated) {
                let (first_token, decode_began) = (slab * SLAB, std::time::Instant::now());
                stream.resize(piece.len() * w, 0.0);
                stream.par_chunks_mut(w).zip(piece.par_iter()).try_for_each(|(row, &token)| {
                    if token >= vision::IMAGE_TOKEN {
                        return Ok(());
                    }
                    formats::decode_slice(kind, &data[token as usize * bytes..(token as usize + 1) * bytes], row)
                        .map_err(|error| format!("token {token}'s embedding: {error}"))
                })?;
                for (i, _) in piece.iter().enumerate().filter(|(_, &token)| token >= vision::IMAGE_TOKEN) {
                    let row = self.image_row(self.position + first_token + i)?;
                    stream[i * w..(i + 1) * w].copy_from_slice(row);
                }
                decoding += decode_began.elapsed().as_secs_f64();
                for shard in &mut self.shards {
                    shard.gpu.write_buffer(&shard.work.x, (first_token * w * 4) as u64, &stream)?;
                }
            }
            if repeated {
                for shard in &mut self.shards {
                    let work = &shard.work;
                    let (one, whole) = (work.x.base() as P, work.stream.base());
                    shard.gpu.repeat_rows(one, tokens.len() as u64, hc as u64, w as u64, whole)?;
                }
            }
            for (slab, piece) in tokens.chunks(SLAB).enumerate().filter(|_| !repeated) {
                let (first_token, decode_began) = (slab * SLAB, std::time::Instant::now());
                // (every value is written below: the slab's tokens' embeddings, or an image's rows)
                stream.resize(piece.len() * hc * w, 0.0);
                // each token's embedding repeated into its hc copies
                for (i, &token) in piece.iter().enumerate() {
                    if token >= vision::IMAGE_TOKEN {
                        continue;
                    }
                    row.clear();
                    formats::decode_into(kind, &data[token as usize * bytes..(token as usize + 1) * bytes], &mut row)?;
                    if row.len() != w {
                        return Err(format!("token {token}'s embedding has {} values, not {w}", row.len()));
                    }
                    stream[i * hc * w..(i + 1) * hc * w].chunks_exact_mut(w).for_each(|copy| copy.copy_from_slice(&row));
                }
                // (an image position's rows come from the encoder)
                for (i, _) in piece.iter().enumerate().filter(|(_, &token)| token >= vision::IMAGE_TOKEN) {
                    let row = self.image_row(self.position + first_token + i)?;
                    stream[i * hc * w..(i + 1) * hc * w].chunks_exact_mut(w).for_each(|copy| copy.copy_from_slice(row));
                }
                decoding += decode_began.elapsed().as_secs_f64();
                for shard in &mut self.shards {
                    shard.gpu.write_buffer(&shard.work.stream, (first_token * hc * w * 4) as u64, &stream)?;
                }
            }
            let total = began.elapsed().as_secs_f64();
            self.lap(&[("embedding: decode", decoding), ("embedding: upload", total - decoding)]);
        }
        self.stream_rows = stream;
        if n == 1 && hp.layers[range.clone()].iter().any(|plan| plan.engram.is_some()) {
            self.prefetch_engram(tokens, tokens.len())?;
        }
        self.mark("embedding: Engram reads")?;
        self.image_rows = vision::runs(tokens);
        if !self.image_rows.is_empty() {
            self.upload_image_bias()?;
        }
        self.mark("embedding")?;
        // A handed-over stream comes expanded, with the collapse coefficients of the layer before.
        let mut pre_previous = range.start.checked_sub(1).map(|layer| layer % 2);
        for layer in range.clone() {
            if n >= 256 {
                crate::progress::touch();
            }
            self.stamp(layer, n, Stamp::LayerStart)?;
            self.layer(layer, tokens, n, pre_previous, layer > range.start)?;
            self.stamp(layer, n, Stamp::LayerEnd)?;
            pre_previous = Some(layer % 2);
        }
        let last_layer = range.end - 1;
        let logits = if range.end < hp.layers.len() {
            // the rows the next engine's layers read
            let first = self.rows_of(last_layer, n).2;
            for shard in &mut self.shards {
                let work = shard.work.view(first);
                if self.link_pass {
                    shard.gpu.part_receive(EXPERTS, work.parts[1].base() as P, ((n - first) * w) as u64, work.out.base())?;
                }
                shard.gpu.hc_expand(work.out.base(), work.stream2.base(), work.post_f.base(), work.comb_f.base(), (n - first) as u64,
                                    hc as u64, w as u64, work.stream.base())?;
            }
            if self.link_pass {
                self.flush_peers()?;
                for shard in &mut self.shards {
                    if shard.gpu.part_failed()? {
                        return Err(VOID_PASS.into());
                    }
                }
            }
            None
        } else {
            // The output rows' expansions of the last FFN output, collapsed and normed for the head;
            // each device has its rows of the head.
            let (first, part_rows) = (n - outputs, hp.vocabulary / self.shards.len());
            let mut logits = vec![0f32; outputs * hp.vocabulary];
            let link = self.link_pass;
            for shard in &mut self.shards {
                let work = shard.work.clone();
                let pre = work.pre_f[last_layer % 2];
                let norm = shard.dense("output_norm.weight")?;
                let x = if link { work.parts[1] } else { work.out };
                let expand = (x.at(first * w) as P, work.stream2.at(first * hc * w) as P, work.post_f.at(first * hc) as P,
                              work.comb_f.at(first * hc * hc) as P);
                shard.gpu.hc_step(Some(expand), work.stream.at(first * hc * w), None, 0, 0.0, hp.norm_eps, pre.at(first * hc),
                                  norm.buffer.base(), outputs as u64, hc as u64, w as u64, &work.hc_workspace, work.x.base(),
                                  link.then_some(EXPERTS))?;
                shard.linear("output.weight", work.x.base(), outputs, work.head.base())?;
                if link {
                    // read with the logits, after them
                    shard.gpu.part_status(work.head.at(outputs * part_rows))?;
                } else if self.linked {
                    shard.gpu.link_status(work.head.at(outputs * part_rows))?;
                }
            }
            if link { self.flush_peers()?; }
            self.stamp_pass(n, 1)?;
            let mut failed = false;
            // One read outstanding per device (at most 1 MiB). Queue every device's copy
            // before waiting for any, so the second device's logits move while the first
            // wait runs. A longer read keeps the stream-synchronizing path.
            let read = outputs * part_rows + usize::from(link || self.linked);
            let bytes = (read * std::mem::size_of::<f32>()) as u64;
            let parallel = bytes > 0 && bytes <= 1 << 20;
            if parallel {
                for shard in &mut self.shards {
                    let head = shard.work.head;
                    shard.gpu.read_start(&head, 0, bytes)?;
                }
                // The next one-token schedule depends only on the position. Queue it on this stream
                // before the copy is waited for. The embedding still waits for the token.
                self.prime_next_row(start + n)?;
            }
            let mut rows = vec![0f32; read];
            for (part, shard) in self.shards.iter_mut().enumerate() {
                let head = shard.work.head;
                if parallel {
                    shard.gpu.read_finish(&mut rows)?;
                } else {
                    shard.gpu.read_buffer(&head, 0, &mut rows)?;
                }
                for row in 0..outputs {
                    let at = row * hp.vocabulary + part * part_rows;
                    logits[at..at + part_rows].copy_from_slice(&rows[row * part_rows..(row + 1) * part_rows]);
                }
                failed |= (link || self.linked) && rows[outputs * part_rows].to_bits() != 0;
            }
            if self.void_streak > 0 {
                self.void_streak -= 1;
                failed = true;
            }
            if let Some(left) = self.void_in.as_mut() {
                failed |= *left == 0;
                *left = left.saturating_sub(1);
                if failed {
                    self.void_in = None;
                }
            }
            if failed {
                return Err(VOID_PASS.into());
            }
            self.mark("head")?;
            Some(logits)
        };
        self.verify_slot_checks()?;
        self.read_stamps(range.clone(), n)?;
        if let (Some((began, Some(before))), Some((_, phases))) = (pass_began, self.profile.as_ref()) {
            let mut spent: Vec<(&str, f64)> = phases.iter().map(|(phase, seconds)| (*phase, seconds - before.get(phase).copied().unwrap_or(0.0)))
                .filter(|(phase, seconds)| *seconds >= 0.02 && !phase.ends_with("(count)")).collect();
            spent.sort_by(|a, b| b.1.total_cmp(&a.1));
            eprintln!("Straydog pass: {n} rows from position {}, {:.3} s: {}", self.position, began.elapsed().as_secs_f64(),
                      spent.iter().map(|(phase, seconds)| format!("{phase} {seconds:.2}")).collect::<Vec<_>>().join(", "));
        }
        if self.link_pass {
            self.link_dirty = false;
        }
        self.sums_dirty = false;
        if n <= VERIFY_ROWS {
            self.width_passes[n] = self.width_passes[n].saturating_add(1);
        }
        self.history.extend_from_slice(tokens);
        self.position += n;
        self.rewind = rewind;
        self.pass_keep = None;
        self.captured = before;
        Ok(logits)
    }

    /// Compare the pass's slot checksums (DS41_CHECK_SLOTS), reporting each mismatch.
    pub(super) fn verify_slot_checks(&mut self) -> Result<()> {
        let position = self.position;
        for (device, shard) in self.shards.iter_mut().enumerate() {
            let Some(checks) = shard.checks.as_mut() else { continue };
            if checks.queued.is_empty() {
                continue;
            }
            let mut partials = vec![0u64; checks.queued.len() * 64];
            shard.gpu.read_buffer(&checks.partials, 0, &mut partials)?;
            let mut before = HashMap::new();
            for (index, &(layer, expert, slot, after)) in checks.queued.iter().enumerate() {
                let sum = partials[index * 64..(index + 1) * 64].iter().fold(0u64, |total, &part| total.wrapping_add(part));
                let what = if after {
                    before.get(&(layer, expert, slot)).filter(|&&was| was != sum).map(|_| "changed while in use")
                } else {
                    before.insert((layer, expert, slot), sum);
                    match checks.first.get(&(layer, expert)) {
                        Some(&first) if first != sum => Some("differs from its first copy"),
                        Some(_) => None,
                        None => {
                            checks.first.insert((layer, expert), sum);
                            None
                        }
                    }
                };
                if let Some(what) = what {
                    checks.mismatches += 1;
                    eprintln!("DS41_CHECK_SLOTS: device {device}, the pass from position {position}: layer {layer} expert {expert} \
                               (slot {slot:#x}) {what}");
                }
            }
            checks.queued.clear();
        }
        Ok(())
    }

    /// Slot checksums that disagreed so far (DS41_CHECK_SLOTS).
    pub fn slot_mismatches(&self) -> u64 {
        self.shards.iter().filter_map(|shard| shard.checks.as_ref()).map(|checks| checks.mismatches).sum()
    }

    /// Queue the next one-token schedule behind the logit copy, when those buffers are the packed
    /// own-row schedule and another token fits. A longer pass uploads its own rows later.
    pub(super) fn prime_next_row(&mut self, next: usize) -> Result<()> {
        if next >= self.settings.context || self.shards.iter().any(|shard| !schedule_is_packed(&shard.work, 1)) {
            return Ok(());
        }
        let (positions, ring_rows, visible1, visible2) = pass_schedule(next, 1, self.ring);
        for shard in &mut self.shards {
            upload_rows(shard, &positions, &ring_rows, &visible1, &visible2)?;
        }
        self.primed = Some(next);
        Ok(())
    }

    /// [`Work::view`] calls the last pass did not make because a recorded graph replayed
    /// (DS41_COUNT_VIEWS). A decode token's graph of the attention skips two and its graph of the
    /// router skips one, per device; the count stays 0 when it is off.
    pub fn views_avoided(&self) -> u64 {
        self.views.skipped()
    }

    /// Whether a pass of `n` rows has the first device's router publish its routes (see `mailbox`):
    /// a fused router's, of a few rows, with no prediction behind them.
    pub(super) fn publishes(&self, layer: usize, n: usize, predict: bool) -> bool {
        !predict && n <= ROUTER_ROWS && self.image_rows.is_empty()
            && self.shards[0].dense.get(&name(layer, "ffn_gate_inp")).is_some_and(|router| router.kind == 0 || router.kind == 1 || router.kind == 30)
    }

    /// The routes of the layer's router on the first device: published, or read back (read_start).
    pub(super) fn take_routes(&mut self, published: bool, routes: &mut [i32]) -> Result<()> {
        if published { self.shards[0].gpu.route_mailbox_wait(routes) } else { self.shards[0].gpu.read_finish(routes) }
    }

    /// Whether a pass of `n` tokens can be taken back: at most [`VERIFY_ROWS`], in one batch.
    pub(super) fn rewindable(&self, n: usize) -> bool {
        n <= VERIFY_ROWS && n <= self.settings.batch
    }

    /// Take back the last pass but its first `keep` tokens: the sequence state as if only those had
    /// been fed. Only a pass of at most [`VERIFY_ROWS`] tokens can be, and only until the next pass
    /// or a reset. The window rings need nothing: a row of a token taken back sits where no later
    /// token's window reaches before it is written again; nor do the compressed rows and index
    /// keys beyond the groups kept, written before any pass reads them.
    pub fn rewind(&mut self, keep: usize) -> Result<()> {
        let rows = self.rewind.as_ref().ok_or("no pass of a few tokens to take back")?.rows;
        if keep > rows {
            return Err(format!("cannot keep {keep} tokens of a pass of {rows}"));
        }
        let point = self.rewind.take().ok_or("no pass of a few tokens to take back")?;
        let dim = self.hp.head_dim;
        self.position = point.start + keep;
        self.primed = None;
        self.history.truncate(self.history.len() - (point.rows - keep));
        for (layer, (groups, tail)) in point.sources {
            let source = self.sources.get_mut(&layer).ok_or("a kv source went missing")?;
            source.groups = groups + (tail + keep) / source.ratio;
            source.tail = (tail + keep) % source.ratio;
            // The row now waiting is the pass's compressor row `keep` (0: the one waiting before it,
            // where a pass of one token leaves it).
            if source.tail > 0 && keep < point.rows && point.rows > 1 {
                for shard in &mut self.shards {
                    let rows = &shard.sources[&layer];
                    let (pass_kv, pass_gate, tail_kv, tail_gate) = (rows.pass_kv, rows.pass_gate, rows.tail_kv, rows.tail_gate);
                    shard.gpu.copy(pass_kv.at(keep * dim) as P, tail_kv.base(), (dim * 4) as u64)?;
                    shard.gpu.copy(pass_gate.at(keep * dim) as P, tail_gate.base(), (dim * 4) as u64)?;
                }
            }
        }
        Ok(())
    }

    /// Hand the stream of the pass that just ran over `rows` tokens to the engine of the next layers.
    pub fn hand_over(&mut self, next: &mut Engine<'a, T>, rows: usize) -> Result<()> {
        let (hc, w) = (self.hp.hc, self.hp.width);
        let pre = (self.settings.layers.end - 1) % 2;
        if next.settings.layers.start != self.settings.layers.end {
            return Err("DeepSeek-V4.1 engines hand over between adjacent layers only".into());
        }
        next.select_work(rows)?;
        let from = &mut self.shards[0];
        let (stream, coefficients) = (from.work.stream, from.work.pre_f[pre]);
        for to in &mut next.shards {
            from.gpu.copy_to(stream.base(), &mut to.gpu, to.work.stream.base(), (rows * hc * w * 4) as u64)?;
            from.gpu.copy_to(coefficients.base(), &mut to.gpu, to.work.pre_f[pre].base(), (rows * hc * 4) as u64)?;
        }
        Ok(())
    }

    /// The rows of a pass of `n` that `layer` runs, as the first of those it compresses (a kv
    /// source), of those whose K/V it appends to its window ring, and of those it computes: every
    /// row before the decoder; from the decoder on, the rows the outputs (the last row's, every
    /// row's of a verify pass) need and the window before them (see the module documentation).
    pub(super) fn rows_of(&self, layer: usize, n: usize) -> (usize, usize, usize) {
        match self.decoder {
            Some(decoder) if layer >= decoder => {
                let reach = self.hp.window - 1;
                // (a pass over the captured position computes the window rows behind it as well: the state there holds them)
                let last = self.pass_keep.map_or(n - self.outputs, |keep| (n - self.outputs).min(keep - 1));
                let full = last.saturating_sub((self.hp.layers.len() - 1 - layer) * reach);
                let kv = full.saturating_sub(reach);
                (if layer == decoder { 0 } else { kv }, kv, full)
            }
            _ => (0, 0, 0),
        }
    }

    /// One layer over its rows of a pass of `n` ([`Engine::rows_of`]): the attention a batch at a
    /// time, then the experts over all the rows. With `expand`, the previous layer's FFN output (in
    /// `out`) is expanded into `stream` on the way in.
    pub(super) fn layer(&mut self, layer: usize, tokens: &[u32], n: usize, pre_previous: Option<usize>, expand: bool) -> Result<()> {
        let hp = self.hp.clone();
        let (hc, w) = (hp.hc as u64, hp.width as u64);
        let plan = &hp.layers[layer];
        let (from, kv_from, full_from) = self.rows_of(layer, n);
        // Decode repeats a layer's launches every token: a device queues each run of them that
        // takes no host data at once, from a graph recorded the first time (not while profiling).
        // (a pass of a few rows only once that width is common, and a layer a pass: a capture costs that pass more than a graph saves it)
        let settled = n > 1 && n <= VERIFY_ROWS && (self.force_graph_capture || self.width_passes[n] as usize > GRAPHS_AFTER + layer);
        let record = (n == 1 || settled) && (self.profile.is_none() || !self.profile_sync) && std::env::var_os("DS41_NO_GRAPHS").is_none();
        // a layer that compresses or indexes changes its launches from token to token
        let fixed = plan.compressed.is_none_or(|c| c.kv_source != layer && c.index_source != layer);
        let predict = n == 1 && self.settings.layers.contains(&(layer + 1)) && self.prefetches > 0;
        // A pass that can be taken back keeps its compressor rows (its one batch); of one token it
        // needs none (Engine::rewind).
        let saves = n > 1 && self.rewindable(n);
        // (its rows all in one batch, from the first: rows_of)
        let link = self.link_pass;
        // The Engram rows of every token, before the layer; each batch decodes its own into the
        // buffer kept between passes (a whole long prompt's decoded at once: 800 MB of page faults, 3 s).
        let mut gathered = std::mem::take(&mut self.engram_values);
        let mut raw_rows: Option<(Vec<u8>, u32, usize)> = None;
        let engram = match plan.engram {
            Some(module) => {
                let began = std::time::Instant::now();
                let (bytes, waited) = self.engram_rows(module, tokens, &mut gathered)?;
                self.lap(&[("engram: row bytes", waited), ("engram: ids and decode", began.elapsed().as_secs_f64() - waited)]);
                raw_rows = bytes;
                true
            }
            None => false,
        };
        let engram_values = hp.engram_columns() * hp.engram.as_ref().map_or(0, |engram| engram.head_dim);
        // (a pass of one batch has nothing to run its sum beside; DS41_SUM_OVERLAP=0 sums each batch on the devices' streams)
        let overlapped = !record && !link && self.shards.len() == 2 && n - from > self.settings.batch;
        // the batch whose sum has started and whose FFN's step and router wait for it
        let mut pending: Option<(usize, usize)> = None;
        for first in (from..n).step_by(self.settings.batch) {
            let end = (first + self.settings.batch).min(n);
            let rows = (end - first) as u64;
            let mut expand = expand;
            if engram {
                let expanding = std::mem::take(&mut expand);
                let window = if let Some((bytes, kind, width)) = &raw_rows {
                    gathered.clear();
                    let columns = hp.engram_columns();
                    formats::decode_into(*kind, &bytes[first * columns * width..end * columns * width], &mut gathered)?;
                    (0, rows as usize * engram_values)
                } else {
                    (first * engram_values, end * engram_values)
                };
                for shard in &mut self.shards {
                    let work = shard.work.view(first);
                    if expanding {
                        if link {
                            shard.gpu.part_receive(EXPERTS, work.parts[1].base() as P, rows * w, work.out.base())?;
                        }
                        shard.gpu.hc_expand(work.out.base(), work.stream2.base(), work.post_f.base(), work.comb_f.base(), rows, hc, w,
                                            work.stream.base())?;
                    }
                    shard.gpu.write_buffer(&work.engram_rows, 0, &gathered[window.0..window.1])?;
                    shard.linear(&name(layer, "engram_kv"), work.engram_rows.base(), rows as usize, work.engram_kv.base())?;
                    let gate = shard.dense(&name(layer, "engram_gate"))?;
                    shard.gpu.engram_gate(work.stream.base(), work.engram_kv.base(), gate.buffer.base(), rows, hc, w, hp.norm_eps)?;
                }
                if link && expanding { self.flush_peers()?; }
                self.mark("engram")?;
            }
            let attention = self.attention_plan(layer, first, end, kv_from, full_from, saves);
            let slot_bits = (self.active_slot as u64) << 40;
            let key = |segment: u64| {
                slot_bits | (layer as u64) << 8 | u64::from(link) << 5 | segment << 4 | u64::from(expand) << 1 | u64::from(attention.groups > 0)
                    | (n as u64) << 20 | (attention.kv_from as u64) << 24 | (attention.full_from as u64) << 28 | u64::from(saves) << 32
            };
            // the rows of the batch that attend, from this row
            let attending = first + attention.full_from;
            // A cached graph replays before any view is built (two per device: the batch and the
            // rows that attend). A miss builds them inside the recording. The other path is unchanged.
            let mut avoided = 0u64;
            let devices = self.shards.len();
            // A pass of a few rows: the attention, the sum over the link, the FFN's step and the router in one graph, so the
            // queue takes them whole (HIP's kernels around a graph, and its launches between two, cost more than graphs save).
            let merged = record && fixed && !link && self.linked && attending < end;
            let publish_merged = merged && self.publishes(layer, n, predict);
            if publish_merged {
                self.shards[0].gpu.route_mailbox_clear()?;
            }
            self.stamp(layer, n, Stamp::AttentionStart)?;
            // (device 0's stamp between the two, recorded with them)
            let hc_stamp = self.stamps.as_ref().filter(|_| n <= VERIFY_ROWS)
                .map(|stamps| (stamps.buffer.base(), (layer * Stamp::COUNT + Stamp::HcDone as usize) as u64));
            for index in 0..devices {
                if record && fixed {
                    let whole = key(0) | u64::from(merged) << 36 | u64::from(publish_merged) << 37;
                    if recorded(&mut self.shards[index], whole, |shard| {
                        let work = shard.work.view(first);
                        let attend = shard.work.view(attending);
                        let target = if devices == 1 { attend.out.base() } else { attend.parts[0].base() };
                        hc_attention(shard, &work, &hp, layer, rows as usize, expand, pre_previous, link)?;
                        if let Some((at, slot)) = hc_stamp.filter(|_| index == 0) {
                            shard.gpu.debug_stamp(at, slot)?;
                        }
                        tap_features(shard, &work, &hp, layer, first, rows as usize, n)?;
                        attention_ops(shard, &work, &hp, &attention, target, link)?;
                        if merged {
                            let attended = end - attending;
                            shard.gpu.link_sum(attend.parts[0].base() as P, (attended * hp.width) as u64, attend.out.base(), false)?;
                            hc_ffn(shard, &attend, &hp, layer, attended, false)?;
                            router_ops(shard, &attend, &hp, layer, attended, false, publish_merged && index == 0)?;
                        }
                        Ok(())
                    })? {
                        avoided += if merged { 3 } else { 2 };
                    }
                } else {
                    let work = self.shards[index].work.view(first);
                    hc_attention(&mut self.shards[index], &work, &hp, layer, rows as usize, expand, pre_previous, link)?;
                    tap_features(&mut self.shards[index], &work, &hp, layer, first, rows as usize, n)?;
                }
            }
            if link || merged { self.flush_peers()?; }
            self.views.replay(avoided);
            if !(record && fixed) {
                self.mark("hyper-connections")?;
                self.stamp(layer, n, Stamp::HcDone)?;
                for index in 0..self.shards.len() {
                    let (work, target) = (self.shards[index].work.view(first), self.target(&self.shards[index].work.view(attending), 0));
                    attention_ops(&mut self.shards[index], &work, &hp, &attention, target, link)?;
                }
            }
            if let Some((ratio, tail, _)) = attention.appended {
                let source = self.sources.get_mut(&layer).unwrap();
                source.groups += (tail + attention.rows) / ratio;
                source.tail = (tail + attention.rows) % ratio;
            }
            if attending == end {
                continue;
            }
            let attended = end - attending;
            // A pass of several batches on two devices: this batch's sum starts on the copy engines, and the previous batch's
            // finishes now, its FFN's step and router after it, while the copies run beside this batch's attention.
            if overlapped {
                if let Some((from, to)) = pending.take() {
                    self.ffn_entry(layer, n, from, to, predict)?;
                }
                self.sum_parts_start(attending, attended)?;
                pending = Some((attending, end));
                self.stamp(layer, n, Stamp::AttentionDone)?;
                self.mark("attention")?;
                continue;
            }
            if !link && !merged {
                self.sum_parts(0, attending, attended)?;
            }
            self.stamp(layer, n, Stamp::AttentionDone)?;
            self.mark("attention")?;
            if merged {
                self.route_images(layer, attending, end)?;
                self.mark("router")?;
                continue;
            }
            // (the flag is lowered before the router is queued: it may run at once)
            let publish = self.publishes(layer, n, predict);
            if publish {
                self.shards[0].gpu.route_mailbox_clear()?;
            }
            // One view per device, built only when this graph is not already stored.
            let mut avoided = 0u64;
            for (index, shard) in self.shards.iter_mut().enumerate() {
                // the next layer's experts are predicted on the first device alone, which publishes the routes
                let (predict, publish) = (predict && index == 0, publish && index == 0);
                if record {
                    if recorded(shard, key(1) | u64::from(predict) << 2 | u64::from(publish) << 3, |shard| {
                        let work = shard.work.view(attending);
                        hc_ffn(shard, &work, &hp, layer, attended, link)?;
                        router_ops(shard, &work, &hp, layer, attended, predict, publish)
                    })? {
                        avoided += 1;
                    }
                } else {
                    let work = shard.work.view(attending);
                    hc_ffn(shard, &work, &hp, layer, attended, link)?;
                }
            }
            if link { self.flush_peers()?; }
            self.views.replay(avoided);
            if !record {
                self.mark("hyper-connections")?;
                for (index, shard) in self.shards.iter_mut().enumerate() {
                    let work = shard.work.view(attending);
                    router_ops(shard, &work, &hp, layer, attended, predict && index == 0, publish && index == 0)?;
                }
            }
            self.route_images(layer, attending, end)?;
            self.mark("router")?;
        }
        if let Some((from, to)) = pending.take() {
            self.ffn_entry(layer, n, from, to, predict)?;
        }
        self.engram_values = gathered;
        if full_from < n {
            self.moe(layer, full_from, n, predict)?;
            if !link {
                self.sum_parts(1, full_from, n - full_from)?;
            }
        }
        Ok(())
    }

    /// What every device's attention of `layer` needs to know of a batch of a pass (its rows
    /// `first..end`, those the layer runs from `kv_from` and `full_from` on; with `saves`, the
    /// pass's one) and of the sequence.
    pub(super) fn attention_plan(&self, layer: usize, first: usize, end: usize, kv_from: usize, full_from: usize, saves: bool) -> AttentionPlan {
        let compressed = self.hp.layers[layer].compressed;
        AttentionPlan {
            layer,
            rows: end - first,
            kv_from: kv_from.clamp(first, end) - first,
            full_from: full_from.clamp(first, end) - first,
            parts: self.shards.len(),
            compressed,
            appended: compressed.filter(|c| c.kv_source == layer).map(|_| {
                let source = &self.sources[&layer];
                (source.ratio, source.tail, source.groups)
            }),
            // the kv source has compressed (at least) through the batch's last row
            groups: compressed.map_or(0, |c| (self.position + end) / c.ratio),
            ring_rows: self.ring as u64,
            saves,
            // (the batch holding the captured position's token: its compressor row there, `compress` numbering a batch's tokens from 1)
            capture: compressed.filter(|c| c.kv_source == layer).and(self.pass_keep).filter(|&keep| first < keep && keep <= end)
                .map(|keep| keep - first),
        }
    }

    /// Start reading the Engram rows passes over `tokens` (continuing the held sequence) will
    /// gather, when this engine's layers hold a module ([`Engine::prefetch_engram`]): the session
    /// asks, before each pass, for that pass's (its first `now` tokens) and the next one's, so the
    /// next pass's reads land while this one runs.
    pub fn prefetch_ahead(&self, tokens: &[u32], now: usize) -> Result<()> {
        // (the embeddings first: the Engram reads queue the drive 128 deep, and a page fault of the
        // embedding table behind them took seconds of a cold prompt's first pass)
        if self.settings.layers.start == 0 {
            self.prefetch_embeddings(tokens)?;
        }
        if self.hp.layers[self.settings.layers.clone()].iter().any(|plan| plan.engram.is_some()) {
            self.prefetch_engram(tokens, now)?;
        }
        Ok(())
    }

    /// Start reading the embedding rows of these tokens (each once) from the file.
    pub(super) fn prefetch_embeddings(&self, tokens: &[u32]) -> Result<()> {
        let embed = self.tensors.tensor("token_embd.weight")?;
        let bytes = row_bytes(embed.kind, embed.dims[0])?;
        let mut ids: Vec<u32> = tokens.iter().copied().filter(|&token| token < vision::IMAGE_TOKEN).collect();
        ids.sort_unstable();
        ids.dedup();
        let rows: Vec<&[u8]> = ids.iter().filter_map(|&token| embed.data.get(token as usize * bytes..(token as usize + 1) * bytes)).collect();
        self.tensors.prefetch(&rows);
        Ok(())
    }

    /// Start reading every Engram row these tokens will gather, while the layers before
    /// the modules run.
    pub(super) fn prefetch_engram(&self, tokens: &[u32], now: usize) -> Result<()> {
        let Some(engram) = self.hp.engram.as_ref() else { return Ok(()) };
        let mut history = self.history[self.history.len().saturating_sub(engram.ngram - 1)..].to_vec();
        // The rows of the first `now` tokens (the pass about to run), then the rest's (the next pass's), each module's
        // in layer order: a read of a module's rows waits for every row its prefetch asked for, and the drive serves the
        // queue in order. One prefetch of both passes' rows held a cold 48K-token prompt's first Engram layer until the
        // next pass's rows had arrived too (3.0 s of its first token).
        let mut rows = vec![[Vec::new(), Vec::new()]; engram.tables.len()];
        for (i, &token) in tokens.iter().enumerate() {
            let before = history[history.len().saturating_sub(engram.ngram - 1)..].to_vec();
            // (an image position gathers nothing: Engram passes it by)
            if token < IMAGE_TOKEN {
                for (module, rows) in rows.iter_mut().enumerate() {
                    engram.rows(module, token, &before, self.position + i, &mut rows[usize::from(i >= now)]);
                }
            }
            history.push(token);
        }
        for part in 0..2 {
            for (table, rows) in engram.tables.iter().zip(&rows) {
                if !rows[part].is_empty() {
                    self.tensors.prefetch_rows(table, &rows[part])?;
                }
            }
        }
        Ok(())
    }

    /// The rows Engram module `module` gathers for `tokens`, decoded (a token's after another's)
    /// into `gathered`. The seconds the rows' bytes took to arrive.
    pub(super) fn engram_rows(&self, module: usize, tokens: &[u32], gathered: &mut Vec<f32>) -> Result<(Option<(Vec<u8>, u32, usize)>, f64)> {
        let engram = self.hp.engram.as_ref().ok_or("no Engram metadata")?;
        let name = &engram.tables[module];
        let table = self.tensors.tensor(name)?;
        let (kind, width) = (table.kind, row_bytes(table.kind, table.dims[0])?);
        let mut history = self.history[self.history.len().saturating_sub(engram.ngram - 1)..].to_vec();
        let mut rows = Vec::new();
        for (i, &token) in tokens.iter().enumerate() {
            let before = &history[history.len().saturating_sub(engram.ngram - 1)..];
            if token < IMAGE_TOKEN {
                engram.rows(module, token, before, self.position + i, &mut rows);
            }
            history.push(token);
        }
        let reading = std::time::Instant::now();
        let bytes = self.tensors.rows(name, &rows)?;
        let waited = reading.elapsed().as_secs_f64();
        let values = self.hp.engram_columns() * engram.head_dim;
        // (every position has its rows: a batch decodes its own)
        if tokens.iter().all(|&token| token < IMAGE_TOKEN) {
            return Ok((Some((bytes, kind, width)), waited));
        }
        gathered.clear();
        gathered.reserve(tokens.len() * values);
        // An image position's values are zeros: its gate's key and value are then zero, and the
        // stream passes it unchanged (the reference shuts its gate).
        let mut decoded = bytes.chunks_exact(width);
        for &token in tokens {
            if token >= IMAGE_TOKEN {
                gathered.resize(gathered.len() + values, 0.0);
                continue;
            }
            for row in decoded.by_ref().take(self.hp.engram_columns()) {
                formats::decode_into(kind, row, gathered)?;
            }
        }
        Ok((None, waited))
    }

    /// Prefetch Engram rows for all slots participating in an E2 batch using each slot's own history.
    fn prefetch_engram_batch(&self, inputs: &[BatchSlotInput<'_>]) -> Result<()> {
        let Some(engram) = self.hp.engram.as_ref() else { return Ok(()) };
        let mut rows = vec![Vec::new(); engram.tables.len()];
        for inp in inputs {
            let (slot_pos, slot_hist) = self.slot_pos_history(inp.slot)?;
            let mut history = slot_hist[slot_hist.len().saturating_sub(engram.ngram - 1)..].to_vec();
            for (i, &token) in inp.tokens.iter().enumerate() {
                let before = &history[history.len().saturating_sub(engram.ngram - 1)..];
                if token < IMAGE_TOKEN {
                    for (module, mod_rows) in rows.iter_mut().enumerate() {
                        engram.rows(module, token, before, slot_pos + i, mod_rows);
                    }
                }
                history.push(token);
            }
        }
        for (table, mod_rows) in engram.tables.iter().zip(&rows) {
            if !mod_rows.is_empty() {
                self.tensors.prefetch_rows(table, mod_rows)?;
            }
        }
        Ok(())
    }

    /// Gather Engram rows across all participating E2 batch slots in batch order using each slot's own history.
    fn engram_rows_batch(&self, module: usize, inputs: &[BatchSlotInput<'_>]) -> Result<((Vec<u8>, u32, usize), f64)> {
        let engram = self.hp.engram.as_ref().ok_or("no Engram metadata")?;
        let name = &engram.tables[module];
        let table = self.tensors.tensor(name)?;
        let (kind, width) = (table.kind, row_bytes(table.kind, table.dims[0])?);
        let mut rows = Vec::new();
        for inp in inputs {
            let (slot_pos, slot_hist) = self.slot_pos_history(inp.slot)?;
            let mut history = slot_hist[slot_hist.len().saturating_sub(engram.ngram - 1)..].to_vec();
            for (i, &token) in inp.tokens.iter().enumerate() {
                let before = &history[history.len().saturating_sub(engram.ngram - 1)..];
                engram.rows(module, token, before, slot_pos + i, &mut rows);
                history.push(token);
            }
        }
        let reading = std::time::Instant::now();
        let bytes = self.tensors.rows(name, &rows)?;
        Ok(((bytes, kind, width), reading.elapsed().as_secs_f64()))
    }

    fn slot_pos_history(&self, slot: usize) -> Result<(usize, &[u32])> {
        if slot == self.active_slot {
            Ok((self.position, &self.history))
        } else {
            let meta = self
                .slots_meta
                .get(slot)
                .and_then(Option::as_ref)
                .ok_or("DS41 E2 target S1 slot metadata missing")?;
            Ok((meta.position, &meta.history))
        }
    }

    fn slot_sources_ref(&self, slot: usize) -> Result<&BTreeMap<usize, Source>> {
        if slot == self.active_slot {
            Ok(&self.sources)
        } else {
            Ok(&self
                .slots_meta
                .get(slot)
                .and_then(Option::as_ref)
                .ok_or("DS41 E2 target S1 slot metadata missing")?
                .sources)
        }
    }

    fn slot_sources_mut(&mut self, slot: usize) -> Result<&mut BTreeMap<usize, Source>> {
        if slot == self.active_slot {
            Ok(&mut self.sources)
        } else {
            Ok(&mut self
                .slots_meta
                .get_mut(slot)
                .and_then(Option::as_mut)
                .ok_or("DS41 E2 target S1 slot metadata missing")?
                .sources)
        }
    }

    /// Execute one E2 continuous-batch decode/verify pass across 2+ distinct S1 slots, sharing
    /// dense projections, hyper-connections, router, shared/routed MoE loads & GEMMs, and `lm_head`,
    /// while isolating every slot's KV ring, compressed KV/index sources, Engram history, and attention.
    ///
    /// Returns `Ok(Vec::new())` (without mutating GPU or slot state) when live `pass_limit` cannot fit
    /// a single wave even after restoring `expansions`, `scratch`, and `arena`, signaling clean E1 fallback.
    pub fn forward_batch(&mut self, inputs: &[BatchSlotInput<'_>]) -> Result<Vec<BatchSlotOutput>> {
        if self.settings.layers.start != 0 || self.settings.layers.end != self.hp.layers.len() {
            return Err("DS41 E2 batch decode requires a single full-layer engine".into());
        }
        if inputs.len() < 2 {
            return Err("DS41 E2 forward_batch requires at least 2 slots".into());
        }
        let max_total = VERIFY_ROWS.min(self.settings.batch);
        let mut seen_slots = vec![false; self.state_slots];
        let mut total_n = 0usize;
        let mut max_end = 0usize;
        let mut slot_meta: Vec<(usize, usize, usize, usize)> = Vec::with_capacity(inputs.len()); // (slot, row_off, pos0, n_i)
        for inp in inputs {
            if inp.slot >= self.state_slots {
                return Err(format!("invalid DS41 E2 S1 slot {} (total {})", inp.slot, self.state_slots).into());
            }
            if std::mem::replace(&mut seen_slots[inp.slot], true) {
                return Err(format!("duplicate DS41 E2 S1 slot {}", inp.slot).into());
            }
            let n_i = inp.tokens.len();
            if n_i == 0 {
                return Err(format!("empty token slice for DS41 E2 slot {}", inp.slot).into());
            }
            if inp.tokens.iter().any(|&t| t >= IMAGE_TOKEN) {
                return Err("DS41 E2 batch decode does not accept image tokens".into());
            }
            let pos0 = self.slot_position(inp.slot);
            if pos0 == 0 && n_i > 1 {
                return Err(format!("DS41 E2 slot {} cannot verify {n_i} tokens at position 0", inp.slot).into());
            }
            if pos0 + n_i > self.settings.context {
                return Err(format!("DS41 E2 slot {} exceeds context {}", inp.slot, self.settings.context).into());
            }
            slot_meta.push((inp.slot, total_n, pos0, n_i));
            total_n += n_i;
            max_end = max_end.max(pos0 + n_i);
        }
        if total_n > max_total {
            return Err(format!("DS41 E2 forward_batch total rows {total_n} exceeds cap {max_total}").into());
        }

        // Release prefill expansions & scratch tail BEFORE checking pass_limit (P2-b), then reclaim
        // every participating slot's KV regions and `row_regions`.
        for shard in &mut self.shards {
            if let (Some(region), true) = (shard.expansion_region, shard.expansions_back) {
                shard.gpu.pause_expansions(true)?;
                let after = shard.gpu.mark(Stream::Compute)?;
                shard.experts.restore_region(region, after, 0);
                shard.expansions_back = false;
            }
        }
        for &(slot, _, pos0, n_i) in &slot_meta {
            self.reserve_state_for_slot(slot, pos0 + n_i)?;
        }
        self.reserve_rows_at(total_n, max_end)?;

        // Check live pass_limit across all shards; if short, force-restore prefill `arena` even if
        // `hold_prefill_arena` is set. If still short, fall back cleanly to E1 without mutating state.
        let need_experts = total_n * self.hp.experts_used;
        let min_limit = |shards: &[Shard]| shards.iter().map(|s| s.experts.pass_limit()).min().unwrap_or(0);
        if min_limit(&self.shards) < need_experts {
            for shard in &mut self.shards {
                if let Some(region) = shard.arena_region.filter(|_| shard.reclaimed > 0) {
                    let after = shard.gpu.mark(Stream::Compute)?;
                    shard.experts.restore_region(region, after, 0);
                    shard.reclaimed = 0;
                }
            }
            if min_limit(&self.shards) < need_experts {
                return Ok(Vec::new());
            }
        }

        self.select_work(total_n)?;
        if self.half_policy != Some(false) {
            for shard in &self.shards {
                shard.gpu.configure_gemm(GEMM_MIN_BATCH, false)?;
            }
            self.half_policy = Some(false);
        }

        let hp = self.hp.clone();
        let (hc, w) = (hp.hc, hp.width);
        let range = self.settings.layers.clone();
        self.outputs = total_n;
        self.views.reset_token();
        self.link_pass = false;
        self.primed = None;
        self.rewind = None;
        self.capture = None;
        self.pass_keep = None;
        self.captured = None;
        self.batch_rewinds.clear();
        self.image_rows.clear();

        // Record pre-pass `sources` per slot for commit rewind and `VOID_PASS` inline retry.
        let mut rewinds: Vec<BatchSlotRewind> = Vec::with_capacity(inputs.len());
        for &(slot, row_off, pos0, n_i) in &slot_meta {
            let sources = self
                .slot_sources_ref(slot)?
                .iter()
                .map(|(&l, s)| (l, (s.groups, s.tail)))
                .collect();
            rewinds.push(BatchSlotRewind { slot, row_off, start: pos0, rows: n_i, sources });
        }

        // Prefetch embeddings and Engram rows for all participating slots ahead of layer 0.
        let all_tokens: Vec<u32> = inputs.iter().flat_map(|i| i.tokens.iter().copied()).collect();
        self.prefetch_embeddings(&all_tokens)?;
        if hp.layers[range.clone()].iter().any(|plan| plan.engram.is_some()) {
            self.prefetch_engram_batch(inputs)?;
        }

        // Build concatenated per-slot schedule and decoded embeddings once (reused on VOID retry).
        let (mut positions, mut ring_rows_sched, mut visible1, mut visible2) = (
            Vec::with_capacity(total_n),
            Vec::with_capacity(total_n),
            Vec::with_capacity(total_n),
            Vec::with_capacity(total_n),
        );
        for &(_, _, pos0, n_i) in &slot_meta {
            let (p, rr, v1, v2) = pass_schedule(pos0, n_i, self.ring);
            positions.extend_from_slice(&p);
            ring_rows_sched.extend_from_slice(&rr);
            visible1.extend_from_slice(&v1);
            visible2.extend_from_slice(&v2);
        }

        let mut stream = std::mem::take(&mut self.stream_rows);
        stream.resize(total_n * hc * w, 0.0);
        {
            let embed = self.tensors.tensor("token_embd.weight")?;
            let bytes = row_bytes(embed.kind, embed.dims[0])?;
            let (kind, data) = (embed.kind, embed.data);
            let mut row = Vec::with_capacity(w);
            for (i, &token) in all_tokens.iter().enumerate() {
                row.clear();
                formats::decode_into(kind, &data[token as usize * bytes..(token as usize + 1) * bytes], &mut row)?;
                if row.len() != w {
                    self.stream_rows = stream;
                    return Err(format!("token {token}'s embedding has {} values, not {w}", row.len()).into());
                }
                stream[i * hc * w..(i + 1) * hc * w]
                    .chunks_exact_mut(w)
                    .for_each(|copy| copy.copy_from_slice(&row));
            }
        }

        let mut final_logits: Option<Vec<f32>> = None;
        for attempt in 0..2 {
            if self.linked && std::mem::replace(&mut self.sums_dirty, true) {
                self.shards[0].gpu.link_reset()?;
            }
            for shard in &mut self.shards {
                upload_rows(shard, &positions, &ring_rows_sched, &visible1, &visible2)?;
                shard.gpu.write_buffer(&shard.work.stream, 0, &stream)?;
            }

            let mut pre_previous: Option<usize> = None;
            for layer in range.clone() {
                self.layer_batch(layer, inputs, &slot_meta, total_n, pre_previous, layer > range.start)?;
                pre_previous = Some(layer % 2);
            }

            let last_layer = range.end - 1;
            let part_rows = hp.vocabulary / self.shards.len();
            let mut logits = vec![0f32; total_n * hp.vocabulary];
            for shard in &mut self.shards {
                let work = shard.work.clone();
                let pre = work.pre_f[last_layer % 2];
                let norm = shard.dense("output_norm.weight")?;
                let expand = (
                    work.out.base() as P,
                    work.stream2.base() as P,
                    work.post_f.base() as P,
                    work.comb_f.base() as P,
                );
                shard.gpu.hc_step(
                    Some(expand),
                    work.stream.base(),
                    None,
                    0,
                    0.0,
                    hp.norm_eps,
                    pre.base(),
                    norm.buffer.base(),
                    total_n as u64,
                    hc as u64,
                    w as u64,
                    &work.hc_workspace,
                    work.x.base(),
                    None,
                )?;
                shard.linear("output.weight", work.x.base(), total_n, work.head.base())?;
                if self.linked {
                    shard.gpu.link_status(work.head.at(total_n * part_rows))?;
                }
            }

            let mut failed = false;
            let read = total_n * part_rows + usize::from(self.linked);
            let bytes = (read * std::mem::size_of::<f32>()) as u64;
            let parallel = bytes > 0 && bytes <= 1 << 20;
            if parallel {
                for shard in &mut self.shards {
                    let head = shard.work.head;
                    shard.gpu.read_start(&head, 0, bytes)?;
                }
            }
            let mut rows_buf = vec![0f32; read];
            for (part, shard) in self.shards.iter_mut().enumerate() {
                let head = shard.work.head;
                if parallel {
                    shard.gpu.read_finish(&mut rows_buf)?;
                } else {
                    shard.gpu.read_buffer(&head, 0, &mut rows_buf)?;
                }
                for row in 0..total_n {
                    let at = row * hp.vocabulary + part * part_rows;
                    logits[at..at + part_rows].copy_from_slice(&rows_buf[row * part_rows..(row + 1) * part_rows]);
                }
                failed |= self.linked && rows_buf[total_n * part_rows].to_bits() != 0;
            }
            if self.void_streak > 0 {
                self.void_streak -= 1;
                failed = true;
            }
            if let Some(left) = self.void_in.as_mut() {
                failed |= *left == 0;
                *left = left.saturating_sub(1);
                if failed {
                    self.void_in = None;
                }
            }
            if !failed {
                final_logits = Some(logits);
                break;
            }
            // Restore all participating slots' kv sources (including saved tail_kv/tail_gate from
            // `pass_kv[0]`/`pass_gate[0]`) and retry once inline with `link_reset` (P1-5, P2-d).
            self.restore_batch_sources(&rewinds)?;
            if attempt == 1 {
                self.stream_rows = stream;
                return Err(VOID_PASS.into());
            }
        }
        self.stream_rows = stream;
        let logits = final_logits.ok_or(VOID_PASS)?;
        self.verify_slot_checks()?;
        self.sums_dirty = false;

        // Commit speculative advancement for each participating slot (rewound by `commit_batch_slot`).
        for (inp, &(_, _, _, n_i)) in inputs.iter().zip(&slot_meta) {
            if inp.slot == self.active_slot {
                self.position += n_i;
                self.history.extend_from_slice(inp.tokens);
            } else if let Some(Some(meta)) = self.slots_meta.get_mut(inp.slot) {
                meta.position += n_i;
                meta.history.extend_from_slice(inp.tokens);
            }
        }
        self.batch_rewinds = rewinds;

        let vocab = hp.vocabulary;
        let mut outs = Vec::with_capacity(inputs.len());
        for &(slot, row_off, pos0, n_i) in &slot_meta {
            outs.push(BatchSlotOutput {
                slot,
                row_off,
                rows: n_i,
                pos0,
                logits: logits[row_off * vocab..(row_off + n_i) * vocab].to_vec(),
            });
        }
        Ok(outs)
    }

    /// Restore all participating slots' kv sources (`groups`, `tail`, and `tail_kv`/`tail_gate`
    /// from `pass_kv[0]`/`pass_gate[0]` for ratio > 1 sources with `before_tail > 0`) on `VOID_PASS`.
    fn restore_batch_sources(&mut self, rewinds: &[BatchSlotRewind]) -> Result<()> {
        let dim = self.hp.head_dim;
        let active = self.active_slot;
        for rw in rewinds {
            for (&layer, &(before_groups, before_tail)) in &rw.sources {
                let ratio = {
                    let src = self.slot_sources_mut(rw.slot)?.get_mut(&layer).ok_or("a kv source went missing")?;
                    src.groups = before_groups;
                    src.tail = before_tail;
                    src.ratio
                };
                if ratio > 1 && before_tail > 0 {
                    for shard in &mut self.shards {
                        let srows = if rw.slot == active {
                            shard.sources[&layer]
                        } else {
                            shard.inactive_slots[rw.slot]
                                .as_ref()
                                .ok_or("DS41 E2 shard slot missing on VOID restore")?
                                .sources[&layer]
                        };
                        shard.gpu.copy(srows.pass_kv.base() as P, srows.tail_kv.base(), (dim * 4) as u64)?;
                        shard.gpu.copy(srows.pass_gate.base() as P, srows.tail_gate.base(), (dim * 4) as u64)?;
                    }
                }
            }
        }
        Ok(())
    }

    fn layer_batch(
        &mut self,
        layer: usize,
        inputs: &[BatchSlotInput<'_>],
        slot_meta: &[(usize, usize, usize, usize)],
        total_n: usize,
        pre_previous: Option<usize>,
        mut expand: bool,
    ) -> Result<()> {
        let hp = self.hp.clone();
        let (hc, w) = (hp.hc as u64, hp.width as u64);
        let plan = &hp.layers[layer];
        let mut gathered = std::mem::take(&mut self.engram_values);
        if let Some(module) = plan.engram {
            let ((bytes, kind, width), _) = self.engram_rows_batch(module, inputs)?;
            gathered.clear();
            let columns = hp.engram_columns();
            formats::decode_into(kind, &bytes[..total_n * columns * width], &mut gathered)?;
            let expanding = std::mem::take(&mut expand);
            for shard in &mut self.shards {
                let work = shard.work.clone();
                if expanding {
                    shard.gpu.hc_expand(
                        work.out.base(),
                        work.stream2.base(),
                        work.post_f.base(),
                        work.comb_f.base(),
                        total_n as u64,
                        hc,
                        w,
                        work.stream.base(),
                    )?;
                }
                shard.gpu.write_buffer(&work.engram_rows, 0, &gathered)?;
                shard.linear(&name(layer, "engram_kv"), work.engram_rows.base(), total_n, work.engram_kv.base())?;
                let gate = shard.dense(&name(layer, "engram_gate"))?;
                shard.gpu.engram_gate(work.stream.base(), work.engram_kv.base(), gate.buffer.base(), total_n as u64, hc, w, hp.norm_eps)?;
            }
        }
        self.engram_values = gathered;

        // Build per-slot attention specs and compute updated kv-source counters for this layer.
        let mut slot_attns: Vec<BatchSlotAttention> = Vec::with_capacity(slot_meta.len());
        let mut kv_updates: Vec<(usize, usize, usize)> = Vec::new();
        for &(slot, row_off, pos0, n_i) in slot_meta {
            let (appended, groups, saves) = if let Some(c) = plan.compressed {
                if c.kv_source == layer {
                    let src = &self.slot_sources_ref(slot)?[&layer];
                    let new_groups = src.groups + (src.tail + n_i) / src.ratio;
                    let new_tail = (src.tail + n_i) % src.ratio;
                    kv_updates.push((slot, new_groups, new_tail));
                    // Always save when ratio > 1 and either multi-row (rewind) or tail > 0 (`VOID_PASS` retry).
                    let save = src.ratio > 1 && (n_i > 1 || src.tail > 0);
                    (Some((src.ratio, src.tail, src.groups)), new_groups, save)
                } else {
                    let g = self.slot_sources_ref(slot)?[&c.kv_source].groups;
                    (None, g, false)
                }
            } else {
                (None, 0, false)
            };
            debug_assert!(plan.compressed.is_none_or(|c| groups == (pos0 + n_i) / c.ratio));
            slot_attns.push(BatchSlotAttention { slot, row_off, rows: n_i, appended, groups, saves });
        }

        let devices = self.shards.len();
        let active_slot = self.active_slot;
        let ring_rows = self.ring as u64;
        let record = (self.profile.is_none() || !self.profile_sync) && std::env::var_os("DS41_NO_GRAPHS").is_none();
        let fixed = plan.compressed.is_none_or(|c| c.kv_source != layer && c.index_source != layer);
        let merged = record && fixed && self.linked;
        let publish = self.publishes(layer, total_n, false);
        let slot_sig: Vec<(usize, usize, bool)> = slot_attns
            .iter()
            .map(|s| (s.slot, s.rows, s.groups > 0))
            .collect();

        if record && fixed {
            if merged && publish {
                self.shards[0].gpu.route_mailbox_clear()?;
            }
            let gkey = E2GraphKey {
                layer,
                segment: 0,
                expand,
                pre_previous,
                publish: merged && publish,
                merged,
                slots: slot_sig.clone(),
            };
            let run_fixed_shard = |shard: &mut Shard, index: usize| -> Result<()> {
                let work = shard.work.clone();
                let target = if devices == 1 { work.out.base() } else { work.parts[0].base() };
                hc_attention(shard, &work, &hp, layer, total_n, expand, pre_previous, false)?;
                tap_features(shard, &work, &hp, layer, 0, total_n, total_n)?;
                batch_attention_ops(
                    shard,
                    &work,
                    &hp,
                    layer,
                    devices,
                    total_n,
                    active_slot,
                    ring_rows,
                    &slot_attns,
                    target,
                )?;
                if merged {
                    shard.gpu.link_sum(work.parts[0].base() as P, (total_n * hp.width) as u64, work.out.base(), false)?;
                    hc_ffn(shard, &work, &hp, layer, total_n, false)?;
                    router_ops(shard, &work, &hp, layer, total_n, false, publish && index == 0)?;
                }
                Ok(())
            };
            let (should_capture, existing_id) = self.e2_graphs.lookup(&gkey);
            if let Some(phys_id) = existing_id {
                let phys_key = E2GraphCache::phys_key(phys_id);
                let mut all_replayed = true;
                for index in 0..devices {
                    if !self.shards[index].gpu.graph_run(phys_key)? {
                        all_replayed = false;
                        run_fixed_shard(&mut self.shards[index], index)?;
                    }
                }
                if !all_replayed {
                    self.e2_graphs.invalidate(&gkey);
                }
            } else if should_capture {
                let phys_id = self.e2_graphs.reserve_id();
                let phys_key = E2GraphCache::phys_key(phys_id);
                let mut cap_err: Option<String> = None;
                for index in 0..devices {
                    if let Err(e) = self.shards[index].gpu.graph_begin() {
                        cap_err = Some(e);
                        break;
                    }
                    let res = run_fixed_shard(&mut self.shards[index], index);
                    let end_res = self.shards[index].gpu.graph_end(phys_key, res.is_ok());
                    if let Err(e) = res {
                        cap_err = Some(e);
                        break;
                    }
                    if let Err(e) = end_res {
                        cap_err = Some(e);
                        break;
                    }
                }
                if let Some(e) = cap_err {
                    self.e2_graphs.recycle_id(phys_id);
                    return Err(e);
                }
                self.e2_graphs.commit(gkey, phys_id);
                for index in 0..devices {
                    if !self.shards[index].gpu.graph_run(phys_key)? {
                        return Err("a recorded DS41 E2 graph went missing".into());
                    }
                }
            } else {
                for index in 0..devices {
                    run_fixed_shard(&mut self.shards[index], index)?;
                }
            }
            if merged {
                self.flush_peers()?;
                self.mark("attention+router (e2 graph)")?;
                self.moe(layer, 0, total_n, false)?;
                return self.sum_parts(1, 0, total_n);
            }
            self.sum_parts(0, 0, total_n)?;
            self.mark("attention (e2 graph)")?;
        } else {
            for index in 0..devices {
                let work = self.shards[index].work.clone();
                hc_attention(&mut self.shards[index], &work, &hp, layer, total_n, expand, pre_previous, false)?;
                tap_features(&mut self.shards[index], &work, &hp, layer, 0, total_n, total_n)?;
                let target = self.target(&work, 0);
                batch_attention_ops(
                    &mut self.shards[index],
                    &work,
                    &hp,
                    layer,
                    devices,
                    total_n,
                    active_slot,
                    ring_rows,
                    &slot_attns,
                    target,
                )?;
            }
            for (slot, new_groups, new_tail) in kv_updates {
                let src = self.slot_sources_mut(slot)?.get_mut(&layer).ok_or("a kv source went missing")?;
                src.groups = new_groups;
                src.tail = new_tail;
            }
            self.sum_parts(0, 0, total_n)?;
            self.mark("attention")?;
        }

        if publish {
            self.shards[0].gpu.route_mailbox_clear()?;
        }
        if record {
            // Segment 1 (hc_ffn + router_ops) depends only on `total_n`, not individual slot shapes.
            let fkey = E2GraphKey {
                layer,
                segment: 1,
                expand: false,
                pre_previous: None,
                publish,
                merged: false,
                slots: vec![(0, total_n, false)],
            };
            let run_ffn_shard = |shard: &mut Shard, index: usize| -> Result<()> {
                let work = shard.work.clone();
                hc_ffn(shard, &work, &hp, layer, total_n, false)?;
                router_ops(shard, &work, &hp, layer, total_n, false, publish && index == 0)
            };
            let (should_capture, existing_id) = self.e2_graphs.lookup(&fkey);
            if let Some(phys_id) = existing_id {
                let phys_key = E2GraphCache::phys_key(phys_id);
                let mut all_replayed = true;
                for index in 0..devices {
                    if !self.shards[index].gpu.graph_run(phys_key)? {
                        all_replayed = false;
                        run_ffn_shard(&mut self.shards[index], index)?;
                    }
                }
                if !all_replayed {
                    self.e2_graphs.invalidate(&fkey);
                }
            } else if should_capture {
                let phys_id = self.e2_graphs.reserve_id();
                let phys_key = E2GraphCache::phys_key(phys_id);
                let mut cap_err: Option<String> = None;
                for index in 0..devices {
                    if let Err(e) = self.shards[index].gpu.graph_begin() {
                        cap_err = Some(e);
                        break;
                    }
                    let res = run_ffn_shard(&mut self.shards[index], index);
                    let end_res = self.shards[index].gpu.graph_end(phys_key, res.is_ok());
                    if let Err(e) = res {
                        cap_err = Some(e);
                        break;
                    }
                    if let Err(e) = end_res {
                        cap_err = Some(e);
                        break;
                    }
                }
                if let Some(e) = cap_err {
                    self.e2_graphs.recycle_id(phys_id);
                    return Err(e);
                }
                self.e2_graphs.commit(fkey, phys_id);
                for index in 0..devices {
                    if !self.shards[index].gpu.graph_run(phys_key)? {
                        return Err("a recorded DS41 E2 ffn graph went missing".into());
                    }
                }
            } else {
                for index in 0..devices {
                    run_ffn_shard(&mut self.shards[index], index)?;
                }
            }
        } else {
            for (index, shard) in self.shards.iter_mut().enumerate() {
                let work = shard.work.clone();
                hc_ffn(shard, &work, &hp, layer, total_n, false)?;
                router_ops(shard, &work, &hp, layer, total_n, false, publish && index == 0)?;
            }
        }
        self.mark("router")?;
        self.moe(layer, 0, total_n, false)?;
        self.sum_parts(1, 0, total_n)
    }

    /// Rewind one participating slot of the last [`Engine::forward_batch`] to its first `keep`
    /// tokens (`1..=rows_fed`), updating `position`, `history`, `sources`, and restoring its
    /// compressor tail if needed.
    pub fn commit_batch_slot(&mut self, slot: usize, row_off: usize, rows_fed: usize, pos0: usize, keep: usize) -> Result<()> {
        let idx = self
            .batch_rewinds
            .iter()
            .position(|r| r.slot == slot)
            .ok_or_else(|| format!("no DS41 E2 batch rewind record for slot {slot}"))?;
        let point = self.batch_rewinds.swap_remove(idx);
        if point.row_off != row_off || point.rows != rows_fed || point.start != pos0 {
            return Err(format!(
                "DS41 E2 commit mismatch on slot {slot}: expected (off={}, rows={}, pos0={}), got ({row_off}, {rows_fed}, {pos0})",
                point.row_off, point.rows, point.start
            )
            .into());
        }
        if keep == 0 || keep > rows_fed {
            return Err(format!("DS41 E2 commit keep {keep} out of 1..={rows_fed} on slot {slot}").into());
        }
        let new_pos = pos0 + keep;
        if slot == self.active_slot {
            self.position = new_pos;
            self.history.truncate(new_pos);
            self.primed = None;
        } else if let Some(Some(meta)) = self.slots_meta.get_mut(slot) {
            meta.position = new_pos;
            meta.history.truncate(new_pos);
        } else {
            return Err(format!("DS41 E2 commit slot {slot} metadata missing").into());
        }
        let dim = self.hp.head_dim;
        let active = self.active_slot;
        for (layer, (before_groups, before_tail)) in point.sources {
            let (new_tail, ratio) = {
                let src = self.slot_sources_mut(slot)?.get_mut(&layer).ok_or("a kv source went missing")?;
                src.groups = before_groups + (before_tail + keep) / src.ratio;
                src.tail = (before_tail + keep) % src.ratio;
                (src.tail, src.ratio)
            };
            if ratio > 1 && new_tail > 0 && keep < rows_fed && rows_fed > 1 {
                for shard in &mut self.shards {
                    let srows = if slot == active {
                        shard.sources[&layer]
                    } else {
                        shard.inactive_slots[slot]
                            .as_ref()
                            .ok_or("DS41 E2 shard slot missing on commit")?
                            .sources[&layer]
                    };
                    shard.gpu.copy(srows.pass_kv.at(keep * dim) as P, srows.tail_kv.base(), (dim * 4) as u64)?;
                    shard.gpu.copy(srows.pass_gate.at(keep * dim) as P, srows.tail_gate.base(), (dim * 4) as u64)?;
                }
            }
        }
        Ok(())
    }

}
