//! Routed MoE execution paths (split, hits-first, grouped) and slot checksum checks.

use crate::moe;
use crate::ops::{self, Buffer};
use super::super::Tensors;
use super::*;

/// Checksums a pass queues at most (DS41_CHECK_SLOTS).
pub(super) const CHECKS: usize = 32768;

/// DS41_CHECK_SLOTS (development): each routed expert's slot is checksummed on the compute stream
/// when acquired and again just before its release; when the pass ends, the two are compared (the
/// slot changed while in use) and the first with the expert's first checksum on this device
/// (another copy of it, from the host tier or the drive, differs).
pub(super) struct SlotChecks {
    pub(super) partials: Buffer,
    /// Each queued checksum's layer, expert, slot address and whether it follows the use.
    pub(super) queued: Vec<(usize, usize, u64, bool)>,
    pub(super) first: HashMap<(usize, usize), u64>,
    pub(super) mismatches: u64,
}

/// Queue checksums of `experts`' slots, `bytes` each (DS41_CHECK_SLOTS; nothing otherwise).
pub(super) fn check_slots(shard: &mut Shard, layer: usize, experts: &[usize], slots: &[Buffer], bytes: u64, after: bool) -> Result<()> {
    let Some(checks) = shard.checks.as_mut() else { return Ok(()) };
    for (&expert, slot) in experts.iter().zip(slots) {
        if checks.queued.len() == CHECKS {
            break;
        }
        let partials = checks.partials.base().wrapping_byte_add(checks.queued.len() * 64 * 8);
        shard.gpu.debug_checksum(slot.base() as P, bytes & !3, partials)?;
        checks.queued.push((layer, expert, slot.base() as u64, after));
    }
    Ok(())
}


impl<'a, T: Tensors> Engine<'a, T> {
    /// The experts of `layer` over the rows `first..n` of a pass, after the router (see
    /// [`router_ops`]); with `predict`, the first device also predicted the next layer's.
    pub(super) fn moe(&mut self, layer: usize, first: usize, n: usize, predict: bool) -> Result<()> {
        let rows = n - first;
        if rows > SLOT_ROWS {
            return self.experts_grouped(layer, first, n);
        }
        let hp = self.hp.clone();
        let (w, ff, k) = (hp.width, hp.expert_ff, hp.experts_used);
        // The routes (alike on every device) travel to the host while the shared expert runs:
        // published by the router, or read back.
        let read = rows * k + if predict { PREDICTED } else { 0 };
        let published = self.publishes(layer, n, predict);
        if !published {
            let ids = self.shards[0].work.view(first).ids;
            self.shards[0].gpu.read_start(&ids, 0, (read * 4) as u64)?;
        }
        if self.shards.len() > 1 {
            return self.experts_split(layer, first, rows, read, published);
        }
        // One device: the shared expert writes `out`, the routed ones add to it.
        let shard = &mut self.shards[0];
        let work = shard.work.view(first);
        let shared = shard.shared[&layer];
        shard.gpu.experts(Some(&vec![shared.buffer.base() as u64; rows]), shared.buffer.bytes, shared.offsets, shared.kinds, w as u64,
                          ff as u64, rows as u64, 1, work.x.base(), 0, None, hp.layers[layer].clamp_shared, false, work.hidden.base(),
                          work.out.base(), 0, None)?;
        self.mark("shared expert")?;
        let mut routes = vec![0i32; read];
        self.take_routes(published, &mut routes)?;
        self.predicted = routes.split_off(rows * k).into_iter().take(self.prefetches).map(|expert| expert as usize).collect();
        self.routed(layer, first, rows, &routes)
    }

    /// The routed experts of a few rows (`rows` from `first`) on one device (decode): every
    /// route's expert made resident, then both stages over the slots in one launch each, added to
    /// `out`.
    pub(super) fn routed(&mut self, layer: usize, first: usize, rows: usize, routes: &[i32]) -> Result<()> {
        let (w, ff) = (self.hp.width, self.hp.expert_ff);
        let (gate_bytes, down_bytes, kinds) = self.expert_kinds(layer, self.shards[0].rows)?;
        let shard = &mut self.shards[0];
        let work = shard.work.view(first);
        let experts: Vec<usize> = routes.iter().map(|&expert| expert as usize).collect::<std::collections::BTreeSet<_>>()
            .into_iter().collect();
        let slots = shard.experts.acquire(&mut shard.gpu, layer, &experts)?;
        check_slots(shard, layer, &experts, &slots, 2 * gate_bytes + down_bytes, false)?;
        // The next layer's predicted experts start their reads and copies behind this layer's.
        let predicted = std::mem::take(&mut self.predicted);
        if !predicted.is_empty() {
            let drive = std::env::var_os("DS41_PREDICT_DRIVE").is_some();
            shard.experts.prefetch(&mut shard.gpu, layer + 1, &predicted, drive)?;
        }
        self.mark("expert fills")?;
        let shard = &mut self.shards[0];
        let bases: Vec<u64> = routes.iter()
            .map(|expert| slots[experts.binary_search(&(*expert as usize)).unwrap()].base() as u64).collect();
        let slot_bytes = slots.first().map_or(0, |slot| slot.bytes);
        let offsets = [0, gate_bytes, 2 * gate_bytes];
        shard.gpu.experts(Some(&bases), slot_bytes, offsets, kinds, w as u64, ff as u64, rows as u64, self.hp.experts_used as u64,
                          work.x.base(), 0, Some(work.weights.base()), self.hp.layers[layer].clamp_routed, true, work.hidden.base(),
                          work.out.base(), 0, None)?;
        check_slots(shard, layer, &experts, &slots, 2 * gate_bytes + down_bytes, true)?;
        shard.experts.release(&mut shard.gpu)?;
        self.mark("routed experts")
    }

    /// A layer's routed expert formats, and the bytes of a device's rows of an expert's gate (or
    /// up) and of its down in a slot.
    pub(super) fn expert_kinds(&self, layer: usize, rows: Rows) -> Result<(u64, u64, [u32; 3])> {
        let gate = self.tensors.tensor(&name(layer, "ffn_gate_exps"))?;
        let up = self.tensors.tensor(&name(layer, "ffn_up_exps"))?;
        let down = self.tensors.tensor(&name(layer, "ffn_down_exps"))?;
        Ok(((rows.ffn.1 * row_bytes(gate.kind, self.hp.width)?) as u64, (rows.hidden.1 * row_bytes(down.kind, self.hp.expert_ff)?) as u64,
            [gate.kind, up.kind, down.kind]))
    }

    /// The experts of a few rows (`rows` from `first`) on several devices, each with its rows of
    /// every expert: on every device, the shared expert's and every route's gate and up (its share
    /// of the width), the activations summed across devices, then its rows of down into its part of
    /// the output. The routes' experts come in waves (one for decode): a wave's fills start on
    /// every device before any waits, and the next wave's while this one computes.
    pub(super) fn experts_split(&mut self, layer: usize, first: usize, rows: usize, read: usize, published: bool) -> Result<()> {
        let hp = self.hp.clone();
        let (w, ff, k) = (hp.width as u64, hp.expert_ff as u64, hp.experts_used);
        let routed_rows = rows * k;
        // Decode sums the activations over a part link (one wave of experts: else with a kernel):
        // the shared expert's row goes first, and the routes' gate and up complete the sum. (With
        // more waves, the shared row's values wait unraised in the inbox slot the next sum fills.)
        let link = self.link_pass;
        self.stamp(layer, rows, Stamp::Routed)?;
        for shard in &mut self.shards {
            let work = shard.work.view(first);
            let shared = shard.shared[&layer];
            let split = if link { shard.rows.sending_product(ACTIVATIONS, routed_rows * ff as usize, true) } else { shard.rows.split(1) };
            shard.gpu.experts(Some(&vec![shared.buffer.base() as u64; rows]), shared.buffer.bytes, shared.offsets, shared.kinds, w, ff,
                              rows as u64, 1, work.x.base(), 0, None, hp.layers[layer].clamp_shared, false,
                              work.products[0].at(routed_rows * ff as usize), work.parts[1].base(), 0, Some(split))?;
        }
        self.mark("shared expert")?;
        self.stamp(layer, rows, Stamp::SharedDone)?;
        let mut routes = vec![0i32; read];
        self.take_routes(published, &mut routes)?;
        self.stamp(layer, rows, Stamp::RoutesTaken)?;
        self.mark("route readback")?;
        let predicted: Vec<usize> = routes.split_off(routed_rows).into_iter().take(self.prefetches).map(|expert| expert as usize).collect();
        let mut experts: Vec<usize> = routes.iter().map(|&expert| expert as usize).collect();
        experts.sort_unstable();
        experts.dedup();
        // (a verify pass takes all its experts in one wave where slots allow so each row's sums match 1-row decode;
        // single-wave decode/verify needs pass_limit, not half-class prefill wave_limit)
        let wave = self.shards.iter()
            .map(|shard| if rows <= VERIFY_ROWS { shard.experts.pass_limit() } else { shard.experts.wave_limit() })
            .fold(WAVE.max(routed_rows), usize::min);
        let waves: Vec<&[usize]> = experts.chunks(wave).collect();
        if let Some(stamps) = self.stamps.as_mut().filter(|_| rows <= VERIFY_ROWS) {
            let store = &self.shards[0].experts;
            let missed = experts.iter().filter(|&&expert| !store.in_vram(layer, expert)).collect::<Vec<_>>();
            stamps.experts[0] += experts.len() as u32;
            stamps.experts[1] += missed.len() as u32;
            stamps.experts[2] += missed.iter().filter(|&&&expert| !store.in_host(layer, expert)).count() as u32;
        }
        let drive = std::env::var_os("DS41_PREDICT_DRIVE").is_some();
        if waves.len() == 1 {
            let (hits, misses): (Vec<usize>, Vec<usize>) = experts.iter().partition(|&&expert| self.shards[0].experts.in_vram(layer, expert));
            if !hits.is_empty() && !misses.is_empty() {
                return self.experts_hits_first(layer, first, rows, &routes, &hits, &misses, &predicted, drive);
            }
        }
        if let Some(first) = waves.first() {
            self.request_experts(layer, first)?;
        }
        // every device holds as many rows of an expert
        let (gate_bytes, down_bytes, kinds) = self.expert_kinds(layer, self.shards[0].rows)?;
        let expert_bytes = 2 * gate_bytes + down_bytes;
        for (index, wave) in waves.iter().enumerate() {
            let buffer = index % 2;
            let mut acquired = Vec::with_capacity(self.shards.len());
            for shard in &mut self.shards {
                // gate and up start once theirs are in (as in experts_hits_first)
                acquired.push(if shard.checks.is_some() { shard.experts.acquire(&mut shard.gpu, layer, wave)? }
                              else { shard.experts.acquire_gate_up(&mut shard.gpu, layer, wave)? });
                check_slots(shard, layer, wave, acquired.last().unwrap(), expert_bytes, false)?;
                if let Some(next) = waves.get(index + 1) {
                    shard.experts.prefetch(&mut shard.gpu, layer, next, true)?;
                } else if !predicted.is_empty() {
                    // the next layer's predicted experts start their reads and copies behind this layer's
                    shard.experts.prefetch(&mut shard.gpu, layer + 1, &predicted, drive)?;
                }
            }
            self.mark("expert fills")?;
            // A route of another wave has no slot (a zero base: skipped).
            let bases = |slots: &[Buffer]| -> Vec<u64> {
                routes.iter().map(|&expert| wave.binary_search(&(expert as usize)).map_or(0, |at| slots[at].base() as u64)).collect()
            };
            let linked = link && waves.len() == 1;
            if index == 0 {
                self.stamp(layer, rows, Stamp::ExpertsStart)?;
            }
            for (shard, slots) in self.shards.iter_mut().zip(&acquired) {
                let work = shard.work.view(first);
                let split = if linked { shard.rows.sending_product(ACTIVATIONS, 0, false) } else { shard.rows.split(1) };
                shard.gpu.experts(Some(&bases(slots)), slots[0].bytes, [0, gate_bytes, 2 * gate_bytes], kinds, w, ff, rows as u64,
                                  k as u64, work.x.base(), 0, Some(work.weights.base()), hp.layers[layer].clamp_routed, true,
                                  work.products[buffer].base(), work.parts[1].base(), 0, Some(split))?;
            }
            // Every device's share of the activations (of the shared expert's too, in the first wave).
            let summed = routed_rows + if index == 0 { rows } else { 0 };
            if linked {
                for shard in &mut self.shards {
                    let work = shard.work.view(first);
                    shard.gpu.part_receive(ACTIVATIONS, work.products[buffer].base() as P, summed as u64 * ff, work.product.base())?;
                }
                self.flush_peers()?;
            } else {
                let devices: Vec<&Backend> = self.shards.iter().map(|shard| &shard.gpu).collect();
                let outs: Vec<M> = self.shards.iter().map(|shard| shard.work.product.base()).collect();
                let parts: Vec<P> = self.shards.iter().map(|shard| shard.work.products[buffer].base() as P).collect();
                let firsts: Vec<u64> = self.shards.iter().map(|shard| shard.rows.ffn.0 as u64).collect();
                ops::gather_owned(&devices, &outs, &parts, &firsts, summed as u64, self.shards[0].rows.ffn.1 as u64, ff)?;
            }
            for (shard, slots) in self.shards.iter_mut().zip(&acquired) {
                let work = shard.work.view(first);
                if index == 0 {
                    let shared = shard.shared[&layer];
                    shard.gpu.experts(Some(&vec![shared.buffer.base() as u64; rows]), shared.buffer.bytes, shared.offsets, shared.kinds,
                                      w, ff, rows as u64, 1, work.x.base(), 0, None, hp.layers[layer].clamp_shared, false,
                                      work.product.at(routed_rows * ff as usize), work.parts[1].base(), 0, Some(shard.rows.split(2)))?;
                }
                shard.experts.await_rest(&mut shard.gpu)?;
                // (the last wave completes the device's part of the output: sent over the part link)
                let split = if self.link_pass && index + 1 == waves.len() { shard.rows.sending(2, EXPERTS) } else { shard.rows.split(2) };
                shard.gpu.experts(None, slots[0].bytes, [0, gate_bytes, 2 * gate_bytes], kinds, w, ff, rows as u64, k as u64,
                                  work.x.base(), 0, None, hp.layers[layer].clamp_routed, true, work.product.base(), work.parts[1].base(),
                                  0, Some(split))?;
                check_slots(shard, layer, wave, slots, expert_bytes, true)?;
            }
            // Queue every down before slot release can prepare write-backs on the host.
            for shard in &mut self.shards {
                shard.experts.release(&mut shard.gpu)?;
            }
            if self.link_pass { self.flush_peers()?; }
        }
        self.mark("routed experts")
    }

    /// Start the fills of `experts` of `layer` on every device, a fill of each in turn: the second
    /// device's copies begin one fill behind the first's, where all of the first device's fills
    /// queued before the second's began (the pass then waited for the slower device, ~12 us a
    /// miss later).
    pub(super) fn request_experts(&mut self, layer: usize, experts: &[usize]) -> Result<()> {
        let heads = self.request_experts_heads(layer, experts);
        let tails = self.request_experts_tails();
        heads.and(tails)
    }

    /// Queue the gate/up fills of `experts` on every device (leaving their down uploads deferred
    /// for [`request_experts_tails`](Self::request_experts_tails) so GPU work can launch first).
    pub(super) fn request_experts_heads(&mut self, layer: usize, experts: &[usize]) -> Result<()> {
        let mut failure = None;
        let mut more = false;
        for shard in &mut self.shards {
            let started = shard.experts.request_begin(&mut shard.gpu, layer, experts)
                .and_then(|()| shard.experts.request_step(&mut shard.gpu));
            match started {
                Ok(left) => more |= left,
                Err(error) => {
                    failure.get_or_insert(error);
                }
            }
        }
        while more {
            more = false;
            for shard in &mut self.shards {
                match shard.experts.request_step(&mut shard.gpu) {
                    Ok(left) => more |= left,
                    Err(error) => {
                        failure.get_or_insert(error);
                    }
                }
            }
        }
        failure.map_or(Ok(()), Err)
    }

    /// Finish a request begun with [`request_experts_heads`](Self::request_experts_heads): record
    /// the gate/up completion mark and queue the deferred down uploads on every device.
    pub(super) fn request_experts_tails(&mut self) -> Result<()> {
        let mut failure = None;
        for shard in &mut self.shards {
            if let Err(error) = shard.experts.request_end(&mut shard.gpu) {
                failure.get_or_insert(error);
            }
        }
        failure.map_or(Ok(()), Err)
    }

    /// [`Engine::experts_split`]'s one wave when VRAM holds some of its experts and not others:
    /// the others' fills start on every device, the held ones' gate and up run while they land,
    /// then the others'; the activations are summed across devices and every route's down runs at
    /// once. A route's gate and up are its own rows, and down sums the routes in route order, so
    /// the result is that of one launch for every route, whatever VRAM held.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn experts_hits_first(&mut self, layer: usize, first: usize, rows: usize, routes: &[i32], hits: &[usize], misses: &[usize],
                          predicted: &[usize], drive: bool) -> Result<()> {
        let hp = self.hp.clone();
        let (w, ff, k) = (hp.width as u64, hp.expert_ff as u64, hp.experts_used);
        let routed_rows = rows * k;
        let (gate_bytes, down_bytes, kinds) = self.expert_kinds(layer, self.shards[0].rows)?;
        let (offsets, expert_bytes) = ([0, gate_bytes, 2 * gate_bytes], 2 * gate_bytes + down_bytes);
        // A route to an expert of the other list has no slot here (a zero base: skipped).
        let bases = |list: &[usize], slots: &[Buffer]| -> Vec<u64> {
            routes.iter().map(|&expert| list.binary_search(&(expert as usize)).map_or(0, |at| slots[at].base() as u64)).collect()
        };
        // For rows <= 3 (1-2 misses/layer), queue miss gate/up DMAs first and immediately launch
        // hits' gate/up while queuing miss down DMAs in parallel; for rows >= 4 (3+ misses/layer),
        // queue full head+tail DMAs upfront so await_rest never stalls behind a delayed down DMA.
        let split_tails = rows <= 3;
        if split_tails {
            if let Err(error) = self.request_experts_heads(layer, misses) {
                let _ = self.request_experts_tails();
                return Err(error);
            }
        } else {
            self.request_experts(layer, misses)?;
        }
        self.mark("misses requested")?;
        let mut held = Vec::with_capacity(self.shards.len());
        self.stamp(layer, rows, Stamp::ExpertsStart)?;
        let hits_launched: Result<()> = (|| {
            for shard in &mut self.shards {
                let slots = shard.experts.acquire(&mut shard.gpu, layer, hits)?;
                check_slots(shard, layer, hits, &slots, expert_bytes, false)?;
                let work = shard.work.view(first);
                let split = if self.link_pass { shard.rows.sending_product(ACTIVATIONS, 0, true) } else { shard.rows.split(1) };
                shard.gpu.experts(Some(&bases(hits, &slots)), slots[0].bytes, offsets, kinds, w, ff, rows as u64, k as u64, work.x.base(), 0,
                                  Some(work.weights.base()), hp.layers[layer].clamp_routed, true, work.products[0].base(),
                                  work.parts[1].base(), 0, Some(split))?;
                held.push(slots);
            }
            Ok(())
        })();
        let tails = if split_tails { self.request_experts_tails() } else { Ok(()) };
        hits_launched.and(tails)?;
        self.stamp(layer, rows, Stamp::HitsDone)?;
        self.mark("hits' gate/up")?;
        let mut every = Vec::with_capacity(self.shards.len());
        let mut filled = Vec::with_capacity(self.shards.len());
        for (shard, held) in self.shards.iter_mut().zip(&held) {
            // the misses' gate and up start once theirs are in, their downs landing meanwhile
            // (whole fills under DS41_CHECK_SLOTS, whose checksums read every byte)
            let slots = if shard.checks.is_some() { shard.experts.acquire(&mut shard.gpu, layer, misses)? }
                        else { shard.experts.acquire_gate_up(&mut shard.gpu, layer, misses)? };
            check_slots(shard, layer, misses, &slots, expert_bytes, false)?;
            if !predicted.is_empty() {
                shard.experts.prefetch(&mut shard.gpu, layer + 1, predicted, drive)?;
            }
            let work = shard.work.view(first);
            // (the misses' activations complete the device's part of the sum)
            let split = if self.link_pass { shard.rows.sending_product(ACTIVATIONS, 0, false) } else { shard.rows.split(1) };
            shard.gpu.experts(Some(&bases(misses, &slots)), slots[0].bytes, offsets, kinds, w, ff, rows as u64, k as u64, work.x.base(), 0,
                              Some(work.weights.base()), hp.layers[layer].clamp_routed, true, work.products[0].base(),
                              work.parts[1].base(), 0, Some(split))?;
            let both: Vec<u64> = bases(hits, held).into_iter().zip(bases(misses, &slots)).map(|(hit, miss)| hit | miss).collect();
            every.push((both, slots[0].bytes));
            filled.push(slots);
        }
        self.stamp(layer, rows, Stamp::MissesDone)?;
        self.mark("expert fills")?;
        // Every device's share of the activations, the shared expert's too.
        if self.link_pass {
            for shard in &mut self.shards {
                let work = shard.work.view(first);
                shard.gpu.part_receive(ACTIVATIONS, work.products[0].base() as P, (routed_rows + rows) as u64 * ff, work.product.base())?;
            }
            self.flush_peers()?;
        } else {
            let devices: Vec<&Backend> = self.shards.iter().map(|shard| &shard.gpu).collect();
            let outs: Vec<M> = self.shards.iter().map(|shard| shard.work.product.base()).collect();
            let parts: Vec<P> = self.shards.iter().map(|shard| shard.work.products[0].base() as P).collect();
            let firsts: Vec<u64> = self.shards.iter().map(|shard| shard.rows.ffn.0 as u64).collect();
            ops::gather_owned(&devices, &outs, &parts, &firsts, (routed_rows + rows) as u64, self.shards[0].rows.ffn.1 as u64, ff)?;
        }
        self.stamp(layer, rows, Stamp::ActivationsSummed)?;
        for (((shard, (both, slot_bytes)), held), filled) in self.shards.iter_mut().zip(&every).zip(&held).zip(&filled) {
            let work = shard.work.view(first);
            let shared = shard.shared[&layer];
            shard.gpu.experts(Some(&vec![shared.buffer.base() as u64; rows]), shared.buffer.bytes, shared.offsets, shared.kinds, w, ff,
                              rows as u64, 1, work.x.base(), 0, None, hp.layers[layer].clamp_shared, false,
                              work.product.at(routed_rows * ff as usize), work.parts[1].base(), 0, Some(shard.rows.split(2)))?;
            shard.experts.await_rest(&mut shard.gpu)?;
            let split = if self.link_pass { shard.rows.sending(2, EXPERTS) } else { shard.rows.split(2) };
            shard.gpu.experts(Some(both), *slot_bytes, offsets, kinds, w, ff, rows as u64, k as u64, work.x.base(), 0, None,
                              hp.layers[layer].clamp_routed, true, work.product.base(), work.parts[1].base(), 0, Some(split))?;
            check_slots(shard, layer, hits, held, expert_bytes, true)?;
            check_slots(shard, layer, misses, filled, expert_bytes, true)?;
        }
        // Queue every down before slot release can prepare write-backs on the host.
        for shard in &mut self.shards {
            shard.experts.release(&mut shard.gpu)?;
        }
        if self.link_pass { self.flush_peers()?; }
        self.mark("routed experts")
    }

    /// The experts of many rows (`first..n` of a pass), expert by expert: the shared expert over
    /// all of them, then the routed experts in waves, each over every row routed to it (read once
    /// for them all), the next wave's fills started while one computes. On several devices each
    /// runs its rows of every expert: of gate and up into its columns of the activations (the
    /// others zero), summed across devices once a wave, then of down into its columns of its part
    /// of the output.
    pub(super) fn experts_grouped(&mut self, layer: usize, first: usize, n: usize) -> Result<()> {
        let hp = self.hp.clone();
        let (w, ff, k) = (hp.width, hp.expert_ff, hp.experts_used);
        let (rows, split) = (n - first, self.shards.len() > 1);
        // Small prompts keep F32 after the half path regressed served cold TTFT.
        // Each routed GEMV still keeps its <=4 rule inside the linear op.
        let half_gemm = self.settings.half_gemm && rows >= HALF_ROWS;
        let capacity = self.settings.rows.max(self.settings.batch);
        // The routes (alike on every device), grouped by expert, in waves of at most the stores'
        // limit of experts and as many routes as a pass has rows.
        let (mut ids, mut weights) = (vec![0i32; rows * k], vec![0f32; rows * k]);
        {
            let shard = &mut self.shards[0];
            let work = shard.work.view(first);
            shard.gpu.read_buffer(&work.ids, 0, &mut ids)?;
            shard.gpu.read_buffer(&work.weights, 0, &mut weights)?;
        }
        let grouped = moe::Grouped::new(&ids, &weights, k);
        let limit = self.shards.iter().map(|shard| shard.experts.wave_limit()).fold(WAVE, usize::min);
        let waves = grouped.waves(limit, capacity);
        let experts = |wave: &[moe::Span]| -> Vec<usize> { wave.iter().map(|span| span.expert).collect() };
        // (each wave's routes by row, for its outputs' launch on the grouped kernels' path)
        let by_row = (waves.len() <= BY_ROW_WAVES).then(|| grouped.by_row(&waves, rows));
        for shard in &mut self.shards {
            let work = shard.work.clone();
            shard.gpu.write_buffer(&work.route_rows, 0, &grouped.rows)?;
            shard.gpu.write_buffer(&work.route_weights, 0, &grouped.weights)?;
            if let Some(table) = &by_row {
                shard.gpu.write_buffer(&work.by_row, 0, table)?;
            }
            // (the layer's misses stream through, leaving the VRAM's experts to decoding)
            shard.experts.set_streaming(&mut shard.gpu, true)?;
            if let Some(wave) = waves.first() {
                shard.experts.request_bulk(&mut shard.gpu, layer, &experts(wave))?;
            }
        }
        // The shared expert over every row (its down writes this device's columns of the output).
        let (clamp_shared, clamp_routed) = (hp.layers[layer].clamp_shared, hp.layers[layer].clamp_routed);
        for shard in &mut self.shards {
            let (work, scratch, shared) = (shard.work.view(first), shard.active_scratch(), shard.shared[&layer]);
            let (f0, fs) = shard.rows.ffn;
            let role = |r: usize, end: u64| shared.buffer.slice(shared.offsets[r], end - shared.offsets[r]);
            let (gate, up) = (role(0, shared.offsets[1]), role(1, shared.offsets[2]));
            if half_gemm {
                // (gate and up from one FP16 cast of the rows, the products each linear_gemm forms on its own cast)
                let item = |weights, kind, output| Linear { weights, kind, rows: fs as u64, cols: w as u64, first_row: 0, input: work.x.base() as P,
                                                            output };
                shard.gpu.linears(&[item(gate, shared.kinds[0], work.gate.at(f0)), item(up, shared.kinds[1], work.up.at(f0))], rows as u64, 0,
                                  ff as u64, &scratch)?;
            } else {
                shard.gpu.linear_gemm(&gate, shared.kinds[0], fs as u64, w as u64, 0, work.x.base(), 0, rows as u64, work.gate.at(f0), ff as u64,
                                 &scratch, half_gemm)?;
                shard.gpu.linear_gemm(&up, shared.kinds[1], fs as u64, w as u64, 0, work.x.base(), 0, rows as u64, work.up.at(f0), ff as u64,
                                 &scratch, half_gemm)?;
            }
            shard.gpu.swiglu(work.gate.base(), work.up.base(), rows as u64, ff as u64, clamp_shared, None, work.act.base())?;
        }
        if split && half_gemm {
            // Down takes its activations in FP16: each device's columns rounded where they formed and gathered whole, a
            // quarter of the bytes over PCIe of the F32 sum of its columns and zeros, the same FP16 values.
            let devices: Vec<&Backend> = self.shards.iter().map(|shard| &shard.gpu).collect();
            // (ph: another device's gather of the layer before may still read it)
            ops::devices_settle(&devices)?;
            for shard in &mut self.shards {
                let (f0, fs) = shard.rows.ffn;
                shard.gpu.half_rows(shard.work.act.at(f0) as P, ff as u64, fs as u64, rows as u64, shard.work.ph.base())?;
            }
            let devices: Vec<&Backend> = self.shards.iter().map(|shard| &shard.gpu).collect();
            let outs: Vec<M> = self.shards.iter().map(|shard| shard.work.ah.base()).collect();
            let parts: Vec<P> = self.shards.iter().map(|shard| shard.work.ph.base() as P).collect();
            let firsts: Vec<u64> = self.shards.iter().map(|shard| shard.rows.ffn.0 as u64).collect();
            ops::gather_columns(&devices, &outs, &parts, &firsts, rows as u64, self.shards[0].rows.ffn.1 as u64, ff as u64)?;
            for shard in &mut self.shards {
                let (work, scratch, shared) = (shard.work.view(first), shard.active_scratch(), shard.shared[&layer]);
                let (h0, hs) = shard.rows.hidden;
                let down = shared.buffer.slice(shared.offsets[2], shared.buffer.bytes - shared.offsets[2]);
                shard.gpu.linear_gemm_half(&down, shared.kinds[2], hs as u64, ff as u64, 0, work.ah.base() as P, rows as u64,
                                           work.parts[1].at(h0), w as u64, &scratch)?;
            }
        } else {
            self.sum_activations(rows)?;
            for shard in &mut self.shards {
                let (work, scratch, shared) = (shard.work.view(first), shard.active_scratch(), shard.shared[&layer]);
                let (h0, hs) = shard.rows.hidden;
                let down = shared.buffer.slice(shared.offsets[2], shared.buffer.bytes - shared.offsets[2]);
                let (input, target) = (if split { work.act_sum } else { work.act }, if split { work.parts[1] } else { work.out });
                shard.gpu.linear_gemm(&down, shared.kinds[2], hs as u64, ff as u64, 0, input.base(), 0, rows as u64, target.at(h0),
                                      w as u64, &scratch, half_gemm)?;
            }
        }
        self.mark("shared expert")?;
        let (gate_bytes, down_bytes, kinds) = self.expert_kinds(layer, self.shards[0].rows)?;
        // When the next layer's rows route to nearly every expert, its first wave (its first experts)
        // starts its reads behind this layer's last wave, through the next layer's attention.
        let next_rows = if self.settings.layers.contains(&(layer + 1)) { n - self.rows_of(layer + 1, n).2 } else { 0 };
        let active_experts = self.settings.expert_keep.as_ref().map_or(hp.experts, |keep| keep.keep());
        let ahead: Vec<usize> = if next_rows * k >= AHEAD * active_experts {
            match &self.settings.expert_keep {
                Some(keep) => keep.kept_sorted(layer + 1).iter().copied().take(limit).collect(),
                None => (0..limit.min(hp.experts)).collect(),
            }
        } else {
            Vec::new()
        };
        // An FP16 pass on RDNA4 runs a wave's experts in one grouped launch a stage, decoding their
        // slots' quantized weights straight into WMMA fragments. Each expert's weights expanded
        // into VRAM for a GEMM of its own held a GPU ~4.6 s of a 10.7K-token prompt.
        let wmma = half_gemm && self.slot_wmma && {
            let shard = &self.shards[0];
            let ((_, fs), (_, hs)) = (shard.rows.ffn, shard.rows.hidden);
            shard.gpu.slot_moe_supported(kinds, w as u64, fs as u64, ff as u64, hs as u64)?
        };
        if wmma {
            for shard in &mut self.shards {
                let work = shard.work.view(first);
                shard.gpu.half_values(work.x.base(), (rows * w) as u64, work.xh.base())?;
            }
        }
        // (a wave's experts as the grouped kernels take them: slots, grouped rows from the wave's
        // first, route counts)
        let slot_wave = |slots: &[Buffer], wave: &[moe::Span]| -> (Vec<u64>, Vec<u32>, Vec<u32>) {
            (slots.iter().map(|slot| slot.base() as u64).collect(), wave.iter().map(|span| (span.first - wave[0].first) as u32).collect(),
             wave.iter().map(|span| span.routes as u32).collect())
        };
        for (index, wave) in waves.iter().enumerate() {
            // A wave's gate and up write the activations again: each device first waits until the
            // others' last sum (the shared expert's, or the wave before's) has read its activations,
            // which a sum reads where they lie.
            if split {
                let devices: Vec<&Backend> = self.shards.iter().map(|shard| &shard.gpu).collect();
                ops::devices_settle(&devices)?;
            }
            let mut acquired = Vec::with_capacity(self.shards.len());
            // (under DS41_PROFILE: the host's share of the fills, apart from the devices' wait)
            let (mut acquiring, mut prefetching) = (0f64, 0f64);
            // (every device's next fills queued before any waits; this wave requested first, which holds its hits,
            // so that the next wave's guesses take none of them)
            for shard in &mut self.shards {
                let started = std::time::Instant::now();
                if index > 0 {
                    shard.experts.request_bulk(&mut shard.gpu, layer, &experts(wave))?;
                }
                if let Some(next) = waves.get(index + 1) {
                    shard.experts.prefetch_wave(&mut shard.gpu, layer, &experts(next), true)?;
                } else if !ahead.is_empty() {
                    shard.experts.prefetch_bulk(&mut shard.gpu, layer + 1, &ahead, true)?;
                }
                prefetching += started.elapsed().as_secs_f64();
            }
            for shard in &mut self.shards {
                let started = std::time::Instant::now();
                acquired.push(shard.experts.acquire(&mut shard.gpu, layer, &experts(wave))?);
                check_slots(shard, layer, &experts(wave), acquired.last().unwrap(), 2 * gate_bytes + down_bytes, false)?;
                acquiring += started.elapsed().as_secs_f64();
            }
            if let Some((_, phases)) = self.profile.as_mut() {
                *phases.entry("fills: acquire on the host").or_default() += acquiring;
                *phases.entry("fills: prefetch on the host").or_default() += prefetching;
                *phases.entry("fills: waves (count)").or_default() += 1.0;
            }
            self.mark("expert fills")?;
            let base = wave[0].first;
            let routes = wave.iter().map(|span| span.routes).sum::<usize>();
            for (shard, slots) in self.shards.iter_mut().zip(&acquired) {
                let (work, shape) = (shard.work.view(first), shard.expert_shape(&hp, gate_bytes, down_bytes, kinds));
                if wmma {
                    // the wave's FP16 products (this device's columns)
                    let ((_, fs), (_, hs)) = (shard.rows.ffn, shard.rows.hidden);
                    let (bases, firsts, counts) = slot_wave(slots, wave);
                    let grouped = ops::SlotWave { bases: &bases, firsts: &firsts, counts: &counts, gate_bytes, kinds, width: w as u64,
                                                  ffn_share: fs as u64, ffn: ff as u64, hidden_share: hs as u64, tables: &work.tables };
                    shard.gpu.slot_moe_gate_up(&grouped, work.route_rows.at(base), rows as u64, work.xh.base(), clamp_routed,
                                               work.route_weights.at(base), work.ph.base())?;
                    continue;
                }
                let active_scratch = shard.active_scratch();
                let scratch = moe::Scratch { gemm: &active_scratch, half_gemm, input: &work.xe, gate: &work.gate, up: &work.up, output: &work.y };
                for (span, slot) in wave.iter().zip(slots) {
                    moe::gate_up(&mut shard.gpu, slot, &shape, &scratch, work.x.base(), rows, work.route_rows.at(span.first),
                                 work.route_weights.at(span.first), span.routes, clamp_routed, work.act.at((span.first - base) * ff))?;
                }
            }
            if wmma && split {
                // every device's columns of the wave's FP16 products, gathered from each into every
                // one: the activations whole, as down takes them. (The F32 sum across devices of each
                // one's columns and zeros moved four times the bytes over PCIe: ~1.1 s of a 10.7K-token
                // prompt's 1.5 s of sums on each GPU.)
                let devices: Vec<&Backend> = self.shards.iter().map(|shard| &shard.gpu).collect();
                let outs: Vec<M> = self.shards.iter().map(|shard| shard.work.ah.base()).collect();
                let parts: Vec<P> = self.shards.iter().map(|shard| shard.work.ph.base() as P).collect();
                let firsts: Vec<u64> = self.shards.iter().map(|shard| shard.rows.ffn.0 as u64).collect();
                ops::gather_columns(&devices, &outs, &parts, &firsts, routes as u64, self.shards[0].rows.ffn.1 as u64, ff as u64)?;
            } else if !wmma {
                self.sum_activations(routes)?;
            }
            for (shard, slots) in self.shards.iter_mut().zip(&acquired) {
                let (work, shape) = (shard.work.view(first), shard.expert_shape(&hp, gate_bytes, down_bytes, kinds));
                let (input, target) = (if split { work.act_sum } else { work.act }, if split { work.parts[1] } else { work.out });
                if wmma {
                    // the whole width's FP16 activations (one device: its products are the whole width),
                    // down into this device's columns of the wave's rows, added to their rows' output
                    let ((_, fs), (h0, hs)) = (shard.rows.ffn, shard.rows.hidden);
                    let (bases, firsts, counts) = slot_wave(slots, wave);
                    let grouped = ops::SlotWave { bases: &bases, firsts: &firsts, counts: &counts, gate_bytes, kinds, width: w as u64,
                                                  ffn_share: fs as u64, ffn: ff as u64, hidden_share: hs as u64, tables: &work.tables };
                    let product = if split { work.ah.base() } else { work.ph.base() };
                    shard.gpu.slot_moe_down(&grouped, product, work.y.at(h0), w as u64)?;
                    if let Some(table) = &by_row {
                        // each row's routes in the wave's order, this device's columns: as an expert at a time adds them
                        shard.gpu.scatter_rows(work.y.at(h0) as P, routes as u64, work.by_row.at(index * (rows + 1)) as P,
                                               work.by_row.base() as P, table.len() as u64, rows as u64, hs as u64, w as u64,
                                               target.at(h0))?;
                    } else {
                        // (an expert's routes at a time: a row routes to several experts of a wave, and a
                        // scatter's adds to one row race; an expert's routes are of distinct rows)
                        for span in wave.iter() {
                            shard.gpu.scatter_add(work.y.at((span.first - base) * w), work.route_rows.at(span.first), span.routes as u64,
                                                  w as u64, target.base(), rows as u64)?;
                        }
                    }
                } else {
                    let active_scratch = shard.active_scratch();
                let scratch = moe::Scratch { gemm: &active_scratch, half_gemm, input: &work.xe, gate: &work.gate, up: &work.up, output: &work.y };
                    for (span, slot) in wave.iter().zip(slots) {
                        moe::down(&mut shard.gpu, slot, &shape, &scratch, input.at((span.first - base) * ff), span.routes,
                                  work.route_rows.at(span.first), target.base(), rows)?;
                    }
                }
                check_slots(shard, layer, &experts(wave), slots, 2 * gate_bytes + down_bytes, true)?;
                shard.experts.release(&mut shard.gpu)?;
            }
        }
        for shard in &mut self.shards {
            shard.experts.set_streaming(&mut shard.gpu, false)?;
        }
        self.mark("routed experts")
    }

    /// With several devices: every device's `act_sum` = the sum of the devices' `act` (each its
    /// columns of `routes` rows of the expert width, the others zero), gathered: only the others'
    /// columns cross the bus.
    pub(super) fn sum_activations(&mut self, routes: usize) -> Result<()> {
        if self.shards.len() == 1 || routes == 0 {
            return Ok(());
        }
        let devices: Vec<&Backend> = self.shards.iter().map(|shard| &shard.gpu).collect();
        let outs: Vec<M> = self.shards.iter().map(|shard| shard.work.act_sum.base()).collect();
        let parts: Vec<P> = self.shards.iter().map(|shard| shard.work.act.base() as P).collect();
        let firsts: Vec<u64> = self.shards.iter().map(|shard| shard.rows.ffn.0 as u64).collect();
        ops::gather_owned(&devices, &outs, &parts, &firsts, routes as u64, self.shards[0].rows.ffn.1 as u64, self.hp.expert_ff as u64)
    }
}
