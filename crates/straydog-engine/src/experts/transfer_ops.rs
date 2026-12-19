//! Expert slot upload/download streaming, drive-read pumping, eviction, and host arena allocation.

use crate::gpu::{Backend, Result};
use crate::ops::Buffer;
use crate::transfer::{Mark, Stream};
use super::*;

impl DeviceExperts {
    pub(super) fn slot_buffer(&self, slot: usize) -> Buffer {
        let entry = &self.slots[slot];
        if let Some(place) = entry.place {
            return place;
        }
        let class = &self.classes[entry.class];
        class.vram.slice((slot - class.first) as u64 * class.vram_bytes, class.vram_bytes)
    }

    /// Mark `slot` just used (its place in the LRU order).
    /// The LRU order as [`hold`](Self::hold)s since the last call would have left it.
    ///
    /// An expert filled for the pass that now releases it (`fresh`) does not take the place of one just used: it goes in at the
    /// probation's depth from the cold end (`probation` of the class's slots in a thousand), and takes the place of one just used
    /// only when a later pass uses it again. A route's expert that no later token wants is then given up before the experts that
    /// passes keep coming back to, which plain LRU order let it push out. On the accesses of a DeepSeek-V4.1 server answering the fixed
    /// scenarios (two R9700, UD-IQ1_M, 3.2 million accesses of 14,789 experts in about 5,900 slots a GPU), a simulation of the orders
    /// gives 13.0% fewer misses for a tenth of the slots than plain LRU's 6.19% of accesses (a twentieth 11.4%, a fifth 10.5%, a half
    /// 4.1%; 2Q and ARC with their histories 0.5% to 1.8%; least use count among the coldest more misses; the optimum 58.8% fewer).
    /// Which experts are computed does not change, nor a logit. `STRAYDOG_EXPERT_PROBATION=0` keeps plain LRU order.
    pub(super) fn settle_touches(&mut self) {
        // (LRFU keeps a new expert's place by its score: no probation unless explicitly set)
        let probation = self.probation.unwrap_or_else(|| if self.lrfu.is_some() { 0 } else { probation() });
        let mut depth: Vec<Option<Option<u64>>> = vec![None; self.classes.len()];
        let mut raised: Vec<usize> = Vec::new();
        for (slot, mut used) in std::mem::take(&mut self.touched) {
            let class = self.slots[slot].class;
            // (LRFU: the expert's score raised by one use, once a release however often it was held; a streaming prefill's uses do not
            // raise it: one takes nearly every expert of a layer, which made every score alike, and on 2 R9700s serving the store with them
            // missed 3.1% fewer than an LRU of the same decode uses where the replay of LRFU missed ~5% fewer, 2026-11-20)
            let active = self.active_slots(class).max(1) as f64;
            if let (Some(lrfu), Some(key)) = (self.lrfu.as_mut(), self.slots[slot].key) {
                let class_slots = active;
                if raised.contains(&slot) || self.streaming {
                    used = lrfu_order(lrfu.scores.get(&key).copied().unwrap_or(0.0));
                } else {
                    raised.push(slot);
                    let time = lrfu.uses[class];
                    lrfu.uses[class] += 1;
                    let score = crate::reuse::lrfu_raise(lrfu.scores.get(&key).copied(), time, crate::reuse::lrfu_rate(lrfu.times * class_slots));
                    lrfu.scores.insert(key, score);
                    used = lrfu_order(score);
                }
            }
            // (every hold of a fresh slot in this pass: a request's fill holds it, and the acquire after it again)
            if self.slots[slot].fresh && probation > 0 && self.slots[slot].key.is_some() {
                // (the stamp of the slot at the probation's depth, found once a class a release: the fresh ones of a pass share it)
                let stamp = *depth[class].get_or_insert_with(|| {
                    let lru = &self.classes[class].lru;
                    let at = lru.len() * probation / 1000;
                    if at == 0 { None } else { lru.iter().nth(at).map(|&(stamp, _)| stamp) }
                });
                if let Some(stamp) = stamp {
                    used = used.min(stamp);
                }
            }
            let entry = &mut self.slots[slot];
            let lru = &mut self.classes[entry.class].lru;
            if entry.key.is_some() {
                lru.remove(&(entry.used, slot));
                lru.insert((used, slot));
            }
            entry.used = used;
        }
    }

    pub(super) fn touch(&mut self, slot: usize) {
        self.clock += 1;
        // (LRFU: a fill takes its expert's score as it stands; the release after its use raises it)
        let used = match (self.lrfu.as_ref(), self.slots[slot].key) {
            (Some(lrfu), Some(key)) => lrfu_order(lrfu.scores.get(&key).copied().unwrap_or(0.0)),
            _ => self.clock,
        };
        let entry = &mut self.slots[slot];
        let lru = &mut self.classes[entry.class].lru;
        if entry.key.is_some() {
            lru.remove(&(entry.used, slot));
            lru.insert((used, slot));
        }
        entry.used = used;
    }

    /// Keep `slot` until the next release, as just used. Its place in the LRU order moves at the
    /// release (a held slot is no victim meanwhile): every hit's tree update otherwise stands between
    /// the routes and a device's launch, while the GPU waits.
    pub(super) fn hold(&mut self, slot: usize) {
        self.clock += 1;
        self.touched.push((slot, self.clock));
        let entry = &mut self.slots[slot];
        entry.speculative = false;
        entry.warmed = false;
        entry.held = true;
        self.in_use.push(slot);
    }

    /// Give VRAM slot `slot` (holding `key`) up: out of the map and the LRU order, onto the free list.
    pub(super) fn empty_slot(&mut self, slot: usize) -> Option<Key> {
        let entry = &mut self.slots[slot];
        let key = entry.key.take()?;
        self.vram_changes += 1;
        entry.speculative = false;
        entry.warmed = false;
        entry.fresh = false;
        let class = &mut self.classes[entry.class];
        class.lru.remove(&(entry.used, slot));
        class.free.push_back(slot);
        self.map.remove(&key);
        // (the host tier alone holds it now, as if just written back)
        if let Some(&host) = self.host_map.get(&key) {
            let entry = &mut self.host[host];
            let class = &mut self.classes[entry.class];
            if class.copies.remove(&(entry.used, host)) {
                class.host_lru.remove(&(entry.used, host));
                self.clock += 1;
                entry.used = self.clock;
                class.host_lru.insert((entry.used, host));
            } else if class.cold_lru.remove(&(entry.used, host)) {
                self.clock += 1;
                entry.used = self.clock;
                class.cold_lru.insert((entry.used, host));
            }
        }
        Some(key)
    }

    /// A VRAM slot for `key`, its fill queued (uploaded now, or once its drive reads land).
    pub(super) fn fill(&mut self, gpu: &mut Backend, key: Key, urgent: bool, chunk: u64) -> Result<usize> {
        let class = self.class_of.get(key.0 as usize).copied().flatten().ok_or_else(|| format!("layer {} has no routed experts", key.0))?;
        let slot = self.free_slot(gpu, class)?;
        self.vram_changes += 1;
        self.map.insert(key, slot);
        self.slots[slot].key = Some(key);
        self.slots[slot].streamed = self.streaming;
        self.slots[slot].fresh = !self.streaming;
        self.classes[class].lru.insert((self.slots[slot].used, slot));
        self.touch(slot);
        let stream = if urgent { Stream::Upload } else { Stream::LaterUpload };
        let filled = match self.host_map.get(&key).copied() {
            Some(host) if !matches!(self.host[host].content, Content::Reading(_)) => {
                self.counts.host_hits += 1;
                let uploaded = if self.deferring {
                    self.upload_head(gpu, slot, host, stream, false).map(|tail| self.tails.push(tail))
                } else {
                    self.upload(gpu, slot, host, stream)
                };
                uploaded.inspect_err(|_| self.discard(host, Some(slot)))
            }
            Some(host) => {
                self.slots[slot].waiting = Some(host);
                self.host[host].waiter = Some(slot);
                Ok(())
            }
            None => {
                self.counts.drive_reads += 1;
                // A pass's fill uploads each chunk as it lands (prefetches, and a layer whose slots
                // keep some columns, upload once every chunk is in).
                let streamed = urgent && !self.layout.columns.keys().any(|&(layer, _)| layer == key.0 as usize);
                let started = if streamed { self.start_stream(slot) } else { Ok(()) };
                started.and_then(|()| self.read(gpu, key, urgent, streamed, chunk)).map(|host| {
                    self.slots[slot].waiting = Some(host);
                    self.host[host].waiter = Some(slot);
                })
            }
        };
        if filled.is_err() && self.slots[slot].key == Some(key) {
            self.empty_slot(slot);
        }
        filled.map(|()| slot)
    }

    /// Upload host slot `host` into VRAM slot `slot` on `stream`; the host tier gives the expert up.
    pub(super) fn upload(&mut self, gpu: &mut Backend, slot: usize, host: usize, stream: Stream) -> Result<()> {
        let tail = self.upload_head(gpu, slot, host, stream, true)?;
        self.copy_tail(gpu, &tail)?;
        let mark = gpu.mark(stream)?;
        self.uploaded(slot, host, stream, mark);
        Ok(())
    }

    /// The first part of [`upload`](Self::upload): the gate and up, then the slot's `ready_first`
    /// (with `mark`; else [`upload_tails`](Self::upload_tails) sets it, one mark behind every
    /// gate and up it queues: an event between two copies of a stream left its DMA engine idle
    /// ~15 us, more than a copy's own setup).
    pub(super) fn upload_head(&mut self, gpu: &mut Backend, slot: usize, host: usize, stream: Stream, mark: bool) -> Result<Tail> {
        let (layer, expert) = self.slots[slot].key.ok_or("an upload into an empty slot")?;
        if self.slots[slot].taken_back {
            return Err("an upload into a lent expert slot its lender has back".into());
        }
        if let Some(error) = &self.host[host].failed {
            return Err(error.clone());
        }
        // The slot's previous expert: its last compute use and any download from it come first.
        for guard in std::mem::take(&mut self.slots[slot].guards).into_iter().flatten() {
            gpu.wait_mark(stream, guard)?;
        }
        let base = self.host_pointer(host);
        let target = self.slot_buffer(slot);
        let mut at = 0;
        match self.host[host].content {
            Content::Read => {
                let plan = self.layout.read_plan(layer as usize, expert as usize)?;
                let head_roles = plan.len().saturating_sub(1).max(1);
                for span in plan.into_iter().take(head_roles) {
                    // SAFETY: the host slot holds this expert as read, and gives it up in the tail
                    // (only a resident store keeps columns: no CPU reads its host slots).
                    let bytes = unsafe { span.keep_columns(base) };
                    // SAFETY: the host slot holds this expert until the tail's mark completes (busy).
                    unsafe { gpu.transfer(stream, &target, at, base.add(span.data as usize), bytes)? };
                    at += bytes;
                }
            }
            Content::Packed(written) => {
                gpu.wait_mark(stream, written)?;
                let roles = self.layout.roles(layer as usize)?;
                let head_roles = roles.len().saturating_sub(1).max(1);
                at = roles.iter().take(head_roles).map(|role| role.bytes).sum::<u64>();
                // SAFETY: as above.
                unsafe { gpu.transfer(stream, &target, 0, base, at)? };
            }
            Content::Reading(_) => return Err("an upload of an expert still being read".into()),
        }
        self.slots[slot].ready_first = if mark { Some((stream, gpu.mark(stream)?)) } else { None };
        // Out of the host tier's LRU until the tail: no read or write-back takes the slot meanwhile.
        let entry = &self.host[host];
        let class = &mut self.classes[entry.class];
        class.host_lru.remove(&(entry.used, host));
        class.cold_lru.remove(&(entry.used, host));
        Ok(Tail { slot, host, stream, at })
    }

    /// The rest of [`upload`](Self::upload), queued: the down.
    pub(super) fn copy_tail(&mut self, gpu: &mut Backend, tail: &Tail) -> Result<()> {
        let &Tail { slot, host, stream, mut at } = tail;
        let (layer, expert) = self.slots[slot].key.ok_or("an upload into an empty slot")?;
        let base = self.host_pointer(host);
        let target = self.slot_buffer(slot);
        match self.host[host].content {
            Content::Read => {
                let plan = self.layout.read_plan(layer as usize, expert as usize)?;
                let head_roles = plan.len().saturating_sub(1).max(1);
                for span in plan.into_iter().skip(head_roles) {
                    // SAFETY: as in upload_head.
                    let bytes = unsafe { span.keep_columns(base) };
                    // SAFETY: the host slot holds this expert until the mark after the copies completes (busy).
                    unsafe { gpu.transfer(stream, &target, at, base.add(span.data as usize), bytes)? };
                    at += bytes;
                }
            }
            Content::Packed(_) => {
                let bytes = self.layout.roles(layer as usize)?.iter().map(|role| role.bytes).sum::<u64>();
                if bytes > at {
                    // SAFETY: as above.
                    unsafe { gpu.transfer(stream, &target, at, base.add(at as usize), bytes - at)? };
                }
            }
            Content::Reading(_) => return Err("an upload of an expert still being read".into()),
        }
        Ok(())
    }

    /// Upload the downs [`request`](Self::request) left for after every gate and up: first one
    /// mark behind all the gates and ups (each slot's `ready_first`), then the downs, then one
    /// mark behind them all (each slot's `ready`, and the host tier gives its expert up). A pass
    /// waits only for the newest mark of a stream among the slots it takes, so a mark for each
    /// expert was never needed, and each cost its stream ~15 us of idle DMA. Each down that fails
    /// empties its slot, and the first failure returns once all are queued.
    pub(super) fn upload_tails(&mut self, gpu: &mut Backend) -> Result<()> {
        let mut first_error = None;
        let tails = std::mem::take(&mut self.tails);
        for stream in [Stream::Upload, Stream::LaterUpload] {
            if !tails.iter().any(|tail| tail.stream == stream) {
                continue;
            }
            match gpu.mark(stream) {
                Ok(mark) => {
                    for tail in tails.iter().filter(|tail| tail.stream == stream) {
                        self.slots[tail.slot].ready_first = Some((stream, mark));
                    }
                }
                Err(error) => {
                    first_error.get_or_insert(error);
                }
            }
        }
        let mut queued = Vec::with_capacity(tails.len());
        for tail in tails {
            match self.copy_tail(gpu, &tail) {
                Ok(()) => queued.push(tail),
                Err(error) => {
                    self.discard(tail.host, Some(tail.slot));
                    first_error.get_or_insert(error);
                }
            }
        }
        for stream in [Stream::Upload, Stream::LaterUpload] {
            if !queued.iter().any(|tail| tail.stream == stream) {
                continue;
            }
            match gpu.mark(stream) {
                Ok(mark) => {
                    for tail in queued.iter().filter(|tail| tail.stream == stream) {
                        self.uploaded(tail.slot, tail.host, stream, mark);
                    }
                }
                Err(error) => {
                    for tail in queued.iter().filter(|tail| tail.stream == stream) {
                        self.discard(tail.host, Some(tail.slot));
                    }
                    first_error.get_or_insert(error);
                }
            }
        }
        first_error.map_or(Ok(()), Err)
    }

    /// VRAM slot `slot` holds host slot `host`'s expert once `stream` passes `mark` (its gate and
    /// up at its `ready_first`). The host tier keeps its copy while it has room: an expert leaving
    /// VRAM then costs no write-back. Beside its misses' uploads, those write-backs took 2.8 of a
    /// DeepSeek-V4.1 3-row pass's 30 ms on two R9700s (34 misses a pass), the bits unchanged.
    pub(super) fn uploaded(&mut self, slot: usize, host: usize, stream: Stream, mark: Mark) {
        self.slots[slot].ready = Some((stream, mark));
        self.vram_changes += 1;
        self.slots[slot].waiting = None;
        let cold = self.host[host].key.is_some_and(|key| !self.is_allowed(key));
        if cold {
            let class_idx = self.host[host].class;
            let cap = self.classes[class_idx].cold_capacity;
            if cap > 0 && self.host[host].key.is_some() {
                self.clock += 1;
                let entry = &mut self.host[host];
                entry.busy = Some(mark);
                entry.waiter = None;
                entry.used = self.clock;
                self.classes[class_idx].cold_lru.insert((entry.used, host));
                while self.classes[class_idx].cold_lru.len() > cap {
                    let Some(&oldest) = self.classes[class_idx].cold_lru.iter().next() else { break };
                    self.classes[class_idx].cold_lru.remove(&oldest);
                    let old_host = oldest.1;
                    if let Some(old_key) = self.host[old_host].key.take() {
                        self.host_map.remove(&old_key);
                        self.classes[class_idx].host_free.push_back(old_host);
                    }
                }
                return;
            }
        }
        let keeps = !cold && (self.classes[self.host[host].class].host_capacity > 0 || self.slots[slot].streamed);
        if keeps && self.host[host].key.is_some() {
            // (back in its LRU as just used)
            self.clock += 1;
            let entry = &mut self.host[host];
            entry.busy = Some(mark);
            entry.waiter = None;
            entry.used = self.clock;
            let class = &mut self.classes[entry.class];
            class.host_lru.insert((entry.used, host));
            // (a copy until its slot empties: that may already have been a failed fill's)
            if self.slots[slot].key == entry.key {
                class.copies.insert((entry.used, host));
            }
            return;
        }
        let entry = &mut self.host[host];
        entry.busy = Some(mark);
        entry.waiter = None;
        if let Some(key) = entry.key.take() {
            self.host_map.remove(&key);
            let class = &mut self.classes[entry.class];
            class.host_lru.remove(&(entry.used, host));
            class.cold_lru.remove(&(entry.used, host));
            class.host_free.push_back(host);
        }
    }

    /// A streamed fill of VRAM slot `slot`: no upload of it is known yet.
    pub(super) fn start_stream(&mut self, slot: usize) -> Result<()> {
        let entry = &mut self.slots[slot];
        if entry.taken_back {
            return Err("an upload into a lent expert slot its lender has back".into());
        }
        entry.ready = None;
        entry.ready_first = None;
        Ok(())
    }

    /// A landed chunk of a streamed fill's read: its role bytes go to the waiting VRAM slot on the
    /// upload stream (the first after the slot's previous expert: its last compute use, a download
    /// from it), and once the gate's and up's chunks are all in, the slot's `ready_first`.
    /// Nothing after a chunk of the read failed (the fill is then dropped: see [`pump`](Self::pump)).
    pub(super) fn stream_chunk(&mut self, gpu: &mut Backend, host: usize, chunk: Chunk) -> Result<()> {
        let entry = &self.host[host];
        let Some(slot) = entry.waiter.filter(|_| entry.streamed && entry.failed.is_none() && !entry.skipped) else { return Ok(()) };
        if self.slots[slot].taken_back {
            return Err("an upload into a lent expert slot its lender has back".into());
        }
        if !self.host[host].copied {
            self.host[host].copied = true;
            for guard in std::mem::take(&mut self.slots[slot].guards).into_iter().flatten() {
                gpu.wait_mark(Stream::Upload, guard)?;
            }
        }
        if chunk.bytes > 0 {
            let base = self.host_pointer(host);
            let target = self.slot_buffer(slot);
            // SAFETY: the chunk's bytes lie inside the host slot, read and checked; the host slot
            // keeps them until the fill's last mark completes (busy).
            unsafe { gpu.transfer(Stream::Upload, &target, chunk.vram, base.add(chunk.host as usize), chunk.bytes)? };
        }
        if chunk.head {
            self.host[host].head -= 1;
            if self.host[host].head == 0 {
                self.slots[slot].ready_first = Some((Stream::Upload, gpu.mark(Stream::Upload)?));
            }
        }
        Ok(())
    }

    /// Start reading `key` from the drive into a host slot (a staging slot when the host tier
    /// holds nothing). With `streamed`, the VRAM slot the caller then makes its waiter uploads
    /// each chunk's role bytes as the chunk lands (roles back to back: a layer without kept
    /// columns), so that only the last chunk's copy follows the last read.
    pub(super) fn read(&mut self, gpu: &mut Backend, key: Key, urgent: bool, streamed: bool, chunk_bytes: u64) -> Result<usize> {
        let class = self.class_of[key.0 as usize].ok_or("a read for a layer without routed experts")?;
        let cold = !self.is_allowed(key);
        let host = self.free_host(gpu, class, cold)?;
        let plan = self.layout.read_plan(key.0 as usize, key.1 as usize)?;
        self.counts.drive_bytes += plan.iter().map(|span| span.len).sum::<u64>();
        let base = self.host_pointer(host);
        let cancel = Arc::new(AtomicBool::new(false));
        let mut jobs = Vec::new();
        let (mut vram, mut head) = (0u64, 0u32);
        let head_roles = plan.len().saturating_sub(1).max(1);
        for (role, span) in plan.into_iter().enumerate() {
            let handle = self.layout.files[span.file].0.clone();
            let mut done = 0;
            while done < span.len {
                let piece = chunk_bytes.min(span.len - done);
                // the role's bytes in this piece of the span, and where they go in the VRAM slot
                let (from, to) = ((span.at + done).max(span.data), (span.at + done + piece).min(span.data + span.bytes));
                let chunk = Chunk { host: from, vram: vram + from.saturating_sub(span.data), bytes: to.saturating_sub(from), head: role < head_roles };
                head += u32::from(chunk.head);
                jobs.push(ReadJob {
                    file: handle.clone(), offset: span.offset + done, len: piece,
                    // SAFETY: inside the host slot (its class's host_bytes covers every role's whole blocks).
                    target: HostPointer(unsafe { base.add((span.at + done) as usize) }),
                    verifier: self.layout.verifier.clone().map(|verify| (verify, span.file)),
                    done: self.done_tx.clone(), slot: host, chunk,
                    latency: urgent && chunk_bytes == CHUNK, cancelled: cancel.clone(),
                });
                done += piece;
            }
            vram += span.bytes;
        }
        let entry = &mut self.host[host];
        entry.key = Some(key);
        entry.content = Content::Reading(jobs.len() as u32);
        entry.cancel = cancel;
        entry.skipped = false;
        entry.streamed = streamed;
        entry.head = head;
        entry.copied = false;
        entry.rank = None;
        self.reading += 1;
        self.host_map.insert(key, host);
        self.reader.submit(jobs, urgent);
        Ok(host)
    }

    /// Take finished drive reads; upload the fills waiting for them. With `block`, wait for at
    /// least one read first.
    ///
    /// An expert whose read failed (an I/O error, or a block that did not verify) leaves both
    /// tiers: its bytes are never uploaded, and a later use reads it again. Only a pass holding
    /// the expert fails with it; a read no pass waits for (a prefetch) fails nothing, whichever
    /// call happens to take it, and is counted. Every landed read is accounted for before the
    /// first error returns.
    pub(super) fn pump(&mut self, gpu: &mut Backend, block: bool) -> Result<()> {
        let mut landed = Vec::new();
        if block {
            if self.reading == 0 {
                return Err("a wait for expert reads with none in flight".into());
            }
            let started = std::time::Instant::now();
            let message = self.done_rx.recv().map_err(|_| "the expert reader stopped")?;
            self.counts.wait_seconds += started.elapsed().as_secs_f64();
            landed.push(message);
        }
        landed.extend(self.done_rx.try_iter());
        let mut first_error = None;
        for (host, chunk, result) in landed {
            let entry = &mut self.host[host];
            let read = matches!(result, Landed::Read);
            match result {
                Landed::Read => {}
                Landed::Skipped => entry.skipped = true,
                Landed::Failed(error) => {
                    entry.failed.get_or_insert(error);
                }
            }
            let Content::Reading(left) = entry.content else { continue };
            if read {
                if let Err(error) = self.stream_chunk(gpu, host, chunk) {
                    self.host[host].failed.get_or_insert(error);
                }
            }
            let entry = &mut self.host[host];
            entry.content = if left > 1 { Content::Reading(left - 1) } else { Content::Read };
            if left > 1 {
                continue;
            }
            self.reading -= 1;
            let waiting = entry.waiter;
            let streamed = std::mem::take(&mut entry.streamed);
            if streamed && entry.copied && (entry.skipped || entry.failed.is_some()) {
                if let Some(slot) = waiting {
                    // Chunks already copied into the slot (after its guards), and ops queued once its
                    // gate and up were in: the slot's next fill and the host slot's next read wait
                    // for them.
                    match (gpu.mark(Stream::Upload), gpu.mark(Stream::Compute)) {
                        (Ok(copies), Ok(uses)) => {
                            self.slots[slot].guards = [Some(uses), Some(copies)];
                            self.host[host].busy = Some(copies);
                        }
                        (Err(error), _) | (_, Err(error)) => {
                            first_error.get_or_insert(error);
                        }
                    }
                }
            }
            if std::mem::take(&mut self.host[host].skipped) {
                // A cancelled prefetch: its slots are free again, nothing failed.
                self.host[host].failed = None;
                self.discard(host, waiting);
                continue;
            }
            if let Some(error) = self.host[host].failed.take() {
                let needed = waiting.is_some_and(|slot| self.slots[slot].held);
                self.discard(host, waiting);
                if needed {
                    first_error.get_or_insert(error);
                } else {
                    self.counts.failed_unwaited += 1;
                }
                continue;
            }
            match waiting {
                Some(slot) if streamed => {
                    // every chunk is in: the fill completes with the last one's copy
                    match gpu.mark(Stream::Upload) {
                        Ok(mark) => {
                            if self.slots[slot].ready_first.is_none() {
                                self.slots[slot].ready_first = Some((Stream::Upload, mark));
                            }
                            self.uploaded(slot, host, Stream::Upload, mark);
                        }
                        Err(error) => {
                            self.discard(host, Some(slot));
                            first_error.get_or_insert(error);
                        }
                    }
                }
                Some(slot) => {
                    let stream = if self.slots[slot].speculative || !self.slots[slot].held { Stream::LaterUpload } else { Stream::Upload };
                    if let Err(error) = self.upload(gpu, slot, host, stream) {
                        self.discard(host, Some(slot));
                        first_error.get_or_insert(error);
                    }
                }
                None => {
                    // Read for nothing that still waits: a cold (soft-penalized) expert never enters the host tier
                    // without a completed upload (avoids caching cancelled speculative cold reads).
                    if self.host[host].key.is_some_and(|key| !self.is_allowed(key)) {
                        self.discard(host, None);
                        continue;
                    }
                    // The host tier keeps it (a warm-up's read in the place its earlier run had it).
                    let entry = &mut self.host[host];
                    entry.used = match entry.rank.take() {
                        Some(rank) => rank,
                        None => {
                            self.clock += 1;
                            self.clock
                        }
                    };
                    self.classes[entry.class].host_lru.insert((entry.used, host));
                }
            }
        }
        first_error.map_or(Ok(()), Err)
    }

    /// Drop an expert whose fill failed from host slot `host` and VRAM slot `slot`.
    pub(super) fn discard(&mut self, host: usize, slot: Option<usize>) {
        let entry = &mut self.host[host];
        entry.waiter = None;
        if let Some(key) = entry.key.take() {
            self.host_map.remove(&key);
            let class = &mut self.classes[entry.class];
            class.host_lru.remove(&(entry.used, host));
            class.cold_lru.remove(&(entry.used, host));
            class.copies.remove(&(entry.used, host));
            class.host_free.push_back(host);
        }
        if let Some(slot) = slot {
            let entry = &mut self.slots[slot];
            entry.waiting = None;
            entry.ready = None;
            self.empty_slot(slot);
        }
    }

    /// A free VRAM slot of `class`: one already free, else the least recently used one no pass
    /// holds (written back to the host tier).
    pub(super) fn free_slot(&mut self, gpu: &mut Backend, class: usize) -> Result<usize> {
        if self.classes[class].free.is_empty() {
            let victim = self.victim(class)?;
            self.evict(gpu, victim)?;
        }
        let slot = self.classes[class].free.pop_front().ok_or("no free expert slot after an eviction")?;
        if self.slots[slot].taken_back {
            return Err("a lent expert slot its lender has back came free".into());
        }
        Ok(slot)
    }

    /// This store's probation depth in thousandths of a class's slots, whatever the process's is (0: plain LRU order; see
    /// [`settle_touches`](Self::settle_touches)).
    pub fn set_probation(&mut self, thousandths: usize) {
        self.probation = Some(thousandths.min(1000));
    }

    /// Order each class's VRAM slots by LRFU scores halving every `half_life` times its slots of uses, or (None) by the last use.
    pub fn set_lrfu(&mut self, half_life: Option<f64>) {
        self.lrfu = half_life.filter(|&times| times > 0.0)
            .map(|times| Lrfu { times, scores: HashMap::new(), uses: vec![0; self.classes.len()] });
    }

    pub(super) fn victim(&self, class: usize) -> Result<usize> {
        self.classes[class].lru.iter().map(|&(_, slot)| slot)
            .find(|&slot| self.slots[slot].waiting.is_none() && !self.slots[slot].held)
            .ok_or_else(|| "every expert slot of a size is in use by this pass".into())
    }

    /// Keep each class's `reserve` VRAM slots free, writing their experts back to the host tier,
    /// so a miss never waits for a write-back before its upload. The write-backs start once the
    /// compute stream passes `after` (the release's work): queued at once, they ran beside that
    /// work's uploads, sharing the bus (an expert's upload on two R9700s took 250 us instead of
    /// 200) and holding the compute stream's start after an upload back by ~130 us. A fill of a
    /// slot so freed still waits for its write-back (the slot's guard).
    pub(super) fn keep_free(&mut self, gpu: &mut Backend, after: Mark) -> Result<()> {
        let mut waited = false;
        for class in 0..self.classes.len() {
            while self.classes[class].free.len() < self.classes[class].reserve {
                let victim = self.victim(class)?;
                let no_writeback = self.slots[victim].key.is_some_and(|key| self.host_map.contains_key(&key) || !self.is_allowed(key));
                if !waited && !no_writeback {
                    gpu.wait_mark(Stream::Download, after)?;
                    waited = true;
                }
                self.evict(gpu, victim)?;
            }
        }
        Ok(())
    }

    /// Empty VRAM slot `slot` (onto its class's free list), writing its expert back to the host
    /// tier when that has room.
    pub(super) fn evict(&mut self, gpu: &mut Backend, slot: usize) -> Result<()> {
        let Some(key) = self.empty_slot(slot) else { return Ok(()) };
        let class = self.slots[slot].class;
        if self.classes[class].host_capacity == 0 || self.host_map.contains_key(&key) || !self.is_allowed(key) {
            // Nothing to write back (a cold/penalized expert skips write-back so it never evicts a
            // resident hot expert), but the slot's upload may still run: its next fill waits for it.
            if let Some((_, ready)) = self.slots[slot].ready.take() {
                self.slots[slot].guards[1].get_or_insert(ready);
            }
            return Ok(());
        }
        // While a prefill streams its experts, a write-back takes no host slot whose expert a streamed VRAM slot holds: that expert's
        // release would then write it back in turn, waiting for its upload into the slot just taken, and so on to the pass's end (a fresh
        // 7.8K-token prompt on Unsloth UD-IQ2_XXS, VRAM and the host tier holding the model with little to spare: 17,696 such write-backs,
        // 3.3 s of waits). With no other host slot to be had, a resident of a layer this pass has done is let go of (the pass does not want it
        // again), and one of a layer to come takes the slot of an expert of a done layer (see done_layer_host); with none, it is let go of
        // too, to be read from the drive when wanted.
        if self.streaming && !self.unstreamed_host_room(gpu, class)?
            && (key.0 < self.stream_layer || self.done_layer_host(gpu, class)?.is_none()) {
            if let Some((_, ready)) = self.slots[slot].ready.take() {
                self.slots[slot].guards[1].get_or_insert(ready);
            }
            self.counts.host_drops += 1;
            return Ok(());
        }
        let host = self.free_host(gpu, class, false)?;
        let bytes: u64 = self.layout.roles(key.0 as usize)?.iter().map(|role| role.bytes).sum();
        if let Some((_, ready)) = self.slots[slot].ready.take() {
            gpu.wait_mark(Stream::Download, ready)?;
        }
        let source = self.slot_buffer(slot);
        // SAFETY: the host slot is reserved for this expert; nothing reads it before the mark.
        unsafe { gpu.transfer(Stream::Download, &source, 0, self.host_pointer(host), bytes)? };
        let mark = gpu.mark(Stream::Download)?;
        self.slots[slot].guards[1] = Some(mark);
        self.clock += 1;
        let entry = &mut self.host[host];
        entry.key = Some(key);
        entry.content = Content::Packed(mark);
        entry.used = self.clock;
        self.classes[class].host_lru.insert((self.clock, host));
        self.host_map.insert(key, host);
        self.counts.writebacks += 1;
        Ok(())
    }

    /// Whether host slot `host`'s pending upload/write-back GPU marks have already finished (non-blocking).
    fn host_slot_idle(&self, gpu: &mut Backend, host: usize) -> Result<bool> {
        let copies = [
            self.host[host].busy,
            match self.host[host].content { Content::Packed(mark) => Some(mark), _ => None },
        ];
        for mark in copies.into_iter().flatten() {
            if !gpu.mark_done(mark, false)? {
                return Ok(false);
            }
        }
        Ok(true)
    }

    /// Oldest idle slot in `cold_lru` (already clear of GPU transfers), avoiding synchronous slot stalls
    /// during streaming prefill waves.
    fn idle_cold_victim(&self, gpu: &mut Backend, class: usize) -> Result<Option<usize>> {
        for &(_, host) in &self.classes[class].cold_lru {
            if self.host_slot_idle(gpu, host)? {
                return Ok(Some(host));
            }
        }
        Ok(None)
    }

    /// A host slot of `class` to fill: an emptied one whose upload finished, a new one while the
    /// budget allows, else the least recently used victim according to hot (`cold = false`) vs
    /// cold (`cold = true`) isolation policy. Once the bounded arenas are all taken, wait for a
    /// slot instead of pinning more.
    pub(super) fn free_host(&mut self, gpu: &mut Backend, class: usize, cold: bool) -> Result<usize> {
        loop {
            // Emptied slots' uploads finish in order: the oldest is the one to check.
            if let Some(&host) = self.classes[class].host_free.front() {
                if self.host_slot_idle(gpu, host)? {
                    self.classes[class].host_free.pop_front();
                    self.host[host].busy = None;
                    return Ok(host);
                }
            }
            // A new slot while pinned room lasts (or a pinned arena is ready).
            let room = self.classes[class].hosts < self.classes[class].arenas.len() * self.classes[class].per_arena;
            if room || self.take_arena(class, false)? {
                return Ok(self.new_host_slot(class));
            }
            let idle_cold = self.idle_cold_victim(gpu, class)?;
            let any_cold = self.classes[class].cold_lru.iter().map(|&(_, host)| host).next();
            let candidate = if cold {
                let at_cap = self.classes[class].cold_capacity > 0
                    && self.classes[class].cold_lru.len() >= self.classes[class].cold_capacity;
                let preferred = if at_cap {
                    // Cold cache at cap: recycle oldest idle cold entry without touching hot slots or copies.
                    idle_cold.or(any_cold)
                } else if self.classes[class].cold_capacity > 0 && !self.streaming {
                    // Below cap outside streaming prefill: borrow a redundant hot VRAM copy first
                    // (zero hot drop), then oldest idle/busy cold entry or an in-flight emptied slot.
                    let spare = if self.spare_copies { self.spare_copy(class) } else { None };
                    let copy = spare.or_else(|| self.classes[class].copies.iter().map(|&(_, host)| host).next());
                    copy.or(idle_cold)
                        .or(any_cold)
                        .or_else(|| self.classes[class].host_free.front().copied())
                } else {
                    // Streaming prefill or cold_capacity == 0: prefer already-idle cold/copy/done slots
                    // to avoid blocking on in-flight uploads, and avoid displacing hot-only host_lru.
                    let copy = self.classes[class].copies.iter().map(|&(_, host)| host)
                        .find(|&host| !self.streaming || !self.streamed_copy(host));
                    let done = if idle_cold.is_none() && copy.is_none() && self.streaming {
                        self.done_layer_host(gpu, class)?
                    } else {
                        None
                    };
                    idle_cold
                        .or(copy)
                        .or(done)
                        .or(any_cold)
                        .or_else(|| self.classes[class].host_free.front().copied())
                };
                // If concurrent reads/uploads are in flight, pump them to recycle their cold/free slots
                // instead of displacing a hot-only host_lru expert; fall back to host_lru only when idle.
                if preferred.is_some() || self.reading > 0 || !self.tails.is_empty() {
                    preferred
                } else {
                    self.classes[class].host_free.front().copied()
                        .or_else(|| self.classes[class].host_lru.iter().map(|&(_, host)| host).next())
                }
            } else {
                // The least recently used expert's slot (its copies long done), before an emptied slot
                // whose upload is still running. Reclaim idle cold_lru (and done-layer slots when
                // streaming) before blocking on busy cold_lru or dropping hot-only host_lru.
                // (while streaming, not the copy of an expert a streamed slot holds, and next an expert of a layer the pass has done: see evict)
                let spare = if self.spare_copies && !self.streaming { self.spare_copy(class) } else { None };
                let copy = spare.or_else(|| self.classes[class].copies.iter().map(|&(_, host)| host).find(|&host| !self.streaming || !self.streamed_copy(host)));
                let done = if copy.is_none() && idle_cold.is_none() && self.streaming { self.done_layer_host(gpu, class)? } else { None };
                copy.or(idle_cold)
                    .or(done)
                    .or(any_cold)
                    .or_else(|| self.classes[class].host_lru.iter().map(|&(_, host)| host).next())
                    .or_else(|| self.classes[class].host_free.front().copied())
            };
            let Some(host) = candidate else {
                if self.take_arena(class, true)? {
                    return Ok(self.new_host_slot(class));
                }
                // Deferred downs may be the only owner of a staging slot. Flush them
                // before waiting, so a one-slot budget can make forward progress too.
                if !self.tails.is_empty() {
                    self.upload_tails(gpu)?;
                } else {
                    self.pump(gpu, true)?;
                }
                continue;
            };
            let started = std::time::Instant::now();
            if let Some(mark) = self.host[host].busy.take() {
                gpu.mark_done(mark, true)?;
            }
            if let Content::Packed(mark) = self.host[host].content {
                gpu.mark_done(mark, true)?;
            }
            self.counts.slot_wait_seconds += started.elapsed().as_secs_f64();
            let short = self.classes[class].hosts < self.classes[class].host_capacity;
            let entry = &mut self.host[host];
            match entry.key.take() {
                Some(key) => {
                    self.host_map.remove(&key);
                    let was_cold = self.classes[class].cold_lru.remove(&(entry.used, host));
                    self.classes[class].host_lru.remove(&(entry.used, host));
                    // (a VRAM slot still holds a copy's expert; evicting a cold slot is not a hot drop)
                    if !was_cold && !self.classes[class].copies.remove(&(entry.used, host)) {
                        self.counts.host_drops += 1;
                        self.counts.host_drops_short += u64::from(short);
                    }
                }
                None => {
                    self.classes[class].host_free.pop_front();
                }
            }
            return Ok(host);
        }
    }

    /// The copy to give up for a host slot outside a prefill's streaming: that of an expert likely to stay in VRAM. An expert whose
    /// copy is gone is written back when it leaves VRAM, and that write-back takes another copy in turn, so the experts in VRAM with
    /// no copy stay as many whichever copies go: taken oldest first, the lack moved among the experts that come and go, and six
    /// in ten of a DeepSeek-V4.1 decode pass's fills on two R9700s wrote an expert back. The copies given up first are those of the
    /// experts used in the more recent half and by the most passes ([`uses`](Self::uses)): an eighth of them a look, and the next
    /// look after `SPARE_GAP` more changes to what VRAM holds. Which experts each tier holds does not change by it.
    pub(super) fn spare_copy(&mut self, class: usize) -> Option<usize> {
        const SPARE_GAP: u64 = 256;
        loop {
            while let Some(host) = self.classes[class].spare.pop() {
                let entry = &self.host[host];
                if entry.key.is_some() && self.classes[class].copies.contains(&(entry.used, host)) {
                    return Some(host);
                }
            }
            if self.vram_changes < self.classes[class].spare_at {
                return None;
            }
            self.classes[class].spare_at = self.vram_changes + SPARE_GAP;
            let mut found: Vec<(u64, u32, usize)> = self.classes[class].copies.iter().filter_map(|&(_, host)| {
                let key = self.host[host].key?;
                let slot = *self.map.get(&key)?;
                Some((self.slots[slot].used, self.uses.get(&key).copied().unwrap_or(0), host))
            }).collect();
            if found.len() < 8 {
                return None;
            }
            let half = found.len() / 2;
            found.select_nth_unstable(half);
            let mut recent: Vec<(u32, u64, usize)> = found[half..].iter().map(|&(used, uses, host)| (uses, used, host)).collect();
            recent.sort_unstable();
            let keep = (found.len() / 8).max(1).min(recent.len());
            self.classes[class].spare = recent[recent.len() - keep..].iter().map(|&(_, _, host)| host).collect();
        }
    }

    /// Take the next budgeted arena, waiting if asked. Exhaustion never allocates more.
    pub(super) fn take_arena(&mut self, class: usize, wait: bool) -> Result<bool> {
        let started = std::time::Instant::now();
        let entry = &mut self.classes[class];
        let arena = entry.pinner.as_mut().and_then(|pinner| pinner.take(wait));
        if let Some(pinner) = &entry.pinner {
            if pinner.exhausted {
                if entry.host_capacity > 0 {
                    entry.host_capacity = entry.host_capacity.min(entry.arenas.len() * entry.per_arena);
                }
                if entry.arenas.is_empty() {
                    return Err(format!("no pinned expert staging is available: {}",
                        pinner.failure.as_deref().unwrap_or("host pin pool is empty")));
                }
            }
        }
        let Some(arena) = arena else { return Ok(false) };
        entry.arenas.push(arena);
        self.counts.pin_seconds += started.elapsed().as_secs_f64();
        Ok(true)
    }

    pub(super) fn new_host_slot(&mut self, class: usize) -> usize {
        let entry = &mut self.classes[class];
        let (arena, at) = (entry.hosts / entry.per_arena, (entry.hosts % entry.per_arena) * entry.host_bytes as usize);
        entry.hosts += 1;
        self.host.push(HostSlot {
            key: None, content: Content::Read, busy: None, used: 0, failed: None, cancel: Arc::new(AtomicBool::new(false)),
            skipped: false, waiter: None, streamed: false, head: 0, copied: false, class, arena, at, rank: None,
        });
        self.host.len() - 1
    }

    pub(super) fn host_pointer(&mut self, host: usize) -> *mut u8 {
        let entry = &self.host[host];
        let (arena, at) = (entry.arena, entry.at);
        let arena = &mut self.classes[entry.class].arenas[arena];
        // SAFETY: the slot lies inside its arena (at + host_bytes <= the arena's size).
        unsafe { arena.as_mut_slice().as_mut_ptr().add(at) }
    }
}
