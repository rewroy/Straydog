//! Expert store settling, host give-back, warm-up planning, polling, and promotion/demotion.

use crate::gpu::{Backend, Result};
use crate::transfer::{self, Mark, Stream};
use super::*;

impl DeviceExperts {
    /// Wait for every read and copy in flight; dropping the store frees its host memory only
    /// after this (else it leaks it, which a copy still in flight cannot then corrupt).
    pub fn settle(&mut self, gpu: &mut Backend) -> Result<()> {
        while self.reading > 0 {
            self.pump(gpu, true)?;
        }
        for stream in [Stream::Upload, Stream::LaterUpload, Stream::Download] {
            let mark = gpu.mark(stream)?;
            gpu.mark_done(mark, true)?;
        }
        self.settled = true;
        Ok(())
    }

    /// Give host tier arenas back to the machine, the newest first, until `bytes` are freed; the bytes given back. For a tier sized from
    /// the whole memory while other programs went on growing beside it (a served machine, 2026-11-23: a monitoring service grew to 23 GB and left 143
    /// MB available, and the next request read 1,409 tokens in 469 s). Each class keeps its first arena (its staging: prepare_staging), and
    /// a tier still growing grows no more. The experts only the arenas given back held are let go (the drive holds every expert, and one a
    /// VRAM slot holds stays there). Settles first: no read writes into an arena then, and no copy reads one. Nothing is given back while
    /// a request's deferred downs wait.
    pub fn give_back(&mut self, gpu: &mut Backend, bytes: u64) -> Result<u64> {
        if bytes == 0 || !self.tails.is_empty() {
            return Ok(0);
        }
        self.settle(gpu)?;
        // A tier still growing gives first what the store has not taken: arenas its pinner handed over that hold no expert yet, one at a time
        // as they are needed; where the pinner has none ready, it stops, and what it made and did not hand over (allocated, some pinned)
        // goes with it. Only then arenas that hold experts. (Arenas are taken as slots are needed: a minute after a start, two R9700s'
        // stores had taken one arena a class of a 101.2 GiB tier.)
        let mut freed = 0u64;
        for class in 0..self.classes.len() {
            let before_cap = self.classes[class].host_capacity;
            let entry = &mut self.classes[class];
            let Some(pinner) = entry.pinner.as_mut() else { continue };
            let mut stop = false;
            while freed < bytes {
                match pinner.arenas.try_recv() {
                    Ok(Ok(mut arena)) => {
                        let size = arena.capacity() as u64;
                        // SAFETY: pinned by the pinner, never used by a device.
                        let _ = unsafe { transfer::unpin_host(arena.as_mut_slice().as_mut_ptr()) };
                        pinner.pinned_bytes.fetch_sub(size, Ordering::Relaxed);
                        pinner.planned_bytes = pinner.planned_bytes.saturating_sub(size);
                        entry.host_capacity = entry.host_capacity.saturating_sub(entry.per_arena);
                        freed += size;
                    }
                    Ok(Err(error)) => {
                        // (a pin that failed: the pool is sealed where it is, as take would have found)
                        pinner.exhausted = true;
                        pinner.failure = Some(error);
                        break;
                    }
                    Err(std::sync::mpsc::TryRecvError::Disconnected) => break,
                    Err(std::sync::mpsc::TryRecvError::Empty) => {
                        stop = true;
                        break;
                    }
                }
            }
            if stop {
                let mut pinner = entry.pinner.take().expect("the pinner looked at above");
                let taken: u64 = entry.arenas.iter().map(|arena| arena.capacity() as u64).sum();
                pinner.stop.store(true, Ordering::Relaxed);
                if let Some(thread) = pinner.thread.take() {
                    let _ = thread.join();
                }
                while let Ok(Ok(mut arena)) = pinner.arenas.try_recv() {
                    // SAFETY: pinned by the pinner, never used by a device.
                    let _ = unsafe { transfer::unpin_host(arena.as_mut_slice().as_mut_ptr()) };
                }
                freed += pinner.planned_bytes.saturating_sub(taken);
                entry.host_capacity = entry.host_capacity.min(entry.arenas.len() * entry.per_arena);
            }
            if self.classes[class].host_capacity < before_cap {
                self.refresh_cold_capacity(class);
            }
        }
        while freed < bytes {
            let Some(class) = (0..self.classes.len()).filter(|&class| self.classes[class].arenas.len() > 1)
                .max_by_key(|&class| self.classes[class].arenas.len() as u64 * self.classes[class].arenas[0].capacity() as u64) else { break };
            let last = self.classes[class].arenas.len() - 1;
            let mut emptied = Vec::new();
            for host in 0..self.host.len() {
                let entry = &mut self.host[host];
                if entry.class != class || entry.arena != last {
                    continue;
                }
                if let Some(key) = entry.key.take() {
                    if self.host_map.get(&key) == Some(&host) {
                        self.host_map.remove(&key);
                    }
                }
                let used = entry.used;
                entry.content = Content::Read;
                entry.busy = None;
                entry.waiter = None;
                entry.failed = None;
                // (never resolved to a pointer again: host_pointer would fail on it)
                entry.arena = usize::MAX;
                let class_entry = &mut self.classes[class];
                class_entry.host_lru.remove(&(used, host));
                class_entry.cold_lru.remove(&(used, host));
                class_entry.copies.remove(&(used, host));
                emptied.push(host);
            }
            if !emptied.is_empty() {
                let class_entry = &mut self.classes[class];
                class_entry.host_free.retain(|host| !emptied.contains(host));
                class_entry.spare.retain(|host| !emptied.contains(host));
            }
            let class_entry = &mut self.classes[class];
            let mut arena = class_entry.arenas.pop().expect("an arena past the class's first");
            class_entry.hosts = class_entry.hosts.min(last * class_entry.per_arena);
            class_entry.host_capacity = class_entry.host_capacity.min(last * class_entry.per_arena);
            // SAFETY: pinned before use; the settle saw every read into it land and every copy from it finish, and no slot points into it.
            let _ = unsafe { transfer::unpin_host(arena.as_mut_slice().as_mut_ptr()) };
            freed += arena.capacity() as u64;
            drop(arena);
            self.refresh_cold_capacity(class);
        }
        Ok(freed)
    }

    /// The bytes of the host tier's arenas now.
    pub fn host_tier_bytes(&self) -> u64 {
        self.classes.iter().flat_map(|class| class.arenas.iter()).map(|arena| arena.capacity() as u64).sum()
    }

    /// The experts held, least recently used first: those in VRAM slots, and those only in the
    /// host tier (read, or written back; a read still in flight too, in the place it will take).
    /// A later run warms up with them ([`warm`](Self::warm)).
    pub fn contents(&self) -> Contents {
        let mut vram: Vec<(u64, Key)> = self.classes.iter().flat_map(|class| class.lru.iter())
            .filter_map(|&(used, slot)| self.slots[slot].key.filter(|key| self.is_allowed(*key)).map(|key| (used, key)))
            .collect();
        let mut host: Vec<(u64, Key)> = self.classes.iter().flat_map(|class| class.host_lru.iter())
            .filter_map(|&(used, slot)| self.host[slot].key.filter(|key| !self.map.contains_key(key) && self.is_allowed(*key)).map(|key| (used, key)))
            .collect();
        host.extend(self.host.iter().filter(|entry| matches!(entry.content, Content::Reading(_)) && entry.failed.is_none())
            .filter_map(|entry| entry.key.filter(|key| !self.map.contains_key(key) && self.is_allowed(*key)).map(|key| (entry.rank.unwrap_or(self.clock), key))));
        vram.sort_unstable();
        host.sort_unstable();
        let keys = |list: Vec<(u64, Key)>| list.into_iter().map(|(_, (layer, expert))| (layer as usize, expert as usize)).collect();
        (keys(vram), keys(host))
    }

    /// Warm up with experts an earlier run held ([`contents`](Self::contents)), least recently
    /// used first: `host` read into the host tier (when there is one), `vram` brought into VRAM
    /// slots as prefetches (a pass's fills go first, and a pass skips its layer's reads not yet
    /// started). The reads queue behind every pass's. A warm-up never evicts: an expert goes
    /// only into a free VRAM slot (else the host tier) and a host slot to be had without evicting
    /// what the host tier alone holds; with none, it stops there, to go on when there is room. Experts of layers
    /// this store does not hold are skipped. Returns the reads still in flight, and how far into
    /// `vram` and `host` it went.
    pub fn warm(&mut self, gpu: &mut Backend, vram: &[(usize, usize)], host: &[(usize, usize)]) -> Result<(usize, usize, usize)> {
        self.warm_with(gpu, vram, host, CHUNK)
    }

    /// Warm-up from disk in bulk; demand reads retain priority.
    pub fn warm_bulk(&mut self, gpu: &mut Backend, vram: &[(usize, usize)], host: &[(usize, usize)])
                     -> Result<(usize, usize, usize)> {
        self.warm_with(gpu, vram, host, BULK_CHUNK)
    }

    pub(super) fn warm_with(&mut self, gpu: &mut Backend, vram: &[(usize, usize)], host: &[(usize, usize)], chunk: u64)
                 -> Result<(usize, usize, usize)> {
        self.settled = false;
        let mut hosted = 0;
        for &(layer, expert) in host {
            self.check_allowed(layer, expert)?;
            let key = (layer as u32, expert as u32);
            if !self.is_allowed(key) {
                hosted += 1;
                continue;
            }
            if let Some(class) = self.class_of.get(layer).copied().flatten() {
                if self.classes[class].host_capacity > 0 && !self.map.contains_key(&key) && !self.host_map.contains_key(&key) {
                    if !self.host_room(class)? {
                        break;
                    }
                    let rank = self.warm_ranks.remove(&key).map(|rank| self.warm_used(rank));
                    let slot = self.read(gpu, key, false, false, chunk)?;
                    self.host[slot].rank = rank;
                }
            }
            hosted += 1;
        }
        let mut placed = 0;
        for &(layer, expert) in vram {
            self.check_allowed(layer, expert)?;
            let key = (layer as u32, expert as u32);
            if !self.is_allowed(key) {
                placed += 1;
                continue;
            }
            if let Some(class) = self.class_of.get(layer).copied().flatten() {
                if !self.map.contains_key(&key) {
                    if !self.host_room(class)? {
                        break;
                    }
                    let rank = self.warm_ranks.remove(&key).map(|rank| self.warm_used(rank));
                    if !self.classes[class].free.is_empty() {
                        self.prefetch_with(gpu, layer, &[expert], true, chunk, false, true)?;
                        if let (Some(used), Some(&slot)) = (rank, self.map.get(&key)) {
                            self.reorder(slot, used);
                        }
                    } else if self.classes[class].host_capacity > 0 && !self.host_map.contains_key(&key) {
                        // (VRAM full of what requests brought in: the host tier, then)
                        let slot = self.read(gpu, key, false, false, chunk)?;
                        self.host[slot].rank = rank;
                    }
                }
            }
            placed += 1;
        }
        Ok((self.poll(gpu)?, placed, hosted))
    }

    /// Tell the store the places in the LRU order (a higher rank is more recent, below [`WARM_SPAN`])
    /// that a coming [`warm`](Self::warm) gives these experts when it places them: an earlier run's
    /// recency, kept whatever order the warm-up reads in. Every rank is older than any a pass touches
    /// after this call.
    pub fn rank_warm(&mut self, ranks: &[((usize, usize), u64)]) {
        if self.warm_origin.is_none() {
            self.warm_origin = Some(self.clock);
            self.clock += WARM_SPAN;
        }
        self.warm_ranks.extend(ranks.iter().map(|&((layer, expert), rank)| ((layer as u32, expert as u32), rank.min(WARM_SPAN - 1))));
    }

    /// The `used` value of a warm-up's rank.
    pub(super) fn warm_used(&self, rank: u64) -> u64 {
        self.warm_origin.unwrap_or(0) + 1 + rank
    }

    /// Give VRAM slot `slot` (holding an expert) the place `used` in its class's LRU order.
    pub(super) fn reorder(&mut self, slot: usize, used: u64) {
        let entry = &mut self.slots[slot];
        let lru = &mut self.classes[entry.class].lru;
        if entry.key.is_some() && lru.remove(&(entry.used, slot)) {
            lru.insert((used, slot));
        }
        entry.used = used;
    }

    /// How many passes used each expert (decode and verify passes), as (layer, expert, passes).
    pub fn uses(&self) -> Vec<(usize, usize, u32)> {
        self.uses.iter().map(|(&(layer, expert), &uses)| (layer as usize, expert as usize, uses)).collect()
    }

    /// Forget the passes counted so far ([`uses`](Self::uses)).
    pub fn clear_uses(&mut self) {
        self.uses.clear();
    }

    /// Of `window` (the experts likeliest to be used first), those a fill can place now, in that
    /// order: into the free VRAM slots (but the reserve and what a prefill's first waves take: see
    /// [`PASS_FREE`]) first, then the host tier's free slots (but a reserve of them for the reads
    /// that pass through). An expert held in a tier is skipped, as is one whose size class has no
    /// room left; [`warm`](Self::warm) places the lists without evicting.
    pub fn fill_plan(&self, window: &[(usize, usize)]) -> Contents {
        let mut room: Vec<(usize, usize)> = self.classes.iter().map(|class| {
            let free = class.free.iter().filter(|&&slot| !self.slots[slot].taken_back).count();
            let hosted = class.hosts.saturating_sub(class.host_free.len() + class.copies.len() + class.cold_lru.len());
            let host = if class.host_capacity == 0 { 0 } else { class.host_capacity.saturating_sub(hosted).saturating_sub(class.reserve) };
            (free.saturating_sub(class.reserve + PASS_FREE), host)
        }).collect();
        let (mut vram, mut host) = (Vec::new(), Vec::new());
        for &(layer, expert) in window {
            let Some(class) = self.class_of.get(layer).copied().flatten() else { continue };
            let key = (layer as u32, expert as u32);
            if !self.is_allowed(key) || self.map.contains_key(&key) || self.host_map.contains_key(&key) {
                continue;
            }
            if room[class].0 > 0 {
                room[class].0 -= 1;
                vram.push((layer, expert));
            } else if room[class].1 > 0 {
                room[class].1 -= 1;
                host.push((layer, expert));
            }
        }
        (vram, host)
    }

    /// Whether a host slot of `class` is to be had without evicting an expert the host tier
    /// alone holds: an emptied one, pinned room (or a pinned arena ready), or the least recently
    /// used one's expert held in VRAM too (see [`free_host`](Self::free_host)).
    pub(super) fn host_room(&mut self, class: usize) -> Result<bool> {
        let entry = &self.classes[class];
        if !entry.host_free.is_empty() || entry.hosts < entry.arenas.len() * entry.per_arena || self.take_arena(class, false)? {
            return Ok(true);
        }
        Ok(!self.classes[class].copies.is_empty() || !self.classes[class].cold_lru.is_empty())
    }

    /// A streaming prefill takes experts for `layer`: a layer below the last one taken begins another pass of the prompt.
    pub(super) fn stream_at(&mut self, layer: usize) {
        if (layer as u32) < self.stream_layer || self.pass_clock == 0 {
            self.pass_clock = self.clock.max(1);
        }
        self.stream_layer = layer as u32;
    }

    /// While streaming, the host slot of an expert of a layer the pass has done that no VRAM slot holds or awaits and no copy still uses,
    /// never one of a layer still to come in this pass (as the least recently used of all may be). First the least recently used of those
    /// this pass did not route to; then the most recently used of those it did, the furthest ahead for its next pass (its layers come in
    /// order; the least recently used of them, the first layer's, comes first). The next request wants either again alike.
    pub(super) fn done_layer_host(&mut self, gpu: &mut Backend, class: usize) -> Result<Option<usize>> {
        let (layer, pass) = (self.stream_layer, self.pass_clock);
        let done = |store: &Self, host: usize| store.host[host].key.is_some_and(|key| key.0 < layer && !store.map.contains_key(&key));
        let mut picks: Vec<usize> = self.classes[class].host_lru.iter().take(DONE_LAYER_LOOK).take_while(|&&(used, _)| used < pass)
            .map(|&(_, host)| host).filter(|&host| done(self, host)).take(16).collect();
        if picks.is_empty() {
            picks = self.classes[class].host_lru.iter().rev().take(DONE_LAYER_LOOK).take_while(|&&(used, _)| used >= pass)
                .map(|&(_, host)| host).filter(|&host| done(self, host)).take(16).collect();
        }
        for host in picks {
            let copies = [self.host[host].busy, match self.host[host].content { Content::Packed(mark) => Some(mark), _ => None }];
            let mut done = true;
            for mark in copies.into_iter().flatten() {
                done &= gpu.mark_done(mark, false)?;
            }
            if done {
                return Ok(Some(host));
            }
        }
        Ok(None)
    }

    /// Whether host slot `host` holds the copy of an expert a streamed VRAM slot holds (a prefill's, emptied at its release).
    pub(super) fn streamed_copy(&self, host: usize) -> bool {
        self.host[host].key.and_then(|key| self.map.get(&key)).is_some_and(|&slot| self.slots[slot].streamed)
    }

    /// [`free_host`](Self::free_host)'s slot for a write-back while streaming, without waiting: an emptied one whose copies are done,
    /// pinned room (or a pinned arena ready), or the copy of an expert a VRAM slot holds that no prefill streams.
    pub(super) fn unstreamed_host_room(&mut self, gpu: &mut Backend, class: usize) -> Result<bool> {
        if let Some(&host) = self.classes[class].host_free.front() {
            let copies = [self.host[host].busy, match self.host[host].content { Content::Packed(mark) => Some(mark), _ => None }];
            let mut reusable = true;
            for mark in copies.into_iter().flatten() {
                reusable &= gpu.mark_done(mark, false)?;
            }
            if reusable {
                return Ok(true);
            }
        }
        let entry = &self.classes[class];
        if entry.hosts < entry.arenas.len() * entry.per_arena || self.take_arena(class, false)? {
            return Ok(true);
        }
        Ok(self.classes[class].copies.iter().any(|&(_, host)| !self.streamed_copy(host))
            || !self.classes[class].cold_lru.is_empty())
    }

    /// Of a warm-up's lists (least recently used first), what this store's slots hold (see
    /// [`fit_warm`]).
    pub fn fit_warm(&self, vram: &[(usize, usize)], host: &[(usize, usize)]) -> Contents {
        let room: Vec<(usize, usize)> = self.classes.iter().map(|class| (class.count, class.host_capacity)).collect();
        fit_warm(&self.class_of, &room, vram, host)
    }

    /// Take the reads that have landed (uploading those a fill waits for), without waiting;
    /// the reads still in flight.
    pub fn poll(&mut self, gpu: &mut Backend) -> Result<usize> {
        self.pump(gpu, false)?;
        Ok(self.reading)
    }
}

/// Of a warm-up's lists (least recently used first), what fits a store whose classes take
/// `room` (VRAM slots, host slots) each, a layer's class by `class_of`: per class the most recent
/// VRAM entries its slots take, those they cannot take next in line for the host tier (more
/// recent than its own entries), then the most recent host entries its slots take. Each list
/// keeps its order (VRAM's left over after the host tier's own).
pub fn fit_warm(class_of: &[Option<usize>], room: &[(usize, usize)], vram: &[(usize, usize)], host: &[(usize, usize)])
                -> Contents {
    let mut room = room.to_vec();
    let class = |&(layer, _): &(usize, usize)| class_of.get(layer).copied().flatten();
    let (mut kept_vram, mut spilled, mut kept_host) = (Vec::new(), Vec::new(), Vec::new());
    for key in vram.iter().rev() {
        let Some(class) = class(key) else { continue };
        if room[class].0 > 0 {
            room[class].0 -= 1;
            kept_vram.push(*key);
        } else {
            spilled.push(*key);
        }
    }
    let mut spilled_kept = Vec::new();
    for (key, spill) in spilled.iter().map(|key| (key, true)).chain(host.iter().rev().map(|key| (key, false))) {
        let Some(class) = class(key) else { continue };
        if room[class].1 > 0 {
            room[class].1 -= 1;
            if spill { spilled_kept.push(*key) } else { kept_host.push(*key) }
        }
    }
    kept_vram.reverse();
    kept_host.reverse();
    spilled_kept.reverse();
    kept_host.extend(spilled_kept);
    (kept_vram, kept_host)
}

/// The entries of `keys` that `keep` takes, with their places in `keys`.
pub fn select(keys: &[(usize, usize)], keep: impl Fn(usize, usize) -> bool) -> (Vec<(usize, usize)>, Vec<usize>) {
    keys.iter().enumerate().filter(|(_, &(layer, expert))| keep(layer, expert)).map(|(at, &key)| (key, at)).unzip()
}

/// How far into `len` keys a warm-up went when it took the first `taken` of those it selected,
/// at places `at` ([`select`]): up to the first it did not take.
pub fn taken_up_to(taken: usize, at: &[usize], len: usize) -> usize {
    at.get(taken).copied().unwrap_or(len)
}

/// Where a decode step's route finds an expert the device does not run (see
/// [`DeviceExperts::host_source`]).
#[derive(Debug, Clone, Copy)]
pub enum HostSource {
    /// Each role's bytes in the host tier (gate, up, down), which stay put until the store next
    /// fills, reads or evicts.
    Ready([*const u8; 3]),
    /// Its drive read into the host tier is in flight ([`DeviceExperts::wait_reads`] lands it).
    Reading,
    /// A VRAM slot holds it (or its fill is in flight): [`DeviceExperts::copy_out`] copies it out.
    Vram,
    /// Neither tier holds it: [`DeviceExperts::fetch_host`] reads it.
    Absent,
}

/// For a decode step that takes VRAM experts by a device table of slot addresses and runs the
/// others on the host CPU from the host tier: the table's view of the store, and moves between the
/// tiers that keep it right.
impl DeviceExperts {
    /// Changes so far to which experts the VRAM slots hold and which of them are ready: a table
    /// built from [`vram_ready`](Self::vram_ready) stays right while this stays the same, apart from
    /// the caller's own [`demote`](Self::demote) and [`promote`](Self::promote).
    pub fn vram_generation(&self) -> u64 {
        self.vram_changes
    }

    /// The bytes of `layer`'s VRAM slots (its size class's).
    pub fn slot_size(&self, layer: usize) -> Option<u64> {
        self.class_of.get(layer).copied().flatten().map(|class| self.classes[class].vram_bytes)
    }

    /// Free VRAM slots of `layer`'s size class.
    pub fn free_slots(&self, layer: usize) -> usize {
        self.class_of.get(layer).copied().flatten().map_or(0, |class| self.classes[class].free.len())
    }

    /// Whether `layer` and `other` take slots of one size class.
    pub fn same_class(&self, layer: usize, other: usize) -> bool {
        let class = |layer: usize| self.class_of.get(layer).copied().flatten();
        class(layer).is_some() && class(layer) == class(other)
    }

    /// The experts VRAM slots hold (or are being filled with), as (layer, expert).
    pub fn vram_keys(&self) -> Vec<(usize, usize)> {
        self.map.keys().map(|&(layer, expert)| (layer as usize, expert as usize)).collect()
    }

    /// The slot address of `layer`'s `expert` when a VRAM slot holds it and its upload has
    /// completed (an op may read it without waiting), else None.
    pub fn vram_ready(&mut self, gpu: &mut Backend, layer: usize, expert: usize) -> Result<Option<u64>> {
        let Some(&slot) = self.map.get(&(layer as u32, expert as u32)) else { return Ok(None) };
        if self.slots[slot].waiting.is_some() {
            return Ok(None);
        }
        if let Some((_, mark)) = self.slots[slot].ready {
            if !gpu.mark_done(mark, false)? {
                return Ok(None);
            }
            self.slots[slot].ready = None;
        }
        Ok(Some(self.slot_buffer(slot).base() as u64))
    }

    /// Mark `layer`'s `expert` (in VRAM) just used, as an acquire would: passes that take slots
    /// evict the least recently used.
    pub fn touch_vram(&mut self, layer: usize, expert: usize) {
        if let Some(&slot) = self.map.get(&(layer as u32, expert as u32)) {
            self.touch(slot);
        }
    }

    /// Where the host finds `layer`'s `expert` (touched as used when the host tier holds it).
    pub fn host_source(&mut self, gpu: &mut Backend, layer: usize, expert: usize) -> Result<HostSource> {
        let key = (layer as u32, expert as u32);
        if self.map.contains_key(&key) {
            return Ok(HostSource::Vram);
        }
        match self.host_map.get(&key) {
            Some(&host) if matches!(self.host[host].content, Content::Reading(_)) => Ok(HostSource::Reading),
            Some(_) => Ok(self.host_roles(gpu, layer, expert)?.map_or(HostSource::Absent, HostSource::Ready)),
            None => Ok(HostSource::Absent),
        }
    }

    /// Start reading `layer`'s `expert` from the drive into the host tier (no VRAM slot): as
    /// urgent as a pass's fills, or (a guess) behind them; once [`wait_reads`](Self::wait_reads)
    /// lands it, the host tier holds it.
    pub fn fetch_host(&mut self, gpu: &mut Backend, layer: usize, expert: usize, urgent: bool) -> Result<()> {
        let key = (layer as u32, expert as u32);
        if self.map.contains_key(&key) || self.host_map.contains_key(&key) {
            return Ok(());
        }
        self.settled = false;
        self.counts.drive_reads += 1;
        if !self.is_allowed(key) {
            self.counts.cold_drive_reads += 1;
        }
        if !urgent {
            self.counts.prefetched += 1;
        }
        self.read(gpu, key, urgent, false, CHUNK).map(drop)
    }

    /// Wait for a drive read to land (and take every landed one). A read no pass holds a slot for
    /// that failed drops its expert (counted): its [`host_source`](Self::host_source) is then
    /// Absent again.
    pub fn wait_reads(&mut self, gpu: &mut Backend) -> Result<()> {
        self.pump(gpu, true)
    }

    /// Evict `layer`'s `expert` from its VRAM slot to the host tier (written back when the tier has
    /// room), the slot reused only once the compute stream passes `after` (a point after every op
    /// that may read it). False when no VRAM slot holds it ready (none, or its fill in flight).
    pub fn demote(&mut self, gpu: &mut Backend, layer: usize, expert: usize, after: Mark) -> Result<bool> {
        let Some(&slot) = self.map.get(&(layer as u32, expert as u32)) else { return Ok(false) };
        if self.slots[slot].waiting.is_some() || self.slots[slot].held {
            return Ok(false);
        }
        self.settled = false;
        self.slots[slot].guards[0] = Some(after);
        self.evict(gpu, slot)?;
        Ok(true)
    }

    /// Bring `layer`'s `expert` from the host tier into a free VRAM slot of its size class (none is
    /// evicted for it), uploaded behind the copies passes wait for; the host tier gives it up. Its
    /// slot's address and the upload's mark (an op may read the slot once the compute stream waits
    /// for it), or None when the host tier holds no ready copy or the class no free slot.
    pub fn promote(&mut self, gpu: &mut Backend, layer: usize, expert: usize) -> Result<Option<(u64, Mark)>> {
        let Some(class) = self.class_of.get(layer).copied().flatten() else { return Ok(None) };
        if !self.in_host(layer, expert) || self.classes[class].free.is_empty() {
            return Ok(None);
        }
        self.settled = false;
        let slot = self.fill(gpu, (layer as u32, expert as u32), false, CHUNK)?;
        self.slots[slot].fresh = false;
        let (_, mark) = self.slots[slot].ready.ok_or("a promoted expert has no upload")?;
        Ok(Some((self.slot_buffer(slot).base() as u64, mark)))
    }

    /// Copy `layer`'s `expert` out of its VRAM slot to `target` (its roles back to back), waiting
    /// for its fill and the copy: for a host that needs an expert only VRAM holds. False when no
    /// VRAM slot holds it (a fill's failed read drops it).
    ///
    /// # Safety
    /// `target` is page-locked (a [`transfer::pin_host`] range) and holds the layer's slot bytes.
    pub unsafe fn copy_out(&mut self, gpu: &mut Backend, layer: usize, expert: usize, target: *mut u8) -> Result<bool> {
        let key = (layer as u32, expert as u32);
        while self.map.get(&key).is_some_and(|&slot| self.slots[slot].waiting.is_some()) {
            self.pump(gpu, true)?;
        }
        let Some(&slot) = self.map.get(&key) else { return Ok(false) };
        if let Some((_, ready)) = self.slots[slot].ready {
            gpu.wait_mark(Stream::Download, ready)?;
        }
        let bytes: u64 = self.layout.roles(layer)?.iter().map(|role| role.bytes).sum();
        let source = self.slot_buffer(slot);
        // SAFETY: the caller's page-locked target of the slot's bytes; waited for below.
        unsafe { gpu.transfer(Stream::Download, &source, 0, target, bytes)? };
        let mark = gpu.mark(Stream::Download)?;
        self.slots[slot].guards[1] = Some(mark);
        gpu.mark_done(mark, true)?;
        Ok(true)
    }
}
