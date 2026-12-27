//! Sequence state snapshots, serialization, restoration, and rewind.

use super::super::{Hparams, Tensors};
use super::*;

/// The sequence state a later pass continues, in host memory ([`Engine::snapshot`]): the window
/// rings' rows of the last `window` positions (oldest first), each kv source's compressed rows,
/// index keys and tail rows, and the counters.
#[derive(Default, Debug, PartialEq)]
pub struct Snapshot {
    pub(super) position: usize,
    pub(super) history: Vec<u32>,
    /// (layer, groups, tail) of each kv source
    pub(super) sources: Vec<(usize, usize, usize)>,
    pub(super) windows: Vec<(usize, Vec<f32>)>,
    /// (layer, [compressed rows, index keys, tail kv, tail gate])
    pub(super) rows: Vec<(usize, [Vec<f32>; 4])>,
    /// Compressed rows and index keys still in the devices' buffers ([`Engine::finish_snapshot`]).
    pub(super) pending: bool,
    /// S1 VRAM slot from which this snapshot was captured (so pending background copies always
    /// read from the originating slot's buffers even after switching slots; not serialized).
    pub(super) slot_id: usize,
}

impl Snapshot {
    /// Whether its compressed rows and index keys are still to be copied.
    pub fn pending(&self) -> bool {
        self.pending
    }

    /// Originating S1 VRAM slot for pending copies.
    pub fn slot_id(&self) -> usize {
        self.slot_id
    }

    /// The sequence's length when it was taken.
    pub fn position(&self) -> usize {
        self.position
    }

    /// The sequence's tokens.
    pub fn history(&self) -> &[u32] {
        &self.history
    }

    /// Host bytes it holds (pending ones too: their room is taken).
    pub fn bytes(&self) -> u64 {
        let floats: usize = self.windows.iter().map(|(_, rows)| rows.capacity()).sum::<usize>()
            + self.rows.iter().flat_map(|(_, kept)| kept.iter().map(Vec::capacity)).sum::<usize>();
        (floats * 4 + self.history.capacity() * 4) as u64
    }
}

/// The bytes a [`Snapshot`] is kept in ([`Snapshot::to_bytes`]): this tag and format, then the position, the history's tokens, each kv
/// source's (layer, groups, tail), each window's (layer, rows) and each source's four arrays (layer, compressed rows, index keys, tail kv,
/// tail gate), every count before what it counts, little-endian.
pub(super) const SNAPSHOT_TAG: &[u8; 8] = b"SDS41SNP";
pub(super) const SNAPSHOT_FORMAT: u64 = 1;

impl Snapshot {
    /// The snapshot as bytes, for a later start ([`Snapshot::from_bytes`]); refused while its copy is pending.
    pub fn to_bytes(&self) -> Result<Vec<u8>> {
        if self.pending {
            return Err("a snapshot written before its copy finished".into());
        }
        fn put(out: &mut Vec<u8>, value: usize) {
            out.extend_from_slice(&(value as u64).to_le_bytes());
        }
        fn floats(out: &mut Vec<u8>, values: &[f32]) {
            put(out, values.len());
            out.extend(values.iter().flat_map(|value| value.to_le_bytes()));
        }
        let mut out = Vec::with_capacity(self.bytes() as usize + 4096);
        out.extend_from_slice(SNAPSHOT_TAG);
        put(&mut out, SNAPSHOT_FORMAT as usize);
        put(&mut out, self.position);
        put(&mut out, self.history.len());
        out.extend(self.history.iter().flat_map(|token| token.to_le_bytes()));
        put(&mut out, self.sources.len());
        for &(layer, groups, tail) in &self.sources {
            [layer, groups, tail].into_iter().for_each(|value| put(&mut out, value));
        }
        put(&mut out, self.windows.len());
        for (layer, rows) in &self.windows {
            put(&mut out, *layer);
            floats(&mut out, rows);
        }
        put(&mut out, self.rows.len());
        for (layer, kept) in &self.rows {
            put(&mut out, *layer);
            kept.iter().for_each(|values| floats(&mut out, values));
        }
        Ok(out)
    }

    /// A snapshot from [`Snapshot::to_bytes`]'s bytes: refused if they are not whole, of another format, or longer than it. Whether it fits
    /// an engine is [`Engine::check_snapshot`]'s to say.
    pub fn from_bytes(bytes: &[u8]) -> Result<Snapshot> {
        struct Reader<'a>(&'a [u8]);
        impl Reader<'_> {
            fn take(&mut self, len: usize) -> Result<&[u8]> {
                if self.0.len() < len {
                    return Err("a kept snapshot cut short".into());
                }
                let (taken, rest) = self.0.split_at(len);
                self.0 = rest;
                Ok(taken)
            }
            fn count(&mut self) -> Result<usize> {
                let value = u64::from_le_bytes(self.take(8)?.try_into().unwrap());
                usize::try_from(value).ok().filter(|&value| value <= self.0.len()).ok_or_else(|| "a kept snapshot's count beyond its bytes".into())
            }
            fn value(&mut self) -> Result<usize> {
                Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()) as usize)
            }
            fn floats(&mut self) -> Result<Vec<f32>> {
                let count = self.count()?;
                Ok(self.take(count.checked_mul(4).ok_or("a kept snapshot's count beyond its bytes")?)?.chunks_exact(4)
                    .map(|bytes| f32::from_le_bytes(bytes.try_into().unwrap())).collect())
            }
        }
        let mut reader = Reader(bytes);
        if reader.take(8)? != SNAPSHOT_TAG || reader.value()? as u64 != SNAPSHOT_FORMAT {
            return Err("not a kept snapshot of this format".into());
        }
        let mut snapshot = Snapshot { position: reader.value()?, ..Default::default() };
        let tokens = reader.count()?;
        snapshot.history = reader.take(tokens.checked_mul(4).ok_or("a kept snapshot's count beyond its bytes")?)?.chunks_exact(4)
            .map(|bytes| u32::from_le_bytes(bytes.try_into().unwrap())).collect();
        for _ in 0..reader.count()? {
            snapshot.sources.push((reader.value()?, reader.value()?, reader.value()?));
        }
        for _ in 0..reader.count()? {
            let layer = reader.value()?;
            snapshot.windows.push((layer, reader.floats()?));
        }
        for _ in 0..reader.count()? {
            let layer = reader.value()?;
            snapshot.rows.push((layer, [reader.floats()?, reader.floats()?, reader.floats()?, reader.floats()?]));
        }
        if !reader.0.is_empty() {
            return Err("a kept snapshot with bytes after its end".into());
        }
        Ok(snapshot)
    }
}

/// `values` at `len` and no larger: a buffer taken again neither keeps an earlier, longer
/// checkpoint's memory nor doubles as it grows (the budget counts what is held).
pub(super) fn fit<T: Clone + Default>(values: &mut Vec<T>, len: usize) {
    values.reserve_exact(len.saturating_sub(values.len()));
    values.resize(len, T::default());
    values.shrink_to_fit();
}

/// `values` empty, with room for `len` and no more (as [`fit`]), for a copy to fill later.
pub(super) fn fit_room<T>(values: &mut Vec<T>, len: usize) {
    values.clear();
    values.shrink_to(len);
    values.reserve_exact(len);
}

/// Host bytes a [`Snapshot`] holds, known before it is taken: `layers` window rings' rows of the
/// last `window` of `position` positions, each kv source's compressed rows and index keys (its
/// `groups`) and its two tail rows, of `dim` and `index_dim` floats, and `history` tokens.
pub fn snapshot_bytes(position: usize, window: usize, layers: usize, dim: usize, index_dim: usize, groups: &[usize], history: usize) -> u64 {
    // (the window rows and tails F32, the compressed rows and index keys BF16)
    let floats = layers * position.min(window) * dim + groups.iter().map(|&groups| groups * (dim + index_dim) / 2 + 2 * dim).sum::<usize>();
    ((floats + history) * 4) as u64
}

/// Host bytes a [`Snapshot`] of a sequence at the full `context` holds, the most one ever does: every kv
/// source's groups at the end of the context (`context / ratio`), the window rings of every layer and
/// `context` tokens of history, as [`snapshot_bytes`] counts them. (Engines that split the layers each hold their
/// own copy of the history, 4 bytes a token.)
pub fn full_snapshot_bytes(hp: &Hparams, context: usize) -> u64 {
    let groups: Vec<usize> = hp.layers.iter().enumerate()
        .filter_map(|(layer, plan)| plan.compressed.filter(|c| c.kv_source == layer))
        .map(|c| context / c.ratio).collect();
    snapshot_bytes(context, hp.window, hp.layers.len(), hp.head_dim, hp.index_dim, &groups, context)
}

/// VRAM the index scores of a pass of `rows` rows take on each device: a score for every row and every
/// position's group of a `context`-token sequence (a ratio-1 source has one a position), F32. Sized for the
/// whole context: 256 MiB for 256 rows at 262144 tokens, 1 GiB at 1048576.
pub fn score_bytes(rows: usize, context: usize) -> u64 {
    (rows * (context + 1) * 4) as u64
}

/// Positions `first..end` in a ring of `ring` rows: (ring row, rows, rows before it), at most two.
pub(super) fn ring_runs(first: usize, end: usize, ring: usize) -> Vec<(usize, usize, usize)> {
    let mut runs = Vec::new();
    let mut position = first;
    while position < end {
        let at = position % ring;
        let run = (ring - at).min(end - position);
        runs.push((at, run, position - first));
        position += run;
    }
    runs
}

impl<'a, T: Tensors> Engine<'a, T> {
    /// The sequence state a later pass continues, as the first device holds it (for comparing
    /// runs): per layer, its window ring's rows of the last `window` positions (oldest first), and
    /// per kv source layer its compressed rows, index keys and the rows waiting in its tail.
    pub fn state(&mut self) -> Result<Vec<(String, Vec<f32>)>> {
        self.state_on(0)
    }

    /// [`Engine::state`] as device `device` of the engine's holds it (every device holds the same).
    pub fn state_on(&mut self, device: usize) -> Result<Vec<(String, Vec<f32>)>> {
        let (window, dim, index_dim, ring) = (self.hp.window, self.hp.head_dim, self.hp.index_dim, self.ring);
        let shard = self.shards.get_mut(device).ok_or("no such device in the engine")?;
        let mut state = Vec::new();
        for (&layer, buffer) in &shard.rings {
            let mut rows = vec![0f32; ring * dim];
            shard.gpu.read_buffer(buffer, 0, &mut rows)?;
            let last: Vec<f32> = (self.position.saturating_sub(window)..self.position)
                .flat_map(|position| rows[position % ring * dim..(position % ring + 1) * dim].iter().copied()).collect();
            state.push((format!("layer {layer} window"), last));
        }
        for (&layer, buffers) in &shard.sources {
            let source = &self.sources[&layer];
            let mut rows = vec![0u16; source.groups * dim];
            let mut keys = vec![0u16; source.groups * index_dim];
            let mut tail = vec![0f32; 2 * source.tail.min(1) * dim];
            if source.groups > 0 {
                shard.gpu.read_buffer(&buffers.rows, 0, &mut rows)?;
                shard.gpu.read_buffer(&buffers.keys, 0, &mut keys)?;
            }
            let widen = |halves: Vec<u16>| -> Vec<f32> { halves.into_iter().map(|half| f32::from_bits(u32::from(half) << 16)).collect() };
            let (rows, keys) = (widen(rows), widen(keys));
            if !tail.is_empty() {
                shard.gpu.read_buffer(&buffers.tail_kv, 0, &mut tail[..dim])?;
                shard.gpu.read_buffer(&buffers.tail_gate, 0, &mut tail[dim..])?;
            }
            state.extend([(format!("layer {layer} compressed"), rows), (format!("layer {layer} keys"), keys),
                          (format!("layer {layer} tail"), tail)]);
        }
        Ok(state)
    }

    /// Host bytes [`Engine::snapshot`] would take now.
    /// The host bytes a [`Snapshot`] of a sequence of `tokens` takes on this engine (a kept conversation's, before it is read).
    pub fn snapshot_bytes_at(&self, tokens: usize) -> u64 {
        let groups: Vec<usize> = self.sources.keys().map(|&layer| tokens / self.hp.layers[layer].compressed.map_or(1, |c| c.ratio)).collect();
        snapshot_bytes(tokens, self.hp.window, self.shards[0].rings.len(), self.hp.head_dim, self.hp.index_dim, &groups, tokens)
    }

    pub fn snapshot_bytes(&self) -> u64 {
        let groups: Vec<usize> = self.sources.values().map(|source| source.groups).collect();
        snapshot_bytes(self.position, self.hp.window, self.shards[0].rings.len(), self.hp.head_dim, self.hp.index_dim, &groups,
                       self.history.len())
    }

    /// The sequence state a later pass continues, copied to host memory: every device holds the
    /// same (see the module documentation), so from the first. [`Engine::restore`] starts that
    /// sequence over from it, whatever ran in between.
    pub fn snapshot(&mut self) -> Result<Snapshot> {
        let mut snapshot = Snapshot::default();
        self.snapshot_into(&mut snapshot)?;
        self.finish_snapshot(&mut snapshot, usize::MAX)?;
        Ok(snapshot)
    }

    /// [`Engine::snapshot`] into `snapshot`, its buffers taken again (resized, not made anew): a
    /// checkpoint taken over an earlier one touches no new memory but for the sequence's growth,
    /// where new memory every turn (hundreds of MB at long context) waited on the kernel's direct
    /// reclaim whenever the host ran short of free pages. The compressed rows and index keys, nearly
    /// all of it, are left [`pending`](Snapshot::pending) for [`Engine::finish_snapshot`]: the
    /// sequence only grows past them until a reset, a restore or a rewind below the snapshot (a
    /// served checkpoint copied them before the first token, ~0.2 s at 110K tokens and 2-4 s when
    /// the host had to find the pages).
    pub fn snapshot_into(&mut self, snapshot: &mut Snapshot) -> Result<()> {
        self.copy_state(snapshot, true)
    }

    /// Keep, from the next pass that runs over `position` (past its first token, before its last), the state the sequence has
    /// there: [`Engine::snapshot_captured_into`] copies it after that pass, as a pass ending there would have left it. The pass
    /// computes the window rows behind it as well (a decoder layer's otherwise only reach back from the last row) and keeps each
    /// kv source's compressor row there. So the state a checkpoint takes partway into a prompt needs no pass of its own for
    /// the tokens after it, whose experts the pass before had read and given up again (~180 ms a request on two R9700s).
    pub fn capture_at(&mut self, position: Option<usize>) {
        self.capture = position;
    }

    /// The position whose state the last pass kept ([`Engine::capture_at`]), if it ran over one.
    pub fn captured_position(&self) -> Option<usize> {
        self.captured.as_ref().map(|(point, keep)| point.start + keep)
    }

    /// [`Engine::snapshot_into`] of the state at the captured position ([`Engine::capture_at`]) of the last pass: what
    /// [`Engine::rewind`] to that pass's first tokens would leave, read from where the pass left it, the held sequence as it is.
    /// The window ring holds a batch of rows beyond the window, so the rows behind the position are still there; the
    /// compressed rows and index keys are the kept groups' (copied later, pending, as the sequence only grows past them); the
    /// compressor row waiting there is the one the pass kept.
    pub fn snapshot_captured_into(&mut self, snapshot: &mut Snapshot) -> Result<()> {
        let (point, keep) = self.captured.as_ref().ok_or("no pass ran over the captured position")?;
        let (window, dim, index_dim, ring) = (self.hp.window, self.hp.head_dim, self.hp.index_dim, self.ring);
        let position = point.start + keep;
        let first = position.saturating_sub(window);
        let shard = &mut self.shards[0];
        snapshot.windows.resize_with(shard.rings.len(), Default::default);
        for ((&layer, buffer), (kept_layer, rows)) in shard.rings.iter().zip(&mut snapshot.windows) {
            *kept_layer = layer;
            fit(rows, (position - first) * dim);
            for (at, run, done) in ring_runs(first, position, ring) {
                shard.gpu.read_buffer(buffer, at * dim, &mut rows[done * dim..(done + run) * dim])?;
            }
        }
        snapshot.rows.resize_with(shard.sources.len(), Default::default);
        snapshot.sources.clear();
        for ((&layer, buffers), (kept_layer, kept)) in shard.sources.iter().zip(&mut snapshot.rows) {
            *kept_layer = layer;
            let ratio = self.sources.get(&layer).ok_or("a kv source went missing")?.ratio;
            let &(groups_before, tail_before) = point.sources.get(&layer).ok_or("a kv source went missing")?;
            let (groups, tail) = (groups_before + (tail_before + keep) / ratio, (tail_before + keep) % ratio);
            let [rows, keys, tail_kv, tail_gate] = kept;
            fit_room(rows, groups * dim / 2);
            fit_room(keys, groups * index_dim / 2);
            // (with no row waiting there the tail is not read again)
            let (from_kv, from_gate) = if tail > 0 { (&buffers.mark_kv, &buffers.mark_gate) } else { (&buffers.tail_kv, &buffers.tail_gate) };
            for (buffer, values) in [(from_kv, tail_kv), (from_gate, tail_gate)] {
                fit(values, dim);
                shard.gpu.read_buffer(buffer, 0, values)?;
            }
            snapshot.sources.push((layer, groups, tail));
        }
        snapshot.pending = snapshot.rows.iter().any(|(_, kept)| kept[0].capacity() + kept[1].capacity() > 0);
        snapshot.slot_id = self.active_slot;
        let held = self.history.len() - (point.rows - keep);
        fit(&mut snapshot.history, held);
        snapshot.history.copy_from_slice(&self.history[..held]);
        snapshot.position = position;
        Ok(())
    }

    /// [`Engine::snapshot_into`] without the compressed rows and index keys, not even room for them: a mark that only the
    /// sequence it was taken of goes back to, in place ([`Engine::rewind_to`], while it still [extends](Engine::extends)
    /// it). What it copies is the window's rows and the tails, so that one can be taken every few hundred tokens of a reply;
    /// [`Engine::restore`] is not for it.
    pub fn mark_into(&mut self, snapshot: &mut Snapshot) -> Result<()> {
        self.copy_state(snapshot, false)
    }

    /// The state a snapshot holds at once: with `whole`, room for the compressed rows and index keys too, left pending.
    pub(super) fn copy_state(&mut self, snapshot: &mut Snapshot, whole: bool) -> Result<()> {
        let (window, dim, index_dim, ring, position) = (self.hp.window, self.hp.head_dim, self.hp.index_dim, self.ring, self.position);
        let shard = &mut self.shards[0];
        let first = position.saturating_sub(window);
        snapshot.windows.resize_with(shard.rings.len(), Default::default);
        for ((&layer, buffer), (kept_layer, rows)) in shard.rings.iter().zip(&mut snapshot.windows) {
            *kept_layer = layer;
            fit(rows, (position - first) * dim);
            for (at, run, done) in ring_runs(first, position, ring) {
                shard.gpu.read_buffer(buffer, at * dim, &mut rows[done * dim..(done + run) * dim])?;
            }
        }
        snapshot.rows.resize_with(shard.sources.len(), Default::default);
        for ((&layer, buffers), (kept_layer, kept)) in shard.sources.iter().zip(&mut snapshot.rows) {
            *kept_layer = layer;
            let groups = self.sources[&layer].groups;
            // (the compressed rows and index keys as they are, BF16 pairs in F32 words; the dims are even)
            let [rows, keys, tail_kv, tail_gate] = kept;
            fit_room(rows, if whole { groups * dim / 2 } else { 0 });
            fit_room(keys, if whole { groups * index_dim / 2 } else { 0 });
            for (buffer, values) in [(&buffers.tail_kv, tail_kv), (&buffers.tail_gate, tail_gate)] {
                fit(values, dim);
                shard.gpu.read_buffer(buffer, 0, values)?;
            }
        }
        snapshot.pending = snapshot.rows.iter().any(|(_, kept)| kept[0].capacity() + kept[1].capacity() > 0);
        snapshot.slot_id = self.active_slot;
        snapshot.sources.clear();
        snapshot.sources.extend(self.sources.iter().map(|(&layer, source)| (layer, source.groups, source.tail)));
        fit(&mut snapshot.history, self.history.len());
        snapshot.history.copy_from_slice(&self.history);
        snapshot.position = position;
        Ok(())
    }

    /// Copy up to `most` floats of a [`Engine::snapshot_into`]'s pending compressed rows and index
    /// keys from the originating S1 slot (`snapshot.slot_id`), while the sequence has not gone below it;
    /// the floats copied.
    pub fn finish_snapshot(&mut self, snapshot: &mut Snapshot, most: usize) -> Result<usize> {
        if !snapshot.pending {
            return Ok(0);
        }
        let (dim, index_dim) = (self.hp.head_dim, self.hp.index_dim);
        let active_slot = self.active_slot;
        let shard = &mut self.shards[0];
        let slot_sources = if snapshot.slot_id == active_slot {
            &shard.sources
        } else {
            &shard
                .inactive_slots
                .get(snapshot.slot_id)
                .and_then(Option::as_ref)
                .ok_or("a pending snapshot's originating S1 slot is missing")?
                .sources
        };
        let (mut copied, mut pending) = (0, false);
        for (layer, kept) in &mut snapshot.rows {
            let groups = snapshot.sources.iter().find(|source| source.0 == *layer).ok_or("a snapshot of another engine's layers")?.1;
            let buffers = slot_sources.get(layer).ok_or("a snapshot of another engine's layers")?;
            for ((buffer, len), values) in [(&buffers.rows, groups * dim / 2), (&buffers.keys, groups * index_dim / 2)].into_iter().zip(kept.iter_mut()) {
                let (done, take) = (values.len(), (len - values.len()).min(most - copied));
                if take > 0 {
                    values.resize(done + take, 0.0);
                    shard.gpu.read_buffer(buffer, done, &mut values[done..])?;
                    copied += take;
                }
                pending |= values.len() < len;
            }
        }
        snapshot.pending = pending;
        Ok(copied)
    }

    /// [`Engine::finish_snapshot`] as far as a sequence of `tokens` reaches on the active slot
    /// (only checkpoints originating from `self.active_slot` can be overwritten by the active slot's
    /// next pass).
    pub fn finish_snapshot_below(&mut self, snapshot: &mut Snapshot, tokens: usize) -> Result<()> {
        self.finish_snapshot_below_for_slot(self.active_slot, snapshot, tokens)
    }

    /// Slot-scoped [`Engine::finish_snapshot_below`]: finishes pending rows of `snapshot` only up
    /// to `tokens + STATE_AHEAD` when `snapshot` originated from S1 slot `slot`.
    pub fn finish_snapshot_below_for_slot(&mut self, slot: usize, snapshot: &mut Snapshot, tokens: usize) -> Result<()> {
        // Only snapshots whose pending rows still reside in `slot`'s buffers can collide
        // with writes from `slot`'s upcoming pass.
        if !snapshot.pending || snapshot.slot_id != slot || self.slot_position(slot) >= snapshot.position {
            return Ok(());
        }
        let active_slot = self.active_slot;
        let (hp, shard) = (&self.hp, &mut self.shards[0]);
        let (dim, index_dim) = (hp.head_dim, hp.index_dim);
        let slot_sources = if slot == active_slot {
            &shard.sources
        } else {
            &shard
                .inactive_slots
                .get(slot)
                .and_then(Option::as_ref)
                .ok_or("a pending snapshot's originating S1 slot is missing")?
                .sources
        };
        let mut pending = false;
        for (layer, kept) in &mut snapshot.rows {
            let groups = snapshot.sources.iter().find(|source| source.0 == *layer).ok_or("a snapshot of another engine's layers")?.1;
            let ratio = hp.layers[*layer].compressed.map_or(1, |c| c.ratio);
            let reach = (tokens + STATE_AHEAD) / ratio + 1;
            let buffers = slot_sources.get(layer).ok_or("a snapshot of another engine's layers")?;
            for ((buffer, width), values) in [(&buffers.rows, dim / 2), (&buffers.keys, index_dim / 2)].into_iter().zip(kept.iter_mut()) {
                let (len, done) = (groups * width, values.len());
                let upto = len.min(reach * width);
                if upto > done {
                    values.resize(upto, 0.0);
                    shard.gpu.read_buffer(buffer, done, &mut values[done..])?;
                }
                pending |= values.len() < len;
            }
        }
        snapshot.pending = pending;
        Ok(())
    }

    /// Whether `snapshot` (from another start: [`Snapshot::from_bytes`]) fits this engine to the byte: its layers' windows, kv sources and
    /// arrays as this engine's would be at its position, within its context and with the history its position says.
    pub fn check_snapshot(&self, snapshot: &Snapshot) -> Result<()> {
        let refused = |why: &str| Err(format!("a kept snapshot refused: {why}").into());
        let (dim, index_dim, position) = (self.hp.head_dim, self.hp.index_dim, snapshot.position);
        if position == 0 || position.checked_add(1).is_none_or(|next| next >= self.settings.context) || snapshot.history.len() != position
            || snapshot.pending {
            return refused("its position and history");
        }
        let rings: Vec<usize> = self.shards[0].rings.keys().copied().collect();
        let windows: Vec<usize> = snapshot.windows.iter().map(|(layer, _)| *layer).collect();
        let first = position.saturating_sub(self.hp.window);
        if windows != rings || snapshot.windows.iter().any(|(_, rows)| rows.len() != (position - first) * dim) {
            return refused("its windows");
        }
        let sources: Vec<usize> = self.shards[0].sources.keys().copied().collect();
        if snapshot.sources.iter().map(|source| source.0).collect::<Vec<_>>() != sources
            || snapshot.rows.iter().map(|(layer, _)| *layer).collect::<Vec<_>>() != sources {
            return refused("its kv sources");
        }
        for (&(layer, groups, tail), (_, kept)) in snapshot.sources.iter().zip(&snapshot.rows) {
            let ratio = self.hp.layers[layer].compressed.map_or(1, |c| c.ratio);
            if groups != position / ratio || tail != position % ratio || kept[0].len() != groups * dim / 2 || kept[1].len() != groups * index_dim / 2
                || kept[2].len() != dim || kept[3].len() != dim {
                return refused("a kv source's rows");
            }
        }
        Ok(())
    }

    /// Put a [`Engine::snapshot`] back on every device: the sequence as it was then.
    pub fn restore(&mut self, snapshot: &Snapshot) -> Result<()> {
        if snapshot.pending {
            return Err("a snapshot restored before its copy finished".into());
        }
        let (dim, ring, position) = (self.hp.head_dim, self.ring, snapshot.position);
        // (the kv sources' buffers back from the expert stores before the snapshot's rows go in)
        self.reserve_state(position)?;
        for shard in &mut self.shards {
            for (layer, rows) in &snapshot.windows {
                let buffer = shard.rings.get(layer).ok_or("a snapshot of another engine's layers")?;
                for (at, run, done) in ring_runs(position - rows.len() / dim, position, ring) {
                    shard.gpu.write_buffer(buffer, (at * dim * 4) as u64, &rows[done * dim..(done + run) * dim])?;
                }
            }
            for (layer, kept) in &snapshot.rows {
                let buffers = shard.sources.get(layer).ok_or("a snapshot of another engine's layers")?;
                for (buffer, values) in [&buffers.rows, &buffers.keys, &buffers.tail_kv, &buffers.tail_gate].into_iter().zip(kept) {
                    if !values.is_empty() {
                        shard.gpu.write_buffer(buffer, 0, values)?;
                    }
                }
            }
        }
        for &(layer, groups, tail) in &snapshot.sources {
            let source = self.sources.get_mut(&layer).ok_or("a snapshot of another engine's layers")?;
            (source.groups, source.tail) = (groups, tail);
        }
        self.position = position;
        self.history.clone_from(&snapshot.history);
        self.rewind = None;
        self.batch_rewinds.clear();
        self.captured = None;
        self.primed = None;
        Ok(())
    }

    /// Tests only: the pass `passes` passes from now (0: the next) that reads logits ends void, as a part link's wait that
    /// gave up ends it (its layers ran, the sequence not advanced).
    #[doc(hidden)]
    pub fn void_pass_in(&mut self, passes: usize) {
        self.void_in = Some(passes);
    }

    /// Tests only: make the next `count` consecutive logit-reading passes end void.
    #[doc(hidden)]
    pub fn void_next_passes(&mut self, count: usize) {
        self.void_streak = count;
    }

    /// Whether the held sequence extends `snapshot`'s: the devices then hold its compressed rows and
    /// index keys as they were when it was taken (a later position never writes a complete group's).
    pub fn extends(&self, snapshot: &Snapshot) -> bool {
        self.position >= snapshot.position && self.history.starts_with(&snapshot.history)
    }

    /// [`Engine::restore`] of a snapshot the held sequence [extends](Engine::extends): only what the
    /// positions since changed goes back (the window's rows, the incomplete groups' tails) with the
    /// counts. The compressed rows and index keys stay as the devices hold them, neither written nor
    /// read from the snapshot, which may still be pending (its copy goes on while the sequence stays
    /// at or above it). A follow-up turn whose client sent the last reply back otherwise than it was
    /// generated (without its reasoning) resumes so: the whole state's copy back took ~1.4 s at 20K.
    pub fn rewind_to(&mut self, snapshot: &Snapshot) -> Result<()> {
        if !self.extends(snapshot) {
            return Err("a rewind to a snapshot the held sequence does not extend".into());
        }
        let (dim, ring, position) = (self.hp.head_dim, self.ring, snapshot.position);
        for shard in &mut self.shards {
            for (layer, rows) in &snapshot.windows {
                let buffer = shard.rings.get(layer).ok_or("a snapshot of another engine's layers")?;
                for (at, run, done) in ring_runs(position - rows.len() / dim, position, ring) {
                    shard.gpu.write_buffer(buffer, (at * dim * 4) as u64, &rows[done * dim..(done + run) * dim])?;
                }
            }
            for (layer, kept) in &snapshot.rows {
                let buffers = shard.sources.get(layer).ok_or("a snapshot of another engine's layers")?;
                for (buffer, values) in [&buffers.tail_kv, &buffers.tail_gate].into_iter().zip(&kept[2..]) {
                    if !values.is_empty() {
                        shard.gpu.write_buffer(buffer, 0, values)?;
                    }
                }
            }
        }
        for &(layer, groups, tail) in &snapshot.sources {
            let source = self.sources.get_mut(&layer).ok_or("a snapshot of another engine's layers")?;
            (source.groups, source.tail) = (groups, tail);
        }
        self.position = position;
        self.history.clone_from(&snapshot.history);
        self.rewind = None;
        self.captured = None;
        self.primed = None;
        // (the state's rooms past it back to the stores, as far as a restore there gives them)
        self.reserve_state(position)
    }
}
