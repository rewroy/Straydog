//! Long prefill, layer-order prefill, staging ring, and VRAM room management.

use std::ffi::c_void;
use straydog_gpu::ffi;
use super::*;

impl Backend {
    /// The bytes the expert slots hold, apart from the staging slots (0 without a pool).
    pub fn expert_cache_bytes(&self) -> Result<u64> {
        let mut arena = 0;
        // SAFETY: a live device and a valid out-parameter; this only reads its current allocation accounting.
        check(unsafe { ffi::sd_hybrid_cache_bytes(self.handle, &mut arena) })?;
        Ok(arena)
    }

    /// Predict the ordinary single-device batch after lending the cache, without reallocating or changing a decoder plan.
    pub(crate) fn ordinary_prefill_rows(&self, batch: u64) -> Result<u64> {
        if self.slot_stage == 0 || self.parts != 1 || self.long_prefill.is_some() || batch >= LONG_PREFILL_ROWS {
            return Ok(batch.max(self.prefill_capacity));
        }
        let mut arena = 0;
        // SAFETY: a live device and a valid out-parameter; this only reads its current allocation accounting.
        check(unsafe { ffi::sd_hybrid_cache_bytes(self.handle, &mut arena) })?;
        let (used, budget) = self.budget_memory()?;
        // Replacing the pool releases its reserve too, while K/V and CPU-partial owners remain.
        let lent = if kv_cache_retention_requested() {
            let accounting = self.memory_accounting()?;
            after_lending_pool(used, accounting.pool_requested, accounting.pool_reserve, self.slot_stage * self.slot_size, 2 << 20)?
        } else { used.saturating_sub(arena) };
        let free = budget.saturating_sub(lent.saturating_add(self.slot_margin))
            .saturating_add(prefill_workspace_bytes(self.prefill_capacity, self.grouped()));
        Ok(batch.max(widened_prefill_rows(self.prefill_capacity, free, self.grouped())))
    }

    /// A long prompt borrows the expert cache's VRAM to widen its batches. On multiple devices it
    /// fills the cache again with what fits beside the wider workspaces; one device uses only
    /// the staging pool until [`Backend::end_long_prefill`] restores its original cache.
    pub fn begin_long_prefill(&mut self, keep_cache: bool) -> Result<u64> {
        if self.slot_stage == 0 || self.parts != 1 || self.long_prefill.is_some() || (keep_cache && self.prefill_capacity >= LONG_PREFILL_ROWS) {
            return Ok(self.prefill_capacity);
        }
        self.release_vision_resident()?;
        // SAFETY: a live handle, between batches.
        check(unsafe { ffi::sd_expert_slots_release(self.handle) })?;
        self.long_prefill = Some(self.prefill_capacity);
        self.restore_slots(0)?;
        let (used, budget) = self.budget_memory()?;
        let free = budget.saturating_sub(used + self.slot_margin) + prefill_workspace_bytes(self.prefill_capacity, self.grouped());
        let capacity = widened_prefill_rows(self.prefill_capacity, free, self.grouped());
        if capacity > self.prefill_capacity { self.prefill_buffers(capacity)?; }
        if keep_cache {
            // The stage-only pool made room for the workspaces. Put the remaining expert cache
            // back for this device's layers, instead of streaming every route from host memory.
            check(unsafe { ffi::sd_expert_slots_release(self.handle) })?;
            self.slots_back()?;
            if self.long_prefill == Some(self.prefill_capacity) {
                self.long_prefill = None;
            }
        }
        Ok(self.prefill_capacity)
    }

    /// Room in the budget for `bytes` more, for a while (the vision encoder's, between requests): where what is free is short, the
    /// expert pool is let go as a long prompt lets it go, and [`Backend::room_back`] puts it back. Whether it was let go; Err where
    /// even so there would be no room (nothing is let go then).
    pub fn make_room(&mut self, bytes: u64) -> Result<bool> {
        let (used, budget) = self.budget_memory()?;
        if used.saturating_add(self.slot_margin).saturating_add(bytes) <= budget {
            return Ok(false);
        }
        // Drop any cached resident vision weights first before ever touching expert slots.
        if self.release_vision_resident()? {
            let (used, budget) = self.budget_memory()?;
            if used.saturating_add(self.slot_margin).saturating_add(bytes) <= budget {
                return Ok(false);
            }
        }
        if self.slot_stage == 0 || self.parts != 1 || self.long_prefill.is_some() {
            return Err(format!("no room for {} MB more in this device's budget", bytes >> 20));
        }
        // SAFETY: a live handle, between requests.
        check(unsafe { ffi::sd_expert_slots_release(self.handle) })?;
        self.restore_slots(0)?;
        let (used, budget) = self.budget_memory()?;
        if used.saturating_add(self.slot_margin).saturating_add(bytes) > budget {
            self.room_back(true)?;
            return Err(format!("no room for {} MB more in this device's budget, even with its expert pool let go", bytes >> 20));
        }
        Ok(true)
    }

    /// The expert pool [`Backend::make_room`] let go, back (when it did), with the experts that use it most.
    pub fn room_back(&mut self, let_go: bool) -> Result<()> {
        if !let_go {
            return Ok(());
        }
        // SAFETY: a live handle, between requests.
        check(unsafe { ffi::sd_expert_slots_release(self.handle) })?;
        self.slots_back()
    }

    /// Lend the vocabulary projection, whose authenticated host copy the model keeps. No decoder plan owns it.
    pub fn lend_prefill_head(&mut self) -> Result<()> {
        let key = "output.weight:None";
        if let Some(entry) = self.cache.get(key).copied() {
            // SAFETY: an owned allocation; native code refuses resident/decoder dependencies and drops dependent graphs.
            check(unsafe { ffi::sd_release(self.handle, entry.pointer) })?;
            self.cache.remove(key);
            self.resident.remove(key);
        }
        Ok(())
    }

    /// The widest layer-order batch whose workspaces fit beside a bank pool of `bank_bytes` in `free` bytes.
    pub(super) fn layer_prefill_capacity(&self, bank_bytes: u64, free: u64) -> Option<u64> {
        LAYER_CAPACITIES.into_iter().find(|rows| bank_bytes + prefill_workspace_bytes(*rows, self.grouped()) + self.slot_margin + 3 * ALLOCATION_TAIL <= free)
    }

    /// The batch a layer-order pass of `rows` hidden rows takes beside `bank_bytes` of banks in `free` bytes, `capacity` where nothing asks
    /// otherwise: where its rows do not fit whole beside it (or are not to be held, `held` false) and are to move between the host and VRAM beside the compute (`ring`), the largest
    /// batch of at least [`RING_LEAST_ROWS`] that leaves the rows' ring its room ([`rows_ring_shape`]), else `capacity`. On an RTX 5070 Ti PC
    /// at --vram 5.5 a 35,910-token prompt's 512-row batches left 0.07 GiB beside them, the slots' margin and 11 MB: the ring of two 512-row
    /// slots (40 MiB) was refused and the rows went up and down apart from the compute, 3.9-4.0 s and 4.5-4.8 s of a 31.3-31.9 s prefill; at
    /// 256 rows the ring fit, the copies ran beside the compute (no wait) and the prefill took 28.6-28.7 s.
    pub(super) fn layer_ring_capacity(&self, bank_bytes: u64, free: u64, capacity: u64, rows: u64, ring: bool, held: bool) -> u64 {
        ring_capacity(bank_bytes, free, self.slot_margin, capacity, rows, ring, held, self.grouped(), self.width())
    }

    /// Predict [`Backend::begin_layer_prefill`]'s rows after [`Backend::lend_prefill_head`], without allocating or changing anything: what it
    /// frees first (the expert cache's arena, the staging slots unless `staging`, the lent head and the current workspaces) and sizes the
    /// bank and the rows into. 0 where it would refuse.
    pub(crate) fn layer_prefill_rows(&self, bank_bytes: u64, staging: bool) -> Result<u64> {
        if self.slot_stage == 0 || !self.slot_mirror || self.parts != 1 || self.long_prefill.is_some() || bank_bytes == 0 {
            return Ok(0);
        }
        let mut arena = 0;
        // SAFETY: a live device and a valid out-parameter; this only reads its current allocation accounting.
        check(unsafe { ffi::sd_hybrid_cache_bytes(self.handle, &mut arena) })?;
        let mut head = 0;
        if let Some(entry) = self.cache.get("output.weight:None") {
            // SAFETY: a live device, one of its allocations and a valid out-parameter; read only.
            check(unsafe { ffi::sd_allocation_bytes(self.handle, entry.pointer, &mut head) })?;
        }
        let stage = if staging || self.slots_absent { 0 } else { self.slot_stage * self.slot_size };
        let (used, budget) = self.budget_memory()?;
        let lent = if kv_cache_retention_requested() {
            let accounting = self.memory_accounting()?;
            let (stage_requested, stage_reserve) = if staging { (self.slot_stage * self.slot_size, 2 << 20) } else { (0, 0) };
            after_lending_pool(used, accounting.pool_requested, accounting.pool_reserve, stage_requested, stage_reserve)?.saturating_sub(head)
        } else { used.saturating_sub(arena).saturating_sub(stage).saturating_sub(head) };
        let free = budget.saturating_sub(lent) + prefill_workspace_bytes(self.prefill_capacity, self.grouped());
        Ok(self.layer_prefill_capacity(bank_bytes, free).unwrap_or(0))
    }

    /// Borrow cache VRAM and a layer bank pool. The caller restores the head before end_long_prefill restores the cache.
    /// A refused allocation returns None without advancing any model state; the same cleanup is still required.
    /// Without `staging` the staging slots' VRAM goes to the rows as well: layer order loads its banks through the host mirror and
    /// streams no expert, so only an ordinary pass in it (a segment under [`crate::model`]'s minimum) needs them.
    /// `most`: the widest batch to take (u64::MAX: as wide as fits).
    pub fn begin_layer_prefill(&mut self, bank_bytes: u64, staging: bool, rows: u64, ring: bool, held: bool, most: u64) -> Result<Option<u64>> {
        if self.slot_stage == 0 || !self.slot_mirror || self.parts != 1 || self.long_prefill.is_some() || bank_bytes == 0 {
            return Ok(None);
        }
        self.long_prefill = Some(self.prefill_capacity);
        self.prefill_buffers(2)?;
        // (the pool lends what the pass takes, its highest-scoring experts kept; else it all goes, the staging slots too without `staging`)
        if !self.lend_slots(bank_bytes, rows, held, most)? {
            // SAFETY: between passes, no decoder work in flight.
            check(unsafe { ffi::sd_expert_slots_release(self.handle) })?;
            // (the restore also drops the captured graphs that held the pool's addresses)
            self.restore_slots(0)?;
            if !staging {
                // SAFETY: as above; end_long_prefill puts the whole pool back.
                check(unsafe { ffi::sd_expert_slots_release(self.handle) })?;
            }
        }
        let (used, budget) = self.budget_memory()?;
        let free = budget.saturating_sub(used) + prefill_workspace_bytes(self.prefill_capacity, self.grouped());
        let Some(capacity) = self.layer_prefill_capacity(bank_bytes, free) else { return Ok(None) };
        let capacity = capacity.min(most);
        // (the rows' ring kept its room where the rows go to the host: layer_ring_capacity)
        let capacity = self.layer_ring_capacity(bank_bytes, free, capacity, rows, ring, held);
        // Never let a second bank half evict held hidden rows or starve the rows_overlap ring into synchronous transfers.
        let rows_bytes = rows * self.width() as u64 * 4 + 2 * ALLOCATION_TAIL;
        let rows_fit_with_one = held && self.layer_prefill_capacity(bank_bytes + rows_bytes, free).is_some_and(|c| c >= capacity);
        let rows_reserve = if rows_fit_with_one {
            rows_bytes
        } else if ring {
            let (slot, slots) = rows_ring_shape(rows, capacity);
            slot * slots * self.width() as u64 * 4 + 2 * ALLOCATION_TAIL
        } else {
            0
        };
        // (a pool of two banks where it leaves the rows as many: the next layer's bank loads while this one computes, where one bank had the
        // host wait for each layer's compute before the next layer's gather and copies, the GPU idle meanwhile: native load_prefill_bank)
        let pool_bytes = if self.layer_prefill_capacity(2 * bank_bytes + rows_reserve, free).is_some_and(|two| two >= capacity) { 2 * bank_bytes } else { bank_bytes };
        self.prefill_buffers(capacity)?;
        if self.prefill_capacity < 8 { return Ok(None); }
        let mut pool = std::ptr::null_mut();
        // SAFETY: a live device and out-parameter, with no references published until load_layer_bank.
        let status = unsafe { ffi::sd_prefill_bank_allocate(self.handle, pool_bytes, &mut pool) };
        if !pool.is_null() { self.layer_prefill_pool = Some((pool, pool_bytes)); }
        if check(status)? == 1 { return Ok(None); }
        pointer(pool)?;
        Ok(Some(self.prefill_capacity))
    }

    /// Lend a layer-order pass what it takes of the expert pool's VRAM at its widest batch (`most` at most): two banks of `bank_bytes`, the
    /// workspaces, and the `rows` hidden rows where they are to be `held` in VRAM, beyond what is free. The pool keeps its highest-scoring
    /// experts in the rest ([`ffi::sd_expert_slots_lend`]); false where it cannot (a pool not held in chunks), and nothing is lent.
    fn lend_slots(&mut self, bank_bytes: u64, rows: u64, held: bool, most: u64) -> Result<bool> {
        let (used, budget) = self.budget_memory()?;
        let free = budget.saturating_sub(used) + prefill_workspace_bytes(self.prefill_capacity, self.grouped());
        let widest = LAYER_CAPACITIES[0].min(most).max(8);
        let rows_bytes = if held { rows * self.width() as u64 * 4 + 2 * ALLOCATION_TAIL } else { 0 };
        let need = 2 * bank_bytes + prefill_workspace_bytes(widest, self.grouped()) + 2 * self.slot_margin + 5 * ALLOCATION_TAIL + rows_bytes;
        let (mut kept, mut lent) = (0u64, 0i32);
        // SAFETY: a live handle and out-parameters, between passes with no decoder work in flight.
        check(unsafe { ffi::sd_expert_slots_lend(self.handle, need.saturating_sub(free), &mut kept, &mut lent) })?;
        self.slots_lent = lent == 1;
        Ok(self.slots_lent)
    }

    /// Hold `rows` rows of a layer-order pass's hidden state in VRAM, beside what layer order holds (after begin_layer_prefill): None where they
    /// are held, else why not (the pass then moves them to the host and back, as before).
    pub fn hold_layer_rows(&mut self, rows: u64) -> Result<Option<String>> {
        if self.layer_rows.is_some() {
            return Ok(Some("rows already held".into()));
        }
        let (used, budget) = self.budget_memory()?;
        if let Some(reason) = layer_rows_refusal(rows, budget.saturating_sub(used), self.slot_margin, self.width()) {
            return Ok(Some(reason));
        }
        let mut storage = std::ptr::null_mut();
        // SAFETY: a live device and out-parameter; nothing reads the rows before they are put.
        let status = unsafe { ffi::sd_prefill_bank_allocate(self.handle, rows * self.width() as u64 * 4, &mut storage) };
        if !storage.is_null() { self.layer_rows = Some((storage, rows)); }
        if check(status)? == 1 { return Ok(Some("the device refused the allocation".into())); }
        pointer(storage)?;
        Ok(None)
    }

    pub(super) fn held_rows(&self) -> Result<*mut c_void> {
        self.layer_rows.map(|(storage, _)| storage).ok_or_else(|| "no layer rows held in VRAM".into())
    }

    /// Rows from `first` of the held rows, from the host.
    pub fn put_layer_rows(&mut self, first: u64, rows: &[f32]) -> Result<()> {
        let storage = self.held_rows()?;
        if rows.len() % self.width() != 0 { return Err("invalid layer rows".into()); }
        // SAFETY: the held allocation (checked natively against the rows' range) and host rows alive through the call.
        check(unsafe { ffi::sd_layer_rows_put(self.handle, storage, first, rows.as_ptr(), (rows.len() / self.width()) as u64) }).map(drop)
    }

    /// Rows from `first` of the held rows, to the host (after the work queued before).
    pub fn get_layer_rows(&mut self, first: u64, rows: &mut [f32]) -> Result<()> {
        let storage = self.held_rows()?;
        if rows.len() % self.width() != 0 { return Err("invalid layer rows".into()); }
        // SAFETY: as put_layer_rows, with a host place of the rows' size.
        check(unsafe { ffi::sd_layer_rows_get(self.handle, storage, first, rows.as_mut_ptr(), (rows.len() / self.width()) as u64) }).map(drop)
    }

    /// [`Backend::prefill_rows`] from the held rows `first..first + steps`: a device copy into `layer`'s workspace.
    pub fn prefill_rows_held(&mut self, layer: usize, first: u64, steps: u64) -> Result<()> {
        let storage = self.held_rows()?;
        if !(1..=self.prefill_capacity).contains(&steps) { return Err("invalid layer prefill hidden rows".into()); }
        // SAFETY: the held allocation, its range checked natively, and a registered decoder layer.
        check(unsafe { ffi::sd_prefill_rows_held(self.handle, layer as u64, storage, first, steps) }).map(drop)
    }

    /// [`Backend::prefill_layers_into`] of one layer, its output copied back into the held rows `first..first + steps`.
    pub fn prefill_span_held(&mut self, layer: usize, first: u64, position: u64, steps: u64) -> Result<()> {
        let storage = self.held_rows()?;
        if layer > self.shape.mtp_layer() || !(2..=self.prefill_capacity).contains(&steps) || position > self.shape.context as u64 - steps {
            return Err("invalid Straydog resident prefill span".into());
        }
        // SAFETY: the held allocation, its range checked natively; the span's own checks as sd_prefill_span's.
        check(unsafe { ffi::sd_prefill_span_held(self.handle, layer as u64, layer as u64 + 1, position, steps, storage, first) }).map(drop)
    }

    /// Move a layer-order pass's hidden rows (`host`, whole rows on the host) between the host and a ring of two chunk slots in VRAM beside the
    /// compute, where they were not held in VRAM whole (after begin_layer_prefill; see [`Backend::hold_layer_rows`]): the ring takes the budget
    /// the held rows would, `batch` rows a slot, and the host rows are page-locked until the guard ends. Refused (the reason) where the ring does
    /// not fit beside what layer order holds, or the rows cannot be page-locked; the pass then runs as it did.
    pub fn overlap_layer_rows(&mut self, host: &mut [f32], batch: u64, locked: bool) -> Result<RowsOverlapBegin> {
        if self.layer_rows.is_some() {
            return Ok(RowsOverlapBegin::Refused("rows already held".into()));
        }
        if host.is_empty() || host.len() % self.width() != 0 {
            return Err("invalid layer rows".into());
        }
        let (slot_rows, slots) = rows_ring_shape((host.len() / self.width()) as u64, batch);
        let ring_rows = slot_rows * slots;
        let (used, budget) = self.budget_memory()?;
        if let Some(reason) = layer_rows_refusal(ring_rows, budget.saturating_sub(used), self.slot_margin, self.width()) {
            return Ok(RowsOverlapBegin::Refused(format!("the ring of {ring_rows} rows: {reason}")));
        }
        let mut storage = std::ptr::null_mut();
        // SAFETY: a live device and out-parameter; nothing reads the ring before the rows come up.
        let status = unsafe { ffi::sd_prefill_bank_allocate(self.handle, ring_rows * self.width() as u64 * 4, &mut storage) };
        if !storage.is_null() { self.layer_rows = Some((storage, ring_rows)); }
        if check(status)? == 1 { return Ok(RowsOverlapBegin::Refused("the device refused the ring's allocation".into())); }
        pointer(storage)?;
        // SAFETY: the ring (checked natively) and host rows that the caller keeps alive, and leaves alone while rows are in flight (between the
        // calls that bring them up and the wait for them to go down): the copies are the device's own, ordered by events.
        // (`locked`: page-locked already, by a pass before that left them so: [`HostRows::take`])
        let status = unsafe {
            if locked { ffi::sd_rows_overlap_begin_locked(self.handle, storage, slot_rows, host.as_mut_ptr(), (host.len() / self.width()) as u64) }
            else { ffi::sd_rows_overlap_begin(self.handle, storage, slot_rows, host.as_mut_ptr(), (host.len() / self.width()) as u64) }
        };
        match check(status) {
            Ok(1) => {
                let reason = last_error();
                // SAFETY: the ring just allocated, which nothing has used.
                let released = check(unsafe { ffi::sd_release(self.handle, storage) });
                self.layer_rows = None;
                released?;
                Ok(RowsOverlapBegin::Refused(reason))
            }
            Ok(_) => Ok(RowsOverlapBegin::Begun(RowsOverlap { handle: self.handle, done: false, kept: locked })),
            Err(error) => Err(error),
        }
    }

    /// Chunk `chunk`'s `steps` rows from host row `row` of the overlapped rows, queued up into the ring.
    pub fn rows_overlap_up(&mut self, chunk: u64, row: u64, steps: u64) -> Result<()> {
        if !(1..=self.prefill_capacity).contains(&steps) { return Err("invalid layer prefill hidden rows".into()); }
        // SAFETY: a live device; the ring and the host range were checked natively when the rows began to move.
        check(unsafe { ffi::sd_rows_overlap_up(self.handle, chunk, row, steps) }).map(drop)
    }

    /// [`Backend::prefill_rows_held`] of a chunk brought up by [`Backend::rows_overlap_up`]: the device stream waits for its rows.
    pub fn rows_overlap_load(&mut self, layer: usize, chunk: u64, steps: u64) -> Result<()> {
        if !(1..=self.prefill_capacity).contains(&steps) { return Err("invalid layer prefill hidden rows".into()); }
        // SAFETY: as rows_overlap_up, and a registered decoder layer.
        check(unsafe { ffi::sd_rows_overlap_load(self.handle, layer as u64, chunk, steps) }).map(drop)
    }

    /// [`Backend::prefill_span_held`] of a loaded chunk, its rows then queued out to host row `row`.
    pub fn rows_overlap_span(&mut self, layer: usize, chunk: u64, row: u64, position: u64, steps: u64) -> Result<()> {
        if layer > self.shape.mtp_layer() || !(2..=self.prefill_capacity).contains(&steps) || position > self.shape.context as u64 - steps {
            return Err("invalid Straydog resident prefill span".into());
        }
        // SAFETY: as rows_overlap_up; the span's own checks as sd_prefill_span's.
        check(unsafe { ffi::sd_rows_overlap_span(self.handle, layer as u64, chunk, row, position, steps) }).map(drop)
    }

    /// Wait for every copy of the pass: the host rows are the last layer's, and may be read.
    pub fn rows_overlap_wait(&mut self) -> Result<()> {
        // SAFETY: a live device with rows moving.
        check(unsafe { ffi::sd_rows_overlap_wait(self.handle) }).map(drop)
    }

    /// Rows moved beside the compute so far: (nanoseconds the device stream waited for rows to come up, nanoseconds the host waited for the last
    /// rows to go down). The copies' own times and bytes are [`Backend::prefill_row_transfers`]'.
    pub fn rows_overlap_times(&self) -> Result<[u64; 2]> {
        let mut out = [0u64; 2];
        // SAFETY: a live handle and a place for two values.
        check(unsafe { ffi::sd_rows_overlap_times(self.handle, out.as_mut_ptr()) })?;
        Ok(out)
    }

    /// `ahead`: into the half of the pool the computing layer does not use, pointed at by [`Backend::commit_layer_bank`] at its layer's turn.
    pub fn load_layer_bank(&mut self, layer: usize, ahead: bool) -> Result<()> {
        let (pool, bytes) = self.layer_prefill_pool.ok_or("no layer prefill bank pool")?;
        // SAFETY: owned storage retained until clear_layer_bank/finish_layer_prefill, and a registered decoder layer.
        check(unsafe { ffi::sd_prefill_bank(self.handle, layer as u64, pool, bytes, c_int::from(ahead)) }).map(drop)
    }

    /// A scoped authenticated host copy, gathered into the staging before this returns (the bank's copies land behind it); `ahead` as
    /// [`Backend::load_layer_bank`]'s.
    pub(crate) fn load_layer_bank_from(&mut self, layer: usize, sources: [&[u8]; 3], ahead: bool) -> Result<()> {
        let (pool, bytes) = self.layer_prefill_pool.ok_or("no layer prefill bank pool")?;
        let pointers = sources.map(|source| source.as_ptr());
        let sizes = sources.map(|source| source.len() as u64);
        // SAFETY: all three slices stay alive for this synchronous call, as does the owned pool.
        check(unsafe {
            ffi::sd_prefill_bank_from(self.handle, layer as u64, pool, bytes, pointers.as_ptr(), sizes.as_ptr(), c_int::from(ahead))
        }).map(drop)
    }

    /// `layer`'s turn: a bank loaded ahead for it is pointed at, the layer before's given up behind its compute.
    pub fn commit_layer_bank(&mut self, layer: usize) -> Result<()> {
        // SAFETY: a live device.
        check(unsafe { ffi::sd_prefill_bank_commit(self.handle, layer as u64) }).map(drop)
    }

    /// The layer-order bank loads since the device began: loads, then in ns their time, their waits for the staging's copies, their gathers.
    pub fn bank_load_times(&self) -> Result<[u64; 4]> {
        let mut out = [0u64; 4];
        // SAFETY: a live device, four values written.
        check(unsafe { ffi::sd_prefill_bank_times(self.handle, out.as_mut_ptr()) })?;
        Ok(out)
    }

    /// Whether the half of the pool a bank loaded ahead would take is free now (the layer that used it last has computed).
    pub fn layer_bank_half_free(&self) -> Result<bool> {
        // SAFETY: a live device.
        check(unsafe { ffi::sd_prefill_bank_half_free(self.handle) }).map(|free| free == 1)
    }

    /// Whether no bank loaded ahead is still being gathered on its thread: its copy may then go back to the reader.
    pub fn layer_bank_ahead_ready(&self) -> Result<bool> {
        // SAFETY: a live device.
        check(unsafe { ffi::sd_prefill_bank_ahead_ready(self.handle) }).map(|ready| ready == 1)
    }

    /// Whether the pool holds two of `layer`'s banks, so that one may load ahead while the other's layer computes.
    pub fn layer_bank_halves(&self, layer: usize) -> Result<bool> {
        let Some((_, bytes)) = self.layer_prefill_pool else { return Ok(false) };
        // SAFETY: a live device.
        check(unsafe { ffi::sd_prefill_bank_halves(self.handle, layer as u64, bytes) }).map(|halves| halves == 1)
    }

    /// STRAYDOG_PREFILL_PHASES: print the prompt phases since the last report and begin again (nothing without the variable).
    pub fn phase_report(&self) -> Result<()> {
        // SAFETY: a live handle; the device's work for the prompt has all been queued.
        check(unsafe { ffi::sd_phase_report(self.handle) }).map(drop)
    }

    pub fn clear_layer_bank(&mut self) -> Result<()> {
        // SAFETY: settles pending transfers and removes table references before returning.
        check(unsafe { ffi::sd_prefill_bank_clear(self.handle) }).map(drop)
    }

    /// End the temporary bank's lifetime and restore workspace sizes; leave cache restoration until the head is back.
    pub fn finish_layer_prefill(&mut self) -> Result<()> {
        // (rows still moving, their guard not ended: the copies into and out of the ring are waited for before it goes; none moving, nothing)
        // SAFETY: a live device.
        let ended = check(unsafe { ffi::sd_rows_overlap_end(self.handle) });
        self.clear_layer_bank()?;
        // (the ring and the pool go back even where ending the rows' copies failed, which is said after: clear_layer_bank has waited for the device's
        // work, the last that read them, and kept they left the restore of the slots and the head without the VRAM they give back, "output.weight
        // cannot fit", as a pass that failed on an RTX 5070 Ti ended)
        if let Some((storage, _)) = self.layer_rows.take() {
            // SAFETY: the held rows' allocation; clear_layer_bank waited for the device's work, the last that read them.
            check(unsafe { ffi::sd_release(self.handle, storage) })?;
        }
        if let Some((pool, _)) = self.layer_prefill_pool {
            // SAFETY: clear_layer_bank has removed all references and waited for transfers/readers.
            check(unsafe { ffi::sd_release(self.handle, pool) })?;
            self.layer_prefill_pool = None;
        }
        if let Some(capacity) = self.long_prefill {
            if capacity != self.prefill_capacity {
                self.prefill_buffers(capacity)?;
                if capacity != self.prefill_capacity { return Err("could not restore layer prefill workspace".into()); }
            }
        }
        ended?;
        Ok(())
    }

    #[cfg(all(test, feature = "prefill-observer"))]
    pub(crate) fn test_prefill_capacity(&mut self, rows: u64) -> Result<()> {
        self.prefill_buffers(rows)?;
        if self.prefill_capacity != rows { return Err("validation prefill capacity was refused".into()); }
        Ok(())
    }

    /// The test owns context until it detaches the callback, whose borrowed rows are valid only during the native call.
    #[cfg(all(test, feature = "prefill-observer"))]
    pub(crate) unsafe fn test_prefill_observer(&mut self, observer: ffi::sd_prefill_observer, context: *mut std::ffi::c_void) -> Result<()> {
        // SAFETY: the caller upholds the callback/context lifetime and no-unwind contract.
        check(unsafe { ffi::sd_prefill_observe(self.handle, observer, context) }).map(drop)
    }

    /// Load complete four-stream rows before a layer's PLE and span.
    /// The hidden rows layer order moved to and from the host so far: (nanoseconds up, bytes up, nanoseconds down, bytes down).
    pub fn prefill_row_transfers(&self) -> Result<[u64; 4]> {
        let mut out = [0u64; 4];
        // SAFETY: a live handle and a place for four values.
        check(unsafe { ffi::sd_prefill_row_transfers(self.handle, out.as_mut_ptr()) })?;
        Ok(out)
    }

    pub fn prefill_rows(&mut self, layer: usize, rows: &[f32]) -> Result<()> {
        let steps = rows.len() / self.width();
        if rows.len() % self.width() != 0 || !(1..=self.prefill_capacity as usize).contains(&steps) {
            return Err("invalid layer prefill hidden rows".into());
        }
        // (the rows are the device's own output of the layer before, or embeddings of checked weights: a scan of every value on one CPU
        // thread, for every chunk of every layer, took 29 GB of reads at 15K tokens; the ordinary path keeps the same rows in VRAM unchecked)
        debug_assert!(rows.iter().all(|v| v.is_finite()), "non-finite layer prefill hidden rows");
        // SAFETY: rows have the registered workspace width and capacity, and remain alive through the upload.
        check(unsafe { ffi::sd_prefill_rows(self.handle, layer as u64, rows.as_ptr(), steps as u64) }).map(drop)
    }

    pub fn end_long_prefill(&mut self) -> Result<()> { self.end_long_prefill_with(true) }

    /// [`Backend::end_long_prefill`] with the slot pool back but empty: the request's re-pick fills it while the reply begins
    /// ([`Group::refresh_ahead`]), where the refill here waited for every slot's copy before the first token (3.28 of the 16.0 s an RTX 5070
    /// Ti took to read an 8000-token prompt in layer order, UD-IQ3_XXS at 9 GiB).
    pub fn end_long_prefill_empty(&mut self) -> Result<()> { self.end_long_prefill_with(false) }

    pub(super) fn end_long_prefill_with(&mut self, refill: bool) -> Result<()> {
        let Some(capacity) = self.long_prefill else { return Ok(()) };
        if capacity != self.prefill_capacity {
            self.prefill_buffers(capacity)?;
            if capacity != self.prefill_capacity {
                return Err("Straydog could not restore the prefill workspaces".into());
            }
        }
        // (a pool lent in part takes its size again, the experts it kept where they are; where the device has no room for that, it goes
        // back whole as below)
        if std::mem::take(&mut self.slots_lent) {
            let mut back = 0i32;
            // SAFETY: a live handle and out-parameter, between requests.
            check(unsafe { ffi::sd_expert_slots_lend_back(self.handle, &mut back) })?;
            if back == 1 {
                self.long_prefill = None;
                return if refill { self.rebalance(0) } else { Ok(()) };
            }
        }
        // SAFETY: a live handle, between requests.
        check(unsafe { ffi::sd_expert_slots_release(self.handle) })?;
        if refill {
            self.slots_back()?;
        } else {
            let cache = self.slots_that_fit(self.slot_stage, self.slot_margin, self.slot_size)?;
            self.restore_slots(cache)?;
        }
        self.long_prefill = None;
        Ok(())
    }

    /// The pool at `cache` slots, or none: [`Backend::slots_back`] asks again at the next request's start.
    pub(super) fn restore_slots(&mut self, cache: u64) -> Result<()> {
        // SAFETY: a live handle; the pool has been released.
        let restored = check(unsafe { ffi::sd_expert_slots_restore(self.handle, cache) }).map(drop);
        self.slots_absent = restored.is_err();
        restored
    }

    /// The pool, at what fits, with the experts that use it most.
    pub(super) fn slots_back(&mut self) -> Result<()> {
        self.release_vision_resident()?;
        let cache = self.slots_that_fit(self.slot_stage, self.slot_margin, self.slot_size)?;
        self.restore_slots(cache)?;
        self.rebalance(0)
    }

    /// Before a request: the pool a failed one could not get back, if it is to be had now.
    pub fn ensure_slots(&mut self) -> Result<()> {
        if self.slots_absent { self.slots_back() } else { Ok(()) }
    }

    /// The batches' workspaces at `capacity` rows; if the device refuses them, as they were.
    pub(super) fn prefill_buffers(&mut self, capacity: u64) -> Result<()> {
        let (moe_rows, decoder_bytes) = (prefill_moe_floats(capacity, self.grouped()), decoder_workspace_bytes(capacity));
        let (mut moe, mut decoder) = (std::ptr::null_mut(), std::ptr::null_mut());
        // SAFETY: a live handle and out-parameters; every plan follows on the native side.
        let refused = check(unsafe { ffi::sd_prefill_buffers(self.handle, capacity, moe_rows * 4, decoder_bytes, &mut moe, &mut decoder) })? == 1;
        let capacity = if refused { self.prefill_capacity } else { capacity };
        let (moe_rows, decoder_bytes) = (prefill_moe_floats(capacity, self.grouped()), decoder_workspace_bytes(capacity));
        for (key, pointer, rows) in [("@moe:workspace", moe, moe_rows), ("@scratch:decoder", decoder, decoder_bytes / 4)] {
            let entry = self.states.get_mut(key).ok_or("no such Straydog state")?;
            (entry.pointer, entry.rows) = (pointer, rows);
            if let Some(cached) = self.cache.get_mut(key) {
                (cached.pointer, cached.rows) = (pointer, rows);
            }
        }
        self.prefill_capacity = capacity;
        Ok(())
    }

    /// Take the host states [`Backend::reserve_model_state`] started, then register the K/V stage.
    pub fn finish_model_state(&mut self) -> Result<()> {
        if self.pending_host.is_empty() {
            return Ok(());
        }
        for (key, rows, cols) in std::mem::take(&mut self.pending_host) {
            self.state(&key, rows, cols, true)?;
        }
        self.register_kv_stage()
    }

    /// Grow the K/V stage into the VRAM the placement left beside its slack (see [`Backend::can_pin`]), up to every host
    /// state's `context` positions: decode attention reads the positions past a layer's mirror over the bus (at 60K some
    /// 4 to 8 ms a four-row pass where the sixteenth of the budget mirrors 37K to 43K of them).
    pub fn grow_kv_stage(&mut self, context: u64) -> Result<()> {
        self.release_vision_resident()?;
        let Some(stage) = self.states.get("@kv:stage").copied() else { return Ok(()) };
        // (in the stage's rows of 1024 floats: a position takes a row of kv_row_floats() a plane, four planes for a whole layer, a part's two)
        let needed: u64 = self.states.keys().filter(|key| key.starts_with("@qsa:"))
            .map(|key| (self.kv_planes(key) * context * kv_row_floats()).div_ceil(1024)).sum();
        let (used, budget) = self.budget_memory()?;
        let free = budget.saturating_sub(used + Self::slack(budget) + ALLOCATION_TAIL);
        let rows = (stage.rows / 4 + free / 4096).min(needed);
        if rows < stage.rows / 4 + 256 {
            return Ok(());
        }
        self.states.shift_remove("@kv:stage");
        self.cache.remove("@kv:stage");
        // SAFETY: the stage allocation of this device; it is registered anew below before any work reads it.
        check(unsafe { ffi::sd_release(self.handle, stage.pointer) })?;
        self.state("@kv:stage", rows * 4, 256, false)?;
        self.register_kv_stage()
    }

    /// VRAM a placement leaves free for what it allocates later.
    pub fn slack(budget: u64) -> u64 {
        (128u64 << 20).max(budget * 3 / 100)
    }

    /// The VRAM stage mirrors every registered host state's prefix (see sd_kv_stage).
    pub(super) fn register_kv_stage(&mut self) -> Result<()> {
        if let Some(stage) = self.states.get("@kv:stage").copied() {
            // SAFETY: the staging allocation made on this device.
            check(unsafe { ffi::sd_kv_stage(self.handle, stage.pointer, stage.rows / 4) })?;
        }
        Ok(())
    }

    /// VRAM a placement would still allocate: its state, then the fully resident decoder workspace.
    pub fn planned_state_bytes(&self, context: u64, layers: &[usize], prefill: u64, host_attention: bool)
                               -> Result<u64> {
        let states: u64 = self
            .state_plan(context, layers, prefill, host_attention)?
            .iter()
            .filter(|(key, _, _, host)| !host && !self.states.contains_key(key))
            .map(|(_, rows, cols, _)| rows * cols * 4 + ALLOCATION_TAIL)
            .sum();
        Ok(states + decoder_workspace_bytes(context.min(prefill)) + ALLOCATION_TAIL)
    }

    /// Whether these weights fit with what is still to be allocated (`reserved`; by default
    /// the decoder workspace), leaving max(512 MiB, 3%) for what the runtime allocates
    /// outside the budget (driver, BLAS, graphs: ~0.9 GiB on an R9700).
    pub fn can_pin(&self, required: u64, reserved: Option<u64>) -> Result<bool> {
        Ok(self.pin_lack(required, reserved)? == 0)
    }

    /// The VRAM [`can_pin`](Self::can_pin) finds missing for `required` (zero: it fits; u64::MAX: this device takes no
    /// resident layers).
    pub fn pin_lack(&self, required: u64, reserved: Option<u64>) -> Result<u64> {
        if self.batch_capacity != 256 {
            return Ok(u64::MAX);
        }
        let (used, budget) = self.budget_memory()?;
        let reserved = reserved.unwrap_or(if self.states.contains_key("@scratch:decoder") {
            0
        } else {
            decoder_workspace_bytes(self.prefill_capacity)
        });
        let slack = Self::slack(budget);
        let lack = i128::from(required) + i128::from(reserved) - (i128::from(budget) - i128::from(used) - i128::from(slack));
        Ok(lack.max(0) as u64)
    }
}
