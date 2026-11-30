//! Page-locked host buffers, overlapped layer-row transfer handles, and DMA helpers.

use std::ffi::c_void;
use straydog_gpu::ffi;
use super::*;

/// A host range page-locked for DMA while this lives; the range must outlive it.
pub struct PageLock(pub(super) *mut c_void);

// Page locks are process-wide: any thread may release one.
unsafe impl Send for PageLock {}

impl PageLock {
    /// Page-lock `range`, memory the process owns (a loader's slot), as writable memory: for copies only, so neither read-only
    /// registration nor a device mapping is asked for. A device that cannot register memory read-only (CUDA's
    /// cudaDevAttrHostRegisterReadOnlySupported 0: an RTX 3090) refused the slot when they were, and the start failed; and which device's
    /// support decided depended on which was current.
    pub fn new(range: &[u8]) -> Result<PageLock> {
        let start = range.as_ptr().cast_mut().cast();
        // SAFETY: a live range, unregistered (when this drops) before its owner frees it.
        check(unsafe { ffi::sd_host_pin(start, range.len() as u64) })?;
        Ok(PageLock(start))
    }
}

impl Drop for PageLock {
    fn drop(&mut self) {
        // SAFETY: registered in `new`.
        unsafe { ffi::sd_host_unregister(self.0) };
    }
}

/// A layer-order pass's hidden rows page-locked on the host and moving to and from VRAM beside the compute ([`Backend::overlap_layer_rows`])
/// while this lives. It ends however the pass does: [`RowsOverlap::finish`] on the way out, else its drop, which waits for the copies in
/// flight and lets the host rows' pages go. The rows must outlive it.
pub struct RowsOverlap {
    pub(super) handle: *mut c_void,
    pub(super) done: bool,
    /// The host rows came locked (a pass before kept them so): an end in an error leaves them locked, for whoever holds their lock.
    pub(super) kept: bool,
}

impl RowsOverlap {
    /// Wait for every copy and leave the host rows page-locked: the lock to let go of beside what follows ([`HostRows`]), None where no rows were
    /// moving; and whether the copies went well.
    pub fn finish_locked(mut self) -> Result<Option<RowsLock>> {
        self.done = true;
        let mut host = std::ptr::null_mut();
        // SAFETY: the live device this was made for, between its calls; ends what `overlap_layer_rows` began, the rows' pages left locked.
        let status = unsafe { ffi::sd_rows_overlap_end_kept(self.handle, &mut host) };
        // (the lock is held before the status is: where a copy failed the rows are still given, and the lock's end lets go of them)
        let lock = (!host.is_null()).then_some(RowsLock { host });
        check(status)?;
        Ok(lock)
    }

    /// Wait for every copy and unlock the host rows, and say whether that went well.
    pub fn finish(mut self) -> Result<()> {
        self.done = true;
        // SAFETY: the live device this was made for, between its calls; ends what `overlap_layer_rows` began.
        check(unsafe { ffi::sd_rows_overlap_end(self.handle) }).map(drop)
    }
}

impl Drop for RowsOverlap {
    fn drop(&mut self) {
        if !self.done {
            // SAFETY: as `finish`; a failure has nowhere to go from here, and the pass is ending in an error already. Rows that came locked
            // stay locked: their lock is held apart from this (RowsLock).
            if self.kept {
                let mut host = std::ptr::null_mut();
                unsafe { ffi::sd_rows_overlap_end_kept(self.handle, &mut host) };
            } else {
                unsafe { ffi::sd_rows_overlap_end(self.handle) };
            }
        }
    }
}

/// Host rows a pass left page-locked ([`RowsOverlap::finish_locked`]), let go of when this goes.
pub struct RowsLock {
    host: *mut c_void,
}

// SAFETY: an address; letting go of its lock asks no device's state and may be done from any thread (sd_host_unlock).
unsafe impl Send for RowsLock {}

impl Drop for RowsLock {
    fn drop(&mut self) {
        // SAFETY: rows the pass page-locked and left so, which are still allocated: [`HostRows`] lets go of them before it frees them.
        if let Err(error) = check(unsafe { ffi::sd_host_unlock(self.host) }) {
            eprintln!("WARN Straydog could not let go of a pass's page-locked rows: {error}");
        }
    }
}

/// A pass's host rows and the lock left on them ([`RowsLock`]), let go of and then freed when this goes: dropped on a thread of its own, both
/// leave the first token's way (on an RTX 5070 Ti PC under Windows, 99K rows (4.06 GB) took 211 ms to let go of and 192 ms to free, 32K 57
/// and 46).
pub struct HostRows {
    pub(super) lock: Option<RowsLock>,
    pub(super) rows: Option<PageAlignedFloats>,
}

impl HostRows {
    pub fn new(rows: PageAlignedFloats, lock: Option<RowsLock>) -> HostRows {
        HostRows { lock, rows: Some(rows) }
    }

    /// The bytes of the rows' allocation.
    pub fn bytes(&self) -> u64 {
        self.rows.as_ref().map_or(0, |rows| (rows.room() * 4) as u64)
    }

    /// The rows and their lock for a pass of `floats` that takes them again where they hold that many (the lock kept: the pass need not
    /// page-lock them); else these rows back, to let go of as they would be.
    pub fn take(mut self, floats: usize) -> std::result::Result<(PageAlignedFloats, Option<RowsLock>), HostRows> {
        match self.rows.take() {
            Some(mut rows) if rows.room() >= floats => {
                rows.set_len(floats);
                Ok((rows, self.lock.take()))
            }
            rows => {
                self.rows = rows;
                Err(self)
            }
        }
    }
}

impl RowsLock {
    /// Whether `other` is this lock (the same rows): a pass over rows it took locked gets their lock back at its end.
    pub fn same(&self, other: &RowsLock) -> bool {
        self.host == other.host
    }
}

impl Drop for HostRows {
    fn drop(&mut self) {
        // (the lock first: freed while page-locked, the rows' pages would stay locked under memory given back)
        drop(self.lock.take());
        drop(self.rows.take());
    }
}

/// What [`Backend::overlap_layer_rows`] made of its asking.
pub enum RowsOverlapBegin {
    Begun(RowsOverlap),
    /// Not taken, and why (the pass then moves its rows to and from the host one chunk at a time, waiting for each copy).
    Refused(String),
}

/// One thread's copies into one device's allocations (see `sd_fill`).
pub struct Filler<'a> {
    pub(super) handle: *mut c_void,
    pub(super) device: std::marker::PhantomData<&'a Backend>,
}

// Each filler is used by one thread at a time; fills of distinct fillers may run at once.
unsafe impl Send for Filler<'_> {}

impl Filler<'_> {
    /// Copy page-locked host bytes, those at `offset` of a pending upload's source, where they go; returns once they landed.
    pub fn fill(&self, upload: &Pending, offset: u64, host: &[u8]) -> Result<()> {
        let one = |to: u64, bytes: &[u8]| {
            // SAFETY: a live filler; the library checks the range against the allocation.
            check(unsafe { ffi::sd_fill(self.handle, upload.pointer, to, bytes.as_ptr().cast(), bytes.len() as u64) }).map(drop)
        };
        let Some(columns) = upload.columns else { return one(upload.offset + offset, host) };
        // The run of each source row in [offset, end): rows cut by the range's ends one by one, the rows between at once.
        let (end, Columns { pitch, first, width, to_pitch }) = (offset + host.len() as u64, columns);
        let run = |row: u64| (row * pitch + first, row * pitch + first + width);
        let target = |row: u64, from: u64| upload.offset + row * to_pitch + (from - run(row).0);
        let (mut row, last) = (offset / pitch, (end - 1) / pitch);
        let part = |row: u64| -> Result<()> {
            let (low, high) = run(row);
            let (low, high) = (low.max(offset), high.min(end));
            if low < high { one(target(row, low), &host[(low - offset) as usize..(high - offset) as usize]) } else { Ok(()) }
        };
        if run(row).0 < offset {
            part(row)?;
            row += 1;
        }
        let full = (row..=last).take_while(|&row| run(row).1 <= end).count() as u64;
        if full > 0 {
            let from = run(row).0;
            // SAFETY: as sd_fill; `full` rows of the run lie within `host`.
            check(unsafe {
                ffi::sd_fill_rows(self.handle, upload.pointer, target(row, from), to_pitch, host[(from - offset) as usize..].as_ptr().cast(),
                                  pitch, width, full)
            })?;
            row += full;
        }
        if row <= last {
            part(row)?;
        }
        Ok(())
    }
}

impl Drop for Filler<'_> {
    fn drop(&mut self) {
        // SAFETY: created by sd_filler_create, destroyed once.
        unsafe { ffi::sd_filler_destroy(self.handle) }
    }
}

/// Page-lock a mapped range for direct DMA, from any thread (the library's lock on its registrations is process-wide; `ordinal` is the device
/// whose context the calling thread uses, so that none is opened on another); the runtime's reason if it refused. Reading the range from the drive
/// is part of it. The range stays locked until [`unlock_host_range`], or until the device that [`Backend::adopt_host`]s it drops.
pub fn lock_host_range(ordinal: usize, range: &[u8]) -> Result<()> {
    // SAFETY: a mapped range that outlives the registration (unregistered before unmapping).
    check(unsafe { ffi::sd_host_register_on(ordinal as c_int, range.as_ptr().cast_mut().cast(), range.len() as u64) }).map(drop)
}

/// Whether a CUDA device gathers a wide batch's next layer ahead into a page-locked mirror, as gpu/core.hpp's Device::Pregather decides it:
/// on Windows unless STRAYDOG_PREGATHER=0, elsewhere only with STRAYDOG_PREGATHER=1; never on HIP.
pub fn gather_ahead_on() -> bool {
    gather_ahead_named(std::env::var("STRAYDOG_PREGATHER").ok().as_deref(), cfg!(windows), cfg!(feature = "cuda"))
}

pub(super) fn gather_ahead_named(value: Option<&str>, windows: bool, cuda: bool) -> bool {
    cuda && if windows { !value.is_some_and(|value| value.starts_with('0')) } else { value.is_some_and(|value| value.starts_with('1')) }
}

/// The GPU `ordinal`'s system memory group as Windows gives it to this process (DXGI NON_LOCAL): the page-locked bytes the process holds of
/// it, its budget and what may be reserved ([`crate::banks::visible_lock_cap`]). None where there is no such figure (another system, HIP).
pub fn host_visible(ordinal: usize) -> Option<(u64, u64, u64)> {
    #[cfg(feature = "cuda")]
    {
        straydog_gpu::host_visible(ordinal).ok().flatten()
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = ordinal;
        None
    }
}

/// Whether the GPU `ordinal` registers host memory read-only, as the model's file mapping must be to page-lock it in place: None where the runtime cannot
/// say (HIP has no such attribute, and a query that failed), which is taken as it being able to.
pub fn host_registers_read_only(ordinal: usize) -> Option<bool> {
    #[cfg(feature = "cuda")]
    {
        straydog_gpu::host_register_read_only_supported(ordinal).ok()
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = ordinal;
        None
    }
}

/// `bytes` of page-locked host memory that every device sees (portable) and can read in place (mapped), allocated under the context of device `ordinal`
/// from any thread; the runtime's reason if it refused. For the copies of the expert banks ([`crate::banks::PinnedMemory`]).
pub fn host_alloc(ordinal: usize, bytes: u64) -> Result<*mut u8> {
    let mut pointer: *mut c_void = std::ptr::null_mut();
    // SAFETY: an out-parameter.
    check(unsafe { ffi::sd_host_alloc_on(ordinal as c_int, bytes, &mut pointer) })?;
    Ok(pointer.cast())
}

/// Give back memory [`host_alloc`] returned.
///
/// # Safety
/// `pointer` came from [`host_alloc`] of this `ordinal`, once, and nothing reads it any more.
pub unsafe fn host_free(ordinal: usize, pointer: *mut u8) {
    // SAFETY: the caller's.
    if let Err(error) = check(unsafe { ffi::sd_host_free(ordinal as c_int, pointer.cast()) }) {
        eprintln!("WARN Straydog host banks: a page-locked copy could not be freed ({error})");
    }
}

/// The end of the error of a copy of a conversation's state into host memory that the system had none for (see [`Backend::save_positions`]): the devices
/// are sound, the request goes on without the copy or fails, and the engine stays.
pub const HOST_NO_MEMORY: &str = "not enough host memory to keep a copy of the conversation";

/// Tests only: the next `count` copies of a conversation's state into host memory of a MiB or more find none ([`HOST_NO_MEMORY`]); 0 ends it.
pub(super) static REFUSE_COPIES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

#[doc(hidden)]
pub fn refuse_host_copies(count: u64) {
    REFUSE_COPIES.store(count, std::sync::atomic::Ordering::SeqCst);
}

/// Whether a copy of `bytes` is one of those [`refuse_host_copies`] refuses (and if so, it is counted).
pub(super) fn copy_refused(bytes: u64) -> bool {
    use std::sync::atomic::Ordering;
    let mut left = REFUSE_COPIES.load(Ordering::SeqCst);
    while bytes >= 1 << 20 && left > 0 {
        match REFUSE_COPIES.compare_exchange(left, left - 1, Ordering::SeqCst, Ordering::SeqCst) {
            Ok(_) => return true,
            Err(now) => left = now,
        }
    }
    false
}

/// `count` zeroed floats, or None where the system has no memory for them (`vec![0f32; count]` ends the process there).
pub fn zeroed_floats(count: usize) -> Option<Vec<f32>> {
    if count == 0 {
        return Some(Vec::new());
    }
    let layout = std::alloc::Layout::array::<f32>(count).ok()?;
    // SAFETY: a layout of a nonzero size; a null return is the system's refusal. All-zero bytes are 0.0, and the vector is made of this very allocation
    // with the layout it was allocated with (the global allocator's, which frees it).
    unsafe {
        let pointer = std::alloc::alloc_zeroed(layout).cast::<f32>();
        (!pointer.is_null()).then(|| Vec::from_raw_parts(pointer, count, count))
    }
}

/// Zeroed floats whose first is on a page boundary, with room for the whole pages of their bytes: what a range page-locked for a pass
/// (`RowsOverlap`) is, so that the pages locked are the floats' own and no neighbour's.
pub struct PageAlignedFloats {
    backing: Vec<f32>,
    offset: usize,
    len: usize,
}

/// The bytes of a page, which the page-locked rows begin on.
pub(super) const PAGE_BYTES: usize = 4096;

impl PageAlignedFloats {
    /// `count` zeroed floats; None where the system refuses the memory.
    pub fn zeroed(count: usize) -> Option<PageAlignedFloats> {
        let slack = PAGE_BYTES / 4;
        let backing = zeroed_floats(count.checked_add(slack)?)?;
        let offset = (backing.as_ptr() as usize).wrapping_neg() % PAGE_BYTES / 4;
        Some(PageAlignedFloats { backing, offset, len: count })
    }
}

impl PageAlignedFloats {
    /// The floats the allocation holds from the page-aligned start.
    pub(super) fn room(&self) -> usize {
        self.backing.len() - self.offset
    }

    /// Use the first `floats` of the allocation (at most [`Self::room`]); what was there stays.
    pub(super) fn set_len(&mut self, floats: usize) {
        self.len = floats.min(self.room());
    }
}

impl std::ops::Deref for PageAlignedFloats {
    type Target = [f32];
    fn deref(&self) -> &[f32] {
        &self.backing[self.offset..self.offset + self.len]
    }
}

impl std::ops::DerefMut for PageAlignedFloats {
    fn deref_mut(&mut self) -> &mut [f32] {
        &mut self.backing[self.offset..self.offset + self.len]
    }
}

/// Tests only: the next `count` page-locked host allocations a request makes (a K/V growth's, the MTP rows' staging, a read's buffer) are refused as a
/// machine short of memory refuses them; 0 ends it.
#[doc(hidden)]
pub fn refuse_host_allocations(count: u64) {
    // SAFETY: a plain value.
    unsafe { ffi::sd_test_refuse_host(count) };
}

/// Tests only: the `count`-th streamed chunk of a prompt batch's layers from now fails (after its GEMMs are queued, its experts' table entries pointing at
/// its buffer), once, with an error the request returns; 0 ends it. The count that was left of the one before (0: it fired).
#[doc(hidden)]
pub fn fail_streamed_chunk(count: u64) -> u64 {
    // SAFETY: a plain value.
    unsafe { ffi::sd_test_fail_streamed(count) as u64 }
}

/// Give up a lock of [`lock_host_range`] that no device has adopted.
pub fn unlock_host_range(range: &[u8]) {
    // SAFETY: a range registered by `lock_host_range`.
    unsafe { ffi::sd_host_unregister(range.as_ptr().cast_mut().cast()) };
}
