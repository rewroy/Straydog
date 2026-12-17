//! Direct-IO verified expert reader pool, file layout, background host arena pinner, and host budget planner.

use std::collections::{HashMap, VecDeque};
use std::fs::File;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{channel, Receiver, Sender};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use crate::gpu::Result;
use crate::storage::{self, ALIGN};
use crate::transfer;
use super::{MAX_RESERVE, PASS_FREE};

/// One drive read: an expert's ~40 pieces go to as many readers at once, so one miss reads at
/// near the drive's rate (1 MiB pieces waited ~10% longer for a token's misses).
pub(super) const CHUNK: u64 = 256 << 10;
/// Large-row prefill and explicit bulk warm-up; decode/verify keep `CHUNK`.
pub(super) const BULK_CHUNK: u64 = 1 << 20;
/// Host tier memory is allocated and page-locked in arenas of this size, by a thread of its own
/// from the start (page-locking costs ~0.4 s per GiB: never in a pass's way).
pub(super) const ARENA: usize = 1 << 30;

thread_local! {
    /// [`ARENA`], or what [`set_arena_limit`] set for the stores this thread makes.
    static ARENA_LIMIT: std::cell::Cell<usize> = const { std::cell::Cell::new(ARENA) };
}

/// The stores this thread makes from here split their host tier into arenas of at most `bytes` (ARENA otherwise): a test's tier of a few
/// small experts then has several arenas to give back ([`DeviceExperts::give_back`]).
#[doc(hidden)]
pub fn set_arena_limit(bytes: usize) {
    ARENA_LIMIT.with(|limit| limit.set(bytes.max(1)));
}

/// A tensor of a layer's experts: expert `e`'s bytes are `bytes` bytes at `base + e * stride` of
/// file `file` (its whole matrix, `bytes == stride`, or a device's rows of it).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Role {
    pub file: usize,
    pub base: u64,
    pub stride: u64,
    pub bytes: u64,
}

/// Of each `row_bytes` row of a role's matrix, the `take` bytes at `skip` (whole blocks of columns):
/// a device's columns of a matrix split by them (the down matrix of experts split by their ffn
/// rows). The role reads its whole matrix; a VRAM slot holds these bytes, row after row.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Columns {
    pub row_bytes: u64,
    pub skip: u64,
    pub take: u64,
}

/// Checks a drive read of `file` at `offset` (whole aligned blocks) before its first use.
pub type Verifier = Arc<dyn Fn(usize, u64, &[u8]) -> std::result::Result<(), String> + Send + Sync>;

/// The model files and where each layer's experts lie in them.
pub struct Layout {
    /// Per file: a handle, and whether it reads around the page cache (aligned reads only).
    pub(super) files: Vec<(Arc<File>, bool)>,
    /// Per layer: its roles (gate, up, down...), None for a layer without routed experts.
    pub(super) layers: Vec<Option<Vec<Role>>>,
    /// The roles (layer, role) whose slots keep some columns ([`keep_columns`](Self::keep_columns)).
    pub(super) columns: HashMap<(usize, usize), Columns>,
    pub(super) verifier: Option<Verifier>,
    /// The experts of a layer (ID space), when known ([`with_experts`](Self::with_experts)).
    pub(super) experts: usize,
    /// Active experts per layer for capacity planning when a subset is retained
    /// ([`with_active_experts`](Self::with_active_experts)); 0 falls back to `experts`.
    pub(super) active_experts: usize,
}

impl Layout {
    /// `files` are opened model files; direct handles are made where the platform has them.
    pub fn new(files: &[File], layers: Vec<Option<Vec<Role>>>, verifier: Option<Verifier>) -> Result<Layout> {
        let files = files.iter().map(|file| match storage::direct(file) {
            Some(direct) => Ok((Arc::new(direct), true)),
            None => storage::reader(file).map(|reader| (Arc::new(reader), false)).map_err(|exc| exc.to_string()),
        }).collect::<Result<Vec<_>>>()?;
        for role in layers.iter().flatten().flatten() {
            if role.file >= files.len() {
                return Err("an expert role names a file that is not given".into());
            }
            if role.bytes == 0 || role.bytes > role.stride {
                return Err("an expert role's bytes exceed its stride".into());
            }
        }
        Ok(Layout { files, layers, columns: HashMap::new(), verifier, experts: 0, active_experts: 0 })
    }

    /// Each layer has `experts` experts in its ID space (see the host tier's shares: DeviceExperts::new).
    pub fn with_experts(mut self, experts: usize) -> Layout {
        self.experts = experts;
        self
    }

    /// Capacity-planning count of active experts per layer (leaving the ID space `experts` unchanged).
    pub fn with_active_experts(mut self, active: usize) -> Layout {
        self.active_experts = active;
        self
    }

    pub(super) fn capacity_experts(&self) -> usize {
        if self.active_experts > 0 { self.active_experts } else { self.experts }
    }

    /// VRAM slots keep only `columns` of `layer`'s role `role` (a resident store's: see [`Columns`]).
    pub fn keep_columns(&mut self, layer: usize, role: usize, columns: Columns) -> Result<()> {
        let found = self.roles(layer)?.get(role).copied().ok_or("no such expert role")?;
        if columns.take == 0 || columns.skip + columns.take > columns.row_bytes || found.bytes % columns.row_bytes != 0 {
            return Err("an expert role's kept columns lie outside its rows".into());
        }
        self.columns.insert((layer, role), columns);
        Ok(())
    }

    /// Role `role` of `layer`'s bytes in a VRAM slot, of `bytes` read.
    pub(super) fn kept(&self, layer: usize, role: usize, bytes: u64) -> u64 {
        self.columns.get(&(layer, role)).map_or(bytes, |columns| bytes / columns.row_bytes * columns.take)
    }

    pub(super) fn roles(&self, layer: usize) -> Result<&[Role]> {
        self.layers.get(layer).and_then(|roles| roles.as_deref()).ok_or_else(|| format!("layer {layer} has no routed experts"))
    }

    /// An expert's bytes in a VRAM slot: its roles one after another.
    pub fn slot_bytes(&self) -> u64 {
        self.layers.iter().enumerate()
            .filter_map(|(layer, roles)| roles.as_ref().map(|roles| roles.iter().enumerate().map(|(index, role)| self.kept(layer, index, role.bytes)).sum()))
            .max().unwrap_or(0)
    }

    /// Where each role's bytes lie in a host slot filled by drive reads.
    pub(super) fn read_plan(&self, layer: usize, expert: usize) -> Result<Vec<Span>> {
        let mut at = 0u64;
        self.roles(layer)?.iter().enumerate().map(|(index, role)| {
            let start = role.base + expert as u64 * role.stride;
            let offset = start & !(ALIGN as u64 - 1);
            let len = (start + role.bytes - offset).next_multiple_of(ALIGN as u64);
            let span = Span { file: role.file, offset, len, at, data: at + (start - offset), bytes: role.bytes,
                              columns: self.columns.get(&(layer, index)).copied() };
            at += len;
            Ok(span)
        }).collect()
    }
}

/// A role's aligned read: `len` bytes from `offset` of file `file` to `at` in a host slot, where
/// the role's `bytes` start at `data` (of which a VRAM slot keeps `columns`, when given).
pub(super) struct Span {
    pub(super) file: usize,
    pub(super) offset: u64,
    pub(super) len: u64,
    pub(super) at: u64,
    pub(super) data: u64,
    pub(super) bytes: u64,
    pub(super) columns: Option<Columns>,
}

impl Span {
    /// Move the kept columns of the role's rows, read to `data` of the host slot at `base`, to the
    /// start of their rows' place there, row after row; their bytes.
    ///
    /// # Safety
    /// The host slot at `base` holds the span as read, and nothing else uses it meanwhile.
    pub(super) unsafe fn keep_columns(&self, base: *mut u8) -> u64 {
        let Some(columns) = self.columns else { return self.bytes };
        let rows = self.bytes / columns.row_bytes;
        for row in 0..rows {
            // SAFETY: both ranges lie inside the span (each row's kept bytes move to before their
            // source, after the rows already moved); `copy` allows them to overlap.
            unsafe {
                let data = base.add(self.data as usize);
                std::ptr::copy(data.add((row * columns.row_bytes + columns.skip) as usize), data.add((row * columns.take) as usize),
                               columns.take as usize);
            }
        }
        rows * columns.take
    }
}

/// A pointer a reader thread writes through; the host tier keeps the slot untouched meanwhile.
pub(super) struct HostPointer(pub(super) *mut u8);
// SAFETY: the pointee is a host slot reserved for this read until its completion is received.
unsafe impl Send for HostPointer {}

pub(super) struct ReadJob {
    pub(super) file: Arc<File>,
    pub(super) offset: u64,
    pub(super) len: u64,
    pub(super) target: HostPointer,
    pub(super) verifier: Option<(Verifier, usize)>,
    pub(super) done: Sender<(usize, Chunk, Landed)>,
    pub(super) slot: usize,
    pub(super) chunk: Chunk,
    /// Decode/verify demand only: bulk prefill demand can also be urgent.
    pub(super) latency: bool,
    /// Set when the read's expert is no longer wanted (a prefetch the pass did not need): a
    /// chunk not yet started is skipped.
    pub(super) cancelled: Arc<AtomicBool>,
}

/// A chunk's role bytes, for a fill that uploads each chunk as it lands (see
/// [`DeviceExperts::read`]): `bytes` bytes at `host` in the host slot go to `vram` in the VRAM
/// slot; `head` for a chunk of the first two roles (gate and up).
#[derive(Debug, Clone, Copy)]
pub(super) struct Chunk {
    pub(super) host: u64,
    pub(super) vram: u64,
    pub(super) bytes: u64,
    pub(super) head: bool,
}

/// How a chunk's read ended.
pub(super) enum Landed {
    Read,
    Skipped,
    Failed(String),
}

pub(super) struct ReadQueue {
    pub(super) jobs: VecDeque<ReadJob>,
    pub(super) heads: VecDeque<ReadJob>,
    pub(super) tails: VecDeque<ReadJob>,
    pub(super) latency_heads: VecDeque<ReadJob>,
    pub(super) latency_tails: VecDeque<ReadJob>,
    pub(super) latency_streak: usize,
    pub(super) stopped: bool,
    /// Only limited bulk reads; latency demands never increment or decrement this.
    pub(super) reading: usize,
    pub(super) limit: usize,
    pub(super) head_priority: bool,
    pub(super) consecutive_heads: usize,
}

impl ReadQueue {
    pub(super) fn pop_latency(&mut self) -> Option<ReadJob> {
        if !self.latency_heads.is_empty() && (self.latency_tails.is_empty() || self.latency_streak < self.limit) {
            self.latency_streak += 1;
            return self.latency_heads.pop_front();
        }
        if let Some(job) = self.latency_tails.pop_front() {
            self.latency_streak = 0;
            return Some(job);
        }
        self.latency_streak = 0;
        None
    }

    pub(super) fn pop(&mut self) -> Option<ReadJob> {
        // Bound head priority too: a sustained head stream must still finish earlier downs.
        if !self.heads.is_empty() && (self.tails.is_empty() || self.consecutive_heads < self.limit) {
            self.consecutive_heads += 1;
            return self.heads.pop_front();
        }
        if let Some(job) = self.tails.pop_front() {
            self.consecutive_heads = 0;
            return Some(job);
        }
        self.consecutive_heads = 0;
        self.jobs.pop_front()
    }
}

pub(super) type Queue = Arc<(Mutex<ReadQueue>, Condvar)>;

/// A bulk data-read permit. Exempt demand has None; error, cancellation and panic return Some.
pub(super) struct ReadPermit(pub(super) Queue);
impl Drop for ReadPermit {
    fn drop(&mut self) {
        let mut state = self.0.0.lock().unwrap();
        state.reading -= 1;
        drop(state);
        self.0.1.notify_one();
    }
}

/// Disjoint borrowed destinations: every block must verify before this call returns them.
pub(crate) struct VerifiedRead<'a> {
    pub file: Arc<File>,
    pub file_index: usize,
    pub offset: u64,
    pub target: &'a mut [u8],
    pub verifier: Verifier,
}

/// Threads reading expert chunks, with optional data-I/O admission separate from hashing.
pub struct Reader {
    pub(super) queue: Queue,
    pub(super) workers: Vec<std::thread::JoinHandle<()>>,
}

impl Reader {
    pub fn new(threads: usize) -> Reader {
        Self::bounded(threads, threads.max(1), false)
    }

    /// One process-wide DS pool: thirty-two workers share sixteen bulk data-read admissions,
    /// returned before verification. Decode/verify demand has priority and bypasses that bound;
    /// bulk prefill demand remains bounded even though it also has urgent queue priority.
    pub fn shared() -> Arc<Reader> {
        static SHARED: OnceLock<Arc<Reader>> = OnceLock::new();
        SHARED.get_or_init(|| Arc::new(Self::bounded(32, 16, true))).clone()
    }

    pub(super) fn bounded(threads: usize, limit: usize, head_priority: bool) -> Reader {
        let queue: Queue = Arc::new((Mutex::new(ReadQueue {
            jobs: VecDeque::new(), heads: VecDeque::new(), tails: VecDeque::new(),
            latency_heads: VecDeque::new(), latency_tails: VecDeque::new(), latency_streak: 0, stopped: false,
            reading: 0, limit: limit.max(1).min(threads.max(1)), head_priority, consecutive_heads: 0,
        }), Condvar::new()));
        let workers = (0..threads.max(1)).map(|_| {
            let queue = queue.clone();
            std::thread::spawn(move || loop {
                let (job, permit) = {
                    let mut state = queue.0.lock().unwrap();
                    loop {
                        if let Some(job) = state.pop_latency() {
                            break (job, None);
                        }
                        if state.reading < state.limit {
                            if let Some(job) = state.pop() {
                                state.reading += 1;
                                break (job, Some(ReadPermit(queue.clone())));
                            }
                        }
                        if state.stopped && state.jobs.is_empty() && state.heads.is_empty() && state.tails.is_empty()
                            && state.latency_heads.is_empty() && state.latency_tails.is_empty() { return; }
                        state = queue.1.wait(state).unwrap();
                    }
                };
                // A verifier panic fails just this read; the permit is already returned.
                let landed = if job.cancelled.load(Ordering::Relaxed) {
                    drop(permit);
                    Landed::Skipped
                } else {
                    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| run_read(&job, permit))) {
                        Ok(result) => result.map_or_else(Landed::Failed, |()| Landed::Read),
                        Err(_) => Landed::Failed(format!("the read at {} panicked", job.offset)),
                    }
                };
                let _ = job.done.send((job.slot, job.chunk, landed));
            })
        }).collect();
        Reader { queue, workers }
    }

    /// Large cached reads for a temporary layer copy. Return only after every job has
    /// stopped writing, including failure: the destinations are borrowed for this call.
    pub(crate) fn read_verified(&self, ranges: &mut [VerifiedRead<'_>]) -> Result<()> {
        // (in pieces of 32 MiB: of a file that is mapped, as the model's shards are, reads around the page cache go nearly one at a time, and
        // larger pieces keep the drive busy. A 2,076-token layer-order pass on an RTX 5070 Ti PC that could lock no layer of UD-IQ2_XS
        // read its 42 GB of copies at 4.3 GB/s in 4 MiB pieces, 5.1 GB/s in 32 MiB ones: 11.5 -> 9.8 s)
        self.read_verified_in(ranges, 32 << 20)
    }

    /// [`Reader::read_verified`] in pieces of `piece` bytes (a multiple of [`ALIGN`]).
    pub(super) fn read_verified_in(&self, ranges: &mut [VerifiedRead<'_>], piece: usize) -> Result<()> {
        for range in ranges.iter() {
            if !range.offset.is_multiple_of(ALIGN as u64) || !range.target.len().is_multiple_of(ALIGN)
                || range.offset.checked_add(range.target.len() as u64).is_none() {
                return Err("a copied bank read must cover whole blocks".into());
            }
        }
        let (done, completed) = channel();
        let cancelled = Arc::new(AtomicBool::new(false));
        let mut jobs = Vec::new();
        for (slot, range) in ranges.iter_mut().enumerate() {
            for first in (0..range.target.len()).step_by(piece) {
                let len = piece.min(range.target.len() - first);
                // SAFETY: the ranges are disjoint mutable borrows, subdivided into
                // disjoint pieces. All their completions are drained before returning.
                let target = HostPointer(unsafe { range.target.as_mut_ptr().add(first) });
                jobs.push(ReadJob {
                    file: range.file.clone(), offset: range.offset + first as u64, len: len as u64, target,
                    verifier: Some((range.verifier.clone(), range.file_index)), done: done.clone(), slot,
                    chunk: Chunk { host: first as u64, vram: 0, bytes: len as u64, head: false },
                    latency: false, cancelled: cancelled.clone(),
                });
            }
        }
        let count = jobs.len();
        drop(done);
        self.submit(jobs, true);
        let mut failure = None;
        for _ in 0..count {
            match completed.recv() {
                Ok((_, _, Landed::Read)) => {},
                Ok((_, _, Landed::Failed(error))) => {
                    failure.get_or_insert(error);
                    cancelled.store(true, Ordering::Relaxed);
                }
                Ok((_, _, Landed::Skipped)) => {},
                // Every sender is gone, hence no job can still access a destination.
                Err(_) => { failure.get_or_insert("a copied bank reader stopped".into()); break; }
            }
        }
        failure.map_or(Ok(()), Err)
    }

    /// Pass reads precede prefetches. The shared pool is FIFO across devices' heads, with bounded
    /// priority over tails; legacy pools retain their existing urgent-front ordering.
    pub(super) fn submit(&self, jobs: Vec<ReadJob>, urgent: bool) {
        if jobs.is_empty() { return; }
        let mut state = self.queue.0.lock().unwrap();
        if urgent && state.head_priority {
            for job in jobs {
                if job.latency {
                    if job.chunk.head { state.latency_heads.push_back(job); } else { state.latency_tails.push_back(job); }
                } else if job.chunk.head {
                    state.heads.push_back(job);
                } else {
                    state.tails.push_back(job);
                }
            }
        } else if urgent {
            for job in jobs.into_iter().rev() { state.jobs.push_front(job); }
        } else {
            state.jobs.extend(jobs);
        }
        drop(state);
        self.queue.1.notify_all();
    }
}

impl Drop for Reader {
    fn drop(&mut self) {
        self.queue.0.lock().unwrap().stopped = true;
        self.queue.1.notify_all();
        for worker in self.workers.drain(..) { let _ = worker.join(); }
    }
}

/// What the readers did since the process began, for a log line to say where a span of reads spent its time ([`reader_totals`]): reads done,
/// their bytes, the nanoseconds spent in the drive's reads (summed over the readers: over a span, divided by its length, the reads in flight on
/// average) and in their checks, and the nanoseconds a read waited in the queue before a reader took it.
pub(super) static READS: AtomicU64 = AtomicU64::new(0);
pub(super) static READ_BYTES: AtomicU64 = AtomicU64::new(0);
pub(super) static READ_NS: AtomicU64 = AtomicU64::new(0);
pub(super) static VERIFY_NS: AtomicU64 = AtomicU64::new(0);

/// The readers' totals so far: (reads, bytes, ns in the drive's reads, ns in their checks). Two of them a span apart tell its reads' rate, how
/// many were in flight on average, and the share of the checks: what a start's warm-up of the stores was held by.
pub fn reader_totals() -> (u64, u64, u64, u64) {
    (READS.load(Ordering::Relaxed), READ_BYTES.load(Ordering::Relaxed), READ_NS.load(Ordering::Relaxed), VERIFY_NS.load(Ordering::Relaxed))
}

pub(super) fn run_read(job: &ReadJob, permit: Option<ReadPermit>) -> std::result::Result<(), String> {
    // SAFETY: the target is `len` bytes of a host slot reserved for this read (see HostPointer).
    let target = unsafe { std::slice::from_raw_parts_mut(job.target.0, job.len as usize) };
    let began = std::time::Instant::now();
    read_expert(&job.file, job.offset, target).map_err(|exc| format!("expert read at {}: {exc}", job.offset))?;
    let read = began.elapsed();
    drop(permit); // Hashing and proof checks do not consume one of the sixteen data-read admits.
    if let Some((verify, file)) = &job.verifier { verify(*file, job.offset, target)?; }
    READS.fetch_add(1, Ordering::Relaxed);
    READ_BYTES.fetch_add(job.len, Ordering::Relaxed);
    READ_NS.fetch_add(read.as_nanos() as u64, Ordering::Relaxed);
    VERIFY_NS.fetch_add((began.elapsed() - read).as_nanos() as u64, Ordering::Relaxed);
    Ok(())
}

/// Fill `target` from `offset` ([`read_fully`]), and where Windows refuses a direct read of it for its pages ([`storage::refused_for_pages`]: a process
/// whose working set has a hard maximum is refused a read whose target's pages it would have to lock beyond it), the rest as a bank's copy is read
/// ([`crate::banks::read_in_ways`]): in direct pieces of a quarter, then through the page cache, on a handle reopened from this one without
/// `FILE_FLAG_NO_BUFFERING` ([`storage::reader`]). A refusal had ended the request (an RTX 5070 Ti at 5.5 GiB, a layer-order pass's 0.62 GiB of rows
/// page-locked beside 21.6 GiB of banks: "expert read at 1358123008: ... (os error 1453)"; at 20.4 GiB of banks the same read was refused with
/// os error 1117); an OS that never refuses so reads it whole, as before.
pub(super) fn read_expert(file: &File, offset: u64, target: &mut [u8]) -> std::io::Result<()> {
    read_expert_in_ways(offset, target, storage::refused_for_pages, &mut |cached, at, span| {
        if cached { read_fully(&storage::reader(file)?, at, span) } else { read_fully(file, at, span) }
    })
}

/// [`read_expert`]'s ways, with the refusal and the read given (`read`: whether through the page cache, the file's offset, the part of the target).
pub(super) fn read_expert_in_ways(offset: u64, target: &mut [u8], refused: fn(&std::io::Error) -> bool,
                       read: &mut dyn FnMut(bool, u64, &mut [u8]) -> std::io::Result<()>) -> std::io::Result<()> {
    let bytes = target.len();
    crate::banks::read_in_ways(true, offset, target, bytes, refused, &mut |way, at, span, len| {
        read(way == crate::banks::Way::Cached, at, &mut span[..len])
    })
}

/// Fill `target` from `offset`, through `storage`'s read; a direct handle reads whole aligned blocks into an aligned target.
/// A read past the file's end leaves the rest zero (the tail of the last block).
pub(super) fn read_fully(file: &File, offset: u64, target: &mut [u8]) -> std::io::Result<()> {
    let mut done = 0usize;
    while done < target.len() {
        let count = storage::read_partial(file, &mut target[done..], offset + done as u64)?;
        if count == 0 {
            // Past the file's end: only the last block's tail, which holds no expert bytes.
            target[done..].fill(0);
            return Ok(());
        }
        done += count;
        // A direct handle on Windows refuses (ERROR_INVALID_PARAMETER) a read at an offset that is not a whole block, where Linux answers
        // 0 at the end of the file: a read that ended inside a block ended at the file's end, and the rest of the block is its tail.
        #[cfg(windows)]
        if done < target.len() && !done.is_multiple_of(ALIGN) {
            target[done..].fill(0);
            return Ok(());
        }
    }
    Ok(())
}

/// Allocates and page-locks the host tier's arenas one after another, handing each over as it is
/// ready; a dropped receiver stops it, and it unpins what it could not hand over.
/// The most recently used host slots [`DeviceExperts::done_layer_host`] looks through.
pub(super) const DONE_LAYER_LOOK: usize = 4096;

pub(super) struct Pinner {
    pub(super) arenas: Receiver<std::result::Result<storage::Buffer, String>>,
    pub(super) thread: Option<std::thread::JoinHandle<()>>,
    pub(super) stop: Arc<AtomicBool>,
    pub(super) planned_bytes: u64,
    pub(super) pinned_bytes: Arc<AtomicU64>,
    pub(super) exhausted: bool,
    pub(super) failure: Option<String>,
}

/// The host tier's arenas past each class's first are page-locked only once every class has allocated and touched all of its own. A first
/// touch where free memory is in pieces (after another model's run filled the page cache) makes Linux compact memory, and compaction
/// migrates pages of arenas already locked for the GPUs, huge ones as well: each migration of a locked range stopped every GPU queue of the
/// process (a KFD eviction). DeepSeek UD-IQ2_XXS on two R9700s from scattered memory: 15 s of evictions in the 150 s after ready, 3.5
/// million pages migrated, against 0.8 s from whole memory. Allocated first, the compaction moves nothing locked yet. Each class's
/// first arena is still locked at once: the staging READY waits for (`prepare_staging`).
pub(super) struct Allocated {
    pub(super) left: Mutex<usize>,
    pub(super) all: std::sync::Condvar,
}

impl Allocated {
    pub(super) fn new(classes: usize) -> Arc<Allocated> {
        Arc::new(Allocated { left: Mutex::new(classes), all: std::sync::Condvar::new() })
    }

    /// One class has allocated all it will.
    pub(super) fn done(&self) {
        let mut left = self.left.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        *left = left.saturating_sub(1);
        if *left == 0 {
            self.all.notify_all();
        }
    }

    /// Until every class has, or `stop`.
    pub(super) fn wait(&self, stop: &AtomicBool) {
        let mut left = self.left.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        while *left > 0 && !stop.load(Ordering::Relaxed) {
            left = self.all.wait_timeout(left, std::time::Duration::from_millis(100)).unwrap_or_else(|poisoned| poisoned.into_inner()).0;
        }
    }
}

/// Says a class's allocating is over however its thread leaves.
pub(super) struct AllocatedOnce(Option<Arc<Allocated>>);

impl AllocatedOnce {
    pub(super) fn done(&mut self) {
        if let Some(allocated) = self.0.take() {
            allocated.done();
        }
    }
}

impl Drop for AllocatedOnce {
    fn drop(&mut self) {
        self.done();
    }
}

/// While a start holds it ([`hold_host_pinning`]), a host tier's pinner hands over its first arena only and waits to allocate the rest.
/// A pinner allocates (and zeroes) its whole tier at once, ~101 GiB for DeepSeek-V4.1 UD-IQ1_M on two R9700 beside 125 GB: on a cold
/// start that took the memory from under the dense weights the start was reading (12-09 00:57: free memory 75 -> 0 GiB in 6 s while
/// they read, swapping out at up to 135 MB/s; 12-08 14:08, with the page cache full, 61.6 s of read and place).
static PIN_HOLD: (Mutex<usize>, Condvar) = (Mutex::new(0), Condvar::new());

/// Holds the host tiers' pinners to their first arena until dropped (see [`PIN_HOLD`]).
pub struct PinHold(());

/// Hold every host tier's pinner to its first arena, until the hold is dropped.
pub fn hold_host_pinning() -> PinHold {
    *PIN_HOLD.0.lock().unwrap_or_else(|poisoned| poisoned.into_inner()) += 1;
    PinHold(())
}

impl Drop for PinHold {
    fn drop(&mut self) {
        let mut holds = PIN_HOLD.0.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        *holds = holds.saturating_sub(1);
        if *holds == 0 {
            PIN_HOLD.1.notify_all();
        }
    }
}

/// Until no start holds the pinners, or `stop`, or two minutes (a hold never keeps a tier from filling for good).
fn wait_pin_hold(stop: &AtomicBool) {
    let until = std::time::Instant::now() + std::time::Duration::from_secs(120);
    let mut holds = PIN_HOLD.0.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    while *holds > 0 && !stop.load(Ordering::Relaxed) && std::time::Instant::now() < until {
        holds = PIN_HOLD.1.wait_timeout(holds, std::time::Duration::from_millis(100)).unwrap_or_else(|poisoned| poisoned.into_inner()).0;
    }
}

/// Minimum available physical RAM left untouched while `Pinner` allocates/zeroes host arenas, so
/// concurrent pinner threads stop safely instead of pushing an occupied desktop host into OOM.
const PIN_ALLOC_FLOOR: u64 = 4 << 30;
/// Minimum available physical RAM required to continue page-locking already-allocated arenas.
const PIN_LOCK_FLOOR: u64 = 3 << 30;
/// Bytes currently being allocated and zero-touched by host-tier pinner threads across all classes,
/// subtracted from `available_bytes()` so concurrent threads do not overshoot [`PIN_ALLOC_FLOOR`] together.
static PIN_IN_FLIGHT: Mutex<u64> = Mutex::new(0);

fn has_room_to_allocate(available: u64, in_flight: u64, arena_bytes: u64, floor: u64) -> bool {
    available == 0 || available.saturating_sub(in_flight) >= arena_bytes.saturating_add(floor)
}

struct PinReservation {
    bytes: u64,
}

impl Drop for PinReservation {
    fn drop(&mut self) {
        let mut in_flight = PIN_IN_FLIGHT.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        *in_flight = in_flight.saturating_sub(self.bytes);
    }
}

fn reserve_arena_room(arena_bytes: u64, floor: u64) -> std::result::Result<PinReservation, u64> {
    let mut in_flight = PIN_IN_FLIGHT.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    let available = crate::host::available_bytes();
    if !has_room_to_allocate(available, *in_flight, arena_bytes, floor) {
        return Err(available);
    }
    *in_flight = in_flight.saturating_add(arena_bytes);
    Ok(PinReservation { bytes: arena_bytes })
}

impl Pinner {
    pub(super) fn new(count: usize, bytes: usize, allocated: Arc<Allocated>) -> Pinner {
        let (tx, arenas) = channel();
        let stop = Arc::new(AtomicBool::new(false));
        let stopped = stop.clone();
        let pinned_bytes = Arc::new(AtomicU64::new(0));
        let pinned = pinned_bytes.clone();
        let thread = std::thread::spawn(move || {
            let mut once = AllocatedOnce(Some(allocated.clone()));
            let planned_total = count as u64 * bytes as u64;
            // Page-locks an arena and hands it over; false when the pin failed or no one takes it any more.
            let hand_over = |mut arena: storage::Buffer| -> bool {
                // SAFETY: the arena is handed over pinned; whoever holds it unpins it before freeing.
                if let Err(error) = unsafe { transfer::pin_host(arena.as_mut_slice().as_mut_ptr(), arena.capacity()) } {
                    let kept = pinned.load(Ordering::Relaxed);
                    eprintln!("WARN Straydog expert host pin stopped: {error}; keeping {kept} of {planned_total} planned bytes");
                    let _ = tx.send(Err(error));
                    return false;
                }
                pinned.fetch_add(arena.capacity() as u64, Ordering::Relaxed);
                if let Err(unsent) = tx.send(Ok(arena)) {
                    if let Ok(mut arena) = unsent.0 {
                        // SAFETY: pinned above, never used by a device.
                        let _ = unsafe { transfer::unpin_host(arena.as_mut_slice().as_mut_ptr()) };
                        pinned.fetch_sub(arena.capacity() as u64, Ordering::Relaxed);
                    }
                    return false;
                }
                true
            };
            if count == 0 || stopped.load(Ordering::Relaxed) {
                return;
            }
            let Some(first) = storage::Buffer::try_new(bytes) else {
                let error = format!("could not allocate {bytes}-byte expert host staging arena");
                eprintln!("WARN Straydog expert host pin stopped: {error}; keeping 0 of {planned_total} planned bytes");
                let _ = tx.send(Err(error));
                return;
            };
            if !hand_over(first) {
                return;
            }
            wait_pin_hold(&stopped);
            let mut rest = Vec::with_capacity(count - 1);
            let mut stop_reason: Option<String> = None;
            let arena_bytes = bytes as u64;
            for _ in 1..count {
                if stopped.load(Ordering::Relaxed) {
                    return;
                }
                let reservation = match reserve_arena_room(arena_bytes, PIN_ALLOC_FLOOR) {
                    Ok(reservation) => reservation,
                    Err(available) => {
                        let kept_planned = (1 + rest.len()) as u64 * arena_bytes;
                        let error = format!(
                            "available host memory ({:.1} GiB) reached safety floor ({:.1} GiB) before allocating another {:.1} GiB arena",
                            available as f64 / (1u64 << 30) as f64,
                            PIN_ALLOC_FLOOR as f64 / (1u64 << 30) as f64,
                            arena_bytes as f64 / (1u64 << 30) as f64,
                        );
                        eprintln!("WARN Straydog expert host pin stopped: {error}; keeping {kept_planned} of {planned_total} planned bytes");
                        stop_reason = Some(error);
                        break;
                    }
                };
                match storage::Buffer::try_new(bytes) {
                    Some(arena) => {
                        drop(reservation);
                        rest.push(arena);
                    }
                    None => {
                        drop(reservation);
                        let kept_planned = (1 + rest.len()) as u64 * arena_bytes;
                        let error = format!("host allocation failed for {bytes}-byte expert arena");
                        eprintln!("WARN Straydog expert host pin stopped: {error}; keeping {kept_planned} of {planned_total} planned bytes");
                        stop_reason = Some(error);
                        break;
                    }
                }
            }
            once.done();
            allocated.wait(&stopped);
            for arena in rest {
                if stopped.load(Ordering::Relaxed) {
                    return;
                }
                let available = crate::host::available_bytes();
                if available > 0 && available < PIN_LOCK_FLOOR {
                    let kept = pinned.load(Ordering::Relaxed);
                    let error = format!(
                        "available host memory ({:.1} GiB) dropped below lock floor ({:.1} GiB)",
                        available as f64 / (1u64 << 30) as f64,
                        PIN_LOCK_FLOOR as f64 / (1u64 << 30) as f64,
                    );
                    eprintln!("WARN Straydog expert host pin stopped: {error}; keeping {kept} of {planned_total} planned bytes");
                    stop_reason = Some(error);
                    break;
                }
                // (one not locked yet is only freed)
                if !hand_over(arena) {
                    return;
                }
            }
            if let Some(reason) = stop_reason {
                let _ = tx.send(Err(reason));
            }
        });
        Pinner { arenas, thread: Some(thread), stop, planned_bytes: count as u64 * bytes as u64, pinned_bytes,
                 exhausted: false, failure: None }
    }

    /// A failed expansion seals the pool at its successful prefix. The channel is
    /// FIFO, so every earlier successful arena has been handed over before Err.
    pub(super) fn take(&mut self, wait: bool) -> Option<storage::Buffer> {
        if self.exhausted { return None; }
        let next = if wait { self.arenas.recv().ok() } else {
            match self.arenas.try_recv() {
                Ok(arena) => Some(arena),
                Err(std::sync::mpsc::TryRecvError::Empty) => return None,
                Err(std::sync::mpsc::TryRecvError::Disconnected) => None,
            }
        };
        match next {
            Some(Ok(arena)) => Some(arena),
            ended => {
                self.exhausted = true;
                let pinned = self.pinned_bytes.load(Ordering::Relaxed);
                match ended {
                    Some(Err(error)) => self.failure = Some(error), // producer already warned once
                    _ if pinned < self.planned_bytes => {
                        let error = "host pin thread stopped before filling its plan".to_string();
                        eprintln!("WARN Straydog expert host pin stopped: {error}; keeping {pinned} of {} planned bytes", self.planned_bytes);
                        self.failure = Some(error);
                    }
                    _ => {}
                }
                self.planned_bytes = pinned;
                None
            }
        }
    }
}

pub(super) type Key = (u32, u32);

#[cfg(test)]
mod pin_failure_tests {
    use super::*;

    pub(super) fn failed_pool(pinned: u64) -> Pinner {
        let (sender, arenas) = channel();
        assert!(sender.send(Err("injected pin failure".into())).is_ok());
        Pinner { arenas, thread: None, stop: Arc::new(AtomicBool::new(false)), planned_bytes: 16384,
                 pinned_bytes: Arc::new(AtomicU64::new(pinned)), exhausted: false, failure: None }
    }

    #[test]
    pub(super) fn expansion_failure_preserves_the_pinned_prefix_and_stops_growth() {
        // Simulate arenas already handed to the class; no native pin is performed.
        let mut pool = failed_pool(8192);
        assert!(pool.take(false).is_none());
        assert!(pool.exhausted);
        assert_eq!(pool.planned_bytes, 8192);
        assert_eq!(pool.pinned_bytes.load(Ordering::Relaxed), 8192);
        assert_eq!(pool.failure.as_deref(), Some("injected pin failure"));
        assert!(pool.take(false).is_none());
        assert_eq!(pool.planned_bytes, 8192);
    }

    #[test]
    pub(super) fn first_pin_failure_does_not_invent_usable_staging() {
        let mut pool = failed_pool(0);
        assert!(pool.take(false).is_none());
        assert!(pool.exhausted);
        assert_eq!(pool.planned_bytes, 0);
        assert!(pool.failure.is_some());
    }

    #[test]
    fn allocation_room_check_accounts_for_in_flight_and_floor() {
        let gib = |n: u64| n << 30;
        // Unknown available memory (0): allowed (falls back to OS allocator / try_new).
        assert!(has_room_to_allocate(0, gib(10), gib(1), PIN_ALLOC_FLOOR));
        // Plenty of free RAM: allowed.
        assert!(has_room_to_allocate(gib(20), gib(2), gib(1), PIN_ALLOC_FLOOR));
        // Exactly at boundary: 5 GiB available, 0 in flight, 1 GiB arena + 4 GiB floor -> allowed.
        assert!(has_room_to_allocate(gib(5), 0, gib(1), PIN_ALLOC_FLOOR));
        // Concurrent in-flight allocations push remaining room below floor -> refused.
        assert!(!has_room_to_allocate(gib(6), gib(2), gib(1), PIN_ALLOC_FLOOR));
        // Underflow on in_flight > available -> refused safely.
        assert!(!has_room_to_allocate(gib(3), gib(5), gib(1), PIN_ALLOC_FLOOR));
    }
}

/// Equal-sized arenas of at most ARENA bytes, as many as the class budget's slots need, the slots
/// dealt evenly over them: never beyond the budget, and short of it by fewer slots than arenas.
/// (Whole arenas of ARENA bytes alone left each class's last part unused: 4.8 of DeepSeek-V4.1's
/// 90.6 GiB tier over its eight classes, which drive reads and host-tier drops paid for every turn.)
/// Each size class's bytes of the host tier (`distinct` its (VRAM, host) slot bytes, `shares` its
/// layers, `counts` its VRAM slots), a staging slot each charged first: by its layers' share of the
/// rest, as each layer takes as many routes; or, with `experts` a layer known, first what its VRAM
/// slots leave of its experts (counting those it keeps free: its reserve, and [`PASS_FREE`] between
/// requests) and the rest by its layers' share (short of that, each class the same part of what it
/// lacks). By layers alone, a class of larger experts held fewer of each layer's
/// experts in either tier: on DeepSeek-V4.1 (seven sizes) the three largest lacked ~90 a device
/// while the tier had room to spare, read from the drive again every prompt.
pub(super) fn host_shares(distinct: &[(u64, u64)], shares: &[u64], counts: &[usize], experts: u64, budget: u64, staging: u64) -> Vec<u64> {
    if budget == 0 {
        return vec![0; distinct.len()];
    }
    let layers: u64 = shares.iter().sum();
    let rest = budget - staging;
    let by_layers = |rest: u64, index: usize| (rest as u128 * shares[index] as u128 / layers.max(1) as u128) as u64;
    let needs: Vec<u64> = distinct.iter().zip(shares).zip(counts).map(|((&(_, host_bytes), &share), &count)| {
        let free = ((count / 64).clamp(4, MAX_RESERVE) + PASS_FREE) as u64;
        (share * experts + free).saturating_sub(count as u64).min(share * experts) * host_bytes
    }).collect();
    let needed: u64 = needs.iter().sum();
    distinct.iter().enumerate().map(|(index, &(_, host_bytes))| host_bytes + if experts == 0 {
        by_layers(rest, index)
    } else if rest >= needed {
        needs[index] + by_layers(rest - needed, index)
    } else {
        (rest as u128 * needs[index] as u128 / needed.max(1) as u128) as u64
    }).collect()
}

/// A zero tier keeps only its bounded staging reserve, charged outside the tier.
pub(super) fn host_plan(budget: u64, host_bytes: u64, reserve: usize) -> (usize, usize, usize) {
    let slots = if budget == 0 { reserve } else { (budget / host_bytes) as usize };
    if slots == 0 {
        return (0, 1, 0);
    }
    let arenas = slots.div_ceil(((ARENA_LIMIT.with(|limit| limit.get()) as u64 / host_bytes) as usize).max(1));
    let per_arena = slots / arenas;
    (if budget == 0 { 0 } else { arenas * per_arena }, per_arena, arenas)
}

#[cfg(test)]
mod host_budget_tests {
    use super::{host_plan, host_shares, ARENA};

    // DeepSeek-V4.1's classes on a device at 2200 slots (host bytes ~ VRAM bytes rounded up)
    const CLASSES: [(u64, u64); 3] = [(4_500_000, 4_505_600), (5_200_000, 5_206_016), (6_100_000, 6_107_136)];
    const SHARES: [u64; 3] = [16, 6, 1];
    const COUNTS: [usize; 3] = [2186, 788, 113];

    #[test]
    pub(super) fn with_experts_known_every_class_first_gets_what_vram_leaves_it() {
        let staging: u64 = CLASSES.iter().map(|class| class.1).sum();
        let needs: Vec<u64> = (0..3).map(|i| (SHARES[i] * 384 + (COUNTS[i] as u64 / 64).clamp(4, 32) + 64 - COUNTS[i] as u64) * CLASSES[i].1).collect();
        let needed: u64 = needs.iter().sum();
        // room to spare: each its need and staging, the rest by layers
        let budget = needed + staging + (1 << 30);
        let shares = host_shares(&CLASSES, &SHARES, &COUNTS, 384, budget, staging);
        for i in 0..3 {
            assert!(shares[i] >= needs[i] + CLASSES[i].1, "class {i}: {} for a need of {}", shares[i], needs[i]);
        }
        assert!(shares.iter().sum::<u64>() <= budget);
        // too little: each the same part of its need
        let budget = staging + needed / 2;
        let shares = host_shares(&CLASSES, &SHARES, &COUNTS, 384, budget, staging);
        for i in 0..3 {
            let part = (shares[i] - CLASSES[i].1) as f64 / needs[i] as f64;
            assert!((part - 0.5).abs() < 1e-6, "class {i}: {part}");
        }
        assert!(shares.iter().sum::<u64>() <= budget);
    }

    #[test]
    pub(super) fn without_experts_known_classes_share_by_layers() {
        let staging: u64 = CLASSES.iter().map(|class| class.1).sum();
        let budget = staging + 23 * (1 << 30);
        let shares = host_shares(&CLASSES, &SHARES, &COUNTS, 0, budget, staging);
        for i in 0..3 {
            assert_eq!(shares[i], CLASSES[i].1 + SHARES[i] * (1 << 30));
        }
        assert_eq!(host_shares(&CLASSES, &SHARES, &COUNTS, 384, 0, staging), vec![0; 3]);
    }


    #[test]
    pub(super) fn whole_arenas_never_exceed_the_class_budget() {
        for bytes in [4096, 7 << 20, 10 << 20, 17 << 20] {
            for budget in [bytes, bytes * 3, ARENA as u64, ARENA as u64 + bytes * 3, 91 << 30] {
                let (capacity, per_arena, arenas) = host_plan(budget, bytes, 8);
                assert!(capacity > 0);
                assert_eq!(capacity, per_arena * arenas);
                assert!(capacity as u64 * bytes <= budget);
            }
        }
    }

    #[test]
    pub(super) fn a_class_fills_its_budget_but_for_fewer_slots_than_arenas() {
        for bytes in [7u64 << 20, 10 << 20, 17 << 20] {
            for budget in [ARENA as u64 + 3 * bytes, 11 << 30, (11 << 30) + 5 * bytes, 91 << 30] {
                let (capacity, per_arena, arenas) = host_plan(budget, bytes, 8);
                let slots = (budget / bytes) as usize;
                assert!(capacity <= slots && slots - capacity < arenas, "{bytes} x {capacity} of {slots} in {arenas}");
                assert!(per_arena as u64 * bytes <= ARENA as u64);
            }
        }
    }

    #[test]
    pub(super) fn zero_tier_has_only_the_bounded_staging_reserve() {
        let bytes = 10 << 20;
        let (capacity, per_arena, arenas) = host_plan(0, bytes, 8);
        assert_eq!(capacity, 0);
        assert_eq!(per_arena * arenas, 8);
    }
}


#[cfg(test)]
mod pin_hold_tests {
    use super::*;
    use std::time::{Duration, Instant};

    /// A pinner's wait for the rest of its tier returns at once with no hold, waits while a start holds it, and goes on as soon as
    /// the last hold is dropped (or when stopped). (One test: the hold is process-wide.)
    #[test]
    fn a_pinner_waits_for_the_holds_and_no_longer() {
        let stop = AtomicBool::new(false);
        let started = Instant::now();
        wait_pin_hold(&stop);
        assert!(started.elapsed() < Duration::from_millis(50), "no hold: no wait");
        let (first, second) = (hold_host_pinning(), hold_host_pinning());
        let waiter = std::thread::spawn(|| {
            let stop = AtomicBool::new(false);
            let started = Instant::now();
            wait_pin_hold(&stop);
            started.elapsed()
        });
        std::thread::sleep(Duration::from_millis(300));
        drop(first);
        std::thread::sleep(Duration::from_millis(300));
        assert!(!waiter.is_finished(), "one hold left: still waiting");
        drop(second);
        let waited = waiter.join().unwrap();
        assert!(waited >= Duration::from_millis(550) && waited < Duration::from_secs(5), "{waited:?}");
        let _held = hold_host_pinning();
        let stopped = AtomicBool::new(true);
        let started = Instant::now();
        wait_pin_hold(&stopped);
        assert!(started.elapsed() < Duration::from_millis(50), "stopped: no wait");
    }
}
