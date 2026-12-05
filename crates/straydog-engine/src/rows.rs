//! Rows of tables too large for memory (embedding tables of tens to hundreds of GB: the PLE
//! table, Engram tables), read on demand into a bounded cache of our own.
//!
//! A pass needs a few rows per token (16 of 90 B, 48 of 176 B), scattered over the table, and
//! many recur: in agent sessions and chats 70% of row uses repeat a row seen before. A 4 KiB
//! page holds dozens of rows of which one is wanted, so caching rows rather than pages makes
//! memory go 30-45 times further (64 MB of rows hit as often as 2 GB of page cache). Misses
//! are deduplicated and read together, as soon as their ids are known, on a pool of threads
//! with many requests in flight: a token's 16 cold rows take 0.4 ms instead of 4.4 ms of page
//! faults in turn, and the reads of a prompt's next batch hide behind the batch before it.
//! Reads bypass the page cache where the platform allows (O_DIRECT), so rows are not cached
//! twice; blocks the page cache already holds (a table read at load, say) are read through it
//! instead, without touching the drive.
//!
//! Every read is of whole, aligned 4 KiB blocks of the file: the unit a Merkle tree over the
//! file (fs-verity's format, [`crate::verity`]) hashes, so a verifier checks each block between
//! its read and the rows' use.
//!
//! On Windows the drive's speed is reached only if the file has no data section: while a file is
//! mapped, or has pages in the system cache, NTFS flushes the range of every unbuffered read before
//! it, one read at a time on the file, and a deep queue of random 4 KiB reads runs at the rate of
//! one (11K reads a second where the drive does 650K). So the table's file is not mapped here, and
//! [`crate::weights::Weights::cache_rows`] lets go of the mapping and the cached pages of the file
//! it hands over.

use std::collections::{HashMap, VecDeque};
use std::fs::File;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};

use memmap2::Mmap;

use crate::storage::{self, Buffer, ALIGN};

/// The default cache budget across a model's row tables.
pub const DEFAULT_CACHE_BYTES: u64 = 256 << 20;
/// A row read Windows refused for its pages ([`crate::storage::refused_for_pages`]: 1453 or 1117).
/// Not [`crate::gpu::HOST_NO_MEMORY`]: that suffix gives locked layers back for a conversation copy.
pub const ROW_READ_REFUSED: &str = "a row read was refused";
/// The cache budget that holds every row of a table of `rows` rows of `width` bytes.
pub fn full_budget(rows: u64, width: u64) -> u64 {
    rows.saturating_mul(width + OVERHEAD)
}
/// The budget of a table's row cache when none is asked for: every row if half of the host memory
/// left beyond `other` bytes (the sequence state Straydog keeps there) holds them, else that half.
/// The other half stays to the page cache, to parked sequences and checkpoints, and to the rest
/// of the machine. Never less than [`DEFAULT_CACHE_BYTES`] (what an unknown `host_memory`, 0,
/// gets), nor more than the table.
pub fn auto_budget(rows: u64, width: u64, host_memory: u64, other: u64) -> u64 {
    let half = host_memory.saturating_sub(other) / 2;
    full_budget(rows, width).min(half.max(DEFAULT_CACHE_BYTES))
}
/// Reads in flight: a drive needs a deep queue to reach its random-read rate (DeepSeek-V4.1's
/// Engram rows on a PCIe 4.0 NVMe drive: 32 left a cold 55K-token prompt waiting 7-33 s on
/// them, 128 waits 5.4-6.8 s).
pub const THREADS: usize = 128;
/// The most a read covers when rows lie in neighbouring blocks.
const EXTENT: u64 = 64 << 10;
/// A preload's read ([`RowTable::preload`]): long enough to stream, short enough that the cache's lock, which inserts its rows,
/// is held about a tenth of a millisecond.
const PRELOAD_EXTENT: u64 = 1 << 20;
/// Index and recency bytes per cached row, counted against the budget.
const OVERHEAD: u64 = 24;
/// A slot's `owner` while it holds no row; a row's entry is the row plus one, so that a cache for
/// a whole table of hundreds of millions of rows is zeroed memory that costs nothing until used.
const EMPTY: u32 = 0;

/// Checks a read of the table's file at `offset` (whole aligned blocks, zero past the file's
/// end) before its rows are used.
pub type Verifier = Arc<dyn Fn(u64, &[u8]) -> Result<(), String> + Send + Sync>;

type Job = Box<dyn FnOnce(&mut Buffer) + Send>;
/// Jobs waiting, whether the pool is closing, and the signal of either.
type Queue = Arc<(Mutex<(VecDeque<Job>, bool)>, Condvar)>;

/// Threads that run reads, each with an aligned buffer of its own.
pub struct ReadPool {
    queue: Queue,
    workers: Vec<std::thread::JoinHandle<()>>,
}

impl ReadPool {
    pub fn new(threads: usize) -> ReadPool {
        let queue: Queue = Arc::default();
        let workers = (0..threads.max(1))
            .map(|_| {
                let queue = queue.clone();
                std::thread::spawn(move || {
                    let mut buffer = Buffer::new(EXTENT as usize);
                    loop {
                        let job = {
                            let mut state = queue.0.lock().unwrap();
                            loop {
                                if let Some(job) = state.0.pop_front() {
                                    break job;
                                }
                                if state.1 {
                                    return;
                                }
                                state = queue.1.wait(state).unwrap();
                            }
                        };
                        job(&mut buffer);
                    }
                })
            })
            .collect();
        ReadPool { queue, workers }
    }

    fn submit(&self, jobs: Vec<Job>) {
        if jobs.is_empty() {
            return;
        }
        let count = jobs.len();
        self.queue.0.lock().unwrap().0.extend(jobs);
        // A thread a job: waking all 128 for a decode row's 16 cost the caller ~0.1 ms, on the pass's critical path.
        for _ in 0..count.min(self.workers.len()) {
            self.queue.1.notify_one();
        }
    }
}

impl Drop for ReadPool {
    fn drop(&mut self) {
        self.queue.0.lock().unwrap().1 = true;
        self.queue.1.notify_all();
        for worker in self.workers.drain(..) {
            let _ = worker.join();
        }
    }
}

/// The cached rows: fixed slots, an index, and CLOCK recency (a slot's bit is set by use and
/// cleared as the hand passes; the hand evicts the first slot found clear). A cache with room for
/// every row of its table (`whole`) keeps row r in slot r instead, with a bit a row for the rows
/// it holds, no index and no eviction: what [`RowTable::preload`] fills.
struct Cache {
    slots: Vec<u8>,
    whole: Option<Vec<u64>>,
    owner: Vec<u32>,
    used: Vec<bool>,
    index: HashMap<u32, u32>,
    hand: usize,
    /// Rows being read, by the batch reading them; each batch's reads still running (a reader
    /// waits for its rows' batches, woken as each batch completes); a read's failure not yet
    /// reported.
    pending: HashMap<u32, u64>,
    batches: HashMap<u64, usize>,
    next_batch: u64,
    failure: Option<String>,
}

impl Cache {
    /// Rows the cache can hold at once.
    fn capacity(&self, width: usize) -> usize {
        if self.whole.is_some() { self.slots.len() / width } else { self.owner.len() }
    }

    fn holds(&self, row: u32) -> bool {
        match &self.whole {
            Some(bits) => bits[row as usize / 64] >> (row % 64) & 1 != 0,
            None => self.index.contains_key(&row),
        }
    }

    fn insert(&mut self, row: u32, bytes: &[u8]) {
        let width = bytes.len();
        if let Some(bits) = &mut self.whole {
            if bits[row as usize / 64] >> (row % 64) & 1 == 0 {
                self.slots[row as usize * width..(row as usize + 1) * width].copy_from_slice(bytes);
                bits[row as usize / 64] |= 1 << (row % 64);
            }
            return;
        }
        if self.owner.is_empty() || self.index.contains_key(&row) {
            return;
        }
        let slot = loop {
            let slot = self.hand;
            self.hand = (self.hand + 1) % self.owner.len();
            if self.used[slot] {
                self.used[slot] = false;
            } else {
                break slot;
            }
        };
        if self.owner[slot] != EMPTY {
            self.index.remove(&(self.owner[slot] - 1));
        }
        self.owner[slot] = row + 1;
        self.used[slot] = true;
        self.index.insert(row, slot as u32);
        self.slots[slot * width..(slot + 1) * width].copy_from_slice(bytes);
    }

    fn get(&mut self, row: u32, width: usize) -> Option<&[u8]> {
        if self.whole.is_some() {
            return self.holds(row).then(|| &self.slots[row as usize * width..(row as usize + 1) * width]);
        }
        let slot = *self.index.get(&row)? as usize;
        self.used[slot] = true;
        Some(&self.slots[slot * width..(slot + 1) * width])
    }
}

/// Rows asked for, rows read from the file, and the blocks read from the drive for them (not
/// those the page cache held).
#[derive(Default)]
struct Counts {
    requested: AtomicU64,
    read: AtomicU64,
    blocks: AtomicU64,
    /// (rows asked for, rows read) at the last log line ([`LINE_EVERY`]).
    logged: std::sync::Mutex<(u64, u64)>,
}

/// Rows asked for between two log lines of a table's use of its row cache: ~20K tokens of DeepSeek-V4.1's Engram (48 rows a token).
const LINE_EVERY: u64 = 1 << 20;

/// The log line of a table's row cache: of the rows asked for since the last, the share the cache held (rows a prefetch had
/// read count as read), and its size.
fn row_cache_line(asked: u64, read: u64, rows: u64, width: usize, capacity: usize) -> String {
    let held = 100.0 * asked.saturating_sub(read) as f64 / asked.max(1) as f64;
    format!("Straydog row cache: {asked} rows asked of a table of {rows} rows of {width} B; {held:.1}% held, {read} read from the file; \
             the cache holds {capacity} rows ({} MiB)", (capacity as u64 * width as u64) >> 20)
}

struct Table {
    /// A handle for the pool's reads through the page cache, which run at once (`storage::reader`).
    file: File,
    /// A handle reading past the page cache, and where the platform can tell it, a mapping that
    /// tells which blocks the page cache holds (those are read through it, without touching the
    /// drive).
    direct: Option<(File, Option<Mmap>)>,
    /// File offset of row 0, bytes per row, rows.
    base: u64,
    width: usize,
    rows: u64,
    size: u64,
    cache: Mutex<Cache>,
    arrived: Condvar,
    counts: Counts,
    verifier: Option<Verifier>,
}

impl Table {
    /// The aligned block range covering a row.
    fn blocks(&self, row: u32) -> (u64, u64) {
        let start = self.base + row as u64 * self.width as u64;
        (start / ALIGN as u64 * ALIGN as u64, (start + self.width as u64).next_multiple_of(ALIGN as u64))
    }

    /// Read `[start, end)` (aligned blocks, the last possibly cut by the end of the file) into
    /// `buffer`, grown if a row spans more, and verify it.
    fn read(&self, start: u64, end: u64, buffer: &mut Buffer) -> Result<(), String> {
        let span = (end - start) as usize;
        if buffer.len() < span {
            *buffer = Buffer::new(span);
        }
        let length = (end.min(self.size) - start) as usize;
        self.fill(start, buffer, length).map_err(|exc| {
            if storage::refused_for_pages(&exc) { format!("{exc}; {ROW_READ_REFUSED}") } else { exc.to_string() }
        })?;
        if let Some(verify) = &self.verifier {
            // The last block past the file's end is zero, as its tree hashed it.
            let blocks = &mut buffer.as_mut_slice()[..span];
            blocks[length..].fill(0);
            verify(start, blocks)?;
        }
        Ok(())
    }

    /// The whole span, then the same bytes in smaller direct reads, then once through the page
    /// cache. A refusal for the pages (1453 or 1117) is the only reason to try the next way. The caller
    /// still verifies the span.
    fn fill(&self, start: u64, buffer: &mut Buffer, length: usize) -> std::io::Result<()> {
        match self.read_span(start, buffer, 0, length) {
            Ok(()) => return Ok(()),
            Err(exc) if storage::refused_for_pages(&exc) => {}
            Err(exc) => return Err(exc),
        }
        match self.read_smaller(start, buffer, length) {
            Ok(()) => return Ok(()),
            Err(exc) if storage::refused_for_pages(&exc) => {}
            Err(exc) => return Err(exc),
        }
        storage::read_into(&self.file, start, buffer, 0, length, false)
    }

    /// The same span as a few shorter direct reads. A piece smaller than the span and at least
    /// one block; otherwise the caller falls through.
    fn read_smaller(&self, start: u64, buffer: &mut Buffer, length: usize) -> std::io::Result<()> {
        let piece = (length / 4).next_multiple_of(ALIGN);
        if piece == 0 || piece >= length {
            return Err(std::io::Error::from_raw_os_error(1453));
        }
        let mut at = 0;
        while at < length {
            let step = piece.min(length - at);
            self.read_span(start, buffer, at, step)?;
            at += step;
        }
        Ok(())
    }

    /// One direct read, or a cached read of a span the page cache already holds whole.
    fn read_span(&self, start: u64, buffer: &mut Buffer, at: usize, length: usize) -> std::io::Result<()> {
        let offset = start + at as u64;
        match &self.direct {
            Some((_, Some(map))) if storage::resident(&map[offset as usize..offset as usize + length]) >= 1.0 => {
                storage::read_into(&self.file, offset, buffer, at, length, false)
            }
            direct => {
                self.counts.blocks.fetch_add(length.div_ceil(ALIGN) as u64, Ordering::Relaxed);
                let file = direct.as_ref().map_or(&self.file, |(file, _)| file);
                storage::read_into(file, offset, buffer, at, length, direct.is_some())
            }
        }
    }

    /// One read job of `batch`: the extent, then every row it covers into the cache.
    fn finish(&self, batch: u64, start: u64, end: u64, rows: &[u32], buffer: &mut Buffer) {
        // A read that panics (in its verifier, say) fails like one that errs: no reader waits on
        // its batch forever, and the thread lives on.
        let read = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| self.read(start, end, buffer)))
            .unwrap_or_else(|_| Err("a row read panicked".into()));
        let mut cache = self.cache.lock().unwrap();
        match read {
            Ok(()) => {
                for &row in rows {
                    let at = (self.base + row as u64 * self.width as u64 - start) as usize;
                    cache.insert(row, &buffer.as_slice()[at..at + self.width]);
                }
            }
            Err(exc) => {
                cache.failure.get_or_insert(exc);
            }
        }
        for row in rows {
            cache.pending.remove(row);
        }
        self.counts.read.fetch_add(rows.len() as u64, Ordering::Relaxed);
        let remaining = cache.batches.get_mut(&batch).map(|left| {
            *left -= 1;
            *left
        });
        if remaining == Some(0) {
            cache.batches.remove(&batch);
            drop(cache);
            self.arrived.notify_all();
        }
    }
}

/// A table of fixed-size rows in a file, read through a bounded row cache.
pub struct RowTable {
    table: Arc<Table>,
    pool: Arc<ReadPool>,
    /// Set when the table is dropped: a preload still reading stops at its next read.
    closed: Arc<std::sync::atomic::AtomicBool>,
}

impl Drop for RowTable {
    fn drop(&mut self) {
        self.closed.store(true, Ordering::Relaxed);
    }
}

impl RowTable {
    /// Rows of `width` bytes from `base` in `file` (the authenticated handle; direct reads use
    /// a second handle on the same file), cached within `budget` bytes, read on `pool`, each
    /// read checked by `verifier` if given.
    pub fn new(file: &File, base: u64, width: usize, rows: u64, budget: u64, pool: Arc<ReadPool>,
               verifier: Option<Verifier>) -> std::io::Result<RowTable> {
        let size = file.metadata()?.len();
        if width == 0 || rows >= u32::MAX as u64 || base + rows * width as u64 > size {
            return Err(std::io::Error::new(std::io::ErrorKind::InvalidInput, "invalid row table"));
        }
        let capacity = (budget / (width as u64 + OVERHEAD)).min(rows) as usize;
        // (room for every row: row r in slot r, a bit a row, and none of the index's and recency's memory)
        let whole = capacity as u64 == rows;
        let cache = Cache {
            slots: vec![0; capacity * width],
            whole: whole.then(|| vec![0; (rows as usize).div_ceil(64)]),
            owner: if whole { Vec::new() } else { vec![EMPTY; capacity] },
            used: if whole { Vec::new() } else { vec![false; capacity] },
            // (grown as rows are met: a cache for a whole table of hundreds of millions of rows
            // takes memory for the rows a conversation has used)
            index: if whole { HashMap::new() } else { HashMap::with_capacity(capacity.min(1 << 20)) },
            hand: 0,
            pending: HashMap::new(),
            batches: HashMap::new(),
            next_batch: 0,
            failure: None,
        };
        let direct = match storage::direct(file) {
            Some(handle) => {
                // Only Linux can say from a mapping which blocks the page cache holds; elsewhere the mapping would
                // only slow every direct read (see the module's notes).
                // SAFETY: a read-only mapping, used only to probe the page cache.
                let map = if cfg!(target_os = "linux") { Some(unsafe { Mmap::map(file) }?) } else { None };
                Some((handle, map))
            }
            None => None,
        };
        let table = Table { file: storage::reader(file)?, direct, base, width, rows, size,
                            cache: Mutex::new(cache), arrived: Condvar::new(), counts: Counts::default(), verifier };
        Ok(RowTable { table: Arc::new(table), pool, closed: Arc::default() })
    }

    /// Start reading the rows not cached or already on their way; returns at once.
    pub fn prefetch(&self, rows: &[u32]) -> Result<(), String> {
        let table = &self.table;
        if let Some(&row) = rows.iter().find(|&&row| row as u64 >= table.rows) {
            return Err(format!("row {row} is outside the table"));
        }
        let mut wanted: Vec<u32> = rows.to_vec();
        wanted.sort_unstable();
        wanted.dedup();
        let mut cache = table.cache.lock().unwrap();
        if cache.capacity(table.width) == 0 {
            // No room to keep what a prefetch reads: `read` reads the rows itself.
            return Ok(());
        }
        if cache.whole.is_some() {
            wanted.retain(|row| !cache.holds(*row) && !cache.pending.contains_key(row));
        } else {
            wanted.retain(|row| match cache.index.get(row) {
                Some(&slot) => {
                    // Kept from eviction until used.
                    cache.used[slot as usize] = true;
                    false
                }
                None => !cache.pending.contains_key(row),
            });
        }
        if wanted.is_empty() {
            return Ok(());
        }
        // Rows in neighbouring blocks share a read, up to an extent.
        let batch = cache.next_batch;
        cache.next_batch += 1;
        let mut extents: Vec<(u64, u64, Vec<u32>)> = Vec::new();
        for row in wanted {
            cache.pending.insert(row, batch);
            let (start, end) = table.blocks(row);
            match extents.last_mut() {
                Some((first, last, members)) if start <= *last && end - *first <= EXTENT => {
                    *last = (*last).max(end);
                    members.push(row);
                }
                _ => extents.push((start, end, vec![row])),
            }
        }
        cache.batches.insert(batch, extents.len());
        drop(cache);
        let jobs = extents
            .into_iter()
            .map(|(start, end, rows)| {
                let table = table.clone();
                Box::new(move |buffer: &mut Buffer| table.finish(batch, start, end, &rows, buffer)) as Job
            })
            .collect();
        self.pool.submit(jobs);
        Ok(())
    }

    /// The rows' bytes in order (`rows[i]`'s at `i * width`): cached ones at once, the rest
    /// read (or awaited, if a prefetch is reading them).
    pub fn read(&self, rows: &[u32]) -> Result<Vec<u8>, String> {
        let table = &self.table;
        let width = table.width;
        self.prefetch(rows)?;
        let mut out = vec![0u8; rows.len() * width];
        let mut missing = Vec::new();
        {
            let mut cache = table.cache.lock().unwrap();
            let mut batches: Vec<u64> = rows.iter().filter_map(|row| cache.pending.get(row).copied()).collect();
            batches.sort_unstable();
            batches.dedup();
            while batches.iter().any(|batch| cache.batches.contains_key(batch)) {
                cache = table.arrived.wait(cache).unwrap();
            }
            if let Some(failure) = cache.failure.take() {
                return Err(format!("row table read failed: {failure}"));
            }
            for (index, &row) in rows.iter().enumerate() {
                match cache.get(row, width) {
                    Some(bytes) => out[index * width..(index + 1) * width].copy_from_slice(bytes),
                    None => missing.push(index),
                }
            }
        }
        let asked = table.counts.requested.fetch_add(rows.len() as u64, Ordering::Relaxed) + rows.len() as u64;
        table.counts.read.fetch_add(missing.len() as u64, Ordering::Relaxed);
        if asked / LINE_EVERY != (asked - rows.len() as u64) / LINE_EVERY {
            let read = table.counts.read.load(Ordering::Relaxed);
            let mut logged = table.counts.logged.lock().unwrap();
            let line = row_cache_line(asked - logged.0, read.saturating_sub(logged.1), table.rows, width, self.capacity());
            *logged = (asked, read);
            drop(logged);
            eprintln!("{line}");
        }
        // Evicted before use (more distinct rows than the cache holds): read them here.
        let mut buffer = Buffer::new(width + 2 * ALIGN);
        for index in missing {
            let (start, end) = table.blocks(rows[index]);
            table.read(start, end, &mut buffer).map_err(|exc| format!("row table read failed: {exc}"))?;
            let at = (table.base + rows[index] as u64 * width as u64 - start) as usize;
            out[index * width..(index + 1) * width].copy_from_slice(&buffer.as_slice()[at..at + width]);
        }
        Ok(out)
    }

    /// The rows the cache holds at once (0 where it holds none, and a prefetch reads nothing ahead).
    pub fn capacity(&self) -> usize {
        self.table.cache.lock().unwrap().capacity(self.table.width)
    }

    /// With room for every row (a whole-table cache), read the whole table into it on `threads` threads of its own, a part each, in
    /// the background: a decode pass then never waits for a row it meets for the first time (Qwen4-35B-A3B on two R9700, its PLE table
    /// of 11.5 GB read on demand: 0.31 ms a pass of a ~10 ms pass waited for rows). The reads are the cache's own (aligned direct
    /// reads, each checked by the verifier); the rows a request asks for meanwhile are read as before, and the preload skips them.
    /// Returns at once; nothing where the cache cannot hold the table.
    pub fn preload(&self, threads: usize) {
        if self.table.cache.lock().unwrap().whole.is_none() {
            return;
        }
        let rows = self.table.rows;
        let threads = threads.clamp(1, 16) as u64;
        for part in 0..threads {
            let (table, closed) = (self.table.clone(), self.closed.clone());
            let (first, last) = (rows * part / threads, rows * (part + 1) / threads);
            let spawned = std::thread::Builder::new().name("straydog-rows".into()).spawn(move || {
                let mut buffer = Buffer::new(PRELOAD_EXTENT as usize);
                let mut row = first;
                while row < last && !closed.load(Ordering::Relaxed) {
                    // The aligned blocks from the row's, at most PRELOAD_EXTENT, and the rows wholly inside them.
                    let (start, _) = table.blocks(row as u32);
                    let end = (start + PRELOAD_EXTENT).min(table.size.next_multiple_of(ALIGN as u64));
                    let rows_end = ((end.min(table.size) - table.base) / table.width as u64).min(last);
                    if rows_end <= row {
                        break;
                    }
                    if let Err(exc) = table.read(start, end, &mut buffer) {
                        eprintln!("Straydog row preload stopped: {exc}");
                        return;
                    }
                    let mut cache = table.cache.lock().unwrap();
                    for r in row..rows_end {
                        let at = (table.base + r * table.width as u64 - start) as usize;
                        cache.insert(r as u32, &buffer.as_slice()[at..at + table.width]);
                    }
                    drop(cache);
                    row = rows_end;
                }
            });
            if let Err(exc) = spawned {
                eprintln!("Straydog row preload not started: {exc}");
                return;
            }
        }
    }

    /// (rows asked for, rows read from the file, 4 KiB blocks of them not in the page cache)
    /// since the table opened.
    pub fn counts(&self) -> (u64, u64, u64) {
        let counts = &self.table.counts;
        (counts.requested.load(Ordering::Relaxed), counts.read.load(Ordering::Relaxed),
         counts.blocks.load(Ordering::Relaxed))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_row_cache_line_says_the_share_held_and_the_cache_size() {
        let line = row_cache_line(1 << 20, 314_573, 768_022_850, 176, 1_342_177);
        assert!(line.starts_with("Straydog row cache: 1048576 rows asked of a table of 768022850 rows of 176 B; 70.0% held, 314573 read"), "{line}");
        assert!(line.ends_with("the cache holds 1342177 rows (225 MiB)"), "{line}");
    }
}
