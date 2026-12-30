//! Reading the weights once: every chunk of the pinned files is read into page-locked host
//! memory, hashed there, and only after its pinned digest matched copied to the GPU
//! allocations placement made for it and to the host copies the engine keeps.
//!
//! The bytes hashed are the bytes used, so nothing depends on the page cache between the
//! two, and reading, hashing and the copies of different chunks overlap: each core reads and
//! hashes chunks of its own while the GPUs take the verified ones. A start is as fast as the
//! slowest of the SSD (cold), SHA-256 on every core (warm) and the copies. What the engine
//! reads through the mapping at run time (the PLE table, partial residency's expert banks)
//! is read through the page cache, so that it stays there; the rest is read from the cache
//! where it is cached, and around it only when the files could not stay there (see
//! [`bypass_cache`]).

use std::collections::BTreeSet;
use std::fs::File;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::Mutex;

use sha2::{Digest, Sha256};

use crate::digest::CHUNK_BYTES;
use crate::gpu::{self, Filler, PageLock, Pending};
use crate::group::Group;
use crate::storage::{self, Buffer, CACHED_PIECE, PIECE};
use crate::weights::{Progress, Weights};

/// A chunk at least this cached is read through the page cache: memory is faster than the SSD.
const CACHED: f64 = 0.95;

/// What a load says of a file whose bytes are not those its pin says, before the file's name.
pub const DIGEST_MISMATCH: &str = "Straydog asset digest mismatch: ";

/// Whether chunks not in the page cache are read past it (direct reads, Linux): only when the
/// files could not stay cached, as a model larger than three quarters of the host memory.
/// Both read the SSD as fast (4.7 GB/s for the IQ3_S bundle); direct reads cost no kernel copy
/// and evict nothing, but leave the next start to read the SSD again (15 s instead of 11).
fn bypass_cache(total: u64, memory: u64) -> bool {
    memory > 0 && total > memory / 4 * 3
}

/// Where a verified range of a chunk goes.
#[derive(Clone, Copy)]
enum Target {
    /// A device's pending upload, at an offset into it.
    Device { device: usize, upload: Pending, at: u64 },
    /// A host copy, at an offset into it.
    Host { copy: usize, at: usize },
}

/// A file range (offset, length) and its target.
type Range = (u64, u64, Target);

/// One file to read: its handles, pinned chunk digests and each chunk's pieces (offset into
/// the chunk, length, target).
struct Source<'a> {
    name: &'a str,
    file: &'a File,
    /// A handle for the workers' reads through the page cache, which run at once (`storage::concurrent`; `file` where it is None).
    concurrent: Option<File>,
    direct: Option<File>,
    map: &'a [u8],
    digests: &'a [String],
    /// Per chunk: whether the engine reads some of it through the mapping later.
    mapped: Vec<bool>,
    pieces: Vec<Vec<(usize, usize, Target)>>,
    /// The file's verity tree when it was checked whole and has not changed since (`Weights::file_checked`): only what is placed is read.
    checked: Option<&'a crate::verity::Verifier>,
}

// The targets' uploads hold device addresses the fillers copy to; nothing dereferences them here.
unsafe impl Sync for Source<'_> {}

impl Source<'_> {
    /// The handle to read through the page cache with.
    fn reader(&self) -> &File {
        self.concurrent.as_ref().unwrap_or(self.file)
    }
}

/// Authenticate every chunk of the weights' files, filling the pending uploads (one list per
/// device of `group`) and keeping host copies of the tensors in `keep` that no upload holds
/// whole; the weights are usable after.
pub fn load(weights: &mut Weights, group: &mut Group, pending: Vec<Vec<Pending>>, keep: &[String],
            progress: Progress) -> Result<(), String> {
    let mut ranges: Vec<Vec<Range>> = vec![Vec::new(); weights.file_count()];
    let uploaded = |name: &String| {
        let tensor = weights.tensor(name).ok();
        // (whole: a part's pieces, Data::Gather, are not a copy of the tensor)
        pending.iter().flatten().filter(|upload| upload.decode.is_none() && upload.offset == 0 && upload.columns.is_none()).any(|upload| {
            tensor.is_some_and(|tensor| {
                weights.locate(upload.source, upload.bytes) == Some((tensor.file, tensor.offset))
                    && upload.bytes as u64 == tensor.bytes
            })
        })
    };
    let mut kept: BTreeSet<String> = keep.iter().filter(|name| !uploaded(name)).cloned().collect();
    // Vectors are uploaded decoded to F32: from host copies, once those are verified.
    let mut decodes = Vec::new();
    for (device, uploads) in pending.iter().enumerate() {
        for upload in uploads {
            let (file, offset) = weights.locate(upload.source, upload.bytes).ok_or("Straydog upload is not mapped")?;
            match upload.decode {
                Some(kind) => {
                    let name = weights.tensor_at(file, offset)?.to_string();
                    let within = offset - weights.tensor(&name)?.offset;
                    kept.insert(name.clone());
                    decodes.push((device, *upload, kind, name, within));
                }
                None => ranges[file].push((offset, upload.bytes as u64, Target::Device { device, upload: *upload, at: 0 })),
            }
        }
    }
    // Files larger than the memory fill it as they are read, and page-locking beside them can then
    // fail (the GPU runtime's out of memory: two starts in seven at 32 GiB): the host K/V comes first.
    let total = weights.files_to_read().iter().map(|(_, _, map, _)| map.len() as u64).sum();
    if bypass_cache(total, weights.host_memory_bytes) {
        group.prefetch_host_states()?;
        group.finish_model_state()?;
    }
    let copies = read(weights, ranges, &kept, progress, |workers| {
        let workers = (0..workers)
            .map(|_| {
                let fillers = group.backends.iter().map(|backend| backend.filler()).collect::<Result<Vec<_>, _>>()?;
                Ok(Devices { fillers, lock: None })
            })
            .collect();
        // Host K/V page-locks beside the reading, once the readers' fillers exist: its thread
        // holds up the devices' other calls meanwhile.
        group.prefetch_host_states()?;
        workers
    })?;
    keep_copies(weights, copies);
    // Decoding and quantizing on every core, the uploads one after another: these bytes were most of a start's wait after the reads.
    let threads = std::thread::available_parallelism().map_or(4, |count| count.get());
    let weights = &*weights;
    let convert = |upload_bytes: usize, columns: Option<gpu::Columns>, quantize: bool, narrow: bool, kind: u32, name: &String, within: u64|
                   -> Result<Vec<u8>, String> {
        // (the upload's bytes of the tensor, a part's rows or, with columns, a run of each row: whole blocks)
        let (bytes, _) = weights.raw(name, 0, None)?;
        let Some(source) = bytes.get(within as usize..within as usize + upload_bytes) else {
            return Err(format!("Straydog upload is not within its tensor: {name}"));
        };
        let gathered;
        let source = match columns {
            None => source,
            Some(columns) if columns.pitch > 0 && (source.len() as u64).is_multiple_of(columns.pitch)
                              && columns.first + columns.width <= columns.pitch => {
                let mut packed = vec![0u8; (source.len() as u64 / columns.pitch * columns.width) as usize];
                gpu::Columns { to_pitch: columns.width, ..columns }.gather(source, &mut packed);
                gathered = packed;
                &gathered[..]
            }
            Some(_) => return Err(format!("Straydog upload columns do not fit {name}")),
        };
        let tensor = weights.tensor(name)?;
        let elements = source.len() as u64 * tensor.elements() / tensor.bytes;
        if elements * tensor.bytes != source.len() as u64 * tensor.elements() {
            return Err(format!("Straydog upload is not whole blocks of {name}"));
        }
        if narrow {
            // (F32 values all of which are BF16 values: their high halves, Data::Narrow)
            return if kind == 0 { gpu::narrow_bf16(source, name) } else { Err(format!("Straydog narrows only F32: {name}")) };
        }
        let values = gpu::decode_vector(source, kind, elements as usize, name)?;
        Ok(if quantize { crate::formats::quantize_q8_0(&values) }
           else { values.iter().flat_map(|value| value.to_le_bytes()).collect() })
    };
    for batch in decodes.chunks(threads) {
        let converted: Vec<Result<Vec<u8>, String>> = std::thread::scope(|scope| {
            let running: Vec<_> = batch.iter().map(|(_, upload, kind, name, within)| {
                let (convert, upload_bytes, columns, quantize, narrow) = (&convert, upload.bytes, upload.columns, upload.quantize, upload.narrow);
                scope.spawn(move || convert(upload_bytes, columns, quantize, narrow, *kind, name, *within))
            }).collect();
            running.into_iter().map(|thread| thread.join().unwrap_or_else(|_| Err("a Straydog upload's conversion panicked".into()))).collect()
        });
        for ((device, upload, ..), bytes) in batch.iter().zip(converted) {
            group.backends[*device].write(upload, &bytes?)?;
        }
    }
    // Mark every completed deferred weight allocation as uploaded so in-place RDNA4 SoA repacking
    // (layer Q8_0 dense projections and Q8_0 output head) sees its exact GPU allocation size.
    for (device, uploads) in pending.iter().enumerate() {
        let mut marked = std::collections::HashSet::with_capacity(uploads.len());
        for upload in uploads {
            if marked.insert(upload.pointer as usize) {
                group.backends[device].mark_uploaded(upload.pointer)?;
            }
        }
    }
    Ok(())
}

/// [`load`] without GPUs: authenticate every chunk, keeping host copies of `keep`.
pub fn authenticate(weights: &mut Weights, keep: &[String], progress: Progress) -> Result<(), String> {
    let ranges = vec![Vec::new(); weights.file_count()];
    let kept: BTreeSet<String> = keep.iter().cloned().collect();
    let copies = read(weights, ranges, &kept, progress, |workers| Ok((0..workers).map(|_| Host).collect()))?;
    keep_copies(weights, copies);
    Ok(())
}

/// A reader's slot on a start that reads only placed pieces of checked files, and the most it reads at once.
const CHECKED_SLOT: usize = 16 << 20;

type Copies = Vec<(String, Mutex<Vec<u8>>)>;

/// Read every chunk into `ranges` and fresh host copies of `kept`, a worker per core.
fn read<W: Worker>(weights: &Weights, mut ranges: Vec<Vec<Range>>, kept: &BTreeSet<String>, progress: Progress,
                   workers: impl FnOnce(usize) -> Result<Vec<W>, String>) -> Result<Copies, String> {
    let mut copies = Vec::new();
    for name in kept {
        let tensor = weights.tensor(name)?;
        ranges[tensor.file].push((tensor.offset, tensor.bytes, Target::Host { copy: copies.len(), at: 0 }));
        copies.push((name.clone(), Mutex::new(vec![0u8; tensor.bytes as usize])));
    }
    crate::host::commit_note("host copies");
    let sources = sources(weights, &ranges)?;
    let chunks: usize = sources.iter().map(|source| source.pieces.len()).sum();
    let workers = workers(std::thread::available_parallelism().map_or(4, |count| count.get()).min(chunks).max(1))?;
    let to_read: u64 = sources.iter().map(|source| if source.pieces_only() {
        source.pieces.iter().flatten().map(|piece| piece.1 as u64).sum()
    } else {
        source.map.len() as u64
    }).sum();
    crate::host::commit_note("readers");
    progress("load", 0, to_read);
    stream(&sources, workers, &copies, to_read, progress)?;
    Ok(copies)
}

fn keep_copies(weights: &mut Weights, copies: Copies) {
    for (name, copy) in copies {
        weights.keep(name, copy.into_inner().unwrap());
    }
    weights.set_authenticated();
}

/// What a reader does with its slot and with the verified pieces bound for a device.
trait Worker: Send {
    fn start(&mut self, slot: &Buffer) -> Result<(), String>;
    fn fill(&self, device: usize, upload: &Pending, offset: u64, bytes: &[u8]) -> Result<(), String>;
}

/// A reader filling device allocations: a filler per device, DMA from its page-locked slot.
struct Devices<'a> {
    fillers: Vec<Filler<'a>>,
    lock: Option<PageLock>,
}

impl Worker for Devices<'_> {
    fn start(&mut self, slot: &Buffer) -> Result<(), String> {
        self.lock = Some(PageLock::new(slot.as_slice())?);
        Ok(())
    }

    fn fill(&self, device: usize, upload: &Pending, offset: u64, bytes: &[u8]) -> Result<(), String> {
        self.fillers[device].fill(upload, offset, bytes)
    }
}

/// A reader without devices (authentication only).
struct Host;

impl Worker for Host {
    fn start(&mut self, _slot: &Buffer) -> Result<(), String> {
        Ok(())
    }

    fn fill(&self, _device: usize, _upload: &Pending, _offset: u64, _bytes: &[u8]) -> Result<(), String> {
        Err("Straydog has no device to fill".into())
    }
}

/// Check a whole file against chunk digests, reading it as loading does (past the page cache
/// where it is not cached), on every core.
pub fn verify_file(name: &str, file: &File, digests: &[String]) -> Result<(), String> {
    // SAFETY: a read-only mapping, used here only to probe the page cache.
    let map = unsafe { memmap2::Mmap::map(file) }.map_err(|exc| exc.to_string())?;
    let chunks = (map.len() as u64).div_ceil(CHUNK_BYTES) as usize;
    if digests.len() != chunks {
        return Err(format!("Straydog chunk digests do not match {name}"));
    }
    let direct = storage::direct(file);
    let source = Source { name, file, concurrent: storage::concurrent(file), direct, map: &map, digests, mapped: vec![false; chunks],
                          pieces: vec![Vec::new(); chunks], checked: None };
    let workers = std::thread::available_parallelism().map_or(4, |count| count.get()).min(chunks).max(1);
    stream(std::slice::from_ref(&source), (0..workers).map(|_| Host).collect(), &[], map.len() as u64, &|_, _, _| {})
}

impl Source<'_> {
    /// Whether only the bytes placed are read: a file checked whole and unchanged since (`checked`), or one no release pins (no chunk
    /// hashes, bundle::LOCAL), which nothing checks; the others are read whole, chunk by chunk, each hashed.
    fn pieces_only(&self) -> bool {
        self.checked.is_some() || self.digests.is_empty()
    }
}

/// Each file's chunks with the targets of their ranges.
fn sources<'a>(weights: &'a Weights, ranges: &[Vec<Range>]) -> Result<Vec<Source<'a>>, String> {
    let files = weights.files_to_read();
    if ranges[files.len()..].iter().any(|ranges| !ranges.is_empty()) {
        return Err("Straydog places weights of the drafter it dropped".into());
    }
    let total = files.iter().map(|(_, _, map, _)| map.len() as u64).sum();
    let bypass = bypass_cache(total, weights.host_memory_bytes);
    let mut sources = Vec::new();
    let checked: Vec<_> = (0..files.len()).map(|file| weights.verifier_of(file).filter(|_| weights.file_checked(file))).collect();
    for (index, (name, file, map, digests)) in files.into_iter().enumerate() {
        let chunks = (map.len() as u64).div_ceil(CHUNK_BYTES) as usize;
        // (none for a file of a bundle no release pins, bundle::LOCAL: its chunks are read unchecked)
        if !digests.is_empty() && digests.len() != chunks {
            return Err(format!("Straydog chunk digests do not match {name}"));
        }
        let mut pieces = vec![Vec::new(); chunks];
        for &(offset, length, target) in &ranges[index] {
            let mut done = 0;
            while done < length {
                let at = offset + done;
                let (chunk, within) = ((at / CHUNK_BYTES) as usize, at % CHUNK_BYTES);
                let part = (CHUNK_BYTES - within).min(length - done);
                let target = match target {
                    Target::Device { device, upload, .. } => Target::Device { device, upload, at: done },
                    Target::Host { copy, .. } => Target::Host { copy, at: done as usize },
                };
                pieces[chunk].push((within as usize, part as usize, target));
                done += part;
            }
        }
        // Tensors no range reads stay mapped: the chunks they touch go through the page cache.
        let mut mapped = vec![false; chunks];
        for (offset, length) in weights.tensor_ranges(index) {
            let read = ranges[index].iter().any(|&(start, bytes, _)| start < offset + length && offset < start + bytes);
            if !read && length > 0 {
                mapped[(offset / CHUNK_BYTES) as usize..=((offset + length - 1) / CHUNK_BYTES) as usize].fill(true);
            }
        }
        let direct = if bypass { storage::direct(file) } else { None };
        sources.push(Source { name, file, concurrent: storage::concurrent(file), direct, map, digests, mapped, pieces,
                              checked: checked[index].map(|verifier| &**verifier) });
    }
    Ok(sources)
}

/// Read, verify and deliver every chunk of `sources`, each worker taking the next chunk: first
/// those with nothing for the GPUs (the host K/V page-locking meanwhile holds up the devices'
/// copies, see `Backend::prefetch_host_states`), then the rest, each in file order.
fn stream<W: Worker>(sources: &[Source], workers: Vec<W>, copies: &[(String, Mutex<Vec<u8>>)], total: u64,
                     progress: Progress) -> Result<(), String> {
    let mut chunks: Vec<(usize, usize)> = sources
        .iter()
        .enumerate()
        .flat_map(|(source, file)| (0..file.pieces.len()).map(move |chunk| (source, chunk)))
        .filter(|&(source, chunk)| !sources[source].pieces_only() || !sources[source].pieces[chunk].is_empty())
        .collect();
    chunks.sort_by_key(|&(source, chunk)| {
        sources[source].pieces[chunk].iter().any(|piece| matches!(piece.2, Target::Device { .. }))
    });
    let (next, done, failed) = (AtomicUsize::new(0), AtomicU64::new(0), AtomicBool::new(false));
    let failure: Mutex<Option<String>> = Mutex::new(None);
    let count = |bytes: u64| progress("load", done.fetch_add(bytes, Ordering::Relaxed) + bytes, total);
    // (a start of checked files reads a few GiB piece by piece: a chunk's slot a thread is 4 GiB of commit on sixteen threads)
    let slot_bytes = if sources.iter().all(|source| source.pieces_only()) { CHECKED_SLOT } else { CHUNK_BYTES as usize };
    std::thread::scope(|scope| {
        for mut worker in workers {
            let (chunks, next, failed, failure, count) = (&chunks, &next, &failed, &failure, &count);
            scope.spawn(move || {
                let mut slot = Buffer::new(slot_bytes);
                let result = worker.start(&slot).and_then(|()| {
                    while let Some(&(source, chunk)) = chunks.get(next.fetch_add(1, Ordering::Relaxed)) {
                        if failed.load(Ordering::Relaxed) {
                            break;
                        }
                        let source = &sources[source];
                        // (checked whole at download and unchanged since, by design: a start only reads; hashing 58 GB here was 5 of its 7 parts;
                        //  or a file no release pins, which nothing checks)
                        if source.pieces_only() {
                            let base = chunk as u64 * CHUNK_BYTES;
                            for &(at, part, target) in &source.pieces[chunk] {
                                crate::digest::will_need(source.file, &[(base + at as u64, part as u64)]);
                                for from in (0..part).step_by(CHECKED_SLOT) {
                                    let piece = (part - from).min(CHECKED_SLOT);
                                    storage::read_into(source.reader(), base + (at + from) as u64, &mut slot, 0, piece, false)
                                        .map_err(|error| format!("{}: {error}", source.name))?;
                                    count(piece as u64);
                                    let bytes = &slot.as_slice()[..piece];
                                    match target {
                                        Target::Device { device, upload, at: offset } => worker.fill(device, &upload, offset + from as u64, bytes)?,
                                        Target::Host { copy, at: offset } => copies[copy].1.lock().unwrap()[offset + from..offset + from + piece].copy_from_slice(bytes),
                                    }
                                }
                            }
                            continue;
                        }
                        let length = read_chunk(source, chunk, &mut slot)?;
                        count(length as u64);
                        let bytes = &slot.as_slice()[..length];
                        for &(at, part, target) in &source.pieces[chunk] {
                            match target {
                                Target::Device { device, upload, at: offset } => {
                                    worker.fill(device, &upload, offset, &bytes[at..at + part])?
                                }
                                Target::Host { copy, at: offset } => {
                                    copies[copy].1.lock().unwrap()[offset..offset + part]
                                        .copy_from_slice(&bytes[at..at + part])
                                }
                            }
                        }
                    }
                    Ok(())
                });
                // The worker (its page lock) goes before the slot.
                drop(worker);
                if let Err(message) = result {
                    failed.store(true, Ordering::Relaxed);
                    failure.lock().unwrap().get_or_insert(message);
                }
            });
        }
    });
    failure.into_inner().unwrap().map_or(Ok(()), Err)
}

/// Read one chunk into `slot`, a piece at a time, hashing each piece as it arrives; check it
/// against the pinned digest. The chunk's length.
fn read_chunk(source: &Source, chunk: usize, slot: &mut Buffer) -> Result<usize, String> {
    let offset = chunk as u64 * CHUNK_BYTES;
    let length = CHUNK_BYTES.min(source.map.len() as u64 - offset) as usize;
    let cached = storage::resident(&source.map[offset as usize..offset as usize + length]) >= CACHED;
    let direct = source.direct.as_ref().filter(|_| !source.mapped[chunk] && !cached);
    if direct.is_none() && !cached {
        // Read ahead the whole chunk: one read waits on a 128 KiB read-ahead window at a time.
        crate::digest::will_need(source.file, &[(offset, length as u64)]);
    }
    let mut digest = Sha256::new();
    let mut done = 0;
    while done < length {
        let part = if direct.is_some() { PIECE } else { CACHED_PIECE }.min(length - done);
        storage::read_into(direct.unwrap_or(source.reader()), offset + done as u64, slot, done, part, direct.is_some())
            .map_err(|exc| format!("{}: {exc}", source.name))?;
        digest.update(&slot.as_slice()[done..done + part]);
        done += part;
    }
    // (an unpinned bundle's file, bundle::LOCAL, has no chunk hashes: read as it is)
    if !source.digests.is_empty() && format!("{:x}", digest.finalize()) != source.digests[chunk] {
        return Err(format!("{DIGEST_MISMATCH}{}", source.name));
    }
    Ok(length)
}
