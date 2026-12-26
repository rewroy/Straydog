//! One reusable authenticated host bank, read ahead while the preceding layer computes.
use std::fs::File;
use std::sync::Arc;
use std::thread::JoinHandle;

use crate::experts::{Reader, VerifiedRead, Verifier};
use crate::storage::{self, Buffer, ALIGN};
use crate::weights::Weights;

#[derive(Clone)]
struct Role {
    file: Arc<File>,
    /// The tensor's bytes in the weights' mapping (address, length): where its pages are looked up.
    mapped: (usize, usize),
    file_index: usize,
    offset: u64,
    length: usize,
    prefix: usize,
    bytes: usize,
    verifier: Verifier,
    /// Optional sorted disjoint ALIGN-rounded buffer-local `[start, end)` spans covering all kept experts.
    /// `None` means the entire `[0, length)` bank is active.
    kept_spans: Option<Vec<(usize, usize)>>,
}

#[derive(Clone)]
struct Plan {
    layer: usize,
    roles: [Role; 3],
    bytes: usize,
    /// Planned bytes actually read/copied across the three roles (smaller than `bytes` under hard expert pruning).
    read_bytes: usize,
    direct: bool,
}

/// Layers a direct pass found chunks of in memory and copied them from the mapping ([`split_resident`]), since the process began (for a
/// request's metrics).
pub(crate) static CACHED_LAYERS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// The bytes direct passes copied from the mapping ([`split_resident`]), since the process began (for a request's metrics).
pub(crate) static CACHED_BYTES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Whether a pass copies every layer's banks from the mapping by streaming stores, the pages staying in the working set ([`mapped_copies`]),
/// instead of reading what is not in it from the file.
pub(crate) static MAPPED_COPIES: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Whether a read has brought the banks into memory: one of [`WARMING_TOKENS`] new tokens or more ([`mapped_copies`]'s `warm`).
pub(crate) static WARM: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// The new tokens of a read that reads nearly every bank, after which the banks are in memory.
pub(crate) const WARMING_TOKENS: usize = 1800;

/// What the memory available leaves beside the banks for their pages to stay in the working set: the copies from the mapping are taken
/// from a first read on only where it has the banks and this much more ([`mapped_copies`]).
const MAPPED_MARGIN: u64 = 8 << 30;

/// The memory available under which the copies from the mapping stop and the reads of the file come back ([`mapped_copies`]).
const MAPPED_FLOOR: u64 = 6 << 30;

/// Whether a prompt's experts are copied from the mapping (Windows): decided at the first read, from `available` and the `banks`, never
/// before one has read the banks into memory (`warm`), and not while the memory available is under [`MAPPED_FLOOR`].
pub(crate) fn mapped_copies(banks: u64, available: u64, warm: bool) -> bool {
    use std::sync::atomic::{AtomicU8, Ordering};
    static ROOM: AtomicU8 = AtomicU8::new(0);
    if ROOM.load(Ordering::Relaxed) == 0 {
        let room = available >= banks.saturating_add(MAPPED_MARGIN);
        ROOM.store(if room { 1 } else { 2 }, Ordering::Relaxed);
        eprintln!("Straydog bank copies: {} (banks {:.1} GiB, {:.1} GiB available)", if room { "from the mapping after a first read" } else { "read from the files" },
                  banks as f64 / (1u64 << 30) as f64, available as f64 / (1u64 << 30) as f64);
    }
    cfg!(windows) && ROOM.load(Ordering::Relaxed) == 1 && warm && available >= MAPPED_FLOOR
}

/// `source` into `target` by streaming stores where the native library is linked, else by a plain copy.
fn copy_streaming(target: &mut [u8], source: &[u8]) {
    #[cfg(feature = "gpu")]
    {
        // SAFETY: two slices of the same length, the target writable; the call reads and writes only them.
        if unsafe { straydog_gpu::ffi::sd_stream_copy(target.as_mut_ptr(), source.as_ptr(), target.len() as u64) } == 0 {
            return;
        }
    }
    target.copy_from_slice(source);
}

/// The most a copy or a read of a layer's chunks takes at once ([`split_resident`]): the readers' piece.
const RESIDENT_PIECE: usize = 32 << 20;

/// The threads one read ahead copies its layer's chunks from the mapping and checks them on.
const RESIDENT_COPIERS: usize = 4;

/// The unit a direct pass looks a layer's pages up in: a unit is in memory where all its pages are. On an RTX 5070 Ti PC a second request
/// found 18.9 GB of the 42.3 GB of banks whole in units of 64 KiB, 6.05 in units of 1 MiB, none in pieces of 32 MiB (the pages the reply's
/// experts touched lie all through the layers).
const RESIDENT_UNIT: usize = 64 << 10;

/// What a read of the drive costs beside its bytes, and its bytes' rate: the PC's drive serves ~6,500 requests a second whatever their
/// size (5.1 GB/s for pieces of 32 MiB, 4.3 for pieces of 4), Linux's NVMe is bound by its bandwidth. And the rate of a copy from the mapping
/// with its check, on its threads.
const READ_SECONDS: f64 = if cfg!(windows) { 1.0 / 6500.0 } else { 1.0 / 50_000.0 };
const DRIVE_RATE: f64 = if cfg!(windows) { 5.1e9 } else { 6.0e9 };
const COPY_RATE: f64 = 20e9;

/// Whether a piece of `piece` bytes with `holes` runs of units not in memory (`hole_bytes` of them) is better read hole by hole, the rest
/// copied from the mapping, than read whole from the drive (`read_seconds` a read beside its bytes at `rate`): a piece nine tenths in memory
/// reads its few holes, one half in memory in many small holes one read of the whole (the PC's drive gives a read of 256 KiB at ~1.7 GB/s).
fn split_pays(holes: usize, hole_bytes: usize, piece: usize, read_seconds: f64, rate: f64) -> bool {
    let resident = piece.saturating_sub(hole_bytes);
    resident > 0 && holes as f64 * read_seconds + hole_bytes as f64 / rate + resident as f64 / COPY_RATE < read_seconds + piece as f64 / rate
}

/// The thread each of pieces of `lengths` bytes goes to of `threads`: the longest first, each to the thread with the fewest bytes so far,
/// so that a run of 32 MiB beside runs of 1 MiB does not leave one thread a whole share more than the others.
fn deal_by_bytes(lengths: &[usize], threads: usize) -> Vec<usize> {
    let mut order: Vec<usize> = (0..lengths.len()).collect();
    order.sort_by_key(|&index| std::cmp::Reverse(lengths[index]));
    let (mut loads, mut dealt) = (vec![0usize; threads.max(1)], vec![0usize; lengths.len()]);
    for index in order {
        let thread = (0..loads.len()).min_by_key(|&thread| loads[thread]).unwrap_or(0);
        loads[thread] += lengths[index];
        dealt[index] = thread;
    }
    dealt
}

/// A run of a layer's chunks copied from the mapping: its first byte there, the copy's bytes, its file offset, the file and how it is checked.
type MappedPiece<'a> = (usize, &'a mut [u8], u64, usize, Verifier);

/// The runs of a span of `total` bytes in [`RESIDENT_UNIT`]s, each (start, bytes, whether in memory) and at most [`RESIDENT_PIECE`]: a unit
/// is in memory where all its `pages` are (one a page from the span's start), and none past `mapped` bytes (the tensor's end in the mapping).
fn resident_runs(total: usize, mapped: usize, pages: &[bool]) -> Vec<(usize, usize, bool)> {
    let unit_in = |at: usize| {
        let end = (at + RESIDENT_UNIT).min(total);
        end <= mapped && pages.get(at / ALIGN..end.div_ceil(ALIGN)).is_some_and(|unit| unit.iter().all(|page| *page))
    };
    let mut runs = Vec::new();
    let mut piece_at = 0usize;
    while piece_at < total {
        let piece_end = (piece_at + RESIDENT_PIECE).min(total);
        // (the piece's runs of units in memory and not, then whether reading only its holes pays: split_pays)
        let mut units = Vec::new();
        let mut at = piece_at;
        while at < piece_end {
            let kind = unit_in(at);
            let mut len = 0usize;
            while at + len < piece_end && unit_in(at + len) == kind {
                len += RESIDENT_UNIT.min(piece_end - at - len);
            }
            units.push((at, len, kind));
            at += len;
        }
        let (holes, hole_bytes) = units.iter().filter(|unit| !unit.2).fold((0, 0), |(count, bytes), unit| (count + 1, bytes + unit.1));
        if split_pays(holes, hole_bytes, piece_end - piece_at, READ_SECONDS, DRIVE_RATE) { runs.extend(units); } else { runs.push((piece_at, piece_end - piece_at, false)); }
        piece_at = piece_end;
    }
    runs
}

/// A role's span split into runs ([`resident_runs`]): those in memory to `copies`, the others to `reads` (around the cache, as a direct pass
/// reads). Returns the bytes to be copied.
fn split_resident<'a>(role: &Role, target: &'a mut [u8], reads: &mut Vec<VerifiedRead<'a>>, copies: &mut Vec<MappedPiece<'a>>, all: bool) -> usize {
    let total = target.len();
    // (the span's first byte in the mapping: the prefix before the tensor is the same file's, which the mapping holds too; the span's
    // aligned end past the tensor is looked up no further than the tensor's end)
    let base = role.mapped.0.wrapping_sub(role.prefix);
    let mapped = (role.prefix + role.mapped.1).min(total);
    // SAFETY: inside the file's mapping, which outlives the pass; only its pages' state is asked.
    // (`all`: every page taken as in memory, the copies from the mapping faulting in what is not: MAPPED_COPIES)
    let pages = if all && role.mapped.0 != 0 { Some(vec![true; mapped.div_ceil(ALIGN)]) } else {
        (role.mapped.0 != 0).then(|| storage::resident_pages(unsafe { std::slice::from_raw_parts(base as *const u8, mapped) },
                                                              RESIDENT_UNIT)).flatten()
    };
    let Some(pages) = pages.filter(|pages| pages.iter().any(|page| *page)) else {
        reads.push(VerifiedRead { file: role.file.clone(), file_index: role.file_index, offset: role.offset, target, verifier: role.verifier.clone() });
        return 0;
    };
    let (mut rest, mut copied) = (target, 0usize);
    for (at, len, resident) in resident_runs(total, mapped, &pages) {
        let (piece, tail) = rest.split_at_mut(len);
        rest = tail;
        if resident {
            copies.push((base + at, piece, role.offset + at as u64, role.file_index, role.verifier.clone()));
            copied += len;
        } else {
            reads.push(VerifiedRead { file: role.file.clone(), file_index: role.file_index, offset: role.offset + at as u64, target: piece,
                                      verifier: role.verifier.clone() });
        }
    }
    copied
}

/// Copy `copies` from the mapping on [`RESIDENT_COPIERS`] threads, each run checked as a read's bytes are: in pieces of at most
/// [`RESIDENT_PIECE`], dealt by their bytes ([`deal_by_bytes`]).
fn copy_resident(copies: &mut [MappedPiece<'_>], streaming: bool) -> Result<(), String> {
    if copies.is_empty() { return Ok(()); }
    let mut pieces: Vec<MappedPiece<'_>> = Vec::new();
    for (source, piece, offset, file, verifier) in copies.iter_mut() {
        let (mut rest, mut at) = (&mut piece[..], 0usize);
        while !rest.is_empty() {
            let len = RESIDENT_PIECE.min(rest.len());
            let (head, tail) = std::mem::take(&mut rest).split_at_mut(len);
            pieces.push((*source + at, head, *offset + at as u64, *file, verifier.clone()));
            rest = tail;
            at += len;
        }
    }
    // (the copies from the mapping take a whole pass's banks, each checked: twice the threads, the checks' SHA-256 taking 2.0-2.6 GB/s a core)
    let threads = (if streaming { 2 * RESIDENT_COPIERS } else { RESIDENT_COPIERS }).min(pieces.len());
    let dealt = deal_by_bytes(&pieces.iter().map(|piece| piece.1.len()).collect::<Vec<_>>(), threads);
    let mut shares: Vec<Vec<MappedPiece<'_>>> = (0..threads).map(|_| Vec::new()).collect();
    for (piece, thread) in pieces.into_iter().zip(dealt) { shares[thread].push(piece); }
    std::thread::scope(|scope| {
        let workers: Vec<_> = shares.into_iter().map(|share| scope.spawn(move || -> Result<(), String> {
            for (source, piece, offset, file, verifier) in share {
                // SAFETY: split_resident took the run inside the file's mapping, which outlives the pass; read only.
                let from = unsafe { std::slice::from_raw_parts(source as *const u8, piece.len()) };
                if streaming { copy_streaming(piece, from); } else { piece.copy_from_slice(from); }
                verifier(file, offset, piece)?;
            }
            Ok(())
        })).collect();
        workers.into_iter().try_for_each(|worker| worker.join().unwrap_or_else(|_| Err("a bank copy panicked".into())))
    })
}

/// Maximum pruned gap between two consecutive SSD reads worth coalescing instead of issuing a second I/O request.
fn ssd_hole_merge_bytes(read_seconds: f64, drive_rate: f64) -> usize {
    let raw = (drive_rate * read_seconds) as usize;
    raw / ALIGN * ALIGN
}

/// Build sorted, disjoint, `ALIGN`-aligned (`verity::BLOCK == ALIGN == 4096`) buffer-local `[start, end)` spans
/// covering every expert where `allowed[e]` is true, then verify 100% coverage of every allowed expert.
fn kept_aligned_spans(prefix: usize, bytes: usize, length: usize, allowed: &[bool]) -> Result<Vec<(usize, usize)>, String> {
    if allowed.is_empty() || bytes == 0 || !bytes.is_multiple_of(allowed.len()) {
        return Err(format!("invalid layer bank pruning geometry (bytes {bytes}, experts {})", allowed.len()));
    }
    let per = bytes / allowed.len();
    let mut spans: Vec<(usize, usize)> = Vec::new();
    for (expert, &keep) in allowed.iter().enumerate() {
        if !keep {
            continue;
        }
        let start = prefix.checked_add(expert.checked_mul(per).ok_or("expert offset overflow")?).ok_or("expert start overflow")?;
        let end = start.checked_add(per).ok_or("expert end overflow")?;
        if end > length {
            return Err(format!("kept expert {expert} exceeds aligned bank length {length}"));
        }
        let rs = start / ALIGN * ALIGN;
        let re = end.div_ceil(ALIGN) * ALIGN;
        let re = re.min(length);
        if let Some(last) = spans.last_mut() {
            if rs <= last.1 {
                last.1 = last.1.max(re);
                continue;
            }
        }
        spans.push((rs, re));
    }
    if spans.is_empty() {
        return Err("layer bank active mask keeps zero experts".into());
    }
    // Fail-closed invariant: every allowed expert's exact byte range must lie inside one verified span.
    let mut cursor = 0usize;
    for (expert, &keep) in allowed.iter().enumerate() {
        if !keep {
            continue;
        }
        let start = prefix + expert * per;
        let end = start + per;
        while cursor < spans.len() && spans[cursor].1 <= start {
            cursor += 1;
        }
        if cursor >= spans.len() || spans[cursor].0 > start || spans[cursor].1 < end {
            return Err(format!("layer bank span plan failed coverage check for kept expert {expert}"));
        }
    }
    Ok(spans)
}

/// Coalesce consecutive SSD-only spans `(start, end, is_ram=false)` separated by at most `max_gap` bytes.
/// Never merges across a RAM-resident copy span (`is_ram=true`), so pruned holes between RAM-resident experts are never read from SSD.
fn merge_ssd_runs(runs: Vec<(usize, usize, bool)>, max_gap: usize) -> Vec<(usize, usize, bool)> {
    let mut merged: Vec<(usize, usize, bool)> = Vec::with_capacity(runs.len());
    for (start, end, is_ram) in runs {
        if end <= start {
            continue;
        }
        if !is_ram {
            if let Some(last) = merged.last_mut() {
                if !last.2 && start >= last.1 && start - last.1 <= max_gap {
                    last.1 = end;
                    continue;
                }
            }
        }
        merged.push((start, end, is_ram));
    }
    merged
}

/// Split `role` into RAM copies (`copies`) and SSD reads (`reads`), honoring `role.kept_spans` when set:
/// 1) classify each kept span independently into RAM vs SSD (`split_pays` denominator never includes pruned holes);
/// 2) merge small holes ONLY between consecutive SSD spans (never across RAM-resident spans);
/// 3) slice `target` once into disjoint `&mut [u8]` subranges.
fn split_kept_resident<'a>(role: &Role, target: &'a mut [u8], reads: &mut Vec<VerifiedRead<'a>>, copies: &mut Vec<MappedPiece<'a>>, all: bool) -> usize {
    let Some(kept_spans) = &role.kept_spans else {
        return split_resident(role, target, reads, copies, all);
    };
    let total = target.len();
    let base = role.mapped.0.wrapping_sub(role.prefix);
    let mapped_end = (role.prefix + role.mapped.1).min(total);
    let mut classified: Vec<(usize, usize, bool)> = Vec::new();
    for &(span_start, span_end) in kept_spans {
        let span_len = span_end - span_start;
        let span_mapped = mapped_end.saturating_sub(span_start).min(span_len);
        let pages = if all && role.mapped.0 != 0 {
            Some(vec![true; span_mapped.div_ceil(ALIGN)])
        } else if role.mapped.0 != 0 && span_mapped > 0 {
            // SAFETY: inside the file's mapping, which outlives the pass; read-only residency probe.
            storage::resident_pages(unsafe { std::slice::from_raw_parts((base + span_start) as *const u8, span_mapped) }, RESIDENT_UNIT)
        } else {
            None
        };
        if let Some(pages) = pages.filter(|pages| pages.iter().any(|p| *p)) {
            for (rel_at, len, is_ram) in resident_runs(span_len, span_mapped, &pages) {
                classified.push((span_start + rel_at, span_start + rel_at + len, is_ram));
            }
        } else {
            classified.push((span_start, span_end, false));
        }
    }
    let merged = merge_ssd_runs(classified, ssd_hole_merge_bytes(READ_SECONDS, DRIVE_RATE));
    let mut copied = 0usize;
    let mut cursor = 0usize;
    let mut rest = target;
    for (start, end, is_ram) in merged {
        let skip = start - cursor;
        let (_, after_skip) = rest.split_at_mut(skip);
        let len = end - start;
        let (piece, tail) = after_skip.split_at_mut(len);
        rest = tail;
        cursor = end;
        if is_ram {
            copies.push((base + start, piece, role.offset + start as u64, role.file_index, role.verifier.clone()));
            copied += len;
        } else {
            reads.push(VerifiedRead {
                file: role.file.clone(),
                file_index: role.file_index,
                offset: role.offset + start as u64,
                target: piece,
                verifier: role.verifier.clone(),
            });
        }
    }
    copied
}

impl Plan {
    fn new(weights: &Weights, layer: usize, direct: bool, allowed: Option<&[bool]>) -> Option<Self> {
        let files = weights.files_to_read();
        // (a role whose file has no direct handle is read through the cache: the plan is then no direct one, and its pages go unasked)
        let around = std::cell::Cell::new(direct);
        let roles = ["gate", "up", "down"].map(|role| -> Option<Role> {
            let tensor = weights.tensor(&format!("blk.{layer}.ffn_{role}_exps.weight")).ok()?;
            let verifier = weights.verifier_of(tensor.file)?.clone();
            // (a file the start found as it was when it was last read through and checked against its pin, by its mark, is read unhashed
            // here as the start's load reads it: its blocks' SHA-256 took a 5,403-token first prompt 3.22-3.28 -> 2.82-2.86 s on one R9700
            // with its banks unlocked; a file without that mark keeps every block checked)
            let checked = weights.file_checked(tensor.file);
            // (`direct`: around the page cache, as the experts' own reads are, with their fallback through it where the working-set quota
            // refuses a direct read; else through it: [`BankReads`])
            let opened = files.get(tensor.file)?.1;
            let file = match direct.then(|| storage::direct(opened)).flatten() {
                Some(direct) => direct,
                None => { around.set(false); storage::reader(opened).ok()? }
            };
            let mapped = weights.raw(&format!("blk.{layer}.ffn_{role}_exps.weight"), 0, None).ok()
                .map_or((0, 0), |(bytes, _)| (bytes.as_ptr() as usize, bytes.len()));
            let prefix = (tensor.offset % ALIGN as u64) as usize;
            let bytes = usize::try_from(tensor.bytes).ok()?;
            let length = prefix.checked_add(bytes)?.checked_add(ALIGN - 1)? / ALIGN * ALIGN;
            // A pinned tree must cover the source tensor. The final rounded block
            // is zero-padded by Reader, then verified like every other block.
            if tensor.offset.checked_add(tensor.bytes)? > files[tensor.file].1.metadata().ok()?.len() { return None; }
            let kept_spans = match allowed {
                Some(mask) => Some(kept_aligned_spans(prefix, bytes, length, mask).ok()?),
                None => None,
            };
            let check: Verifier = if checked {
                drop(verifier);
                Arc::new(|_, _, _| Ok(()))
            } else {
                Arc::new(move |_, at, data| verifier.verify(at, data))
            };
            Some(Role { file: Arc::new(file), mapped, file_index: tensor.file, offset: tensor.offset - prefix as u64,
                        length, prefix, bytes, verifier: check, kept_spans })
        });
        let [Some(gate), Some(up), Some(down)] = roles else { return None };
        let bytes = gate.length.checked_add(up.length)?.checked_add(down.length)?;
        let read_bytes = [&gate, &up, &down]
            .iter()
            .map(|r| r.kept_spans.as_ref().map_or(r.length, |spans| spans.iter().map(|(s, e)| e - s).sum()))
            .sum();
        Some(Plan { layer, roles: [gate, up, down], bytes, read_bytes, direct: around.get() })
    }

    fn read(self, reader: &Reader, mut buffer: Buffer) -> Result<Copy, String> {
        let _trace = crate::layer_trace::Span::new("bank_read", Some(self.layer), 0, 0, self.read_bytes as u64);
        // (a direct plan takes the chunks of its layer that are in memory from the mapping: the pages a reply's experts touched or the bank
        // read back after it brought in, not from the drive again; checked as every read is)
        let mapped = MAPPED_COPIES.load(std::sync::atomic::Ordering::Relaxed);
        let resident = self.direct || mapped;
        let mut tail = &mut buffer.as_mut_slice()[..self.bytes];
        if !resident {
            let max_gap = ssd_hole_merge_bytes(READ_SECONDS, DRIVE_RATE);
            let mut ranges = Vec::new();
            for role in &self.roles {
                let (target, remaining) = tail.split_at_mut(role.length);
                tail = remaining;
                if let Some(spans) = &role.kept_spans {
                    let merged = merge_ssd_runs(spans.iter().map(|&(s, e)| (s, e, false)).collect(), max_gap);
                    let mut cursor = 0usize;
                    let mut rest = target;
                    for (start, end, _) in merged {
                        let (_, after_skip) = rest.split_at_mut(start - cursor);
                        let (piece, next) = after_skip.split_at_mut(end - start);
                        rest = next;
                        cursor = end;
                        ranges.push(VerifiedRead {
                            file: role.file.clone(),
                            file_index: role.file_index,
                            offset: role.offset + start as u64,
                            target: piece,
                            verifier: role.verifier.clone(),
                        });
                    }
                } else {
                    ranges.push(VerifiedRead { file: role.file.clone(), file_index: role.file_index, offset: role.offset, target, verifier: role.verifier.clone() });
                }
            }
            reader.read_verified(&mut ranges)?;
            drop(ranges);
            return Ok(Copy { plan: self, buffer });
        }
        // (each role's reads around the cache begin as soon as its pages are looked up, not after all three roles' look-ups; the chunks in
        // memory are copied once every role is looked up, beside the reads)
        let (mut copies, mut copied) = (Vec::new(), 0usize);
        std::thread::scope(|scope| -> Result<(), String> {
            let mut reads = Vec::new();
            for role in &self.roles {
                let (target, remaining) = std::mem::take(&mut tail).split_at_mut(role.length);
                tail = remaining;
                let mut ranges = Vec::new();
                copied += split_kept_resident(role, target, &mut ranges, &mut copies, mapped);
                if !ranges.is_empty() {
                    reads.push(scope.spawn(move || reader.read_verified(&mut ranges)));
                }
            }
            if copied > 0 {
                CACHED_LAYERS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                CACHED_BYTES.fetch_add(copied as u64, std::sync::atomic::Ordering::Relaxed);
            }
            let copied = copy_resident(&mut copies, mapped);
            for read in reads {
                read.join().unwrap_or_else(|_| Err("a bank read panicked".into()))?;
            }
            copied
        })?;
        drop(copies);
        Ok(Copy { plan: self, buffer })
    }
}

/// No mutable reference to these bytes is exposed until the synchronous native
/// bank load has finished every CPU gather and H2D copy.
pub(crate) struct Copy {
    plan: Plan,
    buffer: Buffer,
}

impl Copy {
    /// Its buffer, for a pass to read into again (the copy's bytes no longer read).
    pub(crate) fn into_buffer(self) -> Buffer {
        self.buffer
    }

    /// Its buffer, whole, to be held page-locked ([`crate::storage::Buffer::hold`]) where it is not yet.
    pub(crate) fn buffer_mut(&mut self) -> &mut Buffer {
        &mut self.buffer
    }

    pub(crate) fn sources(&self) -> [&[u8]; 3] {
        let mut base = 0;
        self.plan.roles.each_ref().map(|role| {
            let first = base + role.prefix;
            base += role.length;
            &self.buffer.as_slice()[first..first + role.bytes]
        })
    }
}

/// How a layer-order pass reads the banks it does not hold registered (STRAYDOG_LAYER_BANK_DIRECT): through the page cache (`0`), around
/// it (`1`), or around it only where the memory available could not keep them for the next pass (`auto`, the default). Through it,
/// a host whose memory keeps the banks reads them from memory on the next pass; where it does not keep them (an RTX 5070 Ti PC with 64 GB,
/// UD-IQ2_XS at 9 GiB: 33 GB off the drive for a 32K read at some 3.4 GB/s), each pass reads the drive again, which direct reads with deep
/// queues may read faster.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BankReads { Cached, Direct, Auto }

fn bank_reads_named(value: Option<&str>) -> BankReads {
    match value.map(str::trim) {
        Some("1") => BankReads::Direct,
        Some("0") => BankReads::Cached,
        _ => BankReads::Auto,
    }
}

fn bank_reads() -> BankReads {
    static READS: std::sync::OnceLock<BankReads> = std::sync::OnceLock::new();
    *READS.get_or_init(|| bank_reads_named(std::env::var("STRAYDOG_LAYER_BANK_DIRECT").ok().as_deref()))
}

/// Whether a pass reads around the page cache: `reads`, and for `Auto` whether the `unregistered` bytes it reads again each pass exceed
/// the memory `available` to keep them.
fn reads_direct(reads: BankReads, unregistered: u64, available: u64) -> bool {
    match reads {
        BankReads::Cached => false,
        BankReads::Direct => true,
        BankReads::Auto => unregistered > available,
    }
}

/// Whether `leaves` bytes of tree leaf levels fit the read-ahead `room` beside a first copy of `copy` bytes and its margin, and leave a second copy
/// its room where the room holds two (`second`: the pass may read ahead into more than one): none to keep, nothing to fit. The second copy comes
/// first: on an RTX 5070 Ti PC with the commit left at 3.6-4.2 GiB when a request came, the leaf levels (565 MiB) taken before it left a 2,076-token
/// pass one copy in 6 of 16 requests, its reads no longer beside its compute (bank waits 2.0 -> 7.7 s, prefill 7.97-8.42 -> 11.53-11.89 s).
/// Whether a pass keeps the trees' leaf levels at all where they fit ([`leaves_fit`]): not on Windows, where keeping 565 MiB of commit
/// can crowd out the second read-ahead buffer; on Linux they are kept.
const TREE_LEAVES_KEPT: bool = !cfg!(windows);

fn leaves_fit(leaves: u64, copy: u64, room: u64, second: bool) -> bool {
    let two = copy.saturating_mul(2).saturating_add(FIRST_COPIES_MARGIN);
    leaves > 0 && leaves.saturating_add(copy).saturating_add(FIRST_COPIES_MARGIN) <= room
        && (!second || room < two || leaves.saturating_add(two) <= room)
}

/// The layers' reads a pass keeps ahead of the layer it loads at most: each holds one layer's checked copy (some 0.86 GB for UD-IQ2_XS).
/// One read ahead left the drive idle while the GPU computed a layer it held registered, and a layer's read began only once the layer
/// before it had gone up: an RTX 5070 Ti PC (64 GB, UD-IQ2_XS at 9 GiB, 19 of 48 layers registered) read a 32K prompt's 24.4 GB at 1.16 GB/s
/// on average in its 20.5 s, its drive (7 GB/s class) and CPU far from their limits, the GPU waiting for the next layer for 44% of a pass.
const READS_AHEAD: usize = 4;
/// The memory the first two copies keep beside them ([`Prefetch::new`]; more copies keep a GiB).
pub(crate) const FIRST_COPIES_MARGIN: u64 = 1 << 28;

pub(crate) struct Prefetch {
    plans: Vec<Option<Plan>>,
    reader: Arc<Reader>,
    buffers: usize,
    direct: bool,
    /// What the choice around or through the page cache was made of: the bytes the pass reads from the files (the layers not registered)
    /// and the memory available then ([`reads_direct`]).
    reread: u64,
    available: u64,
    /// Buffers no read holds, each of [`Plan::bytes`] of the largest layer.
    free: Vec<Buffer>,
    /// Buffers the memory allowed that are not made yet: each is made, and zeroed, by the first read that takes it, on that read's thread.
    unmade: usize,
    /// The bytes of each buffer.
    bytes: usize,
    /// The reads under way, in layer order.
    pending: std::collections::VecDeque<(usize, JoinHandle<Result<Copy, String>>)>,
    /// The next layer a read ahead may start at.
    next: usize,
    /// The model's layers registered in place, which are read from the mapping instead.
    registered: Arc<crate::banks::Registered>,
}

impl Prefetch {
    /// Up to [`READS_AHEAD`] layers' anonymous copies, each only while the memory available (and on Windows the commit left: `read_ahead_room`)
    /// keeps a GiB beside them all (the first two, a quarter of one). Under pressure,
    /// or without a pinned tree, retain the existing authenticated mapping path instead.
    /// `kept`: buffers an earlier pass left ([`Prefetch::into_buffers`]), taken first (no allocation, no zeroing, no first-touch faults)
    /// and counted as room this pass already holds; those too small for this pass's largest layer, or past the buffers it takes, go.
    pub(crate) fn new(weights: &Weights, layers: usize, registered: Arc<crate::banks::Registered>, kept: Vec<Buffer>,
                      allowed_per_layer: Option<&[Option<Vec<bool>>]>) -> Option<Self> {
        let mask_of = |layer: usize| allowed_per_layer.and_then(|list| list.get(layer)).and_then(|m| m.as_deref());
        // (the bytes of the layers not registered now, which this pass reads from the file: whether to read them around the page cache)
        let unregistered: u64 = (0..layers).filter(|layer| !registered.is_registered(*layer))
            .filter_map(|layer| Plan::new(weights, layer, false, mask_of(layer))).map(|plan| plan.read_bytes as u64).sum();
        let available_now = crate::host::prefetch_available_bytes();
        let direct = reads_direct(bank_reads(), unregistered, available_now);
        let plans: Vec<_> = (0..layers).map(|layer| Plan::new(weights, layer, direct, mask_of(layer))).collect();
        let bytes = plans.iter().flatten().map(|plan| plan.bytes).max()?;
        let room = crate::host::read_ahead_room();
        // The trees' leaf levels of the files the copies come from, kept whole once, where they fit the room beside a first copy: the copies'
        // checks then take no tree block from the trees' files and no lock between the readers, and the room left goes to the copies. Through
        // the bounded cache instead (4 GiB of a file's bytes), a 2,076-token pass on an RTX 5070 Ti PC that could lock no layer of UD-IQ2_XS took
        // some 80,000 tree blocks again, its readers' checks 162 s summed for 42 GB; with the leaf levels kept (565 MiB) 19 s, the drive the limit.
        let mut files: Vec<usize> = plans.iter().flatten().filter(|plan| !registered.is_registered(plan.layer))
            .flat_map(|plan| plan.roles.iter().map(|role| role.file_index)).collect();
        files.sort_unstable();
        files.dedup();
        // They are kept on a thread of their own, beside the pass's first reads, whose checks take the bounded cache until each level is
        // kept: kept first, they held the first bank's read for 0.32-0.66 s (565 MiB on Linux, read, zeroed and checked), and a PC's pass
        // began with a 0.85 s wait. Their room is taken now, whether or not they are kept in the end.
        let leaves = weights.tree_leaves_to_keep(&files);
        let most = READS_AHEAD;
        // (buffers kept from the pass before are room this pass already holds; those too small for its largest layer go)
        let kept: Vec<Buffer> = kept.into_iter().filter(|buffer| buffer.len() >= bytes).collect();
        let kept_bytes: u64 = kept.iter().map(|buffer| buffer.capacity() as u64).sum();
        let keeping = TREE_LEAVES_KEPT && leaves_fit(leaves, bytes as u64, room + kept_bytes, most > 1) && {
            let verifiers = weights.tree_verifiers_to_keep(&files);
            std::thread::Builder::new().name("tree-leaves".into()).spawn(move || {
                let mut kept = 0u64;
                for verifier in verifiers {
                    // (a level that does not verify stays unkept: every read is still checked through the bounded cache)
                    kept += verifier.keep_level0(leaves.saturating_sub(kept)).unwrap_or(0);
                }
            }).is_ok()
        };
        // (the thread holds the verifiers it keeps, not the pass: it may outlive a short pass, which does not wait for it)
        let available = (room + kept_bytes).saturating_sub(if keeping { leaves } else { 0 });
        // (two buffers keep a quarter of a GiB beside them, the rest a GiB: with one, a layer's read begins only once the copy before it has
        // gone up, and a 90,000-token prompt on an RTX 5070 Ti PC took 39.1 s where it took 36.8 with two; a 95K prompt served after an 8K
        // and a 32K one got one in three of seven requests, 6 GiB free after them)
        let margin = |buffers: usize| if buffers < 2 { FIRST_COPIES_MARGIN } else { 1u64 << 30 };
        let mut buffers = 0;
        while buffers < most && (buffers as u64 + 1) * bytes as u64 + margin(buffers) <= available {
            buffers += 1;
        }
        if buffers == 0 { return None; }
        // (the first buffer is made here, the others by the reads that first take them, each zeroed on its read's thread while the first read
        // runs: all made and zeroed here, four of a layer's banks (867 MiB each, Qwen3.8 UD-IQ2_XS) held the pass's start 0.3-0.36 s on one
        // R9700 before its first read began; all made by their reads, zeroed at once, the first read began 0.24-0.29 s in)
        let mut free: Vec<Buffer> = kept.into_iter().take(buffers).collect();
        if free.is_empty() { free.push(Buffer::try_new(bytes)?); }
        let unmade = buffers - free.len();
        Some(Self { plans, reader: Reader::shared(), free, unmade, bytes, pending: std::collections::VecDeque::new(),
                    next: 0, registered, buffers, direct, reread: unregistered, available: available_now })
    }

    /// Where the reads stand when `layer` found none of its own (for the request's metrics): the layer, the read at the front, the next layer
    /// to read, and the buffers free.
    pub(crate) fn missed(&self, layer: usize) -> String {
        format!("layer {layer}: reading {:?}, next {}, {} free", self.pending.iter().map(|(at, _)| *at).collect::<Vec<_>>(), self.next, self.free.len())
    }

    /// The buffers the pass reads ahead into (at most [`READS_AHEAD`], as the memory available allowed), whether it reads around the page
    /// cache, and what that was chosen by (the bytes it reads from the files, the memory available then): for the request's metrics.
    pub(crate) fn shape(&self) -> (usize, bool, u64, u64) {
        (self.buffers, self.direct, self.reread, self.available)
    }

    /// Reads ahead from `layer` on, as far as the free buffers go: every layer not registered in place now and with a plan, in order
    /// (a layer whose banks are registered in place is read from the mapping, whose pages its locks keep: not from the file again).
    pub(crate) fn start(&mut self, layer: usize) {
        // (a pass's start, `start(0)` with the pass before read through: its reads go from the first layer again)
        if layer < self.next && self.pending.back().is_none_or(|(at, _)| *at < layer) { self.next = layer; }
        self.next = self.next.max(layer);
        while (!self.free.is_empty() || self.unmade > 0) && self.next < self.plans.len() {
            let at = self.next;
            self.next += 1;
            if self.registered.is_registered(at) || self.plans[at].is_none() { continue; }
            self.begin(at);
        }
    }

    /// Read `layer`'s banks now, registered or not: a layer whose registration was given up after [`Prefetch::start`] passed it by. Its checked
    /// copy, or None where no buffer is free or the layer has no plan (it is loaded as before).
    pub(crate) fn read_now(&mut self, layer: usize) -> Result<Option<Copy>, String> {
        if self.pending.front().is_some_and(|(at, _)| *at == layer) { return self.take(layer); }
        if self.free.is_empty() && self.unmade == 0 || self.plans.get(layer).cloned().flatten().is_none() { return Ok(None); }
        let Some(plan) = self.plans[layer].clone() else { return Ok(None) };
        let buffer = match self.free.pop() {
            Some(buffer) => buffer,
            None => match Buffer::try_new(self.bytes) {
                Some(buffer) => { self.unmade -= 1; buffer }
                None => return Ok(None),
            },
        };
        let copy = plan.read(&self.reader, buffer)?;
        Ok(Some(copy))
    }

    fn begin(&mut self, layer: usize) {
        let Some(plan) = self.plans.get(layer).cloned().flatten() else { return };
        let buffer = match self.free.pop() {
            Some(buffer) => Some(buffer),
            None if self.unmade > 0 => { self.unmade -= 1; None }
            None => return,
        };
        let (reader, bytes) = (self.reader.clone(), self.bytes);
        // A scoped copy owns its destination until the reader has drained every
        // job; Drop below joins the task on cancellation or any model error.
        let read = move || {
            // (a buffer not made yet is made here; where the memory is refused, the layer is loaded as before: UNMADE)
            let buffer = match buffer { Some(buffer) => buffer, None => Buffer::try_new(bytes).ok_or_else(|| UNMADE.to_string())? };
            plan.read(&reader, buffer)
        };
        match std::thread::Builder::new().name("straydog-layer-bank".into()).spawn(read) {
            Ok(task) => self.pending.push_back((layer, task)),
            // (no thread: the buffer went with the closure; the layer is loaded as before)
            Err(_) => {}
        }
    }

    /// `layer`'s checked copy if a read ahead holds it, None if none does (registered when the reads went past it). Reads ahead of layers
    /// before it, which the pass no longer loads, are joined and their buffers freed.
    pub(crate) fn take(&mut self, layer: usize) -> Result<Option<Copy>, String> {
        while let Some((at, _)) = self.pending.front() {
            if *at > layer { return Ok(None); }
            let (at, task) = self.pending.pop_front().expect("a read under way");
            let copy = match task.join().map_err(|_| "a layer bank reader panicked".to_string())? {
                Ok(copy) => copy,
                // (no buffer could be made for it: the layer is loaded as before, and the read ahead has one buffer fewer)
                Err(error) if error == UNMADE => {
                    if at == layer { return Ok(None); }
                    continue;
                }
                Err(error) => return Err(error),
            };
            if at == layer { return Ok(Some(copy)); }
            self.free.push(copy.buffer);
        }
        Ok(None)
    }

    pub(crate) fn recycle(&mut self, copy: Option<Copy>) {
        if let Some(copy) = copy { self.free.push(copy.buffer); }
    }

    /// The end of a pass that went through, its buffers kept for the next one: the reads still under way joined and their buffers taken
    /// with the free ones (an RTX 5070 Ti PC's next pass made its buffers again and faulted ~400,000 pages in for each, its first two
    /// layers' reads 0.77-0.85 s against 0.23-0.43).
    pub(crate) fn into_buffers(mut self) -> Vec<Buffer> {
        let mut buffers = std::mem::take(&mut self.free);
        while let Some((_, task)) = self.pending.pop_front() {
            if let Ok(Ok(copy)) = task.join() { buffers.push(copy.buffer); }
        }
        buffers
    }

    /// The end of a pass that went through: the reads still under way joined and the buffers freed on a thread of their own, GBs whose
    /// free held an RTX 5070 Ti PC's first token 200-246 ms; the thread to join before the memory is counted again, or None where it could
    /// not be made (then all is done here).
    pub(crate) fn let_go(self) -> Option<JoinHandle<()>> {
        std::thread::Builder::new().name("straydog-bank-free".into()).spawn(move || drop(self)).ok()
    }
}

/// A read ahead whose buffer could not be made (the memory refused): its layer is loaded as before.
const UNMADE: &str = "no memory for a layer bank's read-ahead buffer";

impl Drop for Prefetch {
    fn drop(&mut self) {
        while let Some((_, task)) = self.pending.pop_front() { let _ = task.join(); }
    }
}

#[cfg(test)]
mod resident_runs_tests {
    use super::{resident_runs, split_pays, RESIDENT_PIECE, RESIDENT_UNIT};
    use crate::storage::ALIGN;

    /// Decides: a unit is copied from the mapping only where all its pages are in memory and it ends inside the tensor; a piece's runs cover
    /// it once, in order; a piece in memory whole is copied, one with no pages known read whole.
    #[test]
    fn a_unit_is_copied_only_whole_and_inside_the_tensor() {
        const MIB: usize = 1 << 20;
        const UNIT: usize = RESIDENT_UNIT;
        // (3 MiB in, a unit with one page out, the rest in to 6.25 MiB where the tensor ends, the span 6.5 MiB)
        let total = 6 * MIB + MIB / 2;
        let mut pages = vec![true; total.div_ceil(ALIGN)];
        pages[3 * MIB / ALIGN + 7] = false;
        let runs = resident_runs(total, 6 * MIB + MIB / 4, &pages);
        assert_eq!(runs, vec![(0, 3 * MIB, true), (3 * MIB, UNIT, false), (3 * MIB + UNIT, 3 * MIB + MIB / 4 - UNIT, true),
                              (6 * MIB + MIB / 4, MIB / 4, false)]);
        let all = vec![true; (80 * MIB) / ALIGN];
        let runs = resident_runs(80 * MIB, 80 * MIB, &all);
        assert!(runs.iter().all(|run| run.1 <= RESIDENT_PIECE && run.2), "pieces of at most {RESIDENT_PIECE} bytes");
        assert_eq!(runs.iter().map(|run| run.1).sum::<usize>(), 80 * MIB, "the span covered once");
        assert!(runs.windows(2).all(|pair| pair[0].0 + pair[0].1 == pair[1].0), "in order, end to end");
        assert_eq!(resident_runs(2 * MIB, 2 * MIB, &[]), vec![(0, 2 * MIB, false)], "pages unknown: all read");
    }

    /// Decides: pieces are dealt by their bytes, the longest first to the least loaded thread: one of 32 MiB beside 33 of 1 MiB on four
    /// threads gives the 32 MiB one a thread of its own and the others 11 MiB each (dealt in turn, one would take 32 MiB and eight more),
    /// and every piece is dealt once.
    #[test]
    fn copies_are_dealt_by_their_bytes() {
        use super::deal_by_bytes;
        const MIB: usize = 1 << 20;
        let mut lengths = vec![MIB; 33];
        lengths.insert(4, 32 * MIB);
        let dealt = deal_by_bytes(&lengths, 4);
        assert_eq!(dealt.len(), lengths.len());
        let mut loads = [0usize; 4];
        for (length, thread) in lengths.iter().zip(&dealt) { loads[*thread] += length; }
        loads.sort_unstable();
        assert_eq!(loads, [11 * MIB, 11 * MIB, 11 * MIB, 32 * MIB]);
        assert_eq!(deal_by_bytes(&[], 4), Vec::<usize>::new());
        assert!(deal_by_bytes(&[MIB; 3], 8).iter().all(|thread| *thread < 8));
    }

    /// Decides: at the PC's drive (a read ~1/6,500 s beside its bytes at 5.1 GB/s), a 32 MiB piece nine tenths in memory in four holes
    /// reads its holes, one half in memory in 64 holes is read whole; at Linux's (bandwidth-bound) the half one reads its holes too; a piece
    /// with nothing in memory is always read whole.
    #[test]
    fn a_piece_reads_its_holes_only_where_that_costs_less_than_reading_it_whole() {
        const PIECE: usize = 32 << 20;
        let (pc, linux) = ((1.0 / 6500.0, 5.1e9), (1.0 / 50_000.0, 6.0e9));
        assert!(split_pays(4, PIECE / 10, PIECE, pc.0, pc.1));
        assert!(!split_pays(64, PIECE / 2, PIECE, pc.0, pc.1));
        assert!(split_pays(64, PIECE / 2, PIECE, linux.0, linux.1));
        assert!(!split_pays(1, PIECE, PIECE, pc.0, pc.1) && !split_pays(1, PIECE, PIECE, linux.0, linux.1));
    }
}

#[cfg(test)]
mod bank_reads_tests {
    use super::{bank_reads_named, leaves_fit, reads_direct, BankReads, FIRST_COPIES_MARGIN};

    /// Decides: a pass keeps the trees' leaf levels only where they fit the read-ahead room beside a first copy and its margin, and keeps
    /// none where there are none left to keep.
    #[test]
    fn the_leaf_levels_are_kept_only_beside_a_first_copy() {
        let (mib, copy) = (1u64 << 20, 860u64 << 20);
        for second in [false, true] {
            assert!(leaves_fit(565 * mib, copy, 565 * mib + copy + FIRST_COPIES_MARGIN, second));
            assert!(!leaves_fit(565 * mib, copy, 565 * mib + copy + FIRST_COPIES_MARGIN - 1, second));
            assert!(!leaves_fit(0, copy, u64::MAX, second));
            assert!(!leaves_fit(u64::MAX, copy, u64::MAX - 1, second));
        }
    }

    /// Decides: where the room holds a second copy, the leaf levels are kept only beside it too; where it holds one alone, or the pass reads
    /// ahead into one (STRAYDOG_LAYER_BANK_BUFFERS=1), beside the first.
    #[test]
    fn a_second_copy_takes_its_room_before_the_leaf_levels() {
        let (leaves, copy) = (565u64 << 20, 1060u64 << 20);
        let two = 2 * copy + FIRST_COPIES_MARGIN;
        assert!(!leaves_fit(leaves, copy, two, true), "two copies fit, the leaves beside them do not: the second copy");
        assert!(!leaves_fit(leaves, copy, two + leaves - 1, true));
        assert!(leaves_fit(leaves, copy, two + leaves, true), "both fit");
        assert!(leaves_fit(leaves, copy, two - 1, true), "one copy either way: the leaves beside it");
        assert!(leaves_fit(leaves, copy, two, false), "one copy wanted: the leaves beside it");
    }

    /// Decides: STRAYDOG_LAYER_BANK_DIRECT=1 reads around the page cache, =0 through it, and anything else (unset included) around it
    /// only where the bytes read again each pass exceed the memory available to keep them.
    #[test]
    fn the_variable_chooses_how_a_pass_reads_its_banks() {
        assert_eq!(bank_reads_named(None), BankReads::Auto);
        assert_eq!(bank_reads_named(Some("0")), BankReads::Cached);
        assert_eq!(bank_reads_named(Some("yes")), BankReads::Auto);
        assert_eq!(bank_reads_named(Some(" 1 ")), BankReads::Direct);
        assert_eq!(bank_reads_named(Some("auto")), BankReads::Auto);
        let gib = 1u64 << 30;
        assert!(!reads_direct(BankReads::Cached, 40 * gib, gib));
        assert!(reads_direct(BankReads::Direct, gib, 40 * gib));
        assert!(reads_direct(BankReads::Auto, 25 * gib, 20 * gib));
        assert!(!reads_direct(BankReads::Auto, 25 * gib, 30 * gib));
    }

    #[test]
    fn kept_spans_round_to_align_verify_coverage_and_merge_only_ssd_holes() {
        use super::{kept_aligned_spans, merge_ssd_runs, ssd_hole_merge_bytes};
        use crate::storage::ALIGN;
        const _: () = assert!(ALIGN == crate::verity::BLOCK);
        // 1. Outward rounding to ALIGN (= verity::BLOCK = 4096) with non-zero prefix and adjacent overlap merging.
        let prefix: usize = 1024;
        let per: usize = 524_800; // IQ2_S expert size (not a multiple of 4096 after prefix)
        let experts: usize = 8;
        let bytes: usize = per * experts;
        let length = (prefix + bytes).div_ceil(ALIGN) * ALIGN;
        let allowed = [true, false, true, true, false, false, false, true];
        let spans = kept_aligned_spans(prefix, bytes, length, &allowed).unwrap();
        assert_eq!(spans.len(), 3, "experts [0], [2..=3], [7] form 3 disjoint ALIGN-aligned spans");
        for &(s, e) in &spans {
            assert_eq!(s % ALIGN, 0);
            assert_eq!(e % ALIGN, 0);
            assert!(s < e && e <= length);
        }
        // Reject all-false mask or mismatched byte size.
        assert!(kept_aligned_spans(prefix, bytes, length, &[false; 8]).is_err());
        assert!(kept_aligned_spans(prefix, bytes + 1, length, &allowed).is_err());

        // 2. Hole merging happens ONLY between consecutive SSD spans, NEVER across a RAM-resident copy span!
        let win_gap = ssd_hole_merge_bytes(1.0 / 6500.0, 5.1e9); // ~784 KiB
        assert!((700_000..=800_000).contains(&win_gap), "unexpected Windows merge threshold: {win_gap}");
        // Case A: RAM(0..512K), pruned hole (512K..1024K), RAM(1024K..1536K) -> hole MUST NOT be merged or read from SSD!
        let ram_only = merge_ssd_runs(vec![(0, 512 << 10, true), (1024 << 10, 1536 << 10, true)], win_gap);
        assert_eq!(ram_only, vec![(0, 512 << 10, true), (1024 << 10, 1536 << 10, true)]);
        // Case B: SSD(0..512K), pruned 1-expert hole (450 KiB <= 784 KiB), SSD(962K..1474K) -> coalesced into 1 SSD read!
        let ssd_small = merge_ssd_runs(vec![(0, 512 << 10, false), ((512 + 450) << 10, (512 + 450 + 512) << 10, false)], win_gap);
        assert_eq!(ssd_small, vec![(0, (512 + 450 + 512) << 10, false)]);
        // Case C: SSD(0..900K), pruned 1-expert IQ4_NL hole (900 KiB > 784 KiB), SSD(1800K..2700K) -> kept split!
        let ssd_large = merge_ssd_runs(vec![(0, 900 << 10, false), (1800 << 10, 2700 << 10, false)], win_gap);
        assert_eq!(ssd_large, vec![(0, 900 << 10, false), (1800 << 10, 2700 << 10, false)]);
        // Case D: SSD(0..200K), RAM(200K..400K), SSD(400K..600K) -> RAM between two SSDs prevents merging!
        let interleaved = merge_ssd_runs(vec![(0, 200 << 10, false), (200 << 10, 400 << 10, true), (400 << 10, 600 << 10, false)], win_gap);
        assert_eq!(interleaved, vec![(0, 200 << 10, false), (200 << 10, 400 << 10, true), (400 << 10, 600 << 10, false)]);
    }
}
