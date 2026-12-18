//! Routed experts beyond VRAM (docs/DESIGN.md §10). A large mixture-of-experts model keeps its
//! experts in three tiers: slots in each device's VRAM, a bounded page-locked host tier, and the
//! model files, read directly (around the page cache, so nothing is cached twice). A decode token
//! of DeepSeek-V4.1 uses ~220 experts of ~10 MB; nine in ten are in VRAM, and the rest come from
//! the host tier at the bus's speed (0.4 ms each) or from the drive (~2 ms each, several at once).
//!
//! The two memory tiers hold different experts: the host tier takes what VRAM evicts, written back
//! over the bus's other direction, and gives up what it hands to VRAM. Measured on traced routes,
//! that halves the drive's reads against a host tier that keeps copies of what VRAM holds.
//!
//! Copies run on the device's upload and download streams beside compute ([`crate::transfer`]).
//! The compute stream waits only for the copies of the experts it uses next, so a later layer's
//! experts (predicted, or the next wave of a prompt's) arrive while this layer computes.
//! Drive reads are whole aligned 4 KiB blocks: the unit a Merkle tree over the file (fs-verity's
//! format) hashes, so a verifier checks each block between its read and its first use.

use std::collections::{BTreeSet, HashMap, VecDeque};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{channel, Receiver, Sender};
use std::sync::Arc;

use crate::gpu::{Backend, Result};
use crate::ops::Buffer;
use crate::storage::{self, ALIGN};
use crate::transfer::{self, Mark, Stream};


mod reader;
mod transfer_ops;
mod warm;
#[cfg(test)]
mod tests;

pub use reader::{hold_host_pinning, reader_totals, set_arena_limit, Columns, Layout, PinHold, Reader, Role, Verifier};
pub(crate) use reader::VerifiedRead;
#[allow(unused_imports)]
use reader::*;

pub use warm::{fit_warm, select, taken_up_to, HostSource};
#[allow(unused_imports)]
use warm::*;

/// The most VRAM slots a size class keeps free (its reserve).
const MAX_RESERVE: usize = 32;
/// VRAM slots a size class may keep free between requests besides its reserve: a prefill's first
/// two waves of 32 (DeviceExperts::make_room), its streamed experts emptied behind it.
const PASS_FREE: usize = 64;

/// The recency ranks a warm-up may give ([`DeviceExperts::rank_warm`]): below any a request touches.
pub const WARM_SPAN: u64 = 1 << 20;

/// A store's experts as (layer, expert), least recently used first: those in VRAM slots, and
/// those only in the host tier (see [`DeviceExperts::contents`]).
pub type Contents = (Vec<(usize, usize)>, Vec<(usize, usize)>);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Content {
    /// Drive reads in flight: this many chunks still to come.
    Reading(u32),
    /// Each role's blocks as read (see [`Layout::read_plan`]).
    Read,
    /// The VRAM slot's layout, written back from the device; usable after the download mark.
    Packed(Mark),
}

struct HostSlot {
    key: Option<Key>,
    content: Content,
    /// An upload from this slot: the slot is not reused before it completes.
    busy: Option<Mark>,
    used: u64,
    failed: Option<String>,
    /// The flag of the reads in flight into this slot.
    cancel: Arc<AtomicBool>,
    /// A chunk was skipped: the slot holds no expert once its reads land.
    skipped: bool,
    /// The VRAM slot that uploads this slot's expert once its reads land.
    waiter: Option<usize>,
    /// Its waiter uploads each chunk as it lands (an urgent fill's read), rather than the whole
    /// expert once every chunk is in; `head` chunks (gate and up) still to come, and whether a
    /// chunk's copy was queued.
    streamed: bool,
    head: u32,
    copied: bool,
    class: usize,
    /// Its arena in the class, and its offset there.
    arena: usize,
    at: usize,
    /// A warm-up's read: the place in the LRU order the expert takes once it lands (see
    /// [`DeviceExperts::rank_warm`]), else it lands as just used.
    rank: Option<u64>,
}

struct VramSlot {
    key: Option<Key>,
    /// The upload (and its stream) after this slot's fill, until known complete.
    ready: Option<(Stream, Mark)>,
    /// That upload's mark once its gate and up are in (down follows): see
    /// [`DeviceExperts::acquire_gate_up`].
    ready_first: Option<(Stream, Mark)>,
    /// Marks the slot's bytes must outlive: its last compute use, and a download from it.
    guards: [Option<Mark>; 2],
    /// A fill waiting for the drive: the host slot whose reads it uploads once they land.
    waiting: Option<usize>,
    used: u64,
    /// Filled by a prefetch and not yet acquired.
    speculative: bool,
    /// A warm-up's placement ([`DeviceExperts::warm`]): a guess as a prefetch is (a pass skips its
    /// layer's reads not yet started) but no prefetch of a request's, so not counted as one unused.
    warmed: bool,
    /// Acquired or requested since the last release: not evicted before it.
    held: bool,
    /// Filled and not yet released by the pass that took it: at that release it takes a place near the cold end of the LRU order
    /// ([`DeviceExperts::settle_touches`]).
    fresh: bool,
    /// Filled while a prefill streams its experts through ([`DeviceExperts::set_streaming`]): the
    /// host tier keeps its copy, and the release empties the slot without a write-back.
    streamed: bool,
    class: usize,
    /// A slot in a region lent to the store ([`DeviceExperts::lend`]): its bytes there (else its
    /// class's).
    place: Option<Buffer>,
    /// A lent slot its lender has back ([`DeviceExperts::reclaim`]): no expert goes in.
    taken_back: bool,
}

/// A slot of a region lent to the store: the region (in the order lent), where its bytes begin
/// there, and whether the lender has it back ([`DeviceExperts::reclaim_region`]).
#[derive(Clone, Copy)]
struct LentSlot {
    slot: usize,
    region: usize,
    offset: u64,
    out: bool,
}

/// The experts of one size (the layers whose experts take the same bytes): its VRAM slots and
/// host slots, each with a free list and an LRU order. A layer's share of the VRAM budget is the
/// same for every layer (each takes the same number of routes per token), so a class's share is its
/// layers' count (of the host tier: see host_shares); a slot is just its experts' size, not the
/// largest layer's (on DeepSeek-V4.1, whose experts take 7.6 to 12.1 MB, that holds ~15% fewer drive
/// reads per token).
struct Class {
    vram_bytes: u64,
    host_bytes: u64,
    vram: Buffer,
    first: usize,
    count: usize,
    /// Currently active (not taken_back) lent slots belonging to this class.
    lent_active: usize,
    /// Free slots, the longest free first: a fill takes the slot whose write-back (an evicted
    /// expert's, to the host tier) had the longest to finish, so its upload seldom waits for one.
    free: VecDeque<usize>,
    /// Slots holding an expert, by last use.
    lru: BTreeSet<(u64, usize)>,
    /// Free slots kept ahead of need, their experts written back meanwhile.
    reserve: usize,
    host_capacity: usize,
    per_arena: usize,
    arenas: Vec<storage::Buffer>,
    pinner: Option<Pinner>,
    hosts: usize,
    /// Emptied host slots, oldest first (their uploads finish in that order).
    host_free: VecDeque<usize>,
    /// Host slots holding a hot (allowed) expert (read or written back), by last use.
    host_lru: BTreeSet<(u64, usize)>,
    /// Host slots holding a cold (soft-penalized, `!allowed`) expert, by last use, strictly
    /// disjoint from `host_lru` / `copies` and capped at `cold_capacity` so repeated topic-local
    /// cold recalls hit host RAM without ever evicting the resident hot working set.
    cold_lru: BTreeSet<(u64, usize)>,
    /// Maximum host slots `cold_lru` may retain in this class (0 when `host_capacity == 0`).
    cold_capacity: usize,
    /// Number of routed layers sharing this size class (used to size `cold_capacity`).
    layers: usize,
    /// Total active (allowed) experts across `layers` for capacity planning (0 when unknown).
    active_experts: usize,
    /// Upper bound on cold (`!allowed`) experts across `layers` (`usize::MAX` when unknown).
    max_cold_experts: usize,
    /// Those of `host_lru` whose expert a VRAM slot holds too: its eviction writes nothing back,
    /// and a host slot needed comes from here first (the tier then still holds what it alone holds).
    copies: BTreeSet<(u64, usize)>,
    /// Copies to give up first, the best last ([`DeviceExperts::spare_copy`]), and the count of VRAM
    /// changes from which they may be looked for again.
    spare: Vec<usize>,
    spare_at: u64,
}

/// Adaptive cap on cold (`!allowed`) experts cached inside a class's existing host tier
/// (zero extra RAM allocation):
/// - Tight RAM (`vram_slots + host_capacity <= active_experts`): modest baseline
///   `min(16/layer, host_capacity / 8)` (reclaimed before hot `host_lru` whenever hot needs room).
/// - Surplus RAM (`vram_slots + host_capacity > active_experts`): expands into half of the pure
///   surplus beyond all active hot experts (preserving the other half for hot VRAM copies), capped
///   at `host_capacity / 4` and at `max_cold_experts`.
/// - Returns 0 when `host_capacity == 0` or `max_cold_experts == 0` (e.g. `--expert-keep` off).
pub(super) fn cold_capacity(
    host_capacity: usize,
    vram_slots: usize,
    layers: usize,
    active_experts: usize,
    max_cold_experts: usize,
) -> usize {
    if host_capacity == 0 || max_cold_experts == 0 {
        return 0;
    }
    let base_cap = layers.saturating_mul(16).min(host_capacity / 8);
    let surplus = if active_experts > 0 {
        vram_slots.saturating_add(host_capacity).saturating_sub(active_experts)
    } else {
        0
    };
    base_cap
        .max(surplus / 2)
        .min(host_capacity / 4)
        .min(max_cold_experts)
}

/// How deep from the cold end of a class's LRU order a newly filled expert goes in, in thousandths of the class's slots (0: as just
/// used; see `DeviceExperts::settle_touches`): 100 by default, or what [`set_probation`] set.
static PROBATION: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(100);

fn probation() -> usize {
    PROBATION.load(std::sync::atomic::Ordering::Relaxed)
}

/// The default LRFU half-life (times a class's slots of uses). Served on 2 x R9700 (UD-IQ2_XXS, Dogmind agent turns to 120K
/// tokens, 2026-11-20), the store with it missed 10.60% of decode and verify uses where an LRU of the same slots would have missed 11.12%
/// (six windows of 2^20 uses); the replay put 2 and 4 ahead of 1 and 16.
pub const LRFU_HALF_LIFE: f64 = 2.0;

pub fn set_probation(thousandths: usize) {
    PROBATION.store(thousandths.min(1000), std::sync::atomic::Ordering::Relaxed);
}

/// Counters since creation.
#[derive(Debug, Default, Clone, Copy)]
pub struct Counts {
    pub hits: u64,
    pub host_hits: u64,
    pub drive_reads: u64,
    /// Bytes queued for drive reads (whole blocks), a pass's and a prefetch's alike.
    pub drive_bytes: u64,
    pub writebacks: u64,
    /// Experts the host tier gave up for room, or VRAM did with no host slot to write them back to while a prefill streamed (read from
    /// the drive again on their next use), and of those, the ones given up while the tier was still below its budget (its arenas not yet
    /// pinned).
    pub host_drops: u64,
    pub host_drops_short: u64,
    pub prefetched: u64,
    /// Prefetched experts their layer then did not use.
    pub prefetch_unused: u64,
    /// Failed reads no pass waited for (dropped from both tiers; read again on their next use).
    pub failed_unwaited: u64,
    /// Seconds the host waited for drive reads.
    pub wait_seconds: f64,
    /// Seconds the host waited for a host slot's copy to finish before reusing it.
    pub slot_wait_seconds: f64,
    /// Seconds spent page-locking host tier arenas as the tier grew.
    pub pin_seconds: f64,
    /// Seconds inside acquire and prefetch, all told.
    pub store_seconds: f64,
    /// Requests or prefetches targeting an expert excluded by the active keep mask (must remain 0).
    pub pruned_accesses: u64,
}

impl std::ops::Add for Counts {
    type Output = Counts;

    /// Two stores' counters together (the devices of one engine).
    fn add(self, other: Counts) -> Counts {
        Counts {
            hits: self.hits + other.hits,
            host_hits: self.host_hits + other.host_hits,
            drive_reads: self.drive_reads + other.drive_reads,
            drive_bytes: self.drive_bytes + other.drive_bytes,
            writebacks: self.writebacks + other.writebacks,
            host_drops: self.host_drops + other.host_drops,
            host_drops_short: self.host_drops_short + other.host_drops_short,
            prefetched: self.prefetched + other.prefetched,
            prefetch_unused: self.prefetch_unused + other.prefetch_unused,
            failed_unwaited: self.failed_unwaited + other.failed_unwaited,
            wait_seconds: self.wait_seconds + other.wait_seconds,
            slot_wait_seconds: self.slot_wait_seconds + other.slot_wait_seconds,
            pin_seconds: self.pin_seconds + other.pin_seconds,
            store_seconds: self.store_seconds + other.store_seconds,
            pruned_accesses: self.pruned_accesses + other.pruned_accesses,
        }
    }
}

/// An upload whose gate and up are queued and whose down is not yet: the bytes after `at`.
struct Tail {
    slot: usize,
    host: usize,
    stream: Stream,
    at: u64,
}

/// One device's expert slots, and its share of the host tier.
pub struct DeviceExperts {
    /// While a request queues its misses: their downs wait in `tails` until every gate and up is
    /// queued (DS41_HEADS_FIRST=0: each expert whole in turn).
    deferring: bool,
    /// A prefill streams its experts through (see [`set_streaming`](Self::set_streaming)).
    streaming: bool,
    /// The layer a streaming prefill takes its experts for (its pass has done the layers below it).
    stream_layer: u32,
    /// The clock when that pass took its first layer (a prompt of several passes takes layer 0 again).
    pass_clock: u64,
    /// A host slot needed takes the copy of an expert that stays in VRAM before the oldest copy
    /// ([`spare_copy`](Self::spare_copy)).
    spare_copies: bool,
    /// This store's own probation depth ([`set_probation`](Self::set_probation)); None: the process's ([`probation`]).
    probation: Option<usize>,
    tails: Vec<Tail>,
    /// The experts a begun request still fills, and the read chunk it fills them with
    /// ([`request_begin`](Self::request_begin)).
    unfilled: VecDeque<Key>,
    unfilled_chunk: u64,
    layout: Arc<Layout>,
    reader: Arc<Reader>,
    classes: Vec<Class>,
    /// Per layer: its class.
    class_of: Vec<Option<usize>>,
    slots: Vec<VramSlot>,
    map: HashMap<Key, usize>,
    host: Vec<HostSlot>,
    host_map: HashMap<Key, usize>,
    done_tx: Sender<(usize, Chunk, Landed)>,
    done_rx: Receiver<(usize, Chunk, Landed)>,
    clock: u64,
    /// Slots acquired since the last release, kept from eviction until then.
    in_use: Vec<usize>,
    /// Held slots and their places in the LRU order, not moved there yet ([`hold`](Self::hold)).
    touched: Vec<(usize, u64)>,
    /// Experts [`request`](Self::request)ed for the next acquire: already counted.
    requested: Vec<Key>,
    /// Per layer: slots a prefetch filled and no acquire of that layer has taken yet.
    speculative: HashMap<u32, Vec<usize>>,
    /// Host slots with reads in flight.
    reading: usize,
    counts: Counts,
    settled: bool,
    /// Changes to which experts VRAM slots hold and which of them are ready (see
    /// [`vram_generation`](Self::vram_generation)).
    vram_changes: u64,
    /// The slots of the regions lent to the store, each region's from its start, and how many
    /// regions there are.
    lent: Vec<LentSlot>,
    regions: usize,
    /// Slots acquired with only their gate and up waited for ([`acquire_gate_up`](Self::acquire_gate_up)).
    rest: Vec<usize>,
    /// How many passes (decode and verify; a prefill's streamed layers take nearly every expert
    /// whatever its prompt) used each expert since the start or [`clear_uses`](Self::clear_uses).
    uses: HashMap<Key, u32>,
    /// The LRU places of a warm-up's coming placements ([`rank_warm`](Self::rank_warm)), and the
    /// clock value they count from.
    warm_ranks: HashMap<Key, u64>,
    warm_origin: Option<u64>,
    /// The uses of passes of a few rows, replayed against an LRU and the best possible store ([`observe_reuse`](Self::observe_reuse)).
    reuse: Option<crate::reuse::Reuse>,
    /// With STRAYDOG_EXPERT_LRFU=H, each class's VRAM order is by LRFU score instead of the last use ([`crate::reuse::lrfu_misses`]):
    /// scores that halve every H times the class's slots of its uses, the experts' scores (log2, as crate::reuse::lrfu_raise keeps
    /// them) kept after they go, and each class's uses counted once an expert a release.
    lrfu: Option<Lrfu>,
    /// Optional keep-mask predicate for verifying pruned experts are never requested or prefetched.
    allowed: Option<Arc<dyn Fn(usize, usize) -> bool + Send + Sync>>,
    /// Fail immediately on any pruned-expert access when true (e.g. under DS41_CHECK_SLOTS).
    strict_allowed: bool,
    /// Minimum total `cold_capacity` observed since last `reset_cold_capacity_min` (for prefill logging).
    cold_capacity_min: usize,
}

/// [`DeviceExperts::lrfu`]'s state.
struct Lrfu {
    times: f64,
    scores: HashMap<Key, f64>,
    uses: Vec<u64>,
}

/// An LRFU score as a VRAM order's key (2^-24ths of its log2; every score is at least 1, so its log2 is not negative).
fn lrfu_order(score: f64) -> u64 {
    (score.max(0.0) * (1u64 << 24) as f64) as u64
}

impl DeviceExperts {
    /// VRAM worth `slots` of the largest experts on this device, and `host_budget` bytes of host
    /// tier, both shared among the layers.
    pub fn new(gpu: &mut Backend, layout: Arc<Layout>, reader: Arc<Reader>, slots: usize, host_budget: u64)
               -> Result<DeviceExperts> {
        if !layout.columns.is_empty() {
            return Err("only a resident expert store keeps some columns of a role".into());
        }
        let largest = Self::sizes(&layout.layers, &|_, _, bytes| bytes).iter().flatten().map(|size| size.0).max().unwrap_or(0);
        if slots < 16 || largest == 0 {
            return Err("an expert store needs at least 16 VRAM slots and a layer of experts".into());
        }
        let vram_budget = largest * slots as u64;
        Self::build(gpu, layout, reader, host_budget, &|share, layers, vram_bytes| ((vram_budget * share / layers) / vram_bytes).max(16) as usize)
    }

    /// A store with VRAM slots for every expert of its layers (`experts` a layer) and each size
    /// class's reserve, and no host tier: once each expert is acquired, none is ever evicted
    /// (see [`resident_bases`](Self::resident_bases)).
    pub fn resident(gpu: &mut Backend, layout: Arc<Layout>, reader: Arc<Reader>, experts: usize) -> Result<DeviceExperts> {
        if experts == 0 || Self::sizes(&layout.layers, &|_, _, bytes| bytes).iter().flatten().next().is_none() {
            return Err("an expert store needs a layer of experts".into());
        }
        Self::build(gpu, layout, reader, 0, &|share, _, _| share as usize * experts + MAX_RESERVE)
    }

    /// The VRAM bytes [`resident`](Self::resident) takes for these layers' roles, `experts` a layer.
    pub fn resident_bytes(layers: &[Option<Vec<Role>>], experts: usize) -> u64 {
        Self::resident_bytes_keeping(layers, &HashMap::new(), experts)
    }

    /// [`resident_bytes`](Self::resident_bytes) when slots keep `columns` of roles (layer, role)
    /// ([`Layout::keep_columns`]).
    pub fn resident_bytes_keeping(layers: &[Option<Vec<Role>>], columns: &HashMap<(usize, usize), Columns>, experts: usize) -> u64 {
        let sizes = Self::sizes(layers, &|layer, role, bytes| {
            columns.get(&(layer, role)).map_or(bytes, |columns| bytes / columns.row_bytes * columns.take)
        });
        let mut distinct: Vec<u64> = sizes.iter().flatten().map(|size| size.0).collect();
        distinct.sort_unstable();
        distinct.dedup();
        let layers = |bytes: u64| sizes.iter().flatten().filter(|size| size.0 == bytes).count() as u64;
        distinct.iter().map(|&bytes| bytes * (layers(bytes) * experts as u64 + MAX_RESERVE as u64)).sum()
    }

    /// Each layer's experts' bytes in a VRAM slot (roles back to back) and in a host slot (room for
    /// either layout there: each role's whole blocks as read, or the VRAM slot's).
    fn sizes(layers: &[Option<Vec<Role>>], kept: &dyn Fn(usize, usize, u64) -> u64) -> Vec<Option<(u64, u64)>> {
        layers.iter().enumerate().map(|(layer, roles)| roles.as_ref().map(|roles| {
            let vram: u64 = roles.iter().enumerate().map(|(role, found)| kept(layer, role, found.bytes)).sum();
            let read: u64 = roles.iter().map(|role| role.bytes.next_multiple_of(ALIGN as u64) + ALIGN as u64).sum();
            (vram.next_multiple_of(256), read.max(vram).next_multiple_of(ALIGN as u64))
        })).collect()
    }

    /// A class per experts' size, each with `count(its layers, all layers, its slot bytes)` VRAM
    /// slots, and its layers' share of `host_budget`.
    fn build(gpu: &mut Backend, layout: Arc<Layout>, reader: Arc<Reader>, host_budget: u64, count: &dyn Fn(u64, u64, u64) -> usize)
             -> Result<DeviceExperts> {
        let sizes = Self::sizes(&layout.layers, &|layer, role, bytes| layout.kept(layer, role, bytes));
        let mut distinct: Vec<(u64, u64)> = sizes.iter().flatten().copied().collect();
        distinct.sort_unstable();
        distinct.dedup();
        // Every class needs at least one staging slot. Charge those to a nonzero
        // budget first, then divide the remainder; tiny classes cannot overspend it.
        let staging: u64 = distinct.iter().map(|&(_, host)| host).sum();
        // A tier too small for one slot of each size class is no tier: staging alone, as with none.
        let host_budget = if host_budget > 0 && host_budget < staging {
            eprintln!("WARN Straydog expert host budget {host_budget} bytes is below the {staging} bytes of one slot per size class: no host tier");
            0
        } else {
            host_budget
        };
        let class_of: Vec<Option<usize>> = sizes.iter()
            .map(|size| size.map(|size| distinct.iter().position(|&other| other == size).unwrap())).collect();
        let layers = class_of.iter().flatten().count() as u64;
        let shares: Vec<u64> = (0..distinct.len()).map(|index| class_of.iter().filter(|class| **class == Some(index)).count() as u64).collect();
        let counts: Vec<usize> = distinct.iter().zip(&shares).map(|(&(vram_bytes, _), &share)| count(share, layers, vram_bytes)).collect();
        let budgets = host_shares(&distinct, &shares, &counts, layout.capacity_experts() as u64, host_budget, staging);
        let mut classes = Vec::new();
        let mut all_slots = Vec::new();
        let allocated = Allocated::new(distinct.len());
        for (index, &(vram_bytes, host_bytes)) in distinct.iter().enumerate() {
            let count = counts[index];
            let reserve = (count / 64).clamp(4, MAX_RESERVE);
            let class_budget = budgets[index];
            let (host_capacity, per_arena, arenas) = host_plan(class_budget, host_bytes, reserve);
            let pinner = Pinner::new(arenas, per_arena * host_bytes as usize, allocated.clone());
            let first = all_slots.len();
            all_slots.extend((0..count).map(|_| VramSlot {
                key: None, ready: None, ready_first: None, guards: [None; 2], waiting: None, used: 0, speculative: false, warmed: false, held: false, fresh: false, streamed: false, class: index,
                place: None,
                taken_back: false,
            }));
            let class_layers = shares[index] as usize;
            let (active_experts, max_cold_experts) = if layout.experts > 0 {
                let active_per_layer = layout.capacity_experts();
                (
                    class_layers.saturating_mul(active_per_layer),
                    class_layers.saturating_mul(layout.experts.saturating_sub(active_per_layer)),
                )
            } else {
                (0, usize::MAX)
            };
            let cold_cap = cold_capacity(host_capacity, count, class_layers, active_experts, max_cold_experts);
            classes.push(Class {
                vram_bytes, host_bytes, vram: gpu.buffer(vram_bytes * count as u64)?, first, count, lent_active: 0, free: (first..first + count).collect(),
                lru: BTreeSet::new(), reserve, host_capacity, per_arena, arenas: Vec::new(), pinner: Some(pinner), hosts: 0,
                host_free: VecDeque::new(), host_lru: BTreeSet::new(), cold_lru: BTreeSet::new(), cold_capacity: cold_cap,
                layers: class_layers, active_experts, max_cold_experts,
                copies: BTreeSet::new(), spare: Vec::new(), spare_at: 0,
            });
        }
        let (done_tx, done_rx) = channel();
        let cold_capacity_min = classes.iter().map(|class| class.cold_capacity).sum();
        Ok(DeviceExperts {
            deferring: false,
            streaming: false,
            stream_layer: 0,
            pass_clock: 0,
            spare_copies: true,
            probation: None,
            tails: Vec::new(),
            unfilled: VecDeque::new(),
            unfilled_chunk: CHUNK,
            layout, reader, classes, class_of, slots: all_slots, map: HashMap::new(), host: Vec::new(), host_map: HashMap::new(),
            done_tx, done_rx, clock: 0, in_use: Vec::new(), touched: Vec::new(), requested: Vec::new(), speculative: HashMap::new(), reading: 0,
            counts: Counts::default(), settled: false, vram_changes: 0, lent: Vec::new(), regions: 0, rest: Vec::new(),
            uses: HashMap::new(), warm_ranks: HashMap::new(), warm_origin: None, reuse: None,
            lrfu: Some(Lrfu { times: LRFU_HALF_LIFE, scores: HashMap::new(), uses: vec![0; distinct.len()] }),
            allowed: None,
            strict_allowed: false,
            cold_capacity_min,
        })
    }

    /// From here on, log every [`crate::reuse::WINDOW`] uses by passes of a few rows (decode and verify) the share VRAM
    /// missed beside the shares a least-recently-used store and the best possible one of the same slots would have
    /// missed, by class (a diagnostic: counts alone are kept).
    /// Attach a keep-mask predicate to count (and, when `strict`, reject) pruned-expert accesses.
    pub fn set_allowed(&mut self, allowed: Arc<dyn Fn(usize, usize) -> bool + Send + Sync>, strict: bool) {
        self.allowed = Some(allowed);
        self.strict_allowed = strict;
    }

    /// Current total cold-cache slot cap across all size classes.
    pub fn cold_capacity(&self) -> usize {
        self.classes.iter().map(|class| class.cold_capacity).sum()
    }

    /// Cold-cache slot cap when all lent VRAM slots are reclaimed (prefill worst-case floor).
    pub fn cold_capacity_base(&self) -> usize {
        self.classes.iter().map(|class| {
            cold_capacity(class.host_capacity, class.count, class.layers, class.active_experts, class.max_cold_experts)
        }).sum()
    }

    /// Minimum total cold-cache slot cap observed since [`reset_cold_capacity_min`](Self::reset_cold_capacity_min).
    pub fn cold_capacity_min(&self) -> usize {
        self.cold_capacity_min
    }

    /// Reset the tracked minimum cold-cache slot cap to the current total.
    pub fn reset_cold_capacity_min(&mut self) {
        self.cold_capacity_min = self.cold_capacity();
    }

    /// Recompute `class_idx`'s adaptive `cold_capacity` for the given `vram_slots` and immediately
    /// release any excess `cold_lru` entries onto `host_free` (preserving in-flight GPU busy marks).
    pub(super) fn update_cold_capacity_with_vram(&mut self, class_idx: usize, vram_slots: usize) {
        let class = &mut self.classes[class_idx];
        class.cold_capacity = cold_capacity(
            class.host_capacity,
            vram_slots,
            class.layers,
            class.active_experts,
            class.max_cold_experts,
        );
        self.trim_cold_lru(class_idx);
        let now = self.cold_capacity();
        if now < self.cold_capacity_min {
            self.cold_capacity_min = now;
        }
    }

    pub(super) fn refresh_cold_capacity(&mut self, class_idx: usize) {
        let vram_slots = self.classes[class_idx].count + self.classes[class_idx].lent_active;
        self.update_cold_capacity_with_vram(class_idx, vram_slots);
    }

    pub(super) fn refresh_all_cold_capacities(&mut self) {
        for class_idx in 0..self.classes.len() {
            self.refresh_cold_capacity(class_idx);
        }
    }

    pub(super) fn trim_cold_lru(&mut self, class_idx: usize) {
        let cap = self.classes[class_idx].cold_capacity;
        while self.classes[class_idx].cold_lru.len() > cap {
            let Some(&oldest) = self.classes[class_idx].cold_lru.iter().next() else { break };
            self.classes[class_idx].cold_lru.remove(&oldest);
            let old_host = oldest.1;
            if let Some(old_key) = self.host[old_host].key.take() {
                self.host_map.remove(&old_key);
                self.classes[class_idx].host_free.push_back(old_host);
            }
        }
    }

    #[inline]
    pub(super) fn is_allowed(&self, key: Key) -> bool {
        self.allowed.as_ref().is_none_or(|allowed| allowed(key.0 as usize, key.1 as usize))
    }

    pub(super) fn check_allowed(&mut self, layer: usize, expert: usize) -> Result<()> {
        if let Some(allowed) = &self.allowed {
            if !allowed(layer, expert) {
                self.counts.pruned_accesses += 1;
                if self.strict_allowed {
                    return Err(format!("pruned expert ({layer}, {expert}) was requested by the store").into());
                }
            }
        }
        Ok(())
    }

    pub fn observe_reuse(&mut self) {
        self.reuse = Some(crate::reuse::Reuse::new(self.classes.len()));
    }

    /// A use by a pass that does not stream its experts, for [`observe_reuse`](Self::observe_reuse); `hit`: VRAM held it.
    fn note_use(&mut self, key: Key, hit: bool) {
        if self.streaming {
            return;
        }
        let Some(class) = self.class_of.get(key.0 as usize).copied().flatten() else { return };
        let Some(reuse) = self.reuse.as_mut() else { return };
        let (slots, class_of, count) = (&self.slots, &self.class_of, self.classes.len());
        reuse.note(key, class, hit, || (0..count).map(|index| {
            let layers: Vec<usize> = class_of.iter().enumerate().filter(|(_, of)| **of == Some(index)).map(|(layer, _)| layer).collect();
            (slots.iter().filter(|slot| slot.class == index).count(), crate::reuse::layer_label(&layers))
        }).collect());
    }

    pub fn counts(&self) -> Counts {
        self.counts
    }

    /// Total usable VRAM slots in `class` (base allocation plus currently active lent slots).
    pub(super) fn active_slots(&self, class: usize) -> usize {
        self.classes[class].count + self.classes[class].lent_active
    }

    /// The most experts of one layer a pass should acquire at a time: half of the smallest
    /// class's slots beyond its reserve, so the next wave's prefetch fits beside it.
    pub fn wave_limit(&self) -> usize {
        (0..self.classes.len())
            .map(|class| self.active_slots(class).saturating_sub(self.classes[class].reserve) / 2)
            .min().unwrap_or(0).max(1)
    }

    /// The most experts of one layer a pass can hold at once (acquired together, no prefetch
    /// beside them): the smallest class's slots beyond its reserve.
    pub fn pass_limit(&self) -> usize {
        (0..self.classes.len())
            .map(|class| self.active_slots(class).saturating_sub(self.classes[class].reserve))
            .min().unwrap_or(0)
    }

    /// When each of `layer`'s `experts` is in a VRAM slot with no fill pending: their slots'
    /// addresses in that order and the slots' bytes (else None). For a caller that then reads them
    /// without acquiring: it must keep them from eviction (slots for every expert and their
    /// reserve, no other expert brought in), and its compute stream must already wait for their
    /// uploads (an acquire of each did).
    pub fn resident_bases(&self, layer: usize, experts: &[usize]) -> Option<(Vec<u64>, u64)> {
        let class = self.class_of.get(layer).copied().flatten()?;
        let bases = experts.iter().map(|&expert| {
            let &slot = self.map.get(&(layer as u32, expert as u32))?;
            let entry = &self.slots[slot];
            (entry.waiting.is_none() && entry.key == Some((layer as u32, expert as u32))).then(|| self.slot_buffer(slot).base() as u64)
        }).collect::<Option<Vec<u64>>>()?;
        Some((bases, self.classes[class].vram_bytes))
    }

    /// Whether `layer`'s `expert` holds a VRAM slot (filled, or its fill queued).
    pub fn in_vram(&self, layer: usize, expert: usize) -> bool {
        self.map.contains_key(&(layer as u32, expert as u32))
    }

    /// Whether the host tier holds `layer`'s `expert` (outside VRAM), read or written back.
    pub fn in_host(&self, layer: usize, expert: usize) -> bool {
        let key = (layer as u32, expert as u32);
        !self.map.contains_key(&key) && self.host_map.get(&key).is_some_and(|&host| {
            self.host[host].failed.is_none() && !matches!(self.host[host].content, Content::Reading(_))
        })
    }

    /// The host tier's copy of `layer`'s `expert` for the CPU to compute from: each role's bytes
    /// in host memory (gate, up, down), the expert touched as used (None when the tier holds no
    /// ready copy; a write-back still in flight is waited for). The bytes stay put until this
    /// store next fills, reads or evicts.
    pub fn host_roles(&mut self, gpu: &mut Backend, layer: usize, expert: usize) -> Result<Option<[*const u8; 3]>> {
        if !self.in_host(layer, expert) {
            return Ok(None);
        }
        let host = self.host_map[&(layer as u32, expert as u32)];
        let base = self.host_pointer(host).cast_const();
        let roles = match self.host[host].content {
            Content::Read => {
                let plan = self.layout.read_plan(layer, expert)?;
                // SAFETY: each role's bytes lie inside the host slot (the read plan's spans).
                [0, 1, 2].map(|role| unsafe { base.add(plan[role].data as usize) })
            }
            Content::Packed(written) => {
                gpu.mark_done(written, true)?;
                let bytes: Vec<u64> = self.layout.roles(layer)?.iter().map(|role| role.bytes).collect();
                // SAFETY: the roles lie back to back inside the host slot, as written back.
                [0, bytes[0], bytes[0] + bytes[1]].map(|at| unsafe { base.add(at as usize) })
            }
            Content::Reading(_) => return Ok(None),
        };
        self.clock += 1;
        let entry = &mut self.host[host];
        let class = &mut self.classes[entry.class];
        if class.cold_lru.remove(&(entry.used, host)) {
            entry.used = self.clock;
            class.cold_lru.insert((entry.used, host));
        } else {
            class.host_lru.remove(&(entry.used, host));
            entry.used = self.clock;
            class.host_lru.insert((entry.used, host));
        }
        Ok(Some(roles))
    }

    /// VRAM and host slots.
    pub fn capacity(&self) -> (usize, usize) {
        (self.slots.len(), self.classes.iter().map(|class| class.host_capacity).sum())
    }

    /// Scheduled pin limit, its minimum staging footprint, and successfully pinned
    /// bytes at this instant (including arenas still waiting in the pinner's queue).
    pub fn host_memory(&self) -> (u64, u64, u64) {
        self.classes.iter().filter_map(|class| class.pinner.as_ref().map(|pinner| {
            (pinner.planned_bytes, if class.host_capacity == 0 { pinner.planned_bytes } else { class.host_bytes },
             pinner.pinned_bytes.load(Ordering::Relaxed))
        })).fold((0, 0, 0), |sum, value| (sum.0 + value.0, sum.1 + value.1, sum.2 + value.2))
    }

    /// A running DS engine must always have staging, even if later expansions fail.
    /// Call after dense placement so the first pin overlaps loading, before READY.
    pub fn prepare_staging(&mut self) -> Result<()> {
        for class in 0..self.classes.len() {
            if self.classes[class].arenas.is_empty() {
                self.take_arena(class, true)?;
            }
        }
        Ok(())
    }

    /// Make these experts of `layer` resident here; the compute stream waits for their copies.
    /// Their slots (each roles one after another) stay until [`release`](Self::release).
    pub fn acquire(&mut self, gpu: &mut Backend, layer: usize, experts: &[usize]) -> Result<Vec<Buffer>> {
        self.acquire_with(gpu, layer, experts, false)
    }

    /// [`acquire`](Self::acquire) where the compute stream waits only for the fills' gate and up:
    /// their downs may still be landing until [`await_rest`](Self::await_rest), which must come
    /// before anything reads them (a release before it fails).
    pub fn acquire_gate_up(&mut self, gpu: &mut Backend, layer: usize, experts: &[usize]) -> Result<Vec<Buffer>> {
        self.acquire_with(gpu, layer, experts, true)
    }

    /// The compute stream waits for the rest of the fills [`acquire_gate_up`](Self::acquire_gate_up)
    /// took (their downs), the host first for the reads of those still landing.
    pub fn await_rest(&mut self, gpu: &mut Backend) -> Result<()> {
        let rest = std::mem::take(&mut self.rest);
        let started = std::time::Instant::now();
        let result = (|| {
            while rest.iter().any(|&slot| self.slots[slot].waiting.is_some()) {
                self.pump(gpu, true)?;
            }
            self.wait_uploads(gpu, &rest, false)
        })();
        self.counts.store_seconds += started.elapsed().as_secs_f64();
        result
    }

    /// While on, a fill leaves the host tier its copy and the release empties the slot again
    /// without writing it back: a prefill, which takes nearly every expert of each layer once,
    /// streams them through the slots its releases free instead of turning the VRAM's experts
    /// (what decoding keeps hitting) over, and moves each only one way over the bus. An upload
    /// and a write-back at once share the host's ~50 GB/s: each GPU's uploads fell from ~25 to
    /// ~12 GB/s. Off again (a layer's routed experts done), a guess for the next layer not yet
    /// taken stays streamed, for that layer's release to free; a streamed expert no wave took
    /// (a guess its layer did not route to) is emptied, the host tier holding it; the rest stay
    /// as any others. Kept as residents, the next layer's guesses (up to a wave a layer) each
    /// took a free slot for good, and later fills wrote back as many residents: ~1500 of a
    /// 300-token prefill's 2100 write-backs.
    pub fn set_streaming(&mut self, gpu: &mut Backend, on: bool) -> Result<()> {
        self.streaming = on;
        if on {
            return Ok(());
        }
        // Any speculative next-layer guesses for the layer that just finished streaming and no
        // wave took are cancelled and released now, leaving the next layer's guesses untouched.
        for slot in self.speculative.remove(&self.stream_layer).unwrap_or_default() {
            let entry = &mut self.slots[slot];
            if entry.speculative && entry.key.is_some_and(|key| key.0 == self.stream_layer) {
                entry.speculative = false;
                if !std::mem::take(&mut entry.warmed) {
                    self.counts.prefetch_unused += 1;
                }
                if let Some(host) = entry.waiting {
                    self.host[host].cancel.store(true, Ordering::Relaxed);
                }
            }
        }
        for slot in 0..self.slots.len() {
            let entry = &mut self.slots[slot];
            if !entry.streamed || entry.speculative {
                continue;
            }
            entry.streamed = false;
            if !entry.held && entry.waiting.is_none() {
                self.evict(gpu, slot)?;
            }
        }
        Ok(())
    }

    /// Between requests: write back the least recently used experts, at most `budget`, until each
    /// class has `slots` free beyond its reserve. A prefill takes two waves' slots of each class at
    /// once (a wave, and the next one's prefetch); the last prefill's releases freed them, but
    /// decoding has filled them since, so a prefill's first waves of each class wrote ~600
    /// residents back while their uploads waited (a write-back beside an upload halves it).
    /// Whether every class has its room.
    pub fn make_room(&mut self, gpu: &mut Backend, slots: usize, budget: usize) -> Result<bool> {
        let mut budget = budget;
        for class in 0..self.classes.len() {
            let want = (slots + self.classes[class].reserve).min(self.classes[class].count);
            while self.classes[class].free.len() < want {
                if budget == 0 {
                    return Ok(false);
                }
                let Ok(victim) = self.victim(class) else { break };
                self.settled = false;
                self.evict(gpu, victim)?;
                budget -= 1;
            }
        }
        Ok(true)
    }

    /// Between-request room preparation for DeepSeek-V4.1: slots whose experts already have a host
    /// copy (`copies`) evict with zero write-back on demand, so pre-purging them only destroys hot
    /// decode VRAM cache. Also cap pre-eviction per class at 1/8 of its active slots so single-layer
    /// classes (e.g. layer 0) are never half-emptied between turns.
    pub fn make_room_for_pass(&mut self, gpu: &mut Backend, slots: usize, budget: usize) -> Result<bool> {
        let mut budget = budget;
        for class in 0..self.classes.len() {
            let active = self.active_slots(class);
            let want = (slots.min(active / 8) + self.classes[class].reserve).min(active);
            while self.classes[class].free.len() + self.classes[class].copies.len() < want {
                if budget == 0 {
                    return Ok(false);
                }
                let Ok(victim) = self.victim(class) else { break };
                self.settled = false;
                self.evict(gpu, victim)?;
                budget -= 1;
            }
        }
        Ok(true)
    }

    fn acquire_with(&mut self, gpu: &mut Backend, layer: usize, experts: &[usize], first: bool) -> Result<Vec<Buffer>> {
        self.settled = false;
        if self.streaming {
            self.stream_at(layer);
        }
        let started = std::time::Instant::now();
        let held = self.in_use.len();
        let result = self.acquire_slots(gpu, layer, experts, first);
        if result.is_err() {
            for slot in self.in_use.split_off(held) {
                self.slots[slot].held = false;
            }
        }
        self.counts.store_seconds += started.elapsed().as_secs_f64();
        result
    }

    /// Start the fills of these experts of `layer` that are missing (as urgent as an acquire's),
    /// without waiting: when several devices each acquire, every device's reads start before any
    /// waits. The next [`acquire`](Self::acquire) takes them (counted here) and waits.
    pub fn request(&mut self, gpu: &mut Backend, layer: usize, experts: &[usize]) -> Result<()> {
        self.request_with(gpu, layer, experts, CHUNK)
    }

    /// Large-row prefill demand, including its urgent first wave.
    pub fn request_bulk(&mut self, gpu: &mut Backend, layer: usize, experts: &[usize]) -> Result<()> {
        self.request_with(gpu, layer, experts, BULK_CHUNK)
    }

    fn request_with(&mut self, gpu: &mut Backend, layer: usize, experts: &[usize], chunk: u64) -> Result<()> {
        let mut filled = self.begin_with(gpu, layer, experts, chunk);
        while filled.is_ok() && !self.unfilled.is_empty() {
            filled = self.request_step(gpu).map(drop);
        }
        let ended = self.request_end(gpu);
        filled.and(ended)
    }

    /// The first part of [`request`](Self::request), for a caller that starts several devices'
    /// requests together ([`request_step`](Self::request_step) fills one expert, and
    /// [`request_end`](Self::request_end) must follow, whatever the steps returned): the hits are
    /// held, the misses are listed to fill.
    pub fn request_begin(&mut self, gpu: &mut Backend, layer: usize, experts: &[usize]) -> Result<()> {
        self.begin_with(gpu, layer, experts, CHUNK)
    }

    fn begin_with(&mut self, gpu: &mut Backend, layer: usize, experts: &[usize], chunk: u64) -> Result<()> {
        self.settled = false;
        if self.streaming {
            self.stream_at(layer);
        }
        let started = std::time::Instant::now();
        self.unfilled.clear();
        self.unfilled_chunk = chunk;
        let result = self.pump(gpu, false).and_then(|()| {
            // Hits first, as in acquire; all kept from eviction until the acquire's release.
            for &expert in experts {
                self.check_allowed(layer, expert)?;
                let key = (layer as u32, expert as u32);
                if let Some(&slot) = self.map.get(&key) {
                    self.counts.hits += 1;
                    self.note_use(key, true);
                    self.hold(slot);
                    self.requested.push(key);
                } else {
                    self.note_use(key, false);
                    self.unfilled.push_back(key);
                }
            }
            // The misses' gates and ups go up first, then their downs: a pass waits for every
            // miss's gate and up before its downs, and one expert's down would hold the next's back.
            self.deferring = true;
            Ok(())
        });
        self.counts.store_seconds += started.elapsed().as_secs_f64();
        result
    }

    /// Start the fill of the next missing expert of a begun request; whether more remain. A step
    /// that fails drops the rest.
    pub fn request_step(&mut self, gpu: &mut Backend) -> Result<bool> {
        let started = std::time::Instant::now();
        let result = (|| {
            let Some(key) = self.unfilled.pop_front() else { return Ok(()) };
            // (a repeated expert finds the slot its first occurrence filled)
            if !self.map.contains_key(&key) {
                let slot = self.fill(gpu, key, true, self.unfilled_chunk)?;
                self.hold(slot);
                self.requested.push(key);
            }
            Ok(())
        })();
        if result.is_err() {
            self.unfilled.clear();
        }
        self.counts.store_seconds += started.elapsed().as_secs_f64();
        result.map(|()| !self.unfilled.is_empty())
    }

    /// The last part of a request: every gate and up are queued, so the downs follow.
    pub fn request_end(&mut self, gpu: &mut Backend) -> Result<()> {
        let started = std::time::Instant::now();
        self.unfilled.clear();
        self.deferring = false;
        let result = self.upload_tails(gpu);
        self.counts.store_seconds += started.elapsed().as_secs_f64();
        result
    }

    fn acquire_slots(&mut self, gpu: &mut Backend, layer: usize, experts: &[usize], first: bool) -> Result<Vec<Buffer>> {
        for &expert in experts {
            self.check_allowed(layer, expert)?;
        }
        if !self.streaming {
            for &expert in experts {
                let uses = self.uses.entry((layer as u32, expert as u32)).or_insert(0);
                *uses = uses.saturating_add(1);
            }
        }
        self.pump(gpu, false)?;
        // Every hit is held before any miss is filled: a miss never evicts a slot this same
        // request uses later. Experts a request() started were counted there; those of a later
        // acquire of this layer (a request may run ahead of an acquire of other experts) wait for it.
        let (requested, later): (Vec<Key>, Vec<Key>) = std::mem::take(&mut self.requested).into_iter()
            .filter(|key| key.0 == layer as u32)
            .partition(|key| experts.contains(&(key.1 as usize)));
        self.requested = later;
        let mut slots = vec![usize::MAX; experts.len()];
        for (index, &expert) in experts.iter().enumerate() {
            let key = (layer as u32, expert as u32);
            if let Some(&slot) = self.map.get(&key) {
                if !requested.contains(&key) {
                    self.counts.hits += 1;
                    self.note_use(key, true);
                }
                self.hold(slot);
                slots[index] = slot;
            }
        }
        // (an acquire of the gates and ups first takes its misses' downs after all of them, as a
        // request does)
        self.deferring = first;
        let filled = (|| {
            for (index, &expert) in experts.iter().enumerate() {
                if slots[index] == usize::MAX {
                    // (a repeated expert finds the slot its first occurrence filled)
                    let key = (layer as u32, expert as u32);
                    let slot = match self.map.get(&key) {
                        Some(&slot) => slot,
                        None => {
                            if !requested.contains(&key) {
                                self.note_use(key, false);
                            }
                            self.fill(gpu, key, true, CHUNK)?
                        }
                    };
                    self.hold(slot);
                    slots[index] = slot;
                }
            }
            Ok(())
        })();
        self.deferring = false;
        let tails = self.upload_tails(gpu);
        filled.and(tails)?;
        // This layer's prefetches it did not take: reads not yet started are skipped, so the
        // drive's time goes to what passes need. While streaming a layer across waves, guesses
        // for this layer may belong to a later wave and are cancelled at set_streaming(false).
        if !self.streaming {
            for slot in self.speculative.remove(&(layer as u32)).unwrap_or_default() {
                let entry = &mut self.slots[slot];
                if entry.speculative && entry.key.is_some_and(|key| key.0 == layer as u32) {
                    entry.speculative = false;
                    // (a warm-up's placements came before any request: counted with none's prefetches)
                    if !std::mem::take(&mut entry.warmed) {
                        self.counts.prefetch_unused += 1;
                    }
                    if let Some(host) = entry.waiting {
                        self.host[host].cancel.store(true, Ordering::Relaxed);
                    }
                }
            }
        }
        // Fills waiting for the drive upload as their reads land. A prefetch an earlier pass of this
        // layer cancelled may be taken before its read lands: the read then drops the expert, and
        // it is read again here (an urgent read, never cancelled, so this ends).
        loop {
            while slots.iter().any(|&slot| self.landing(slot, first)) {
                self.pump(gpu, true)?;
            }
            let mut again = false;
            for (index, &expert) in experts.iter().enumerate() {
                let key = (layer as u32, expert as u32);
                if self.slots[slots[index]].key != Some(key) {
                    let slot = match self.map.get(&key) {
                        Some(&slot) => slot,
                        None => self.fill(gpu, key, true, CHUNK)?,
                    };
                    self.hold(slot);
                    slots[index] = slot;
                    again = true;
                }
            }
            if !again {
                break;
            }
        }
        self.wait_uploads(gpu, &slots, first)?;
        if first {
            self.rest.extend(slots.iter().copied().filter(|&slot| self.slots[slot].ready.is_some() || self.slots[slot].waiting.is_some()));
        }
        if slots.iter().any(|&slot| self.slots[slot].taken_back) {
            return Err("an acquire found an expert in a lent slot its lender has back".into());
        }
        Ok(slots.iter().map(|&slot| self.slot_buffer(slot)).collect())
    }

    /// Whether VRAM slot `slot`'s fill still waits for reads: with `first`, for its gate's and up's
    /// (a streamed fill whose chunks of them are all in no longer does).
    fn landing(&self, slot: usize, first: bool) -> bool {
        self.slots[slot].waiting.is_some_and(|host| {
            let entry = &self.host[host];
            !(first && entry.streamed && entry.head == 0 && entry.failed.is_none())
        })
    }

    /// The compute stream waits for these slots' uploads (with `first`, for their gate and up: a
    /// streamed fill's down may still be landing). Each upload stream runs in order: its newest
    /// mark among them covers its others.
    fn wait_uploads(&mut self, gpu: &mut Backend, slots: &[usize], first: bool) -> Result<()> {
        for stream in [Stream::Upload, Stream::LaterUpload] {
            // (an upload known complete has no mark left to wait for)
            let mark_of = |slot: &VramSlot| match first {
                true if slot.waiting.is_some() => slot.ready_first,
                true => slot.ready.and(slot.ready_first),
                false => slot.ready,
            };
            let newest = slots.iter().filter_map(|&slot| mark_of(&self.slots[slot]).filter(|ready| ready.0 == stream)).map(|ready| ready.1).max();
            let Some(mark) = newest else { continue };
            if gpu.mark_done(mark, false)? {
                if !first {
                    for &slot in slots {
                        let entry = &mut self.slots[slot];
                        entry.ready = entry.ready.filter(|&(other, at)| other != stream || at > mark);
                    }
                }
            } else {
                gpu.wait_mark(Stream::Compute, mark)?;
            }
        }
        Ok(())
    }

    /// Start bringing these experts of `layer` in without waiting: from the host tier at once,
    /// and with `drive`, from the drive as reads land. A wrong guess costs a slot and bus time
    /// (and drive time: the scarcest), never a result. Its uploads queue apart from those a pass
    /// waits for.
    pub fn prefetch(&mut self, gpu: &mut Backend, layer: usize, experts: &[usize], drive: bool) -> Result<()> {
        self.prefetch_with(gpu, layer, experts, drive, CHUNK, true, true)
    }

    /// A speculative bulk prefill guess (next layer's ahead experts), not decode/verify prediction.
    pub fn prefetch_bulk(&mut self, gpu: &mut Backend, layer: usize, experts: &[usize], drive: bool) -> Result<()> {
        self.prefetch_with(gpu, layer, experts, drive, BULK_CHUNK, true, true)
    }

    /// The known next wave of the layer currently streaming: non-urgent reads/uploads that are
    /// guaranteed to be acquired next and must not be cancelled as speculative guesses.
    pub fn prefetch_wave(&mut self, gpu: &mut Backend, layer: usize, experts: &[usize], drive: bool) -> Result<()> {
        self.prefetch_with(gpu, layer, experts, drive, BULK_CHUNK, false, false)
    }

    /// (`guess`: a prefetch of the passes', counted; `speculative`: tracked for cancellation if unused)
    fn prefetch_with(&mut self, gpu: &mut Backend, layer: usize, experts: &[usize], drive: bool, chunk: u64, guess: bool,
                     speculative: bool) -> Result<()> {
        self.settled = false;
        let class = self.class_of.get(layer).copied().flatten().ok_or_else(|| format!("layer {layer} has no routed experts"))?;
        for &expert in experts {
            self.check_allowed(layer, expert)?;
            let key = (layer as u32, expert as u32);
            if !self.map.contains_key(&key) && (drive || self.host_map.contains_key(&key)) {
                // A guess never takes a slot a pass holds or waits for: with none left, stop.
                if self.classes[class].free.is_empty() && self.victim(class).is_err() {
                    break;
                }
                let slot = self.fill(gpu, key, false, chunk)?;
                self.slots[slot].speculative = speculative;
                self.slots[slot].fresh = false;
                self.slots[slot].warmed = speculative && !guess;
                if speculative {
                    self.speculative.entry(layer as u32).or_default().push(slot);
                }
                self.counts.prefetched += u64::from(guess);
            }
        }
        self.pump(gpu, false)
    }

    /// After the ops that read the acquired slots are queued: those slots may be evicted once
    /// the compute stream passes this point.
    pub fn release(&mut self, gpu: &mut Backend) -> Result<()> {
        if !self.rest.is_empty() {
            return Err("experts released before their downs were waited for (await_rest)".into());
        }
        self.settle_touches();
        if self.in_use.is_empty() {
            return Ok(());
        }
        let mark = gpu.mark(Stream::Compute)?;
        let released = std::mem::take(&mut self.in_use);
        for &slot in &released {
            self.slots[slot].guards[0] = Some(mark);
            self.slots[slot].held = false;
            self.slots[slot].fresh = false;
        }
        self.requested.clear();
        // A streamed expert's slot comes free for the prefill's next wave; the host tier holds
        // it, so the eviction writes nothing back (unless the host tier gave it up meanwhile).
        // When a class still has plenty of empty VRAM slots beyond two streaming waves plus its
        // reserve (e.g. cold start before warm-up completes or after lend_spare), keep the
        // streamed expert resident instead of leaving VRAM empty and overflowing the host tier.
        for slot in released {
            if self.slots[slot].streamed {
                self.slots[slot].streamed = false;
                let class = self.slots[slot].class;
                let keep_free = self.classes[class].reserve + 64;
                if self.classes[class].free.len() < keep_free {
                    self.evict(gpu, slot)?;
                }
            }
        }
        self.keep_free(gpu, mark)
    }

    /// Take `region` (VRAM its lender has no use for now) as more slots, free: as many as fit,
    /// shared among the classes as their layers share the store (each next slot the class's
    /// furthest below its share), one after another from the region's start. The lender takes
    /// them back from the start ([`reclaim`](Self::reclaim)). [`wave_limit`](Self::wave_limit) and
    /// [`pass_limit`](Self::pass_limit) count only the store's own slots. Returns the slots made.
    /// (The store's first region: [`lend_region`](Self::lend_region) lends more.)
    pub fn lend(&mut self, region: Buffer) -> Result<usize> {
        if self.regions > 0 {
            return Err("an expert store's first lent region is lent once".into());
        }
        self.lend_region(region).map(|(_, slots)| slots)
    }

    /// [`lend`](Self::lend) of one more region: its number (in the order lent, the first 0) and
    /// the slots made. Each region goes back by its own [`reclaim_region`](Self::reclaim_region)
    /// and [`restore_region`](Self::restore_region).
    pub fn lend_region(&mut self, region: Buffer) -> Result<(usize, usize)> {
        let number = self.regions;
        self.regions += 1;
        let made = self.lent.len();
        let shares: Vec<u64> = (0..self.classes.len())
            .map(|class| self.class_of.iter().filter(|other| **other == Some(class)).count() as u64).collect();
        let mut taken = vec![0u64; self.classes.len()];
        let mut at = 0u64;
        while let Some(class) = (0..self.classes.len()).filter(|&class| shares[class] > 0)
            .min_by(|&a, &b| (taken[a] * shares[b]).cmp(&(taken[b] * shares[a])).then(a.cmp(&b))) {
            let (bytes, start) = (self.classes[class].vram_bytes, at.next_multiple_of(256));
            if start + bytes > region.bytes {
                break;
            }
            let slot = self.slots.len();
            self.slots.push(VramSlot {
                key: None, ready: None, ready_first: None, guards: [None; 2], waiting: None, used: 0, speculative: false, warmed: false,
                held: false, fresh: false, streamed: false, class, place: Some(region.slice(start, bytes)), taken_back: false,
            });
            self.classes[class].free.push_back(slot);
            self.classes[class].lent_active += 1;
            self.lent.push(LentSlot { slot, region: number, offset: start, out: false });
            taken[class] += 1;
            at = start + bytes;
        }
        self.refresh_all_cold_capacities();
        Ok((number, self.lent.len() - made))
    }

    /// Take back the lent slots whose bytes begin within the region's first `bytes`, for work
    /// the compute stream queues next: their experts are written back to the host tier (as an
    /// eviction would), a fill still waiting for the drive leaves its read to the host tier, and
    /// the compute stream waits for every copy into or out of them. Between passes (no slot held).
    pub fn reclaim(&mut self, gpu: &mut Backend, bytes: u64) -> Result<()> {
        self.reclaim_region(gpu, 0, bytes)
    }

    /// [`reclaim`](Self::reclaim) of the lent region `region` (none lent yet: nothing).
    pub fn reclaim_region(&mut self, gpu: &mut Backend, region: usize, bytes: u64) -> Result<()> {
        // Shrink cold_lru ahead of evicting reclaimed VRAM slots so hot write-backs can immediately
        // reuse the freed cold slots without dropping hot residents.
        let mut reclaiming = vec![0usize; self.classes.len()];
        for &LentSlot { slot, region: lent_region, offset, out } in &self.lent {
            if !out && lent_region == region && offset < bytes {
                reclaiming[self.slots[slot].class] += 1;
            }
        }
        for (class_idx, &count) in reclaiming.iter().enumerate() {
            if count > 0 {
                let target_vram = self.classes[class_idx].count
                    + self.classes[class_idx].lent_active.saturating_sub(count);
                self.update_cold_capacity_with_vram(class_idx, target_vram);
            }
        }
        let mut waits = Vec::new();
        let mut taken = Vec::new();
        for index in 0..self.lent.len() {
            let LentSlot { slot, region: lent_region, offset, out } = self.lent[index];
            if out || lent_region != region || offset >= bytes {
                continue;
            }
            if self.slots[slot].held {
                return Err("a lent expert slot is taken back while a pass holds it".into());
            }
            if let Some(host) = self.slots[slot].waiting.take() {
                // the read lands in the host tier, for no slot (after the chunks a streamed fill
                // already copied into it)
                self.host[host].waiter = None;
                if std::mem::take(&mut self.host[host].streamed) && self.host[host].copied {
                    let copies = gpu.mark(Stream::Upload)?;
                    self.host[host].busy = Some(copies);
                    waits.push(copies);
                }
                self.empty_slot(slot);
            } else {
                self.evict(gpu, slot)?;
            }
            let entry = &mut self.slots[slot];
            waits.extend(entry.ready.take().map(|(_, mark)| mark));
            waits.extend(std::mem::take(&mut entry.guards).into_iter().flatten());
            self.classes[entry.class].free.retain(|&free| free != slot);
            self.classes[entry.class].lent_active = self.classes[entry.class].lent_active.saturating_sub(1);
            entry.taken_back = true;
            self.lent[index].out = true;
            taken.push(slot);
        }
        for list in self.speculative.values_mut() {
            list.retain(|slot| !taken.contains(slot));
        }
        for mark in waits {
            gpu.wait_mark(Stream::Compute, mark)?;
        }
        self.refresh_all_cold_capacities();
        Ok(())
    }

    /// Give the lent slots taken back ([`reclaim`](Self::reclaim)) to the store again, free: a
    /// fill's upload into one waits for the compute stream to pass `after` (the lender's last use
    /// of its bytes).
    pub fn restore(&mut self, after: Mark) {
        self.restore_region(0, after, 0);
    }

    /// [`restore`](Self::restore) of the lent region `region`'s slots taken back whose bytes begin
    /// at `from` or past it (the lender keeps the rest).
    pub fn restore_region(&mut self, region: usize, after: Mark, from: u64) {
        for lent in self.lent.iter_mut().filter(|lent| lent.out && lent.region == region && lent.offset >= from) {
            lent.out = false;
            let entry = &mut self.slots[lent.slot];
            entry.taken_back = false;
            self.classes[entry.class].lent_active += 1;
            entry.guards[0] = Some(after);
            self.classes[entry.class].free.push_back(lent.slot);
        }
        self.refresh_all_cold_capacities();
    }

    /// The lent slots the store has (not taken back), and all of them.
    pub fn lent_slots(&self) -> (usize, usize) {
        (self.lent.iter().filter(|lent| !lent.out).count(), self.lent.len())
    }

}

impl Drop for DeviceExperts {
    fn drop(&mut self) {
        // Reads still in flight write into the arenas: let them land before the memory goes.
        let mut reading: u64 = self.host.iter().map(|slot| match slot.content {
            Content::Reading(left) => left as u64,
            _ => 0,
        }).sum();
        while reading > 0 && self.done_rx.recv().is_ok() {
            reading -= 1;
        }
        for class in &mut self.classes {
            // Stop the pinner and wait for it; the arenas it handed over but nobody took were
            // never used by a device: unpin each before it is freed.
            if let Some(mut pinner) = class.pinner.take() {
                pinner.stop.store(true, Ordering::Relaxed);
                if let Some(thread) = pinner.thread.take() {
                    let _ = thread.join();
                }
                while let Ok(Ok(mut arena)) = pinner.arenas.try_recv() {
                    // SAFETY: pinned by the pinner, never used by a device.
                    let _ = unsafe { transfer::unpin_host(arena.as_mut_slice().as_mut_ptr()) };
                }
            }
            if !self.settled {
                for arena in std::mem::take(&mut class.arenas) {
                    std::mem::forget(arena);
                }
                continue;
            }
            for arena in &mut class.arenas {
                // SAFETY: pinned before use; settle saw every copy from it finish.
                let _ = unsafe { transfer::unpin_host(arena.as_mut_slice().as_mut_ptr()) };
            }
        }
    }
}

#[cfg(test)]
mod cold_capacity_tests {
    use super::cold_capacity;

    #[test]
    fn adaptive_cold_capacity_scales_across_ram_and_vram_tiers() {
        // No host tier or no left-out experts (--expert-keep off): always 0.
        assert_eq!(cold_capacity(0, 120, 1, 320, 64), 0);
        assert_eq!(cold_capacity(262, 121, 1, 384, 0), 0);

        // Tight 64 GiB RAM (100 host/layer + 121 VRAM/layer < 320 active): surplus = 0 -> min(16, 100/8) = 12/layer.
        assert_eq!(cold_capacity(4000, 4855, 40, 40 * 320, 40 * 64), 500);
        // 16 GiB VRAM + 64 GiB RAM (UD-IQ1_M: 122 host/layer + 20 VRAM/layer < 320): surplus = 0 -> 15/layer.
        assert_eq!(cold_capacity(4900, 800, 40, 40 * 320, 40 * 64), 612);

        // 128 GiB RAM + 2x30 GiB VRAM during decode (lent slots active): surplus = 4855 + 10487 - 12800 = 2542 -> 1271 (~31.8/layer).
        assert_eq!(cold_capacity(10487, 4855, 40, 40 * 320, 40 * 64), 1271);
        // Same 128 GiB machine during streaming prefill (lent slots reclaimed -> 1887 VRAM): surplus = 0 -> shrinks to 16/layer (640).
        assert_eq!(cold_capacity(10487, 1887, 40, 40 * 320, 40 * 64), 640);

        // 256 GiB RAM (host capped at 12800 + 4855 VRAM): surplus = 4855 -> 2427 (~60.7/layer), bounded by max_cold (2560) and host/4 (3200).
        assert_eq!(cold_capacity(12800, 4855, 40, 40 * 320, 40 * 64), 2427);
        // Keep 352 (only 32 cold experts/layer = 1280 total): never exceeds max_cold_experts.
        assert_eq!(cold_capacity(14080, 4855, 40, 40 * 352, 40 * 32), 1280);
    }
}
