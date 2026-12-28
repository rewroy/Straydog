//! DeepSeek-V4.1 on one GPU or across several, composed from the generic ops: dense weights
//! resident, routed experts in the expert store's tiers (VRAM slots, a host tier, the files;
//! src/experts.rs), and the sequence state a forward pass continues (window rings, compressed
//! rows and index keys, compression tails, the Engram history).
//! Checked against the CPU reference by examples/ds41_gpu and examples/ds41_chat.
//!
//! Across several devices every layer is split (tensor parallel): a device runs its share of the
//! attention heads (its rows of q_b, its sinks, its groups of wo_a and their columns of wo_b), its
//! rows of the head, and its rows of every expert, shared and routed: of gate and up its share of
//! the expert's width, of down its share of the output. Each device's store holds its rows of the
//! experts, so a missing expert comes over every device's bus at once (each a share of it) and the
//! devices' drive reads run side by side; every route runs on every device, so the work is even.
//! The rest is replicated, computed alike on every device. Every device sums the devices' parts
//! in device order after the attention, of the experts' activations (each device's share of the
//! width) and after the experts, so all hold the same values.
//!
//! A pass runs layer by layer over all its tokens (up to `Settings::rows`): a layer's attention a
//! batch of rows at a time, then its experts over all the rows, each routed expert read once for
//! them all (in waves, the next wave's fills behind the one computing). Only the last row's output
//! leaves a pass, and the decoder (the layers from the last kv source on) reaches back only through
//! its sliding windows: of a pass of n rows layer k computes the last 1 + (layers - 1 - k) x
//! (window - 1) and the K/V of the window - 1 rows before them, while the kv source still
//! compresses every row (the decoder's compressed rows and index keys). The state a later pass
//! continues (window rings, compressed rows, their tails and index keys) is that of every row
//! computed; DS41_FULL_DECODER computes every row, for comparisons.
//!
//! A pass of up to [`VERIFY_ROWS`] tokens can be taken back but for its first few ([`Engine::rewind`]):
//! it keeps the counters of the sequence state from before it, and each ratio-2 kv source's
//! compressor rows of its tokens (one of them waits in the source's tail after a rewind). A
//! verify pass ([`Engine::verify`]) is such a pass computing every row in every layer, with every
//! token's logits: those decode gives the tokens one at a time, bit for bit (every op of a few
//! rows computes each row as it would alone), so drafted tokens can be checked and the rejected
//! ones taken back.
//!
//! A decode row can predict the next layer's experts (its router on this layer's input) and
//! prefetch the DS41_PREDICT best (up to 8) from the host tier, DS41_PREDICT_DRIVE also from the
//! drive. It is off: on two GPUs most of the prefetches were never used, and each one cost an
//! upload and, the tiers being exclusive, a write-back over the GPU's bus.

use std::collections::{BTreeMap, HashMap};
use std::ffi::c_void;
use std::sync::mpsc::channel;
use std::sync::Arc;

use rayon::prelude::*;

use super::{Gating, Hparams, Rope};
use crate::arch::{Tensor, Tensors};
use crate::experts::{select, taken_up_to, Counts, DeviceExperts, Layout, Role};
use crate::formats;
use crate::gpu::{ledger, Backend, Result};
use crate::ops::{self, Buffer, Linear};
use crate::transfer::Stream;

mod vision;
pub use vision::{encode_image_rows, IMAGE_TOKEN};


mod attention;
mod routed;
mod run;
mod shard;
mod snapshot;

pub use attention::{
    divided, forward_split, pass_row_bytes, verify_split, work_fixed_bytes, ATTENTION_ROWS,
};
#[allow(unused_imports)]
use attention::*;

#[allow(unused_imports)]
use routed::*;

pub use snapshot::{full_snapshot_bytes, score_bytes, snapshot_bytes, Snapshot};
#[allow(unused_imports)]
use snapshot::*;

type P = *const c_void;
type M = *mut c_void;

/// The error of a pass whose cross-device wait gave up. Its results are void but the devices are
/// sound (the next linked pass starts the links over), so a reset engine takes the next request.
pub const VOID_PASS: &str = "a DeepSeek-V4.1 part link's wait gave up: the pass is void";

/// DS41_PROFILE=host+stamps's points of a decode layer, in the order device 0 reaches them.
#[derive(Clone, Copy)]
enum Stamp {
    LayerStart,
    /// The Engram (if any) is in; the attention's hyper-connection step is next.
    AttentionStart,
    /// The hyper-connection step before the attention is done (device 0, recorded with it).
    HcDone,
    /// The attention's output is complete on this device (summed over the part link in decode).
    AttentionDone,
    /// The routes are out (the shared expert's gate and up are next).
    Routed,
    /// The shared expert's gate and up are done.
    SharedDone,
    /// The host has the routes (queued right after its wait).
    RoutesTaken,
    /// The routed experts' first launch.
    ExpertsStart,
    /// The experts VRAM held: their gate and up are done (decode with misses).
    HitsDone,
    /// The missed experts' gate and up are done (they waited for their reads).
    MissesDone,
    /// The activations are summed across the devices.
    ActivationsSummed,
    LayerEnd,
}

impl Stamp {
    const COUNT: usize = 12;
}

/// DS41_PROFILE=host+stamps's points of a decode pass apart from its layers (after them in the
/// buffer): the pass's first launch, and the head's end.
const PASS_STAMPS: usize = 2;

/// The stamps' device buffer (a u64 a point of a layer) and its clock's rate.
struct Stamps {
    buffer: Buffer,
    khz: f64,
    /// The last decode pass's last layer's end and its head's (0: none), for the gap to the next.
    last_end: Option<(u64, u64)>,
    /// The pass's routed experts so far, counted at the host: the union over its layers, those VRAM did not
    /// hold, and of those the host tier did not hold ready (a drive read).
    experts: [u32; 3],
}

pub struct Settings {
    /// Longest sequence (positions) the state holds.
    pub context: usize,
    /// Most tokens one forward pass takes (at least the batch). A pass runs layer by layer over all
    /// of them, and its buffers of every row hold them all: the stream and its coefficients, the
    /// attention's and the experts' inputs and outputs, ~0.3 MB a row on each device ([`pass_row_bytes`]).
    pub rows: usize,
    /// Rows the attention and the hyper-connections run at a time within a pass (the window rings
    /// hold this many beyond the window).
    pub batch: usize,
    /// Experts the VRAM cache holds, per device (with experts split across n devices, each holds
    /// n times as many shares of experts in the same memory).
    pub expert_slots: usize,
    /// Bytes of host tier (page-locked memory) for experts VRAM evicts, per device.
    pub host_expert_bytes: u64,
    pub scratch_bytes: u64,
    /// FP16 operands (F32 sums and output) for the products of a pass of at least [`HALF_ROWS`] rows: the
    /// shared/routed FFN GEMMs, and through the devices' GEMM policy every other projection over
    /// its rows (attention, index, router, Engram). Fewer rows stay F32; up to four rows GEMV.
    pub half_gemm: bool,
    /// The layers this engine runs: the first embeds the tokens, the last has the head, and an
    /// engine between takes the stream the one before hands over (see [`forward_split`]).
    pub layers: std::ops::Range<usize>,
    /// Optional routed-expert keep table for DeepSeek-V4.1-Flash-1214 (None: all experts exact).
    pub expert_keep: Option<Arc<super::ranking_1214::ExpertKeep>>,
    /// Number of independent full-length S1 VRAM state slots (each separately lent via `lend_region`).
    /// 0 or 1 places the standard single-slot layout with zero overhead.
    pub state_slots: usize,
}

#[derive(Clone)]
struct Dense {
    buffer: Buffer,
    kind: u32,
    dims: Vec<usize>,
}

/// An expert (or a device's rows of it) laid out as a slot: gate, up and down at byte offsets of
/// one buffer.
#[derive(Clone, Copy)]
struct Slot {
    buffer: Buffer,
    offsets: [u64; 3],
    kinds: [u32; 3],
}

/// A device's rows of every expert: gate and up rows [ffn.0, ffn.0 + ffn.1), down rows
/// [hidden.0, hidden.0 + hidden.1).
#[derive(Clone, Copy)]
struct Rows {
    ffn: (usize, usize),
    hidden: (usize, usize),
}

impl Rows {
    fn of(part: usize, parts: usize, ffn: usize, hidden: usize) -> Rows {
        Rows { ffn: (part * ffn / parts, ffn / parts), hidden: (part * hidden / parts, hidden / parts) }
    }

    fn split(&self, stages: i32) -> ops::ExpertSplit {
        ops::ExpertSplit { ffn_first: self.ffn.0 as u64, ffn_rows: self.ffn.1 as u64, hidden_first: self.hidden.0 as u64,
                           hidden_rows: self.hidden.1 as u64, stages, send: 0, more: 0, send_at: 0 }
    }

    /// [`Rows::split`] whose down stage completes this device's part of a part link's sum on
    /// `channel`, sending it.
    fn sending(&self, stages: i32, channel: u32) -> ops::ExpertSplit {
        ops::ExpertSplit { send: channel as i32 + 1, ..self.split(stages) }
    }

    /// The gate/up stage sending its columns of the product as part of a part link's sum on
    /// `channel`, at `at` floats into the inbox; with `more`, a later call sends the sum's other
    /// values and completes it.
    fn sending_product(&self, channel: u32, at: usize, more: bool) -> ops::ExpertSplit {
        ops::ExpertSplit { send: channel as i32 + 1, more: i32::from(more), send_at: at as u64, ..self.split(1) }
    }
}

/// The part links' channels (see `Engine::linked`): the attention's output, the experts', and the
/// experts' activations (their gate and up, the shared expert's too, each device its columns).
const ATTENTION: u32 = 0;
const EXPERTS: u32 = 1;
const ACTIVATIONS: u32 = 2;

/// A kv source layer's compressed rows so far (one per group of `ratio` positions), and the rows
/// of its current incomplete group (`tail`).
struct Source {
    ratio: usize,
    groups: usize,
    tail: usize,
}

/// A device's copy of a kv source layer's compressed rows and index keys (BF16: the readers take
/// them through tagged pointers, [`state_tagged`]), and of the rows of its incomplete group (at most
/// one: the ratio is 1 or 2).
#[derive(Clone, Copy)]
struct SourceRows {
    rows: Buffer,
    keys: Buffer,
    tail_kv: Buffer,
    tail_gate: Buffer,
    /// The compressor rows of the last pass that can be taken back (of more than one token, the
    /// ratio 2), after the row waiting before it: what a rewind leaves in the tail.
    pass_kv: Buffer,
    pass_gate: Buffer,
    /// The compressor row a pass over the captured position left waiting there ([`Engine::capture_at`]).
    mark_kv: Buffer,
    mark_gate: Buffer,
}

/// A kv source's compressed rows or index keys lent to the device's expert store past the
/// sequence's reach ([`Engine::reserve_state`]): the store's region, the source's ratio, a group's
/// bytes there, the buffer's bytes, and how far from its start the store has given them back.
#[derive(Clone, Copy)]
struct StateRegion {
    region: usize,
    ratio: usize,
    row_bytes: u64,
    bytes: u64,
    reclaimed: u64,
}

/// A batch buffer lent to the device's expert store past the rows a pass uses ([`Engine::reserve_rows`]):
/// the store's region, the bytes a row takes there (for the index scores, a group of a row: they take
/// a position's group each), the buffer's bytes, and how far from its start the store has given them back.
#[derive(Clone, Copy)]
struct RowRegion {
    region: usize,
    unit: u64,
    by_groups: bool,
    bytes: u64,
    reclaimed: u64,
}

impl RowRegion {
    /// The bytes from its start that a pass of `rows` rows fills, `groups` positions' groups each for the
    /// index scores, in whole MiB (the least the store need give back at a time).
    fn need(&self, rows: u64, groups: u64) -> u64 {
        (rows * if self.by_groups { groups * self.unit } else { self.unit }).next_multiple_of(1 << 20).min(self.bytes)
    }
}

/// Tokens past a pass's reach its kv source buffers are taken back for (the next passes'
/// groups), and past which, the sequence shorter, they go back to the expert store.
const STATE_AHEAD: usize = 4096;
const STATE_KEEP: usize = 16384;
/// The least batch buffer worth lending to the expert store (about a slot).
pub(super) const ROWS_LEAST: u64 = 4 << 20;

/// A BF16 state buffer as the kernels take it: its address with bit 0 set (gpu/ops.hpp state_tag).
fn state_tagged(buffer: &Buffer) -> M {
    buffer.base().wrapping_byte_add(1)
}

/// The address `values` BF16 values into a state buffer.
fn halves_at(buffer: &Buffer, values: usize) -> M {
    buffer.base().wrapping_byte_add(values * 2)
}

/// The sequence state before the last pass that can be taken back ([`Engine::rewind`]): its first
/// position, its tokens, and each kv source's groups and rows waiting.
struct Rewind {
    start: usize,
    rows: usize,
    sources: BTreeMap<usize, (usize, usize)>,
}

/// A pass's work buffers. Those of every row (the stream and its coefficients, the attention's and
/// the experts' inputs and outputs, positions, selections and routes) hold a pass's rows and start
/// at a row in a [`view`](Work::view), so a batch of rows uses its own; the attention's scratch
/// holds a batch, the experts' a few rows over their slots or many rows' routes expert by expert.
#[derive(Clone)]
struct Work {
    // of every row
    stream: Buffer,
    stream2: Buffer,
    pre_a: Buffer,
    post_a: Buffer,
    comb_a: Buffer,
    pre_f: [Buffer; 2],
    post_f: Buffer,
    comb_f: Buffer,
    identity: Buffer,
    x: Buffer,
    out: Buffer,
    /// With several devices: this device's parts of the attention's and the experts' outputs (of
    /// the experts', its columns; the others stay zero).
    parts: [Buffer; 2],
    /// positions, ring rows and visible[1..=2]: four segments of a pass's own rows, one allocation.
    /// A longer pass's arena keeps the four apart and uploads them one by one.
    schedule: Buffer,
    positions: Buffer,
    ring_rows: Buffer,
    visible: [Buffer; 3],
    /// Per index source layer: its top-k compressed rows of each row.
    chosen: BTreeMap<usize, Buffer>,
    /// Each row's candidate blocks, from the candidate source's indexer for the later ones (a slot
    /// when the layers have none).
    candidates: Buffer,
    /// The routes and their weights (after a decode row's routes, its predictions of the next
    /// layer's experts).
    ids: Buffer,
    weights: Buffer,
    // of a batch
    qr: Buffer,
    /// A decode row's normed q_a (its norm fused into q_b's launch: see attention_ops).
    qn: Buffer,
    q: Buffer,
    kv: Buffer,
    attended: Buffer,
    low: Buffer,
    pool_kv: Buffer,
    pool_gate: Buffer,
    group_positions: Buffer,
    index_q: Buffer,
    index_w: Buffer,
    scores: Buffer,
    router: Buffer,
    all_rows: Buffer,
    engram_rows: Buffer,
    engram_kv: Buffer,
    head: Buffer,
    /// hc_step's partial sums and counters.
    hc_workspace: Buffer,
    /// With two devices, the other's part of a batch's attention output, copied over (ops::sum_devices_start).
    inbox: Buffer,
    /// The experts of a few rows over their slots: with several devices, this device's share of
    /// the experts' activations (per route a row of the expert width, its share filled; two, used
    /// by waves in turn) and their sum; on one device, the activations.
    products: [Buffer; 2],
    product: Buffer,
    hidden: Buffer,
    /// The experts of many rows, expert by expert: the routes grouped by expert (rows and
    /// weights), an expert's rows of the input, its gate and up (this device's columns; the others
    /// stay zero), the activations of a wave's routes and (several devices) their sum, and an
    /// expert's output (this device's columns).
    route_rows: Buffer,
    route_weights: Buffer,
    xe: Buffer,
    gate: Buffer,
    up: Buffer,
    act: Buffer,
    act_sum: Buffer,
    y: Buffer,
    /// For the grouped WMMA kernels (an FP16 pass on RDNA4, see `Engine::experts_grouped`): the
    /// input rows in FP16, a wave's FP16 products (the device's share of the expert width) and,
    /// with several devices, their summed activations in FP16; and each launch's group and tile
    /// lists.
    xh: Buffer,
    ph: Buffer,
    ah: Buffer,
    /// A pass's waves' routes by row (`moe::Grouped::by_row`): each wave's outputs added to their
    /// rows in one launch.
    by_row: Buffer,
    tables: Buffer,
    /// Values a row of the buffers of every row: hc, width, routes, selections, candidate blocks.
    widths: (usize, usize, usize, usize, usize),
}

/// Experts acquired at a time by a pass of many rows (each wave's reads overlap the one before's
/// compute), fewer when a size of experts has few slots (DeviceExperts::wave_limit).
const WAVE: usize = 32;
/// Experts of the next layer a decode row predicts from its router applied to this layer's input:
/// the 8 best hold 79% of the 6 it takes.
const PREDICTED: usize = 8;
/// A pass whose next layer routes at least this many times as many times as there are experts
/// prefetches every expert of the next layer (then each used with near certainty: of 4 x 384 routes
/// all but 1.8% of the experts).
const AHEAD: usize = 4;
/// Passes of up to this many rows run the routed experts over their slots (decode); longer ones
/// expert by expert.
const SLOT_ROWS: usize = 6;
/// Most tokens a pass that can be taken back takes, a verify pass among them: its experts run over
/// their slots, and every op of it computes each row as it would alone.
pub const VERIFY_ROWS: usize = SLOT_ROWS;
/// Rows the fused router (the router's GEMV and its routes in one launch) takes at once, and publishes to the route mailbox.
const ROUTER_ROWS: usize = SLOT_ROWS;

/// Per-slot input to [`Engine::forward_batch`].
pub struct BatchSlotInput<'a> {
    pub slot: usize,
    pub tokens: &'a [u32],
}

/// Per-slot output returned by [`Engine::forward_batch`].
pub struct BatchSlotOutput {
    pub slot: usize,
    pub row_off: usize,
    pub rows: usize,
    pub pos0: usize,
    pub logits: Vec<f32>,
}

/// Logical key for an E2 batched layer graph (mapped via bounded LRU to `(1u64 << 63) | phys_id`,
/// disjoint from E1 keys whose bit 63 is 0).
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(super) struct E2GraphKey {
    pub(super) layer: usize,
    pub(super) segment: u8,
    pub(super) expand: bool,
    pub(super) pre_previous: Option<usize>,
    pub(super) publish: bool,
    pub(super) merged: bool,
    pub(super) slots: Vec<(usize, usize, bool)>,
}

/// Bounded LRU table mapping logical [`E2GraphKey`]s to physical graph IDs `(1u64 << 63) | id`.
pub(super) struct E2GraphCache {
    seen: HashMap<E2GraphKey, u8>,
    entries: HashMap<E2GraphKey, (u64, u64)>, // (phys_id, last_used)
    free_ids: Vec<u64>,
    clock: u64,
    next_id: u64,
    max_entries: usize,
}

/// Maximum number of logical keys tracked in `seen` before unpromoted entries are pruned.
const MAX_E2_SEEN: usize = 1024;

impl E2GraphCache {
    pub(super) fn new(max_entries: usize) -> Self {
        Self {
            seen: HashMap::new(),
            entries: HashMap::new(),
            free_ids: Vec::new(),
            clock: 0,
            next_id: 0,
            max_entries: max_entries.max(1),
        }
    }

    pub(super) fn phys_key(phys_id: u64) -> u64 {
        (1u64 << 63) | phys_id
    }

    /// Record a visit to `key`. Returns `(should_capture, existing_phys_id)`:
    /// - `(false, Some(id))`: already cached; caller should replay `phys_key(id)`.
    /// - `(true, None)`: warmed (`seen >= 1`); caller should capture and commit via `commit`.
    /// - `(false, None)`: cold (`seen == 0`); caller runs ungraphed once to warm allocations/state.
    pub(super) fn lookup(&mut self, key: &E2GraphKey) -> (bool, Option<u64>) {
        self.clock = self.clock.wrapping_add(1);
        if let Some((phys_id, last_used)) = self.entries.get_mut(key) {
            *last_used = self.clock;
            return (false, Some(*phys_id));
        }
        if !self.seen.contains_key(key) && self.seen.len() >= MAX_E2_SEEN {
            self.seen.retain(|k, _| self.entries.contains_key(k));
        }
        let count = self.seen.entry(key.clone()).or_insert(0);
        if *count == 0 {
            *count = 1;
            (false, None)
        } else {
            (true, None)
        }
    }

    /// Reserve a physical ID (reusing freed IDs first, then bumping up to `max_entries`, then
    /// evicting the LRU entry immediately so a failed partial capture on shard 0 can never leave
    /// a stale host mapping pointing at an overwritten GPU graph).
    pub(super) fn reserve_id(&mut self) -> u64 {
        if let Some(id) = self.free_ids.pop() {
            return id;
        }
        if (self.next_id as usize) < self.max_entries {
            let id = self.next_id;
            self.next_id += 1;
            return id;
        }
        let victim = self
            .entries
            .iter()
            .min_by_key(|(_, (_, last_used))| *last_used)
            .map(|(k, &(id, _))| (k.clone(), id));
        if let Some((victim_key, id)) = victim {
            self.entries.remove(&victim_key);
            id
        } else {
            0
        }
    }

    /// Return a reserved physical ID back to the free list when capture fails before `commit`.
    pub(super) fn recycle_id(&mut self, phys_id: u64) {
        if !self.free_ids.contains(&phys_id) {
            self.free_ids.push(phys_id);
        }
    }

    pub(super) fn commit(&mut self, key: E2GraphKey, phys_id: u64) {
        self.clock = self.clock.wrapping_add(1);
        self.entries.insert(key, (phys_id, self.clock));
    }

    pub(super) fn invalidate(&mut self, key: &E2GraphKey) {
        if let Some((id, _)) = self.entries.remove(key) {
            self.recycle_id(id);
        }
    }
}

/// Bounded number of E2 per-layer GPU graphs kept per shard (covers all 12 two-slot row shapes
/// across all 40 layers with headroom and LRU replacement).
pub(super) const MAX_E2_GRAPHS: usize = 512;

/// Per-slot rewind record saved by [`Engine::forward_batch`] for [`Engine::commit_batch_slot`].
pub(super) struct BatchSlotRewind {
    pub(super) slot: usize,
    pub(super) row_off: usize,
    pub(super) start: usize,
    pub(super) rows: usize,
    pub(super) sources: BTreeMap<usize, (usize, usize)>,
}

/// Per-S1-slot device-side KV buffers parked when inactive (swapped into `Shard` in O(1) on switch).
struct ShardSlot {
    rings: BTreeMap<usize, Buffer>,
    sources: BTreeMap<usize, SourceRows>,
    state_regions: Vec<StateRegion>,
}

/// Per-S1-slot engine cursor parked when inactive (swapped into `Engine` in O(1) on switch).
struct EngineSlot {
    position: usize,
    history: Vec<u32>,
    sources: BTreeMap<usize, Source>,
    held: usize,
    width_passes: [u32; VERIFY_ROWS + 1],
}

/// One device's share of the engine: its weights (its parts of the split ones), its copy of the
/// sequence state and work buffers, and its expert store.
struct Shard {
    /// Seconds starting the GPU, its buffers/store and the F32/FP16 GEMM warm-ups.
    startup: [f64; 5],
    /// This device's rows of the experts.
    rows: Rows,
    gpu: Backend,
    dense: HashMap<String, Dense>,
    /// Per layer: this device's rows of the shared expert, as a slot.
    shared: HashMap<usize, Slot>,
    scratch: Buffer,
    rings: BTreeMap<usize, Buffer>,
    sources: BTreeMap<usize, SourceRows>,
    /// Inactive S1 state slots (`inactive_slots[active_slot]` is always `None`).
    inactive_slots: Vec<Option<ShardSlot>>,
    /// A batch's new compressed rows, then their index keys, in F32 (none without kv sources).
    staging: Option<Buffer>,
    plain: Buffer,
    compressed_rope: Buffer,
    /// The pass's buffers (see [`Engine::select_work`]).
    work: Work,
    /// Its own buffers, with those of every row for [`OWN_ROWS`] (a pass of more takes `arena`'s).
    own: Work,
    /// The buffers of every row of a pass of more than [`OWN_ROWS`] (laid out for its rows by
    /// [`Work::in_arena`]), lent to the expert store between such passes (DS41_LEND=0: not lent).
    arena: Option<Buffer>,
    shape: RowShape,
    /// The bytes of `arena` the store gave back for the passes since the last of a few rows, and
    /// the store's region `arena` is (none: not lent).
    reclaimed: u64,
    arena_region: Option<usize>,
    /// The ring of a prompt pass's FP16 expansions (the native side's: [`EXPANSIONS`]), the store's region it is lent to between
    /// prompt passes (none: not lent), and whether a prompt pass has it back.
    expansions: Option<Buffer>,
    expansion_region: Option<usize>,
    expansions_back: bool,
    /// The tail of `scratch` past [`DECODE_SCRATCH`], lent to the expert store during decode/verify
    /// (reclaimed partially for short prompts and fully for long prompts).
    scratch_region: Option<usize>,
    scratch_reclaimed: u64,
    /// The kv sources' buffers lent to the store too.
    state_regions: Vec<StateRegion>,
    /// And the batch buffers a pass fills only as far as its rows (the index scores, queries, attended rows).
    row_regions: Vec<RowRegion>,
    experts: DeviceExperts,
    checks: Option<SlotChecks>,
    /// The routers' image biases (every layer's, one after another), uploaded with the first image.
    image_bias: Option<Buffer>,
    /// With a DSpark drafter (on every device): the target features of a pass's last
    /// [`TAP_ROWS`] rows, rows of [`TAP_LAYERS`] x width (see [`tap_features`]).
    tap: Option<Buffer>,
}

/// VRAM a device keeps for the FP16 weights of one prompt-pass layer, reused by that layer's later
/// batches ([`Backend::keep_expansions`]). On DeepSeek-V4.1-Flash with two devices, one layer of
/// dense products (attention, indexer, compressor, router and the shared expert) is at most 187 MiB.
/// `engram_kv` is 300 MiB, so a ring that holds only the layer refuses it and every attention batch
/// expands it again. 512 MiB holds `engram_kv` and that layer together (about 496 MiB at the fullest
/// layer); the next layer starts over the ring.
pub const EXPANSIONS: u64 = 512 << 20;
/// Permanent decode/verify scratch kept unreclaimed (sparse attention for <= 6 rows needs < 8 MiB).
pub(crate) const DECODE_SCRATCH: u64 = 16 << 20;
/// Scratch ceiling for short prompts (7..=OWN_ROWS), leaving the rest of the 512 MiB scratch lent.
pub(super) const SHORT_PROMPT_SCRATCH: u64 = 80 << 20;
/// Passes of a width before its layers' graphs start to be recorded, one layer a pass.
const GRAPHS_AFTER: usize = 16;

/// The target layers whose input streams DSpark reads (the mean of their hc copies), in order.
pub const TAP_LAYERS: [usize; 3] = [37, 38, 39];
/// The rows of a pass whose features are kept: DSpark's window of history (and the rows every
/// tapped layer computes after a prefill's pruning, [`Engine::rows_of`]).
pub const TAP_ROWS: usize = 128;

/// A drafter's view of one of an engine's devices ([`Engine::beside`]): the device; its tap, the
/// last pass's last min(n, [`TAP_ROWS`]) rows of [`TAP_LAYERS`] x width, in order; and its rows of
/// the head (output.weight), `head_rows` rows from `head_first`.
pub struct Beside<'e> {
    pub gpu: &'e mut Backend,
    pub tap: Buffer,
    pub head: Buffer,
    pub head_kind: u32,
    pub head_first: usize,
    pub head_rows: usize,
}

/// Rows of a pass on a device's own buffers of every row: decode, verify, a short prompt. A
/// longer pass takes the arena lent to the expert store back as far as its rows reach (T8).
pub const OWN_ROWS: usize = 64;
/// The least rows a product takes GEMM for (the devices' default).
const GEMM_MIN_BATCH: u64 = 8;

/// The fewest rows of a prompt pass whose products take FP16 operands (with `--gemm fp16`). A pass of fewer rows (the short one
/// before a reply's generation prompt, a short message) takes F32 and the routed GEMVs of a few rows, which cost a row about what a
/// decode pass costs. At 32, a request that added 9 to 32 tokens to a held conversation waited longer for its pass than one that
/// added 36 to 88 (two R9700, UD-IQ1_M, `--vram 30`): 12 tokens 358-403 ms, 20 tokens 534-562, 28 tokens 651-682, 32 tokens 728,
/// against 233-324 ms for 36 to 88. At 8 the same requests take 144-155, 189-200, 201-237 and 252 ms, and a new conversation of 36
/// tokens 328 ms where it took 401.
pub(crate) const HALF_ROWS: usize = 8;
/// A wave's group and tile lists for the grouped WMMA kernels (32 experts' groups and their 64-row
/// tiles of up to a pass's routes take ~11 KB).
const SLOT_TABLE_BYTES: u64 = 64 << 10;

/// The most waves of a layer whose outputs go to their rows in a launch a wave (`Work::by_row`);
/// a layer of more scatters an expert at a time.
const BY_ROW_WAVES: usize = 16;

/// What sizes a device's buffers of every row: hc, width, routes a row, the experts' width,
/// selections a row, the index source layers (in order), whether the device has parts of sums,
/// and the routes a wave of a pass's experts takes at most.
#[derive(Clone)]
struct RowShape {
    hc: usize,
    w: usize,
    k: usize,
    ff: usize,
    top_k: usize,
    chosen: Vec<usize>,
    blocks: usize,
    split: bool,
    capacity: usize,
}

impl RowShape {
    /// The floats of each buffer of every row but identity for a pass of `rows`, in the order
    /// [`Work::in_arena`] lays them out.
    fn floats(&self, rows: usize) -> Vec<usize> {
        let (hc, w, k, ff) = (self.hc, self.w, self.k, self.ff);
        let split = if self.split { rows } else { 0 };
        // a wave's activations: at most the pass's routes and a wave's
        let routes = (rows * k).min(self.capacity).max(rows);
        let mut floats = vec![rows * hc * w, rows * hc * w, rows * hc, rows * hc, rows * hc * hc, rows * hc, rows * hc, rows * hc,
                              rows * hc * hc, rows * w, rows * w, split * w, split * w, rows, rows, rows, rows, rows];
        floats.extend(self.chosen.iter().map(|_| rows * self.top_k));
        floats.push(rows * self.blocks);
        // (y: a wave's routes' outputs; xh, ph and ah: halves, two to a float; by_row: i32 values)
        floats.extend([rows * k + PREDICTED, rows * k, rows * k, (rows * k).max(PREDICTED), rows * w, rows * ff, rows * ff,
                       routes * ff, if self.split { routes } else { 0 } * ff, routes * w, rows * w / 2, routes * ff / 2, routes * ff / 2,
                       BY_ROW_WAVES * (rows + 1) + rows * k]);
        floats
    }

    /// The bytes those buffers take one after another, each from a 256-byte boundary.
    fn bytes(&self, rows: usize) -> u64 {
        self.floats(rows).iter().fold(0, |at: u64, &floats| at.next_multiple_of(256) + (floats.max(1) * 4) as u64)
    }
}

/// Rows from which a pass sends its embeddings once and repeats them on the devices.
const REPEATED_ROWS: usize = 256;


pub struct Engine<'a, T: Tensors> {
    /// Shared, so a pass takes the parameters without copying the Engram tables' metadata.
    hp: std::rc::Rc<Hparams>,
    tensors: &'a T,
    settings: Settings,
    /// One per device; a layer's work is split across them.
    shards: Vec<Shard>,
    position: usize,
    history: Vec<u32>,
    ring: usize,
    /// The least ratio of an indexing layer's compression (its scores take a position's group each, per ratio positions).
    index_ratio: usize,
    sources: BTreeMap<usize, Source>,
    /// The first layer of the decoder (the last kv source), whose layers run only the rows the last
    /// row's output needs (see the module documentation); None: every layer runs every row.
    decoder: Option<usize>,
    /// The last rows of the running pass whose outputs leave it: 1, every row of a verify pass.
    outputs: usize,
    /// The state before the last pass, when it can be taken back.
    rewind: Option<Rewind>,
    /// The position whose state the next passes keep a copy's worth of ([`Engine::capture_at`]): the pass that runs over it
    /// computes the window rows behind it too and keeps its compressor rows there; None: no pass does.
    capture: Option<usize>,
    /// The kept tokens of the running pass at [`Engine::capture`] (its first `keep`), while it runs.
    pass_keep: Option<usize>,
    /// The state before the last pass and the tokens of it kept, when that pass ran over the captured position.
    captured: Option<(Rewind, usize)>,
    /// Tests only: passes left before one is made void as a part link's timeout makes it ([`Engine::void_pass_in`]).
    void_in: Option<usize>,
    /// Tests only: consecutive logit-reading passes forced to end void ([`Engine::void_next_passes`]).
    void_streak: usize,
    /// How many of a decode row's predicted next-layer experts are prefetched (DS41_PREDICT, up to
    /// [`PREDICTED`]; 0, the default, predicts nothing).
    prefetches: usize,
    /// Next-layer experts predicted by this pass, prefetched after the layer's own.
    predicted: Vec<usize>,
    /// An FP16 pass's waves of experts take the grouped WMMA kernels where the device has them
    /// (DS41_SLOT_WMMA=0: an expanded GEMM per expert).
    slot_wmma: bool,
    /// On two devices, a decode pass (one row) sums the parts of the attention's and the experts'
    /// outputs over part links: the kernels forming them send them to the other device, and the
    /// hyper-connection step after them adds the two as it reads them, in place of a sum's launch
    /// and its waits.
    linked: bool,
    /// The running pass uses the part links.
    link_pass: bool,
    /// A pass using the part links did not complete: the next starts their counts over.
    link_dirty: bool,
    /// A pass began and has not ended: its sums' counts may be out of step (a wait that gave up voids it).
    sums_dirty: bool,
    /// Passes run so far by their rows, to [`VERIFY_ROWS`].
    width_passes: [u32; VERIFY_ROWS + 1],
    /// When true (during startup `warm_all_slots` before `lend_spare`), capture verify graphs
    /// immediately on the first pass instead of waiting for `GRAPHS_AFTER + layer` (P1-4).
    force_graph_capture: bool,
    /// When true (Phase 3 Policy A: concurrent multi-pass prefill + decode), keep the prefill
    /// `arena` reclaimed across interleaved decode passes to avoid 10 GiB/GPU reclaim/restore churn.
    hold_prefill_arena: bool,
    /// The devices' GEMM policy as last set: FP16 operands (see [`Settings::half_gemm`]).
    half_policy: Option<bool>,
    /// With DS41_PROFILE set: seconds per phase, the GPUs synchronized at each phase's end
    /// (DS41_PROFILE=host: the host's time alone, nothing synchronized and graphs kept;
    /// DS41_PROFILE=host+stamps: device 0's time of each decode layer's steps as well).
    profile: Option<(std::time::Instant, BTreeMap<&'static str, f64>)>,
    profile_sync: bool,
    /// DS41_PROFILE=host+stamps: device 0's clock at points of every decode layer
    /// ([`Stamp`]), turned after each pass into "gpu: …" phases of the profile.
    stamps: Option<Stamps>,
    /// A pass's host-side rows, kept between passes: the embeddings repeated into the hc copies,
    /// and a layer's Engram rows decoded. New memory every pass (hundreds of MB) waited on the
    /// kernel's direct reclaim whenever the host ran short of free pages, seconds at a time.
    stream_rows: Vec<f32>,
    engram_values: Vec<f32>,
    /// The rows passes embed at image positions (ids from [`vision::IMAGE_TOKEN`]): each image
    /// span's first position and its rows ([`Engine::set_images`]).
    images: Vec<(usize, Arc<Vec<f32>>)>,
    /// The running pass's rows at image positions (ranges), which route with the image biases.
    image_rows: Vec<(usize, usize)>,
    /// Work::view calls the last decode token did not make because a graph replayed
    /// (DS41_COUNT_VIEWS; off, so it stays 0, unless that is set).
    views: ViewCounter,
    /// Position whose one-token schedule was queued after the previous logits' copy, before that
    /// copy was waited for. The next one-token pass there skips the upload.
    primed: Option<usize>,
    /// How far the sequence of a checkpoint still being copied reached ([`Engine::hold_state`]): its
    /// kv source rows stay out of the expert store until the copy is done.
    held: usize,
    /// Currently active S1 state slot (`0..state_slots`).
    active_slot: usize,
    /// Total placed S1 state slots (`>= 1`).
    state_slots: usize,
    /// Parked engine-side slot state (`slots_meta[active_slot]` is always `None`).
    slots_meta: Vec<Option<EngineSlot>>,
    /// Per-slot rewind snapshots captured by the most recent [`Engine::forward_batch`].
    batch_rewinds: Vec<BatchSlotRewind>,
    /// Bounded LRU cache of E2 batched per-layer GPU graphs.
    e2_graphs: E2GraphCache,
    /// Seconds each step of its start took (each device's, the dense weights'), for the load steps
    /// a server reports.
    pub startup: Vec<(String, f64)>,
}

/// A resident tensor (or a layer's shared expert: gate, up and down) for a device's upload thread.
enum Resident<'a> {
    Tensor(String, Tensor<'a>),
    Shared(usize, [Tensor<'a>; 3]),
    /// A tensor made at loading (name, kind, dims, bytes).
    Made(String, u32, Vec<usize>, Vec<u8>),
}

/// Engram's gate weights from its q and k norm weights apart: their product, F32 bytes.
fn engram_gate(q: &Tensor<'_>, k: &Tensor<'_>) -> Result<Vec<u8>> {
    if q.dims != k.dims {
        return Err("DeepSeek-V4.1 engram_q and engram_k differ in shape".into());
    }
    let (mut qs, mut ks) = (Vec::new(), Vec::new());
    formats::decode_into(q.kind, q.data, &mut qs)?;
    formats::decode_into(k.kind, k.data, &mut ks)?;
    Ok(qs.iter().zip(&ks).flat_map(|(a, b)| (a * b).to_le_bytes()).collect())
}

fn frequencies(dims: usize, rope: &Rope) -> Vec<f32> {
    let mut freqs: Vec<f64> = (0..dims / 2).map(|i| 1.0 / rope.base.powf((2 * i) as f64 / dims as f64)).collect();
    if let Some((factor, original, beta_fast, beta_slow)) = rope.yarn {
        let corrected =
            |rotations: f64| dims as f64 * (original / (rotations * 2.0 * std::f64::consts::PI)).ln() / (2.0 * rope.base.ln());
        let low = corrected(beta_fast).floor().max(0.0);
        let high = corrected(beta_slow).ceil().min(dims as f64 - 1.0);
        for (i, freq) in freqs.iter_mut().enumerate() {
            let smooth = 1.0 - ((i as f64 - low) / (high - low).max(1e-3)).clamp(0.0, 1.0);
            *freq = *freq / factor * (1.0 - smooth) + *freq * smooth;
        }
    }
    freqs.into_iter().map(|f| f as f32).collect()
}

fn row_bytes(kind: u32, cols: usize) -> Result<usize> {
    formats::matrix_bytes(kind, 1, cols).ok_or_else(|| format!("unsupported tensor type {kind}"))
}

/// Positions, ring rows, visible[1] and visible[2] of a pass of `n` tokens from `start`.
fn pass_schedule(start: usize, n: usize, ring: usize) -> (Vec<i32>, Vec<i32>, Vec<i32>, Vec<i32>) {
    let mut positions = Vec::with_capacity(n);
    let mut ring_rows = Vec::with_capacity(n);
    let mut visible1 = Vec::with_capacity(n);
    let mut visible2 = Vec::with_capacity(n);
    for p in start..start + n {
        positions.push(p as i32);
        ring_rows.push((p % ring) as i32);
        visible1.push((p + 1) as i32);
        #[allow(clippy::manual_div_ceil)] // visible groups of ratio 2
        visible2.push(((p + 1) / 2) as i32);
    }
    (positions, ring_rows, visible1, visible2)
}

/// Own-row buffers are four contiguous segments of one schedule. A longer pass's arena is not.
fn schedule_is_packed(work: &Work, rows: usize) -> bool {
    let stride = (work.positions.bytes / 4) as usize;
    stride > 0 && rows <= stride && work.ring_rows.bytes == work.positions.bytes
        && work.visible[1].bytes == work.positions.bytes && work.visible[2].bytes == work.positions.bytes
        && work.positions.bytes.checked_mul(4) == Some(work.schedule.bytes)
        && work.ring_rows.base() == work.positions.at(stride)
        && work.visible[1].base() == work.positions.at(stride * 2)
        && work.visible[2].base() == work.positions.at(stride * 3)
}

fn upload_rows(shard: &mut Shard, positions: &[i32], ring_rows: &[i32], visible1: &[i32], visible2: &[i32]) -> Result<()> {
    let work = &shard.work;
    if schedule_is_packed(work, positions.len()) {
        let stride = (work.positions.bytes / 4) as usize;
        let image = pack_schedule(stride, positions, ring_rows, visible1, visible2);
        shard.gpu.write_buffer(&work.schedule, 0, &image)
    } else {
        shard.gpu.write_buffer(&work.positions, 0, positions)?;
        shard.gpu.write_buffer(&work.ring_rows, 0, ring_rows)?;
        shard.gpu.write_buffer(&work.visible[1], 0, visible1)?;
        shard.gpu.write_buffer(&work.visible[2], 0, visible2)
    }
}

/// Host image of one upload into `schedule`: `stride` i32s each of positions, ring rows,
/// visible[1] and visible[2]. A pass's rows sit at the start of each segment.
fn pack_schedule(stride: usize, positions: &[i32], ring_rows: &[i32], visible1: &[i32], visible2: &[i32]) -> Vec<i32> {
    let n = positions.len();
    let mut packed = vec![0i32; stride * 4];
    packed[..n].copy_from_slice(positions);
    packed[stride..stride + n].copy_from_slice(ring_rows);
    packed[stride * 2..stride * 2 + n].copy_from_slice(visible1);
    packed[stride * 3..stride * 3 + n].copy_from_slice(visible2);
    packed
}

fn name(layer: usize, tensor: &str) -> String {
    format!("blk.{layer}.{tensor}.weight")
}

/// Columns [first, first + count) of every row of a `rows` x `cols` matrix, whole blocks only.
pub(super) fn columns(kind: u32, rows: usize, cols: usize, data: &[u8], first: usize, count: usize) -> Result<Vec<u8>> {
    let whole = row_bytes(kind, cols)?;
    let (skip, take) = (formats::matrix_bytes(kind, 1, first), formats::matrix_bytes(kind, 1, count));
    let (Some(skip), Some(take)) = (skip, take) else {
        return Err(format!("columns {first}..{} of a type {kind} matrix split a block", first + count));
    };
    let mut out = Vec::with_capacity(rows * take);
    for row in data.chunks_exact(whole).take(rows) {
        out.extend_from_slice(&row[skip..skip + take]);
    }
    Ok(out)
}

/// Minimum GPU 0 arena bytes when DeepSeek-V4.1's vision encoder is present (~970 MB weights + max 1024-token scratch + patches/out).
/// Lent back to the expert store between image requests so steady-state expert slots are unchanged.
pub const VISION_ARENA_MIN: u64 = 1_360 << 20;

impl<'a, T: Tensors> Engine<'a, T> {
    /// An engine over `devices`: one, or several splitting every layer (tensor parallel).
    pub fn new(hp: Hparams, tensors: &'a T, devices: &[usize], budget: u64, settings: Settings) -> Result<Engine<'a, T>> {
        let range = settings.layers.clone();
        if range.is_empty() || range.end > hp.layers.len() {
            return Err("DeepSeek-V4.1 engine layers outside the model".into());
        }
        for plan in &hp.layers[range.clone()] {
            if let Some(c) = plan.compressed.filter(|c| c.kv_source < range.start || c.index_source < range.start) {
                return Err(format!("DeepSeek-V4.1 layers {range:?} read layer {}'s compressed rows", c.kv_source.min(c.index_source)));
            }
        }
        if settings.batch == 0 || settings.rows == 0 {
            return Err("a DeepSeek-V4.1 pass takes rows".into());
        }
        let parts = devices.len();
        if parts == 0 || !hp.heads.is_multiple_of(hp.out_groups) || !hp.out_groups.is_multiple_of(parts)
            || !hp.vocabulary.is_multiple_of(parts) || !hp.expert_ff.is_multiple_of(parts) || !hp.width.is_multiple_of(parts)
        {
            return Err(format!("DeepSeek-V4.1 does not split over {parts} devices"));
        }
        // Each device's rows of each layer's experts as three roles of the files (a slot holds them
        // back to back).
        let files = tensors.files()?;
        let mut shards = Vec::with_capacity(parts);
        let mut startup = Vec::new();
        for (part, &device) in devices.iter().enumerate() {
            let rows = Rows::of(part, parts, hp.expert_ff, hp.width);
            let mut roles = vec![None; hp.layers.len()];
            for layer in range.clone() {
                let mut layer_roles = Vec::new();
                for (role, (first, count)) in [("ffn_gate_exps", rows.ffn), ("ffn_up_exps", rows.ffn), ("ffn_down_exps", rows.hidden)] {
                    let tensor_name = name(layer, role);
                    let tensor = tensors.tensor(&tensor_name)?;
                    let (file, base) = tensors.location(&tensor_name).ok_or("the expert store needs the model's files")?;
                    let bytes = row_bytes(tensor.kind, tensor.dims[0])?;
                    let stride = (bytes * tensor.dims[1]) as u64;
                    layer_roles.push(Role { file, base: base + (first * bytes) as u64, stride, bytes: (count * bytes) as u64 });
                }
                roles[layer] = Some(layer_roles);
            }
            let laying = std::time::Instant::now();
            let mut layout = Layout::new(&files, roles, tensors.verifier())?.with_experts(hp.experts);
            if let Some(keep) = &settings.expert_keep {
                layout = layout.with_active_experts(keep.keep());
            }
            let layout = Arc::new(layout);
            let laid = laying.elapsed().as_secs_f64();
            let vision_arena = if part == 0 && range.start == 0 && tensors.tensor("vision.patch_embed.proj.weight").is_ok() {
                VISION_ARENA_MIN
            } else {
                0
            };
            let mut shard = Shard::new(&hp, &settings, device, budget, layout, rows, parts, vision_arena)?;
            if let Some(keep) = &settings.expert_keep {
                let strict = keep.penalty().is_none() && std::env::var_os("DS41_CHECK_SLOTS").is_some();
                shard.experts.set_allowed(keep.filter(), strict);
            }
            if part == 0 {
                // (how far the store's evictions are from an LRU's and the best possible ones, on the uses it sees: a log line every
                // window of uses)
                shard.experts.observe_reuse();
            }
            let [init, buffers, store, f32_warm, f16_warm] = shard.startup;
            // (the wait before a server starts, by step: T161)
            startup.extend([(format!("GPU {device} expert layout"), laid), (format!("GPU {device} init"), init),
                            (format!("GPU {device} buffers"), buffers), (format!("GPU {device} expert store"), store),
                            (format!("GPU {device} F32 GEMM warm"), f32_warm), (format!("GPU {device} FP16 GEMM warm"), f16_warm)]);
            shards.push(shard);
        }
        let mut sources = BTreeMap::new();
        for (layer, plan) in hp.layers.iter().enumerate().filter(|(layer, _)| range.contains(layer)) {
            if let Some(c) = plan.compressed.filter(|c| c.kv_source == layer) {
                sources.insert(layer, Source { ratio: c.ratio, groups: 0, tail: 0 });
            }
        }
        let decoder = hp.layers.iter().enumerate().filter_map(|(layer, plan)| plan.compressed.filter(|c| c.kv_source == layer).map(|_| layer))
            .max().filter(|_| std::env::var_os("DS41_FULL_DECODER").is_none());
        let linked = shards.len() == 2;
        // A decode row's Q5_K/Q8_0 projections, IQ2 experts' gate/up and down (IQ2_S's down excepted) and
        // Q5_K shared expert take INT8 activations (the Q8 kernels: DS41_Q8=0 keeps them F32); with the FP16
        // prompt pass, a decode or verify pass's index and attention scores take FP16 operands (the GEMM policy
        // is F32 for those passes).
        let q8 = std::env::var("DS41_Q8").map_or(true, |value| value != "0");
        for shard in &shards {
            shard.gpu.decode_options(q8, settings.half_gemm)?;
        }
        if let [first, second] = &mut shards[..] {
            if linked {
                // (a row's output, or a decode row's activations: every route's and the shared expert's)
                Backend::link_parts(&mut first.gpu, &mut second.gpu, hp.width.max((hp.experts_used + 1) * hp.expert_ff) as u64)?;
                // (a short pass's sums: over flags on the devices, which a graph may record, in place of the host's events)
                Backend::link_sums(&mut first.gpu, &mut second.gpu, (VERIFY_ROWS * hp.width.max((hp.experts_used + 1) * hp.expert_ff)) as u64)?;
            }
        }
        let index_ratio = hp.layers.iter().enumerate()
            .filter_map(|(layer, plan)| plan.compressed.filter(|c| c.index_source == layer).map(|c| c.ratio)).min().unwrap_or(1).max(1);
        let state_slots = settings.state_slots.max(1);
        let slots_meta: Vec<Option<EngineSlot>> = (0..state_slots)
            .map(|slot| {
                if slot == 0 {
                    None
                } else {
                    Some(EngineSlot {
                        position: 0,
                        history: Vec::new(),
                        sources: sources
                            .iter()
                            .map(|(&layer, s)| (layer, Source { ratio: s.ratio, groups: 0, tail: 0 }))
                            .collect(),
                        held: 0,
                        width_passes: [0; VERIFY_ROWS + 1],
                    })
                }
            })
            .collect();
        let mut engine = Engine {
            ring: hp.window + settings.batch,
            index_ratio,
            decoder,
            outputs: 1,
            rewind: None,
            capture: None,
            pass_keep: None,
            captured: None,
            void_in: None,
            void_streak: 0,
            hp: std::rc::Rc::new(hp),
            tensors,
            settings,
            shards,
            position: 0,
            history: Vec::new(),
            sources,
            prefetches: std::env::var("DS41_PREDICT").ok().and_then(|n| n.parse::<usize>().ok()).unwrap_or(0).min(PREDICTED),
            predicted: Vec::new(),
            slot_wmma: std::env::var("DS41_SLOT_WMMA").map_or(true, |value| value != "0"),
            linked,
            link_pass: false,
            link_dirty: false,
            sums_dirty: false,
            width_passes: [0; VERIFY_ROWS + 1],
            force_graph_capture: false,
            hold_prefill_arena: false,
            half_policy: None,
            profile: std::env::var_os("DS41_PROFILE").map(|_| (std::time::Instant::now(), BTreeMap::new())),
            profile_sync: std::env::var("DS41_PROFILE").is_ok_and(|value| !value.starts_with("host")),
            stamps: None,
            stream_rows: Vec::new(),
            engram_values: Vec::new(),
            images: Vec::new(),
            image_rows: Vec::new(),
            views: ViewCounter::new(std::env::var_os("DS41_COUNT_VIEWS").is_some()),
            primed: None,
            held: 0,
            active_slot: 0,
            state_slots,
            slots_meta,
            batch_rewinds: Vec::new(),
            e2_graphs: E2GraphCache::new(MAX_E2_GRAPHS),
            startup,
        };
        if std::env::var("DS41_PROFILE").is_ok_and(|value| value == "host+stamps") {
            // (made before any graph is recorded: a recorded stamp keeps its address)
            let gpu = &mut engine.shards[0].gpu;
            let buffer = gpu.buffer(((engine.hp.layers.len() * Stamp::COUNT + PASS_STAMPS) * 8) as u64)?;
            let khz = gpu.debug_clock_khz()? as f64;
            engine.stamps = Some(Stamps { buffer, khz, last_end: None, experts: [0; 3] });
        }
        engine.charge(ledger::WORK);
        let (reading, uploading) = engine.upload_dense()?;
        engine.charge(ledger::WEIGHTS);
        engine.startup.extend([("dense read".to_string(), reading), ("dense upload after".to_string(), uploading)]);
        let staging = std::time::Instant::now();
        for shard in &mut engine.shards {
            shard.experts.prepare_staging()?;
        }
        engine.startup.push(("host staging ready".to_string(), staging.elapsed().as_secs_f64()));
        Ok(engine)
    }

    /// Every tensor of this engine's layers but the routed experts and the Engram tables, resident
    /// (with the head on the last engine): each device's parts of the divided ones (see the module
    /// documentation and [`divided`]), the rest whole; each shared expert's part as a slot. This
    /// thread takes the tensors from the source (which may check them as it hands them over), a
    /// thread per device uploads its parts of those taken before.
    /// Returns its seconds taking the tensors from the source (their authentication) and waiting
    /// for the uploads after.
    fn upload_dense(&mut self) -> Result<(f64, f64)> {
        let hp = self.hp.clone();
        let range = self.settings.layers.clone();
        let parts = self.shards.len();
        let mut names = Vec::new();
        if range.end == hp.layers.len() {
            names.extend(["output.weight".to_string(), "output_norm.weight".to_string()]);
        }
        for layer in range.clone() {
            for tensor in ["attn_norm", "attn_q_a", "attn_q_a_norm", "attn_q_b", "attn_kv", "attn_kv_a_norm", "attn_sinks",
                           "attn_output_a", "attn_output_b", "hc_attn_fn", "hc_attn_base", "hc_attn_scale", "hc_ffn_fn",
                           "hc_ffn_base", "hc_ffn_scale", "ffn_norm", "ffn_gate_inp", "attn_compressor_kv", "attn_compressor_gate",
                           "attn_compressor_norm", "indexer.attn_k", "indexer.k_norm", "indexer.attn_q_b", "indexer.proj",
                           "engram_kv", "engram_wkv", "engram_gate"] {
                names.push(name(layer, tensor));
            }
            names.push(format!("blk.{layer}.exp_probs_b.bias"));
        }
        // GGUFs that keep Engram's two norm weights apart (engram_q, engram_k): the gate the op
        // takes is their product (the gate others store; a product of BF16s is exact in F32)
        let mut gates = Vec::new();
        for layer in range.clone() {
            if let (Ok(q), Ok(k)) = (self.tensors.tensor(&name(layer, "engram_q")), self.tensors.tensor(&name(layer, "engram_k"))) {
                gates.push((name(layer, "engram_gate"), engram_gate(&q, &k)?, q.dims.clone()));
            }
        }
        let tensors = self.tensors;
        let copy = |tensor: &Tensor<'a>| Tensor { kind: tensor.kind, dims: tensor.dims.clone(), data: tensor.data };
        let mut authentication = names.clone();
        for layer in range.clone() {
            authentication.extend(["ffn_gate_shexp", "ffn_up_shexp", "ffn_down_shexp"].map(|role| name(layer, role)));
        }
        // When expert_keep is active, authenticate all 40 layers' router biases to verify the 1214 fingerprint
        // even under SplitMode::Layer (fail-closed against 1017 or router-modified checkpoints).
        if self.settings.expert_keep.is_some() {
            for layer in 0..hp.layers.len() {
                let bias_name = format!("blk.{layer}.exp_probs_b.bias");
                if !authentication.contains(&bias_name) {
                    authentication.push(bias_name);
                }
            }
        }
        let expert_keep = self.settings.expert_keep.clone();
        // Include planning/worker setup in dense read, rather than hiding work before its timer.
        let preparing = std::time::Instant::now();
        tensors.with_authentication(&authentication, |tensors| {
            if expert_keep.is_some() {
                let mut all_biases = Vec::with_capacity(hp.layers.len());
                for layer in 0..hp.layers.len() {
                    let tensor = tensors.tensor(&format!("blk.{layer}.exp_probs_b.bias"))?;
                    if tensor.kind != 0 {
                        return Err(format!("expert_keep: blk.{layer}.exp_probs_b.bias is not F32 (kind {})", tensor.kind).into());
                    }
                    all_biases.push(tensor.data);
                }
                super::ranking_1214::verify_1214_biases(all_biases)?;
            }
            std::thread::scope(|scope| {
            let prepared = preparing.elapsed().as_secs_f64();
            let (mut senders, mut threads) = (Vec::new(), Vec::new());
            for (part, shard) in self.shards.iter_mut().enumerate() {
                let (sender, receiver) = channel::<Resident<'a>>();
                senders.push(sender);
                threads.push(scope.spawn(move || -> Result<()> {
                    for resident in receiver {
                        match resident {
                            Resident::Tensor(name, tensor) => shard.place(part, parts, name, &tensor)?,
                            Resident::Shared(layer, roles) => shard.place_shared(layer, &roles)?,
                            Resident::Made(name, kind, dims, data) => shard.place(part, parts, name, &Tensor { kind, dims, data: &data })?,
                        }
                    }
                    Ok(())
                }));
            }
            // A device's thread that failed takes no more; its error is the one reported.
            let send = |resident: &dyn Fn() -> Resident<'a>| senders.iter().all(|sender| sender.send(resident()).is_ok());
            let mut taken = Ok(());
            // (the time the source takes to hand the dense tensors over: their authentication)
            let mut reading = prepared;
            for name in names {
                let read = std::time::Instant::now();
                let Ok(tensor) = tensors.tensor(&name) else { continue };
                reading += read.elapsed().as_secs_f64();
                // (engram_wkv is what others call engram_kv)
                let placed = name.replace(".engram_wkv.", ".engram_kv.");
                // The hyper-connection weights go to the device as BF16: half of hc_step's reads.
                if tensor.kind == 0 && (placed.ends_with(".hc_attn_fn.weight") || placed.ends_with(".hc_ffn_fn.weight")) {
                    let halves: Vec<u8> = tensor.data.chunks_exact(4)
                        .flat_map(|bytes| crate::vision::bf16(f32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]])).to_le_bytes())
                        .collect();
                    if !send(&|| Resident::Made(placed.clone(), 30, tensor.dims.clone(), halves.clone())) {
                        break;
                    }
                    continue;
                }
                // F32 routers whose weights are exact BF16 values go up as BF16: half the VRAM (~157 MiB/GPU -> +32 expert slots)
                // and half the per-pass router bandwidth with identical values.
                if tensor.kind == 0 && placed.ends_with(".ffn_gate_inp.weight") && crate::gpu::bf16_exact(tensor.data) {
                    let halves = match crate::gpu::narrow_bf16(tensor.data, &placed) {
                        Ok(halves) => halves,
                        Err(err) => { taken = Err(err.into()); break; }
                    };
                    if !send(&|| Resident::Made(placed.clone(), 30, tensor.dims.clone(), halves.clone())) {
                        break;
                    }
                    continue;
                }
                if let (Some(keep), Some(layer)) = (
                    &expert_keep,
                    placed.strip_prefix("blk.").and_then(|s| s.strip_suffix(".exp_probs_b.bias")).and_then(|s| s.parse::<usize>().ok()),
                ) {
                    if tensor.kind != 0 {
                        taken = Err(format!("expert_keep: {placed} is not F32 (kind {})", tensor.kind).into());
                        break;
                    }
                    let masked = match keep.mask_bias(layer, tensor.data) {
                        Ok(masked) => masked,
                        Err(err) => { taken = Err(err.into()); break; }
                    };
                    if !send(&|| Resident::Made(placed.clone(), 0, tensor.dims.clone(), masked.clone())) {
                        break;
                    }
                    continue;
                }
                if !send(&|| Resident::Tensor(placed.clone(), copy(&tensor))) {
                    break;
                }
            }
            for (name, gate, dims) in &gates {
                if !send(&|| Resident::Made(name.clone(), 0, dims.clone(), gate.clone())) {
                    break;
                }
            }
            for layer in range {
                let read = std::time::Instant::now();
                let roles = ["ffn_gate_shexp", "ffn_up_shexp", "ffn_down_shexp"].map(|role| tensors.tensor(&name(layer, role)));
                reading += read.elapsed().as_secs_f64();
                let [gate, up, down] = match roles {
                    [Ok(gate), Ok(up), Ok(down)] => [gate, up, down],
                    [gate, up, down] => {
                        taken = gate.and(up).and(down).map(drop);
                        break;
                    }
                };
                if !send(&|| Resident::Shared(layer, [copy(&gate), copy(&up), copy(&down)])) {
                    break;
                }
            }
            drop(senders);
            let waiting = std::time::Instant::now();
            for thread in threads {
                thread.join().unwrap_or_else(|_| Err("a device's upload thread panicked".into()))?;
            }
            taken.map(|()| (reading, waiting.elapsed().as_secs_f64()))
        })
        })
    }

    /// Attribute the time since the last mark to `phase` (profiling only: waits for the GPUs, but
    /// for the host's time alone).
    fn mark(&mut self, phase: &'static str) -> Result<()> {
        if self.profile.is_none() {
            return Ok(());
        }
        for shard in self.shards.iter_mut().filter(|_| self.profile_sync) {
            let mut one = [0f32; 1];
            let x = shard.work.x;
            shard.gpu.read_buffer(&x, 0, &mut one)?;
        }
        let (since, phases) = self.profile.as_mut().unwrap();
        *phases.entry(phase).or_default() += since.elapsed().as_secs_f64();
        *since = std::time::Instant::now();
        Ok(())
    }

    /// Attribute `parts` (phases whose seconds the caller timed) and restart the host's clock past
    /// them (profiling only).
    fn lap(&mut self, parts: &[(&'static str, f64)]) {
        if let Some((since, phases)) = self.profile.as_mut() {
            for &(phase, seconds) in parts {
                *phases.entry(phase).or_default() += seconds;
            }
            *since = std::time::Instant::now();
        }
    }

    /// DS41_PROFILE=host+stamps: queue device 0's clock into the slot of `point` of `layer` (a decode pass's).
    fn stamp(&mut self, layer: usize, rows: usize, point: Stamp) -> Result<()> {
        match &self.stamps {
            Some(stamps) if rows <= VERIFY_ROWS => {
                let at = stamps.buffer.base();
                self.shards[0].gpu.debug_stamp(at, (layer * Stamp::COUNT + point as usize) as u64)
            }
            _ => Ok(()),
        }
    }

    /// DS41_PROFILE=host+stamps: queue device 0's clock into pass point `point` (< PASS_STAMPS).
    fn stamp_pass(&mut self, rows: usize, point: usize) -> Result<()> {
        let slot = (self.hp.layers.len() * Stamp::COUNT + point) as u64;
        match &self.stamps {
            Some(stamps) if rows <= VERIFY_ROWS => {
                let at = stamps.buffer.base();
                self.shards[0].gpu.debug_stamp(at, slot)
            }
            _ => Ok(()),
        }
    }

    /// DS41_PROFILE=host+stamps: after a decode pass, its layers' device time into the profile ("gpu: …").
    fn read_stamps(&mut self, layers: std::ops::Range<usize>, n: usize) -> Result<()> {
        let Some(stamps) = self.stamps.as_mut().filter(|_| n <= VERIFY_ROWS) else { return Ok(()) };
        let mut ticks = vec![0u64; self.hp.layers.len() * Stamp::COUNT + PASS_STAMPS];
        self.shards[0].gpu.read_buffer(&stamps.buffer, 0, &mut ticks)?;
        let seconds = |from: u64, to: u64| to.saturating_sub(from) as f64 / (stamps.khz * 1e3);
        let at = |layer: usize, point: Stamp| ticks[layer * Stamp::COUNT + point as usize];
        let mut phases: Vec<(&'static str, f64)> = Vec::new();
        for layer in layers.clone() {
            let (start, end) = (at(layer, Stamp::LayerStart), at(layer, Stamp::LayerEnd));
            let routed = at(layer, Stamp::Routed);
            if routed == 0 {
                // (a layer whose experts took another path: its time as a whole)
                phases.push(("gpu: layer without stamps", seconds(start, end)));
            } else {
                let (shared, taken, experts) = (at(layer, Stamp::SharedDone), at(layer, Stamp::RoutesTaken), at(layer, Stamp::ExpertsStart));
                let (attending, hc, attended) = (at(layer, Stamp::AttentionStart), at(layer, Stamp::HcDone), at(layer, Stamp::AttentionDone));
                phases.push(("gpu: engram", seconds(start, attending)));
                phases.push(("gpu: attention hc", seconds(attending, hc)));
                phases.push(("gpu: attention", seconds(hc, attended)));
                phases.push(("gpu: ffn hc and router", seconds(attended, routed)));
                phases.push(("gpu: shared gate/up", seconds(routed, shared)));
                phases.push(("gpu: routes to the host and back", seconds(shared, taken)));
                phases.push(("gpu: host routing", seconds(taken, experts)));
                let (hits, misses, summed) = (at(layer, Stamp::HitsDone), at(layer, Stamp::MissesDone), at(layer, Stamp::ActivationsSummed));
                if hits > 0 && misses > 0 && summed > 0 {
                    phases.push(("gpu: experts: hits' gate/up", seconds(experts, hits)));
                    phases.push(("gpu: experts: misses' gate/up", seconds(hits, misses)));
                    phases.push(("gpu: experts: activations summed", seconds(misses, summed)));
                    phases.push(("gpu: experts: down", seconds(summed, end)));
                } else {
                    phases.push(("gpu: experts: no misses", seconds(experts, end)));
                }
            }
            if layer > layers.start {
                phases.push(("gpu: between layers", seconds(at(layer - 1, Stamp::LayerEnd), start)));
            }
        }
        let pass = |point: usize| ticks[self.hp.layers.len() * Stamp::COUNT + point];
        let (pass_start, head_end) = (pass(0), pass(1));
        if let Some((last_end, last_head)) = stamps.last_end {
            if last_head > 0 {
                phases.push(("gpu: boundary: head", seconds(last_end, last_head)));
                phases.push(("gpu: boundary: host between passes", seconds(last_head, pass_start)));
            } else {
                phases.push(("gpu: boundary: head and host between passes", seconds(last_end, pass_start)));
            }
            phases.push(("gpu: boundary: pass start to layer", seconds(pass_start, at(layers.start, Stamp::LayerStart))));
        }
        // (an engine before the last runs no head: its pass ends at its last layer)
        let pass_end = if head_end > 0 { head_end } else { at(layers.end - 1, Stamp::LayerEnd) };
        let pass_ms = seconds(pass_start, pass_end) * 1e3;
        stamps.last_end = Some((at(layers.end - 1, Stamp::LayerEnd), head_end));
        // (every pass of a few rows, one line: the sums of its layers' steps, in ms)
        let mut sums: BTreeMap<&'static str, f64> = BTreeMap::new();
        for (phase, value) in &phases {
            *sums.entry(phase).or_default() += value * 1e3;
        }
        let [union, missed, drive] = std::mem::take(&mut stamps.experts);
        eprintln!("Straydog stamps: rows {n}, pass {pass_ms:.3} ms; routed {union}, missed {missed}, drive {drive}; {}",
                  sums.iter().map(|(phase, ms)| format!("{} {ms:.3}", phase.trim_start_matches("gpu: "))).collect::<Vec<_>>().join(", "));
        ticks.fill(0);
        self.shards[0].gpu.write_buffer(&stamps.buffer, 0, &ticks)?;
        if n > 1 {
            return Ok(());
        }
        if let Some((_, profile)) = self.profile.as_mut() {
            for (phase, value) in phases {
                *profile.entry(phase).or_default() += value;
            }
        }
        Ok(())
    }

    /// Seconds per phase so far (DS41_PROFILE), and restart the count.
    pub fn take_profile(&mut self) -> BTreeMap<&'static str, f64> {
        match self.profile.as_mut() {
            Some((since, phases)) => {
                *since = std::time::Instant::now();
                std::mem::take(phases)
            }
            None => BTreeMap::new(),
        }
    }

    pub fn position(&self) -> usize {
        self.position
    }

    pub fn active_slot(&self) -> usize {
        self.active_slot
    }

    pub(crate) fn set_force_graph_capture(&mut self, on: bool) {
        self.force_graph_capture = on;
    }

    /// Control whether the prefill `arena` stays reclaimed across interleaved decode passes
    /// (Design §7.2 Policy A). Disabling unconditionally restores any reclaimed arena across all
    /// shards back to the expert store (even if `hold` was already false, e.g. after a cancelled
    /// solo prefill — Phase 3 P1-2) so idle / `N=1` execution recovers full VRAM expert slots.
    pub(crate) fn set_hold_prefill_arena(&mut self, hold: bool) -> Result<()> {
        if hold && self.hold_prefill_arena {
            return Ok(());
        }
        self.hold_prefill_arena = hold;
        if !hold {
            let mut first_err: Option<String> = None;
            for shard in &mut self.shards {
                if let Some(region) = shard.arena_region.filter(|_| shard.reclaimed > 0) {
                    match shard.gpu.mark(Stream::Compute) {
                        Ok(after) => {
                            shard.experts.restore_region(region, after, 0);
                            shard.reclaimed = 0;
                        }
                        Err(err) => {
                            if first_err.is_none() {
                                first_err = Some(err);
                            }
                        }
                    }
                }
            }
            if let Some(err) = first_err {
                return Err(err);
            }
        }
        Ok(())
    }

    pub fn state_slots(&self) -> usize {
        self.state_slots
    }

    /// Logical token position of S1 slot `slot` (used by position-based VRAM admission control).
    pub fn slot_position(&self, slot: usize) -> usize {
        if slot == self.active_slot {
            self.position
        } else {
            self.slots_meta
                .get(slot)
                .and_then(Option::as_ref)
                .map_or(0, |meta| meta.position)
        }
    }

    /// Switch the engine's active S1 VRAM slot to `slot` in O(1) without touching other slots' KV.
    pub fn select_slot(&mut self, slot: usize) -> Result<()> {
        if slot >= self.state_slots {
            return Err(format!("invalid DS41 S1 slot {slot} (total {})", self.state_slots).into());
        }
        if slot == self.active_slot {
            return Ok(());
        }
        let prev = self.active_slot;
        // Clear transient per-pass scratch/schedule state before switching slots (Design §4.2).
        self.rewind = None;
        self.batch_rewinds.clear();
        self.capture = None;
        self.pass_keep = None;
        self.captured = None;
        self.primed = None;

        let next_meta = self.slots_meta[slot]
            .take()
            .ok_or("DS41 target S1 slot metadata missing")?;
        let prev_meta = EngineSlot {
            position: std::mem::replace(&mut self.position, next_meta.position),
            history: std::mem::replace(&mut self.history, next_meta.history),
            sources: std::mem::replace(&mut self.sources, next_meta.sources),
            held: std::mem::replace(&mut self.held, next_meta.held),
            width_passes: std::mem::replace(&mut self.width_passes, next_meta.width_passes),
        };
        self.slots_meta[prev] = Some(prev_meta);

        for shard in &mut self.shards {
            let next_shard = shard.inactive_slots[slot]
                .take()
                .ok_or("DS41 target S1 shard slot missing")?;
            let prev_shard = ShardSlot {
                rings: std::mem::replace(&mut shard.rings, next_shard.rings),
                sources: std::mem::replace(&mut shard.sources, next_shard.sources),
                state_regions: std::mem::replace(&mut shard.state_regions, next_shard.state_regions),
            };
            shard.inactive_slots[prev] = Some(prev_shard);
        }
        self.active_slot = slot;
        Ok(())
    }

    /// Keep the kv source rows a sequence of `tokens` reaches out of the expert store, whatever the
    /// sequence's own length: those of a checkpoint whose copy a new sequence has not waited for
    /// ([`Engine::finish_snapshot_below`]). 0 when no copy is pending.
    pub fn hold_state(&mut self, tokens: usize) {
        self.held = tokens;
    }

    /// Slot-scoped [`Engine::hold_state`]: protects pending checkpoint source rows on S1 slot `slot`.
    pub fn hold_state_for(&mut self, slot: usize, tokens: usize) {
        if slot == self.active_slot {
            self.held = tokens;
        } else if let Some(Some(meta)) = self.slots_meta.get_mut(slot) {
            meta.held = tokens;
        }
    }

    /// The devices this engine runs on, one per shard (memory and identity for reports).
    pub fn gpus(&self) -> impl Iterator<Item = &Backend> {
        self.shards.iter().map(|shard| &shard.gpu)
    }

    /// Synchronous health probe across all shards' GPU backends.
    pub fn check_device_health(&mut self) -> Result<()> {
        self.shards.iter_mut().try_for_each(|shard| shard.gpu.check_health())
    }

    /// Count what each device allocated since the last charge as `part`'s ([`Backend::charge`]).
    pub fn charge(&mut self, part: &'static str) {
        self.shards.iter_mut().for_each(|shard| shard.gpu.charge(part));
    }

    /// Each device's work and K/V bytes that its expert store has as slots now. (The spare VRAM lent for good is the experts' already.)
    pub fn lent(&self) -> impl Iterator<Item = Vec<(&'static str, u64)>> + '_ {
        self.shards.iter().map(|shard| {
            let work = shard.arena_region.into_iter().chain(shard.expansion_region).chain(shard.scratch_region)
                .chain(shard.row_regions.iter().map(|rows| rows.region));
            let state_bytes: u64 = shard
                .state_regions
                .iter()
                .chain(
                    shard
                        .inactive_slots
                        .iter()
                        .flatten()
                        .flat_map(|slot| slot.state_regions.iter()),
                )
                .map(|state| shard.experts.lent_bytes(state.region))
                .sum();
            vec![(ledger::WORK, work.map(|region| shard.experts.lent_bytes(region)).sum()),
                 (ledger::STATE, state_bytes)]
        })
    }

    /// How many experts the devices hold in VRAM and can keep in the host tier (each device its
    /// rows of the same experts).
    pub fn expert_capacity(&self) -> (usize, usize) {
        self.shards.first().map_or((0, 0), |shard| shard.experts.capacity())
    }

    /// Whether every shard's background host-tier pinning has completed/stopped.
    pub fn host_pinning_done(&self) -> bool {
        self.shards.iter().all(|shard| shard.experts.host_pinning_done())
    }

    /// Actual host-tier expert slots backed by currently pinned host RAM (minimum across shards).
    pub fn actual_host_slots(&self) -> usize {
        self.shards
            .iter()
            .map(|shard| shard.experts.actual_host_slots())
            .min()
            .unwrap_or(0)
    }

    /// Lend each device's expert store, for good, the VRAM its card has free beyond `keep` and its
    /// budget still allows, once the first passes have taken what the runtime keeps beside the
    /// counted buffers (kernels, handles, graphs): the placement's reserve and the budget's margin
    /// are for those and for other programs, and what they leave is not used. The devices' stores
    /// hold equal slots, so each lends the least any could; the bytes lent a device and the slots
    /// they made in each store.
    pub fn lend_spare(&mut self, keep: u64) -> Result<(u64, usize)> {
        let mut bytes = u64::MAX;
        for shard in &self.shards {
            let (allocated, budget) = shard.gpu.memory()?;
            bytes = bytes.min(spare_bytes(shard.gpu.free_bytes()?, keep, allocated, budget));
        }
        if bytes == 0 || bytes == u64::MAX {
            return Ok((0, 0));
        }
        self.charge(ledger::WORK);
        let regions = self.shards.iter_mut().map(|shard| shard.gpu.buffer(bytes)).collect::<Result<Vec<_>>>()?;
        self.charge(ledger::EXPERTS);
        let mut made = None;
        for (shard, region) in self.shards.iter_mut().zip(regions) {
            let (_, slots) = shard.experts.lend_region(region)?;
            if *made.get_or_insert(slots) != slots {
                return Err("the devices' expert stores made different slots from the spare VRAM".into());
            }
        }
        Ok((bytes, made.unwrap_or(0)))
    }

    /// All shards' scheduled/minimum staging/currently pinned host expert bytes.
    pub fn expert_host_memory(&self) -> (u64, u64, u64) {
        self.shards.iter().map(|shard| shard.experts.host_memory())
            .fold((0, 0, 0), |sum, value| (sum.0 + value.0, sum.1 + value.1, sum.2 + value.2))
    }

    /// The experts the devices hold, least recently used first: in VRAM, and only in the host
    /// tier (the first device's; each holds its rows of the same experts).
    pub fn expert_contents(&self) -> crate::experts::Contents {
        self.shards.first().map_or_else(Default::default, |shard| shard.experts.contents())
    }

    /// Warm the expert stores up with an earlier run's contents of this engine's layers (see
    /// `DeviceExperts::warm`), each device its rows; the reads still in flight.
    pub fn warm_experts(&mut self, vram: &[(usize, usize)], host: &[(usize, usize)]) -> Result<(usize, usize, usize)> {
        let (layers, count) = (self.settings.layers.clone(), self.hp.experts);
        let mine = |layer: usize, expert: usize| layers.contains(&layer) && expert < count;
        let ((my_vram, vram_at), (my_host, host_at)) = (select(vram, mine), select(host, mine));
        let (mut reading, mut placed, mut hosted) = (0, my_vram.len(), my_host.len());
        for shard in &mut self.shards {
            let (read, shard_placed, shard_hosted) = shard.experts.warm_bulk(&mut shard.gpu, &my_vram, &my_host)?;
            (reading, placed, hosted) = (reading + read, placed.min(shard_placed), hosted.min(shard_hosted));
        }
        Ok((reading, taken_up_to(placed, &vram_at, vram.len()), taken_up_to(hosted, &host_at, host.len())))
    }

    /// Of a warm-up's lists, this engine's experts that its stores' slots hold (every device's
    /// store has the same slots).
    pub fn fit_warm(&self, vram: &[(usize, usize)], host: &[(usize, usize)]) -> crate::experts::Contents {
        let (layers, count, keep) = (self.settings.layers.clone(), self.hp.experts, self.settings.expert_keep.as_deref());
        let mine = |layer: usize, expert: usize| layers.contains(&layer) && expert < count && keep.is_none_or(|k| k.allows(layer, expert));
        let ((vram, _), (host, _)) = (select(vram, mine), select(host, mine));
        self.shards.first().map_or((Vec::new(), Vec::new()), |shard| shard.experts.fit_warm(&vram, &host))
    }

    /// Give the experts of this engine's layers among `ranks` the places in the stores' LRU orders
    /// that their warm-up placements take (see `DeviceExperts::rank_warm`), on every device.
    pub fn rank_experts(&mut self, ranks: &[((usize, usize), u64)]) {
        let (layers, count, keep) = (self.settings.layers.clone(), self.hp.experts, self.settings.expert_keep.as_deref());
        let mine: Vec<((usize, usize), u64)> = ranks.iter()
            .filter(|((layer, expert), _)| layers.contains(layer) && *expert < count && keep.is_none_or(|k| k.allows(*layer, *expert)))
            .copied().collect();
        for shard in &mut self.shards {
            shard.experts.rank_warm(&mine);
        }
    }

    /// How many passes used each of this engine's experts (the first device's count; each uses the
    /// same experts), as (layer, expert, passes).
    pub fn expert_uses(&self) -> Vec<(usize, usize, u32)> {
        self.shards.first().map_or_else(Vec::new, |shard| shard.experts.uses())
    }

    /// Forget the passes counted so far.
    pub fn clear_expert_uses(&mut self) {
        for shard in &mut self.shards {
            shard.experts.clear_uses();
        }
    }

    /// Of `window` (likeliest first), this engine's experts that its stores' free slots take now
    /// (see `DeviceExperts::fill_plan`; every device has the same slots).
    pub fn fill_experts(&self, window: &[(usize, usize)]) -> crate::experts::Contents {
        let (layers, count, keep) = (self.settings.layers.clone(), self.hp.experts, self.settings.expert_keep.as_deref());
        let mine: Vec<(usize, usize)> = window.iter()
            .filter(|(layer, expert)| layers.contains(layer) && *expert < count && keep.is_none_or(|k| k.allows(*layer, *expert)))
            .copied().collect();
        self.shards.first().map_or((Vec::new(), Vec::new()), |shard| shard.experts.fill_plan(&mine))
    }

    /// Take the expert reads that have landed, without waiting; those still in flight.
    pub fn poll_experts(&mut self) -> Result<usize> {
        let mut reading = 0;
        for shard in &mut self.shards {
            reading += shard.experts.poll(&mut shard.gpu)?;
        }
        Ok(reading)
    }

    /// The expert stores' counters, a device's each.
    pub fn device_cache_counts(&self) -> Vec<Counts> {
        self.shards.iter().map(|shard| shard.experts.counts()).collect()
    }

    /// The expert stores' counters, summed over the devices.
    pub fn cache_counts(&self) -> Counts {
        self.shards.iter().map(|shard| shard.experts.counts()).fold(Counts::default(), |sum, counts| sum + counts)
    }

    /// Between requests: room in each device's store for the next prefill's first waves (see
    /// [`DeviceExperts::make_room`]), at most `budget` write-backs a device. Whether there is.
    pub fn make_room(&mut self, budget: usize) -> Result<bool> {
        let mut done = true;
        for shard in &mut self.shards {
            let slots = 2 * shard.experts.wave_limit().min(WAVE);
            done &= shard.experts.make_room_for_pass(&mut shard.gpu, slots, budget)?;
        }
        Ok(done)
    }

    /// Wait for the expert stores' reads and copies (before dropping the engine).
    pub fn settle(&mut self) -> Result<()> {
        for shard in &mut self.shards {
            shard.experts.settle(&mut shard.gpu)?;
        }
        Ok(())
    }

    /// Between requests: `bytes` of the expert stores' host tier given back to the machine, shared by the devices
    /// ([`DeviceExperts::give_back`]); the bytes given back and the tier's bytes left.
    pub fn give_back_host(&mut self, bytes: u64) -> Result<(u64, u64)> {
        let shards = self.shards.len().max(1) as u64;
        let mut freed = 0;
        for shard in &mut self.shards {
            freed += shard.experts.give_back(&mut shard.gpu, bytes.div_ceil(shards))?;
        }
        Ok((freed, self.shards.iter().map(|shard| shard.experts.host_tier_bytes()).sum()))
    }

    /// Forget the active slot's sequence (the caches' contents stay, as warm experts do).
    pub fn reset(&mut self) {
        let active = self.active_slot;
        self.position = 0;
        self.history.clear();
        self.rewind = None;
        self.batch_rewinds.retain(|r| r.slot != active);
        self.captured = None;
        self.primed = None;
        for source in self.sources.values_mut() {
            source.groups = 0;
            source.tail = 0;
        }
    }

    /// Forget only S1 slot `slot`'s sequence without disturbing other slots.
    pub fn reset_slot(&mut self, slot: usize) {
        self.batch_rewinds.retain(|r| r.slot != slot);
        if slot == self.active_slot {
            self.reset();
        } else if let Some(Some(meta)) = self.slots_meta.get_mut(slot) {
            meta.position = 0;
            meta.history.clear();
            for source in meta.sources.values_mut() {
                source.groups = 0;
                source.tail = 0;
            }
        }
    }

    /// Reset S1 slot `slot` AND return all of its reclaimed KV `state_regions` back to the expert
    /// store (`restore_region(..., 0)`), called on `Kept -> Free` after pending checkpoints finish
    /// (Design §3.3 (A)).
    pub fn release_slot(&mut self, slot: usize) -> Result<()> {
        if slot >= self.state_slots {
            return Ok(());
        }
        self.reset_slot(slot);
        self.hold_state_for(slot, 0);
        for shard in &mut self.shards {
            let regions = if slot == self.active_slot {
                Some(&mut shard.state_regions)
            } else {
                shard.inactive_slots.get_mut(slot).and_then(Option::as_mut).map(|s| &mut s.state_regions)
            };
            let Some(regions) = regions else { continue };
            let any_reclaimed = regions.iter().any(|s| s.reclaimed > 0);
            if any_reclaimed {
                let after = shard.gpu.mark(Stream::Compute)?;
                for state in regions {
                    if state.reclaimed > 0 {
                        shard.experts.restore_region(state.region, after, 0);
                        state.reclaimed = 0;
                    }
                }
            }
        }
        Ok(())
    }

}

#[cfg(test)]
mod tests {
    use super::divided;

    /// A snapshot's bytes give it back whole; bytes cut short, of another format or with more after their end are refused.
    #[test]
    fn a_snapshot_comes_back_from_its_bytes() {
        let snapshot = super::Snapshot {
            position: 9, history: (0..9).collect(), sources: vec![(2, 2, 1), (5, 9, 0)],
            windows: vec![(0, vec![1.5; 8]), (1, vec![-2.0, 3.25])],
            rows: vec![(2, [vec![0.5; 4], vec![1.0; 2], vec![7.0; 3], vec![]]), (5, [vec![], vec![9.0], vec![-1.0; 2], vec![2.5]])],
            pending: false,
            slot_id: 0,
        };
        let bytes = snapshot.to_bytes().unwrap();
        assert_eq!(super::Snapshot::from_bytes(&bytes).unwrap(), snapshot);
        assert!(super::Snapshot::from_bytes(&bytes[..bytes.len() - 1]).is_err());
        assert!(super::Snapshot::from_bytes(&[bytes.as_slice(), &[0]].concat()).is_err());
        let mut other = bytes.clone();
        other[8] ^= 1;
        assert!(super::Snapshot::from_bytes(&other).is_err());
        assert!(super::Snapshot { pending: true, ..Default::default() }.to_bytes().is_err());
    }

    #[test]
    fn a_view_count_stays_off_until_a_replay_is_counted() {
        let mut off = super::ViewCounter::new(false);
        off.replay(2);
        off.replay(1);
        assert_eq!(off.skipped(), 0);
        let mut on = super::ViewCounter::new(true);
        on.reset_token();
        on.replay(2);
        on.replay(1);
        assert_eq!(on.skipped(), 3, "a device's attention graph skips two views and its router graph one");
        on.reset_token();
        assert_eq!(on.skipped(), 0);
    }

    #[test]
    fn the_next_token_s_schedule_is_the_row_after_this_pass() {
        let (positions, ring_rows, visible1, visible2) = super::pass_schedule(5, 2, 8);
        assert_eq!((&positions[..], &ring_rows[..], &visible1[..], &visible2[..]), (&[5, 6][..], &[5, 6][..], &[6, 7][..], &[3, 3][..]));
        let (positions, ring_rows, visible1, visible2) = super::pass_schedule(7, 1, 8);
        assert_eq!((positions, ring_rows, visible1, visible2), (vec![7], vec![7], vec![8], vec![4]));
    }

    #[test]
    fn a_pass_packs_its_four_position_vectors_into_one_image() {
        let packed = super::pack_schedule(4, &[10, 11], &[2, 3], &[7, 8], &[1, 1]);
        assert_eq!(packed, vec![10, 11, 0, 0, 2, 3, 0, 0, 7, 8, 0, 0, 1, 1, 0, 0]);
    }

    /// A batch buffer is filled as far as a pass's rows reach: a row of the index scores holds a group of
    /// every position, a query row its heads; never beyond the buffer, in whole MiB.
    #[test]
    fn a_batch_buffer_is_filled_as_far_as_the_rows_reach() {
        let scores = super::RowRegion { region: 0, unit: 4, by_groups: true, bytes: 256 << 20, reclaimed: 0 };
        assert_eq!(scores.need(4, 5000), 1 << 20);
        assert_eq!(scores.need(256, 50_000), 49 << 20);
        assert_eq!(scores.need(256, 262_145), 256 << 20);
        let queries = super::RowRegion { region: 1, unit: 128 << 10, by_groups: false, bytes: 32 << 20, reclaimed: 0 };
        assert_eq!(queries.need(4, 99), 1 << 20);
        assert_eq!(queries.need(40, 99), 5 << 20);
        assert_eq!(queries.need(256, 99), 32 << 20);
    }

    /// A device lends what its card has free beyond what is kept, unless its budget has less left
    /// beyond what a request allocates later, in whole units, and nothing under the least worth a region.
    #[test]
    fn the_spare_vram_is_what_the_card_and_the_budget_both_leave() {
        const MIB: u64 = 1 << 20;
        // the card holds 1400 MiB past 768 kept: 632, to 624 in units of 16; the budget has 1000 left, 872 past its 128 kept
        assert_eq!(super::spare_bytes(1400 * MIB, 768 * MIB, 30000 * MIB, 31000 * MIB), 624 * MIB);
        // a budget with 300 MiB left lends 172, to 160; with 100 MiB left, none (the 128 MiB kept for a request)
        assert_eq!(super::spare_bytes(1400 * MIB, 768 * MIB, 30700 * MIB, 31000 * MIB), 160 * MIB);
        assert_eq!(super::spare_bytes(1400 * MIB, 768 * MIB, 30900 * MIB, 31000 * MIB), 0);
        // 63 MiB is under the least; 64 is not; a card below what is kept, or a full budget, lends none
        assert_eq!(super::spare_bytes(831 * MIB, 768 * MIB, 0, 31000 * MIB), 0);
        assert_eq!(super::spare_bytes(832 * MIB, 768 * MIB, 0, 31000 * MIB), 64 * MIB);
        assert_eq!(super::spare_bytes(700 * MIB, 768 * MIB, 0, 31000 * MIB), 0);
        assert_eq!(super::spare_bytes(5000 * MIB, 768 * MIB, 31000 * MIB, 31000 * MIB), 0);
        assert_eq!(super::spare_bytes(5000 * MIB, 768 * MIB, 32000 * MIB, 31000 * MIB), 0);
    }

    #[test]
    fn only_the_attention_and_the_shared_experts_and_the_head_are_divided() {
        for name in ["blk.2.attn_q_b.weight", "blk.39.attn_output_b.weight", "blk.0.ffn_down_shexp.weight", "output.weight"] {
            assert!(divided(name), "{name}");
        }
        for name in ["blk.2.indexer.attn_q_b.weight", "blk.2.indexer.attn_k.weight", "blk.2.attn_q_a.weight", "output_norm.weight",
                     "blk.2.attn_q_b.bias", "token_embd.weight"] {
            assert!(!divided(name), "{name}");
        }
    }

    #[test]
    fn e2_graph_cache_lru_evicts_immediately_and_isolates_bit63() {
        let mk = |layer: usize, slots: Vec<(usize, usize, bool)>| super::E2GraphKey {
            layer,
            segment: 0,
            expand: true,
            pre_previous: Some(0),
            publish: true,
            merged: true,
            slots,
        };
        let mut cache = super::E2GraphCache::new(2);
        let k0 = mk(1, vec![(0, 2, true), (1, 2, true)]);
        let k1 = mk(1, vec![(0, 3, true), (1, 2, true)]);
        let k2 = mk(1, vec![(0, 1, true), (1, 1, true), (2, 1, false), (3, 1, false)]);
        assert_eq!(cache.lookup(&k0), (false, None));
        assert_eq!(cache.lookup(&k0), (true, None));
        let id0 = cache.reserve_id();
        assert_eq!(super::E2GraphCache::phys_key(id0) >> 63, 1);
        cache.commit(k0.clone(), id0);
        assert_eq!(cache.lookup(&k0), (false, Some(id0)));

        assert_eq!(cache.lookup(&k1), (false, None));
        assert_eq!(cache.lookup(&k1), (true, None));
        let id1 = cache.reserve_id();
        assert_ne!(id0, id1);
        cache.commit(k1.clone(), id1);

        // Touch k0 so k1 becomes LRU victim.
        assert_eq!(cache.lookup(&k0), (false, Some(id0)));

        // Reserve for k2 immediately evicts k1 even before commit; recycling returns the ID cleanly.
        assert_eq!(cache.lookup(&k2), (false, None));
        assert_eq!(cache.lookup(&k2), (true, None));
        let id2 = cache.reserve_id();
        assert_eq!(id2, id1);
        assert_eq!(cache.lookup(&k1), (true, None), "evicted victim must not stay mapped before commit");
        // Simulate failed capture: recycle ID and verify it is immediately reused without leaking.
        cache.recycle_id(id2);
        let id2_retry = cache.reserve_id();
        assert_eq!(id2_retry, id1);
        cache.commit(k2.clone(), id2_retry);
        assert_eq!(cache.lookup(&k2), (false, Some(id2_retry)));
        assert_eq!(cache.lookup(&k0), (false, Some(id0)));

        // Invalidate both entries and confirm both physical IDs are reclaimed without collapsing capacity.
        cache.invalidate(&k0);
        cache.invalidate(&k2);
        let r0 = cache.reserve_id();
        let r1 = cache.reserve_id();
        assert_ne!(r0, r1, "invalidated IDs must both return to the free list");
    }
}
