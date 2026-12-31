//! The Qwen3.8-Flash-Next decoder on resident GPU layers, with MTP speculative decoding and
//! conversation checkpoints.
//!
//! Every layer runs in native spans on the GPUs; the host gathers embedding rows, takes the
//! first maximum of the logits and samples. Speculative decoding drafts with the model's own
//! MTP layer and verifies up to eight tokens per pass with the one-token arithmetic, so greedy
//! output is identical to token-by-token decode.
//!
//! A prompt resumes from the longest prefix it shares with what the model holds: the live
//! sequence when the prompt extends it, else the deepest conversation checkpoint it matches
//! (the end of the system prompt, and where the last user-initiated and the last tool-result
//! request began generating).

use std::collections::{BTreeMap, HashSet};
use std::sync::Arc;
use std::time::Instant;

use indexmap::IndexMap;
use serde_json::{json, Map, Value};

use crate::arch::served::{
    AdmissionState, ParallelMode, SlotLayout, SlotStatus, StepBudget, StepOutcome, StepPhase,
    HOST_KEEP_FREE, MAX_AUTO_PARALLEL,
};
use crate::assist;
use crate::banks::{BankLocks, Copies, GaveBack, LockMode, Locked, PinnedMemory, Refusal};
use crate::constraint::{self, Constraint, Suppression};
use crate::drafts::{Ngrams, Policy, LONG_MATCH};
use crate::gpu::{expert_bytes, Columns, CpuExperts, Data, Operand, Piece, Result, Scores, HOST_NO_MEMORY};
use crate::group::{Group, Positions};
use crate::qwen_vision::{self, ImageSpan, IMAGE_PAD};
use crate::routes::{self, Banks, Hints, Routes};
use crate::sampling::{self, Generated, Sampling};
use crate::vision::IMAGE_TOKEN;
use crate::shape::Shape;
use crate::weights::{ngram_rows, Progress, Weights};
use crate::width;

/// The most drafts a pass can verify. MTP drafts stay at three (--draft-max): at 20K, 2048 tokens greedy 154.8 tok/s at three, 153.9
/// at four and five, 153.3 at seven; sampled 141.2 at three, 137.6 at five, 125.9 at seven. The rows past four are for drafts
/// that cost no drafting and are nearly always accepted: all accepted, 20K, milliseconds a token by the pass's rows 4.21 at four,
/// 3.47 at eight.
pub const MAX_DRAFTS: usize = crate::gpu::VERIFY_MAX - 1;
/// Qwen4-35B-A3B expanded verification capacity (`qwen_verify_max = 64`, `<= 14` rows per slot).
pub const QWEN_VERIFY_MAX: usize = crate::gpu::QWEN_VERIFY_MAX;
/// Qwen4-35B-A3B maximum per-slot drafts (`13` drafts + `1` token = `14` rows, preserving `qsa_history = 16`).
pub const QWEN_MAX_DRAFTS: usize = 13;
/// The per-layer (PLE) n-gram embedding table, read by rows from the host.
const PLE_TABLE: &str = "per_layer_token_embd.weight";
/// Most rows a verification pass takes: a token and its drafts.
const VERIFY_ROWS: usize = crate::gpu::VERIFY_MAX;
/// Most rows a partially resident model's pass takes (gpu/hybrid_slots.hpp, hybrid_rows).
const PARTIAL_ROWS: usize = 4;
/// Rows a partially resident model's pass of a short prompt takes: every row is kept, and four cost less per row than a wider pass (a
/// fully resident model's take up to [`VERIFY_ROWS`]: `Model::prefill_verified`).
const PROMPT_ROWS: usize = 4;
/// Longest fully resident prompt that runs as verification passes (Qwen4 on two R9700: 11 ms for five rows, 16 ms for eight) rather than
/// as a batched prefill (41 ms for 28 rows).
const VERIFIED_PREFILL: usize = 16;
/// Longest prompt batch of a partially resident model on two devices that runs as passes of [`PROMPT_ROWS`] rows, the first device on
/// the next pass while the second has this one. Two RTX 3090 (IQ3_S, context 262144) read a 23-token prompt in 441 ms as two batches,
/// 143 ms as passes one device after the other and 105 ms with the two at once (0.54, 0.24 and 0.16 s to the first token); a batch of
/// 32 rows costs about what its eight passes do. One GPU whose passes wait for the CPU's experts (RTX 5070 Ti, 16 of 48 layers
/// page-locked) read 60 tokens in 520 ms as batches and 630 ms as passes: it keeps the batches.
const PARTIAL_PROMPT_PASSES: usize = 32;
/// Longest prompt (its new tokens) whose re-pick of the slots is not waited for before the reply begins. The wait was 0.09 s of
/// 0.24 s to the first token of a 23-token prompt on two RTX 3090, and 0.28 s of 0.76 s for 60 tokens on an RTX 5070 Ti, where the 64
/// tokens that followed took 1.60 s with the swaps landing meanwhile and 1.65 s after waiting for them; on an R9700 at --vram 5.5, 51
/// tokens 0.47 -> 0.38 s and 8 tokens 0.20 -> 0.15 s, decode the same. A longer prompt's wait is a small part of its read, and its
/// routes say more about the reply's.
const REFRESH_AHEAD_PROMPT: usize = 128;
/// Live-resident evictions allowed on top of empty-slot refill in the asynchronous post-layer-order refresh, and the cap
/// for the asynchronous refresh after a short prompt (`<= REFRESH_AHEAD_PROMPT`). Keeping upfront evictions small avoids
/// unmapping hundreds of warm residents before copies land and avoids locking out decode's 4-token refresh during short replies.
const REFRESH_AHEAD_REFILL_EVICTIONS: u64 = 32;
const REFRESH_AHEAD_SHORT_SWAPS: u64 = 64;
/// The CPU's routes a row in a prompt batch's first pass from which the slots are taken not to hold the prompt's experts, and the rest of
/// the batch is read as a batch ([`Model::forward`]). A prompt the slots know leaves the CPU a route a row or none.
const COLD_PROMPT_ROUTES: usize = 8;
/// The tokens that end a reply.
pub const END_TOKENS: [u32; 2] = [248044, 248046];
const IM_START: u32 = 248045;
const IM_END: u32 = 248046;
/// The `system` role token in the shared Qwen3.8 / Qwen4 vocabulary (248,320 tokens).
const SYSTEM_ROLE: u32 = 8678;
/// Drafts stop where the product of their probabilities under the drafter falls below
/// this. Replayed over 16 prompts, with and without reasoning, greedy and with the model
/// card's sampling (every pass drafting three), 0.6 was best or within 1% everywhere: 3-9%
/// more tokens per second than an acceptance-rate estimate. A draft row costs about 3.5 ms of
/// verification and 1.35 ms of drafting against a 15 ms pass.
const DRAFT_CUT: f32 = 0.6;
/// [`DRAFT_CUT`] of Qwen4-35B-A3B, whose passes are about half as long (two R9700 in parts, MTP: 8.5 ms): a draft pays at a lower
/// product. Greedy, four prompts of 512 to 4096 tokens then 256 (the prefill example, --chat), alternating: 218.6 tok/s at 0.6, 230.6 at
/// 0.35 (each prompt faster, +3.3% to +8.0%). Drawn drafts keep [`DRAWN_DRAFT_CUT`]: the model card's sampling took 210.9 tok/s at 0.3
/// against 207.1 at 0.15.
const QWEN4_DRAFT_CUT: f32 = 0.35;
/// Qwen4-35B-A3B multi-GPU draft vocabulary rows (first 65,536 + seeded Japanese/CJK extras + dynamic context extras).
/// On 2×R9700, 65,536 + 12,288 = 77,824 splits evenly at 38,912 rows/GPU, covering English/code/math (<64K) and CJK seeds.
const QWEN4_DRAFT_ROWS: u64 = 65_536;
/// Single-GPU Qwen4 draft vocabulary rows (first 32,768 + seeded JP/CJK + dynamic context extras on both CUDA and HIP).
const QWEN4_SINGLE_DRAFT_ROWS: u64 = 32_768;
/// [`DRAFT_CUT`] of a partially resident model: its pass costs 17 ms with a second row at 23, nearly all of it the row's CPU experts,
/// so a draft pays from about 0.35. At 0.3 (IQ2_XS, 12 GiB) a token took 13.9 ms, against 14.3 at 0.6.
const PARTIAL_DRAFT_CUT: f32 = 0.3;
/// [`DRAFT_CUT`] of drafts drawn from the drafter's top, under the product of each drawn distribution's greatest probability: a draft
/// is kept with the overlap of the two distributions, which a flat row lowers less than it lowers that. Served IQ3_S on two GPUs,
/// tok/s of four requests: 132 with every pass at four rows, 137 at 0.3, 134 at 0.6 (the most likely token at 0.6: 130).
const DRAWN_DRAFT_CUT: f32 = 0.3;
/// A draft's vocabulary with the head split across two GPUs (a fully resident model's, and a partially resident one's on CUDA): the head's first 100000 rows (English, code and the common CJK
/// characters: every token of the served cases' replies) and the rows of the tokens past them that the sequence has held (a
/// Japanese text's words: 97-99.6% of its tokens with the text before it, 82% without). A draft step's head reads 40% of the
/// rows: a pass 0.6 ms shorter, the same drafts on the served cases. Verification reads the whole head.
const DRAFT_ROWS: u64 = 100_000;
/// Tokens past DRAFT_ROWS a draft's vocabulary holds at most (sd_draft_vocabulary's space).
/// CUDA reserves 24,576 extras so single-GPU Qwen4 can keep 16,384 seeded Japanese/CJK rows plus 8,192 dynamic context rows.
const DRAFT_EXTRAS: usize = if cfg!(feature = "hip") { 16384 } else { 24576 };
/// Seeded Japanese/CJK extra tokens installed at load for Qwen4/Qwen3.8 reduced draft vocabularies:
/// leaves 4,096 dynamic context slots on HIP (16,384 cap) and 8,192 on CUDA (24,576 cap).
const DRAFT_SEED_LIMIT: usize = if cfg!(feature = "hip") { 12_288 } else { 16_384 };

/// Whether single-GPU CUDA reduced draft vocabulary is enabled (default on; STRAYDOG_DRAFT_VOCAB=0/off disables it).
fn single_cuda_draft_vocab_enabled() -> bool {
    !std::env::var("STRAYDOG_DRAFT_VOCAB").ok().is_some_and(|v| {
        let s = v.trim();
        s == "0" || s.eq_ignore_ascii_case("off") || s.eq_ignore_ascii_case("false")
    })
}
/// Conversation checkpoints, each a page-locked host copy of the recurrent state (~118 MB):
/// root (the end of the system prompt), root_before (the root of the system prompt before, see [`ROOT_BEFORE`]), turn (where the reply
/// to the last user message began), prior (the same for the message before), step (the reply to the last tool result), and the last
/// two marks of the reply being written ([`MARK_EVERY`]).
const CHECKPOINTS: [&str; 7] = ["root", "root_before", "turn", "prior", "step", "mark", MARK_BEFORE];
/// The mark before the last, kept beside it: a prompt that leaves the reply between the two has the one before to go on from.
const MARK_BEFORE: &str = "mark_before";
/// The tokens of a reply between two marks of its sequence. A client that keeps a long reply only in part (an agent app that cuts a file
/// being written at a line's end to get it on disk and has the model go on, a person who stops a reply) sends a prompt that leaves the held
/// sequence a few tokens before its end. The recurrent state cannot go back, so the request went back to the checkpoint where the reply's
/// generation prompt began and read the whole reply again: on an RTX 5070 Ti with IQ2_XS, 23,819 tokens in 20.9 s and 7,395 in 11.1 s after
/// two such cuts of one file. A mark is the recurrent state where the reply stands, taken between two passes at a position that is a
/// multiple of four (as every checkpoint: the layers' indexers pool by four), each time the sequence has grown this far.
const MARK_EVERY: usize = 512;
/// The root of the system prompt before the last, kept beside it: with one root, a second client's request (a team's test, another
/// program) took the first client's root, and the first client's next conversation, whose state the departure had parked, could not be
/// resumed from it and read its whole system prompt again. The root a prompt resumes from is the root afterwards, so a third system
/// prompt gives up the one used least lately.
const ROOT_BEFORE: &str = "root_before";

/// Before a root of `history` is saved among `held` (each checkpoint's tokens by `tokens`): the root held, when it is another system
/// prompt's, becomes the root before, and the root before it is given up (returned, for its memory to be freed). The same system prompt
/// saved again moves nothing: one client's use is as it was with one root.
fn keep_root_before<T>(held: &mut IndexMap<&'static str, T>, tokens: impl Fn(&T) -> &Vec<u32>, history: &[u32]) -> Option<T> {
    if !held.get("root").is_some_and(|root| tokens(root)[..] != history[..]) {
        return None;
    }
    let root = held.shift_remove("root").unwrap();
    let given_up = held.shift_remove(ROOT_BEFORE);
    held.insert(ROOT_BEFORE, root);
    given_up
}

/// After a prompt resumed from the checkpoint `kind` among `held`: the root before, resumed from, is the root, and the root the root
/// before, so that the root a third system prompt's makes the root before gives up the one used least lately.
fn root_resumed<T>(held: &mut IndexMap<&'static str, T>, kind: &str) {
    if kind != ROOT_BEFORE {
        return;
    }
    let Some(before) = held.shift_remove(ROOT_BEFORE) else { return };
    if let Some(root) = held.shift_remove("root") {
        held.insert(ROOT_BEFORE, root);
    }
    held.insert("root", before);
}
/// A stem is worth a checkpoint where it is this much longer than what the request resumed from.
const STEM_GAIN: usize = 1024;
/// How far before the place two system prompts part their stem ends: the tokens just before it can be split otherwise by what
/// follows them (the first letters of a folder's name, the first digits of a date).
const STEM_BACK: usize = 16;

/// Where the system prompt of a new conversation is checkpointed before its end (a multiple of four): at its stem, the beginning
/// it shares with a system prompt read before, when its end is another. `agreed`: how far the prompt agrees with what was held,
/// parked or checkpointed; `reused`: where the request resumed; `root`: where its system prompt ends.
fn stem_of(agreed: usize, reused: usize, root: usize) -> Option<usize> {
    let stem = agreed.min(root).saturating_sub(STEM_BACK) / 4 * 4;
    (agreed < root && stem >= ROOT_MINIMUM && stem >= reused + STEM_GAIN).then_some(stem)
}

/// Recurrent-state slots after the checkpoints' for parked sequences: one parked, one for the
/// live sequence it trades places with.
const PARK_SLOTS: [usize; 2] = [CHECKPOINTS.len(), CHECKPOINTS.len() + 1];
/// First recurrent checkpoint slot reserved for S1 concurrent slots when `--parallel > 1`.
const CONCURRENT_SLOT_BASE: usize = CHECKPOINTS.len() + PARK_SLOTS.len();

/// Exact per-GPU VRAM bytes required by one additional full-context `IndependentFull` VRAM slot
/// (DeltaNet live + snapshot, QSA KV + indexer, PLE `blk.1.`, optional DFlash2 KV rings, optional MTP layer).
pub(crate) fn vram_slot_bytes_per_gpu(
    shape: Shape,
    context: u64,
    parts: bool,
    kv_format: crate::gpu::KvFormat,
    has_mtp: bool,
    has_dflash2: bool,
) -> u64 {
    let denom: u64 = if parts { 2 } else { 1 };
    let delta_layers = shape.delta_layers() as u64;
    let delta_channels_per_gpu = (shape.delta_channels() as u64) / denom;
    let delta_v_heads_per_gpu = (shape.delta_value_heads as u64) / denom;
    // Live + snapshot (`conv` + `recurrent`), 4 bytes per f32, * 2 for snapshot (`projections` shared with slot 0).
    let delta_one = (4 * delta_channels_per_gpu + delta_v_heads_per_gpu * 128 * 128) * 4;
    let delta_bytes = delta_layers * delta_one * 2;
    // QSA KV planes per GPU: full = 4 (2 KV heads * K/V), TP=2 parts = 2 (1 KV head * K/V).
    let kv_planes_per_gpu = if parts { 2u64 } else { 4u64 };
    let qsa_one = kv_planes_per_gpu * context * kv_format.row_bytes()
        + (128 * (context / 4 + 1) + 16 * 128) * 4;
    let qsa_layers = shape.attention_layers() as u64 + u64::from(has_mtp);
    let qsa_bytes = qsa_layers * qsa_one;
    // PLE (`blk.1.`): live + snapshot (`10 * hc_width * 4 * 2`).
    let ple_bytes = 2 * 10 * (shape.hc_width() as u64) * 4;
    // DFlash2 sliding KV rings (K + V, FP16, 5 layers * 2048 positions).
    let dflash2_bytes = if has_dflash2 {
        let dflash_kv_heads_total: u64 = if shape.model == crate::bundle::QWEN4 { 2 } else { 8 };
        let dflash_kv_heads_per_gpu = (dflash_kv_heads_total / denom).max(1);
        (crate::dflash2::LAYERS as u64) * 2 * dflash_kv_heads_per_gpu * 128 * (crate::dflash2::SLIDING_WINDOW as u64) * 2
    } else {
        0
    };
    delta_bytes + qsa_bytes + ple_bytes + dflash2_bytes + (16 << 20)
}

/// VRAM headroom reserved per GPU before sizing additional E2 VRAM slots (graph captures + slot-0 `verify_reserve`).
pub(crate) const VRAM_SLOT_HEADROOM: u64 = (512 << 20) + VERIFY_BYTES;

/// Pure planner for how many full-context VRAM slots fit within `min_free_vram` across GPUs
/// while preserving at least `headroom` bytes per GPU (Vision weights/workspace + slack on `Auto`,
/// base graph/verify headroom + slack on `Fixed`).
/// Returns `1` (keep E1 host-parked slots) when fewer than 2 VRAM slots fit cleanly.
pub(crate) fn plan_qwen_vram_slots_with_headroom(
    total_slots: usize,
    min_free_vram: u64,
    one_slot_bytes: u64,
    headroom: u64,
) -> usize {
    if total_slots < 2 || one_slot_bytes == 0 {
        return 1;
    }
    let usable = min_free_vram.saturating_sub(headroom);
    let extra = (usable / one_slot_bytes).min((total_slots - 1) as u64) as usize;
    let chosen = 1 + extra;
    if chosen >= 2 { chosen } else { 1 }
}

/// Convenience wrapper using [`VRAM_SLOT_HEADROOM`].
#[cfg(test)]
pub(crate) fn plan_qwen_vram_slots(total_slots: usize, min_free_vram: u64, one_slot_bytes: u64) -> usize {
    plan_qwen_vram_slots_with_headroom(total_slots, min_free_vram, one_slot_bytes, VRAM_SLOT_HEADROOM)
}

/// Graph and small-allocation headroom (`512 MiB`) reserved inside `budget` for `SharedPaged`
/// once real physical free VRAM is measured and `slot0_verify_reserve_bytes + PAGED_PHYSICAL_FRAG_MARGIN`
/// (`256 MiB`) have been subtracted separately (avoids double-counting `VERIFY_BYTES` in `VRAM_SLOT_HEADROOM`).
pub(crate) const PAGED_GRAPH_HEADROOM: u64 = 512 << 20;

/// Compute per-GPU headroom reserved before sizing `SlotLayout::SharedPaged`:
/// - When `physical_measured` is `true` (real physical free VRAM queried via `hipMemGetInfo` /
///   NVML + DXGI, and `slot0_verify_reserve_bytes + PAGED_PHYSICAL_FRAG_MARGIN` subtracted separately):
///   reserves `max(512 MiB, 4% of gpu_budget)` for runtime/BLAS/KFD/graph overhead (e.g. `1.22 GiB`
///   on a 30.5 GiB R9700, preventing `hipMalloc` OOM during concurrent GEMM priming).
/// - When `vision_enabled_on_gpu` is `true` (`mmproj` loaded on GPU 0): protects at least
///   `PAGED_GRAPH_HEADROOM + auto_vram_reserve_bytes(shape.hidden)` on BOTH `Auto` and `Fixed(n)`
///   so Vision resident weights and image encoding never OOM.
/// - When `physical_measured` is `false` (probe fallback): conservatively restores
///   `max(VRAM_SLOT_HEADROOM, Backend::slack(budget)) + 512 MiB` (+ Vision reserve if enabled).
pub(crate) fn paged_vram_slot_headroom(
    _mode: ParallelMode,
    shape: Shape,
    gpu_budget: u64,
    vision_enabled_on_gpu: bool,
    physical_measured: bool,
) -> u64 {
    let base = if physical_measured {
        PAGED_GRAPH_HEADROOM.max(gpu_budget * 4 / 100)
    } else {
        const FALLBACK_PARK_HEADROOM: u64 = 512 << 20;
        VRAM_SLOT_HEADROOM
            .max(crate::gpu::Backend::slack(gpu_budget))
            .saturating_add(FALLBACK_PARK_HEADROOM)
    };
    if vision_enabled_on_gpu {
        let vision_res = crate::qwen_vision::auto_vram_reserve_bytes(shape.hidden);
        if physical_measured {
            base.max(PAGED_GRAPH_HEADROOM.saturating_add(vision_res))
        } else {
            base.saturating_add(vision_res)
        }
    } else {
        base
    }
}

/// Fold per-GPU `(effective_free, budget, physical_measured)` readings into the minimum usable
/// VRAM across all GPUs after subtracting `verify_reserve_est` and each GPU's exact
/// [`paged_vram_slot_headroom`] (with GPU Vision reserve applied strictly on GPU 0).
pub(crate) fn paged_per_gpu_min_usable(
    mode: ParallelMode,
    shape: Shape,
    per_gpu: &[(u64, u64, bool)],
    verify_reserve_est: u64,
    vision_enabled_gpu0: bool,
) -> u64 {
    if per_gpu.is_empty() {
        return 0;
    }
    per_gpu
        .iter()
        .enumerate()
        .map(|(gpu_idx, &(free, bud, phys))| {
            let headroom =
                paged_vram_slot_headroom(mode, shape, bud, vision_enabled_gpu0 && gpu_idx == 0, phys);
            free.saturating_sub(verify_reserve_est).saturating_sub(headroom)
        })
        .min()
        .unwrap_or(0)
}

/// Physical alignment/runtime fragmentation margin subtracted beside `verify_reserve_est`
/// before sizing the `SharedPaged` KV pool (protects subsequent `prepare_decoder` + HIP/CUDA graphs).
pub(crate) const PAGED_PHYSICAL_FRAG_MARGIN: u64 = 256 << 20;

/// Single source of truth for whether a model placement is eligible for `SlotLayout::SharedPaged`.
/// Shared between the `experts_both` admission check and actual Paged KV allocation so both agree.
#[allow(clippy::too_many_arguments)]
pub(crate) fn is_paged_candidate(
    resident: bool,
    host: bool,
    spill_kv: bool,
    drafter: bool,
    backends_len: usize,
    parts: bool,
    parallel: ParallelMode,
    batch_capacity: usize,
) -> bool {
    resident
        && !host
        && !spill_kv
        && !drafter
        && (backends_len == 1 || parts)
        && parallel != ParallelMode::Single
        && batch_capacity == 256
}

/// Per-GPU extra VRAM reservation added on top of `planned_state_bytes` (which already contains
/// slot 0's full `1× context` KV) when deciding whether `experts_both` fits under
/// `ParallelMode::Fixed(req)`.
/// - When `paged_candidate == true`: reserves only `SharedPaged` fixed per-seat state for the
///   `(req_seats - 1)` extra seats, slot 0's shape-computed verify reserve, physical fragmentation
///   margin, incremental headroom above `Backend::slack`, and any physical VRAM deficit relative
///   to logical budget (never double-counting `minimum_pages` already covered by `planned`).
/// - When `paged_candidate == false`: preserves the legacy full-context continuous-KV slot reserve.
#[allow(clippy::too_many_arguments)]
pub(crate) fn experts_both_fixed_parallel_reserve(
    paged_candidate: bool,
    req: usize,
    host: bool,
    shape: Shape,
    context64: u64,
    parts: bool,
    kv_format: crate::gpu::KvFormat,
    drafting_keep: bool,
    has_dflash2: bool,
    gpu_budget: u64,
    vision_enabled_on_gpu: bool,
    physical_measured: bool,
    physical_deficit: u64,
) -> u64 {
    if host {
        return 0;
    }
    if paged_candidate {
        let req_seats = req.clamp(1, crate::paged_kv::QWEN_PAGED_MAX_SEATS);
        if req_seats < 2 {
            return 0;
        }
        let fixed_extra = (req_seats as u64 - 1).saturating_mul(
            crate::paged_kv::paged_fixed_slot_bytes_per_gpu(shape, parts, has_dflash2),
        );
        let verify_res = crate::paged_kv::shape_slot0_verify_reserve_bytes(shape, parts)
            .saturating_add(PAGED_PHYSICAL_FRAG_MARGIN);
        let headroom = paged_vram_slot_headroom(
            ParallelMode::Fixed(req),
            shape,
            gpu_budget,
            vision_enabled_on_gpu,
            physical_measured,
        );
        let extra_headroom = headroom.saturating_sub(crate::gpu::Backend::slack(gpu_budget));
        fixed_extra
            .saturating_add(verify_res)
            .saturating_add(extra_headroom)
            .saturating_add(physical_deficit)
    } else {
        let req_slots = req.clamp(1, 16);
        if req_slots < 2 {
            return 0;
        }
        (req_slots as u64 - 1)
            .saturating_mul(vram_slot_bytes_per_gpu(
                shape,
                context64,
                parts,
                kv_format,
                drafting_keep,
                has_dflash2,
            ))
            .saturating_add(VRAM_SLOT_HEADROOM)
    }
}

/// Compute per-GPU headroom reserved before allocating additional E2 VRAM slots.
/// - `ParallelMode::Auto`: protects Vision resident weights + max-image workspace + margin +
///   `PARK_MARGIN` (512 MiB) + `Backend::slack` so `N == 1` Vision & parking never degrade (P1-1).
/// - `ParallelMode::Fixed(_)`: reserves graph/verify headroom + `Backend::slack`.
pub(crate) fn vram_slot_headroom(mode: ParallelMode, shape: Shape, min_gpu_budget: u64) -> u64 {
    let base = VRAM_SLOT_HEADROOM.max(crate::gpu::Backend::slack(min_gpu_budget));
    match mode {
        ParallelMode::Auto => {
            const PARK_HEADROOM: u64 = 512 << 20;
            base.saturating_add(crate::qwen_vision::auto_vram_reserve_bytes(shape.hidden))
                .saturating_add(PARK_HEADROOM)
        }
        ParallelMode::Fixed(_) | ParallelMode::Single => base,
    }
}

/// Pure placement planner for `qwen4exp` (`Qwen3.8-Flash-Next` / `Qwen4-35B-A3B`) S1 slots.
/// - `Single`: always `(1, Single, None)` (0 extra checkpoint slots, zero overhead).
/// - `Auto`: selects `MAX_AUTO_PARALLEL` (`2`, `IndependentFull`) only when host memory and
///   `state_budget` comfortably hold concurrent slot copies and recurrent checkpoints without
///   risking OS pressure; otherwise clamps to `Single`.
/// - `Fixed(n)`: honors explicit user request up to `16`, clamping if RAM cannot hold the
///   recurrent checkpoint buffers.
pub(crate) fn plan_qwen_parallel(
    mode: ParallelMode,
    host_avail: u64,
    state_budget: u64,
    recurrent_bytes: u64,
) -> (usize, SlotLayout, Option<String>) {
    match mode {
        ParallelMode::Single => (1, SlotLayout::Single, None),
        ParallelMode::Auto => {
            let need_state = (512u64 << 20).max(recurrent_bytes.saturating_mul(4));
            let need_avail = HOST_KEEP_FREE
                .saturating_add(4u64 << 30)
                .saturating_add(recurrent_bytes.saturating_mul(MAX_AUTO_PARALLEL as u64));
            let avail_ok = host_avail == 0 || host_avail >= need_avail;
            if state_budget >= need_state && avail_ok {
                (MAX_AUTO_PARALLEL, SlotLayout::IndependentFull, None)
            } else {
                (1, SlotLayout::Single, None)
            }
        }
        ParallelMode::Fixed(requested) => {
            let cap = requested.clamp(1, 16);
            if cap <= 1 {
                return (1, SlotLayout::Single, None);
            }
            let max_by_avail = if host_avail == 0 || recurrent_bytes == 0 {
                cap
            } else {
                let headroom = host_avail.saturating_sub(HOST_KEEP_FREE);
                (headroom / recurrent_bytes.max(1)) as usize
            };
            let max_by_state = if recurrent_bytes == 0 {
                cap
            } else {
                (state_budget / recurrent_bytes.max(1)) as usize
            };
            let chosen = cap.min(max_by_avail).min(max_by_state);
            if chosen >= 2 {
                let warn = (chosen < requested).then(|| {
                    format!("explicit --parallel {requested} clamped to {chosen} due to host RAM/state budget")
                });
                (chosen, SlotLayout::IndependentFull, warn)
            } else {
                (
                    1,
                    SlotLayout::Single,
                    Some(format!("explicit --parallel {requested} did not fit in host RAM/state budget; falling back to single slot")),
                )
            }
        }
    }
}
/// A live sequence is parked when a prompt departs from it at least this far below its end.
const PARK_MINIMUM: usize = 1024;
/// Only a system prompt this long is worth a copy.
const ROOT_MINIMUM: usize = 2048;

/// The most rows a prompt batch reads past a checkpoint it takes inside itself ([`Model::prefill_batches`]): the MTP layer's indexer keeps
/// its inputs of the last 16 positions (a ring), its pairs write up to the batch's end less two, and a resume at the checkpoint reads the
/// three before its first pair there, which a batch of at most 13 rows past it leaves in place. A turn's checkpoint stands before the
/// generation prompt, 7 tokens with thinking off, and up to 3 more to its multiple of four.
const CAPTURE_TAIL: usize = 12;

/// Whether the lock budget, where it cannot hold every layer, takes the most routed experts of every layer (a host tier, banks::tier_within)
/// in place of whole layers: on a CUDA build on Windows, where the CPU's experts of the layers not locked fault their pages back into a
/// working set at its limit (plan/20261119-qwen-host-tier.md); not elsewhere, where memory holds the banks and whole layers turn the
/// GPU's assist on. STRAYDOG_HOST_TIER=1 or 0 says which on any build.
fn host_tier_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| match std::env::var("STRAYDOG_HOST_TIER").as_deref().map(str::trim) {
        Ok("1") => true,
        Ok("0") => false,
        _ => cfg!(all(windows, feature = "cuda")),
    })
}

/// Where a checkpoint's recurrent states come from ([`Model::save_checkpoint_from`]).
#[derive(Clone, Copy)]
enum Saved {
    /// The devices' states now: the sequence ends at the checkpoint.
    Device,
    /// The capture a prompt batch or layer-order pass took at the checkpoint, inside spare capture buffer `slot`.
    Capture(usize),
    /// The checkpoint slot another kind took at the same place.
    Slot(usize),
}
pub const VOCABULARY: usize = 248320;

/// Host bytes of one sequence's state before the GPU takes its attention and recurrence: each
/// attention layer's (the MTP layer's too, `drafting`) QSA K/V, pooled indexer keys and the
/// indexer's rolling history (eight inputs), DeltaNet state and convolution, PLE history.
pub fn context_state_bytes(context: u64, drafting: bool, shape: Shape) -> u64 {
    let state = attention_layers(drafting, shape) * (context * 4 * crate::gpu::KV_ROW_FLOATS_F16 + (context / 4 + 1) * 128 + 8 * 128) * 4;
    state + recurrent_bytes(shape)
}

/// Bytes of the state a sequence keeps whatever its length: each DeltaNet layer's states (a head's 128 x 128) and convolution
/// history (four inputs of its convolved columns), and the PLE layer's history (ten rows of HyperConnection's width).
fn recurrent_bytes(shape: Shape) -> u64 {
    let delta = shape.delta_value_heads * crate::shape::DELTA_HEAD * crate::shape::DELTA_HEAD + 4 * shape.delta_channels();
    ((shape.delta_layers() * delta + 10 * shape.hc_width()) * 4) as u64
}

/// The bytes one more token of context adds to [`context_state_bytes`]: every attention layer's K/V position and its share of
/// the pooled indexer keys (28,288 with the MTP layer: thirteen layers of 2,048 and 128). What a bundle's footprint counts of the
/// context ([`crate::bundle::footprint`]): the formula's own, so that it follows the K/V as it is held.
pub fn state_per_token(drafting: bool, shape: Shape) -> u64 {
    const CONTEXT: u64 = 262_144;
    (context_state_bytes(2 * CONTEXT, drafting, shape) - context_state_bytes(CONTEXT, drafting, shape)) / CONTEXT
}

/// A whole attention layer's K/V bytes a position in FP16: the conservative estimate in
/// [`context_state_bytes`], also subtracted from it when the K/V stays in VRAM.
const KV_POSITION_BYTES: u64 = 4 * crate::gpu::KV_ROW_FLOATS_F16 * 4;

/// A whole attention layer's K/V bytes a position as it is held ([`crate::gpu::KvFormat::selected`]): what its memory takes.
fn kv_position_bytes() -> u64 {
    4 * crate::gpu::KvFormat::selected().row_bytes()
}

/// The layers with QSA attention: the decoder's (Qwen3.8's twelve), and the MTP layer when drafting.
fn attention_layers(drafting: bool, shape: Shape) -> u64 {
    (shape.attention_layers() + usize::from(drafting)) as u64
}

/// Whether the whole context's K/V, in its held format, takes at most a quarter of the
/// GPUs' total budget. Weights, workspaces and each GPU's share are checked by placement.
fn kv_fits_budget(context: u64, drafting: bool, format: crate::gpu::KvFormat, budget: u64, shape: Shape) -> bool {
    kv_bytes_for(context, drafting, format, shape) <= u128::from(budget / 4)
}

/// Bytes held by `positions` of QSA K/V across all attention layers in `format`.
pub(super) fn kv_bytes_for(positions: u64, drafting: bool, format: crate::gpu::KvFormat, shape: Shape) -> u128 {
    u128::from(attention_layers(drafting, shape)) * u128::from(positions) * 4 * u128::from(format.row_bytes())
}

/// Whether `positions` of QSA K/V fit within `limit` bytes of VRAM.
pub(super) fn kv_fits_limit(positions: u64, drafting: bool, format: crate::gpu::KvFormat, limit: u64, shape: Shape) -> bool {
    kv_bytes_for(positions, drafting, format, shape) <= u128::from(limit)
}

/// Maximum 4096-aligned K/V positions whose held QSA bytes stay within `limit` bytes of VRAM.
pub(super) fn kv_max_positions_for_limit(drafting: bool, format: crate::gpu::KvFormat, limit: u64, shape: Shape) -> usize {
    let per_position = u128::from(attention_layers(drafting, shape)) * 4 * u128::from(format.row_bytes());
    if per_position == 0 {
        return 0;
    }
    let positions = (u128::from(limit) / per_position).min(usize::MAX as u128) as usize;
    positions / 4096 * 4096
}

/// The share of what a partly resident K/V and the expert slots hold together past which a K/V that started in VRAM goes to host memory at
/// the first request: a tenth ([`Model::kv_to_host_if_crowding`]).
pub(super) const KV_CROWDING_SHARE: u128 = 10;

/// Maximum VRAM bytes a partially resident model may dedicate to K/V before migrating it to mapped host memory.
/// Controlled by `STRAYDOG_KV_VRAM_SHARE`: unset defaults to `1/4` (`budget / 4`), `0`/`off` disables dynamic
/// VRAM-start + host spillover (reverts to whole-context `kv_fits_budget` only), and a fraction `a/b` or float
/// in `(0, 0.5]` sets that share of `budget`.
pub(super) fn kv_vram_limit_bytes(budget: u64) -> Result<Option<u64>> {
    kv_vram_limit_from_str(std::env::var("STRAYDOG_KV_VRAM_SHARE").ok().as_deref(), budget)
}

pub(super) fn kv_vram_limit_from_str(value: Option<&str>, budget: u64) -> Result<Option<u64>> {
    let Some(raw) = value.map(str::trim).filter(|raw| !raw.is_empty()) else {
        return Ok(Some(budget / 4));
    };
    if raw == "0" || raw.eq_ignore_ascii_case("off") || raw.eq_ignore_ascii_case("false") {
        return Ok(None);
    }
    if let Some((num, den)) = raw.split_once('/') {
        let num: u64 = num.trim().parse().map_err(|_| format!("STRAYDOG_KV_VRAM_SHARE {raw:?}: 0, off, a fraction in (0, 1/2], or a share in (0, 0.5]"))?;
        let den: u64 = den.trim().parse().map_err(|_| format!("STRAYDOG_KV_VRAM_SHARE {raw:?}: 0, off, a fraction in (0, 1/2], or a share in (0, 0.5]"))?;
        if num == 0 || den == 0 || u128::from(num) * 2 > u128::from(den) {
            return Err(format!("STRAYDOG_KV_VRAM_SHARE {raw:?}: 0, off, a fraction in (0, 1/2], or a share in (0, 0.5]"));
        }
        return Ok(Some(((u128::from(budget) * u128::from(num)) / u128::from(den)) as u64));
    }
    let share: f64 = raw.parse().map_err(|_| format!("STRAYDOG_KV_VRAM_SHARE {raw:?}: 0, off, a fraction in (0, 1/2], or a share in (0, 0.5]"))?;
    if !share.is_finite() || share <= 0.0 || share > 0.5 {
        return Err(format!("STRAYDOG_KV_VRAM_SHARE {raw:?}: 0, off, a fraction in (0, 1/2], or a share in (0, 0.5]"));
    }
    Ok(Some((budget as f64 * share) as u64))
}

/// The end of a K/V growth's error when page-locking found no memory (`sd_kv_grow`): every state
/// is sound, and a shorter sequence can still run.
pub const KV_NO_MEMORY: &str = "not enough host memory for the K/V of this sequence";

/// The end of a K/V growth's error when the VRAM had no room for the longer K/V beside what the device holds (`sd_kv_grow`): as [`KV_NO_MEMORY`], every
/// state is sound, and a shorter sequence can still run.
pub const KV_NO_VRAM: &str = "not enough VRAM for the K/V of this sequence";

/// The model is intact, but its fixed allocations leave too little GPU memory for a request.
pub const VRAM_NO_MEMORY: &str = "not enough GPU memory to serve this request";

/// Combine completed device work without hiding a device fault behind a recovered wait.
/// Both calls have already finished, so choosing an error never skips another device's cleanup.
fn finish_device_work<T>(work: Result<T>, finished: Result<()>) -> Result<T> {
    match (work, finished) {
        (Ok(value), Ok(())) => Ok(value),
        (Err(first), Err(second)) if first.ends_with(crate::gpu::HYBRID_WAIT_RECOVERED) => Err(second),
        (Err(error), _) | (Ok(_), Err(error)) => Err(error),
    }
}

/// The end of the error of what an image asked and the devices could not give, or of a prompt whose image rows would run in a
/// pass of one row, which no pass of its kind takes (the chat template cannot render one: its images are followed by text enough).
/// The devices are sound: the request fails, and the engine resets.
pub const IMAGE_REFUSED: &str = "(a request with an image, refused)";

/// The error of a pass that the warm-up behind "ready" stopped in the middle, for a request that came ([`Model::set_warm_stop`]): no device is
/// left in a state the warm-up's reset does not take back.
pub const WARM_STOPPED: &str = "Straydog warm-up stopped for a request";

/// Whether `error` is [`WARM_STOPPED`] (it may be joined to the error of restoring the expert slots after it).
pub fn is_warm_stop(error: &str) -> bool {
    error.contains(WARM_STOPPED)
}

/// The chooser of a model of `most` drafts at most that begins at `saved`, the width an earlier run chose, in place of `current`: None where `current`
/// stays. That is where the drafts are `held`, `saved` is not a width the model offers (1 to `most`), the chooser has made its first choice, or it has
/// begun a probe: what it chose or measured is not thrown away. The passes it has seen before that are the warm-up's two (each of its prompts
/// decodes one token through the chooser, as cold passes of one row with no draft: nothing in its windows) and a request's that came first.
fn chooser_started_at(current: &width::Chooser, most: usize, held: bool, saved: usize) -> Option<width::Chooser> {
    let (_, probed) = current.passes();
    (!held && (1..=most).contains(&saved) && !current.decided() && probed == 0).then(|| width::Chooser::new(most, saved))
}

/// Development: the layer-order bank loads left before one fails ([`fail_layer_bank_after`]); `u64::MAX`, none fails.
static BANK_LOADS_BEFORE_FAILURE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(u64::MAX);

/// Development (a test of what a pass that fails leaves): the layer-order bank load after `loads` more fails, once, as a read of a layer's
/// banks refused on Windows by the working-set quota ended one, with the layers before it queued and their rows moving; `u64::MAX` turns it off.
pub fn fail_layer_bank_after(loads: u64) {
    BANK_LOADS_BEFORE_FAILURE.store(loads, std::sync::atomic::Ordering::SeqCst);
}

/// Whether this load is the one [`fail_layer_bank_after`] asked to fail.
fn injected_bank_failure() -> bool {
    use std::sync::atomic::Ordering;
    let mut left = BANK_LOADS_BEFORE_FAILURE.load(Ordering::Relaxed);
    loop {
        if left == u64::MAX {
            return false;
        }
        let next = if left == 0 { u64::MAX } else { left - 1 };
        match BANK_LOADS_BEFORE_FAILURE.compare_exchange_weak(left, next, Ordering::SeqCst, Ordering::SeqCst) {
            Ok(_) => return left == 0,
            Err(actual) => left = actual,
        }
    }
}

/// The rows a layer-order batch needs to beat the ordinary path when the banks fit in RAM, on Windows.
const LAYER_PREFILL_FIT_ROWS: u64 = 512;
/// The rows it needs where they do not: its MoE takes time inversely with them (a 3.8K follow-up under memory pressure on the RTX 5070 Ti:
/// 12.7 s at 256 rows against the ordinary path's 16.0 s; about even at 128 rows by the 32.6K fits, losing below).
const LAYER_PREFILL_SHORT_ROWS: u64 = 128;

/// The half ordinary batches of new tokens from which layer order wins where the banks fit (at [`LAYER_PREFILL_FIT_ROWS`] or more): every
/// batch of the ordinary path transfers the routed experts again. Windows two: a prompt past one ordinary batch (IQ2_XS on an RTX 5070 Ti at
/// 5.5 GiB, banks in RAM: 8.2K new 17.5 s at 512 rows against 25.4 s; 32.6K at 256 rows 73.7 s both; 3.8K at 128 rows 16.1 s against 10.0 s;
/// Qwen4-35B-A3B UD-Q4_K_XL at 9.5 GiB, ordinary batches of 4096 rows, layer order at 2048: 4608 new 1,851 against 1,490 tok/s, 5364
/// 2,118 against 1,530, and 3584, one batch, 1,334 against 1,571; the same at 5.2 GiB). Linux reads them faster and
/// takes five, with a pass's host rows moved beside the compute (UD-IQ1_S on a Radeon AI PRO R9700 at 5.5 GiB, ordinary batches of 4096 rows,
/// layer order at 2048: 8045 new 5.86 s against 5.53, 11980 new 7.50 against 8.12, 15897 new 9.42 against 10.88, 31859 new 17.41 against
/// 20.41, 95204 new 53.63 against 61.97: even near 9.4K); with the round trip that
/// waits for each copy (STRAYDOG_LAYER_ROWS_OVERLAP=0) it keeps the ordinary path, as before the rows moved beside the compute (the same banks
/// and budget, IQ2_XS: 14.9K new 22.4 s at 512 rows against 23.6 s, 3.7K 10.5 s against 6.4 s).
fn layer_prefill_fit_halves(rows_overlap: bool) -> usize {
    match (cfg!(windows), rows_overlap) {
        (true, _) => 2,
        (false, true) => 5,
        (false, false) => 0,
    }
}

/// The memory the banks may hold for a prefill: what RAM leaves beside `pinned` and [`crate::host::left_free`], bounded by what the system
/// has for them now (`now`, from [`crate::host::bank_room_now`]) when other programs have taken it. None where RAM is unknown.
fn layer_prefill_room(memory: u64, pinned: u64, now: Option<u64>) -> Option<u64> {
    if memory == 0 { return None; }
    let usable = memory.saturating_sub(pinned).saturating_sub(crate::host::left_free(memory));
    Some(now.map_or(usable, |now| usable.min(now)))
}

/// Layer ordering pays for loading every routed bank once when the ordinary path would reread banks that do not fit in RAM (`room`, from
/// [`layer_prefill_room`]): under memory pressure, the ordinary path reads them from the drive again every batch (32.6K new on the
/// RTX 5070 Ti with 4.1 GiB available: 161.8 s, layer order 73.0 s at 256 rows). Any shortage amortizes it over more than one ordinary
/// batch, at [`LAYER_PREFILL_SHORT_ROWS`] (`rows`, from [`Group::layer_prefill_rows`]): a slight one too, where the ordinary path,
/// reading the layers through the cache in turn, finds gone what the layers before it evicted (an RTX 5070 Ti PC at --vram 5.5, a 2,076-token prompt with a room of 33.3 GB for
/// 42.3 GB of banks: the ordinary path 10.18-10.76 s, layer order 7.97-8.42 with a room of 32.0 GB and two buffers read ahead). Where the banks fit, layer order is taken from `fit_halves` half ordinary batches (0: never; see
/// [`layer_prefill_fit_halves`]) when it can take [`LAYER_PREFILL_FIT_ROWS`]: every batch of the ordinary path streams most of the absent experts again (IQ2_XS on
/// an RTX 5070 Ti at 10 GiB, ordinary batches of 4096 rows, layer order at 2048: 8981 new 10.4 to 12.4 s against 8.4 to 8.6, 55 to 61
/// thousand experts streamed against 25.5; 6357 new 7.9 to 8.5 s against 7.3 to 7.7; 4519 new 6.2 to 6.5 s against 6.4 to 6.7).
fn layer_prefill_needed(new_tokens: usize, batch: usize, ordinary: usize, banks: u64, room: Option<u64>, rows: u64, fit_halves: usize) -> bool {
    if fit_halves > 0 && rows >= LAYER_PREFILL_FIT_ROWS && new_tokens * 2 >= ordinary.max(batch).max(1) * fit_halves {
        return true;
    }
    let Some(room) = room else { return false };
    if banks <= room || rows < LAYER_PREFILL_SHORT_ROWS { return false; }
    new_tokens > ordinary.max(batch).max(1)
}

/// The new tokens from which [`layer_prefill_scarce`] takes layer order: those from which an ordinary batch of 1,024 rows widens and lets
/// the expert pool go, where a layer-order pass keeps most of it (sd_expert_slots_lend). On an RTX 5070 Ti at VRAM auto (Qwen4-35B-A3B,
/// context 262,144, an agent job) follow-ups of 1,079 and 1,324 new tokens took 1.68 and 1.55 s the ordinary way, the replies after them
/// 116 and 75 tok/s, where layer order read 1,853 and 1,929 in 1.32 and 1.35 s, its replies 172 and 150 tok/s. (1,800 until 12-12, when a
/// pass let the whole pool go too: at --vram 5.5, 1,603 new 1.98 s in layer order against 1.81-1.87.)
const LAYER_PREFILL_SCARCE_TOKENS: usize = 1024;
/// [`LAYER_PREFILL_SCARCE_TOKENS`] where the slots hold less than [`LAYER_PREFILL_SMALL_POOL_SHARE`] of the experts: a small pool costs the
/// ordinary path little to let go and fill again, and below this layer order was slower (--vram 5.5, 1,081 slots for 10,240 experts of
/// Qwen4-35B-A3B, a coding agent's replayed conversation alternated twice: 1,093-1,383 new tokens 24-149 ms slower in layer order, 1,603
/// 44 ms faster; Qwen3.8-Flash-Next UD-IQ1_S there 1,212 new 260 ms slower, 1,386 and 1,609 287 and 434 ms faster).
const LAYER_PREFILL_SCARCE_TOKENS_SMALL_POOL: usize = 1536;
/// The share of the experts below which the slots are a small pool for [`LAYER_PREFILL_SCARCE_TOKENS_SMALL_POOL`]: between the 10.5% at
/// --vram 5.5 and the 32-35% at VRAM auto on an RTX 5070 Ti.
const LAYER_PREFILL_SMALL_POOL_SHARE: f64 = 0.2;
/// On Windows, once a short follow-up widens past one ordinary batch (1,024 rows), the ordinary path lets the whole expert pool go
/// (`begin_long_prefill` on one GPU) and streams every routed expert while the GPU waits, starting the reply cold. A layer-order pass
/// keeps most of the pool (`sd_expert_slots_lend`) and reads banks ahead beside compute, so Windows takes layer order from
/// [`LAYER_PREFILL_SCARCE_TOKENS`] new tokens (or [`LAYER_PREFILL_SCARCE_TOKENS_SMALL_POOL`] when the pool holds less than
/// [`LAYER_PREFILL_SMALL_POOL_SHARE`] of the experts) regardless of how large the partial pool is, whenever it can take
/// [`LAYER_PREFILL_FIT_ROWS`] (`rows`).
fn layer_prefill_scarce(new_tokens: usize, slots: u64, experts: u64, rows: u64, windows: bool) -> bool {
    let least = if (slots as f64) < LAYER_PREFILL_SMALL_POOL_SHARE * experts as f64 { LAYER_PREFILL_SCARCE_TOKENS_SMALL_POOL } else { LAYER_PREFILL_SCARCE_TOKENS };
    windows && rows >= LAYER_PREFILL_FIT_ROWS && experts > 0 && new_tokens >= least
}

/// The spans a resident prefill runs: the first layer alone, then each device's decoder layers (`boundaries`, from layer 1) in spans of at most
/// `width` layers.
fn prefill_spans(boundaries: &[(usize, usize)], width: usize) -> Vec<(usize, usize)> {
    let mut spans = vec![(0, 1)];
    for (begin, end) in boundaries {
        spans.extend((*begin..*end).step_by(width).map(|first| (first, (first + width).min(*end))));
    }
    spans
}

/// The PLE table's row cache of a partially resident model with less memory than twice its banks.
pub const SCARCE_ROW_CACHE: u64 = 1 << 30;
/// The commit a K/V growth leaves the machine.
const KV_COMMIT_MARGIN: u64 = 2 << 30;
/// What a copy of a conversation's state into host memory leaves the machine: the stacks, heaps and page-locked buffers the rest of the engine
/// asks for as it goes are charged to the same commit, and a process that finds it gone ends there, whatever it was doing (Windows: STATUS_NO_MEMORY).
const COPY_COMMIT_MARGIN: u64 = KV_COMMIT_MARGIN;
/// The positions a partially resident model's K/V starts with, in host memory or in VRAM: page-locked, 12 GiB at the
/// whole context take from a small machine what the expert banks need, and few sequences reach it; in VRAM, what a short conversation does not
/// use is expert slots lost (Qwen3.8-Flash-Next at 262144: 3.45 GiB, some 1,800 slots), which a growth takes back from them as a sequence needs it.
pub const STARTING_KV: usize = 32768;

/// The positions the K/V of a model of `context` starts with: [`STARTING_KV`], or STRAYDOG_KV_START's (whole thousands of positions; 0, or the
/// context or more, keeps the whole context from the start: what a growth is measured against).
fn starting_kv(context: usize) -> usize {
    starting_kv_named(std::env::var("STRAYDOG_KV_START").ok().as_deref(), context)
}

fn starting_kv_named(value: Option<&str>, context: usize) -> usize {
    match value.and_then(|positions| positions.trim().parse::<usize>().ok()) {
        Some(0) => context,
        Some(positions) => positions.next_multiple_of(4096).min(context),
        None => STARTING_KV.min(context),
    }
}

/// A verification's buffers beside partially resident layers (`verify_reserve`), and the VRAM for expert slots a drafter must
/// leave to stay: a pass of rows the CPU would mostly compute gains little.
const VERIFY_BYTES: u64 = 160 << 20;
const DRAFTER_SLOT_ROOM: u64 = 128 << 20;
/// Speed first for a partially resident model: STRAYDOG_EXPERT_FLOOR, a router weight below which a route the CPU would run is
/// left out of its token (its weight taken as 0). Unset or 0: every route runs.
pub fn expert_floor() -> Result<Option<f32>> {
    match std::env::var("STRAYDOG_EXPERT_FLOOR") {
        Ok(value) if !value.is_empty() => {
            let floor: f32 = value.parse().map_err(|_| format!("STRAYDOG_EXPERT_FLOOR {value:?}: a router weight from 0 to 1"))?;
            if !(0.0..1.0).contains(&floor) {
                return Err(format!("STRAYDOG_EXPERT_FLOOR {value:?}: a router weight from 0 to 1").into());
            }
            Ok((floor > 0.0).then_some(floor))
        }
        _ => Ok(None),
    }
}

/// Parse `STRAYDOG_EXPERT_KEEP` (+ optional `STRAYDOG_EXPERT_KEEP_PENALTY`) before weight loading.
/// Unset, empty, or `all` is a no-op on every model shape; non-trivial values fail fast on unsupported models.
fn parse_expert_keep_env(shape: Shape) -> Result<Option<ranking_qwen38::ExpertKeep>> {
    let raw = match std::env::var("STRAYDOG_EXPERT_KEEP") {
        Ok(value) => value,
        Err(std::env::VarError::NotPresent) => return Ok(None),
        Err(std::env::VarError::NotUnicode(_)) => return Err("STRAYDOG_EXPERT_KEEP is not valid UTF-8".into()),
    };
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("all") {
        return Ok(None);
    }
    if shape != crate::shape::QWEN38 {
        return Err(format!("--expert-keep is not supported for {} in this engine", shape.model));
    }
    let Some(keep_count) = ranking_qwen38::parse_expert_keep(trimmed)? else {
        return Ok(None);
    };
    let mut keep = ranking_qwen38::ExpertKeep::new(keep_count)?;
    match std::env::var("STRAYDOG_EXPERT_KEEP_PENALTY") {
        Ok(raw_penalty) if !raw_penalty.trim().is_empty() => {
            let penalty = ranking_qwen38::parse_expert_keep_penalty(&raw_penalty)?;
            keep = keep.with_penalty(penalty)?;
        }
        Ok(_) | Err(std::env::VarError::NotPresent) => {}
        Err(std::env::VarError::NotUnicode(_)) => return Err("STRAYDOG_EXPERT_KEEP_PENALTY is not valid UTF-8".into()),
    }
    Ok(Some(keep))
}

/// Whether hard `--expert-keep` physically compacts resident MoE banks/routers (default on; `STRAYDOG_EXPERT_KEEP_COMPACT=0`
/// forces the 512-expert bias+mask path for A/B parity testing).
fn resident_compact_enabled() -> bool {
    !std::env::var("STRAYDOG_EXPERT_KEEP_COMPACT").ok().is_some_and(|v| {
        let s = v.trim();
        s == "0" || s.eq_ignore_ascii_case("off") || s.eq_ignore_ascii_case("false")
    })
}

/// Pre-placement Verity/chunk-authenticated Qwen3.8 router verification (fail-closed BEFORE model
/// placement or state/weight VRAM allocation), plus optional compaction + BF16 narrowing of the 48
/// decoder routers when `compact` is requested.
fn prepare_expert_keep_routers(weights: &mut Weights, keep: &ranking_qwen38::ExpertKeep, compact: bool) -> Result<()> {
    let names: Vec<String> = (0..ranking_qwen38::LAYERS).map(|layer| format!("blk.{layer}.ffn_gate_inp.weight")).collect();
    let loaded = weights.read_verified_tensors(&names)?;
    let mut raw_routers = Vec::with_capacity(ranking_qwen38::LAYERS);
    for (layer, (bytes, kind)) in loaded.into_iter().enumerate() {
        if kind != 0 {
            return Err(format!("expert_keep: layer {layer} ffn_gate_inp.weight has kind {kind}, expected F32 (0)"));
        }
        raw_routers.push(bytes);
    }
    ranking_qwen38::verify_qwen38_routers(raw_routers.iter().map(Vec::as_slice))?;
    if compact {
        let row_bytes = weights.shape.hidden * 4;
        for (layer, raw) in raw_routers.iter().enumerate() {
            let name = &names[layer];
            let ids = keep.kept_ids(layer)?;
            let mut compacted = Vec::with_capacity(ids.len() * row_bytes);
            for id in ids {
                let start = id * row_bytes;
                let end = start + row_bytes;
                let slice = raw.get(start..end).ok_or_else(|| format!("expert_keep: router {name} row {id} out of range"))?;
                compacted.extend_from_slice(slice);
            }
            if crate::gpu::bf16_exact(raw) {
                let narrowed = crate::gpu::narrow_bf16(&compacted, name)?;
                weights.set_compact_router(layer, narrowed, 30);
            } else {
                weights.set_compact_router(layer, compacted, 0);
            }
        }
    }
    Ok(())
}

/// The share of the routed experts the slots hold at load from which a partially resident model on HIP starts with two drafts a pass, not one
/// ([`width::Chooser`] takes it from there, by what its passes cost: the starting width is where today's rule was measured right). Routing is
/// uneven: IQ3_S on an R9700, the slots of `--vram 24` (30% at load, 39% once the K/V has settled) serve 87% of the routes, and the second draft
/// costs less CPU. Two drafts against one, same seeds, tok/s of a second and third request: `--vram 24` 69.5, 70.5 / 67.7, 61.4; 16 (17%) 58.7,
/// 57.3 / 57.4, 56.6; 12 (under 15%) 50.1, 49.1 / 50.7, 48.0.
const TWO_DRAFTS_START: f64 = 0.15;
/// The experts' slots a partial placement keeps out of its pool for staging, its VRAM margin (`Group::create_expert_slots`), and the room its gate
/// asks beyond them (`Model::prepare_hybrid_moe`).
pub(crate) const STAGING_SLOTS: u64 = 32;
/// The GPU's layer work with a verification's rows in two groups, against with them together, before a request has shown it: the dense
/// weights are read once a group (one R9700, Qwen3.8 UD-IQ2_XS at --vram 5.5, 2-row passes: 6.2 -> 10.9 ms a token). It is not one figure:
/// at --vram 9 with the assist off the same R9700 went 5.2 -> 13.9 and 5.7 -> 18.9, its experts beside the CPU 1.7 -> 4.5 and 1.8 -> 6.7, so
/// [`InterleaveChoice`] keeps what a request with the rows interleaved measured.
const INTERLEAVE_LAYER_FACTOR: f64 = 1.76;
/// How much longer than the GPU's split work the CPU's experts must take before the rows are interleaved: wide enough that one R9700 at
/// --vram 9 with the assist off (CPU 12.5 ms a token, layer work 5.2, experts 1.7, where interleaving lost) does not turn on, and an
/// RTX 5070 Ti at 5.5 and 9 GiB (CPU 17.9 and 14.3, layer work 4.6 and 4.4, experts 1.2 and 1.5, where it gained) does.
const INTERLEAVE_MARGIN: f64 = 1.25;

/// Whether a partially resident model's verifications interleave their rows, chosen from each request's times (ms a token): the CPU's
/// experts, the GPU's layer work and its experts beside the CPU. On where the CPU's side outlasts the GPU's as it would be with the rows
/// split, by [`INTERLEAVE_MARGIN`]; kept on while it still does. The split's cost is learned from the last request that ran interleaved
/// (its layer work and experts against the request before it), so that a machine where the guess was wrong pays it in one request, not
/// in turns on and off.
#[derive(Debug, Clone, Default)]
struct InterleaveChoice {
    on: bool,
    /// The last request's layer work and experts with the rows together.
    together: Option<(f64, f64)>,
    /// What interleaving multiplied them by, as measured.
    learned: Option<(f64, f64)>,
}

impl InterleaveChoice {
    /// A request ended with `cpu`, `layer` and `experts` ms a token, with the rows as `self.on` had them: whether the next ones interleave.
    fn observe(&mut self, cpu: f64, layer: f64, experts: f64) -> bool {
        if self.on {
            if let Some((layer_together, experts_together)) = self.together.filter(|(l, _)| *l > 0.0) {
                self.learned = Some((layer / layer_together, if experts_together > 0.0 { experts / experts_together } else { 1.0 }));
            }
            self.on = cpu > layer + experts;
        } else {
            self.together = Some((layer, experts));
            let (layer_factor, experts_factor) = self.learned.unwrap_or((INTERLEAVE_LAYER_FACTOR, 1.0));
            self.on = cpu > INTERLEAVE_MARGIN * (layer_factor * layer + experts_factor * experts);
        }
        self.on
    }
}

/// CUDA starts with missed routes on the CPU. Where its tuner runs ([`assist_tuned`]) it changes this level only after the level in force
/// loses two consecutive rounds by at least 3%. STRAYDOG_ASSIST=N holds N instead.
const CUDA_ASSIST: u32 = 0;

/// Whether a level no one named is left to the tuner: on an AMD build, on a CUDA build with two devices, and where STRAYDOG_ASSIST=tune
/// asks. One NVIDIA GPU holds [`CUDA_ASSIST`] otherwise: the CUDA tuner times a level by the layers' time per emitted token, which
/// follows the drafts' acceptance (the text's: 10% from one window to the next), and on an RTX 5070 Ti (UD-IQ2_XS, code prompt, 900
/// tokens, eight requests of one server), where 0 is the fastest level (84.9 tok/s against 77.6 at 4), one server in four moved from
/// 0 to 8 at its sixth request and decoded 67-71 tok/s where it had 76; the rounds' passes cost the others up to 3%. Two RTX 3090 on
/// a slow host (the ordinary loop) gain from 58.8-68.4 to 112-124 tok/s by the tuner, and a wrong step between 4 and 8 costs them little.
fn assist_tuned(cuda: bool, devices: usize, named: Option<&str>) -> bool {
    !cuda || devices > 1 || named == Some("tune")
}

/// The staging slots a wide partial read (batches of [`PRESTAGE_BATCH`] rows and more, on two NVIDIA GPUs) adds for the experts of the layer under
/// way that its slots do not hold: they come over the bus beside the layer's own work (gpu/hybrid_slots.hpp, prestage). STRAYDOG_PRESTAGE
/// names another count (0: none), to measure.
const PRESTAGE_SLOTS: u64 = 192;
const PRESTAGE_BATCH: usize = 2048;

fn prestage_slots() -> u64 {
    std::env::var("STRAYDOG_PRESTAGE").ok().and_then(|v| v.trim().parse::<u64>().ok()).filter(|slots| *slots <= 512).unwrap_or(PRESTAGE_SLOTS)
}
pub(crate) const SLOTS_MARGIN: u64 = 64 << 20;
const STAGING_GATE: u64 = 128 << 20;

/// Target dense weights and the staging room a partially resident placement must keep.
fn partial_requirements(mut dense: Vec<(String, u64)>, kinds: &[[u32; 3]], prestage: u64, shape: Shape) -> Vec<(String, u64)> {
    let staging = (STAGING_SLOTS + prestage) * kinds.iter().map(|kinds| expert_bytes(*kinds, shape)).max().unwrap() + STAGING_GATE;
    dense.push(("@hybrid:staging".into(), staging));
    dense
}

/// The requested drafter's dense weights and verification room beside the target requirements.
fn partial_drafter_requirements(mut target: Vec<(String, u64)>, drafter: Vec<(String, u64)>) -> Vec<(String, u64)> {
    // Its routed experts use the same slots as the target's, not a separate resident bank.
    target.extend(drafter.into_iter().filter(|(name, _)| !name.ends_with("_exps.weight")));
    target.push(("@verify:buffers".into(), VERIFY_BYTES));
    target.push(("@hybrid:slots".into(), DRAFTER_SLOT_ROOM));
    target
}

/// The VRAM a partially resident Qwen3.8 without a drafter leaves its expert slots in a `budget` on one GPU, with `dense` bytes of pinned
/// weights ([`crate::weights::Weights::dense_requirements`]), experts of up to `expert` bytes and a context of `context` tokens that its
/// K/V may grow to; None if the placement would refuse it ([`Model::prepare_hybrid_moe`]'s gate at the K/V a model starts with), or a
/// growth to the whole context find no room for the longer indexers. What `straydog setup` tells of a machine rests on this.
pub fn partial_slot_bytes(dense: u64, expert: u64, context: u64, prefill: u64, budget: u64, shape: Shape) -> Option<u64> {
    let decoder = crate::gpu::decoder_workspace_bytes(context.min(prefill));
    let kv = context.min(STARTING_KV as u64);
    let starting = crate::gpu::partial_state_bytes(kv, context, prefill, budget, shape);
    let stage = STAGING_SLOTS * expert;
    let gate = starting + dense + stage + STAGING_GATE + decoder + crate::gpu::Backend::slack(budget);
    if gate > budget {
        return None;
    }
    budget.checked_sub(crate::gpu::partial_state_bytes(context, context, prefill, budget, shape) + dense + decoder + stage + SLOTS_MARGIN)
}

/// Page-locked host bytes of the recurrent state's copies: [`CHECKPOINTS`] and [`PARK_SLOTS`].
pub fn checkpoint_bytes(shape: Shape) -> u64 {
    (CHECKPOINTS.len() + PARK_SLOTS.len()) as u64 * recurrent_bytes(shape)
}
/// New tokens from which a partially resident model's batches take the slots' VRAM: past one batch, the second batch's streaming costs more
/// than putting the slots back, a fraction of a second.
const LONG_PREFILL: usize = 1536;
/// Refilling multiple GPUs' expert caches costs several seconds; shorter prompts keep their
/// original workspaces instead of paying that cost to borrow slots.
const MULTI_GPU_LONG_PREFILL: usize = 65_536;
/// New tokens from which a read's DeltaNet layers scan in chunks of tokens (gpu/gated_delta_chunk.hpp) where the token-by-token scan
/// ran: a read this long spends a tenth of its time in the recurrence, and the chunked scan takes about 2.5 s off a 242K one. Its sums are in
/// another order (README, Numerics says how far that moves the outputs). Shorter reads (a conversation's turns, the pinned tests'
/// prompts) keep the scan, so their bits stay as they were. Qwen4-35B-A3B's reads on RDNA4 do not ([`QWEN4_CHUNKED_SCAN_READ`]).
pub const CHUNKED_SCAN_READ: usize = 16_384;
/// [`CHUNKED_SCAN_READ`] of Qwen4-35B-A3B in a HIP build (RDNA4; a CUDA build keeps the other, unmeasured there): every read scans in
/// chunks and fuses its HyperConnections, whatever its length. Served reads of code (UD-Q4_K_XL, 2026-12-07, alternated twice): one R9700
/// 2K 470 -> 436 ms, 4K 934 -> 867, 8K 1,908 -> 1,775 (-7%); two R9700 2K 260 -> 238 ms, 8K 965 -> 869 (-10%); 64 and 256 tokens
/// unchanged. The first logits move as another batch width moves them (KL 0.013-0.074 against 0.032-0.059 for batch 512, at 512, 2K
/// and 8K tokens, the top token kept); Qwen4 has no pinned test of short reads' bits.
pub const QWEN4_CHUNKED_SCAN_READ: usize = 0;
/// A partially resident model's passes in a row with a draft: one alone then keeps [`Model::partial_drawn_cut`]'s measure current.
const PASSES_BETWEEN_LONE_ROWS: u32 = 64;

/// Expert bank bytes to page-lock given the host memory (0 if unknown): all of them with
/// memory twice their size; with at least 1.25 times, three quarters of the memory less the
/// page-locked sequence state, and no more than the banks; else none (the unlocked layers and
/// the PLE table would thrash). Each layer's lock still asks what is free when it is taken
/// (`host::lockable`). Half the memory left 9 of IQ3_S's 48 layers unlocked beside two RTX 3090
/// and 80 GiB: a layer that is not page-locked has none of its missed routes staged to the GPU
/// and is not launched ahead of its CPU experts, and with every layer locked the same machine
/// decoded 100 tok/s where it had 81 (117.5 to 129 with the two devices pipelined).
pub fn lock_budget(memory: u64, banks: u64, pinned_state: u64) -> u64 {
    // (development: STRAYDOG_LOCK_BUDGET=all, or a number of GiB, in place of the rule -- to measure what the layers the rule leaves
    // unlocked cost: a layer that is not page-locked has no route staged to the GPU and no layer launched ahead of its CPU experts)
    if let Ok(asked) = std::env::var("STRAYDOG_LOCK_BUDGET") {
        if asked == "all" {
            return banks;
        }
        if let Ok(gib) = asked.parse::<u64>() {
            return (gib << 30).min(banks);
        }
    }
    if memory == 0 || 4 * memory < 5 * banks {
        return 0;
    }
    if memory >= 2 * banks {
        return banks;
    }
    (memory / 4 * 3).saturating_sub(pinned_state).min(banks)
}

/// The part of a partially resident request's "other" (the request line's ms a token apart from the GPU wait and the CPU) that a decode
/// phase is, as the line names it. A lone row and a pass of drafts share one short list: the draft, the head, the first layer together
/// with the PLE, the acceptance and the commit, and the layers.
fn decode_part(phase: &str) -> Option<&'static str> {
    Some(match phase {
        "draft: embeddings" | "draft: catch-up and first draft" | "draft: next draft" | "draft: forced steps"
            | "draft: dflash2" | "draft: head" | "draft: selector" => "draft",
        "step: head" | "verify: head" => "head",
        "step: first layer" | "step: PLE rows wait" | "step: PLE layer"
            | "verify: protect, PLE prefetch, embeddings" | "verify: first layer" | "verify: PLE rows wait" | "verify: PLE layer"
            | "PLE prefetch" => "first/PLE",
        "accept" | "commit: DeltaNet replay" | "commit: PLE replay" | "commit: dflash2 ingest" => "accept",
        "step: layers (first device)" | "step: layers (second device)"
            | "verify: layers (queued)" | "verify: layers (first device)" | "verify: layers (second device)" => "layers",
        _ => return None,
    })
}

/// Milliseconds a generated token of each [`decode_part`], from the phases already timed. `generated` is at least 1.
fn decode_steps(phases: &BTreeMap<&'static str, f64>, generated: f64) -> BTreeMap<&'static str, f64> {
    let mut steps = BTreeMap::new();
    for (name, seconds) in phases {
        if let Some(part) = decode_part(name) {
            *steps.entry(part).or_default() += 1e3 * seconds / generated;
        }
    }
    steps
}

/// The longest prompt batch a partially resident model reads as passes of PROMPT_ROWS rows, as its decoding verifies, rather than as a
/// batch: [`PARTIAL_PROMPT_PASSES`] where the passes run on two devices at once (`overlapped`), none elsewhere.
fn prompt_passes(overlapped: bool) -> usize {
    if overlapped { PARTIAL_PROMPT_PASSES } else { 0 }
}

/// [`Model::partial_drawn_cut`] of the draft at position `at` (1 the first) from the running means of a pass's seconds by rows (0: none yet).
fn drawn_cut(pass_seconds: &[f64], at: usize) -> f32 {
    let seconds = |rows: usize| pass_seconds.get(rows - 1).copied().filter(|seconds| *seconds > 0.0);
    match (seconds(1), seconds(at), seconds(at + 1)) {
        (Some(one), Some(before), Some(after)) => (2.75 * ((after - before) / one) - 1.125).clamp(0.0, 0.9) as f32,
        _ if at > 1 => drawn_cut(pass_seconds, at - 1),
        _ => PARTIAL_DRAFT_CUT,
    }
}

/// Seconds per phase of a request's decode, and of its passes by rows (count, seconds, phases): every
/// phase with DS41_PROFILE set, else a partially resident model's [`decode_part`]s alone. The host's
/// clock alone: every call a phase covers returns after its device work, so no extra synchronization
/// is added.
struct Profile {
    /// Every phase is timed and reported (DS41_PROFILE).
    every: bool,
    phases: BTreeMap<&'static str, f64>,
    /// The phases of the pass under way, until its rows are known.
    pass: BTreeMap<&'static str, f64>,
    rows: [(u64, f64, BTreeMap<&'static str, f64>); QWEN_VERIFY_MAX + 1],
    /// A partially resident model's export wait and CPU seconds so far, for what each pass adds.
    hybrid: (f64, f64),
}

impl Default for Profile {
    fn default() -> Self {
        Self {
            every: false,
            phases: BTreeMap::new(),
            pass: BTreeMap::new(),
            rows: std::array::from_fn(|_| (0, 0.0, BTreeMap::new())),
            hybrid: (0.0, 0.0),
        }
    }
}

impl Profile {
    fn new(every: bool) -> Profile {
        Profile { every, ..Default::default() }
    }

    /// `seconds` of the pass under way went to the phase `name`: kept if every phase is, else if the request line names it.
    fn add(&mut self, name: &'static str, seconds: f64) {
        if self.every || decode_part(name).is_some() {
            *self.pass.entry(name).or_default() += seconds;
        }
    }

    /// The pass under way ends: it had `rows` rows and took `seconds`.
    fn end_pass(&mut self, rows: usize, seconds: f64) {
        self.rows[rows].0 += 1;
        self.rows[rows].1 += seconds;
        for (name, spent) in std::mem::take(&mut self.pass) {
            *self.phases.entry(name).or_default() += spent;
            *self.rows[rows].2.entry(name).or_default() += spent;
        }
    }

    /// Merge a scaled share of another `Profile` (e.g. a shared E2 batch pass) into this task's profile.
    fn merge_scaled(&mut self, other: &Profile, pass_rows: usize, pass_seconds: f64, scale: f64) {
        if scale <= 0.0 {
            return;
        }
        let r = pass_rows.clamp(1, QWEN_VERIFY_MAX);
        self.rows[r].0 += 1;
        self.rows[r].1 += pass_seconds * scale;
        for (&name, &spent) in &other.phases {
            let part = spent * scale;
            *self.phases.entry(name).or_default() += part;
            *self.rows[r].2.entry(name).or_default() += part;
        }
        for (&name, &spent) in &other.pass {
            let part = spent * scale;
            *self.phases.entry(name).or_default() += part;
            *self.rows[r].2.entry(name).or_default() += part;
        }
    }
}

/// The assist levels of the next decode passes of one row, the last going on, and where each pass's routes went (see [`Model::assist_script`]).
struct AssistScript {
    next: std::collections::VecDeque<u32>,
    /// The level in force, and the routes assisted, on the GPU and on the CPU by the end of the pass before.
    level: u32,
    routed: [u64; 3],
    trace: Vec<(u32, [u64; 3], f64)>,
}

/// The fewest rows a layer-order pass takes through every layer at most: the prompt's hidden rows it holds (40 KB a row, F32), and the
/// passes a prompt takes, each of which reads again every layer's banks that memory does not keep (a 250K prompt on Windows with 64 GB: 16
/// passes read some 36 GB of banks from the drive each). A host with more memory takes more ([`layer_prefill_rows_for`]);
/// STRAYDOG_LAYER_PREFILL_ROWS sets it, to measure ([`layer_prefill_rows`]).
const LAYER_PREFILL_ROWS: usize = 16384;
const LAYER_PREFILL_MIN: usize = 512;
/// The most a read back of the unlocked layers' banks reads a second ([`Model::read_back_banks`]), beside a reply's own faults: those read some
/// 0.35 GB a second from the drive (7 GB/s class) of an RTX 5070 Ti PC while a reply after a 99K prompt decoded at 20.9 tok/s.
const READ_BACK_RATE: u64 = 2 << 30;
/// How long a read back waits for the memory it plans with: right after a layer-order pass its rows and read-ahead copies are still being let
/// go (on an RTX 5070 Ti PC with 64 GB, 9-13 GiB available once they were, less than the 7.7 GiB kept free beside the first layer before).
const READ_BACK_WAIT: std::time::Duration = std::time::Duration::from_secs(3);
/// The chunks of a layer queued before the next layer's bank loads ahead ([`Model::load_prefill_bank_copy`]): the GPU has them to compute while
/// the host gathers a copied layer (some 50-90 ms on an RTX 5070 Ti PC). A layer of fewer chunks loads the next after its last, as before.
const LAYER_BANK_AHEAD_AFTER: usize = 3;
/// The chunks of `batch` tokens ahead of layer 1's whose PLE rows are asked for: as many as half a row cache of `capacity` rows keeps, a
/// token's 16 rows each at most, and at least one (as before; none kept, a prefetch reads nothing).
fn layer_ple_ahead(capacity: usize, batch: usize) -> usize {
    (capacity / 2 / (batch.max(1) * 16)).max(1)
}
/// The part of the host's memory a pass's hidden rows may take: a 16th, 4 GiB of 64 (98,304 rows; 49,152 of 32). On a 5070 Ti with 64 GB
/// and a 9 GiB budget, UD-IQ2_XS read 90,000 tokens in 76.1 s at 16,384 rows a pass, 52.7 s at 49,152 and 44.9 s at 98,304 (one pass), the
/// logits the same to the bit; served there, a new 95K prompt took 53.1 s with a 32nd, in two passes (two runs).
const LAYER_PREFILL_MEMORY_SHARE: u64 = 16;

/// The rows a layer-order pass takes: [`layer_prefill_rows_for`] this host's memory, or STRAYDOG_LAYER_PREFILL_ROWS when the process
/// starts (from [`LAYER_PREFILL_MIN`] to the context's limit; a value outside them, or not a number, keeps the default).
fn layer_prefill_rows(shape: Shape) -> usize {
    static ROWS: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *ROWS.get_or_init(|| layer_prefill_rows_named(std::env::var("STRAYDOG_LAYER_PREFILL_ROWS").ok().as_deref(), crate::host::host_memory_bytes(), shape))
}

/// The rows a pass takes on a host of `memory` bytes: those whose hidden rows fill a [`LAYER_PREFILL_MEMORY_SHARE`]th of it, in whole
/// [`LAYER_PREFILL_ROWS`], up to the context's limit. Fewer passes read the banks memory does not keep off the drive fewer times; whole
/// 16,384s keep a pass's batches breaking where they did, so the logits are the same to the bit on any host (at 50,176 rows a 90,000-token
/// read's were not).
/// The rows of a pass of `count` whose hidden rows fit in `lockable` page-lockable bytes, in whole [`LAYER_PREFILL_ROWS`] (the pass's
/// chunks the same, so the logits too): `count` where they all fit, or where not even one such fits (fewer rows a pass would then only
/// read the banks more often).
fn layer_prefill_rows_lockable(count: usize, lockable: u64, shape: Shape) -> usize {
    let rows = (lockable / (shape.hc_width() as u64 * 4)) as usize;
    let fit = rows / LAYER_PREFILL_ROWS * LAYER_PREFILL_ROWS;
    if rows >= count || fit < LAYER_PREFILL_ROWS { count } else { fit }
}

fn layer_prefill_rows_for(memory: u64, shape: Shape) -> usize {
    let rows = (memory / LAYER_PREFILL_MEMORY_SHARE / (shape.hc_width() as u64 * 4)) as usize / LAYER_PREFILL_ROWS * LAYER_PREFILL_ROWS;
    rows.clamp(LAYER_PREFILL_ROWS, shape.context)
}

/// Where a layer-order pass loads a layer's banks from.
#[derive(Debug, PartialEq, Eq)]
enum BankSource {
    /// The reader's checked copy, read ahead.
    Copy,
    /// The mapping, whose pages the layer's registration keeps checked (held for the load).
    Registered,
    /// A checked copy read now: the reader passed the layer by while it was registered, and its registration was given up since.
    ReadNow,
    /// The mapping, as with no reader at all.
    Mapping,
}

/// [`BankSource`] of a layer: whether the reader `copied` it ahead, whether the model's marks hold it `registered` now, and whether there is a
/// `reader`. A layer the reader skipped for its mark and that is no longer registered is not read from the mapping it no longer keeps.
fn bank_source(copied: bool, registered: bool, reader: bool) -> BankSource {
    match (copied, registered, reader) {
        (true, _, _) => BankSource::Copy,
        (false, true, _) => BankSource::Registered,
        (false, false, true) => BankSource::ReadNow,
        (false, false, false) => BankSource::Mapping,
    }
}

/// A read-ahead buffer's page lock and its bytes in the model's count of the buffers locked ([`Model::lock_bank_buffer`]): both given back when
/// the buffer goes, its lock before its pages.
struct BankBufferLock {
    _lock: crate::gpu::PageLock,
    bytes: u64,
    counted: Arc<std::sync::atomic::AtomicU64>,
}

impl Drop for BankBufferLock {
    fn drop(&mut self) {
        self.counted.fetch_sub(self.bytes, std::sync::atomic::Ordering::Relaxed);
    }
}

/// Where a layer-order pass keeps its hidden rows: on the host, each chunk's copies up and down waited for; held whole in VRAM; or on the host,
/// moving to and from a ring of two chunk slots in VRAM beside the compute ([`crate::gpu::RowsOverlap`]).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum PassRows { Host, Held, Overlapped }

/// The chunks of a layer whose rows come up before the layer's banks load (the ring has two slots).
fn rows_overlap_prime(chunks: usize) -> std::ops::Range<usize> {
    0..chunks.min(2)
}

/// The chunk whose rows come up once chunk `computed`'s span is queued, and its rows' copy down behind it: the slot is that chunk's, which the
/// rows of the chunk after the next take while the next is computed. None past the layer's last chunk (the next layer brings up its own first two).
fn rows_overlap_after_span(chunks: usize, computed: usize) -> Option<usize> {
    (computed + 2 < chunks).then_some(computed + 2)
}

fn layer_prefill_rows_named(value: Option<&str>, memory: u64, shape: Shape) -> usize {
    let default = layer_prefill_rows_for(memory, shape);
    match value.map(|value| value.trim().replace('_', "").parse::<usize>()) {
        None => default,
        Some(Ok(rows)) if (LAYER_PREFILL_MIN..=shape.context).contains(&rows) => rows,
        Some(_) => {
            eprintln!("WARN STRAYDOG_LAYER_PREFILL_ROWS must be a count from {LAYER_PREFILL_MIN} to {}; {default} rows a pass", shape.context);
            default
        }
    }
}

/// Layer order's outcome: fall back to the ordinary path, cancelled, the logits, or done up to a position from which the ordinary path
/// finishes the prompt (a short last segment, after the layer order has given its VRAM back).
enum LayerPrefill { Fallback, Cancelled, Ready(Vec<f32>), Continue(usize) }

/// How a layer-order prefill of `begin..end` splits: the position up to which it runs in layer order, and whether it keeps the staging
/// slots. A segment under [`LAYER_PREFILL_MIN`] runs the ordinary way, which needs them; short last segments (the reply's opening tokens
/// after a conversation's checkpoint, as most chat requests end, or after two checkpoints a few tokens apart, the first message's end and
/// the generation prompt of a conversation without a system prompt), fewer than [`LAYER_PREFILL_MIN`] tokens in all, are left to the
/// ordinary path after the layer order ends, so the layer order's rows may have the staging slots' VRAM. A short segment before a long one
/// keeps them. (Two such checkpoints kept them, which narrowed a 34,659-token pass on an RTX 5070 Ti PC to 128 rows from 384: 40.1-40.7 s
/// where one checkpoint's 35,910 tokens took 23.9-24.2.)
fn layer_prefill_split(begin: usize, end: usize, plan: &[(usize, Vec<&'static str>)], segment: usize) -> (usize, bool) {
    let checkpoints: Vec<usize> = plan.iter().map(|(at, _)| *at).collect();
    let stops = layer_prefill_stops(begin, end, &checkpoints, segment);
    let starts: Vec<usize> = [begin].into_iter().chain(stops.iter().copied()).collect();
    let short: Vec<bool> = stops.iter().zip(&starts).map(|(stop, start)| stop - start < LAYER_PREFILL_MIN).collect();
    match short.iter().position(|short| *short) {
        None => (end, false),
        Some(at) if at > 0 && end - starts[at] < LAYER_PREFILL_MIN => (starts[at], false),
        Some(_) => (end, true),
    }
}

/// Maximum number of tail checkpoints captured inside a single layer-order pass.
const MAX_LAYER_TAIL_CAPTURES: usize = 4;

/// If the trailing checkpoints from `layer_end` to `end` can all be captured inside the last
/// layer-order pass (eliminating the fallback ordinary prefill pass after `layer_end`), returns
/// the range `first..last` in `plan` of those tail checkpoints.
fn layer_tail_capture_range(position: usize, end: usize, layer_end: usize, plan: &[(usize, Vec<&'static str>)], segment: usize) -> Option<std::ops::Range<usize>> {
    if layer_end <= position || layer_end >= end || end - layer_end >= LAYER_PREFILL_MIN {
        return None;
    }
    let first = plan.iter().position(|(at, _)| *at == layer_end)?;
    let last = plan[first..].iter().position(|(at, _)| *at >= end).map_or(plan.len(), |offset| first + offset);
    let tail = &plan[first..last];
    if tail.is_empty() || tail.len() > MAX_LAYER_TAIL_CAPTURES {
        return None;
    }
    let mut prev: Option<usize> = None;
    for &(at, _) in tail {
        if let Some(before) = prev {
            if at <= before || at - before < 2 {
                return None;
            }
        }
        prev = Some(at);
    }
    if end - prev? < 2 {
        return None;
    }
    let earlier: Vec<usize> = plan[..first].iter().map(|(at, _)| *at).collect();
    let stops = layer_prefill_stops(position, end, &earlier, segment);
    let begin = stops.iter().rev().nth(1).copied().unwrap_or(position);
    (stops.last() == Some(&end) && layer_end > begin && layer_end - begin >= LAYER_PREFILL_MIN).then_some(first..last)
}

/// Common positions at which a layer-ordered prompt may stop: checkpoints plus segments of at most `segment` rows (a pass's).
fn layer_prefill_stops(begin: usize, end: usize, checkpoints: &[usize], segment: usize) -> Vec<usize> {
    let mut stops: Vec<usize> = checkpoints.iter().copied().chain([end]).filter(|at| *at > begin && *at <= end).collect();
    stops.sort_unstable();
    stops.dedup();
    let mut position = begin;
    let mut out = Vec::new();
    for stop in stops {
        while position < stop {
            position = position.saturating_add(segment.max(1)).min(stop);
            out.push(position);
        }
    }
    out
}

/// Layer spans and their MTP pairs use the same token chunks, including a tail of two instead of a one-row decode.
fn layer_prefill_chunks(begin: usize, end: usize, batch: usize) -> Vec<(usize, usize)> {
    let mut chunks = Vec::new();
    let mut first = begin;
    while first < end {
        let mut next = (first + batch).min(end);
        if end - next == 1 && next - first > 2 { next -= 1; }
        chunks.push((first, next));
        first = next;
    }
    chunks
}

/// Whether two CUDA devices overlap partially resident prompt batches ([`Model::prefill_overlapped`]).
fn prefill_overlap() -> bool {
    cfg!(feature = "cuda")
}

/// The batches `position..stop` of a read in batches of `batch` rows that two devices can take at once: all of them but a last of one row,
/// which takes the decode path as it does serially. A batch of fewer than two rows is the decode path's too (`Backend::prefill_layers_into` takes
/// two rows or more), so a read in batches of one row takes none at once.
fn overlap_batches(position: usize, stop: usize, batch: usize) -> Vec<(usize, usize)> {
    if batch < 2 {
        return Vec::new();
    }
    let mut batches = Vec::new();
    let mut at = position;
    while at < stop {
        let end = (at + batch.max(1)).min(stop);
        batches.push((at, end));
        at = end;
    }
    if batches.last().is_some_and(|(first, end)| end - first < 2) {
        batches.pop();
    }
    batches
}

/// Whether an overlapped read has been cancelled: the first device's loop saw it before a batch (`cut`), or it came while the second device drained
/// the last batches and the MTP pairs.
fn overlap_stopped(cut: bool, cancelled: &dyn Fn() -> bool) -> bool {
    cut || cancelled()
}

/// The batches a segment `position..stop` takes at once, where the overlap can be taken at all (`eligible`): none, without a list built, where it
/// cannot (HIP, one GPU, the layers in parts: the segment is then read a batch at a time, which must not cost a list of what remains each time).
fn overlap_segment(eligible: bool, position: usize, stop: usize, batch: usize) -> Option<Vec<(usize, usize)>> {
    if !eligible {
        return None;
    }
    let batches = overlap_batches(position, stop, batch);
    (batches.len() >= 2).then_some(batches)
}

/// The first device's share of a batch of the overlapped read: the embeddings, the PLE layer and the layers up to the split, whose rows come back to
/// `rows` for the second device (the serial path's hand-off from one device's workspace to the other's, through host memory). Over the device alone and
/// the PLE layer's operands, nothing of the Model: the second device's thread has the Model's other parts.
#[allow(clippy::too_many_arguments)]
fn overlap_first_half(device: &mut crate::gpu::Backend, ple_operands: &[Operand], tokens: &[u32], start: usize, end: usize,
                      spans: &[(usize, (usize, usize))], rows: &mut [f32], (embeddings, ple_rows): (Arc<Vec<f32>>, Vec<f32>),
                      times: &mut StageSeconds) -> Result<()> {
    let steps = (end - start) as u64;
    debug_assert_eq!(steps as usize, tokens[start..end].len());
    let clock = Instant::now();
    // (the rows the serial path reads here, `rows_at` and `ple_embeddings`, were read ahead by the batch's thread)
    device.prefill_embed(0, &embeddings)?;
    times.prep += clock.elapsed().as_secs_f64();
    for (at, (index, (first, last))) in spans.iter().enumerate() {
        if *index == 1 {
            let clock = Instant::now();
            device.prefill_ple("blk.1.", &ple_rows, ple_operands, 1)?;
            times.ple += clock.elapsed().as_secs_f64();
        }
        let clock = Instant::now();
        if at + 1 == spans.len() {
            device.prefill_layers_into(*first, *last, None, start as u64, steps, rows)?;
            times.last_span += clock.elapsed().as_secs_f64();
        } else {
            device.prefill_layers(*first, *last, None, start as u64, steps, 0)?;
            times.span_calls += clock.elapsed().as_secs_f64();
        }
    }
    Ok(())
}

/// Whether the layer split leaves the first layer and the PLE layer (the one after it, on the device of layer 1) both on the first device, as the
/// overlapped read's stages need: the first device's thread applies the PLE layer after layer 0 and the second device's thread has no such step, so
/// a split at layer 1 (`STRAYDOG_SPLIT=1`) reads serially.
fn overlap_split_ok(split: Option<usize>) -> bool {
    split.is_some_and(|split| split >= 2)
}

/// A matrix of the weights as an operand of its own bytes ([`Model::projection`]). The operands of the overlapped read are built by these functions over
/// the weights alone: the read holds the weights shared beside the two devices (each a `&mut` for its own thread), and an operand borrows from the
/// weights and from nothing else, which the compiler checks.
fn projection_of<'a>(weights: &'a Weights, name: &str) -> Result<Operand<'a>> {
    if let Some(part) = weights.column_part(name) {
        // (columns of another matrix, Qwen4's MTP input projection's halves: every row's run of them, as the upload gathers them)
        let tensor = weights.tensor(&part.source)?;
        let [cols, rows] = tensor.dims[..] else { return Err(format!("Straydog matrix rank mismatch: {}", part.source)) };
        let (bytes, kind) = weights.raw(&part.source, 0, None)?;
        let span = |count: u64| crate::formats::matrix_bytes(kind, 1, count as usize).map(|bytes| bytes as u64)
            .ok_or_else(|| format!("Straydog columns of {} do not fill blocks", part.source));
        let (pitch, first, width) = (span(cols)?, span(part.first)?, span(part.count)?);
        if bytes.len() as u64 != rows * pitch || part.first + part.count > cols {
            return Err(format!("Straydog columns do not fit {}", part.source));
        }
        let pieces = vec![Piece { source: bytes, at: 0, columns: Some(Columns { pitch, first, width, to_pitch: width }) }];
        return Ok(Operand { key: format!("{name}:None"), data: Data::Gather(pieces), kind, rows, cols: part.count });
    }
    let tensor = weights.tensor(name)?;
    let [cols, rows] = tensor.dims[..] else { return Err(format!("Straydog matrix rank mismatch: {name}")) };
    if crate::formats::block(tensor.kind).is_none() {
        return Err(format!("unsupported Straydog weight format {}: {name}", tensor.kind));
    }
    let (data, kind) = weights.raw(name, 0, None)?;
    Ok(Operand::bytes(format!("{name}:None"), data, kind, rows, cols))
}

/// [`Model::q8_projection`] over the weights alone.
fn q8_projection_of<'a>(weights: &'a Weights, name: &str) -> Result<Operand<'a>> {
    let operand = projection_of(weights, name)?;
    let float = matches!(operand.kind, 0 | 1 | 30);
    // On Qwen4, quantizing float indexer projections (indexer.q_proj / indexer.k_proj) to Q8_0 keeps all 5 QSA projections
    // uniform Q8_0 so they run on the fast gemv_q8_kind<8> path instead of falling back to gemv_q8_mixed.
    let qwen4_indexer = float && weights.shape.model == crate::bundle::QWEN4
        && (name.ends_with(".indexer.q_proj.weight") || name.ends_with(".indexer.k_proj.weight"))
        && std::env::var("STRAYDOG_INDEXER_Q8").map_or(true, |v| v != "0");
    if !(crate::weights::hc_quantized(name) || qwen4_indexer || crate::weights::drafter_quantized(weights.shape, name) && float) || !operand.cols.is_multiple_of(32) {
        return Ok(operand);
    }
    let Data::Bytes(bytes) = operand.data else { return Ok(operand) };
    Ok(Operand { key: format!("{name}:q8"), data: Data::Quantize(bytes, operand.kind), kind: 8, rows: operand.rows, cols: operand.cols })
}

/// [`Model::vector`] over the weights alone.
fn vector_of<'a>(weights: &'a Weights, name: &str, key: Option<&str>) -> Result<Operand<'a>> {
    let key = key.map_or_else(|| format!("@vector:{name}"), str::to_string);
    let (rows, cols) = weights.vector_shape(name)?;
    let (data, kind) = weights.raw(name, 0, None)?;
    Ok(Operand { key, data: Data::Decode(data, kind), kind: 0, rows: rows as u64, cols: cols as u64 })
}

/// The PLE layer's operands ([`Model::ple_operands`]) over the weights alone.
fn ple_operands_of(weights: &Weights) -> Result<Vec<Operand<'_>>> {
    let mut operands = vec![q8_projection_of(weights, "blk.1.ple_key.weight")?, q8_projection_of(weights, "blk.1.ple_value.weight")?];
    for name in ["ple_norm_key.weight", "ple_norm_query.weight", "ple_norm_conv.weight", "ple_conv1d.weight"] {
        operands.push(vector_of(weights, &format!("blk.1.{name}"), None)?);
    }
    Ok(operands)
}

/// The MTP layer's prologue operands ([`Model::mtp_operands`]) over the weights alone.
fn mtp_operands_of(weights: &Weights) -> Result<Vec<Operand<'_>>> {
    Ok(vec![vector_of(weights, "mtp.embed_norm.weight", None)?, q8_projection_of(weights, "mtp.fc_embedding.weight")?,
            vector_of(weights, "mtp.hidden_norm.weight", None)?, q8_projection_of(weights, "mtp.fc_hidden.weight")?])
}

/// The PLE table rows of `tokens`, which follow `before` (see [`Model::ple_indices`]), from the weights alone.
/// A text batch's token rows (unless they are decoded where they are needed) and its PLE rows, each decoded on a thread of its own
/// ([`Model::prepare_rows`]); `tokens` and `before` say which batch they are for.
pub(super) struct PreparedRows {
    /// (the last two tokens before the batch: what its PLE rows read of the history)
    before: Vec<u32>,
    tokens: Vec<u32>,
    pub(super) rows: Option<std::thread::JoinHandle<Result<BatchRows>>>,
    pub(super) ple: std::thread::JoinHandle<Result<BatchRows>>,
}

/// A batch's first-layer rows or its PLE rows: decoded to F32 on the host, or as the table holds them, which the devices expand to the
/// same F32 rows (an IQ4_NL table's rows are 0.14 of the F32 rows' bytes: a fresh 8K batch of Qwen4 staged 9.4 MB of each, not 67).
pub(super) enum BatchRows {
    Floats(Vec<f32>),
    Table(crate::weights::TableRows),
}

impl BatchRows {
    /// `name`'s rows `indices` of `weights`: as the table holds them where the devices expand its format ([`Weights::table_rows`]).
    pub(super) fn of(weights: &Weights, name: &str, indices: &[i64]) -> Result<BatchRows> {
        Ok(match weights.table_rows(name, indices)? {
            Some(rows) => BatchRows::Table(rows),
            None => BatchRows::Floats(weights.rows(name, indices)?),
        })
    }

    pub(super) fn floats(&self) -> Result<&[f32]> {
        match self {
            BatchRows::Floats(rows) => Ok(rows),
            BatchRows::Table(_) => Err("Straydog batch rows were not decoded on the host".into()),
        }
    }
}

impl PreparedRows {
    pub(super) fn of(&self, before: &[u32], tokens: &[u32]) -> bool {
        self.tokens == tokens && before[before.len().saturating_sub(2)..] == self.before[..]
    }
}

fn ple_indices_of(weights: &Weights, before: &[u32], tokens: &[u32]) -> Result<Vec<i64>> {
    let id = |token: &u32| if *token >= IMAGE_TOKEN { i64::from(IMAGE_PAD) } else { i64::from(*token) };
    let history: Vec<i64> = before[before.len().saturating_sub(2)..].iter().map(id).collect();
    let tokens: Vec<i64> = tokens.iter().map(id).collect();
    ngram_rows(&history, &tokens, &weights.integer_arrays)
}

/// A batch's first-layer rows and PLE rows, read from the weights ahead of the batch (the overlapped read's thread for it): what
/// [`Model::rows_at`] and [`Model::ple_embeddings`] make for a text batch, and the PLE rows of the batch after it asked for.
fn prepare_batch(weights: &Weights, tokens: &[u32], start: usize, end: usize, next: usize) -> Result<(Arc<Vec<f32>>, Vec<f32>)> {
    // (this batch's own rows are asked for before the next one's: the reads are served in the order they are asked for, and the first
    // device waits for these)
    let own = ple_indices_of(weights, &tokens[..start], &tokens[start..end])?;
    weights.prefetch_rows(PLE_TABLE, &own)?;
    for from in (end..next).step_by(4096) {
        let part = &tokens[from..(from + 4096).min(next)];
        let before = if from == end { &tokens[..end] } else { &tokens[end..from] };
        weights.prefetch_rows(PLE_TABLE, &ple_indices_of(weights, before, part)?)?;
    }
    let ids: Vec<i64> = tokens[start..end].iter().map(|token| i64::from(*token)).collect();
    let rows = weights.rows("token_embd.weight", &ids)?;
    let ple = weights.rows(PLE_TABLE, &own)?;
    Ok((Arc::new(rows), ple))
}

/// The rows of a pass of the MTP layer over a prompt batch's pairs on the overlapped read: the batch's all (the device runs the prologue in pieces
/// of 512 and the layer once over them, `sd_mtp_prompt_kept`), where 512 rows at a time made each pass's fixed costs (the CPU's routes, the
/// experts it streams, the host's reads) eight times a batch.
const MTP_PASS_ROWS: usize = 4096;

/// The MTP layer's pairs of a prompt batch on the second device, from the batch's final rows in the layer 47's workspace there: kept on the device
/// beside the row before them (`carried` rows of the batch before, else the host's `previous` row), and fed to the layer in passes of
/// [`MTP_PASS_ROWS`] pairs; the same pairs and the same device copies, with the device as an argument ([`Model::mtp_prompt_kept`]). `token_rows` are the
/// batch's tokens' rows of the embedding table (the rows the first device's embeddings are, read once for both devices).
fn mtp_prompt_pairs(backend: &mut crate::gpu::Backend, operands: &[Operand], token_rows: &[f32], tokens: &[u32], start: usize,
                    host: Option<&[f32]>, carried: u64) -> Result<()> {
    backend.mtp_keep(tokens.len() as u64, carried, host)?;
    let before = carried > 0 || host.is_some();
    let (following, first, row) = if before { (tokens, start - 1, 0) } else { (&tokens[1..], start, 1) };
    if following.is_empty() {
        return Ok(());
    }
    let hidden = backend.hidden();
    if token_rows.len() != tokens.len() * hidden {
        return Err("Straydog MTP pairs: the batch's token rows are not its tokens'".into());
    }
    backend.mtp_embed(if before { token_rows } else { &token_rows[hidden..] })?;
    for offset in (0..following.len()).step_by(MTP_PASS_ROWS) {
        let count = (following.len() - offset).min(MTP_PASS_ROWS) as u64;
        backend.mtp_prompt_kept(operands, (row + offset) as u64, offset as u64, count, (first + offset) as u64)?;
    }
    Ok(())
}

/// How an overlapped read of a segment ended ([`Model::prefill_overlapped`]).
enum Overlapped {
    /// No buffers for the rows between the devices: nothing was read.
    Declined,
    Cancelled,
    /// Every batch was read; the logits where the last of them ends the prompt.
    Read(Option<Vec<f32>>),
}

/// Seconds a stage of an overlapped read spent: the first device's thread (`first` working, `blocked` waiting for a buffer or for the second
/// device to take a batch) and the second's (`second` on its layers and the rows' upload, `mtp` on the MTP pairs, `idle` waiting for a batch).
#[derive(Default)]
struct StageSeconds {
    first: f64,
    blocked: f64,
    second: f64,
    mtp: f64,
    idle: f64,
    /// The first device's thread within `first`: the embeddings' upload, the PLE layer, the span calls that queue and the last span's (with the rows' copy).
    prep: f64,
    ple: f64,
    span_calls: f64,
    last_span: f64,
    /// The first device's thread waiting for a batch's rows (the token rows and the PLE table's, read beside it), within `first`.
    rows_wait: f64,
}

struct Checkpoint {
    slot: usize,
    tokens: Vec<u32>,
    final_hidden: Option<Vec<f32>>,
    /// With the MTP layer, its indexer's rolling history then: resuming here, the MTP layer's
    /// pair before completes its pooled block from the three inputs before it.
    history: Option<Positions>,
}

/// A sequence a prompt departed from, kept to come back to: its recurrent state in a slot and
/// its indexers' rolling history, taken when it departed, and of its positional state only what
/// later prompts would overwrite, copied out before they write it (`saved`, covering `covered`).
/// Below the covered positions the live sequence holds the same tokens; above them, to the
/// sequence's end, the positional state is still where the parked sequence left it (borrowed:
/// any write there first extends the coverage, [`Model::protect`]), so a short prompt after a
/// long conversation copies a few hundred positions, not the conversation.
struct Parked {
    tokens: Vec<u32>,
    final_hidden: Option<Vec<f32>>,
    slot: usize,
    history: Option<Positions>,
    saved: Vec<Positions>,
    covered: Option<(usize, usize)>,
    /// The state of a system block held at its root, imported ([`Model::import_prefix`]): once restored, the sequence is the root's too.
    root: bool,
    /// The state of a conversation held at one of its checkpoints, imported ([`Model::import_conversation`]): once restored, the sequence is
    /// the checkpoint's too.
    kept: bool,
}

impl Parked {
    /// Its lowest position copied out (its end while none is).
    fn from(&self) -> usize {
        self.covered.map_or(self.tokens.len(), |(from, _)| from)
    }
}

/// Non-active VRAM slot sequence metadata (`Model::slot_meta[slot]`).
/// Authoritative state for `active_slot` always lives on `Model.{history, images, final_hidden}`.
/// `rope_delta` is a GPU shadow cache and is NEVER stored here (always synced via `Model::sync_rope`).
#[derive(Default)]
struct VramSlotMeta {
    history: Vec<u32>,
    images: Vec<ImageSpan>,
    final_hidden: Option<Vec<f32>>,
}

/// Parked GPU+host sequence state for an inactive S1 concurrent slot (`slots[active_slot].state` is always `None`).
struct SlotState {
    tokens: Vec<u32>,
    final_hidden: Option<Vec<f32>>,
    positions: Option<Positions>,
    images: Vec<ImageSpan>,
    has_recurrent: bool,
    dflash2_ring: Option<Vec<crate::gpu::DFlash2RingSnapshot>>,
}

/// Lifecycle metadata for one `qwen4exp` S1 concurrent slot.
struct QwenSlotMeta {
    status: SlotStatus,
    last_used: Instant,
    planned_tokens: usize,
    state: Option<SlotState>,
}

/// `tokens` with `held`'s tokens over its text, as far as the two spell the same text: only the split into tokens differs there.
fn same_text<'a>(tokens: &[u32], held: &[u32], bytes: &dyn Fn(u32) -> Option<&'a [u8]>) -> Vec<u32> {
    /// Tokens on either side of a difference: past them the two are taken to have parted.
    const REACH: usize = 32;
    let mut agreed = Vec::with_capacity(tokens.len());
    let (mut at, mut from) = (0, 0);
    while at < held.len() && from < tokens.len() {
        if held[at] == tokens[from] {
            agreed.push(held[at]);
            at += 1;
            from += 1;
            continue;
        }
        let (mut one, mut other) = (at, from);
        let (mut first, mut second) = (Vec::new(), Vec::new());
        let met = loop {
            let of_held = first.len() <= second.len();
            let token = if of_held { held.get(one) } else { tokens.get(other) };
            // (a special token is itself, whatever other tokens spell the same)
            let Some(piece) = token.and_then(|token| bytes(*token)) else { break false };
            if of_held {
                first.extend_from_slice(piece);
                one += 1;
            } else {
                second.extend_from_slice(piece);
                other += 1;
            }
            let shorter = first.len().min(second.len());
            if first[..shorter] != second[..shorter] || one - at > REACH || other - from > REACH {
                break false;
            }
            if first.len() == second.len() && !first.is_empty() {
                break true;
            }
        };
        if !met {
            break;
        }
        agreed.extend_from_slice(&held[at..one]);
        at = one;
        from = other;
    }
    agreed.extend_from_slice(&tokens[from..]);
    agreed
}

/// How many leading tokens two sequences share.
fn shared(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b).take_while(|(x, y)| x == y).count()
}

/// What decoding a system block's state needs of the model that will take it ([`Model::prefix_plan`]).
pub struct PrefixPlan {
    tokens: usize,
    hidden: usize,
    /// The sections its bytes must have, to the byte.
    sections: Vec<(u64, u64)>,
    /// The parts to fill: the K/V's and the indexer's blocks, and the MTP layer's indexer history.
    saved: Positions,
    kept: Option<Positions>,
    /// Each device's recurrent bytes, and the K/V's capacity the parts' places are for.
    recurrent: Vec<u64>,
    capacity: usize,
}

/// A system block's state decoded, ready for [`Model::install_prefix`].
pub struct PrefixImage {
    ids: Vec<u32>,
    final_hidden: Option<Vec<f32>>,
    saved: Positions,
    kept: Option<Positions>,
    /// Where each device's recurrent state is in the bytes that were decoded.
    recurrent: Vec<std::ops::Range<usize>>,
    capacity: usize,
}

impl PrefixPlan {
    /// Decode the state `parsed` (of the bytes `Parsed::start` and `payload` came from) as this plan lays it out: its header must be the layout's
    /// to the byte, its tokens must be tokens of the vocabulary. Takes no part of the model, and a few hundred megabytes of copying: the work of an
    /// import that is done where nothing waits for it.
    pub fn decode(self, parsed: &crate::prefix::Parsed) -> Result<PrefixImage> {
        let refused = |why: &str| Err(format!("Straydog prefix state refused: {why}"));
        crate::prefix::check(&parsed.sections, &self.sections)?;
        let ids = crate::prefix::tokens_of(parsed.payload, self.tokens);
        if ids.iter().any(|token| *token as usize >= VOCABULARY) {
            return refused("a token outside the vocabulary");
        }
        let (hidden_bytes, rest) = parsed.payload[4 * self.tokens..].split_at(4 * self.hidden);
        let final_hidden = (self.hidden > 0).then(|| hidden_bytes.chunks_exact(4).map(|word| f32::from_le_bytes(word.try_into().unwrap())).collect());
        let (mut saved, mut kept) = (self.saved, self.kept);
        let places = Group::fill_prefix(&mut saved, kept.as_mut(), &self.recurrent, rest)?;
        // (the places in the bytes parsed: past the header, the tokens and the hidden state)
        let base = parsed.start + 4 * self.tokens + 4 * self.hidden;
        let recurrent = places.into_iter().map(|place| base + place.start..base + place.end).collect();
        Ok(PrefixImage { ids, final_hidden, saved, kept, recurrent, capacity: self.capacity })
    }
}

/// A system block's state as bytes, with what names it ([`Model::export_prefix`]).
pub struct Prefix {
    /// The tokens it is held at.
    pub tokens: usize,
    /// A digest of those tokens ([`crate::prefix::tokens_digest`]).
    pub digest: String,
    pub bytes: Vec<u8>,
}

pub struct Settings {
    pub context: usize,
    pub state_budget_bytes: u64,
    /// The rows of a prefill batch asked for, kept as asked where the placement allows; [`DERIVED_BATCH`] (0): the batch derived from the GPU
    /// budgets ([`resident_batch`]), which the placement may narrow where it does not pay.
    pub prefill_batch_size: usize,
    pub speculative: usize,
    /// CPU expert threads for partial residency (0: one per physical core).
    pub cpu_threads: u32,
    /// Bytes of the row cache the PLE table is read through (`crate::rows`); 0 reads its rows
    /// through the mapping and the page cache instead; none, as much as the host memory leaves
    /// ([`crate::rows::auto_budget`]).
    pub row_cache_bytes: Option<u64>,
}

/// A small deterministic generator for sampling (xoshiro256**, seeded by SplitMix64).
#[derive(Clone)]
pub struct Rng([u64; 4]);

impl Rng {
    /// The generator for one position of a seeded sequence (a draw that depends on the seed and the position alone: see
    /// [`sampling::accept_keyed`]).
    pub fn keyed(seed: u64, position: u64) -> Rng {
        Rng::new(seed ^ position.wrapping_add(1).wrapping_mul(0xd6e8_feb8_6659_fd93))
    }

    pub fn new(seed: u64) -> Rng {
        let mut state = seed;
        let mut next = || {
            state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^ (z >> 31)
        };
        Rng([next(), next(), next(), next()])
    }

    fn next(&mut self) -> u64 {
        let s = &mut self.0;
        let result = s[1].wrapping_mul(5).rotate_left(7).wrapping_mul(9);
        let t = s[1] << 17;
        s[2] ^= s[0];
        s[3] ^= s[1];
        s[1] ^= s[2];
        s[0] ^= s[3];
        s[2] ^= t;
        s[3] = s[3].rotate_left(45);
        result
    }

    /// Uniform in [0, 1).
    pub fn random(&mut self) -> f64 {
        (self.next() >> 11) as f64 * (1.0 / (1u64 << 53) as f64)
    }

    /// An index drawn with the given (not necessarily normalized) weights.
    pub fn choice(&mut self, weights: &[f64]) -> usize {
        let total: f64 = weights.iter().sum();
        let mut target = self.random() * total;
        for (index, weight) in weights.iter().enumerate() {
            if target < *weight {
                return index;
            }
            target -= weight;
        }
        weights.iter().rposition(|weight| *weight > 0.0).unwrap_or(0)
    }
}

/// Softmax of `logits / temperature` in double precision.
pub fn softmax(logits: &[f32], temperature: f64) -> Vec<f64> {
    let peak = logits.iter().fold(f32::NEG_INFINITY, |peak, value| peak.max(*value)) as f64;
    let weights: Vec<f64> = logits.iter().map(|value| ((*value as f64 - peak) / temperature).exp()).collect();
    let total: f64 = weights.iter().sum();
    weights.into_iter().map(|weight| weight / total).collect()
}

/// The first maximum.
pub fn argmax(logits: &[f32]) -> u32 {
    let mut best = 0;
    for (index, value) in logits.iter().enumerate() {
        if *value > logits[best] {
            best = index;
        }
    }
    best as u32
}

/// Each embedding row (of `shape`'s hidden width) repeated over the four residual streams.
fn tile(embeddings: &[f32], shape: Shape) -> Vec<f32> {
    let mut hidden = Vec::with_capacity(embeddings.len() * crate::shape::STREAMS);
    for row in embeddings.chunks_exact(shape.hidden) {
        for _ in 0..crate::shape::STREAMS {
            hidden.extend_from_slice(row);
        }
    }
    hidden
}

/// A verification pass: the first layer's rows, the PLE embeddings, the final rows, each
/// row's argmax and, when sampling, the rows' logits.
type Verified = (Vec<f32>, Vec<f32>, Vec<f32>, Vec<i32>, Option<Scores>, Option<f64>);

/// Seconds since `clock`, which restarts.
fn lap(clock: &mut Instant) -> f64 {
    let seconds = clock.elapsed().as_secs_f64();
    *clock = Instant::now();
    seconds
}

/// The last of hidden rows of `shape`'s width.
fn last_row(values: &[f32], shape: Shape) -> &[f32] {
    &values[values.len() - shape.hc_width()..]
}

/// The layers a partially resident model's route counts cover (its decoder's and the drafter's one) and the experts of each.
pub fn routed(shape: Shape) -> (usize, usize) {
    (shape.layers + 1, shape.experts)
}

/// What a warm start planned ([`Model::warm_start`]): the expert slots there are, what they held and how many experts had been swapped into them
/// at that moment, and what to ask the OS for.
pub struct WarmStart {
    pub slots: u64,
    pub held: u64,
    pub swapped: u64,
    pub hints: Hints,
}

/// Where the slot fill of a warm start stands ([`Model::warm_fill`]): the swaps still on their way (0: no more wanted), the slots, what they hold,
/// and how many experts have been swapped into them since the start.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WarmFill {
    pub pending: u64,
    pub slots: u64,
    pub held: u64,
    pub swapped: u64,
}

pub struct Model {
    // Field order is drop order: the devices go before the CPU engine they use, and both
    // before the mappings their native plans point into.
    /// A layer-order pass's host rows kept for the next pass, page-locked where they moved beside the compute, and the bytes of their lock
    /// counted in `pinned_other` ([`rows_keep`]). Before `group`: they are let go of before the devices.
    kept_rows: Option<(crate::gpu::HostRows, u64)>,
    group: Group,
    cpu: Option<CpuExperts>,
    /// Pipelined verification (STRAYDOG_PIPELINE=1): the second device's CPU engine, the first device's being `cpu` (each host thread has its own).
    cpu_second: Option<CpuExperts>,
    /// The pipelined verification's settings (STRAYDOG_PIPELINE and the rest, read at the start).
    pipeline: pipeline::PipelineConfig,
    /// What the last pipelined request's gate left for the next one's ([`pipeline::GateMemory`]).
    gate_memory: Option<pipeline::GateMemory>,
    /// The seed of the request under way (the keyed draws of `sampling::accept_keyed`).
    sample_seed: u64,
    /// Whether the request under way holds what the pipeline holds (the expert slots' swaps, the assist level, the head on one GPU): the requests
    /// the pipeline does not take (thinking ones, a constraint) run the ordinary loop as it is.
    pipeline_live: bool,
    /// The page-locked copies of the banks of the layers that a GPU which cannot register host memory read-only holds in place of the mapping
    /// ([`LockMode::Copy`]). The devices' plans and the CPU engine read them, and the model has no `Drop`: this field is declared after `group` and `cpu`
    /// so that they are dropped first (the devices drain their copy thread and destroy their plans, the CPU's workers stop) and nothing reads a copy when
    /// it is freed. Keep it after them.
    copies: Copies,
    pub weights: std::sync::Arc<Weights>,
    pub context: usize,
    pub prefill_batch_size: usize,
    pub state_bytes: u64,
    /// The most drafts a pass offers (a partially resident model offers as many as [`Model::drafts`] has in force).
    pub speculative: usize,
    /// The most drafts a long match's copy verifies (drafts::Policy, by the match's length).
    pub copy_drafts: usize,
    pub resident: bool,
    pub partial: bool,
    /// Layer-ordered long prefill; STRAYDOG_LAYER_PREFILL=0 selects the ordinary batch order.
    layer_prefill: bool,
    // Explicit numerical comparisons retain the developer API's forced path.
    layer_prefill_forced: bool,
    /// A layer-order pass holds its hidden rows in VRAM where they fit (STRAYDOG_LAYER_ROWS_VRAM=0: on the host, moved to the GPU and back
    /// for every layer, as before; [`Model::layer_rows_in_vram`] for a test).
    layer_rows_vram: bool,
    /// A layer-order pass whose rows stay on the host moves them beside the compute where it can (STRAYDOG_LAYER_ROWS_OVERLAP=0: waiting for each
    /// copy; [`Model::layer_rows_overlapped`] for a test).
    layer_rows_overlap: bool,
    /// The widest layer-order batch a pass takes ([`Model::layer_batch_at_most`]; u64::MAX: as wide as fits).
    layer_batch_most: u64,
    /// The prompt's MTP prologue and layer in one call, the rows staying on the device (STRAYDOG_MTP_PROLOGUE_SPAN=0: through the host).
    mtp_prologue_span: bool,
    /// The last pass's read-ahead buffers being freed on threads of their own ([`crate::layer_bank::Prefetch::let_go`]).
    bank_freeing: Vec<std::thread::JoinHandle<()>>,
    /// The read-ahead buffers the last layer-order pass left for the next one (STRAYDOG_LAYER_BANK_KEEP=0: freed behind each pass).
    bank_pool: Vec<crate::storage::Buffer>,
    /// New tokens from which a read scans its DeltaNet layers in chunks ([`CHUNKED_SCAN_READ`], Qwen4's [`QWEN4_CHUNKED_SCAN_READ`];
    /// [`Model::chunked_scan_from`] for a test).
    chunked_scan_from: usize,
    /// New tokens from which a read's HyperConnections run their up projection and finish as one kernel (as `chunked_scan_from`, never with
    /// STRAYDOG_HC=blas; [`Model::hc_fused_from`] for a test).
    hc_fused_from: usize,
    layer_prefill_restore_failure: Option<String>,
    /// A failed GPU state restoration leaves this model unavailable for further generations.
    recovery_failure: Option<String>,
    pub host_kv: bool,
    /// The rows of a long read's batches where the workspaces hold more than `prefill_batch_size` (0: they do not, or the batch was given: see
    /// [`wide_placement`]), and what the widest wanted would have needed when they do not.
    pub wide_batch_size: usize,
    pub wide_note: Option<String>,
    /// What the placement's first choice would have needed, when the VRAM left did not hold it (see `resident_placement`).
    pub placement_note: Option<String>,
    pub history: Vec<u32>,
    final_hidden: Option<Vec<f32>>,
    /// Inside a prompt batch that takes a checkpoint (Model::prefill_batches): its rows after the checkpoint (0: none), and its row before
    /// the checkpoint once the batch has run ([`Model::forward`]).
    capture_back: usize,
    captured_hidden: Option<Vec<f32>>,
    /// The host tier (STRAYDOG_HOST_TIER=1, plan/20261119-qwen-host-tier.md): the lock budget and the layers' bank bytes the plan had, and the
    /// tiers the devices read, kept alive here.
    tier_budget: u64,
    tier_sizes: Vec<u64>,
    /// The most one expert of each layer takes in a tier ([`crate::banks::tier_expert_bytes`]): what a tier is counted at.
    tier_expert: Vec<u64>,
    tiers: Vec<crate::banks::ExpertTier>,
    /// The experts each layer's tier was made of (by layer), for a tier a pass gave back to be made again ([`Model::pass_relock`]).
    tier_chosen: Option<Vec<Vec<usize>>>,
    /// The mapping's pages of the tiers made since the last locking ended, given back from the working set ([`crate::host::leave_working_set`]):
    /// the bytes asked, and the bytes the working set fell by. Said when the locking ends ([`Model::banks_lock_ended`]).
    tier_left: (u64, u64),
    /// Whether a prompt's last checkpoint may be taken inside a batch ([`Model::capture_possible`]; STRAYDOG_CAPTURE=0 says no).
    capture: bool,
    checkpoints: IndexMap<&'static str, Checkpoint>,
    /// Where the running request resumed (the tokens it reused) and the slots of the checkpoints it found there or below, on its own
    /// tokens: what a GPU wait timeout leaves as it was ([`Model::recover_hybrid_wait`]).
    recoverable: (usize, Vec<usize>),
    /// The length of the held sequence from which the reply being written is marked next ([`MARK_EVERY`]); `usize::MAX` for a reply that
    /// is not marked.
    mark_at: usize,
    /// Tests only: false takes no marks ([`Model::set_reply_marks`]).
    reply_marks: bool,
    parked: Option<Parked>,
    /// Host bytes parked positions may take.
    park_budget: u64,
    /// Park a departing sequence whole at once ([`Model::park_whole`]).
    park_whole: bool,
    pub last_metrics: Map<String, Value>,
    /// When set, the SHA-256 of every logits vector the model returns (a determinism check).
    pub logits_digests: Option<Vec<String>>,
    /// When set, every logits vector the model returns (validation tooling).
    pub logits_capture: Option<Vec<Vec<f32>>>,
    /// A logits vector the draw is done with, for the next step's head to fill (no allocation, no fresh pages to fault in).
    logits_spare: Vec<f32>,
    /// When set, a speculative decode verifies a known sequence at given widths, with no drafter (see [`ForcedRows`]).
    pub forced_rows: Option<ForcedRows>,
    /// Inside a pipelined prefill: batches before the last return no rows.
    deferred: bool,
    /// The last long prefill gave the slot pool back empty ([`Group::end_long_prefill_empty`]): the re-pick before the reply fills it ahead.
    slots_refill_ahead: bool,
    /// The registrations a layer-order pass's bank loads read from, held until their copies are known to have landed ([`Model::load_prefill_bank_copy`]).
    bank_held: Vec<crate::banks::RegisteredRead>,
    /// The copy a bank loaded ahead is gathered from on the device's thread, kept until the layer's turn ([`Model::commit_prefill_bank`]).
    bank_copy_ahead: Option<crate::layer_bank::Copy>,
    /// The thread touching the head's host bytes before a layer-order pass's restore uploads them ([`Model::touch_head_behind`]).
    head_touch: Option<std::thread::JoinHandle<()>>,
    /// Rows of the last batch the MTP layer's device kept (0: none, see `mtp_prompt_kept`).
    mtp_kept: u64,
    /// A draft's vocabulary (DRAFT_ROWS) in use; the tokens past DRAFT_ROWS it holds, seeded tokens kept across resets, and those noted but not yet on the device.
    draft_vocabulary: bool,
    draft_extras: HashSet<u32>,
    draft_seed: Vec<u32>,
    draft_pending: Vec<u32>,
    /// Seconds each step of loading took, in order.
    pub load_seconds: Vec<(&'static str, f64)>,
    profile: Option<Profile>,
    /// Running means of a decode pass's seconds by its rows (0: none yet), for [`Model::partial_drawn_cut`] and the request line.
    pass_seconds: [f64; PARTIAL_ROWS],
    passes_with_draft: u32,
    /// The drafts a pass offers now: `speculative` where the whole model is resident, else the width in force of `width`.
    drafts: usize,
    /// A partially resident model with a drafter chooses how many drafts a pass offers by what its passes cost ([`width`]); `speculative` is
    /// the most.
    width: Option<width::Chooser>,
    /// A partially resident model's copies: one draft or the most a pass takes, by what they cost a token (None: `copy_drafts`, as where the
    /// drafts are held).
    copy_width: Option<width::CopyWidth>,
    /// Full-residency DFlash2 online expectation-optimal draft width policy (`T(k) / E(k)`).
    dflash2_policy: crate::dflash2::Policy,
    /// Dedicated whole-batch E2 DFlash2 width policy (`T_E2(V) = a_E2 + b_E2 * V` + per-bucket warmup filter).
    e2_dflash2_policy: crate::dflash2::E2DFlash2Policy,
    /// Lazily cached token embedding row for `dflash2::MASK_TOKEN_ID` (immutable per model).
    dflash2_mask_emb: Option<Vec<f32>>,
    /// Persistent Solo/E2 Qwen4 medium-match (`4..=7`) copy vs DFlash2 `ms/tok` telemetry across requests.
    medium_copy_policy: crate::drafts::Policy,
    /// The drafts were held by [`Model::pin_drafts`] (a test, or STRAYDOG_PIPELINE_DRAFTS): no width an earlier run chose is taken then.
    drafts_held: bool,
    /// Tests only: the seconds a pass is taken to have taken by its rows, in place of the clock ([`Model::script_pass_seconds`]).
    pass_clock: Option<Box<dyn Fn(usize) -> f64 + Send + Sync>>,
    /// The assist level's tuner, where banks are page-locked and the GPU can take some of the CPU's routes ([`crate::assist`]).
    assist: Option<assist::Tuner>,
    /// Tests only: the levels the decode passes of one row are to run at, in place of the tuner's rounds ([`Model::assist_script`]).
    assist_script: Option<AssistScript>,
    /// This request's passes by rows, and this process's memory as it began, for its log line.
    pass_counts: [u64; PARTIAL_ROWS],
    memory_before: Option<(u64, u64, u64)>,
    /// The pages read from the drive for page faults when the request began ([`crate::host::fault_reads`]).
    fault_reads_before: Option<crate::host::FaultReads>,
    /// The same count when the request's prompt had been read: what the reply then faulted in from the drive apart from the prompt.
    fault_reads_prompt_end: Option<crate::host::FaultReads>,
    /// The CPU engine's read-ahead hints (taken, left) when the request began.
    read_aheads_before: (u64, u64),
    /// The CPU engine's phase times when the request began ([`CpuExperts::phase_ns`]).
    cpu_phases_before: [u64; 3],
    /// Positions the K/V holds now (the context, unless it started small: `ensure_kv`).
    kv_capacity: usize,
    /// Maximum VRAM bytes a partially resident model's K/V may hold before migrating to mapped host memory (`u64::MAX`: never migrate).
    kv_vram_limit: u64,
    /// The first request decides where a K/V that started in VRAM stays ([`Model::kv_to_host_if_crowding`]).
    kv_place_pending: bool,
    /// What is page-locked, for the thread that keeps the working set's limit.
    pinned_now: std::sync::Arc<std::sync::atomic::AtomicU64>,
    /// The bytes of the banks page-locked in place now (not the layers held as copies, which are the process's own memory): what the working set's
    /// limit is never under, with that memory ([`crate::host::keep_resident`]).
    in_place_now: std::sync::Arc<std::sync::atomic::AtomicU64>,
    memory_watch: std::sync::Arc<crate::host::WorkingSetWatch>,
    /// Page-locked host bytes besides the K/V.
    pinned_other: u64,
    /// The read-ahead buffers' page-locked bytes ([`Model::lock_bank_buffer`]), kept by their locks as the buffers come and go; with
    /// `pinned_other` in what the K/V's growth and the working set's limit count.
    bank_buffers_locked: Arc<std::sync::atomic::AtomicU64>,
    /// The expert banks a partially resident model reads from host memory.
    banks_bytes: u64,
    /// The layers whose banks are page-locked (resident until the process ends): a warm start asks the OS for no others' pages.
    locked_layers: Vec<usize>,
    /// The plans the GPU's assist had mapped when it was last started ([`Model::start_assist`]): a layer locked since is mapped when the count grows.
    assist_mapped: u64,
    /// The layers the start planned to page-lock behind "ready" and that are not locked yet, in the order they are taken ([`Model::bank_locks`]):
    /// a warm start asks the OS for none of their pages either.
    lock_pending: Vec<usize>,
    /// A bank that did not match the file's tree when it was locked behind "ready": no request is served from here on.
    bank_failure: Option<String>,
    /// How the banks are page-locked ([`LockMode`]): decided once, when the plan is made ([`Model::plan_host_banks`]), from what the GPUs say of registering
    /// host memory read-only, and kept for every later plan, so that a mapping the runtime refused is never offered to it again.
    lock_mode: LockMode,
    /// The layers registered in place and the reads of them under way ([`crate::banks::Registered`]): this model's alone.
    registered: std::sync::Arc<crate::banks::Registered>,
    /// A refusal of the very first layer, with nothing locked, that ends the planning of more ([`Model::more_bank_locks`]); and whether the log said so.
    lock_refusal: Refusal,
    refusal_told: bool,
    /// The start's plan was handed out (or found nothing to lock), and a plan is out that has not ended ([`Model::bank_locks`],
    /// [`Model::more_bank_locks`], [`Model::banks_lock_ended`]): one locking at a time, and more only after the start's.
    locks_planned: bool,
    locking: bool,
    /// Set when locked layers were given back to a request ([`Model::give_back`]): the locking behind "ready" locks no more (its plan holds this too).
    lock_halt: std::sync::Arc<std::sync::atomic::AtomicBool>,
    /// The bytes of host K/V that the context's first 64K tokens still have to grow into (see [`Model::refresh_kv_ahead`]): the locking behind "ready" leaves them.
    kv_ahead: std::sync::Arc<std::sync::atomic::AtomicU64>,
    /// What the engine has given back to requests since it started, in order.
    pub gave_back: Vec<GaveBack>,
    /// The layers layer-order passes gave back for their commit ([`Model::make_pass_room`]) and not locked again yet, and the commit the last
    /// pass found with all of them locked: [`Model::more_bank_locks`] locks them again behind the request within it.
    pass_given: Vec<usize>,
    pass_floor: u64,
    /// The most bank bytes page-locked at once on Windows, for the GPUs' view of host memory ([`crate::banks::visible_lock_cap`]), as the start
    /// planned it; u64::MAX elsewhere. Every later lock keeps within it.
    visible_cap: u64,
    /// Optional opt-in routed expert pruning mask (`--expert-keep` / `STRAYDOG_EXPERT_KEEP`, Qwen3.8-Flash-Next).
    expert_keep: Option<ranking_qwen38::ExpertKeep>,
    /// True when resident MoE banks and routers were physically compacted to `expert_keep.keep()` experts.
    expert_keep_compact: bool,
    /// Counts the layer-order passes and the read backs of the banks begun: a read back ([`Model::read_back_banks`]) stops when either begins.
    read_back_generation: std::sync::Arc<std::sync::atomic::AtomicU64>,
    /// The group's counters when the request began (a request's partial residency counts).
    hybrid_counts: Value,
    /// Whether the group's verifications interleave their rows (Group::set_interleave), as the requests' times chose it.
    interleave: InterleaveChoice,
    /// The PLE table's row counts when the request began, and the seconds it has waited for rows since.
    ple_counts: (u64, u64, u64),
    ple_wait: f64,
    /// A text batch's rows decoded ahead on threads of their own ([`Model::prepare_rows`]): the next batch's, during this one; and the
    /// next batch (the last two tokens before it, its tokens), whose decode starts once this batch's own rows are on the devices.
    prepared: Option<PreparedRows>,
    prepare_next: Option<(Vec<u32>, Vec<u32>)>,
    /// The request's images, by their first positions: their rows and what they do to the rope positions.
    images: Vec<ImageSpan>,
    /// What the devices hold for a sequence with images: the delta of its decode and verification rows (`sd_rope_delta`) and
    /// whether a table of rope positions is up (`sd_rope_rows`). A sequence without any costs a test of these two.
    rope_delta: u32,
    rope_table: bool,
    /// Inside a prompt batch that is read as passes: whether its first pass found the slots without the prompt's experts (None outside one).
    prompt_cold: Option<bool>,
    /// Set only while the warm-up behind "ready" runs its passes ([`Model::set_warm_stop`]): the flag a request's arrival sets.
    warm_stop: Option<&'static std::sync::atomic::AtomicBool>,
    /// Total S1 concurrent slots (`1` for `Single`, `>= 2` for `IndependentFull`).
    total_slots: usize,
    /// Number of independent full-context VRAM slots (`1` = E1 host-parked; `>= 2` = E2 VRAM-resident).
    vram_slots: usize,
    /// Active S1 slot layout.
    slot_layout: SlotLayout,
    /// Currently active S1 slot whose sequence state resides live on the GPUs.
    active_slot: usize,
    /// Most recently completed `Kept` slot (protected against LRU eviction when another `Kept` slot exists).
    last_kept_slot: Option<usize>,
    /// Per-S1-slot metadata and parked state (`slots[active_slot].state` is always `None`).
    slots: Vec<QwenSlotMeta>,
    /// Non-active VRAM slot sequence metadata (authoritative for `slot != active_slot` when `vram_slots >= 2`).
    slot_meta: Vec<VramSlotMeta>,
    /// Wall-clock seconds of the most recent S1 slot switch (for adaptive quantum sizing, P1-6).
    last_switch_seconds: f64,
    /// Optional merged output-head (`output.weight`) LoRA factors attached to head-evaluating GPU(s).
    head_lora: Option<crate::head_lora::HeadLora>,
    /// Shared 256-token Paged KV pool allocator (`Some` iff `slot_layout == SlotLayout::SharedPaged`).
    paged_kv: Option<crate::paged_kv::PagedKvAllocator>,
}

/// A measurement of what a verification pass costs by its rows (examples/prefill --force-rows): the rows are the sequence's next
/// tokens, the widths taken in turn, with the drafter out of the pass. Given the greedy tokens of the prompt, every draft is
/// accepted: no replay, and the sequence's kept rows hashed show that a width changes no bit of them.
#[derive(Default)]
pub struct ForcedRows {
    /// The reply as a greedy decode gave it.
    pub tokens: Vec<u32>,
    /// A pass's rows, taken in turn.
    pub widths: Vec<usize>,
    /// (rows, milliseconds) of every pass.
    pub passes: Vec<(usize, f64)>,
    /// The kept rows of the final hidden states, and with `read_logits` their logits, in order.
    pub digest: sha2::Sha256,
    pub logits_digest: sha2::Sha256,
    pub read_logits: bool,
    /// With `keep_logits` (and `read_logits`): the kept rows' logits themselves, a row after another, for a comparison with
    /// what another path gives after the same tokens.
    pub keep_logits: bool,
    pub kept_logits: Vec<f32>,
    /// The tokens are fed whatever the model would choose (every draft kept, the token after them the next of `tokens`): for the
    /// logits of the decode path after a given text, where the model's own choice differs from run to run (a partially resident
    /// model) or is another text's.
    pub teacher: bool,
    /// Passes with a draft that was not accepted (without `reject`, not zero means the rows are not the one-token arithmetic's).
    pub rejected: usize,
    /// Every this many passes (0: none), a draft made wrong, its place going round: what follows must not see the rows taken back.
    pub reject: usize,
}

/// Compute the maximum total rows in one E2 batched verification/DFlash2 pass for `(shape, prefill_batch_size, partial, parts)`.
///
/// Under TP=2 (`parts == true`), every bucket `b` in `{64, 48, 32, 24, 16, 8}` must also satisfy
/// `moe_tokens_experts`'s `together` workspace condition (`scores + room*(K+1)*2*F <= moe_workspace_floats`)
/// so E2 never silently disables `together` / `down_q8` relative to solo `<= 8`-row decode (preserving 0-ULP parity).
pub(crate) fn e2_verify_rows_for(shape: Shape, prefill_batch_size: usize, partial: bool, parts: bool) -> usize {
    if partial {
        return VERIFY_ROWS;
    }
    let cap = prefill_batch_size.min(shape.verify_max_rows());
    let ws_floats = crate::gpu::moe_workspace_floats(prefill_batch_size as u64, parts);
    let k = shape.routes as u64;
    let f = shape.expert_width as u64;
    let h = shape.hidden as u64;
    for &bucket in &[64usize, 48, 32, 24, 16, 8] {
        if bucket > cap {
            continue;
        }
        if parts && bucket > VERIFY_ROWS {
            let room: u64 = if bucket <= 16 { 16 } else if bucket <= 32 { 32 } else { 64 };
            let pad: u64 = if room > 16 { 2048 } else { 512 };
            let together_needed = room * (k + 1) * (5 * f + h) + pad;
            if together_needed > ws_floats {
                continue;
            }
        }
        return bucket;
    }
    VERIFY_ROWS
}

/// Pure eligibility predicate for E2 Continuous Slot Batching (`Model::supports_e2_batch`).
/// Requires `prefill_batch_size >= VERIFY_ROWS` (8) so both `qwen_verify_extent` and the minimum
/// 8-row padded E2 bucket fit the decoder/MoE workspaces; smaller `--batch-size` falls back cleanly to E1.
pub(crate) fn e2_batch_supported_for(
    partial: bool,
    host_kv: bool,
    backends_len: usize,
    parts: bool,
    kv_capacity: usize,
    context: usize,
    vram_slots: usize,
    prefill_batch_size: usize,
) -> bool {
    !partial
        && !host_kv
        && (backends_len == 1 || parts)
        && kv_capacity == context
        && vram_slots >= 2
        && prefill_batch_size >= VERIFY_ROWS
}

impl Model {
    /// The model's sizes.
    pub fn shape(&self) -> Shape {
        self.weights.shape
    }

    /// Maximum total rows in one E2 batched verification/DFlash2 pass: up to `shape.verify_max_rows()`
    /// (64) for full-resident Qwen4 / Qwen3.8, clamped to the largest E2 fixed-grid bucket
    /// `{8, 16, 24, 32, 48, 64}` that fits both `self.prefill_batch_size` and (under TP=2 `parts`)
    /// the MoE `together` workspace requirement (`scores + room*(K+1)*2*F <= moe_workspace_floats`)
    /// so E2 never silently disables `down_q8` / `together` relative to solo decode.
    pub(super) fn e2_verify_rows(&self) -> usize {
        e2_verify_rows_for(self.weights.shape, self.prefill_batch_size, self.partial, self.group.parts())
    }

    pub fn vram_slots(&self) -> usize {
        self.vram_slots
    }

    /// Whether E2 Continuous Slot Batching is active on this model (Design §2.2).
    pub fn supports_e2_batch(&self) -> bool {
        e2_batch_supported_for(
            self.partial,
            self.host_kv,
            self.group.backends.len(),
            self.group.parts(),
            self.kv_capacity,
            self.context,
            self.vram_slots,
            self.prefill_batch_size,
        ) && crate::arch::common::e2_batch_enabled()
    }

    /// Hidden rows (HyperConnection's width of values each) in `values`.
    fn row_count(&self, values: &[f32]) -> usize {
        values.len() / self.weights.shape.hc_width()
    }

    /// The first device's backend, for work beside the model's between requests (Qwen3.8's vision encoder).
    pub fn first_device(&mut self) -> Option<&mut crate::gpu::Backend> {
        self.group.backends.first_mut()
    }

    /// Lightweight synchronous health probe across every GPU backend in this model's group.
    pub fn check_device_health(&mut self) -> Result<()> {
        self.group.backends.iter_mut().try_for_each(crate::gpu::Backend::check_health)
    }

    /// Place the model on the group's GPUs, then read and authenticate the weights into the
    /// placement (see `crate::load`); `progress` follows the reading.
    pub fn new(weights: Weights, group: Group, settings: &Settings, progress: Progress) -> Result<Model> {
        Self::new_with_parallel(weights, group, settings, ParallelMode::Single, progress)
    }

    /// [`Model::new`] with explicit concurrent S1 slot planning (`--parallel <1|N|auto>`).
    pub fn new_with_parallel(
        weights: Weights,
        group: Group,
        settings: &Settings,
        parallel: ParallelMode,
        progress: Progress,
    ) -> Result<Model> {
        Self::new_with_parallel_and_lora(weights, group, settings, parallel, None, progress)
    }

    /// [`Model::new_with_parallel`] with an optional merged output-head (`output.weight`) LoRA.
    pub fn new_with_parallel_and_lora(
        weights: Weights,
        group: Group,
        settings: &Settings,
        parallel: ParallelMode,
        head_lora: Option<crate::head_lora::HeadLora>,
        progress: Progress,
    ) -> Result<Model> {
        Self::new_with_parallel_lora_and_vision(weights, group, settings, parallel, head_lora, false, progress)
    }

    /// [`Model::new_with_parallel_and_lora`] with explicit `vision_enabled` (`mmproj` active) so
    /// `SharedPaged` sizing reserves Vision VRAM iff a vision projector is actually loaded.
    pub fn new_with_parallel_lora_and_vision(
        mut weights: Weights,
        mut group: Group,
        settings: &Settings,
        parallel: ParallelMode,
        head_lora: Option<crate::head_lora::HeadLora>,
        vision_enabled: bool,
        progress: Progress,
    ) -> Result<Model> {
        let mut clock = Instant::now();
        let context = settings.context;
        if !(1..=weights.shape.context).contains(&context) {
            return Err("Straydog context must be within the native model limit".into());
        }
        if settings.prefill_batch_size != DERIVED_BATCH && !(1..=4096).contains(&settings.prefill_batch_size) {
            return Err("Straydog prefill batch must be between 1 and 4096".into());
        }
        if settings.speculative > MAX_DRAFTS {
            return Err(format!("Straydog speculative drafts must be between 0 and {MAX_DRAFTS}"));
        }
        if group.shape() != weights.shape {
            return Err(format!("Straydog GPUs were made for {}, not the {} weights", group.shape().model, weights.shape.model));
        }
        let requested_expert_keep = parse_expert_keep_env(weights.shape)?;
        validate_geometry(&weights)?;
        let compact_requested = requested_expert_keep.as_ref().is_some_and(|k| k.is_hard() && resident_compact_enabled());
        if let Some(ref keep) = requested_expert_keep {
            prepare_expert_keep_routers(&mut weights, keep, compact_requested)?;
        }
        let hard_keep_count = compact_requested.then(|| requested_expert_keep.as_ref().unwrap().keep());
        crate::host::commit_note("start");
        let (layer_bytes, tail) = weights.placement_bytes_for(group.expert_parallel()?, hard_keep_count);
        group.balance_layers(&layer_bytes, tail)?;
        let drafting = settings.speculative > 0 && weights.drafter;
        let keep_drafter = settings.speculative > 0 && weights.has_drafter();
        let derived = settings.prefill_batch_size == DERIVED_BATCH;
        let asked = if derived { derived_batch(weights.shape, group.backends.len(), group.memory()?.1) } else { settings.prefill_batch_size };
        if asked > group.logical_capacity() {
            return Err("Straydog prefill exceeds this GPU workspace capacity".into());
        }
        let context64 = context as u64;
        let mut state_bytes = context_state_bytes(context64, drafting, weights.shape);
        let attention_capable = group.batch_capacity() == 256;
        let budget = group.memory()?.1;
        let kv_vram_limit = kv_vram_limit_bytes(budget)?;
        let kv_bytes = attention_layers(drafting, weights.shape) * context64 * KV_POSITION_BYTES;
        let fits = attention_capable && kv_fits_budget(context64, drafting, crate::gpu::KvFormat::selected(), budget, weights.shape);
        let host_capable = attention_capable && group.host_state_supported()?;
        let recurrent_bytes = (weights.shape.delta_layers() * weights.shape.delta_value_heads * crate::shape::DELTA_HEAD * crate::shape::DELTA_HEAD * 4) as u64;
        // K/V beyond a quarter of the VRAM budget stays in mapped host memory, which the
        // GPU kernels read over the bus.
        let (mut host, mut batch) = (attention_capable && !fits && host_capable, asked);
        let mut placement_note = None;
        let mut resident = false;
        let (mut wide, mut wide_note) = (0, None);
        if host_capable && state_bytes - recurrent_bytes <= settings.state_budget_bytes {
            // The layers in parts on two GPUs that hold them so (Group::enable_parts), else split by layers.
            let mut placed = (None, None);
            if group.enable_parts()? {
                placed = resident_placement(&weights, &group, context64, asked, drafting, keep_drafter, fits, hard_keep_count, head_lora.as_ref())?;
                if placed.0.is_none() {
                    group.disable_parts()?;
                }
            }
            if placed.0.is_none() {
                // (none fitting either way, the note stays the parts' when they were tried: the placement a little more VRAM gives)
                let split = working_split(&weights, &mut group, context64, asked, drafting, keep_drafter, fits, hard_keep_count, head_lora.as_ref())?;
                placed = (split.0, if split.0.is_some() { split.1 } else { placed.1.or(split.1) });
            }
            placement_note = placed.1;
            if let Some((keep, resident_host, resident_batch)) = placed.0 {
                (host, batch) = (resident_host, resident_batch);
                resident = true;
                // The workspaces of a long read's wider batches, where the layers are in parts and what the placement left holds them.
                // (the rows named by STRAYDOG_PREFILL_WIDE are tried whatever batch was given: a measurement of what a width is worth)
                let named = std::env::var("STRAYDOG_PREFILL_WIDE").is_ok_and(|rows| rows != "off" && rows != "0");
                // (and Qwen4 alone on one RDNA4 GPU, its layers whole)
                let alone = cfg!(feature = "hip") && weights.shape.model == crate::bundle::QWEN4 && group.backends.len() == 1;
                if (derived || named) && (group.parts() || alone) {
                    (wide, wide_note) = wide_placement(&weights, &group, context64, batch, keep, drafting, host, hard_keep_count, head_lora.as_ref())?;
                }
                // Every routed expert and the whole shared expert on both GPUs where the VRAM the placement leaves holds them beside its
                // state and its widest batch (Group::set_experts_both): a prompt batch's experts of each device's own rows without the
                // exchanges of the parts' sums (Qwen4 on two R9700: a fresh 8K read 0.70 -> 0.62 s, 32K 3.00 -> 2.69-2.81 s, 14.4 -> 24.8
                // GiB a device). STRAYDOG_EXPERTS_BOTH=0 keeps the halves (README, Numerics: the sums' order is another).
                // Design §2.3 & Track 1: Under `ParallelMode::Auto`, `experts_both` and `wide` ALWAYS take priority (zero N=1 degradation);
                // under explicit `ParallelMode::Fixed(n >= 2)` with VRAM K/V, reserve extra `SharedPaged` per-seat fixed state + headroom
                // when `paged_candidate`, or `(n - 1)` extra full-context continuous VRAM slots otherwise.
                if group.parts() && weights.shape.model == crate::bundle::QWEN4
                    && std::env::var("STRAYDOG_EXPERTS_BOTH").map_or(true, |value| value != "0") {
                    let paged_candidate_pre = is_paged_candidate(
                        resident,
                        host,
                        false,
                        weights.drafter,
                        group.backends.len(),
                        group.parts(),
                        parallel,
                        group.batch_capacity(),
                    );
                    group.set_experts_both(true);
                    let mut planned = group.planned_state_bytes(context64, batch.max(wide) as u64, drafting, host)?;
                    if let ParallelMode::Fixed(req) = parallel {
                        for (gpu_idx, (p, backend)) in planned.iter_mut().zip(&group.backends).enumerate() {
                            let (used_cur, budget_cur) = backend.memory_effective().unwrap_or((0, 0));
                            let logical_free = budget_cur.saturating_sub(used_cur);
                            let (eff_free, gpu_budget, phys) = backend
                                .effective_free_vram()
                                .unwrap_or((logical_free, budget_cur, false));
                            let physical_deficit = logical_free.saturating_sub(eff_free);
                            let reserve = experts_both_fixed_parallel_reserve(
                                paged_candidate_pre,
                                req,
                                host,
                                weights.shape,
                                context64,
                                group.parts(),
                                crate::gpu::KvFormat::selected(),
                                drafting && keep,
                                keep && weights.dflash2,
                                gpu_budget,
                                vision_enabled && gpu_idx == 0,
                                phys,
                                physical_deficit,
                            );
                            *p = p.saturating_add(reserve);
                        }
                    }
                    if group.pin_lack_model_for(&planned_resident_requirements(&weights, keep, hard_keep_count, head_lora.as_ref()), Some(&planned), hard_keep_count.map(|k| k as u64))? != 0 {
                        group.set_experts_both(false);
                    }
                }
            }
        }
        // STRAYDOG_SPLIT=N: the second device's first layer, in place of the balance of weight bytes (two GPUs, a model that is not fully
        // resident; nothing is placed yet). A pass's time on a device is not its dense bytes: this moves the boundary to balance by time.
        if !resident && group.split().is_some() {
            if let Some(split) = std::env::var("STRAYDOG_SPLIT").ok().and_then(|value| value.parse::<usize>().ok()) {
                group.set_split(split)?;
            } else if cfg!(feature = "cuda") {
                // A layer's routed experts live in its own device's slots here (no expert halves), so the balance counts them: by dense
                // bytes alone the first device had 34 layers with slots for half their experts while the second's slots stood empty.
                let (layer_bytes, tail) = weights.placement_bytes(false);
                group.balance_layers(&layer_bytes, tail)?;
            }
            eprintln!("Straydog layer split: device 0 has layers 0..{0}, device 1 {0}..{1}", group.split().unwrap_or(0), weights.shape.layers);
        }
        // (on 48 GiB of budgets and more, where the derived batch is the widest, a partial placement keeps what it had at 2048: its room goes to
        // its expert slots. A batch given is taken as it is, and a smaller budget's derived one is not wider than that.)
        if derived && !resident && group.memory()?.1 >= WIDE_BATCH_BUDGET {
            batch = batch.min(NARROW_BATCH);
        } else if derived && !resident && partial_pair(cfg!(feature = "cuda"), group.backends.len(), group.memory()?.1) {
            batch = PARTIAL_PAIR_BATCH.min(group.logical_capacity());
        }
        if !resident && batch >= PRESTAGE_BATCH && partial_pair(cfg!(feature = "cuda"), group.backends.len(), group.memory()?.1) {
            group.set_prestage(prestage_slots());
        }
        let start = starting_kv(context);
        let mut spill_kv = false;
        // A partially resident model whose full-context K/V exceeds the VRAM share can still start with `start` positions
        // in VRAM and migrate to mapped host memory only if a sequence grows past `kv_vram_limit`.
        if !resident && host && attention_capable && host_capable && !group.parts() && context > start && start >= batch.max(wide)
            && kv_vram_limit.is_some_and(|limit| kv_fits_limit(start as u64, drafting, crate::gpu::KvFormat::selected(), limit, weights.shape)) {
            host = false;
            spill_kv = true;
        }
        if !resident && !host && host_capable {
            let kinds = (0..weights.shape.layers).map(|layer| weights.expert_kinds(layer)).collect::<Result<Vec<_>>>()?;
            let mut requirements = partial_requirements(weights.dense_requirements(), &kinds, group.prestage_slots(), weights.shape);
            if let Some(lora) = head_lora.as_ref() {
                requirements.extend(lora.vram_requirements());
            }
            let requirements = if drafting || (settings.speculative > 0 && weights.dflash2) {
                let mut drafter_reqs = weights.drafter_requirements();
                if weights.dflash2 {
                    drafter_reqs.push(("@dflash2:state".into(), dflash2::DFLASH2_STATE_OVERHEAD));
                }
                partial_drafter_requirements(requirements, drafter_reqs)
            } else {
                requirements
            };
            let planned_context = if spill_kv { start as u64 } else { context64 };
            let planned = group.planned_state_bytes(planned_context, batch as u64, drafting, false)?;
            // Before any state is allocated: keep the host path if VRAM K/V crowds out dense weights
            // or a requested drafter. Its indexers start small before the partial placement's gates.
            if !group.can_pin_model(&requirements, Some(&planned))? {
                host = true;
                spill_kv = false;
            }
        }
        let gpu_attention = fits || host || spill_kv;
        if !gpu_attention {
            return Err("the GPU budget cannot hold the attention state; raise --vram".into());
        }
        if !host && !spill_kv {
            state_bytes -= kv_bytes;
        }
        state_bytes -= recurrent_bytes;
        if state_bytes > settings.state_budget_bytes {
            return Err(format!("Straydog context state needs {state_bytes} bytes, over its RAM budget"));
        }
        let (total_slots, slot_layout, parallel_warn) = plan_qwen_parallel(
            parallel,
            crate::host::available_bytes(),
            settings.state_budget_bytes,
            recurrent_bytes,
        );
        if let Some(warn) = parallel_warn {
            eprintln!("WARN Straydog qwen4exp parallel: {warn}");
        }
        if total_slots > 1 {
            eprintln!(
                "Straydog qwen4exp S1 slots: {} ({}, mode {:?})",
                total_slots,
                slot_layout.as_str(),
                parallel
            );
        }
        let paged_candidate = is_paged_candidate(
            resident,
            host,
            spill_kv,
            weights.drafter,
            group.backends.len(),
            group.parts(),
            parallel,
            group.batch_capacity(),
        );
        let max_paged_seats = match parallel {
            ParallelMode::Auto => crate::paged_kv::QWEN_PAGED_AUTO_MAX_PARALLEL,
            ParallelMode::Fixed(n) => n.clamp(1, crate::paged_kv::QWEN_PAGED_MAX_SEATS),
            ParallelMode::Single => 1,
        };
        let reserve_context = if spill_kv { start as u64 } else { context64 };
        group.reserve_model_state_ex(reserve_context, batch.max(wide) as u64, drafting, host, paged_candidate)?;
        let checkpoint_slots_count = CONCURRENT_SLOT_BASE
            + if paged_candidate {
                max_paged_seats.max(total_slots)
            } else if total_slots > 1 {
                total_slots
            } else {
                0
            };
        let checkpoint_bytes = group.reserve_checkpoints(checkpoint_slots_count)?;
        let now = Instant::now();
        let slots: Vec<QwenSlotMeta> = (0..total_slots)
            .map(|_| QwenSlotMeta {
                status: SlotStatus::Free,
                last_used: now,
                planned_tokens: 0,
                state: None,
            })
            .collect();
        let mut load_seconds = vec![("state", lap(&mut clock))];
        crate::host::commit_note("states and checkpoints");
        let devices = group.backends.len();
        let group_parts = group.parts();
        // (HIP builds only: a CUDA build would take the chunked scan too, there unmeasured on short reads)
        let qwen4_rdna = cfg!(feature = "hip") && weights.shape.model == crate::bundle::QWEN4;
        let chunked_scan_from = if qwen4_rdna { QWEN4_CHUNKED_SCAN_READ } else { CHUNKED_SCAN_READ };
        let mut model = Model {
            group,
            cpu: None,
            cpu_second: None,
            pipeline: pipeline::PipelineConfig::from_env().for_devices(devices),
            gate_memory: None,
            sample_seed: 0,
            pipeline_live: true,
            copies: Copies::default(),
            weights: std::sync::Arc::new(weights),
            context,
            prefill_batch_size: batch,
            state_bytes,
            speculative: 0,
            copy_drafts: 0,
            resident: false,
            partial: false,
            layer_prefill: !std::env::var("STRAYDOG_LAYER_PREFILL").is_ok_and(|v| v == "0"),
            // (STRAYDOG_LAYER_PREFILL=force: every eligible prompt takes the layer order whatever the memory, to measure it where the
            // choice would not make it, e.g. a machine whose RAM holds the banks)
            layer_prefill_forced: std::env::var("STRAYDOG_LAYER_PREFILL").is_ok_and(|v| v == "force"),
            layer_rows_vram: true,
            layer_rows_overlap: true,
            layer_batch_most: u64::MAX,
            mtp_prologue_span: true,
            bank_freeing: Vec::new(),
            bank_pool: Vec::new(),
            kept_rows: None,
            chunked_scan_from,
            hc_fused_from: chunked_scan_from,
            layer_prefill_restore_failure: None,
            recovery_failure: None,
            host_kv: host,
            wide_batch_size: wide,
            wide_note,
            placement_note,
            history: Vec::new(),
            final_hidden: None,
            capture_back: 0,
            captured_hidden: None,
            tier_budget: 0,
            tier_sizes: Vec::new(),
            tier_expert: Vec::new(),
            tiers: Vec::new(),
            tier_chosen: None,
            tier_left: (0, 0),
            capture: true,
            checkpoints: IndexMap::new(),
            recoverable: (0, Vec::new()),
            mark_at: usize::MAX,
            reply_marks: true,
            parked: None,
            park_budget: crate::host::host_memory_bytes() / 8,
            park_whole: false,
            last_metrics: Map::new(),
            logits_digests: None,
            logits_capture: None,
            logits_spare: Vec::new(),
            forced_rows: None,
            deferred: false,
            slots_refill_ahead: false,
            bank_held: Vec::new(),
            bank_copy_ahead: None,
            head_touch: None,
            mtp_kept: 0,
            draft_vocabulary: false,
            draft_extras: HashSet::new(),
            draft_seed: Vec::new(),
            draft_pending: Vec::new(),
            load_seconds: Vec::new(),
            profile: std::env::var_os("DS41_PROFILE").map(|_| Profile::new(true)),
            pass_seconds: [0.0; PARTIAL_ROWS],
            passes_with_draft: 0,
            expert_keep: requested_expert_keep,
            expert_keep_compact: false,
            drafts: 0,
            width: None,
            copy_width: None,
            dflash2_policy: crate::dflash2::Policy::new(),
            e2_dflash2_policy: crate::dflash2::E2DFlash2Policy::new(),
            dflash2_mask_emb: None,
            medium_copy_policy: crate::drafts::Policy::new(QWEN_VERIFY_MAX),
            drafts_held: false,
            pass_clock: None,
            assist: None,
            assist_script: None,
            pass_counts: [0; PARTIAL_ROWS],
            memory_before: None,
            fault_reads_before: None,
            fault_reads_prompt_end: None,
            read_aheads_before: (0, 0),
            cpu_phases_before: [0; 3],
            kv_capacity: if spill_kv { start } else { context },
            kv_place_pending: spill_kv,
            kv_vram_limit: if !resident && host_capable && !group_parts { kv_vram_limit.unwrap_or(u64::MAX) } else { u64::MAX },
            pinned_now: Default::default(),
            in_place_now: Default::default(),
            memory_watch: Default::default(),
            pinned_other: checkpoint_bytes,
            bank_buffers_locked: Arc::new(std::sync::atomic::AtomicU64::new(0)),
            banks_bytes: 0,
            locked_layers: Vec::new(),
            assist_mapped: 0,
            lock_pending: Vec::new(),
            bank_failure: None,
            lock_mode: LockMode::Register,
            registered: Default::default(),
            lock_refusal: Refusal::default(),
            refusal_told: false,
            locks_planned: false,
            locking: false,
            lock_halt: Default::default(),
            kv_ahead: Default::default(),
            gave_back: Vec::new(),
            pass_given: Vec::new(),
            pass_floor: 0,
            visible_cap: u64::MAX,
            read_back_generation: Default::default(),
            hybrid_counts: Value::Null,
            interleave: InterleaveChoice::default(),
            ple_counts: (0, 0, 0),
            ple_wait: 0.0,
            prepared: None,
            prepare_next: None,
            images: Vec::new(),
            rope_delta: 0,
            rope_table: false,
            prompt_cold: None,
            warm_stop: None,
            total_slots,
            vram_slots: 1,
            slot_layout,
            active_slot: 0,
            last_kept_slot: None,
            slots,
            slot_meta: Vec::new(),
            last_switch_seconds: 0.0,
            head_lora,
            paged_kv: None,
        };
        // Placement allocates every weight before any is read; reading then fills them.
        model.group.defer_uploads();
        model.resident = model.prepare_resident_moe()?;
        // Pre-verified compact router buffers were already uploaded via `Data::Inline` (or are unused on hybrid fallback).
        model.weights_mut().clear_compact_routers();
        if !model.resident {
            let start = starting_kv(context);
            let growing = model.group.batch_capacity() == 256 && !model.group.parts() && context > start;
            // (before the expert placement, whose gates read what the indexers hold: at the whole context, a third of the slots)
            if growing && host {
                model.kv_capacity = start;
                model.group.start_kv(start as u64)?;
            }
            model.partial = model.group.batch_capacity() == 256 && model.prepare_hybrid_moe(settings.cpu_threads)?;
            // A K/V in VRAM starts small after the placement's gates, which counted it at the whole context: the placement is one that the K/V can
            // grow to fill (the slots, made below, give the VRAM back for it as it grows), and the slots start with what a short conversation leaves them.
            if growing && !host && model.partial && model.kv_capacity != start {
                model.kv_capacity = start;
                model.group.start_kv(start as u64)?;
            }
        }
        if !model.resident && !model.partial {
            return Err("the GPU budget cannot hold the model's dense weights; raise --vram".into());
        }
        if model.partial && model.profile.is_none() {
            // (the request line's "other" is broken down into the decode step's phases: crate::model::decode_part)
            model.profile = Some(Profile::new(false));
        }
        crate::host::commit_note("experts placed");
        model.prepare_decoder(context64, false)?;
        crate::host::commit_note("decoder placed");
        if model.partial {
            // Size the expert pool beside the PLE and head mixers otherwise uploaded by the
            // first request. These operands join the verified load before slots are sized.
            model.with_operands(Model::ple_operands, Group::pin)?;
            model.with_operands(Model::head_operands, Group::pin)?;
        }
        // SAFETY of the borrow: the operand points into the weights, which outlive the group.
        let head: Operand<'static> = unsafe { std::mem::transmute(model.projection("output.weight")?) };
        let (head_key, head_kind) = (head.key.clone(), head.kind);
        model.group.pin_head(&head)?;
        if let Some(lora) = model.head_lora.as_ref() {
            model.group.attach_head_lora(lora, head.rows)?;
        }
        if model.group.parts() {
            // (the head's mixer on every GPU, each half of a verification's head mixing the rows its GPU holds: placed now, not by the
            // first pass)
            model.with_operands(|model| Ok(model.head_operands()?[..3].to_vec()), Group::pin_everywhere)?;
        }
        if model.weights.drafter && model.group.mtp_parts() {
            // (the drafter head's mixer on every GPU, each half of the head mixing the rows its GPU holds: placed now, not by the
            // first draft, whose host would quantize it while the request waits)
            model.with_operands(|model| Ok(model.mtp_head_operands()?[..3].to_vec()), Group::pin_everywhere)?;
        }
        let dflash2_requested = settings.speculative > 0 && model.weights.dflash2;
        if dflash2_requested {
            model.pin_dflash2()?;
        }
        let keep = model.first_use_tensors()?;
        load_seconds.push(("read and place", lap(&mut clock)));
        crate::host::commit_note("placed");
        let pending = model.group.take_pending();
        // (the load changes the weights and the group at once: disjoint fields, so not through `weights_mut`)
        let loading = std::sync::Arc::get_mut(&mut model.weights).expect("the weights are held by the model alone while it loads");
        crate::load::load(loading, &mut model.group, pending, &keep, progress)?;
        load_seconds.push(("read", lap(&mut clock)));
        model.group.experts_finalize()?;
        model.group.repack_head_q8_soa(&head_key, head_kind)?;
        load_seconds.push(("expert layout", lap(&mut clock)));
        crate::host::commit_note("read");
        // Apply opt-in Qwen3.8 routed expert pruning (`--expert-keep` / `STRAYDOG_EXPERT_KEEP`).
        // Routers were already verified against `verify_qwen38_routers` before placement/VRAM allocation.
        if let Some(keep) = model.expert_keep.clone() {
            let compacted = model.resident && keep.is_hard() && resident_compact_enabled();
            if compacted {
                model.expert_keep_compact = true;
            } else {
                for layer in 0..ranking_qwen38::LAYERS {
                    let prefix = format!("blk.{layer}.");
                    let bias = keep.router_bias(layer)?;
                    model.group.set_moe_router_bias(&prefix, &bias)?;
                    if keep.is_hard() {
                        let mask: Vec<u8> = (0..ranking_qwen38::EXPERTS).map(|e| u8::from(keep.allows(layer, e))).collect();
                        model.group.set_moe_active_mask(&prefix, &mask)?;
                    }
                }
            }
            eprintln!(
                "Straydog expert-keep: Qwen3.8-Flash-Next keeping {}/{} experts per layer (table {}, mode {})",
                keep.keep(),
                ranking_qwen38::EXPERTS,
                keep.table_id(),
                if compacted {
                    "hard compact".into()
                } else {
                    match keep.penalty() {
                        Some(delta) => format!("soft -{delta}"),
                        None => "hard -1e30".into(),
                    }
                },
            );
        }
        // Host K/V page-locked on a thread of its own meanwhile (see `Backend::prefetch_host_states`).
        model.group.finish_model_state()?;
        load_seconds.push(("host_state", lap(&mut clock)));
        crate::host::commit_note("host K/V");
        if !paged_candidate {
            model.prepare_decoder(model.kv_capacity as u64, true)?;
        }
        if model.partial && model.pipeline.frozen_slots() {
            // (before the verification buffers: the first device keeps a second window of them)
            model.group.pipeline_setup(model.pipeline.windows(model.group.backends.len()), true)?;
        }
        if dflash2_requested && model.weights.dflash2 {
            model.init_dflash2()?;
        }
        if model.partial && model.weights.has_drafter() {
            model.group.verify_reserve()?;
        }
        let mut two_drafts = false;
        if model.partial {
            let pinned = checkpoint_bytes + if host { attention_layers(model.weights.drafter, model.shape()) * model.kv_capacity as u64 * kv_position_bytes() } else { 0 };
            // (the banks are locked behind "ready", by the worker: [`Model::bank_locks`]; the slots below are sized as they were with
            // the locks taken, and the plan has left the commit the locks need out of what the VRAM takes)
            model.plan_host_banks(pinned)?;
            crate::host::commit_note("banks planned");
            // A draft's vocabulary (DRAFT_ROWS) on CUDA as well: the head's split across the two GPUs is the same, and it takes its rows' room
            // before the slots take the rest (34 MB: 17 slots of 17855).
            let draft_rows = model.draft_rows();
            if drafting && model.weights.drafter && cfg!(feature = "cuda") {
                if model.group.backends.len() != 1
                    || model.weights.shape.model != crate::bundle::QWEN4
                    || single_cuda_draft_vocab_enabled()
                {
                    model.init_seeded_draft_vocabulary(&head, draft_rows, false)?;
                }
            } else if dflash2_requested && model.weights.dflash2 {
                model.init_seeded_draft_vocabulary(&head, draft_rows, true)?;
            }
            let slots = model.group.create_expert_slots()?;
            if model.group.backends.len() == 2 {
                let per_device: Vec<String> = model.group.backends.iter().map(|backend| {
                    let used = backend.memory().map_or(0, |(used, _)| used) as f64 / (1u64 << 30) as f64;
                    format!("{} slots, {used:.1} GiB used", backend.slots().map_or(0, |(slots, _)| slots))
                }).collect();
                eprintln!("Straydog expert slots by device: {}", per_device.join(" | "));
            }
            // No staging mirror: layer order gathers through it, so a prompt keeps the ordinary batches.
            if !model.group.expert_slot_mirrors() {
                model.layer_prefill = false;
                model.layer_prefill_forced = false;
            }
            let experts = model.shape().layers as u64 * model.weights.tensor("blk.0.ffn_gate_exps.weight")?.dims.last().copied().unwrap_or(0);
            two_drafts = cfg!(feature = "hip") && slots as f64 >= TWO_DRAFTS_START * experts as f64;
            crate::host::commit_note("expert slots");
        }
        let draft_rows = model.draft_rows();
        if drafting && model.resident && model.weights.drafter {
            if !cfg!(feature = "cuda")
                || model.group.backends.len() != 1
                || model.weights.shape.model != crate::bundle::QWEN4
                || single_cuda_draft_vocab_enabled()
            {
                model.init_seeded_draft_vocabulary(&head, draft_rows, false)?;
            }
        } else if dflash2_requested && model.resident && model.weights.dflash2 {
            model.init_seeded_draft_vocabulary(&head, draft_rows, true)?;
        }
        // Phase 3: Shared 256-token Paged KV pool (`SlotLayout::SharedPaged`) on full-residency VRAM-KV setups.
        // Measured AFTER slot 0's non-KV fixed states (weights + DeltaNet + PLE + DFlash2 + draft vocab)
        // are allocated, BEFORE any QSA KV/Indexer allocation, so 1x context + up to 8 seats fit cleanly.
        if paged_candidate {
            let mut paged_ready = false;
            if model.resident
                && !model.partial
                && !model.host_kv
                && !model.weights.drafter
                && (model.group.backends.len() == 1 || model.group.parts())
                && model.kv_capacity == model.context
            {
                let _ = model.group.ensure_ple_slot0_buffers();
                let verify_reserve_est = model
                    .group
                    .slot0_verify_reserve_bytes(drafting)
                    .saturating_add(PAGED_PHYSICAL_FRAG_MARGIN);
                // Vision runs only on GPU 0 (`worker::vision_on_device`), so only GPU 0 reserves
                // `auto_vram_reserve_bytes` when `vision_enabled` (avoids shrinking TP=2 GPU 1's pool).
                let per_gpu_free: Vec<(u64, u64, bool)> = model
                    .group
                    .backends
                    .iter()
                    .map(|b| b.effective_free_vram().unwrap_or((0, 0, false)))
                    .collect();
                let min_usable = paged_per_gpu_min_usable(
                    parallel,
                    model.weights.shape,
                    &per_gpu_free,
                    verify_reserve_est,
                    vision_enabled,
                );
                let min_free_after_slot0_fixed = per_gpu_free
                    .iter()
                    .map(|&(f, _, _)| f.saturating_sub(verify_reserve_est))
                    .min()
                    .unwrap_or(0);
                let qsa_layers = model.weights.shape.attention_layers();
                let kv_planes_per_gpu = if model.group.parts() { 2 } else { 4 };
                let kv_row_bytes = crate::gpu::KvFormat::selected().row_bytes();
                let page_bytes_per_gpu = crate::paged_kv::paged_kv_page_bytes_per_gpu(
                    qsa_layers,
                    kv_planes_per_gpu,
                    kv_row_bytes,
                );
                let fixed_slot_bytes_per_gpu = crate::paged_kv::paged_fixed_slot_bytes_per_gpu(
                    model.weights.shape,
                    model.group.parts(),
                    model.dflash2_active(),
                );
                if let Some(plan) = crate::paged_kv::plan_qwen_paged_kv(
                    parallel,
                    model.context,
                    min_usable,
                    0,
                    page_bytes_per_gpu,
                    fixed_slot_bytes_per_gpu,
                ) {
                    if let Some(warn) = &plan.warning {
                        eprintln!("WARN Straydog qwen4exp SharedPaged: {warn}");
                    }
                    if let ParallelMode::Fixed(req) = parallel {
                        let target_seats = req.min(crate::paged_kv::QWEN_PAGED_MAX_SEATS);
                        if plan.seats < target_seats {
                            eprintln!(
                                "WARN Straydog qwen4exp SharedPaged: requested --parallel {req} (effective cap {target_seats}) clamped to {} seats due to available VRAM",
                                plan.seats
                            );
                        }
                    }
                    let setup_res: Result<()> = (|| {
                        model.group.create_paged_kv(
                            context64,
                            drafting,
                            plan.total_pages as u32,
                            plan.seats as u32,
                        )?;
                        model.prepare_decoder(model.kv_capacity as u64, true)?;
                        model.group.configure_paged_vram_slots(plan.seats)?;
                        Ok(())
                    })();
                    match setup_res {
                        Ok(()) => {
                            let num_gpus = model.group.backends.len() as u64;
                            let now = Instant::now();
                            model.vram_slots = plan.seats;
                            model.total_slots = plan.seats;
                            model.slot_layout = SlotLayout::SharedPaged;
                            model.slot_meta = (0..plan.seats).map(|_| VramSlotMeta::default()).collect();
                            model.slots = (0..plan.seats)
                                .map(|_| QwenSlotMeta {
                                    status: SlotStatus::Free,
                                    last_used: now,
                                    planned_tokens: 0,
                                    state: None,
                                })
                                .collect();
                            // Phase D: Enable Host Park preemption budget (`(state_ram_bytes / 2).min(4 GiB)`
                            // bounded by `available_bytes - (TEND_FLOOR_BYTES + 2 GiB)`).
                            let host_park_budget = crate::paged_kv::default_host_park_budget_bytes(
                                model.weights.host_memory_bytes,
                                crate::host::available_bytes(),
                            );
                            model.paged_kv = Some(crate::paged_kv::PagedKvAllocator::new(
                                plan.total_pages,
                                plan.seats,
                                model.context,
                                plan.page_bytes_per_gpu.saturating_mul(num_gpus),
                                plan.fixed_slot_bytes_per_gpu.saturating_mul(num_gpus),
                                host_park_budget,
                            ));
                            paged_ready = true;
                            eprintln!(
                                "Straydog qwen4exp SharedPaged KV: {} seats, {} pages ({} tok pool, {:.2} GiB/GPU pool, {:.1} MiB/seat, host park budget {:.2} GiB, min free {:.2} GiB)",
                                plan.seats,
                                plan.total_pages,
                                plan.total_pages * crate::paged_kv::PAGE_TOKENS,
                                (plan.total_pages as u64 * plan.page_bytes_per_gpu) as f64 / (1u64 << 30) as f64,
                                plan.fixed_slot_bytes_per_gpu as f64 / (1u64 << 20) as f64,
                                host_park_budget as f64 / (1u64 << 30) as f64,
                                min_free_after_slot0_fixed as f64 / (1u64 << 30) as f64,
                            );
                        }
                        Err(err) => {
                            eprintln!(
                                "WARN Straydog qwen4exp SharedPaged setup failed ({err}); falling back to continuous KV"
                            );
                            let _ = model.group.destroy_paged_kv();
                        }
                    }
                } else if let ParallelMode::Fixed(req) = parallel {
                    if req >= 2 {
                        eprintln!(
                            "WARN Straydog qwen4exp SharedPaged: requested --parallel {req} did not fit in SharedPaged VRAM pool (usable {:.2} GiB/GPU); falling back to continuous KV",
                            min_usable as f64 / (1u64 << 30) as f64,
                        );
                    }
                }
            }
            if !paged_ready {
                model.group.reserve_continuous_qsa_kv(model.kv_capacity as u64, drafting)?;
                model.prepare_decoder(model.kv_capacity as u64, true)?;
            }
        }
        // E2: Configure independent full-context VRAM slots on full-residency VRAM-KV setups (1 GPU or TP=2 parts).
        // Under `ParallelMode::Auto`, `wide` and `experts_both` already ran above (N=1 zero degradation);
        // we allocate as many full-context VRAM slots as fit in remaining VRAM (falling back cleanly to E1 if < 2 fit).
        if model.slot_layout != SlotLayout::SharedPaged
            && model.resident
            && !model.partial
            && !model.host_kv
            && (model.group.backends.len() == 1 || model.group.parts())
            && model.kv_capacity == model.context
            && model.total_slots >= 2
        {
            let est_one = vram_slot_bytes_per_gpu(
                model.weights.shape,
                context64,
                model.group.parts(),
                crate::gpu::KvFormat::selected(),
                model.weights.drafter,
                model.dflash2_active(),
            );
            let measured_one = model.group.one_vram_slot_bytes();
            let one_slot = measured_one.max(est_one);
            let (min_free, min_budget) = model
                .group
                .backends
                .iter()
                .filter_map(|b| b.memory().ok().map(|(used, budget)| (budget.saturating_sub(used), budget)))
                .fold((u64::MAX, u64::MAX), |(mf, mb), (f, b)| (mf.min(f), mb.min(b)));
            let min_free = if min_free == u64::MAX { 0 } else { min_free };
            let min_budget = if min_budget == u64::MAX { 0 } else { min_budget };
            let headroom = vram_slot_headroom(parallel, model.weights.shape, min_budget);
            let chosen_vram_slots =
                plan_qwen_vram_slots_with_headroom(model.total_slots, min_free, one_slot, headroom);
            if chosen_vram_slots >= 2 {
                match model.group.configure_vram_slots(chosen_vram_slots) {
                    Ok(()) => {
                        model.vram_slots = chosen_vram_slots;
                        model.slot_meta = (0..chosen_vram_slots).map(|_| VramSlotMeta::default()).collect();
                        model.slot_layout = SlotLayout::IndependentFull;
                        if chosen_vram_slots < model.total_slots {
                            model.total_slots = chosen_vram_slots;
                            model.slots.truncate(chosen_vram_slots);
                        }
                        eprintln!(
                            "Straydog qwen4exp E2 VRAM slots: {} ({:.2} GiB/slot/GPU, min free {:.2} GiB)",
                            model.vram_slots,
                            one_slot as f64 / (1u64 << 30) as f64,
                            min_free as f64 / (1u64 << 30) as f64,
                        );
                    }
                    Err(err) => {
                        eprintln!(
                            "WARN Straydog qwen4exp E2 VRAM slots ({chosen_vram_slots}) allocation failed ({err}); falling back to E1 host slots"
                        );
                    }
                }
            }
        }
        // The K/V stages take the VRAM left after the decoder, any expert slots and a draft's vocabulary.
        model.group.grow_kv_stages(context64)?;
        let row_cache = match settings.row_cache_bytes {
            Some(bytes) => bytes,
            None => {
                let [_, rows] = model.weights.tensor(PLE_TABLE)?.dims[..] else { return Err("Straydog PLE table is not rows".into()) };
                let width = model.weights.tensor(PLE_TABLE)?.bytes / rows;
                let budget = crate::rows::auto_budget(rows, width, model.weights.host_memory_bytes, model.state_bytes);
                // Partially resident with less memory than the banks want: a token's rows are few, and what
                // the cache would hold serves the banks the CPU reads hundreds of experts from a token.
                let scarce = model.partial && {
                    let banks = (0..model.shape().layers).try_fold(0, |sum, layer| Self::host_banks(&model.weights, layer).map(|banks| sum + banks.iter().map(|bank| bank.len() as u64).sum::<u64>()))?;
                    model.weights.host_memory_bytes < 2 * banks
                };
                if scarce { budget.min(SCARCE_ROW_CACHE) } else { budget }
            }
        };
        if row_cache > 0 {
            model.weights_mut().cache_rows(PLE_TABLE, row_cache)?;
            // A fully resident model keeps no expert banks in host memory: where the cache holds the whole table, it is read in at once
            // in the background (crate::rows::RowTable::preload), and a pass never waits for a row it meets for the first time. A
            // partially resident one leaves that memory to its banks and reads rows as they come.
            if model.resident && !model.partial {
                if let Some(table) = model.weights.row_table(PLE_TABLE) {
                    table.preload(8);
                }
            }
        }
        load_seconds.push(("plans", lap(&mut clock)));
        crate::host::commit_note("plans");
        model.load_seconds = load_seconds;
        // A partially resident model starts at one draft a pass: IQ2_XS --vram 12 on an R9700, 64 tok/s without drafts, 70 with one,
        // 64 with two and 65 with three. The widest pass costs far more than the rest there (16 ms for one row, 24 for two, 53 for four),
        // and far less on a machine whose GPU is the limit of a layer: how many drafts pay is for the passes to say ([`width::Chooser`]).
        // It starts with two once the slots hold enough on HIP ([`TWO_DRAFTS_START`]).
        let most = if (drafting && model.weights.drafter) || (dflash2_requested && model.weights.dflash2) {
            settings.speculative
        } else {
            0
        };
        let (most, start) = if model.partial { (most.min(PARTIAL_ROWS - 1), most.min(if two_drafts { 2 } else { 1 })) } else { (most, most) };
        model.speculative = most;
        model.drafts = start;
        model.width = (model.partial && most > 0).then(|| width::Chooser::new(most, start));
        // (a partially resident model's rows cost it far more: as many as it drafts. Its copies, kept nearly whole, take one draft or the most
        // by what their own passes cost a token: [`width::CopyWidth`]; fully resident Qwen4 allows up to 13 copied drafts on long verbatim matches)
        model.copy_drafts = if model.partial || most == 0 {
            start
        } else {
            model.pass_rows() - 1
        };
        model.copy_width = (model.partial && most > 1).then(|| width::CopyWidth::new(most));
        // (STRAYDOG_PIPELINE_DRAFTS with the pipeline or `freeze`: the drafts of every pass held, not chosen by the passes' times)
        if model.pipeline.frozen_slots() {
            if let Some(drafts) = model.pipeline.drafts() {
                model.pin_drafts(Some(drafts.min(most)));
            }
        }
        // (diagnostic: STRAYDOG_DRAFT_PIN=N holds every pass of a partially resident model at N drafts, nothing else changed, so that the
        // request lines' costs a token are those of passes that wide)
        if let Some(drafts) = std::env::var("STRAYDOG_DRAFT_PIN").ok().and_then(|value| value.parse::<usize>().ok()) {
            if model.partial && most > 0 && drafts > 0 {
                model.pin_drafts(Some(drafts.min(most)));
                eprintln!("Straydog drafts: held at {} by STRAYDOG_DRAFT_PIN", model.drafts);
            }
        }
        model.refresh_kv_ahead();
        // A read of wide batches grows the rows' stagings as its batches ask (0.4 s of pinning, and a growth waits for the batch queued on its device):
        // they are page-locked from here on a thread of each device, at the size that read would pin them at, which stay pinned after it all the same
        // (beside the weights' reading it held the load up by 0.3 s).
        if model.wide_batch_size > model.prefill_batch_size {
            model.group.prefetch_row_staging(model.wide_batch_size as u64)?;
        }
        Ok(model)
    }

    /// The most rows a pass of this placement takes.
    pub fn pass_rows(&self) -> usize {
        if self.partial {
            PARTIAL_ROWS
        } else if self.weights.shape.model == crate::bundle::QWEN4 {
            crate::dflash2::QWEN4_COPY_BLOCK_SIZE
        } else {
            VERIFY_ROWS
        }
    }

    /// The drafts a pass offers now: a partially resident model's width in force ([`width::Chooser`]).
    pub fn drafts(&self) -> usize {
        self.drafts
    }

    /// Tests only: hold the drafts a partially resident model offers at `drafts` (None: choose by the passes' costs again).
    pub fn pin_drafts(&mut self, drafts: Option<usize>) {
        if let Some(chooser) = self.width.as_mut() {
            chooser.pin(drafts);
            self.drafts = chooser.drafts();
            self.copy_drafts = self.drafts;
            self.drafts_held = drafts.is_some();
        }
    }

    /// The most drafts a long match's copy verifies, held at `drafts` (at most a pass's rows less one) and no longer chosen by what copies
    /// cost.
    pub fn hold_copy_drafts(&mut self, drafts: usize) {
        self.copy_drafts = drafts.min(self.pass_rows() - 1);
        self.copy_width = None;
    }

    /// The width in force of a partially resident model's drafts, once the passes have chosen it (the chooser's first table was given): the width a
    /// later start on this placement may begin at. None before, and where nothing chooses.
    pub fn chosen_drafts(&self) -> Option<usize> {
        self.width.as_ref().filter(|chooser| chooser.decided()).map(width::Chooser::drafts)
    }

    /// A partially resident model begins at `drafts`, the width an earlier run on this placement chose, in place of where it started: its chooser is built
    /// again at it, as at the load, and goes on choosing from there. Only while the width is the chooser's to take: not where the drafts are held
    /// (the pipeline's or a test's), nor once it has made its choice or begun a probe ([`chooser_started_at`]). Whether it did.
    pub fn start_drafts_at(&mut self, drafts: usize) -> bool {
        let held = self.drafts_held || self.pipeline.frozen_slots();
        let Some(chooser) = self.width.as_ref().and_then(|chooser| chooser_started_at(chooser, self.speculative, held, drafts)) else { return false };
        self.drafts = chooser.drafts();
        self.copy_drafts = self.drafts;
        self.width = Some(chooser);
        true
    }

    /// Tests only: take a decode pass of `rows` rows to have cost `seconds(rows)`, in place of its time (None: the clock again). The chooser
    /// of the drafts and the cut of drawn drafts then read the script's costs, with the acceptance as it was.
    pub fn script_pass_seconds(&mut self, seconds: Option<Box<dyn Fn(usize) -> f64 + Send + Sync>>) {
        self.pass_clock = seconds;
    }

    /// Active expert-keep summary `(keep, table_id, compact)` when `--expert-keep` is enabled on Qwen3.8.
    pub fn expert_keep_info(&self) -> Option<(usize, String, bool)> {
        self.expert_keep.as_ref().map(|k| (k.keep(), k.table_id().to_string(), self.expert_keep_compact))
    }

    pub fn info(&self) -> Result<Value> {
        self.group.info()
    }

    /// What the dashboard shows of the model beside its speed ([`crate::overview`]): what its memory holds and where its experts are now, and with
    /// `built` how it is built, which does not change. A part that cannot be told is null; no request fails for it.
    pub fn overview(&self, built: bool) -> Value {
        let mut shown = json!({"memory": self.memory_overview().unwrap_or_default(), "experts": self.experts_overview().unwrap_or_default()});
        if built {
            shown["structure"] = self.weights.structure.clone();
        }
        shown
    }

    /// The host reads a partially resident model's routed experts from their banks, those VRAM holds a copy of too.
    fn memory_overview(&self) -> Result<Value> {
        Ok(crate::overview::memory(&self.group.held()?, &[(crate::gpu::ledger::EXPERTS, self.banks_bytes)]))
    }

    fn experts_overview(&self) -> Result<Value> {
        let (layers, experts) = (self.weights.shape.layers, self.weights.shape.experts);
        let mut shown: BTreeMap<usize, crate::overview::Layer> = BTreeMap::new();
        if !self.partial {
            if self.expert_keep_compact {
                if let Some(keep) = &self.expert_keep {
                    return Ok(crate::overview::experts(&(0..layers).map(|layer| {
                        let places: String = (0..experts).map(|e| if keep.allows(layer, e) { 'v' } else { 'd' }).collect();
                        (layer, crate::overview::Layer { places, ..Default::default() })
                    }).collect()));
                }
            }
            let resident = crate::overview::Layer { places: "v".repeat(experts), ..Default::default() };
            return Ok(crate::overview::experts(&(0..layers).map(|layer| (layer, resident.clone())).collect()));
        }
        for (layer, places) in self.group.expert_places()? {
            // (Backend::expert_places' 0, 1 and 2)
            shown.entry(layer).or_default().places = places.iter().map(|&place| ['h', 'v', 'l'][usize::from(place.min(2))]).collect();
        }
        for (layer, gpu, host) in self.group.route_counts(false)? {
            let entry = shown.entry(layer).or_default();
            entry.served = Some(gpu.iter().map(|&routes| u64::from(routes)).sum());
            entry.uses = gpu.iter().zip(&host).map(|(gpu, host)| gpu.saturating_add(*host)).collect();
        }
        // (the drafter's layer is not the model's)
        shown.retain(|&layer, _| layer < layers);
        Ok(crate::overview::experts(&shown))
    }

    // ---- operands ----

    fn projection(&self, name: &str) -> Result<Operand<'_>> {
        projection_of(&self.weights, name)
    }

    /// A projection uploaded quantized to Q8_0 when it is a HyperConnection's down or up (BF16 in the bundle: half the bytes a
    /// decode pass reads, a quarter of a row's; `STRAYDOG_HC_Q8=0` keeps it BF16) or a float matrix of the drafter's
    /// (crate::weights::drafter_quantized); as it is otherwise.
    fn q8_projection(&self, name: &str) -> Result<Operand<'_>> {
        q8_projection_of(&self.weights, name)
    }

    /// A MoE's router. Unsloth's bundles store Qwen3.8's in F32 though every value is a BF16 value (the model's own): it goes up as BF16,
    /// the same values in half the bytes a decode step reads (251.7 of a token's MB on its 48 layers), as GSQ's BF16 routers already do.
    fn router(&self, name: &str) -> Result<Operand<'_>> {
        let operand = self.projection(name)?;
        match operand.data {
            Data::Bytes(bytes) if self.weights.narrowed(name) => {
                Ok(Operand { key: format!("{name}:bf16"), data: Data::Narrow(bytes), kind: 30, rows: operand.rows, cols: operand.cols })
            }
            _ => Ok(operand),
        }
    }

    /// A vector, uploaded decoded to F32.
    fn vector(&self, name: &str, key: Option<&str>) -> Result<Operand<'_>> {
        vector_of(&self.weights, name, key)
    }

    /// A MoE's shared-expert mix as a one-row matrix of its own bytes (BF16): a decode row's router and mix are then one launch of
    /// one kind, where an F32 mix took a launch of its own.
    fn mix_row(&self, name: &str) -> Result<Operand<'_>> {
        let (rows, cols) = self.weights.vector_shape(name)?;
        let (data, kind) = self.weights.raw(name, 0, None)?;
        // (an F32 mix of BF16 values, as Unsloth stores Qwen3.8's, goes up as BF16 beside its router: Model::router)
        if rows == 1 && kind == 0 && crate::gpu::bf16_exact(data) {
            return Ok(Operand { key: format!("{name}:row"), data: Data::Narrow(data), kind: 30, rows: 1, cols: cols as u64 });
        }
        if rows != 1 || kind != 30 {
            return self.vector(name, Some(&format!("{name}:vector")));
        }
        Ok(Operand::bytes(format!("{name}:row"), data, kind, 1, cols as u64))
    }

    /// A HyperConnection's norm (keyed by its prefix) and its down, up and inject projections.
    fn hc_operands(&self, prefix: &str) -> Result<Vec<Operand<'_>>> {
        let mut operands = vec![self.vector(&format!("{prefix}_norm.weight"), Some(&format!("@norm:{prefix}")))?];
        for suffix in ["_down.weight", "_up.weight"] {
            operands.push(self.q8_projection(&format!("{prefix}{suffix}"))?);
        }
        // (the GPU takes the inject matrix as floats: Qwen4's quantized one goes up decoded to F32)
        let inject = format!("{prefix}_inject.weight");
        let operand = self.projection(&inject)?;
        operands.push(match operand.data {
            Data::Bytes(bytes) if !matches!(operand.kind, 0 | 1 | 30) =>
                Operand { key: format!("{inject}:f32"), data: Data::Decode(bytes, operand.kind), kind: 0, rows: operand.rows, cols: operand.cols },
            _ => operand,
        });
        Ok(operands)
    }

    /// Rows of a matrix (or a vector's values) as runs: (first, count) of `name`'s rows (values), placed one after the other.
    fn part_rows(&self, name: &str, part: usize, runs: &[(u64, u64)], rows: u64, cols: u64) -> Result<Operand<'_>> {
        let tensor = self.weights.tensor(name)?;
        let (bytes, kind) = self.weights.raw(name, 0, None)?;
        let row_bytes = crate::formats::matrix_bytes(kind, 1, cols as usize).ok_or("unsupported Straydog weight format")? as u64;
        let mut pieces = Vec::with_capacity(runs.len());
        let mut at = 0;
        for &(first, count) in runs {
            pieces.push(Piece { source: &bytes[(first * row_bytes) as usize..((first + count) * row_bytes) as usize], at, columns: None });
            at += count * row_bytes;
        }
        if at != rows * row_bytes || tensor.bytes % row_bytes != 0 {
            return Err(format!("Straydog part rows do not fit {name}"));
        }
        Ok(Operand { key: format!("{name}:part{part}"), data: Data::Gather(pieces), kind, rows, cols })
    }

    /// Runs (first, count) of an F32 vector's values, as one row.
    fn part_values(&self, name: &str, part: usize, runs: &[(u64, u64)]) -> Result<Operand<'_>> {
        let (bytes, kind) = self.weights.raw(name, 0, None)?;
        if kind != 0 {
            return Err(format!("Straydog part values of {name} are not F32"));
        }
        let mut pieces = Vec::with_capacity(runs.len());
        let mut at = 0;
        for &(first, count) in runs {
            pieces.push(Piece { source: &bytes[(first * 4) as usize..((first + count) * 4) as usize], at, columns: None });
            at += count * 4;
        }
        Ok(Operand { key: format!("{name}:part{part}"), data: Data::Gather(pieces), kind, rows: 1, cols: at / 4 })
    }

    /// Column runs (first, count) of every row of matrix `name` (`rows` x `cols`), placed one after the other in each row.
    fn part_columns(&self, name: &str, part: usize, runs: &[(u64, u64)], rows: u64, cols: u64) -> Result<Operand<'_>> {
        let (bytes, kind) = self.weights.raw(name, 0, None)?;
        let span = |count: u64| crate::formats::matrix_bytes(kind, 1, count as usize).map(|bytes| bytes as u64);
        let (pitch, width) = (span(cols).ok_or("unsupported Straydog weight format")?,
                              span(runs.iter().map(|run| run.1).sum()).ok_or("Straydog part columns do not fill blocks")?);
        let mut pieces = Vec::with_capacity(runs.len());
        let mut at = 0;
        for &(first, count) in runs {
            let (Some(first_bytes), Some(run)) = (span(first), span(count)) else { return Err("Straydog part columns do not fill blocks".into()) };
            pieces.push(Piece { source: bytes, at, columns: Some(Columns { pitch, first: first_bytes, width: run, to_pitch: width }) });
            at += run;
        }
        if bytes.len() as u64 != rows * pitch || at != width {
            return Err(format!("Straydog part columns do not fit {name}"));
        }
        let columns = runs.iter().map(|run| run.1).sum();
        Ok(Operand { key: format!("{name}:part{part}"), data: Data::Gather(pieces), kind, rows, cols: columns })
    }

    /// A layer's operands as decoder registration takes them for device `part`'s half of the heads (gpu/qwen_parts.hpp): a
    /// DeltaNet's key heads 8p..8p+7 with the value heads that read them (16c + 8p.., c below the value heads a key head has:
    /// Qwen3.8's three, Qwen4's two), an attention layer's half of the query heads (Qwen3.8's 12p..12p+11) with K/V head p; their
    /// rows of the projections and columns of the output projection.
    fn part_operands(&self, layer: usize, part: usize) -> Result<Vec<Operand<'_>>> {
        let shape = self.weights.shape;
        let prefix = format!("blk.{layer}.");
        let name = |suffix: &str| format!("{prefix}{suffix}");
        let p = part as u64;
        let hidden = shape.hidden as u64;
        let mut operands = self.hc_operands(&name("hc_attn"))?;
        // (the MTP layer's float projections go up as Q8_0, as whole: crate::weights::drafter_quantized)
        fn q8(operand: Operand<'_>, shape: Shape) -> Operand<'_> {
            let float = matches!(operand.kind, 0 | 1 | 30);
            match operand.data {
                Data::Gather(pieces) if float && crate::weights::drafter_quantized(shape, operand.key.split(':').next().unwrap_or(""))
                    && operand.cols.is_multiple_of(32) =>
                    Operand { key: format!("{}:q8", operand.key), data: Data::QuantizeGather(pieces, operand.kind), kind: 8,
                              rows: operand.rows, cols: operand.cols },
                data => Operand { data, ..operand },
            }
        }
        if !shape.is_attention(layer) {
            let (keys, head) = (crate::shape::DELTA_KEY_HEADS as u64, crate::shape::DELTA_HEAD as u64);
            let ratio = shape.delta_value_heads as u64 / keys;
            let half = keys / 2;
            let values = |width: u64| -> Vec<(u64, u64)> { (0..ratio).map(|c| ((keys * c + half * p) * width, half * width)).collect() };
            // (queries, keys, then values: a part's half of the key heads of each, and its value heads)
            let keys_width = keys * head;
            let mut qkv = vec![(half * head * p, half * head), (keys_width + half * head * p, half * head)];
            qkv.extend(values(head).into_iter().map(|(first, count)| (2 * keys_width + first, count)));
            let qkv_rows = 2 * half * head + ratio * half * head;
            operands.push(self.part_rows(&name("attn_qkv.weight"), part, &qkv, qkv_rows, hidden)?);
            operands.push(self.part_rows(&name("attn_gate.weight"), part, &values(head), ratio * half * head, hidden)?);
            operands.push(self.part_rows(&name("ssm_beta.weight"), part, &values(1), ratio * half, hidden)?);
            operands.push(self.part_rows(&name("ssm_alpha.weight"), part, &values(1), ratio * half, hidden)?);
            operands.push(self.part_columns(&name("ssm_out.weight"), part, &values(head), hidden, shape.delta_values() as u64)?);
            operands.push(self.part_rows(&name("ssm_conv1d.weight"), part, &qkv, qkv_rows, 4)?);
            operands.push(self.part_values(&name("ssm_dt.bias"), part, &values(1))?);
            operands.push(self.part_values(&name("ssm_a"), part, &values(1))?);
            operands.push(self.vector(&name("ssm_norm.weight"), None)?);
        } else {
            // (attn_q holds each query head's queries and output gate: a part's half of the heads is half of its rows)
            let (queries, kv) = (shape.attention_width() as u64, crate::shape::ATTENTION_HEAD as u64);
            operands.push(q8(self.part_rows(&name("attn_q.weight"), part, &[(queries * p, queries)], queries, hidden)?, shape));
            operands.push(q8(self.part_rows(&name("attn_k.weight"), part, &[(kv * p, kv)], kv, hidden)?, shape));
            operands.push(q8(self.part_rows(&name("attn_v.weight"), part, &[(kv * p, kv)], kv, hidden)?, shape));
            operands.push(self.q8_projection(&name("indexer.q_proj.weight"))?);
            operands.push(self.q8_projection(&name("indexer.k_proj.weight"))?);
            operands.push(q8(self.part_columns(&name("attn_output.weight"), part, &[(queries / 2 * p, queries / 2)], hidden, queries)?, shape));
            for norm in ["attn_q_norm.weight", "attn_k_norm.weight", "indexer.q_norm.weight", "indexer.k_norm.weight"] {
                operands.push(self.vector(&name(norm), None)?);
            }
        }
        operands.extend(self.hc_operands(&name("hc_ffn"))?);
        Ok(operands)
    }

    fn ple_operands(&self) -> Result<Vec<Operand<'_>>> {
        ple_operands_of(&self.weights)
    }

    /// The head's host bytes touched a page at a time on a thread of their own. A layer-order pass's memory moves them out of the
    /// working set, and the restore's upload of the head (its copies to the staging halves) then took a soft fault for every 4 KiB page:
    /// 127,563 for a 521.5 MB head, 69 of the upload's 76 ms at 7.6 GB/s (an RTX 5070 Ti PC at --vram 5.5). Touched from the pass's last
    /// layers on, they fault back in beside the compute, and the restore joins the thread before it uploads.
    fn touch_head_behind(&mut self) {
        let Ok(operands) = self.head_operands() else { return };
        let ranges: Vec<(usize, usize)> = operands.iter().filter_map(|operand| match operand.data {
            Data::Bytes(bytes) | Data::Decode(bytes, _) | Data::Quantize(bytes, _) | Data::Narrow(bytes) => Some((bytes.as_ptr() as usize, bytes.len())),
            _ => None,
        }).collect();
        drop(operands);
        self.head_touch = std::thread::Builder::new().name("straydog-head-touch".into()).spawn(move || {
            let mut sum = 0u8;
            for (at, len) in ranges {
                for offset in (0..len).step_by(4096) {
                    // SAFETY: the bytes are the model's weights (its mapping or its host copies), which outlive the pass that joins this thread.
                    sum = sum.wrapping_add(unsafe { std::ptr::read_volatile((at + offset) as *const u8) });
                }
            }
            std::hint::black_box(sum);
        }).ok();
    }

    fn head_operands(&self) -> Result<Vec<Operand<'_>>> {
        Ok(vec![self.vector("output_hc_norm.weight", None)?, self.q8_projection("output_hc_down.weight")?,
                self.q8_projection("output_hc_up.weight")?, self.projection("output.weight")?])
    }

    /// The drafter's mixer before the shared vocabulary head.
    fn mtp_head_operands(&self) -> Result<Vec<Operand<'_>>> {
        Ok(vec![self.vector("mtp.hc_out_norm.weight", None)?, self.q8_projection("mtp.hc_out_down.weight")?,
                self.q8_projection("mtp.hc_out_up.weight")?, self.projection("output.weight")?])
    }

    /// The tensors behind operands the passes upload at first use (the PLE, the head's mixers,
    /// the drafter's projections) and the token embeddings: loading keeps host copies of them.
    fn first_use_tensors(&self) -> Result<Vec<String>> {
        let mut operands = self.ple_operands()?;
        operands.extend(self.head_operands()?);
        if self.weights.drafter {
            operands.extend(self.mtp_operands()?);
            operands.extend(self.mtp_head_operands()?);
        }
        let mut names = vec!["token_embd.weight".to_string()];
        if self.weights.dflash2 {
            names.push("dflash.selector.predecessor_codebook".to_string());
            names.push("dflash.selector.successor_codebook".to_string());
        }
        for operand in &operands {
            if let Data::Bytes(bytes) | Data::Decode(bytes, _) | Data::Quantize(bytes, _) | Data::Narrow(bytes) = operand.data {
                let (file, offset) =
                    self.weights.locate(bytes.as_ptr(), bytes.len()).ok_or("Straydog operand is not mapped")?;
                names.push(self.weights.tensor_at(file, offset)?.to_string());
            }
        }
        Ok(names)
    }

    fn hard_keep_count(&self) -> Option<usize> {
        self.expert_keep.as_ref().filter(|k| k.is_hard() && resident_compact_enabled()).map(|k| k.keep())
    }

    fn resident_requirements(&self, drafter: bool) -> Vec<(String, u64)> {
        planned_resident_requirements(&self.weights, drafter, self.hard_keep_count(), self.head_lora.as_ref())
    }

    // ---- placement ----

    /// Full residency: pin every layer's banks, router and shared expert, once the whole
    /// weight footprint fits every GPU.
    fn prepare_resident_moe(&mut self) -> Result<bool> {
        let active_experts = self.hard_keep_count().map(|k| k as u64);
        if !self.group.can_pin_model_for(&self.resident_requirements(false), None, active_experts)? {
            return Ok(false);
        }
        if self.weights.has_drafter() && !self.group.can_pin_model_for(&self.resident_requirements(true), None, active_experts)? {
            self.weights_mut().drop_drafter();
        }
        for layer in self.weights.layers() {
            self.register_resident_layer(layer)?;
        }
        Ok(true)
    }

    /// A layer's banks, router and shared expert pinned.
    fn register_resident_layer(&mut self, layer: usize) -> Result<()> {
        let prefix = format!("blk.{layer}.");
        let compact_keep = self.expert_keep.as_ref().filter(|k| k.is_hard() && resident_compact_enabled() && layer < ranking_qwen38::LAYERS);
        let kept_ids = compact_keep.map(|k| k.kept_ids(layer)).transpose()?;
        let active_experts = kept_ids.as_ref().map_or(self.weights.shape.experts as u64, |ids| ids.len() as u64);
        let mut operands = Vec::new();
        for role in ["gate", "up", "down"] {
            let name = format!("{prefix}ffn_{role}_exps.weight");
            let tensor = self.weights.tensor(&name)?;
            let (cols, rows, experts) = (tensor.dims[0], tensor.dims[1], tensor.dims[2]);
            let (data, kind) = self.weights.raw(&name, 0, None)?;
            operands.push(Operand::bytes(format!("{name}:bank"), data, kind, rows * experts, cols));
        }
        for role in ["gate", "up", "down"] {
            operands.push(self.q8_projection(&format!("{prefix}ffn_{role}_shexp.weight"))?);
        }
        if kept_ids.is_some() {
            let name = format!("{prefix}ffn_gate_inp.weight");
            let (bytes, kind) = self.weights.compact_router(layer)
                .ok_or_else(|| format!("expert_keep: missing pre-verified compact router for layer {layer}"))?;
            operands.push(Operand {
                key: format!("{name}:compact{active_experts}"),
                data: Data::Inline(bytes),
                kind,
                rows: active_experts,
                cols: self.weights.shape.hidden as u64,
            });
        } else {
            operands.push(self.router(&format!("{prefix}ffn_gate_inp.weight"))?);
        }
        operands.push(self.mix_row(&format!("{prefix}ffn_gate_inp_shexp.weight"))?);
        // SAFETY of the borrow: operands point into the weights, which outlive the group.
        let operands: Vec<Operand<'static>> = unsafe { std::mem::transmute(operands) };
        self.group.register_resident_moe_kept(&prefix, &operands, active_experts, kept_ids.as_deref())
    }

    /// The MTP layer as one more partially resident layer: its most used experts in the slots, by the same scores as every layer's,
    /// the rest on the CPU. Which ones a draft routes to follows the text (the 256 most used of one set of prompts cover 78% of
    /// another's routes), so no fixed list would do, and the whole bank cost the other layers 16% more CPU routes.
    fn register_hybrid_drafter(&mut self) -> Result<()> {
        let prefix = &format!("blk.{}.", self.weights.shape.mtp_layer());
        let mut operands = Vec::new();
        for role in ["gate", "up", "down"] {
            operands.push(self.q8_projection(&format!("{prefix}ffn_{role}_shexp.weight"))?);
        }
        operands.push(self.router(&format!("{prefix}ffn_gate_inp.weight"))?);
        operands.push(self.mix_row(&format!("{prefix}ffn_gate_inp_shexp.weight"))?);
        let banks = Self::host_banks(&self.weights, self.weights.shape.layers)?;
        let kinds = self.weights.expert_kinds(self.weights.shape.layers)?;
        // SAFETY of the borrows: banks and operands point into the weights, which outlive the group.
        let (operands, banks): (Vec<Operand<'static>>, [&'static [u8]; 3]) = unsafe {
            (std::mem::transmute::<Vec<Operand<'_>>, Vec<Operand<'static>>>(operands),
             std::mem::transmute::<[&[u8]; 3], [&'static [u8]; 3]>(banks))
        };
        self.group.register_hybrid_moe(prefix, &operands, banks, self.weights.shape.experts as u64, kinds)
    }

    /// Partial residency: pin every dense operand and bind the host expert banks for the CPU
    /// engine and prefill streaming (page-locked behind "ready", see [`Model::bank_locks`]).
    fn prepare_hybrid_moe(&mut self, cpu_threads: u32) -> Result<bool> {
        if !self.group.hybrid_supported()? {
            return Ok(false);
        }
        let kinds = (0..self.weights.shape.layers).map(|layer| self.weights.expert_kinds(layer)).collect::<Result<Vec<_>>>()?;
        let mut requirements = partial_requirements(self.weights.dense_requirements(), &kinds, self.group.prestage_slots(), self.weights.shape);
        if let Some(lora) = self.head_lora.as_ref() {
            requirements.extend(lora.vram_requirements());
        }
        // The drafter when its layer and a verification's buffers leave the expert slots their share.
        let mut drafter_reqs = self.weights.drafter_requirements();
        if self.weights.dflash2 {
            drafter_reqs.push(("@dflash2:state".into(), dflash2::DFLASH2_STATE_OVERHEAD));
        }
        let with_drafter = partial_drafter_requirements(requirements.clone(), drafter_reqs);
        if !self.weights.has_drafter() || !self.group.can_pin_model(&with_drafter, None)? {
            self.weights_mut().drop_drafter();
            self.group.drop_mtp_layer_state()?;
        }
        if !self.group.can_pin_model(&requirements, None)? {
            return Ok(false);
        }
        // (pipelined verification: an engine for each device's host thread, half the threads each)
        let pipelined = self.pipeline.windows(self.group.backends.len());
        let threads = if pipelined { self.pipeline.engine_threads(if cpu_threads == 0 { CpuExperts::default_threads()? } else { cpu_threads }) } else { cpu_threads };
        let cpu = CpuExperts::new(threads)?;
        if pipelined {
            // (the second engine's workers on the cores after the first's, not on the same ones)
            self.cpu_second = Some(CpuExperts::new_at(threads, threads)?);
            eprintln!("Straydog pipelined verification: two CPU engines of {threads} threads");
        }
        eprintln!("Straydog CPU experts: {} kernels", cpu.isa());
        // (the same files as the mapping's, checked as it is: `Weights::check_unchanged` before every generation)
        #[cfg(windows)]
        for (map, file) in self.weights.mapped_files() {
            cpu.gather_file(map, file)?;
            // (the second device's engine gathers from the files too: else its prefill gathers copy from the mapping)
            if let Some(second) = self.cpu_second.as_ref() {
                second.gather_file(map, file)?;
            }
        }
        for (layer, kinds) in kinds.iter().enumerate() {
            let prefix = format!("blk.{layer}.");
            let banks = Self::host_banks(&self.weights, layer)?;
            let mut operands = Vec::new();
            for role in ["gate", "up", "down"] {
                operands.push(self.projection(&format!("{prefix}ffn_{role}_shexp.weight"))?);
            }
            operands.push(self.router(&format!("{prefix}ffn_gate_inp.weight"))?);
            let name = format!("{prefix}ffn_gate_inp_shexp.weight");
            operands.push(self.vector(&name, Some(&format!("{name}:vector")))?);
            // SAFETY of the borrows: banks and operands point into the weights, which outlive the group.
            let (operands, banks): (Vec<Operand<'static>>, [&'static [u8]; 3]) = unsafe {
                (std::mem::transmute::<Vec<Operand<'_>>, Vec<Operand<'static>>>(operands),
                 std::mem::transmute::<[&[u8]; 3], [&'static [u8]; 3]>(banks))
            };
            self.group.register_hybrid_moe(&prefix, &operands, banks, self.weights.shape.experts as u64, *kinds)?;
        }
        if self.weights.drafter {
            self.register_hybrid_drafter()?;
        }
        // The head and its mixing are not decoder-layer operands; keep them resident too.
        let head: Vec<Operand<'static>> = unsafe {
            std::mem::transmute(vec![self.projection("output.weight")?, self.q8_projection("output_hc_down.weight")?,
                                     self.q8_projection("output_hc_up.weight")?])
        };
        self.group.pin(&head)?;
        self.cpu = Some(cpu);
        Ok(true)
    }
}

/// The first layer of the second GPU when experts are split, as far as the placement allows:
/// a pipelined prompt runs both GPUs' layers at once, so the one owning more (attention and
/// dense work on top of its expert half) sets the pace. Balancing bytes gives the first GPU the
/// layers the second's head and MTP layer make room for (33 of 48 at IQ3_S on two R9700s);
/// 25 balanced their work there (20000 tokens 10.2 -> 9.0 s, decode unchanged).
const EVEN_SPLIT: usize = 25;

/// Full-residency pinned weight requirements (including DFlash2 weights/overhead and head LoRA when active).
fn planned_resident_requirements(
    weights: &Weights,
    drafter: bool,
    hard_keep: Option<usize>,
    head_lora: Option<&crate::head_lora::HeadLora>,
) -> Vec<(String, u64)> {
    let mut reqs = weights.resident_requirements_for(drafter && weights.has_drafter(), hard_keep);
    if drafter && weights.dflash2 {
        reqs.push(("@dflash2:state".into(), dflash2::DFLASH2_STATE_OVERHEAD));
    }
    if let Some(lora) = head_lora {
        reqs.extend(lora.vram_requirements());
    }
    reqs
}

/// The layer split and its full-residency placement (see [`resident_placement`]): the split
/// balancing bytes moves toward [`EVEN_SPLIT`] while the placement stays as good.
#[allow(clippy::too_many_arguments)]
fn working_split(weights: &Weights, group: &mut Group, context: u64, prefill: usize, drafting: bool, keep_drafter: bool, vram_kv: bool,
                 hard_keep: Option<usize>, head_lora: Option<&crate::head_lora::HeadLora>) -> Result<(Option<(bool, bool, usize)>, Option<String>)> {
    let placed = resident_placement(weights, group, context, prefill, drafting, keep_drafter, vram_kv, hard_keep, head_lora)?;
    let (Some(baseline), Some(balanced)) = (placed.0, group.split()) else { return Ok(placed) };
    if !group.expert_parallel()? || balanced <= EVEN_SPLIT {
        return Ok(placed);
    }
    let as_good = |(keep, host, batch): (bool, bool, usize)| keep >= baseline.0 && (!host || baseline.1) && batch >= baseline.2;
    for split in EVEN_SPLIT..balanced {
        group.set_split(split)?;
        let placement = resident_placement(weights, group, context, prefill, drafting, keep_drafter, vram_kv, hard_keep, head_lora)?;
        if placement.0.is_some_and(as_good) {
            return Ok(placement);
        }
    }
    group.set_split(balanced)?;
    Ok(placed)
}

/// The batch a model that is not fully resident keeps of the wider one derived (the 4096 a resident Qwen3.8 on two R9700s is derived): what was
/// derived before 4096.
const NARROW_BATCH: usize = 2048;
/// The GPU budgets in all from which the derived prefill batch is the widest.
const WIDE_BATCH_BUDGET: u64 = 48 << 30;
/// A partially resident model on two GPUs with this much budget in all (and under [`WIDE_BATCH_BUDGET`], where the batch is kept at 2048) reads in
/// batches of [`PARTIAL_PAIR_BATCH`] rows: every batch streams the experts the slots do not hold again, whatever its rows, and the workspaces of
/// 4096 rows take some 0.8 GiB a GPU from the slots, where borrowing them for a read (`Group::begin_long_prefill`) refilled the slots twice.
const PARTIAL_PAIR_BUDGET: u64 = 40 << 30;
const PARTIAL_PAIR_BATCH: usize = 4096;

/// Whether a build on NVIDIA GPUs (`cuda`) with `devices` GPUs and `budget` bytes of VRAM budget in all is the pair of 24 GB cards that
/// [`PARTIAL_PAIR_BATCH`] and [`PRESTAGE_SLOTS`] are for.
fn partial_pair(cuda: bool, devices: usize, budget: u64) -> bool {
    cuda && devices == 2 && (PARTIAL_PAIR_BUDGET..WIDE_BATCH_BUDGET).contains(&budget)
}
/// The rows a long read's batches may be, widest first, where the workspaces hold them (`wide_placement`).
/// A multiple of the experts' chunk (4096 rows, `MOE_CHUNK_ROWS`): between two, the experts of a batch are read from VRAM in two chunks that are each
/// narrower than 4096 and the batch pays them over more rows (two R9700s, `--vram 30`, a fresh 242K read: 50.0 s at 4096 rows, 5120 rows (2 x 2560)
/// 51.0 s, 6144 (2 x 3072) 50.05 s, 8192 (2 x 4096) 49.1 s). Not 12288: its halves of 6144 rows let neither the DeltaNet layers' sends nor the
/// MoE's gather fork run beside the device's own work (qwen_parts.hpp: halves of 4096 do), and 8192 read 240K tokens in 38.40/38.43 s against
/// 38.94/39.41, 120K 18.48/18.50 against 18.83/19.02, 60K 9.21/9.23 against 9.41/9.52, 20K 4.28/4.31 against 4.35/4.34 (UD-IQ1_M, 11-24).
const WIDE_ROWS: [usize; 1] = [8192];
/// The new tokens a read has from which its batches are the wide ones: one wide batch. At 16384 (two of 12288's) the reads below it kept
/// 4096-row batches, whose halves of 2048 rows let no exchange run beside the work; from 8192 (UD-IQ1_M on two R9700, two runs each)
/// 8,192 tokens 2.66/2.58 -> 2.56/2.52 s, 10,000 1.83/1.84 -> 1.80/1.81, 12,000 2.15/2.16 -> 2.14/2.14, 14,000 2.52/2.54 -> 2.47/2.48.
pub const WIDE_READ_TOKENS: usize = 8_192;
/// A long read's batch rows for Qwen4-35B-A3B alone on one RDNA4 GPU (its derived batch is 2048, [`derived_batch`]): its device's spans
/// take at most 4096 rows (8192 were refused, "invalid prefill span"). Served reads of code (UD-Q4_K_XL, one R9700, the default context,
/// alternated twice, 2026-12-07): 16K 2,766-2,842 -> 2,652-2,666 ms, 128K 22,084-22,220 -> 21,089-21,155 ms; 2K and decode the same.
const QWEN4_ONE_GPU_WIDE_ROWS: usize = 4096;
pub fn wide_read_tokens() -> usize {
    WIDE_READ_TOKENS
}
/// [`Settings::prefill_batch_size`] when the batch is not given: derived from the GPU budgets.
pub const DERIVED_BATCH: usize = 0;

/// The batch a model derives ([`resident_batch`] of its budgets), but Qwen4-35B-A3B alone on one RDNA4 GPU of [`QWEN4_ONE_GPU_BUDGET`] or more
/// takes [`QWEN4_ONE_GPU_BATCH`] (a placement that cannot hold it narrows it as any derived batch).
pub fn derived_batch(shape: crate::shape::Shape, devices: usize, total: u64) -> usize {
    if cfg!(feature = "hip") && shape.model == crate::bundle::QWEN4 && devices == 1 && total >= QWEN4_ONE_GPU_BUDGET {
        return QWEN4_ONE_GPU_BATCH;
    }
    resident_batch(total)
}
/// [`derived_batch`]'s budget for Qwen4's batch of [`QWEN4_ONE_GPU_BATCH`] rows on one GPU.
const QWEN4_ONE_GPU_BUDGET: u64 = 24 << 30;
/// Qwen4-35B-A3B's prefill batch on one R9700 (UD-Q4_K_XL, served reads of code, -c 135168, K/V in VRAM at every width, 1024/2048/4096
/// rows alternated twice, 2026-12-07): 2K 392/358/399 ms, 16K 3,111/2,827/2,697, 128K 24,757/22,205/21,128; decode the same. 4096 reads
/// a 2K prompt more slowly than 2048, and a long read's wider batches are for layers in parts (`wide_placement`).
const QWEN4_ONE_GPU_BATCH: usize = 2048;

/// The rows of a prefill batch derived for a resident model on this much GPU budget in all. Under 8 GiB the batches' workspaces rest at 256 rows, with
/// some 200 MiB more for decode's slots, and widen for a long prompt ([`Group::begin_long_prefill`]). From 48 GiB (two R9700s) it is the widest, 4096,
/// which the placement narrows (only a batch not given is narrowed): the model that is not fully resident keeps 2048, and one that fits resident only
/// at 2048 takes it ([`resident_placement`]).
pub fn resident_batch(total: u64) -> usize {
    match total {
        total if total >= WIDE_BATCH_BUDGET => 4096,
        total if total >= 8 << 30 => 1024,
        _ => 256,
    }
}

/// The placements `resident_placement` tries in order, as (K/V in host memory, prefill batch): K/V in VRAM (when it fits the budget's quarter)
/// at the asked batch, then K/V in host memory at batches halved to 1024. The batch is not narrowed to keep the K/V in VRAM: the K/V's stage
/// in VRAM grows into what the placement leaves, and on two R9700s (UD-IQ3_XXS, 262144, the default budget) the K/V in host memory at 4096,
/// with a long read's batches of 8192, read a 95K prompt in 15.96 s against 18.15 at 2048 with the K/V in VRAM, an agent's ten turns in
/// 9.00 s against 9.79, and a 242K prompt in 40.35 to 40.66 s against 46.24 to 46.38; the answers after the 242K read decoded as fast
/// (medians 111.8 to 117.3 tok/s against 113.6 to 119.7), and their own short reads took 0.20 to 0.24 s against 0.14 to 0.18.
fn placement_candidates(prefill: usize, vram_kv: bool) -> Vec<(bool, usize)> {
    let mut batches = vec![prefill];
    while *batches.last().unwrap() > 1024 {
        batches.push((batches.last().unwrap() / 2).max(1024));
    }
    let mut candidates: Vec<(bool, usize)> = Vec::new();
    if vram_kv {
        candidates.push((false, prefill));
    }
    candidates.extend(batches.iter().map(|batch| (true, *batch)));
    candidates
}

/// (drafter kept, K/V in host memory, prefill batch) that lets every weight live on the GPUs,
/// if any. Full residency (and with it MTP) is worth more than K/V in VRAM; a placement
/// keeping the drafter wins over one that drops it; the configured batch and VRAM K/V first.
/// The first placement that fits, of `placement_candidates`; with the MTP drafter, then without. With it, what the first choice lacked, when it was not taken:
/// a placement depends on the VRAM left, and the start's line says what a little more would have bought. None fitting, the note says
/// what the least of them (the last) lacked: what full residency needs.
#[allow(clippy::too_many_arguments)]
fn resident_placement(weights: &Weights, group: &Group, context: u64, prefill: usize, drafting: bool, keep_drafter: bool, vram_kv: bool,
                      hard_keep: Option<usize>, head_lora: Option<&crate::head_lora::HeadLora>) -> Result<(Option<(bool, bool, usize)>, Option<String>)> {
    let candidates = placement_candidates(prefill, vram_kv);
    let keeps: &[bool] = if keep_drafter { &[true, false] } else { &[false] };
    let (mut first, mut last): (Option<String>, Option<String>) = (None, None);
    let active_experts = hard_keep.map(|k| k as u64);
    for keep in keeps {
        for (host, batch) in &candidates {
            let planned = group.planned_state_bytes(context, *batch as u64, drafting && *keep, *host)?;
            let requirements = planned_resident_requirements(weights, *keep, hard_keep, head_lora);
            let lack = group.pin_lack_model_for(&requirements, Some(&planned), active_experts)?;
            if lack == 0 {
                return Ok((Some((*keep, *host, *batch)), first));
            }
            let drafter_note = if *keep && weights.has_drafter() {
                if weights.dflash2 { ", DFlash2 drafter" } else { ", MTP drafter" }
            } else {
                ""
            };
            last = (lack != u64::MAX).then(|| {
                format!("K/V in {}, prefill batch {batch}{drafter_note} would need {:.1} GiB more VRAM", if *host { "host memory" } else { "VRAM" },
                        lack as f64 / (1u64 << 30) as f64)
            });
            if first.is_none() {
                first = last.clone();
            }
        }
    }
    Ok((None, last.map(|least| format!("fully resident: {least}"))))
}

/// The rows of a long read's batches wider than `batch`, for a fully resident placement in parts whose workspaces hold them (the first of
/// `WIDE_ROWS` that fits, with the same measure as `resident_placement`: the weights and the state a placement still allocates, with the margin kept for
/// what the runtime allocates outside the budget), else 0 and what the widest wanted would have needed. The K/V stage grows into the VRAM the placement
/// leaves, so what the wider workspaces take is taken from its growth (beyond the 64th of the budget it starts at). `STRAYDOG_PREFILL_WIDE` names the rows
/// to try instead (`off`: none). The workspaces are allocated at that width once (a wide batch runs the experts in chunks of `MOE_CHUNK_ROWS`, so what
/// grows with the rows is the decoder's rows and the MTP layer's), and decode never sees them.
#[allow(clippy::too_many_arguments)]
fn wide_placement(weights: &Weights, group: &Group, context: u64, batch: usize, keep: bool, drafting: bool, host: bool,
                  hard_keep: Option<usize>, head_lora: Option<&crate::head_lora::HeadLora>) -> Result<(usize, Option<String>)> {
    let rows: Vec<usize> = match std::env::var("STRAYDOG_PREFILL_WIDE").ok().as_deref() {
        Some("off" | "0") => return Ok((0, None)),
        Some(rows) => rows.parse().ok().into_iter().collect(),
        None if group.parts() => WIDE_ROWS.to_vec(),
        None => vec![QWEN4_ONE_GPU_WIDE_ROWS],
    };
    let requirements = planned_resident_requirements(weights, keep, hard_keep, head_lora);
    let active_experts = hard_keep.map(|k| k as u64);
    let mut note = None;
    for rows in rows.into_iter().filter(|rows| *rows > batch && *rows as u64 <= crate::gpu::PREFILL_ROWS_MAX) {
        let planned = group.planned_state_bytes(context, rows as u64, drafting && keep, host)?;
        let lack = group.pin_lack_model_for(&requirements, Some(&planned), active_experts)?;
        if lack == 0 {
            return Ok((rows, note));
        }
        if note.is_none() && lack != u64::MAX {
            note = Some(format!("a long read's batches of {rows} rows would need {:.2} GiB more VRAM", lack as f64 / (1u64 << 30) as f64));
        }
    }
    Ok((0, note))
}

/// Whether the weights hold every tensor the engine reads at its shape's sizes.
pub fn validate_geometry(weights: &Weights) -> Result<()> {
    let shape = weights.shape;
    let (hidden, hc, rank, experts, width) = (shape.hidden as u64, shape.hc_width() as u64, shape.hc_rank as u64, shape.experts as u64,
                                              shape.expert_width as u64);
    let (channels, values, queries) = (shape.delta_channels() as u64, shape.delta_values() as u64, shape.attention_width() as u64);
    let kv = (crate::shape::KV_HEADS * crate::shape::ATTENTION_HEAD) as u64;
    let table = weights.tensor("per_layer_token_embd.weight")?.dims.last().copied().unwrap_or(0);
    let mut expected: Vec<(String, Vec<u64>)> = vec![
        ("token_embd.weight".into(), vec![hidden, VOCABULARY as u64]),
        ("output.weight".into(), vec![hidden, VOCABULARY as u64]),
        ("per_layer_token_embd.weight".into(), vec![shape.ple_width as u64, table]),
        ("output_hc_norm.weight".into(), vec![hc]),
        ("output_hc_down.weight".into(), vec![hc, rank]),
        ("output_hc_up.weight".into(), vec![rank, hc]),
    ];
    // (the table's rows: sixteen heads' vocabularies, as the hashes index them)
    let heads: i64 = weights.integer_arrays.get("qwen4exp.ple.head_vocab_sizes").map_or(0, |sizes| sizes.iter().sum());
    if table == 0 || heads as u64 > table {
        return Err("Straydog model geometry mismatch: per_layer_token_embd.weight".into());
    }
    for layer in 0..shape.layers {
        let prefix = format!("blk.{layer}.");
        for operation in ["hc_attn", "hc_ffn"] {
            expected.push((format!("{prefix}{operation}_norm.weight"), vec![hc]));
            expected.push((format!("{prefix}{operation}_down.weight"), vec![hc, rank]));
            expected.push((format!("{prefix}{operation}_up.weight"), vec![rank, hc]));
            expected.push((format!("{prefix}{operation}_inject.weight"), vec![hc, crate::shape::STREAMS as u64]));
        }
        expected.push((format!("{prefix}ffn_gate_inp.weight"), vec![hidden, experts]));
        expected.push((format!("{prefix}ffn_gate_inp_shexp.weight"), vec![hidden]));
        expected.push((format!("{prefix}ffn_gate_exps.weight"), vec![hidden, width, experts]));
        expected.push((format!("{prefix}ffn_up_exps.weight"), vec![hidden, width, experts]));
        expected.push((format!("{prefix}ffn_down_exps.weight"), vec![width, hidden, experts]));
        let shapes: [(&str, [u64; 2]); 4] = if !shape.is_attention(layer) {
            [("attn_qkv.weight", [hidden, channels]), ("attn_gate.weight", [hidden, values]), ("ssm_conv1d.weight", [4, channels]),
             ("ssm_out.weight", [values, hidden])]
        } else {
            [("attn_q.weight", [hidden, 2 * queries]), ("attn_k.weight", [hidden, kv]), ("attn_v.weight", [hidden, kv]),
             ("attn_output.weight", [queries, hidden])]
        };
        for (name, dims) in shapes {
            expected.push((format!("{prefix}{name}"), dims.to_vec()));
        }
    }
    for (name, dims) in expected {
        if weights.shape(&name)? != dims.as_slice() {
            return Err(format!("Straydog model geometry mismatch: {name}"));
        }
    }
    if weights.integer_arrays.get("qwen4exp.ple.layers") != Some(&vec![1]) {
        return Err("Straydog model PLE placement mismatch".into());
    }
    Ok(())
}

mod banks;
mod checkpoint;
mod dflash2;
mod generate;
mod prefill;
pub mod ranking_qwen38;

#[doc(hidden)]
pub use checkpoint::ParkedSlotRecord;
pub use generate::fail_next_e2_ple_for_test;
pub use generate::{
    QwenBatchEntry, QwenBatchResult, QwenBatchTaskOutcome, QwenPrefillBatchEntry,
    QwenPrefillBatchOutcome, QwenTask,
};

#[cfg(all(test, feature = "prefill-observer", any(feature = "hip", feature = "cuda")))]
#[path = "../layer_prefill_diagnostics.rs"]
mod layer_prefill_diagnostics;

#[path = "../model_pipeline.rs"]
mod pipeline;

#[cfg(test)]
mod tests;
