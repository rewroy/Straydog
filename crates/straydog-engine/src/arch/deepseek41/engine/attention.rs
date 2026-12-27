//! Attention plans, hyperconnection/attention/compressor graph ops, and split-engine helpers.

use crate::ops::{self, Buffer};
use super::super::{Hparams, Tensors};
use super::*;

/// What a device's attention of a layer needs to know of a batch of rows and of the sequence: of
/// the batch's rows, the first only compressed (a kv source's beyond the decoder's reach), from
/// `kv_from` those whose K/V go to the window ring, from `full_from` those that attend; the
/// compressed rows a kv source appends (ratio, rows waiting, first group), and those the batch's
/// last row sees; whether a kv source keeps its compressor rows for a rewind.
pub(super) struct AttentionPlan {
    pub(super) layer: usize,
    pub(super) rows: usize,
    pub(super) kv_from: usize,
    pub(super) full_from: usize,
    /// devices the heads are split across
    pub(super) parts: usize,
    pub(super) compressed: Option<super::super::Compressed>,
    pub(super) appended: Option<(usize, usize, usize)>,
    pub(super) groups: usize,
    pub(super) ring_rows: u64,
    pub(super) saves: bool,
    /// The compressor row of this batch to keep for the captured position ([`Engine::capture_at`]), as `compress` numbers them.
    pub(super) capture: Option<usize>,
}

/// Work::view calls skipped while a decode token's graphs replay (DS41_COUNT_VIEWS; otherwise unused).
pub(super) struct ViewCounter {
    pub(super) enabled: bool,
    pub(super) skipped: u64,
}

impl ViewCounter {
    pub(super) fn new(enabled: bool) -> Self {
        Self { enabled, skipped: 0 }
    }

    pub(super) fn reset_token(&mut self) {
        if self.enabled {
            self.skipped = 0;
        }
    }

    pub(super) fn replay(&mut self, built: u64) {
        if self.enabled {
            self.skipped += built;
        }
    }

    pub(super) fn skipped(&self) -> u64 {
        self.skipped
    }
}

/// Queue `ops` from the graph stored under `key`, recording it the first time.
/// True when that graph replayed, so `ops` (which builds the views) did not run.
/// The replay is one lookup. Only the first recording looks the key up again, to launch it.
pub(super) fn recorded(shard: &mut Shard, key: u64, ops: impl FnOnce(&mut Shard) -> Result<()>) -> Result<bool> {
    if shard.gpu.graph_run(key)? {
        return Ok(true);
    }
    shard.gpu.graph_begin()?;
    let result = ops(shard);
    shard.gpu.graph_end(key, result.is_ok())?;
    result?;
    if shard.gpu.graph_run(key)? { Ok(false) } else { Err("a recorded graph went missing".into()) }
}

/// A sublayer's hyper-connection weights as hc_step takes them: BF16 ones tagged (see state_tagged).
pub(super) fn hc_weights(fn_: &Dense) -> M {
    if fn_.kind == 30 { state_tagged(&fn_.buffer) } else { fn_.buffer.base() }
}

/// The hyper-connection weights of a sublayer and its input norm.
pub(super) fn sublayer(shard: &Shard, layer: usize, side: &str, norm: &str) -> Result<(Dense, Dense, Dense, Dense)> {
    Ok((shard.dense(&name(layer, &format!("hc_{side}_fn")))?, shard.dense(&name(layer, &format!("hc_{side}_base")))?,
        shard.dense(&name(layer, &format!("hc_{side}_scale")))?, shard.dense(&name(layer, norm))?))
}

/// The hyper-connection step into a layer's attention; with `expand`, the previous layer's FFN
/// output (in `out`, or with `link` the sum of the devices' parts over the part link) is expanded
/// into `stream` on the way in.
#[allow(clippy::too_many_arguments)]
pub(super) fn hc_attention(shard: &mut Shard, work: &Work, hp: &Hparams, layer: usize, n: usize, expand: bool, pre_previous: Option<usize>,
                link: bool) -> Result<()> {
    let (fn_, base, scale, norm) = sublayer(shard, layer, "attn", "attn_norm")?;
    let pre = pre_previous.map_or(work.identity, |slot| work.pre_f[slot]);
    let x = if link { work.parts[1] } else { work.out };
    let expansion = expand.then(|| (x.base() as P, work.stream2.base() as P, work.post_f.base() as P, work.comb_f.base() as P));
    shard.gpu.hc_step(expansion, work.stream.base(), Some((hc_weights(&fn_), base.buffer.base(), scale.buffer.base(), work.pre_a.base(),
                      work.post_a.base(), work.comb_a.base())), hp.sinkhorn_iterations as u64, hp.hc_eps, hp.norm_eps, pre.base(),
                      norm.buffer.base(), n as u64, hp.hc as u64, hp.width as u64, &work.hc_workspace, work.x.base(),
                      (link && expand).then_some(EXPERTS))
}

/// The hyper-connection step from a layer's attention (in `out`, or with `link` the sum of the
/// devices' parts over the part link) into its FFN.
pub(super) fn hc_ffn(shard: &mut Shard, work: &Work, hp: &Hparams, layer: usize, n: usize, link: bool) -> Result<()> {
    let (fn_, base, scale, norm) = sublayer(shard, layer, "ffn", "ffn_norm")?;
    let x = if link { work.parts[0] } else { work.out };
    let expansion = (x.base() as P, work.stream.base() as P, work.post_a.base() as P, work.comb_a.base() as P);
    shard.gpu.hc_step(Some(expansion), work.stream2.base(), Some((hc_weights(&fn_), base.buffer.base(), scale.buffer.base(),
                      work.pre_f[layer % 2].base(), work.post_f.base(), work.comb_f.base())), hp.sinkhorn_iterations as u64, hp.hc_eps,
                      hp.norm_eps, work.pre_a.base(), norm.buffer.base(), n as u64, hp.hc as u64, hp.width as u64, &work.hc_workspace,
                      work.x.base(), link.then_some(ATTENTION))
}

/// A device's attention of a batch of rows (`work` a view from its first): q_a, kv, the compressed
/// rows and the indexer (as every device), and its heads of q, the attention, wo_a and wo_b into
/// `target` (from the first row that attends; with `link`, this device's part of the part link's
/// sum, sent). Rows before `kv_from` are only compressed, rows before `full_from` only append their
/// K/V (see [`AttentionPlan`]).
pub(super) fn attention_ops(shard: &mut Shard, work: &Work, hp: &Hparams, plan: &AttentionPlan, target: M, link: bool) -> Result<()> {
    let layer = plan.layer;
    let (kv_rows, n) = (plan.rows - plan.kv_from, plan.rows - plan.full_from);
    let (heads, dim, rope) = (hp.heads / plan.parts, hp.head_dim, hp.rope_dims as u64);
    let groups = hp.out_groups / plan.parts;
    let (kv_work, q_work) = (work.view(plan.kv_from), work.view(plan.full_from));
    let freqs = if plan.compressed.is_some() { shard.compressed_rope } else { shard.plain };
    let scratch = shard.active_scratch();
    let whole = |weight: &Dense, input: M, output: M| Linear {
        weights: weight.buffer, kind: weight.kind, rows: weight.dims[1] as u64, cols: weight.dims[0] as u64, first_row: 0,
        input: input as P, output,
    };
    let (q_a, kv) = (shard.dense(&name(layer, "attn_q_a"))?, shard.dense(&name(layer, "attn_kv"))?);
    let ring = shard.rings[&layer];
    // q (this device's heads) stays unrotated: the attention rotates it as it reads it. A decode
    // row's q_a norm (into qn, for q_b and the indexer) and its kv row's norm and rope run in the
    // last block of q_a's and kv's launch.
    // q is not rotated here. The KV norm uses this layer's frequencies and, when its rows are the
    // queries, their positions: it writes the rope table, so attention adds no launch. A KV prefix
    // that does not attend keeps attention's own launch.
    let same_rows = plan.kv_from == plan.full_from && rope > 0 && n > 0 && kv_rows > 0;
    shard.gpu.attention_turns_arm(if same_rows { kv_rows as u64 } else { 0 })?;
    let fused = n == 1 && kv_rows == 1;
    // A verify pass's rows (2 to 4, each with its kv row) take the same one launch, each row's q normed in place: q_a's and kv's rows
    // q_rank floats apart (kv's in its buffer of a batch's rows). It was five: q_a, kv, q's norm, then after q_b kv's norm and rope.
    let fused_rows = !fused && n > 1 && n <= VERIFY_ROWS && kv_rows == n && (n - 1) * hp.q_rank + dim <= (work.kv.bytes / 4) as usize;
    let normed_q = if fused { work.qn } else { work.qr };
    // The indexer's projection of x, where the rows take it as a GEMM (more than one row), runs with q_a's and kv's below.
    let early_proj = !fused && !fused_rows && kv_rows == n && n > 1
        && plan.compressed.is_some_and(|c| c.index_source == layer && plan.groups > 0);
    if fused {
        let (q_a_norm, kv_norm) = (shard.dense(&name(layer, "attn_q_a_norm"))?, shard.dense(&name(layer, "attn_kv_a_norm"))?);
        let side = ops::NormRope {
            input: work.kv.base() as P, weight: &kv_norm.buffer, width: dim as u64, eps: hp.norm_eps,
            rope: Some((rope, &kv_work.positions, &freqs)), out_rows: Some(kv_work.ring_rows.base() as P), out: ring.base(),
            out_count: plan.ring_rows,
        };
        shard.gpu.linears_norm_rope(&[whole(&q_a, q_work.x.base(), work.qr.base()), whole(&kv, q_work.x.base(), work.kv.base())],
                                    work.qr.base(), &q_a_norm.buffer, hp.q_rank as u64, hp.norm_eps, work.qn.base(), &side)?;
        shard.linear(&name(layer, "attn_q_b"), work.qn.base(), 1, work.q.base())?;
    } else if fused_rows {
        let (q_a_norm, kv_norm) = (shard.dense(&name(layer, "attn_q_a_norm"))?, shard.dense(&name(layer, "attn_kv_a_norm"))?);
        let side = ops::NormRope {
            input: work.kv.base() as P, weight: &kv_norm.buffer, width: dim as u64, eps: hp.norm_eps,
            rope: Some((rope, &kv_work.positions, &freqs)), out_rows: Some(kv_work.ring_rows.base() as P), out: ring.base(),
            out_count: plan.ring_rows,
        };
        shard.gpu.linears_norm_rope_rows(&[whole(&q_a, q_work.x.base(), work.qr.base()), whole(&kv, q_work.x.base(), work.kv.base())],
                                         n as u64, hp.width as u64, hp.q_rank as u64, work.qr.base(), &q_a_norm.buffer, hp.q_rank as u64,
                                         hp.norm_eps, work.qr.base(), &side)?;
        shard.linear(&name(layer, "attn_q_b"), work.qr.base(), n, work.q.base())?;
    } else if kv_rows == n {
        if n > 0 {
            // (an indexer layer's projection of the same rows with them: one FP16 cast of x for the three GEMMs, where each cast its own)
            let mut items = vec![whole(&q_a, q_work.x.base(), work.qr.base()), whole(&kv, q_work.x.base(), work.kv.base())];
            if early_proj {
                let proj = shard.dense(&name(layer, "indexer.proj"))?;
                items.push(whole(&proj, q_work.x.base(), work.index_w.base()));
            }
            shard.gpu.linears(&items, n as u64, 0, 0, &scratch)?;
        }
    } else {
        shard.gpu.linears(&[whole(&kv, kv_work.x.base(), work.kv.base())], kv_rows as u64, 0, 0, &scratch)?;
        if n > 0 {
            shard.gpu.linears(&[whole(&q_a, q_work.x.base(), work.qr.base())], n as u64, 0, 0, &scratch)?;
        }
    }
    if !fused && !fused_rows {
        if n > 0 {
            shard.norm(&name(layer, "attn_q_a_norm"), work.qr.base(), n, hp.q_rank, hp.norm_eps)?;
            shard.linear(&name(layer, "attn_q_b"), work.qr.base(), n, work.q.base())?;
        }
        if kv_rows > 0 {
            let kv_norm = shard.dense(&name(layer, "attn_kv_a_norm"))?;
            shard.gpu.norm_rope(work.kv.base(), &kv_norm.buffer, kv_rows as u64, dim as u64, hp.norm_eps,
                                Some((rope, &kv_work.positions, &freqs)), Some(kv_work.ring_rows.base()), ring.base(), plan.ring_rows)?;
        }
    }
    let mut compressed = None;
    if let Some(c) = plan.compressed {
        if let Some((ratio, tail, first_group)) = plan.appended {
            compress(shard, work, hp, layer, plan.rows, freqs, ratio, tail, first_group, plan.saves, plan.capture)?;
        }
        if c.index_source == layer && plan.groups > 0 && n > 0 {
            let keys = shard.sources[&c.kv_source].keys;
            shard.linear(&name(layer, "indexer.attn_q_b"), normed_q.base(), n, work.index_q.base())?;
            // index_q rotated as the scores read it, and each row's top groups, in one launch (a decode
            // row's with the indexer's projection of x into its weights too)
            let scale = 1.0 / ((hp.index_dim as f32).sqrt() * (hp.index_heads as f32).sqrt());
            let chosen = q_work.chosen[&layer];
            let rotation = (rope, &q_work.positions, &freqs);
            // The two-level indexer (the reference's): the candidate source's scores pick each row's
            // candidate blocks, and a later indexer chooses among their groups only. While a row's groups
            // fit in its candidate blocks every one of them is a candidate: then neither is needed.
            let two_level = hp.candidates.filter(|&(_, blocks, block)| plan.groups > blocks * block);
            let within = two_level.filter(|&(source, _, _)| source < layer)
                .map(|(_, blocks, block)| (q_work.candidates.base().cast_const(), blocks as u64, block as u64));
            if n == 1 {
                let proj = shard.dense(&name(layer, "indexer.proj"))?;
                if proj.dims[1] != hp.index_heads {
                    return Err(format!("layer {layer}'s indexer projection has {} rows for {} heads", proj.dims[1], hp.index_heads));
                }
                shard.gpu.index_select_proj((&proj.buffer, proj.kind, proj.dims[0] as u64), q_work.x.base(), work.index_q.base(), state_tagged(&keys),
                                            work.index_w.base(), q_work.visible[c.ratio].base(), plan.groups as u64, hp.index_heads as u64,
                                            hp.index_dim as u64, scale, rotation, work.scores.base(), hp.index_top_k as u64, chosen.base(),
                                            within)?;
            } else {
                if !early_proj {
                    shard.linear(&name(layer, "indexer.proj"), q_work.x.base(), n, work.index_w.base())?;
                }
                shard.gpu.index_select(work.index_q.base(), state_tagged(&keys), work.index_w.base(), q_work.visible[c.ratio].base(), n as u64,
                                       plan.groups as u64, hp.index_heads as u64, hp.index_dim as u64, scale, rotation, work.scores.base(),
                                       hp.index_top_k as u64, chosen.base(), within)?;
            }
            if let Some((_, blocks, block)) = two_level.filter(|&(source, _, _)| source == layer) {
                shard.gpu.index_candidates(work.scores.base(), q_work.visible[c.ratio].base(), n as u64, plan.groups as u64, blocks as u64,
                                           block as u64, q_work.candidates.base(), &scratch)?;
            }
        }
        if plan.groups > 0 {
            compressed = Some((shard.sources[&c.kv_source].rows, plan.groups, q_work.chosen[&c.index_source]));
        }
    }
    if n == 0 {
        return Ok(());
    }
    let sinks = shard.dense(&name(layer, "attn_sinks"))?;
    shard.gpu.sparse_attention(work.q.base(), ring.base(), plan.ring_rows, q_work.positions.base(), hp.window as u64,
                               compressed.map(|(rows, groups, _)| (state_tagged(&rows) as P, groups as u64)),
                               compressed.map(|(_, _, chosen)| (chosen.base() as P, hp.index_top_k as u64)), sinks.buffer.base(),
                               n as u64, heads as u64, dim as u64, 1.0 / (dim as f32).sqrt(), Some((rope, &freqs)), Some(&scratch),
                               work.attended.base())?;
    // wo_a is block-diagonal: group g projects its heads' slice alone.
    let wo_a = shard.dense(&name(layer, "attn_output_a"))?;
    let group_width = hp.heads * dim / hp.out_groups;
    let projections: Vec<Linear> = (0..groups).map(|g| Linear {
        weights: wo_a.buffer, kind: wo_a.kind, rows: hp.out_rank as u64, cols: wo_a.dims[0] as u64, first_row: (g * hp.out_rank) as u64,
        input: work.attended.at(g * group_width) as P, output: work.low.at(g * hp.out_rank),
    }).collect();
    shard.gpu.linears(&projections, n as u64, (heads * dim) as u64, (groups * hp.out_rank) as u64, &scratch)?;
    if link {
        return shard.linear_send(ATTENTION, &name(layer, "attn_output_b"), work.low.base(), n, target);
    }
    shard.linear(&name(layer, "attn_output_b"), work.low.base(), n, target)
}

/// Per-slot descriptor for [`batch_attention_ops`].
pub(super) struct BatchSlotAttention {
    pub(super) slot: usize,
    pub(super) row_off: usize,
    pub(super) rows: usize,
    /// `(ratio, tail, first_group)` when `layer` is a kv source for this slot.
    pub(super) appended: Option<(usize, usize, usize)>,
    /// Total compressed groups visible through the end of this slot's slice.
    pub(super) groups: usize,
    /// Save compressor rows into this slot's `pass_kv` / `pass_gate` (for rewind or `VOID_PASS` retry).
    pub(super) saves: bool,
}

/// E2 batched attention across 2+ S1 slots packed into `work[0..total_n]`:
/// 1. Shared projections (`q_a`, `kv`, optional `indexer.proj`, `attn_q_a_norm`, `attn_q_b`, optional `indexer.attn_q_b`)
///    over all `total_n` rows.
/// 2. Strict per-slot serial sequence (`arm(n_i)` -> KV `norm_rope` -> `compress_source` -> `index_select`/`index_candidates`
///    -> `sparse_attention`) using explicit per-slot offsets for `kv`, `q`, `attended`, `index_q`, `index_w` (`scores` at base 0).
/// 3. Shared output projections (`wo_a`, `wo_b`) over all `total_n` rows.
#[allow(clippy::too_many_arguments)]
pub(super) fn batch_attention_ops(
    shard: &mut Shard,
    work: &Work,
    hp: &Hparams,
    layer: usize,
    parts: usize,
    total_n: usize,
    active_slot: usize,
    ring_rows: u64,
    slots: &[BatchSlotAttention],
    target: M,
) -> Result<()> {
    let (heads, dim, rope) = (hp.heads / parts, hp.head_dim, hp.rope_dims as u64);
    let groups_out = hp.out_groups / parts;
    let compressed_meta = hp.layers[layer].compressed;
    let freqs = if compressed_meta.is_some() { shard.compressed_rope } else { shard.plain };
    let scratch = shard.active_scratch();
    let whole = |weight: &Dense, input: M, output: M| Linear {
        weights: weight.buffer, kind: weight.kind, rows: weight.dims[1] as u64, cols: weight.dims[0] as u64, first_row: 0,
        input: input as P, output,
    };
    let any_index_groups = compressed_meta.is_some_and(|c| c.index_source == layer)
        && slots.iter().any(|s| s.groups > 0);

    // 1. Shared projections across all `total_n` rows.
    let (q_a, kv) = (shard.dense(&name(layer, "attn_q_a"))?, shard.dense(&name(layer, "attn_kv"))?);
    let mut items = vec![whole(&q_a, work.x.base(), work.qr.base()), whole(&kv, work.x.base(), work.kv.base())];
    if any_index_groups {
        let proj = shard.dense(&name(layer, "indexer.proj"))?;
        items.push(whole(&proj, work.x.base(), work.index_w.base()));
    }
    shard.gpu.linears(&items, total_n as u64, hp.width as u64, 0, &scratch)?;
    shard.norm(&name(layer, "attn_q_a_norm"), work.qr.base(), total_n, hp.q_rank, hp.norm_eps)?;
    shard.linear(&name(layer, "attn_q_b"), work.qr.base(), total_n, work.q.base())?;
    if any_index_groups {
        shard.linear(&name(layer, "indexer.attn_q_b"), work.qr.base(), total_n, work.index_q.base())?;
    }

    // 2. Per-slot serial state updates + attention (strict invariant: arm -> KV norm_rope -> compress -> index -> attention).
    let kv_norm = shard.dense(&name(layer, "attn_kv_a_norm"))?;
    let sinks = shard.dense(&name(layer, "attn_sinks"))?;
    let scale = 1.0 / ((hp.index_dim as f32).sqrt() * (hp.index_heads as f32).sqrt());
    let attn_scale = 1.0 / (dim as f32).sqrt();
    for s in slots {
        let off = s.row_off;
        let n_i = s.rows;
        let slot_work = work.view(off);
        // Explicit per-slot offsets for buffers that `Work::view` keeps at base 0 (P0-1).
        let slot_kv = work.kv.at(off * dim);
        let slot_q = work.q.at(off * heads * dim);
        let slot_attended = work.attended.at(off * heads * dim);
        let slot_index_q = work.index_q.at(off * hp.index_heads * hp.index_dim);
        let slot_index_w = work.index_w.at(off * hp.index_heads);

        let slot_ring = if s.slot == active_slot {
            shard.rings[&layer]
        } else {
            shard.inactive_slots[s.slot]
                .as_ref()
                .ok_or("DS41 E2 batch target S1 shard slot missing")?
                .rings[&layer]
        };
        let slot_source_for = |shard: &Shard, src_layer: usize| -> Result<SourceRows> {
            let map = if s.slot == active_slot {
                &shard.sources
            } else {
                &shard.inactive_slots[s.slot]
                    .as_ref()
                    .ok_or("DS41 E2 batch target S1 shard slot missing")?
                    .sources
            };
            map.get(&src_layer)
                .copied()
                .ok_or_else(|| format!("DS41 E2 missing kv source layer {src_layer} on slot {}", s.slot).into())
        };

        shard.gpu.attention_turns_arm(if rope > 0 { n_i as u64 } else { 0 })?;
        shard.gpu.norm_rope(
            slot_kv,
            &kv_norm.buffer,
            n_i as u64,
            dim as u64,
            hp.norm_eps,
            Some((rope, &slot_work.positions, &freqs)),
            Some(slot_work.ring_rows.base()),
            slot_ring.base(),
            ring_rows,
        )?;

        let mut compressed = None;
        if let Some(c) = compressed_meta {
            if let Some((ratio, tail, first_group)) = s.appended {
                let src = slot_source_for(shard, layer)?;
                compress_source(shard, &slot_work, src, hp, layer, n_i, freqs, ratio, tail, first_group, s.saves, None)?;
            }
            if c.index_source == layer && s.groups > 0 {
                let keys = slot_source_for(shard, c.kv_source)?.keys;
                let chosen = slot_work.chosen[&layer];
                let rotation = (rope, &slot_work.positions, &freqs);
                let two_level = hp.candidates.filter(|&(_, blocks, block)| s.groups > blocks * block);
                let within = two_level
                    .filter(|&(source, _, _)| source < layer)
                    .map(|(_, blocks, block)| (slot_work.candidates.base().cast_const(), blocks as u64, block as u64));
                shard.gpu.index_select(
                    slot_index_q,
                    state_tagged(&keys),
                    slot_index_w,
                    slot_work.visible[c.ratio].base(),
                    n_i as u64,
                    s.groups as u64,
                    hp.index_heads as u64,
                    hp.index_dim as u64,
                    scale,
                    rotation,
                    work.scores.base(),
                    hp.index_top_k as u64,
                    chosen.base(),
                    within,
                )?;
                if let Some((_, blocks, block)) = two_level.filter(|&(source, _, _)| source == layer) {
                    shard.gpu.index_candidates(
                        work.scores.base(),
                        slot_work.visible[c.ratio].base(),
                        n_i as u64,
                        s.groups as u64,
                        blocks as u64,
                        block as u64,
                        slot_work.candidates.base(),
                        &scratch,
                    )?;
                }
            }
            if s.groups > 0 {
                let rows = slot_source_for(shard, c.kv_source)?.rows;
                compressed = Some((rows, s.groups, slot_work.chosen[&c.index_source]));
            }
        }

        shard.gpu.sparse_attention(
            slot_q,
            slot_ring.base(),
            ring_rows,
            slot_work.positions.base(),
            hp.window as u64,
            compressed.map(|(rows, groups, _)| (state_tagged(&rows) as P, groups as u64)),
            compressed.map(|(_, _, chosen)| (chosen.base() as P, hp.index_top_k as u64)),
            sinks.buffer.base(),
            n_i as u64,
            heads as u64,
            dim as u64,
            attn_scale,
            Some((rope, &freqs)),
            Some(&scratch),
            slot_attended,
        )?;
    }

    // 3. Shared output projections across all `total_n` rows.
    let wo_a = shard.dense(&name(layer, "attn_output_a"))?;
    let group_width = hp.heads * dim / hp.out_groups;
    let projections: Vec<Linear> = (0..groups_out)
        .map(|g| Linear {
            weights: wo_a.buffer,
            kind: wo_a.kind,
            rows: hp.out_rank as u64,
            cols: wo_a.dims[0] as u64,
            first_row: (g * hp.out_rank) as u64,
            input: work.attended.at(g * group_width) as P,
            output: work.low.at(g * hp.out_rank),
        })
        .collect();
    shard.gpu.linears(&projections, total_n as u64, (heads * dim) as u64, (groups_out * hp.out_rank) as u64, &scratch)?;
    shard.linear(&name(layer, "attn_output_b"), work.low.base(), total_n, target)
}

/// With a feature tap (a drafter beside the engine), a tapped layer's input after its hyper-connections
/// (Engram applied, before attention) into the tap: the mean of each row's hc copies, for the
/// pass's last [`TAP_ROWS`] rows (`n` rows; this batch's `rows` from row `first`). Only the tap
/// is written: the layer's results are those without it.
pub(super) fn tap_features(shard: &mut Shard, work: &Work, hp: &Hparams, layer: usize, first: usize, rows: usize, n: usize) -> Result<()> {
    let (Some(tap), Some(slot)) = (shard.tap, TAP_LAYERS.iter().position(|&tapped| tapped == layer)) else { return Ok(()) };
    let keep = n.saturating_sub(TAP_ROWS);
    if first + rows <= keep {
        return Ok(());
    }
    let (w, skip) = (hp.width, keep.saturating_sub(first));
    let stride = TAP_LAYERS.len() * w;
    shard.gpu.hc_mean(work.stream.base(), rows as u64, hp.hc as u64, w as u64, skip as u64, tap.at((first + skip - keep) * stride),
                      stride as u64, (slot * w) as u64)
}

/// A layer's router on a device (every device routes alike); with `predict`, also the next
/// layer's router on this layer's input, its best PREDICTED experts after the routes in `ids`.
pub(super) fn router_ops(shard: &mut Shard, work: &Work, hp: &Hparams, layer: usize, n: usize, predict: bool, publish: bool) -> Result<()> {
    let k = hp.experts_used;
    let gating = match hp.gating { Gating::Softmax => 0, Gating::Sigmoid => 1, Gating::SqrtSoftplus => 2 };
    // (the router and its routes in one launch where it can)
    let router = shard.dense(&name(layer, "ffn_gate_inp"))?;
    let bias = shard.dense(&format!("blk.{layer}.exp_probs_b.bias"))?;
    let scratch = shard.active_scratch();
    if publish {
        // (the routes also to the device's route mailbox: Engine::take_routes)
        shard.gpu.linear_route_published(&router.buffer, router.kind, router.dims[1] as u64, router.dims[0] as u64, work.x.base(),
                                         n as u64, work.router.base(), Some(bias.buffer.base()), k as u64, gating, hp.route_normalize,
                                         hp.route_scale, work.ids.base(), work.weights.base(), &scratch)?;
    } else {
        shard.gpu.linear_route(&router.buffer, router.kind, router.dims[1] as u64, router.dims[0] as u64, work.x.base(), n as u64,
                               work.router.base(), Some(bias.buffer.base()), k as u64, gating, hp.route_normalize, hp.route_scale,
                               work.ids.base(), work.weights.base(), &scratch)?;
    }
    if predict {
        let next_bias = shard.dense(&format!("blk.{}.exp_probs_b.bias", layer + 1))?;
        shard.linear(&name(layer + 1, "ffn_gate_inp"), work.x.base(), 1, work.router.at(hp.experts))?;
        shard.gpu.route(work.router.at(hp.experts), Some(next_bias.buffer.base()), 1, hp.experts as u64, PREDICTED as u64, gating,
                        hp.route_normalize, hp.route_scale, work.ids.at(k), work.route_weights.base())?;
    }
    Ok(())
}

/// Append this pass's complete groups of a kv source layer to a device's compressed rows and index
/// keys (from `first_group`, with `tail` rows of an incomplete group waiting); the rows of a still
/// incomplete group wait in its tail. With `save` (a pass that can be taken back) and groups of 2,
/// the compressor rows (the one waiting first) are kept for a rewind. The groups appended and the
/// rows left over. With `capture`, the compressor row there (the batch's tokens from 1) is kept as the one a pass ending at that
/// token would leave waiting ([`Engine::snapshot_captured_into`]).
#[allow(clippy::too_many_arguments)]
pub(super) fn compress(shard: &mut Shard, work: &Work, hp: &Hparams, layer: usize, n: usize, freqs: Buffer, ratio: usize, tail: usize,
            first_group: usize, save: bool, capture: Option<usize>) -> Result<(usize, usize)> {
    let source = shard.sources[&layer];
    compress_source(shard, work, source, hp, layer, n, freqs, ratio, tail, first_group, save, capture)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn compress_source(shard: &mut Shard, work: &Work, source: SourceRows, hp: &Hparams, layer: usize, n: usize, freqs: Buffer, ratio: usize,
            tail: usize, first_group: usize, save: bool, capture: Option<usize>) -> Result<(usize, usize)> {
    let dim = hp.head_dim;
    // rows 1..=n take this pass; row 0 the waiting one, when there is one
    // kv and gate read the same rows of x. One linears call rounds those rows to FP16 once.
    if ratio > 1 {
        let (kv, gate) = (shard.dense(&name(layer, "attn_compressor_kv"))?, shard.dense(&name(layer, "attn_compressor_gate"))?);
        let scratch = shard.active_scratch();
        let item = |weight: &Dense, output: M| Linear {
            weights: weight.buffer, kind: weight.kind, rows: weight.dims[1] as u64, cols: weight.dims[0] as u64, first_row: 0,
            input: work.x.base() as P, output,
        };
        shard.gpu.linears(&[item(&kv, work.pool_kv.at(dim)), item(&gate, work.pool_gate.at(dim))], n as u64, 0, 0, &scratch)?;
    } else {
        shard.linear(&name(layer, "attn_compressor_kv"), work.x.base(), n, work.pool_kv.at(dim))?;
    }
    let (rows, keys, tail_kv, tail_gate, pass_kv, pass_gate, mark_kv, mark_gate) = (
        source.rows, source.keys, source.tail_kv, source.tail_gate, source.pass_kv, source.pass_gate, source.mark_kv, source.mark_gate,
    );
    if tail > 0 {
        shard.gpu.gather(tail_kv.base(), 1, work.all_rows.base(), 1, dim as u64, work.pool_kv.base())?;
        shard.gpu.gather(tail_gate.base(), 1, work.all_rows.base(), 1, dim as u64, work.pool_gate.base())?;
    }
    if save && ratio > 1 {
        // (the next kv source's pass reuses the pool)
        let bytes = ((n + 1) * dim * 4) as u64;
        shard.gpu.copy(work.pool_kv.base() as P, pass_kv.base(), bytes)?;
        shard.gpu.copy(work.pool_gate.base() as P, pass_gate.base(), bytes)?;
    }
    if let Some(row) = capture.filter(|_| ratio > 1) {
        shard.gpu.copy(work.pool_kv.at(row * dim) as P, mark_kv.base(), (dim * 4) as u64)?;
        shard.gpu.copy(work.pool_gate.at(row * dim) as P, mark_gate.base(), (dim * 4) as u64)?;
    }
    let first_row = 1 - tail;
    let groups = (tail + n) / ratio;
    let left = (tail + n) % ratio;
    if groups > 0 {
        // (formed in F32, the indexer's keys from the rows before their rope, then both rounded into the state)
        let staging = shard.staging.ok_or("no staging for a kv source's rows")?;
        let target = staging.base();
        shard.gpu.compress(work.pool_kv.at(first_row * dim), (ratio > 1).then(|| work.pool_gate.at(first_row * dim) as P),
                           groups as u64, ratio as u64, dim as u64, target)?;
        shard.norm(&name(layer, "attn_compressor_norm"), target, groups, dim, hp.norm_eps)?;
        let key_target = staging.at(groups * dim);
        let weight = shard.dense(&name(layer, "indexer.attn_k"))?;
        let scratch = shard.active_scratch();
        shard.gpu.linear(&weight.buffer, weight.kind, weight.dims[1] as u64, weight.dims[0] as u64, 0, target, 0, groups as u64,
                         key_target, 0, &scratch)?;
        let starts: Vec<i32> = (first_group..first_group + groups).map(|g| (g * ratio) as i32).collect();
        shard.gpu.write_buffer(&work.group_positions, 0, &starts)?;
        let key_norm = shard.dense(&name(layer, "indexer.k_norm"))?;
        shard.gpu.norm_rope(key_target, &key_norm.buffer, groups as u64, hp.index_dim as u64, hp.norm_eps,
                            Some((hp.rope_dims as u64, &work.group_positions, &freqs)), None, key_target, groups as u64)?;
        shard.gpu.rope(target, groups as u64, 1, dim as u64, hp.rope_dims as u64, &work.group_positions, &freqs, false)?;
        shard.gpu.to_bf16(target, (groups * dim) as u64, halves_at(&rows, first_group * dim))?;
        shard.gpu.to_bf16(key_target, (groups * hp.index_dim) as u64, halves_at(&keys, first_group * hp.index_dim))?;
    }
    if left > 0 {
        let last = first_row + groups * ratio;
        shard.gpu.gather(work.pool_kv.at(last * dim), 1, work.all_rows.base(), 1, dim as u64, tail_kv.base())?;
        shard.gpu.gather(work.pool_gate.at(last * dim), 1, work.all_rows.base(), 1, dim as u64, tail_gate.base())?;
    }
    Ok((groups, left))
}

/// Whether an engine over several devices divides this resident tensor among them (each holds its
/// part: of the head and the attention's q_b, sinks and output its heads' or groups', of a shared
/// expert its rows); every other resident tensor is whole on each device (the indexer's among
/// them: its q_b is not the attention's).
pub fn divided(name: &str) -> bool {
    match name.strip_prefix("blk.").and_then(|rest| rest.split_once('.')) {
        Some((_, role)) => ["attn_q_b", "attn_sinks", "attn_output_a", "attn_output_b", "ffn_gate_shexp", "ffn_up_shexp",
                            "ffn_down_shexp"].iter().any(|divided| role.strip_suffix(".weight") == Some(divided)),
        None => name == "output.weight",
    }
}

/// The rows the attention of a pass runs at a time when a pass takes many (a server's prefill):
/// each batch expands the attention's weights for its GEMMs once (an 8K pass on two GPUs: 64 rows
/// 32 s, 256 rows 26 s, 512 rows 25 s), and its scores take a row of the context each.
pub const ATTENTION_ROWS: usize = 256;

/// The least spare VRAM worth a region of its own, and the unit it is lent in.
pub(super) const SPARE_LEAST: u64 = 64 << 20;
pub(super) const SPARE_UNIT: u64 = 16 << 20;
/// The budget lending leaves for what a request allocates after the first passes (a 4 MiB buffer of a 528-token request, with
/// DSpark's experts 48/28/16 a stage on UD-IQ1_M at --vram 30, found 1.9 MiB of its budget left: lending had taken the rest).
pub(super) const SPARE_BUDGET_KEEP: u64 = 128 << 20;

/// The VRAM a device can lend its expert store ([`Engine::lend_spare`]): what its card has `free`
/// beyond `keep`, and what its budget has left of `allocated` beyond [`SPARE_BUDGET_KEEP`], in whole
/// units; none under [`SPARE_LEAST`].
pub(super) fn spare_bytes(free: u64, keep: u64, allocated: u64, budget: u64) -> u64 {
    let bytes = free.saturating_sub(keep).min(budget.saturating_sub(allocated).saturating_sub(SPARE_BUDGET_KEEP)) / SPARE_UNIT * SPARE_UNIT;
    if bytes < SPARE_LEAST { 0 } else { bytes }
}

/// The bytes a device's buffers of every row take per row of a pass (see [`Settings::rows`]), on
/// an engine of `parts` devices over `layers`: as `Shard::new` allocates them.
pub fn pass_row_bytes(hp: &Hparams, parts: usize, layers: std::ops::Range<usize>) -> u64 {
    let (hc, w, ff, k) = (hp.hc, hp.width, hp.expert_ff, hp.experts_used);
    let indexes = hp.layers.iter().enumerate().filter(|(layer, plan)| layers.contains(layer)
                                                                          && plan.compressed.is_some_and(|c| c.index_source == *layer)).count();
    let split = usize::from(parts > 1);
    // the stream twice, its coefficients, x, out, an expert's input and output rows, the parts,
    // positions and visible counts, selections, routes, gate, up and the activations (and their sum)
    // (and the grouped WMMA kernels' FP16 input row, products and summed activations: w / 2 + ff)
    let values = 2 * hc * w + 6 * hc + 2 * hc * hc + 4 * w + 2 * split * w + 5 + indexes * hp.index_top_k + 4 * k + (3 + split) * ff
        + w / 2 + ff + candidate_blocks(hp, layers).unwrap_or(0);
    (values * 4) as u64
}

/// The candidate blocks a row keeps for the layers `layers` (the candidate source's indexer picks them
/// for the later ones): none without a candidate source there; an error when a later indexer there
/// would read them from another engine's.
pub(super) fn candidate_blocks(hp: &Hparams, layers: std::ops::Range<usize>) -> Result<usize> {
    let Some((source, blocks, _)) = hp.candidates else { return Ok(0) };
    let users = hp.layers.iter().enumerate().any(|(layer, plan)| layers.contains(&layer) && layer > source
                                                                 && plan.compressed.is_some_and(|c| c.index_source == layer));
    match (layers.contains(&source), users) {
        (true, _) => Ok(blocks),
        (false, false) => Ok(0),
        (false, true) => Err(format!("DeepSeek-V4.1 layers {layers:?} choose among layer {source}'s candidates, held by another engine")),
    }
}

/// One pass over engines that run consecutive layers (on their own devices): each hands the stream
/// to the next; the logits after the last token.
pub fn forward_split<T: Tensors>(engines: &mut [Engine<'_, T>], tokens: &[u32]) -> Result<Vec<f32>> {
    split_pass(engines, tokens, false)
}

/// [`Engine::verify`] over engines that run consecutive layers: the logits after each token.
pub fn verify_split<T: Tensors>(engines: &mut [Engine<'_, T>], tokens: &[u32]) -> Result<Vec<f32>> {
    split_pass(engines, tokens, true)
}

/// Fixed per-device work buffers allocated in [`Shard::new`] independent of `pass_row_bytes` and
/// `score_bytes` (attention Q/output, index queries, Engram buffers, HC workspace, expert products,
/// and logits head). Counted in placement so small-VRAM GPUs do not oversubscribe expert slots.
pub fn work_fixed_bytes(hp: &Hparams, batch: usize, parts: usize, has_head: bool) -> u64 {
    let b = batch.min(ATTENTION_ROWS);
    let parts = parts.max(1);
    let engram_dim = hp.engram.as_ref().map_or(1, |e| e.head_dim);
    let floats = b * hp.q_rank
        + hp.q_rank
        + 2 * b * hp.heads * hp.head_dim
        + b * hp.head_dim
        + b * hp.out_groups * hp.out_rank
        + 2 * (b + 1) * hp.head_dim
        + (b + 1)
        + b * hp.index_heads * hp.index_dim
        + b * hp.index_heads
        + (b + 1) * hp.experts
        + b
        + b * hp.engram_columns() * engram_dim
        + b * (hp.hc + 1) * hp.width
        + if has_head { VERIFY_ROWS * hp.vocabulary / parts + 1 } else { 1 }
        + b * hp.width.div_ceil(64) * ((2 + hp.hc) * hp.hc + 2)
        + b
        + if parts == 2 { b * hp.width } else { 0 }
        + (3 * SLOT_ROWS * (hp.experts_used + 1) + SLOT_ROWS * hp.experts_used) * hp.expert_ff;
    (floats as u64) * 4
}

pub(super) fn split_pass<T: Tensors>(engines: &mut [Engine<'_, T>], tokens: &[u32], verify: bool) -> Result<Vec<f32>> {
    for i in 0..engines.len().saturating_sub(1) {
        if verify { engines[i].verify_pass(tokens)? } else { engines[i].pass(tokens)? };
        let (done, rest) = engines.split_at_mut(i + 1);
        done[i].hand_over(&mut rest[0], tokens.len())?;
    }
    let last = engines.last_mut().ok_or("no DeepSeek-V4.1 engines")?;
    if verify { last.verify(tokens) } else { last.forward(tokens) }
}

impl Work {
    /// These buffers with those of every row but identity for a pass of `rows` laid out in
    /// `arena`, one after another from its start ([`RowShape::floats`]).
    pub(super) fn in_arena(&self, arena: Buffer, rows: usize, shape: &RowShape) -> Result<Work> {
        if shape.bytes(rows) > arena.bytes {
            return Err("a DeepSeek-V4.1 pass's rows exceed their arena".into());
        }
        let mut at = 0u64;
        let mut buffers = shape.floats(rows).into_iter().map(|floats| {
            let (start, bytes) = (at.next_multiple_of(256), (floats.max(1) * 4) as u64);
            at = start + bytes;
            arena.slice(start, bytes)
        });
        let mut next = || buffers.next().expect("a buffer of every row for each in RowShape::floats");
        // (fields are taken in the order written, as RowShape::floats lists them)
        Ok(Work {
            stream: next(), stream2: next(), pre_a: next(), post_a: next(), comb_a: next(), pre_f: [next(), next()], post_f: next(),
            comb_f: next(), x: next(), out: next(), parts: [next(), next()], positions: next(), ring_rows: next(),
            visible: [next(), next(), next()], chosen: self.chosen.keys().map(|&layer| (layer, next())).collect(), candidates: next(),
            ids: next(),
            weights: next(), route_rows: next(), route_weights: next(), xe: next(), gate: next(), up: next(), act: next(),
            act_sum: next(), y: next(), xh: next(), ph: next(), ah: next(), by_row: next(), ..self.clone()
        })
    }

    /// The buffers with those of every row starting at row `first` (the rest as they are).
    pub(super) fn view(&self, first: usize) -> Work {
        let (hc, w, k, top_k, blocks) = self.widths;
        let at = |buffer: Buffer, values: usize| {
            let offset = (first * values * 4) as u64;
            buffer.slice(offset.min(buffer.bytes), buffer.bytes.saturating_sub(offset))
        };
        Work {
            stream: at(self.stream, hc * w), stream2: at(self.stream2, hc * w), pre_a: at(self.pre_a, hc), post_a: at(self.post_a, hc),
            comb_a: at(self.comb_a, hc * hc), pre_f: self.pre_f.map(|buffer| at(buffer, hc)), post_f: at(self.post_f, hc),
            comb_f: at(self.comb_f, hc * hc), identity: at(self.identity, hc), x: at(self.x, w), out: at(self.out, w),
            parts: self.parts.map(|buffer| at(buffer, w)), positions: at(self.positions, 1), ring_rows: at(self.ring_rows, 1),
            visible: self.visible.map(|buffer| at(buffer, 1)),
            chosen: self.chosen.iter().map(|(&layer, &buffer)| (layer, at(buffer, top_k))).collect(),
            candidates: at(self.candidates, blocks), ids: at(self.ids, k),
            weights: at(self.weights, k), ..self.clone()
        }
    }
}
