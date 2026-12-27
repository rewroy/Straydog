//! Shared building blocks across on-demand model architectures (Muse-Glimmer, NemoChonk, and future models):
//! dense matrix descriptors & slicing/upload, sharded GPU Top-K / Top-K+Z readback & LSE merge,
//! bounds-checked binary snapshot readers/writers, GGUF sidecar discovery, and embedding+image splice.

use std::ffi::c_void;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use crate::arch::Tensors;
use crate::formats;
use crate::gpu::Backend;
use crate::ops::{Buffer, Linear};

pub type Result<T> = std::result::Result<T, String>;

/// Whether E2 continuous slot batching is enabled (`STRAYDOG_E2_BATCH=0` disables across all engines).
pub(crate) fn e2_batch_enabled() -> bool {
    std::env::var("STRAYDOG_E2_BATCH").map_or(true, |v| v.trim() != "0")
}

type P = *const c_void;
type M = *mut c_void;

/// A 2-D weight matrix resident on a GPU (or mapped host buffer).
#[derive(Clone, Copy)]
pub struct Dense {
    pub buffer: Buffer,
    pub kind: u32,
    pub rows: u64,
    pub cols: u64,
}

/// Convert a [`Dense`] descriptor into a [`Linear`] launch item.
pub fn as_linear(w: &Dense, input: P, output: M) -> Linear {
    Linear {
        weights: w.buffer,
        kind: w.kind,
        rows: w.rows,
        cols: w.cols,
        first_row: 0,
        input,
        output,
    }
}

/// Byte stride of one row of `cols` elements in GGUF quant `kind`.
pub fn row_bytes(kind: u32, cols: usize) -> Result<usize> {
    formats::matrix_bytes(kind, 1, cols)
        .ok_or_else(|| format!("unsupported GGUF format {kind} for width {cols}"))
}

/// Extract `(cols, rows)` from a 2-D GGUF tensor (allowing trailing singleton dims `[c, r, 1, 1]`).
pub fn dims_2d(tensor: &crate::arch::Tensor<'_>, name: &str) -> Result<(usize, usize)> {
    match tensor.dims[..] {
        [cols, rows] | [cols, rows, 1, 1] => Ok((cols, rows)),
        _ => Err(format!("{name}: expected 2D matrix, got {:?}", tensor.dims)),
    }
}

/// Upload raw bytes either to device VRAM or mapped pinned host memory.
pub fn upload_bytes_opt_host(gpu: &mut Backend, data: &[u8], host: bool) -> Result<Buffer> {
    if host {
        let buf = gpu.host_buffer(data.len() as u64)?;
        gpu.write_buffer(&buf, 0, data)?;
        Ok(buf)
    } else {
        gpu.upload_bytes(data)
    }
}

/// Upload a 1-D/small tensor as F32 to device VRAM, decoding from quantized/F16/BF16 if needed.
pub fn upload_f32_tensor(gpu: &mut Backend, tensor: &crate::arch::Tensor<'_>, name: &str) -> Result<Buffer> {
    if tensor.kind == 0 {
        return gpu.upload_bytes(tensor.data);
    }
    let mut vals = Vec::new();
    formats::decode_into(tensor.kind, tensor.data, &mut vals)
        .map_err(|e| format!("{name}: {e}"))?;
    let bytes: &[u8] = unsafe { std::slice::from_raw_parts(vals.as_ptr().cast(), vals.len() * 4) };
    gpu.upload_bytes(bytes)
}

/// Slice rows `row_first..row_first+row_count` from a 2-D GGUF tensor without copying.
pub fn slice_dense_rows<'a>(
    tensor: &'a crate::arch::Tensor<'a>,
    name: &str,
    row_first: usize,
    row_count: usize,
) -> Result<(&'a [u8], u32, u64, u64)> {
    let (cols, total_rows) = dims_2d(tensor, name)?;
    if row_first + row_count > total_rows {
        return Err(format!("{name}: row slice {row_first}..+{row_count} exceeds {total_rows}"));
    }
    let rb = row_bytes(tensor.kind, cols)?;
    let start = row_first * rb;
    let end = (row_first + row_count) * rb;
    Ok((&tensor.data[start..end], tensor.kind, row_count as u64, cols as u64))
}

/// Slice columns `col_first..col_first+col_count` from a 2-D GGUF tensor into a contiguous buffer.
pub fn slice_dense_cols(
    tensor: &crate::arch::Tensor<'_>,
    name: &str,
    col_first: usize,
    col_count: usize,
) -> Result<(Vec<u8>, u32, u64, u64)> {
    let (total_cols, rows) = dims_2d(tensor, name)?;
    if col_first + col_count > total_cols {
        return Err(format!("{name}: col slice {col_first}..+{col_count} exceeds {total_cols}"));
    }
    if col_first == 0 && col_count == total_cols {
        return Ok((tensor.data.to_vec(), tensor.kind, rows as u64, total_cols as u64));
    }
    let full_rb = row_bytes(tensor.kind, total_cols)?;
    let skip = row_bytes(tensor.kind, col_first)?;
    let take = row_bytes(tensor.kind, col_count)?;
    let mut packed = Vec::with_capacity(rows * take);
    for r in 0..rows {
        let base = r * full_rb + skip;
        packed.extend_from_slice(&tensor.data[base..base + take]);
    }
    Ok((packed, tensor.kind, rows as u64, col_count as u64))
}

/// Upload a row slice of a 2-D GGUF tensor to VRAM (or mapped host memory when `host` is true).
pub fn upload_dense_rows(
    gpu: &mut Backend,
    tensor: &crate::arch::Tensor<'_>,
    name: &str,
    row_first: usize,
    row_count: usize,
    host: bool,
) -> Result<Dense> {
    let (slice, kind, rows, cols) = slice_dense_rows(tensor, name, row_first, row_count)?;
    let buffer = upload_bytes_opt_host(gpu, slice, host)?;
    Ok(Dense { buffer, kind, rows, cols })
}

/// Upload a column slice of a 2-D GGUF tensor to VRAM (or mapped host memory when `host` is true).
pub fn upload_dense_cols(
    gpu: &mut Backend,
    tensor: &crate::arch::Tensor<'_>,
    name: &str,
    col_first: usize,
    col_count: usize,
    host: bool,
) -> Result<Dense> {
    let (total_cols, rows) = dims_2d(tensor, name)?;
    if col_first + col_count > total_cols {
        return Err(format!("{name}: col slice {col_first}..+{col_count} exceeds {total_cols}"));
    }
    if col_first == 0 && col_count == total_cols {
        let buffer = upload_bytes_opt_host(gpu, tensor.data, host)?;
        return Ok(Dense { buffer, kind: tensor.kind, rows: rows as u64, cols: total_cols as u64 });
    }
    let (packed, kind, rows, cols) = slice_dense_cols(tensor, name, col_first, col_count)?;
    let buffer = upload_bytes_opt_host(gpu, &packed, host)?;
    Ok(Dense { buffer, kind, rows, cols })
}

/// Decode `tokens` from `token_embd.weight` without image splicing.
pub fn decode_embeddings<T: Tensors>(tensors: &T, width: usize, tokens: &[u32]) -> Result<Vec<f32>> {
    decode_embeddings_with_images(tensors, width, &[], tokens, 0).map(|(rows, _)| rows)
}

/// Decode `tokens` from `token_embd.weight` and splice any matching vision image spans starting at `pos0`.
/// Returns `(flat_f32_embeddings, spliced_any_image)`.
pub fn decode_embeddings_with_images<T: Tensors>(
    tensors: &T,
    width: usize,
    images: &[(usize, Arc<Vec<f32>>)],
    tokens: &[u32],
    pos0: usize,
) -> Result<(Vec<f32>, bool)> {
    let embed = tensors.tensor("token_embd.weight")?;
    let rb = row_bytes(embed.kind, width)?;
    let mut out = vec![0.0f32; tokens.len() * width];
    let mut used_image = false;
    for (i, &tok) in tokens.iter().enumerate() {
        let pos = pos0 + i;
        let dst = &mut out[i * width..(i + 1) * width];
        let mut spliced = false;
        for (start, rows) in images {
            let count = rows.len() / width;
            if pos >= *start && pos < start + count {
                let row_idx = pos - *start;
                dst.copy_from_slice(&rows[row_idx * width..(row_idx + 1) * width]);
                spliced = true;
                used_image = true;
                break;
            }
        }
        if !spliced {
            let start = tok as usize * rb;
            let row_data = embed
                .data
                .get(start..start + rb)
                .ok_or_else(|| format!("token id {tok} out of vocabulary range"))?;
            formats::decode_slice(embed.kind, row_data, dst)?;
        }
    }
    Ok((out, used_image))
}

/// Per-shard GPU references needed for sharded Top-K / Top-K+Z readback.
pub struct TopkShard<'a> {
    pub gpu: &'a mut Backend,
    pub logits: &'a Buffer,
    pub topk_scratch: &'a Buffer,
    pub topk_out: &'a Buffer,
    pub topk_host: &'a mut [u32],
    pub vocab_first: usize,
    pub vocab_rows: usize,
}

/// Optional softcap transformation (`v = softcap * tanh((v * scale) / softcap)`).
#[derive(Clone, Copy, Debug)]
pub struct LogitSoftcap {
    pub scale: f32,
    pub softcap: f32,
}

impl LogitSoftcap {
    pub const NONE: Self = Self { scale: 1.0, softcap: 0.0 };

    #[inline]
    pub fn apply(self, logit: f32) -> f32 {
        let mut v = logit * self.scale;
        if self.softcap > 0.0 {
            v = self.softcap * (v / self.softcap).tanh();
        }
        v
    }
}

/// Run GPU Top-K across vocabulary-sharded GPUs, read back asynchronously (with optional PartLink
/// status word), merge & sort per row, and optionally apply logit softcap.
/// Returns `(rows, part_failed)`.
pub fn read_sharded_topk(
    shards: &mut [TopkShard<'_>],
    n: usize,
    top_k: usize,
    check_part: bool,
    softcap: Option<LogitSoftcap>,
) -> Result<(Vec<Vec<(f32, u32)>>, bool)> {
    for shard in shards.iter_mut() {
        let k_shard = top_k.min(shard.vocab_rows);
        let status_off = n * k_shard * 2;
        shard.gpu.muse_topk_rows(
            shard.logits.base(),
            n as u64,
            shard.vocab_rows as u64,
            k_shard as u64,
            shard.vocab_first as u32,
            shard.topk_scratch,
            shard.topk_out.base(),
            shard.topk_out.at(n * k_shard),
        )?;
        let read_words = if check_part {
            shard.gpu.part_status(shard.topk_out.at(status_off))?;
            status_off + 1
        } else {
            status_off
        };
        shard.gpu.read_start(shard.topk_out, 0, (read_words * 4) as u64)?;
    }
    let mut rows: Vec<Vec<(f32, u32)>> = vec![Vec::with_capacity(top_k * shards.len()); n];
    let mut part_failed = false;
    for shard in shards.iter_mut() {
        let k_shard = top_k.min(shard.vocab_rows);
        let status_off = n * k_shard * 2;
        let words = status_off + usize::from(check_part);
        let pack = &mut shard.topk_host[..words];
        shard.gpu.read_finish(pack)?;
        if check_part && pack[status_off] != 0 {
            part_failed = true;
        }
        let ids_off = n * k_shard;
        for r in 0..n {
            for j in 0..k_shard {
                let id = pack[ids_off + r * k_shard + j];
                if id != u32::MAX {
                    rows[r].push((f32::from_bits(pack[r * k_shard + j]), id));
                }
            }
        }
    }
    if !part_failed {
        for row in &mut rows {
            row.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
            row.truncate(top_k);
            if let Some(sc) = softcap {
                for (logit, _) in row.iter_mut() {
                    *logit = sc.apply(*logit);
                }
            }
        }
    }
    Ok((rows, part_failed))
}

/// Run GPU Top-K + exact softmax partition sum `Z` across vocabulary-sharded GPUs, read back
/// asynchronously (with optional PartLink status word), merge & sort per row, and combine shard
/// partition sums using log-sum-exp rescaling.
/// Returns `(rows, totals, part_failed)`.
pub fn read_sharded_topk_z(
    shards: &mut [TopkShard<'_>],
    n: usize,
    top_k: usize,
    temperature: f64,
    check_part: bool,
    softcap: Option<LogitSoftcap>,
) -> Result<(Vec<Vec<(f32, u32)>>, Vec<f64>, bool)> {
    let inv_temp = (1.0 / temperature) as f32;
    let sc = softcap.unwrap_or(LogitSoftcap::NONE);
    for shard in shards.iter_mut() {
        let k_shard = top_k.min(shard.vocab_rows);
        let ids_off = n * k_shard;
        let z_off = ids_off * 2;
        let status_off = z_off + n;
        if softcap.is_some() {
            shard.gpu.muse_topk_rows_z_softcap(
                shard.logits.base(),
                n as u64,
                shard.vocab_rows as u64,
                k_shard as u64,
                shard.vocab_first as u32,
                inv_temp,
                sc.scale,
                sc.softcap,
                shard.topk_scratch,
                shard.topk_out.base(),
                shard.topk_out.at(ids_off),
                shard.topk_out.at(z_off),
            )?;
        } else {
            shard.gpu.muse_topk_rows_z(
                shard.logits.base(),
                n as u64,
                shard.vocab_rows as u64,
                k_shard as u64,
                shard.vocab_first as u32,
                inv_temp,
                shard.topk_scratch,
                shard.topk_out.base(),
                shard.topk_out.at(ids_off),
                shard.topk_out.at(z_off),
            )?;
        }
        let read_words = if check_part {
            shard.gpu.part_status(shard.topk_out.at(status_off))?;
            status_off + 1
        } else {
            status_off
        };
        shard.gpu.read_start(shard.topk_out, 0, (read_words * 4) as u64)?;
    }

    let mut rows: Vec<Vec<(f32, u32)>> = vec![Vec::with_capacity(top_k * shards.len()); n];
    let mut shard_mz: Vec<Vec<(f32, f32)>> = vec![Vec::with_capacity(shards.len()); n];
    let mut part_failed = false;
    for shard in shards.iter_mut() {
        let k_shard = top_k.min(shard.vocab_rows);
        let ids_off = n * k_shard;
        let z_off = ids_off * 2;
        let status_off = z_off + n;
        let words = status_off + usize::from(check_part);
        let pack = &mut shard.topk_host[..words];
        shard.gpu.read_finish(pack)?;
        if check_part && pack[status_off] != 0 {
            part_failed = true;
        }
        for r in 0..n {
            shard_mz[r].push((f32::from_bits(pack[r * k_shard]), f32::from_bits(pack[z_off + r])));
            for j in 0..k_shard {
                let id = pack[ids_off + r * k_shard + j];
                if id != u32::MAX {
                    rows[r].push((f32::from_bits(pack[r * k_shard + j]), id));
                }
            }
        }
    }
    let mut totals = vec![0.0f64; n];
    if !part_failed {
        for r in 0..n {
            rows[r].sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
            rows[r].truncate(top_k);
            let m_global = rows[r].first().map_or(f32::NEG_INFINITY, |&(v, _)| v);
            let mut total_z = 0.0f64;
            for &(m_s, z_s) in &shard_mz[r] {
                if !z_s.is_finite() || !m_s.is_finite() {
                    total_z = f64::NAN;
                    break;
                }
                if m_global.is_finite() {
                    total_z += f64::from(z_s) * ((f64::from(m_s) - f64::from(m_global)) / temperature).exp();
                }
            }
            totals[r] = total_z;
        }
    }
    Ok((rows, totals, part_failed))
}

/// Per-slot Top-K / Top-P readback specification within a batched multi-slot verify pass (P0-4).
#[derive(Clone, Copy, Debug)]
pub struct BatchTopkSlice {
    pub row_off: usize,
    pub rows: usize,
    pub top_k: usize,
    /// `Some(T)` runs GPU partition-sum `Z` with `inv_temp = 1/T`; `None` runs plain Top-K.
    pub temperature: Option<f64>,
}

/// Merged per-slot result from [`read_sharded_topk_batch`].
pub struct BatchTopkResult {
    pub rows: Vec<Vec<(f32, u32)>>,
    pub totals: Option<Vec<f64>>,
}

/// Run per-slot GPU Top-K / Top-K+Z across vocabulary-sharded GPUs in a SINGLE packed readback
/// with per-slot temperature and a single fixed-tail `part_status` word (never overwriting logits, P0-4).
pub fn read_sharded_topk_batch(
    shards: &mut [TopkShard<'_>],
    slices: &[BatchTopkSlice],
    check_part: bool,
    softcap: Option<LogitSoftcap>,
) -> Result<(Vec<BatchTopkResult>, bool)> {
    let sc = softcap.unwrap_or(LogitSoftcap::NONE);
    let mut shard_layouts: Vec<(Vec<(usize, usize, usize, Option<usize>)>, usize)> = Vec::with_capacity(shards.len());
    for shard in shards.iter_mut() {
        let mut cursor = 0usize;
        let mut layout = Vec::with_capacity(slices.len());
        for sl in slices {
            let k_shard = sl.top_k.min(shard.vocab_rows);
            let vals_off = cursor;
            let ids_off = vals_off + sl.rows * k_shard;
            let (z_off, next_cursor) = if sl.temperature.is_some() {
                let z = ids_off + sl.rows * k_shard;
                (Some(z), z + sl.rows)
            } else {
                (None, ids_off + sl.rows * k_shard)
            };
            let logits_ptr = shard.logits.at(sl.row_off * shard.vocab_rows);
            if let Some(temp) = sl.temperature {
                let inv_temp = (1.0 / temp) as f32;
                let z_at = z_off.unwrap();
                if softcap.is_some() {
                    shard.gpu.muse_topk_rows_z_softcap(
                        logits_ptr,
                        sl.rows as u64,
                        shard.vocab_rows as u64,
                        k_shard as u64,
                        shard.vocab_first as u32,
                        inv_temp,
                        sc.scale,
                        sc.softcap,
                        shard.topk_scratch,
                        shard.topk_out.at(vals_off),
                        shard.topk_out.at(ids_off),
                        shard.topk_out.at(z_at),
                    )?;
                } else {
                    shard.gpu.muse_topk_rows_z(
                        logits_ptr,
                        sl.rows as u64,
                        shard.vocab_rows as u64,
                        k_shard as u64,
                        shard.vocab_first as u32,
                        inv_temp,
                        shard.topk_scratch,
                        shard.topk_out.at(vals_off),
                        shard.topk_out.at(ids_off),
                        shard.topk_out.at(z_at),
                    )?;
                }
            } else {
                shard.gpu.muse_topk_rows(
                    logits_ptr,
                    sl.rows as u64,
                    shard.vocab_rows as u64,
                    k_shard as u64,
                    shard.vocab_first as u32,
                    shard.topk_scratch,
                    shard.topk_out.at(vals_off),
                    shard.topk_out.at(ids_off),
                )?;
            }
            layout.push((k_shard, vals_off, ids_off, z_off));
            cursor = next_cursor;
        }
        let status_off = cursor;
        let read_words = if check_part {
            shard.gpu.part_status(shard.topk_out.at(status_off))?;
            status_off + 1
        } else {
            status_off
        };
        if read_words > shard.topk_host.len() {
            return Err(format!(
                "batched topk readback {read_words} words exceeds host buffer {}",
                shard.topk_host.len()
            ));
        }
        if read_words > 0 {
            shard.gpu.read_start(shard.topk_out, 0, (read_words * 4) as u64)?;
        }
        shard_layouts.push((layout, status_off));
    }

    let mut per_slice_rows: Vec<Vec<Vec<(f32, u32)>>> = slices
        .iter()
        .map(|sl| vec![Vec::with_capacity(sl.top_k * shards.len()); sl.rows])
        .collect();
    let mut per_slice_mz: Vec<Vec<Vec<(f32, f32)>>> = slices
        .iter()
        .map(|sl| {
            if sl.temperature.is_some() {
                vec![Vec::with_capacity(shards.len()); sl.rows]
            } else {
                Vec::new()
            }
        })
        .collect();
    let mut part_failed = false;

    for (shard, (layout, status_off)) in shards.iter_mut().zip(&shard_layouts) {
        let words = *status_off + usize::from(check_part);
        if words == 0 {
            continue;
        }
        let pack = &mut shard.topk_host[..words];
        shard.gpu.read_finish(pack)?;
        if check_part && pack[*status_off] != 0 {
            part_failed = true;
        }
        for (si, (sl, &(k_shard, vals_off, ids_off, z_off))) in slices.iter().zip(layout).enumerate() {
            for r in 0..sl.rows {
                if let Some(z_at) = z_off {
                    per_slice_mz[si][r].push((f32::from_bits(pack[vals_off + r * k_shard]), f32::from_bits(pack[z_at + r])));
                }
                for j in 0..k_shard {
                    let id = pack[ids_off + r * k_shard + j];
                    if id != u32::MAX {
                        per_slice_rows[si][r].push((f32::from_bits(pack[vals_off + r * k_shard + j]), id));
                    }
                }
            }
        }
    }

    let mut out = Vec::with_capacity(slices.len());
    for (si, sl) in slices.iter().enumerate() {
        let mut rows = std::mem::take(&mut per_slice_rows[si]);
        let totals = if let Some(temp) = sl.temperature {
            let mut totals = vec![0.0f64; sl.rows];
            if !part_failed {
                for r in 0..sl.rows {
                    rows[r].sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
                    rows[r].truncate(sl.top_k);
                    let m_global = rows[r].first().map_or(f32::NEG_INFINITY, |&(v, _)| v);
                    let mut total_z = 0.0f64;
                    for &(m_s, z_s) in &per_slice_mz[si][r] {
                        if !z_s.is_finite() || !m_s.is_finite() {
                            total_z = f64::NAN;
                            break;
                        }
                        if m_global.is_finite() {
                            total_z += f64::from(z_s) * ((f64::from(m_s) - f64::from(m_global)) / temp).exp();
                        }
                    }
                    totals[r] = total_z;
                }
            }
            Some(totals)
        } else {
            if !part_failed {
                for row in &mut rows {
                    row.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
                    row.truncate(sl.top_k);
                    if let Some(sc_val) = softcap {
                        for (logit, _) in row.iter_mut() {
                            *logit = sc_val.apply(*logit);
                        }
                    }
                }
            }
            None
        };
        out.push(BatchTopkResult { rows, totals });
    }
    Ok((out, part_failed))
}

/// Bounds-checked little-endian binary reader for snapshot deserialization.
pub struct BinReader<'a> {
    data: &'a [u8],
    pos: usize,
    label: &'static str,
}

impl<'a> BinReader<'a> {
    pub fn new(data: &'a [u8], label: &'static str) -> Self {
        Self { data, pos: 0, label }
    }

    pub fn read_bytes(&mut self, len: usize) -> Result<&'a [u8]> {
        let end = self
            .pos
            .checked_add(len)
            .filter(|&e| e <= self.data.len())
            .ok_or_else(|| format!("{} truncated", self.label))?;
        let slice = &self.data[self.pos..end];
        self.pos = end;
        Ok(slice)
    }

    pub fn read_u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.read_bytes(4)?.try_into().unwrap()))
    }

    pub fn read_u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.read_bytes(8)?.try_into().unwrap()))
    }

    pub fn read_usize(&mut self) -> Result<usize> {
        usize::try_from(self.read_u64()?).map_err(|_| format!("{} truncated", self.label))
    }

    /// Read a `u64` element count and verify `count * elem_min_bytes <= remaining` before allocating.
    pub fn read_count(&mut self, elem_min_bytes: usize) -> Result<usize> {
        let n = self.read_usize()?;
        let rem = self.data.len().saturating_sub(self.pos);
        if n.checked_mul(elem_min_bytes).is_none_or(|need| need > rem) {
            return Err(format!("{} truncated", self.label));
        }
        Ok(n)
    }

    pub fn read_len_prefixed(&mut self) -> Result<Vec<u8>> {
        let len = self.read_usize()?;
        Ok(self.read_bytes(len)?.to_vec())
    }

    pub fn remaining(&self) -> usize {
        self.data.len().saturating_sub(self.pos)
    }

    pub fn finish(&self) -> Result<()> {
        if self.pos != self.data.len() {
            return Err(format!("{} has trailing bytes", self.label));
        }
        Ok(())
    }
}

/// Generic GGUF sidecar discovery: handles an explicit file path, or searches `root`,
/// `root/<dir_prefix>*`, `../<dir_prefix>*`, `../<dir_prefix>`, and `root/..` in deterministic order.
/// When `prefer_largest` is true, prefers larger (higher-precision) GGUF files across all search dirs.
pub fn find_gguf_sidecar_in(
    root: &Path,
    dir_prefix: &str,
    prefer_largest: bool,
    validate: impl Fn(&Path) -> bool,
) -> Option<PathBuf> {
    if root.is_file() {
        return validate(root).then(|| root.to_path_buf());
    }
    let mut dirs = vec![root.to_path_buf()];
    let collect_matching_subdirs = |base: &Path| -> Vec<PathBuf> {
        let mut out: Vec<PathBuf> = std::fs::read_dir(base)
            .into_iter()
            .flatten()
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| {
                p.is_dir()
                    && p.file_name()
                        .and_then(|n| n.to_str())
                        .is_some_and(|n| n.to_ascii_lowercase().starts_with(dir_prefix))
            })
            .collect();
        out.sort();
        out
    };
    dirs.extend(collect_matching_subdirs(root));
    if let Some(parent) = root.parent() {
        let mut sib = collect_matching_subdirs(parent);
        // Probe `../<dir_prefix>` directly so sandboxed workers without read_dir on `parent` still find it.
        let direct = parent.join(dir_prefix);
        if direct.is_dir() && !sib.contains(&direct) {
            sib.push(direct);
            sib.sort();
        }
        dirs.extend(sib);
        dirs.push(parent.to_path_buf());
    }
    let mut candidates: Vec<PathBuf> = Vec::new();
    for dir in dirs {
        let Ok(entries) = std::fs::read_dir(&dir) else { continue };
        let mut paths: Vec<PathBuf> = entries
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.is_file() && p.extension().and_then(|e| e.to_str()) == Some("gguf"))
            .collect();
        paths.sort();
        for path in paths {
            if !candidates.contains(&path) {
                candidates.push(path);
            }
        }
    }
    if prefer_largest {
        candidates.sort_by(|a, b| {
            let sa = std::fs::metadata(a).map(|m| m.len()).unwrap_or(0);
            let sb = std::fs::metadata(b).map(|m| m.len()).unwrap_or(0);
            sb.cmp(&sa).then_with(|| a.cmp(b))
        });
    }
    candidates.into_iter().find(|path| validate(path))
}
