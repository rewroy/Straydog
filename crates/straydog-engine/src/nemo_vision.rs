//! Vision encoder for NemoChonk-Nano-95B-A7B-Preview (`clip.projector_type = "pixtral"`).
//!
//! Matches the 30-layer Pixtral-style ViT + 2x2 spatial PatchMerger + 2-layer GELU projector:
//! - Aspect-ratio preserving resize to multiples of 28px (`patch_size = 14`, `spatial_merge = 2`)
//!   with longest edge capped at 1,540px (`<= 55 x 55 = 3,025` merged visual tokens) using
//!   OpenCV-compatible float32 bicubic resampling (`a = -0.75`, no clipping).
//! - CLIP normalization `(rgb / 255.0 - mean) / std`.
//! - Conv2d patch embedding (`14x14x3 -> 2048`, no bias) + Pre-RMSNorm (`eps = 1e-5`).
//! - 30 ViT blocks: RMSNorm -> Q/K/V -> 2D interleaved-frequency RoPE (`pos_h` in `[0..64)` with
//!   even theta exponents, `pos_w` in `[64..128)` with odd theta exponents, `theta = 10000`) ->
//!   full bidirectional attention -> output proj -> residual -> RMSNorm -> SwiGLU FFN (`2048 -> 6144 -> 2048`,
//!   no biases) -> residual.
//! - Multimodal projector: `mm.input_norm` (RMSNorm) -> 2x2 channel-outer spatial merge (`8192`) ->
//!   `mm.patch_merger` (`8192 -> 2048`) -> `mm.1` (`2048 -> 3072`) -> tanh-GELU -> `mm.2` (`3072 -> 3072`).
//! - Inserts `v.token_embd.img_break` (`[3072]`) after each merged row except the last (`rows * cols + rows - 1`
//!   visual embeddings total); the prompt appends the text token `[IMG_END]` (id 13) after the span.
//!
//! Weights stay memory-mapped on host (0 permanent VRAM) and stream one layer at a time onto GPU 0,
//! reusing the engine's idle prefill workspace buffers so even max-resolution 1540x1540 images fit
//! comfortably within tight multi-GPU VRAM budgets.

use std::borrow::Cow;
use std::collections::HashMap;
use std::ffi::c_void;
use std::fs::File;
use std::path::{Path, PathBuf};
use std::time::Instant;

use memmap2::Mmap;
use straydog_gguf::{ModelHeader, TensorInfo};

use crate::pinned::Pinned;

use crate::formats;
use crate::gpu::Backend;
use crate::ops::Buffer;
use crate::vision::Rgb;

pub const PATCH: usize = 14;
pub const MERGE: usize = 2;
pub const CELL: usize = PATCH * MERGE; // 28 px per merged image token
pub const LONGEST_EDGE: usize = 1540;
pub const MAX_SIDE_TOKENS: usize = LONGEST_EDGE.div_ceil(CELL); // 55
pub const MAX_MERGED_TOKENS: usize = MAX_SIDE_TOKENS * MAX_SIDE_TOKENS; // 3025
pub const MAX_PIXELS: usize = MAX_MERGED_TOKENS * CELL * CELL; // 1540 * 1540 = 2,371,600
pub const ROW: usize = 3072;

/// `[IMG_END]` text token appended immediately after the visual embedding span.
pub const IMG_END_STR: &str = "[IMG_END]";

const WIDTH: usize = 2048;
const HEADS: usize = 16;
const HEAD_DIM: usize = 128;
const FFN: usize = 6144;
const DEPTH: usize = 30;
const MERGED: usize = WIDTH * MERGE * MERGE; // 8192
const PATCH_VALUES: usize = PATCH * PATCH * 3; // 588
const ROPE_THETA: f32 = 10_000.0;
const RMS_EPS: f32 = 1e-5;
const MEAN: [f32; 3] = [0.48145467, 0.45782751, 0.40821072];
const STD: [f32; 3] = [0.26862955, 0.26130259, 0.27577710];

const QKV_CHUNK: usize = 1024;
const FFN_CHUNK: usize = 512;
const PROJ_CHUNK: usize = 512;
const MIN_SCRATCH_BYTES: u64 = 32 << 20;

type P = *const c_void;

// ---- Preprocessing (longest-edge sizing + OpenCV float32 bicubic resize) ----

/// Target resized pixel dimensions `(width, height)` — both multiples of `CELL` (28px),
/// preserving aspect ratio with longest edge capped at `LONGEST_EDGE` (1540px).
pub fn target_size(width: usize, height: usize) -> Result<(usize, usize), String> {
    if width == 0 || height == 0 {
        return Err("an empty image".into());
    }
    let mut w = width;
    let mut h = height;
    let ratio = w.max(h) as f64 / LONGEST_EDGE as f64;
    if ratio > 1.0 {
        w = (w as f64 / ratio).round_ties_even().max(1.0) as usize;
        h = (h as f64 / ratio).round_ties_even().max(1.0) as usize;
    }

    let longest = LONGEST_EDGE.min(w.max(h)) as f32;
    let scale = (longest / w as f32).min(longest / h as f32);
    let ceil_factor = |x: f32| -> usize { ((x / CELL as f32).ceil() as usize * CELL).max(CELL) };
    let floor_factor = |x: f32| -> usize { ((x / CELL as f32).floor() as usize * CELL).max(CELL) };

    let mut w_bar = ceil_factor(w as f32 * scale);
    let mut h_bar = ceil_factor(h as f32 * scale);

    if w_bar * h_bar > MAX_PIXELS {
        let beta = ((h as f32 * w as f32) / MAX_PIXELS as f32).sqrt();
        h_bar = floor_factor(h as f32 / beta);
        w_bar = floor_factor(w as f32 / beta);
    }

    if w_bar * h_bar > MAX_PIXELS {
        if w_bar >= h_bar {
            w_bar = (MAX_PIXELS / h_bar / CELL * CELL).max(CELL);
        } else {
            h_bar = (MAX_PIXELS / w_bar / CELL * CELL).max(CELL);
        }
    }
    Ok((w_bar, h_bar))
}

/// Float32 OpenCV `INTER_CUBIC` (`a = -0.75`, no antialiasing, no clipping, scaled to `0..1`).
pub fn resize_bicubic_opencv(src: &Rgb, dst_w: usize, dst_h: usize) -> Vec<f32> {
    if src.width == dst_w && src.height == dst_h {
        return src.pixels.iter().map(|&b| f32::from(b) / 255.0).collect();
    }
    let build_filters = |in_len: usize, out_len: usize| -> Vec<([usize; 4], [f32; 4])> {
        let scale = in_len as f64 / out_len as f64;
        const A: f32 = -0.75;
        let max_idx = (in_len - 1) as isize;
        let mut out = Vec::with_capacity(out_len);
        for i in 0..out_len {
            let pos = ((i as f64 + 0.5) * scale - 0.5) as f32;
            let base = pos.floor() as isize;
            let x = pos - base as f32;
            let y = 1.0 - x;
            let idx = [
                (base - 1).clamp(0, max_idx) as usize,
                base.clamp(0, max_idx) as usize,
                (base + 1).clamp(0, max_idx) as usize,
                (base + 2).clamp(0, max_idx) as usize,
            ];
            let w0 = A * x * y * y;
            let w1 = ((A + 2.0) * x - (A + 3.0)) * x * x + 1.0;
            let w2 = ((A + 2.0) * y - (A + 3.0)) * y * y + 1.0;
            let w3 = 1.0 - w0 - w1 - w2;
            out.push((idx, [w0, w1, w2, w3]));
        }
        out
    };

    let cols = build_filters(src.width, dst_w);
    let rows = build_filters(src.height, dst_h);

    // Separable 2-pass cubic filter (mathematically identical to 4x4 outer product, 2x fewer ops).
    let mut horiz = vec![0.0f32; src.height * dst_w * 3];
    for sy in 0..src.height {
        let src_row = &src.pixels[sy * src.width * 3..(sy + 1) * src.width * 3];
        let dst_row = &mut horiz[sy * dst_w * 3..(sy + 1) * dst_w * 3];
        for (dx, &(idx, w)) in cols.iter().enumerate() {
            let p0 = idx[0] * 3;
            let p1 = idx[1] * 3;
            let p2 = idx[2] * 3;
            let p3 = idx[3] * 3;
            let o = dx * 3;
            for c in 0..3 {
                dst_row[o + c] = f32::from(src_row[p0 + c]) * w[0]
                    + f32::from(src_row[p1 + c]) * w[1]
                    + f32::from(src_row[p2 + c]) * w[2]
                    + f32::from(src_row[p3 + c]) * w[3];
            }
        }
    }

    let mut out = vec![0.0f32; dst_h * dst_w * 3];
    let inv255 = 1.0f32 / 255.0;
    for (dy, &(idx, w)) in rows.iter().enumerate() {
        let r0 = &horiz[idx[0] * dst_w * 3..(idx[0] + 1) * dst_w * 3];
        let r1 = &horiz[idx[1] * dst_w * 3..(idx[1] + 1) * dst_w * 3];
        let r2 = &horiz[idx[2] * dst_w * 3..(idx[2] + 1) * dst_w * 3];
        let r3 = &horiz[idx[3] * dst_w * 3..(idx[3] + 1) * dst_w * 3];
        let dst_row = &mut out[dy * dst_w * 3..(dy + 1) * dst_w * 3];
        for k in 0..dst_w * 3 {
            dst_row[k] = (r0[k] * w[0] + r1[k] * w[1] + r2[k] * w[2] + r3[k] * w[3]) * inv255;
        }
    }
    out
}

/// Prepared image ready for the NemoChonk vision encoder.
#[derive(Clone)]
pub struct Prepared {
    /// Merged token rows (`resized_h / 28`).
    pub rows: usize,
    /// Merged token columns (`resized_w / 28`).
    pub columns: usize,
    /// Normalized CHW patches `[patch_h * patch_w, 3 * 14 * 14]` F32.
    pixels: Vec<f32>,
}

impl Prepared {
    /// Total visual embedding rows emitted by the projector (merged tokens + `rows - 1` `[IMG_BREAK]` rows).
    pub fn tokens(&self) -> usize {
        self.rows * self.columns + self.rows.saturating_sub(1)
    }

    pub fn patch_h(&self) -> usize {
        self.rows * MERGE
    }

    pub fn patch_w(&self) -> usize {
        self.columns * MERGE
    }
}

/// Resize, CLIP-normalize, and extract `14x14` CHW patches for NemoChonk vision.
pub fn prepare(rgb: &Rgb) -> Result<Prepared, String> {
    let (dst_w, dst_h) = target_size(rgb.width, rgb.height)?;
    let resized = resize_bicubic_opencv(rgb, dst_w, dst_h);
    let patch_w = dst_w / PATCH;
    let patch_h = dst_h / PATCH;
    let n_patches = patch_h * patch_w;
    let mut pixels = vec![0.0f32; n_patches * PATCH_VALUES];

    for py in 0..patch_h {
        for px in 0..patch_w {
            let p_idx = py * patch_w + px;
            let dst = &mut pixels[p_idx * PATCH_VALUES..(p_idx + 1) * PATCH_VALUES];
            for c in 0..3 {
                let mean = MEAN[c];
                let inv_std = 1.0 / STD[c];
                let c_off = c * PATCH * PATCH;
                for ky in 0..PATCH {
                    let y = py * PATCH + ky;
                    let row_off = c_off + ky * PATCH;
                    for kx in 0..PATCH {
                        let x = px * PATCH + kx;
                        let v = resized[(y * dst_w + x) * 3 + c];
                        dst[row_off + kx] = (v - mean) * inv_std;
                    }
                }
            }
        }
    }

    Ok(Prepared { rows: dst_h / CELL, columns: dst_w / CELL, pixels })
}

// ---- Optional idle engine workspace buffers lent to the vision encoder ----

/// Idle prefill workspace buffers borrowed from GPU 0 during vision encoding to avoid
/// allocating redundant temporary buffers on tight VRAM budgets. Borrowed buffers are
/// never released by the encoder.
#[derive(Clone, Copy, Default)]
pub struct VisionScratch {
    pub scratch: Option<Buffer>,
    pub streams: Option<Buffer>,
    pub embed_in: Option<Buffer>,
    pub attn_in: Option<Buffer>,
    pub shortcut: Option<Buffer>,
    pub ffn_in: Option<Buffer>,
    pub sub_out: Option<Buffer>,
    pub sub_part: Option<Buffer>,
    pub mqa_q: Option<Buffer>,
}

// ---- Memory-mapped mmproj GGUF encoder ----

#[derive(Clone, Copy)]
struct TensorSlice {
    offset: usize,
    bytes: usize,
    kind: u32,
    rows: usize,
    cols: usize,
}

struct BlockSlices {
    ln1_w: TensorSlice,
    ln2_w: TensorSlice,
    q_w: TensorSlice,
    k_w: TensorSlice,
    v_w: TensorSlice,
    out_w: TensorSlice,
    gate_w: TensorSlice,
    up_w: TensorSlice,
    down_w: TensorSlice,
}

enum VisionBacking {
    Mmap(Mmap),
    Pinned(Pinned),
}

impl VisionBacking {
    fn len(&self) -> usize {
        match self {
            VisionBacking::Mmap(m) => m.len(),
            VisionBacking::Pinned(p) => p.shard0_len(),
        }
    }

    fn read_range(&self, offset: usize, bytes: usize) -> Result<Cow<'_, [u8]>, String> {
        match self {
            VisionBacking::Mmap(m) => {
                let end = offset.checked_add(bytes).ok_or("vision tensor offset overflow")?;
                let slice = m.get(offset..end).ok_or("vision tensor out of file bounds")?;
                Ok(Cow::Borrowed(slice))
            }
            VisionBacking::Pinned(p) => Ok(Cow::Owned(p.read_verified_range(offset, bytes)?)),
        }
    }

    fn check_unchanged(&self) -> Result<(), String> {
        match self {
            VisionBacking::Mmap(_) => Ok(()),
            VisionBacking::Pinned(p) => p.check_unchanged(),
        }
    }
}

/// NemoChonk Pixtral-style vision encoder backed by a `mmproj-*.gguf` file (either verified [`Pinned`] or local `Mmap`).
/// Uses 0 permanent VRAM by streaming weights layer-by-layer onto GPU 0 during image encoding.
pub struct Encoder {
    backing: VisionBacking,
    patch_embd: TensorSlice,
    pre_ln_w: Vec<f32>,
    blocks: Vec<BlockSlices>,
    mm_input_norm_w: Vec<f32>,
    mm_patch_merger: TensorSlice,
    mm1: TensorSlice,
    mm2: TensorSlice,
    img_break: Vec<f32>,
}

fn is_nemo_mmproj_file(path: &Path) -> bool {
    if !path.is_file() {
        return false;
    }
    let ext_ok = path
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("gguf"));
    if !ext_ok {
        return false;
    }
    let Ok(mut f) = File::open(path) else { return false };
    let Ok(h) = straydog_gguf::inspect(&mut f) else { return false };
    let proj = h
        .metadata
        .get("clip.projector_type")
        .or_else(|| h.metadata.get("clip.vision.projector_type"))
        .and_then(|v| v.text());
    let num = |k: &str| h.metadata.get(k).and_then(|v| v.integer());
    h.architecture == "clip"
        && proj == Some("pixtral")
        && num("clip.vision.projection_dim") == Some(ROW as i64)
        && num("clip.vision.embedding_length") == Some(WIDTH as i64)
        && num("clip.vision.block_count") == Some(DEPTH as i64)
}

/// Auto-discover a NemoChonk `mmproj*.gguf` file in `path` (if file or directory).
pub fn find_mmproj_in(path: &Path) -> Option<PathBuf> {
    if path.is_file() {
        return is_nemo_mmproj_file(path).then(|| path.to_path_buf());
    }
    let mut candidates = Vec::new();
    if let Ok(rd) = std::fs::read_dir(path) {
        for entry in rd.flatten() {
            let p = entry.path();
            if p.is_file()
                && p.file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|n| n.to_ascii_lowercase().ends_with(".gguf"))
            {
                candidates.push(p);
            }
        }
    }
    candidates.sort();
    candidates.into_iter().find(|p| is_nemo_mmproj_file(p))
}

/// Auto-discover a NemoChonk `mmproj*.gguf` beside the model directory (`dir`, `dir/mmproj`, `dir/..`, `dir/../mmproj`).
pub fn find_mmproj(root: &Path) -> Option<PathBuf> {
    if let Some(p) = find_mmproj_in(root) {
        return Some(p);
    }
    let sub = root.join("mmproj");
    if sub.is_dir() {
        if let Some(p) = find_mmproj_in(&sub) {
            return Some(p);
        }
    }
    if let Some(parent) = root.parent() {
        if let Some(p) = find_mmproj_in(parent) {
            return Some(p);
        }
        let sib = parent.join("mmproj");
        if sib.is_dir() {
            if let Some(p) = find_mmproj_in(&sib) {
                return Some(p);
            }
        }
    }
    None
}

fn decode_f32_tensor(backing: &VisionBacking, info: &TensorInfo, name: &str) -> Result<Vec<f32>, String> {
    let raw = backing
        .read_range(info.offset as usize, info.bytes as usize)
        .map_err(|e| format!("{name}: {e}"))?;
    let mut out = Vec::new();
    formats::decode_into(info.quant_type, &raw, &mut out).map_err(|e| format!("{name}: {e}"))?;
    Ok(out)
}

impl Encoder {
    pub fn open(path: &Path) -> Result<Self, String> {
        let mut file = File::open(path).map_err(|e| format!("open NemoChonk mmproj {}: {e}", path.display()))?;
        let header: ModelHeader =
            straydog_gguf::inspect(&mut file).map_err(|e| format!("inspect NemoChonk mmproj: {e}"))?;
        // SAFETY: read-only memory map held alive for the lifetime of Encoder.
        let mmap = unsafe { Mmap::map(&file).map_err(|e| format!("mmap NemoChonk mmproj: {e}"))? };
        Self::open_from(&header, VisionBacking::Mmap(mmap))
    }

    /// Open a verified pinned NemoChonk vision projector opened via [`Pinned::open`].
    pub fn open_pinned(pinned: Pinned) -> Result<Self, String> {
        let header = pinned.header.clone();
        Self::open_from(&header, VisionBacking::Pinned(pinned))
    }

    fn open_from(header: &ModelHeader, backing: VisionBacking) -> Result<Self, String> {
        let text = |k: &str| header.metadata.get(k).and_then(|v| v.text());
        let num = |k: &str| header.metadata.get(k).and_then(|v| v.integer());
        let proj_type = text("clip.projector_type")
            .or_else(|| text("clip.vision.projector_type"))
            .unwrap_or("");
        if header.architecture != "clip" || proj_type != "pixtral" {
            return Err(format!(
                "not a NemoChonk Pixtral vision projector (got {:?} / {:?})",
                header.architecture, proj_type
            ));
        }
        for (k, expected) in [
            ("clip.vision.patch_size", PATCH),
            ("clip.vision.embedding_length", WIDTH),
            ("clip.vision.block_count", DEPTH),
            ("clip.vision.attention.head_count", HEADS),
            ("clip.vision.feed_forward_length", FFN),
            ("clip.vision.spatial_merge_size", MERGE),
            ("clip.vision.projection_dim", ROW),
        ] {
            if num(k) != Some(expected as i64) {
                return Err(format!("NemoChonk mmproj {k} != {expected} (got {:?})", num(k)));
            }
        }
        let file_len = backing.len();
        let tmap: HashMap<&str, &TensorInfo> = header.tensors.iter().map(|t| (t.name.as_str(), t)).collect();
        let get = |name: &str| -> Result<&TensorInfo, String> {
            tmap.get(name)
                .copied()
                .ok_or_else(|| format!("NemoChonk mmproj missing tensor '{name}'"))
        };
        let slice_2d = |name: &str, cols: usize, rows: usize| -> Result<TensorSlice, String> {
            let t = get(name)?;
            if t.dimensions.len() < 2 || t.dimensions[0] as usize != cols || t.dimensions[1] as usize != rows {
                return Err(format!(
                    "NemoChonk mmproj '{name}' shape {:?} != [{cols}, {rows}]",
                    t.dimensions
                ));
            }
            let end = (t.offset as usize)
                .checked_add(t.bytes as usize)
                .ok_or_else(|| format!("{name}: offset overflow"))?;
            if end > file_len {
                return Err(format!("NemoChonk mmproj '{name}' exceeds file size"));
            }
            Ok(TensorSlice {
                offset: t.offset as usize,
                bytes: t.bytes as usize,
                kind: t.quant_type,
                rows,
                cols,
            })
        };
        let slice_1d = |name: &str, len: usize| -> Result<TensorSlice, String> {
            let t = get(name)?;
            if t.dimensions.first().copied() != Some(len as u64) || t.quant_type != 0 {
                return Err(format!(
                    "NemoChonk mmproj '{name}' expected F32 [{len}], got kind={} dims={:?}",
                    t.quant_type, t.dimensions
                ));
            }
            let end = (t.offset as usize)
                .checked_add(t.bytes as usize)
                .ok_or_else(|| format!("{name}: offset overflow"))?;
            if end > file_len {
                return Err(format!("NemoChonk mmproj '{name}' exceeds file size"));
            }
            Ok(TensorSlice {
                offset: t.offset as usize,
                bytes: t.bytes as usize,
                kind: 0,
                rows: 1,
                cols: len,
            })
        };

        // v.patch_embd.weight: [14, 14, 3, 2048] -> row-major [2048, 588] (each row is CHW [3][14][14]).
        let pe = get("v.patch_embd.weight")?;
        if pe.dimensions != [PATCH as u64, PATCH as u64, 3, WIDTH as u64] {
            return Err(format!(
                "NemoChonk mmproj v.patch_embd.weight shape {:?} != [14, 14, 3, {WIDTH}]",
                pe.dimensions
            ));
        }
        let pe_end = (pe.offset as usize)
            .checked_add(pe.bytes as usize)
            .ok_or("v.patch_embd.weight: offset overflow")?;
        if pe_end > file_len {
            return Err("NemoChonk mmproj v.patch_embd.weight exceeds file size".into());
        }
        let patch_embd = TensorSlice {
            offset: pe.offset as usize,
            bytes: pe.bytes as usize,
            kind: pe.quant_type,
            rows: WIDTH,
            cols: PATCH_VALUES,
        };

        let pre_ln_w = decode_f32_tensor(&backing, get("v.pre_ln.weight")?, "v.pre_ln.weight")?;
        let mm_input_norm_w = decode_f32_tensor(&backing, get("mm.input_norm.weight")?, "mm.input_norm.weight")?;
        let img_break = decode_f32_tensor(&backing, get("v.token_embd.img_break")?, "v.token_embd.img_break")?;
        if pre_ln_w.len() != WIDTH || mm_input_norm_w.len() != WIDTH || img_break.len() != ROW {
            return Err("NemoChonk mmproj norm/img_break length mismatch".into());
        }

        let mut blocks = Vec::with_capacity(DEPTH);
        for l in 0..DEPTH {
            let p = |s: &str| format!("v.blk.{l}.{s}");
            blocks.push(BlockSlices {
                ln1_w: slice_1d(&p("ln1.weight"), WIDTH)?,
                ln2_w: slice_1d(&p("ln2.weight"), WIDTH)?,
                q_w: slice_2d(&p("attn_q.weight"), WIDTH, WIDTH)?,
                k_w: slice_2d(&p("attn_k.weight"), WIDTH, WIDTH)?,
                v_w: slice_2d(&p("attn_v.weight"), WIDTH, WIDTH)?,
                out_w: slice_2d(&p("attn_out.weight"), WIDTH, WIDTH)?,
                gate_w: slice_2d(&p("ffn_gate.weight"), WIDTH, FFN)?,
                up_w: slice_2d(&p("ffn_up.weight"), WIDTH, FFN)?,
                down_w: slice_2d(&p("ffn_down.weight"), FFN, WIDTH)?,
            });
        }

        let mm_patch_merger = slice_2d("mm.patch_merger.weight", MERGED, WIDTH)?;
        let mm1 = slice_2d("mm.1.weight", WIDTH, ROW)?;
        let mm2 = slice_2d("mm.2.weight", ROW, ROW)?;

        Ok(Encoder {
            backing,
            patch_embd,
            pre_ln_w,
            blocks,
            mm_input_norm_w,
            mm_patch_merger,
            mm1,
            mm2,
            img_break,
        })
    }

    #[inline]
    fn slice_bytes(&self, ts: TensorSlice) -> Result<Cow<'_, [u8]>, String> {
        self.backing.read_range(ts.offset, ts.bytes)
    }

    /// Encode a batch of prepared images sequentially on `gpu`, reusing idle `lent` workspace buffers.
    pub fn encode_all_on(
        &self,
        gpu: &mut Backend,
        lent: VisionScratch,
        images: &[&Prepared],
        half_gemm: bool,
    ) -> Result<Vec<Vec<f32>>, String> {
        if images.is_empty() {
            return Ok(Vec::new());
        }
        self.backing.check_unchanged()?;
        let started = Instant::now();
        let mut results = Vec::with_capacity(images.len());
        let mut total_tokens = 0usize;
        for img in images {
            let rows = self.encode_one(gpu, lent, img, half_gemm)?;
            total_tokens += rows.len() / ROW;
            results.push(rows);
        }
        eprintln!(
            "Straydog vision: {} image(s) of {} tokens on the GPU in {:.2} s",
            images.len(),
            total_tokens,
            started.elapsed().as_secs_f64()
        );
        Ok(results)
    }

    fn encode_one(&self, gpu: &mut Backend, lent: VisionScratch, img: &Prepared, half_gemm: bool) -> Result<Vec<f32>, String> {
        let patch_h = img.patch_h();
        let patch_w = img.patch_w();
        let n_tok = patch_h * patch_w;
        let n_merged = img.rows * img.columns;
        let n_out = img.tokens();

        let max_w_bytes = [
            self.patch_embd.bytes,
            self.mm_patch_merger.bytes,
            self.mm1.bytes,
            self.mm2.bytes,
            self.blocks[0].gate_w.bytes,
            self.blocks[0].down_w.bytes,
        ]
        .into_iter()
        .max()
        .unwrap_or(0) as u64;
        let ffn_w_bytes = self.blocks[0].gate_w.bytes.max(self.blocks[0].down_w.bytes) as u64;

        let qkv_chunk = n_tok.min(QKV_CHUNK);
        let ffn_chunk = n_tok.min(FFN_CHUNK);
        let proj_chunk = n_merged.min(PROJ_CHUNK);

        let need_x = (n_tok * WIDTH * 4) as u64;
        let need_qkv_h = (n_tok * WIDTH * 2) as u64;
        let need_norm = (qkv_chunk * WIDTH * 4) as u64;
        let need_tmp = (qkv_chunk * WIDTH * 4).max(qkv_chunk * PATCH_VALUES * 4) as u64;
        let need_mid1 = (ffn_chunk * FFN * 4).max(proj_chunk * MERGED * 4) as u64;
        let need_mid2 = (ffn_chunk * FFN * 4).max(proj_chunk * ROW * 4) as u64;

        let mut owned: Vec<Buffer> = Vec::new();
        let acquire = |gpu: &mut Backend,
                       cand: Option<Buffer>,
                       need: u64,
                       owned: &mut Vec<Buffer>|
         -> Result<Buffer, String> {
            if let Some(b) = cand {
                if b.bytes >= need {
                    return Ok(b);
                }
            }
            let b = gpu.buffer(need.max(256))?;
            owned.push(b);
            Ok(b)
        };

        let run_res = (|| -> Result<Vec<f32>, String> {
            // Borrow idle prefill buffers where they fit; allocate temporary buffers otherwise.
            let b_scratch = acquire(gpu, lent.scratch, MIN_SCRATCH_BYTES, &mut owned)?;
            let b_x = acquire(gpu, lent.streams, need_x, &mut owned)?;
            let b_w = acquire(gpu, lent.embed_in, max_w_bytes, &mut owned)?;
            let b_norm = acquire(gpu, lent.attn_in, need_norm, &mut owned)?;
            let b_tmp = acquire(gpu, lent.shortcut, need_tmp, &mut owned)?;
            let b_mid1 = acquire(gpu, lent.ffn_in, need_mid1, &mut owned)?;
            let b_mid2 = acquire(gpu, lent.sub_out, need_mid2, &mut owned)?;
            let b_w2 = acquire(gpu, lent.sub_part, ffn_w_bytes, &mut owned)?;
            let b_w3 = acquire(gpu, lent.mqa_q, ffn_w_bytes, &mut owned)?;

            // Allocate compact FP16 Q/K/V buffers + small metadata vectors.
            let b_qh = gpu.buffer(need_qkv_h)?;
            owned.push(b_qh);
            let b_kh = gpu.buffer(need_qkv_h)?;
            owned.push(b_kh);
            let b_vh = gpu.buffer(need_qkv_h)?;
            owned.push(b_vh);
            let b_vec = gpu.buffer((WIDTH * 4) as u64)?;
            owned.push(b_vec);
            let b_gather = gpu.buffer((proj_chunk * 4 * 4) as u64)?;
            owned.push(b_gather);

            // 1. Patch embedding (chunked): pixels[off..off+c, 588] @ patch_embd^T -> b_x[off..off+c, 2048]
            gpu.write_buffer(&b_w, 0, &*self.slice_bytes(self.patch_embd)?)?;
            for off in (0..n_tok).step_by(qkv_chunk) {
                let c = (n_tok - off).min(qkv_chunk);
                let pix_slice = &img.pixels[off * PATCH_VALUES..(off + c) * PATCH_VALUES];
                gpu.write_buffer(&b_tmp, 0, pix_slice)?;
                gpu.linear_gemm(
                    &b_w,
                    self.patch_embd.kind,
                    WIDTH as u64,
                    PATCH_VALUES as u64,
                    0,
                    b_tmp.base(),
                    PATCH_VALUES as u64,
                    c as u64,
                    b_x.at(off * WIDTH),
                    WIDTH as u64,
                    &b_scratch,
                    half_gemm,
                )?;
            }

            // 2. Pre-RMSNorm: b_x -> b_x (chunked via b_norm to avoid in-place aliasing)
            gpu.write_buffer(&b_vec, 0, &self.pre_ln_w)?;
            for off in (0..n_tok).step_by(qkv_chunk) {
                let c = (n_tok - off).min(qkv_chunk);
                gpu.rms_norm(b_x.at(off * WIDTH) as P, &b_vec, c as u64, WIDTH as u64, RMS_EPS, b_norm.base())?;
                gpu.copy(b_norm.base(), b_x.at(off * WIDTH), (c * WIDTH * 4) as u64)?;
            }

            // 3. 30 Pixtral ViT blocks (stream weights once per layer, chunked activations)
            for blk in &self.blocks {
                // Upload ln1 + Q/K/V weights once per layer (b_w = Q, b_w2 = K, b_w3 = V)
                gpu.write_buffer(&b_vec, 0, &*self.slice_bytes(blk.ln1_w)?)?;
                gpu.write_buffer(&b_w, 0, &*self.slice_bytes(blk.q_w)?)?;
                gpu.write_buffer(&b_w2, 0, &*self.slice_bytes(blk.k_w)?)?;
                gpu.write_buffer(&b_w3, 0, &*self.slice_bytes(blk.v_w)?)?;

                for off in (0..n_tok).step_by(qkv_chunk) {
                    let c = (n_tok - off).min(qkv_chunk);
                    gpu.rms_norm(
                        b_x.at(off * WIDTH) as P,
                        &b_vec,
                        c as u64,
                        WIDTH as u64,
                        RMS_EPS,
                        b_norm.base(),
                    )?;
                    for (wb, ts, mode, dst_h) in [
                        (&b_w, blk.q_w, 0i32, b_qh.base()),
                        (&b_w2, blk.k_w, 1i32, b_kh.base()),
                        (&b_w3, blk.v_w, 2i32, b_vh.base()),
                    ] {
                        gpu.linear_gemm(
                            wb,
                            ts.kind,
                            ts.rows as u64,
                            ts.cols as u64,
                            0,
                            b_norm.base(),
                            WIDTH as u64,
                            c as u64,
                            b_tmp.base(),
                            WIDTH as u64,
                            &b_scratch,
                            half_gemm,
                        )?;
                        gpu.nemo_vision_rope_pack(
                            b_tmp.base() as P,
                            c as u64,
                            off as u64,
                            n_tok as u64,
                            patch_w as u64,
                            HEADS as u64,
                            HEAD_DIM as u64,
                            ROPE_THETA,
                            mode,
                            dst_h,
                        )?;
                    }
                }

                // Chunked full bidirectional attention + attn_out projection + residual add
                gpu.write_buffer(&b_w, 0, &*self.slice_bytes(blk.out_w)?)?;
                for off in (0..n_tok).step_by(qkv_chunk) {
                    let c = (n_tok - off).min(qkv_chunk);
                    gpu.nemo_vision_attn_slice(
                        b_qh.base() as P,
                        b_kh.base() as P,
                        b_vh.base() as P,
                        off as u64,
                        c as u64,
                        n_tok as u64,
                        HEADS as u64,
                        HEAD_DIM as u64,
                        &b_scratch,
                        b_norm.base(),
                    )?;
                    gpu.linear_gemm(
                        &b_w,
                        blk.out_w.kind,
                        blk.out_w.rows as u64,
                        blk.out_w.cols as u64,
                        0,
                        b_norm.base(),
                        WIDTH as u64,
                        c as u64,
                        b_tmp.base(),
                        WIDTH as u64,
                        &b_scratch,
                        half_gemm,
                    )?;
                    gpu.muse_vision_res_add_bias(
                        b_x.at(off * WIDTH),
                        b_tmp.base() as P,
                        None,
                        c as u64,
                        WIDTH as u64,
                    )?;
                }

                // SwiGLU FFN: ln2 -> gate & up -> silu(gate) * up -> down -> residual
                gpu.write_buffer(&b_vec, 0, &*self.slice_bytes(blk.ln2_w)?)?;
                gpu.write_buffer(&b_w, 0, &*self.slice_bytes(blk.gate_w)?)?;
                gpu.write_buffer(&b_w2, 0, &*self.slice_bytes(blk.up_w)?)?;
                gpu.write_buffer(&b_w3, 0, &*self.slice_bytes(blk.down_w)?)?;
                for off in (0..n_tok).step_by(ffn_chunk) {
                    let c = (n_tok - off).min(ffn_chunk);
                    gpu.rms_norm(
                        b_x.at(off * WIDTH) as P,
                        &b_vec,
                        c as u64,
                        WIDTH as u64,
                        RMS_EPS,
                        b_norm.base(),
                    )?;
                    gpu.linear_gemm(
                        &b_w,
                        blk.gate_w.kind,
                        FFN as u64,
                        WIDTH as u64,
                        0,
                        b_norm.base(),
                        WIDTH as u64,
                        c as u64,
                        b_mid1.base(),
                        FFN as u64,
                        &b_scratch,
                        half_gemm,
                    )?;
                    gpu.linear_gemm(
                        &b_w2,
                        blk.up_w.kind,
                        FFN as u64,
                        WIDTH as u64,
                        0,
                        b_norm.base(),
                        WIDTH as u64,
                        c as u64,
                        b_mid2.base(),
                        FFN as u64,
                        &b_scratch,
                        half_gemm,
                    )?;
                    gpu.swiglu(b_mid1.base() as P, b_mid2.base() as P, c as u64, FFN as u64, 0.0, None, b_mid1.base())?;
                    // Unbounded SwiGLU products (silu(gate) * up) in late ViT blocks can exceed
                    // the FP16 finite maximum (65,504) on high-contrast images; run ffn_down in
                    // full F32 precision so activations never overflow to Inf/NaN.
                    gpu.linear_gemm(
                        &b_w3,
                        blk.down_w.kind,
                        WIDTH as u64,
                        FFN as u64,
                        0,
                        b_mid1.base(),
                        FFN as u64,
                        c as u64,
                        b_tmp.base(),
                        WIDTH as u64,
                        &b_scratch,
                        false,
                    )?;
                    gpu.muse_vision_res_add_bias(
                        b_x.at(off * WIDTH),
                        b_tmp.base() as P,
                        None,
                        c as u64,
                        WIDTH as u64,
                    )?;
                }
            }

            // 4. mm.input_norm (RMSNorm on b_x)
            gpu.write_buffer(&b_vec, 0, &self.mm_input_norm_w)?;
            for off in (0..n_tok).step_by(qkv_chunk) {
                let c = (n_tok - off).min(qkv_chunk);
                gpu.rms_norm(b_x.at(off * WIDTH) as P, &b_vec, c as u64, WIDTH as u64, RMS_EPS, b_norm.base())?;
                gpu.copy(b_norm.base(), b_x.at(off * WIDTH), (c * WIDTH * 4) as u64)?;
            }

            // 5. PatchMerger (2x2 channel-outer im2col -> mm.patch_merger -> mm.1 -> GELU -> mm.2) in chunks.
            gpu.write_buffer(&b_w, 0, &*self.slice_bytes(self.mm_patch_merger)?)?;
            gpu.write_buffer(&b_w2, 0, &*self.slice_bytes(self.mm1)?)?;
            gpu.write_buffer(&b_w3, 0, &*self.slice_bytes(self.mm2)?)?;

            let mut merged_out = vec![0.0f32; n_merged * ROW];
            let mut gather_host = Vec::with_capacity(proj_chunk * 4);
            for off in (0..n_merged).step_by(proj_chunk) {
                let c = (n_merged - off).min(proj_chunk);
                gather_host.clear();
                for o in off..off + c {
                    let oy = o / img.columns;
                    let ox = o % img.columns;
                    let y0 = oy * MERGE;
                    let x0 = ox * MERGE;
                    gather_host.push((y0 * patch_w + x0) as i32);
                    gather_host.push((y0 * patch_w + x0 + 1) as i32);
                    gather_host.push(((y0 + 1) * patch_w + x0) as i32);
                    gather_host.push(((y0 + 1) * patch_w + x0 + 1) as i32);
                }
                gpu.write_buffer(&b_gather, 0, &gather_host)?;
                gpu.muse_vision_pixel_shuffle(b_x.base() as P, b_gather.base() as P, c as u64, WIDTH as u64, b_mid1.base())?;

                // Run the lightweight multimodal projector in F32 to preserve full dynamic range
                // and embedding accuracy across un-normalized intermediate projections.
                gpu.linear_gemm(
                    &b_w,
                    self.mm_patch_merger.kind,
                    WIDTH as u64,
                    MERGED as u64,
                    0,
                    b_mid1.base(),
                    MERGED as u64,
                    c as u64,
                    b_tmp.base(),
                    WIDTH as u64,
                    &b_scratch,
                    false,
                )?;
                gpu.linear_gemm(
                    &b_w2,
                    self.mm1.kind,
                    ROW as u64,
                    WIDTH as u64,
                    0,
                    b_tmp.base(),
                    WIDTH as u64,
                    c as u64,
                    b_mid2.base(),
                    ROW as u64,
                    &b_scratch,
                    false,
                )?;
                gpu.nemo_vision_gelu(b_mid2.base() as P, (c * ROW) as u64, b_mid2.base())?;
                gpu.linear_gemm(
                    &b_w3,
                    self.mm2.kind,
                    ROW as u64,
                    ROW as u64,
                    0,
                    b_mid2.base(),
                    ROW as u64,
                    c as u64,
                    b_mid1.base(),
                    ROW as u64,
                    &b_scratch,
                    false,
                )?;
                gpu.read_buffer(&b_mid1, 0, &mut merged_out[off * ROW..(off + c) * ROW])?;
            }

            // 6. Interleave v.token_embd.img_break after every row except the last.
            let mut out = Vec::with_capacity(n_out * ROW);
            for oy in 0..img.rows {
                let row_start = oy * img.columns * ROW;
                let row_end = (oy + 1) * img.columns * ROW;
                out.extend_from_slice(&merged_out[row_start..row_end]);
                if oy + 1 < img.rows {
                    out.extend_from_slice(&self.img_break);
                }
            }
            debug_assert_eq!(out.len(), n_out * ROW);
            Ok(out)
        })();

        for buf in owned {
            let _ = gpu.release_buffer(buf);
        }
        run_res
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn target_size_aligns_to_28_and_caps_longest_edge() {
        // Small image: ceils to multiple of 28, preserves aspect ratio.
        assert_eq!(target_size(280, 280).unwrap(), (280, 280));
        assert_eq!(target_size(100, 50).unwrap(), (112, 56));
        // Large 16:9 screenshot: longest edge capped at 1540.
        let (w, h) = target_size(1920, 1080).unwrap();
        assert_eq!(w % CELL, 0);
        assert_eq!(h % CELL, 0);
        assert!(w <= LONGEST_EDGE && h <= LONGEST_EDGE);
        assert!(w * h <= MAX_PIXELS);
        assert_eq!((w, h), (1540, 868));
        // Huge square image: capped to 1540x1540 (55x55 merged tokens).
        assert_eq!(target_size(4096, 4096).unwrap(), (1540, 1540));
    }

    #[test]
    fn prepared_token_count_includes_img_break_between_rows() {
        let img = Rgb { width: 56, height: 84, pixels: vec![128u8; 56 * 84 * 3] };
        let prep = prepare(&img).unwrap();
        assert_eq!((prep.rows, prep.columns), (3, 2));
        // 3*2 merged tokens + (3 - 1) img_break rows = 8 visual embeddings.
        assert_eq!(prep.tokens(), 8);
        assert_eq!(prep.pixels.len(), (3 * 2 * 4) * PATCH_VALUES);
    }

    #[test]
    fn bicubic_opencv_preserves_constant_image() {
        let img = Rgb { width: 37, height: 29, pixels: vec![120u8; 37 * 29 * 3] };
        let out = resize_bicubic_opencv(&img, 56, 28);
        assert_eq!(out.len(), 56 * 28 * 3);
        let expected = 120.0f32 / 255.0;
        for &v in &out {
            assert!((v - expected).abs() < 1e-5, "got {v}, expected {expected}");
        }
    }
}
