//! Vision encoder for Muse-Glimmer-1.5-30B (`clip.vision.projector_type = "muse-glimmer-1.5"`).
//!
//! Matches the reference 50-layer ViT architecture (`tools/mtmd/models/muse-glimmer.cpp`):
//! - Aspect-ratio preserving resize to multiples of 28px (`patch_size = 14`, `spatial_merge = 2`),
//!   capped at 1024 merged tokens (4096 patches), using Lanczos-3 resampling (no padding).
//! - Normalization `(rgb - 127.5) / 127.5`.
//! - Temporal Conv3d (`T = 2`) patch embedding summed for still images (`v.patch_embd.weight` +
//!   `v.patch_embd.weight.1`) plus bilinearly interpolated 32x32 learned position embeddings.
//! - Sparse 32x32 patch window block-diagonal attention on 3 of 4 layers, global attention on
//!   every 4th layer and the final layer (`(l + 1) % 4 == 0 || l == 49`), with 1-indexed 2D
//!   interleaved RoPE (`theta = 10000`, width in `[0..48)`, height in `[48..96)`).
//! - Channel-outer 2x2 pixel-shuffle downsampling (`1536 -> 6144`) followed by the 3-layer exact-GELU
//!   adapter + LLM projection (`6144 -> 4096 -> 4096 -> 6656`, no biases).
//!
//! Weights stay memory-mapped on host (0 permanent VRAM) and stream one ViT layer at a time onto
//! GPU 0 inside temporary buffers released immediately after encoding.

use std::borrow::Cow;
use std::collections::HashMap;
use std::ffi::c_void;
use std::fs::File;
use std::path::{Path, PathBuf};
use std::time::Instant;

use memmap2::Mmap;
use straydog_gguf::{ModelHeader, TensorInfo};

use crate::formats;
use crate::gpu::Backend;
use crate::ops::Buffer;
use crate::pinned::Pinned;
use crate::vision::Rgb;

pub const PATCH: usize = 14;
pub const MERGE: usize = 2;
pub const CELL: usize = PATCH * MERGE; // 28 px per merged image token
pub const MAX_TOKENS: usize = 32 * 32; // 1024 merged tokens (4096 patches)
pub const ROW: usize = 6656;

/// `<|image_start|>`, `<|image_end|>`, `<|patch|>` token IDs in the Muse-Glimmer tokenizer.
pub const IMAGE_START_STR: &str = "<|image_start|>";
pub const IMAGE_END_STR: &str = "<|image_end|>";
pub const IMAGE_START: u32 = 200_080;
pub const IMAGE_END: u32 = 200_081;
pub const PATCH_TOKEN: u32 = 200_092;

const WIDTH: usize = 1536;
const HEADS: usize = 16;
const HEAD_DIM: usize = 96;
const FFN: usize = 8960;
const DEPTH: usize = 50;
const SPARSE_FACTOR: usize = 4;
const MERGED: usize = WIDTH * MERGE * MERGE; // 6144
const ADAPTER: usize = 4096;
const PATCH_VALUES: usize = PATCH * PATCH * 3; // 588
const ROPE_THETA: f32 = 10_000.0;
const LAYER_NORM_EPS: f32 = 1e-5;
const FFN_CHUNK: usize = 1024;
const SCRATCH_BYTES: u64 = 64 << 20;

type P = *const c_void;

// ---- Preprocessing (grid sizing + Lanczos-3 resize) ----

/// Aspect-ratio preserving merged token grid `(rows, columns)` matching `muse_glimmer_grid_size`.
pub fn grid_size(width: usize, height: usize) -> Result<(usize, usize), String> {
    if width == 0 || height == 0 {
        return Err("an empty image".into());
    }
    let mut i_nph = height as f64 / CELL as f64;
    let mut i_npw = width as f64 / CELL as f64;
    let ratio = if i_nph > 0.0 { i_npw / i_nph } else { 1.0 };
    if i_nph * i_npw > MAX_TOKENS as f64 {
        i_nph = (MAX_TOKENS as f64 / ratio).sqrt();
        i_npw = i_nph * ratio;
    }
    let hs = [i_nph.floor() as isize, i_nph.ceil() as isize];
    let ws = [i_npw.floor() as isize, i_npw.ceil() as isize];
    let target_ar = height as f64 / width as f64;
    let mut best_nph: isize = -1;
    let mut best_npw: isize = -1;
    let mut best_d = 0.0f64;
    for &nph in &hs {
        for &npw in &ws {
            if nph < 1 || npw < 1 || (nph * npw) as usize > MAX_TOKENS {
                continue;
            }
            let d = (nph as f64 / npw as f64 - target_ar).abs();
            let toks = nph * npw;
            let best_toks = best_nph * best_npw;
            if best_nph < 0 || d < best_d || (d == best_d && toks > best_toks) {
                best_nph = nph;
                best_npw = npw;
                best_d = d;
            }
        }
    }
    if best_nph < 0 {
        best_nph = (i_nph.round() as isize).max(1);
        best_npw = (i_npw.round() as isize).max(1);
    }
    Ok((best_nph as usize, best_npw as usize))
}

fn lanczos3_kernel(x: f64) -> f64 {
    let ax = x.abs();
    if ax < 1e-12 {
        1.0
    } else if ax < 3.0 {
        let px = std::f64::consts::PI * ax;
        (px.sin() / px) * ((px / 3.0).sin() / (px / 3.0))
    } else {
        0.0
    }
}

/// Separable Lanczos-3 RGB resize matching PIL `Image.LANCZOS` (direct stretch, no padding).
pub fn resize_lanczos3(src: &Rgb, dst_w: usize, dst_h: usize) -> Rgb {
    if src.width == dst_w && src.height == dst_h {
        return src.clone();
    }
    let build_taps = |src_len: usize, dst_len: usize| -> Vec<(usize, Vec<f32>)> {
        let scale = src_len as f64 / dst_len as f64;
        let filter_scale = scale.max(1.0);
        let support = 3.0 * filter_scale;
        let mut table = Vec::with_capacity(dst_len);
        for d in 0..dst_len {
            let center = (d as f64 + 0.5) * scale - 0.5;
            let left = (center - support).ceil() as isize;
            let right = (center + support).floor() as isize;
            let start = left.clamp(0, src_len as isize - 1) as usize;
            let end = right.clamp(0, src_len as isize - 1) as usize;
            let mut weights = Vec::with_capacity(end - start + 1);
            let mut sum = 0.0f64;
            for s in start..=end {
                let w = lanczos3_kernel((s as f64 - center) / filter_scale);
                weights.push(w);
                sum += w;
            }
            let inv = if sum.abs() > 1e-12 { 1.0 / sum } else { 1.0 };
            let wf: Vec<f32> = weights.into_iter().map(|w| (w * inv) as f32).collect();
            table.push((start, wf));
        }
        table
    };

    let h_taps = build_taps(src.width, dst_w);
    let v_taps = build_taps(src.height, dst_h);

    // Horizontal pass into F32 [src.height, dst_w, 3]
    let mut tmp = vec![0.0f32; src.height * dst_w * 3];
    for y in 0..src.height {
        let src_row = &src.pixels[y * src.width * 3..(y + 1) * src.width * 3];
        let dst_row = &mut tmp[y * dst_w * 3..(y + 1) * dst_w * 3];
        for (x, (start, weights)) in h_taps.iter().enumerate() {
            let mut acc = [0.0f32; 3];
            for (k, &w) in weights.iter().enumerate() {
                let off = (*start + k) * 3;
                acc[0] += src_row[off] as f32 * w;
                acc[1] += src_row[off + 1] as f32 * w;
                acc[2] += src_row[off + 2] as f32 * w;
            }
            dst_row[x * 3] = acc[0];
            dst_row[x * 3 + 1] = acc[1];
            dst_row[x * 3 + 2] = acc[2];
        }
    }

    // Vertical pass into u8 [dst_h, dst_w, 3]
    let mut out = vec![0u8; dst_h * dst_w * 3];
    for (y, (start, weights)) in v_taps.iter().enumerate() {
        let dst_row = &mut out[y * dst_w * 3..(y + 1) * dst_w * 3];
        for x in 0..dst_w {
            let mut acc = [0.0f32; 3];
            for (k, &w) in weights.iter().enumerate() {
                let off = ((*start + k) * dst_w + x) * 3;
                acc[0] += tmp[off] * w;
                acc[1] += tmp[off + 1] * w;
                acc[2] += tmp[off + 2] * w;
            }
            for c in 0..3 {
                dst_row[x * 3 + c] = acc[c].round().clamp(0.0, 255.0) as u8;
            }
        }
    }
    Rgb { width: dst_w, height: dst_h, pixels: out }
}

/// An image resized to Muse-Glimmer's exact 28px cell grid and ready for the vision tower.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Prepared {
    /// Merged token grid rows (height / 28).
    pub rows: usize,
    /// Merged token grid columns (width / 28).
    pub columns: usize,
    rgb: Rgb,
}

impl Prepared {
    pub fn tokens(&self) -> usize {
        self.rows * self.columns
    }

    pub fn patch_h(&self) -> usize {
        self.rows * MERGE
    }

    pub fn patch_w(&self) -> usize {
        self.columns * MERGE
    }

    pub fn patches(&self) -> usize {
        self.patch_h() * self.patch_w()
    }
}

/// Decode-ready resize for Muse-Glimmer vision.
pub fn prepare(image: &Rgb) -> Result<Prepared, String> {
    let (rows, columns) = grid_size(image.width, image.height)?;
    let resized = resize_lanczos3(image, columns * CELL, rows * CELL);
    Ok(Prepared { rows, columns, rgb: resized })
}

// ---- Sparse windowing + bilinear position interpolation ----

struct ImageLayout {
    n_tok: usize,
    n_out: usize,
    sp_perm: Vec<usize>,
    win_offsets: Vec<u64>,
    win_lens: Vec<u64>,
    pos_w: Vec<i32>,
    pos_h: Vec<i32>,
    gather: Vec<i32>,
}

fn build_layout(patch_h: usize, patch_w: usize, pgrid: usize) -> ImageLayout {
    let n_tok = patch_h * patch_w;
    let n_out = (patch_h / MERGE) * (patch_w / MERGE);
    let win = pgrid;
    let nwin_h = patch_h.div_ceil(win);
    let nwin_w = patch_w.div_ceil(win);
    let mut sp_perm = Vec::with_capacity(n_tok);
    let mut win_offsets = Vec::new();
    let mut win_lens = Vec::new();
    let mut off = 0u64;
    for wy in 0..nwin_h {
        for wx in 0..nwin_w {
            let mut cnt = 0u64;
            for hh in 0..win {
                for ww in 0..win {
                    let gy = wy * win + hh;
                    let gx = wx * win + ww;
                    if gy < patch_h && gx < patch_w {
                        sp_perm.push(gy * patch_w + gx);
                        cnt += 1;
                    }
                }
            }
            if cnt > 0 {
                win_offsets.push(off);
                win_lens.push(cnt);
                off += cnt;
            }
        }
    }
    let mut pos_w = vec![0i32; n_tok];
    let mut pos_h = vec![0i32; n_tok];
    let mut inv_perm = vec![0usize; n_tok];
    for (i, &orig) in sp_perm.iter().enumerate() {
        pos_w[i] = (orig % patch_w) as i32 + 1; // 1-indexed
        pos_h[i] = (orig / patch_w) as i32 + 1; // 1-indexed
        inv_perm[orig] = i;
    }
    let mut gather = Vec::with_capacity(n_tok);
    for oy in 0..patch_h / MERGE {
        for ox in 0..patch_w / MERGE {
            for ry in 0..MERGE {
                for rx in 0..MERGE {
                    let orig = (oy * MERGE + ry) * patch_w + (ox * MERGE + rx);
                    gather.push(inv_perm[orig] as i32);
                }
            }
        }
    }
    ImageLayout { n_tok, n_out, sp_perm, win_offsets, win_lens, pos_w, pos_h, gather }
}

/// Bilinear interpolation taps (`align_corners = false`, border clamp).
fn bilinear_taps(index: usize, dst_len: usize, src_len: usize) -> [(usize, f32); 2] {
    let src = (index as f32 + 0.5) * src_len as f32 / dst_len as f32 - 0.5;
    let floor = src.floor();
    let f = src - floor;
    let i0 = (floor as isize).clamp(0, src_len as isize - 1) as usize;
    let i1 = (floor as isize + 1).clamp(0, src_len as isize - 1) as usize;
    [(i0, 1.0 - f), (i1, f)]
}

// ---- GGUF Discovery & Weight Mapping ----

#[derive(Clone, Copy)]
struct TensorSlice {
    offset: usize,
    bytes: usize,
    kind: u32,
    cols: usize,
    rows: usize,
}

#[derive(Clone, Copy)]
struct BlockSlices {
    ln1_w: TensorSlice,
    ln1_b: TensorSlice,
    ln2_w: TensorSlice,
    ln2_b: TensorSlice,
    q_w: TensorSlice,
    q_b: TensorSlice,
    k_w: TensorSlice,
    k_b: TensorSlice,
    v_w: TensorSlice,
    v_b: TensorSlice,
    out_w: TensorSlice,
    out_b: TensorSlice,
    up_w: TensorSlice,
    up_b: TensorSlice,
    down_w: TensorSlice,
    down_b: TensorSlice,
}

struct ResidentBlock {
    ln1_w: Buffer,
    ln1_b: Buffer,
    ln2_w: Buffer,
    ln2_b: Buffer,
    q_w: Buffer,
    q_b: Buffer,
    k_w: Buffer,
    k_b: Buffer,
    v_w: Buffer,
    v_b: Buffer,
    out_w: Buffer,
    out_b: Buffer,
    up_w: Buffer,
    up_b: Buffer,
    down_w: Buffer,
    down_b: Buffer,
}

struct ResidentWeights {
    patch_weight: Buffer,
    pre_ln_w: Buffer,
    pre_ln_b: Buffer,
    post_ln_w: Buffer,
    post_ln_b: Buffer,
    blocks: Vec<ResidentBlock>,
    mm0: Buffer,
    mm1: Buffer,
    mm2: Buffer,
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

/// Muse-Glimmer vision encoder backed by a `mmproj-*.gguf` file (either verified [`Pinned`] or local `Mmap`).
/// Optionally preloaded into VRAM via [`preload_on`](Self::preload_on) when free VRAM permits,
/// falling back seamlessly to 0-permanent-VRAM layer streaming otherwise.
pub struct Encoder {
    backing: VisionBacking,
    pgrid: usize,
    swap_pos_wh: bool,
    /// Summed `v.patch_embd.weight + v.patch_embd.weight.1` transposed to `[WIDTH][PATCH*PATCH*3]` F32.
    patch_weight: Vec<f32>,
    /// Learned `[pgrid * pgrid, WIDTH]` F32 position embedding table.
    pos_embd: Vec<f32>,
    pre_ln_w: Vec<f32>,
    pre_ln_b: Vec<f32>,
    post_ln_w: Vec<f32>,
    post_ln_b: Vec<f32>,
    blocks: Vec<BlockSlices>,
    mm0: TensorSlice,
    mm1: TensorSlice,
    mm2: TensorSlice,
    resident: Option<ResidentWeights>,
}

fn is_muse_mmproj_file(path: &Path) -> bool {
    if !path.is_file() {
        return false;
    }
    let ext_ok = path.extension().and_then(|e| e.to_str()).is_some_and(|e| e.eq_ignore_ascii_case("gguf"));
    if !ext_ok {
        return false;
    }
    let Ok(mut f) = File::open(path) else { return false };
    let Ok(h) = straydog_gguf::inspect(&mut f) else { return false };
    h.architecture == "clip"
        && h.metadata
            .get("clip.vision.projector_type")
            .and_then(|v| v.text())
            .is_some_and(|t| t == "muse-glimmer-1.5" || t == "muse-glimmer")
}

/// Auto-discover a Muse-Glimmer `mmproj*.gguf` file in `dir`, `dir/mmproj`, or `dir/../mmproj`.
pub fn find_mmproj_in(path: &Path) -> Option<PathBuf> {
    if path.is_file() {
        return is_muse_mmproj_file(path).then(|| path.to_path_buf());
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
    candidates.into_iter().find(|p| is_muse_mmproj_file(p))
}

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
    let sib = root.join("..").join("mmproj");
    if sib.is_dir() {
        if let Some(p) = find_mmproj_in(&sib) {
            return Some(p);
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
        let mut file = File::open(path).map_err(|e| format!("open Muse-Glimmer mmproj {}: {e}", path.display()))?;
        let header: ModelHeader = straydog_gguf::inspect(&mut file).map_err(|e| format!("inspect Muse-Glimmer mmproj: {e}"))?;
        // SAFETY: read-only mmap held alive for the lifetime of Encoder.
        let mmap = unsafe { Mmap::map(&file).map_err(|e| format!("mmap Muse-Glimmer mmproj: {e}"))? };
        Self::open_from(&header, VisionBacking::Mmap(mmap))
    }

    /// Open a verified pinned Muse-Glimmer vision projector opened via [`Pinned::open`].
    pub fn open_pinned(pinned: Pinned) -> Result<Self, String> {
        let header = pinned.header.clone();
        Self::open_from(&header, VisionBacking::Pinned(pinned))
    }

    fn open_from(header: &ModelHeader, backing: VisionBacking) -> Result<Self, String> {
        let text = |k: &str| header.metadata.get(k).and_then(|v| v.text());
        let num = |k: &str| header.metadata.get(k).and_then(|v| v.integer());
        let proj_type = text("clip.vision.projector_type").unwrap_or("");
        if header.architecture != "clip" || (proj_type != "muse-glimmer-1.5" && proj_type != "muse-glimmer") {
            return Err(format!("not a Muse-Glimmer vision projector (got {:?} / {:?})", header.architecture, proj_type));
        }
        let swap_pos_wh = proj_type == "muse-glimmer";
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
                return Err(format!("Muse-Glimmer mmproj {k} != {expected} (got {:?})", num(k)));
            }
        }
        let file_len = backing.len();
        let tmap: HashMap<&str, &TensorInfo> = header.tensors.iter().map(|t| (t.name.as_str(), t)).collect();
        let get = |name: &str| -> Result<&TensorInfo, String> {
            tmap.get(name).copied().ok_or_else(|| format!("Muse-Glimmer mmproj missing tensor '{name}'"))
        };
        let slice_2d = |name: &str, cols: usize, rows: usize| -> Result<TensorSlice, String> {
            let t = get(name)?;
            if t.dimensions.len() < 2 || t.dimensions[0] as usize != cols || t.dimensions[1] as usize != rows {
                return Err(format!("Muse-Glimmer mmproj '{name}' shape {:?} != [{cols}, {rows}]", t.dimensions));
            }
            let start = t.offset as usize;
            let end = start.checked_add(t.bytes as usize).ok_or_else(|| format!("{name}: overflow"))?;
            if end > file_len {
                return Err(format!("{name}: out of bounds"));
            }
            Ok(TensorSlice { offset: start, bytes: t.bytes as usize, kind: t.quant_type, cols, rows })
        };
        let slice_1d = |name: &str, len: usize| -> Result<TensorSlice, String> {
            let t = get(name)?;
            if t.dimensions.is_empty() || t.dimensions[0] as usize != len {
                return Err(format!("Muse-Glimmer mmproj '{name}' shape {:?} != [{len}]", t.dimensions));
            }
            if t.quant_type != 0 {
                return Err(format!("Muse-Glimmer mmproj '{name}' expected F32, got kind {}", t.quant_type));
            }
            let start = t.offset as usize;
            let end = start.checked_add(t.bytes as usize).ok_or_else(|| format!("{name}: overflow"))?;
            if end > file_len {
                return Err(format!("{name}: out of bounds"));
            }
            Ok(TensorSlice { offset: start, bytes: t.bytes as usize, kind: 0, cols: len, rows: 1 })
        };

        // Patch embedding: sum v.patch_embd.weight + optional v.patch_embd.weight.1 and transpose
        // from GGML conv2d [out][c][py][px] to [out][(py * PATCH + px) * 3 + c].
        let p0_info = get("v.patch_embd.weight")?;
        if p0_info.dimensions != [PATCH as u64, PATCH as u64, 3, WIDTH as u64] {
            return Err(format!("unexpected v.patch_embd.weight shape {:?}", p0_info.dimensions));
        }
        let mut p0 = decode_f32_tensor(&backing, p0_info, "v.patch_embd.weight")?;
        if let Some(&p1_info) = tmap.get("v.patch_embd.weight.1") {
            let p1 = decode_f32_tensor(&backing, p1_info, "v.patch_embd.weight.1")?;
            if p1.len() != p0.len() {
                return Err("v.patch_embd.weight.1 length mismatch".into());
            }
            for (a, b) in p0.iter_mut().zip(&p1) {
                *a += *b;
            }
        }
        let mut patch_weight = vec![0.0f32; WIDTH * PATCH_VALUES];
        for out in 0..WIDTH {
            for c in 0..3 {
                for py in 0..PATCH {
                    for px in 0..PATCH {
                        patch_weight[out * PATCH_VALUES + (py * PATCH + px) * 3 + c] =
                            p0[((out * 3 + c) * PATCH + py) * PATCH + px];
                    }
                }
            }
        }

        let pos_info = get("v.position_embd.weight")?;
        if pos_info.dimensions.len() != 2 || pos_info.dimensions[0] as usize != WIDTH {
            return Err(format!("unexpected v.position_embd.weight shape {:?}", pos_info.dimensions));
        }
        let pos_count = pos_info.dimensions[1] as usize;
        let pgrid = (pos_count as f64).sqrt().round() as usize;
        if pgrid * pgrid != pos_count {
            return Err(format!("v.position_embd.weight count {pos_count} is not a square"));
        }
        let pos_embd = decode_f32_tensor(&backing, pos_info, "v.position_embd.weight")?;

        let pre_ln_w = decode_f32_tensor(&backing, get("v.pre_ln.weight")?, "v.pre_ln.weight")?;
        let pre_ln_b = decode_f32_tensor(&backing, get("v.pre_ln.bias")?, "v.pre_ln.bias")?;
        let post_ln_w = decode_f32_tensor(&backing, get("v.post_ln.weight")?, "v.post_ln.weight")?;
        let post_ln_b = decode_f32_tensor(&backing, get("v.post_ln.bias")?, "v.post_ln.bias")?;

        let mut blocks = Vec::with_capacity(DEPTH);
        for l in 0..DEPTH {
            let pfx = |s: &str| format!("v.blk.{l}.{s}");
            blocks.push(BlockSlices {
                ln1_w: slice_1d(&pfx("ln1.weight"), WIDTH)?,
                ln1_b: slice_1d(&pfx("ln1.bias"), WIDTH)?,
                ln2_w: slice_1d(&pfx("ln2.weight"), WIDTH)?,
                ln2_b: slice_1d(&pfx("ln2.bias"), WIDTH)?,
                q_w: slice_2d(&pfx("attn_q.weight"), WIDTH, WIDTH)?,
                q_b: slice_1d(&pfx("attn_q.bias"), WIDTH)?,
                k_w: slice_2d(&pfx("attn_k.weight"), WIDTH, WIDTH)?,
                k_b: slice_1d(&pfx("attn_k.bias"), WIDTH)?,
                v_w: slice_2d(&pfx("attn_v.weight"), WIDTH, WIDTH)?,
                v_b: slice_1d(&pfx("attn_v.bias"), WIDTH)?,
                out_w: slice_2d(&pfx("attn_out.weight"), WIDTH, WIDTH)?,
                out_b: slice_1d(&pfx("attn_out.bias"), WIDTH)?,
                up_w: slice_2d(&pfx("ffn_up.weight"), WIDTH, FFN)?,
                up_b: slice_1d(&pfx("ffn_up.bias"), FFN)?,
                down_w: slice_2d(&pfx("ffn_down.weight"), FFN, WIDTH)?,
                down_b: slice_1d(&pfx("ffn_down.bias"), WIDTH)?,
            });
        }
        let mm0 = slice_2d("mm.0.weight", MERGED, ADAPTER)?;
        let mm1 = slice_2d("mm.1.weight", ADAPTER, ADAPTER)?;
        let mm2 = slice_2d("mm.2.weight", ADAPTER, ROW)?;

        Ok(Self {
            backing,
            pgrid,
            swap_pos_wh,
            patch_weight,
            pos_embd,
            pre_ln_w,
            pre_ln_b,
            post_ln_w,
            post_ln_b,
            blocks,
            mm0,
            mm1,
            mm2,
            resident: None,
        })
    }

    /// Total GPU VRAM bytes required to hold all vision weights resident.
    pub fn weight_bytes(&self) -> u64 {
        let mut total = ((self.patch_weight.len()
            + self.pre_ln_w.len()
            + self.pre_ln_b.len()
            + self.post_ln_w.len()
            + self.post_ln_b.len())
            * 4) as u64;
        for b in &self.blocks {
            for ts in [
                b.ln1_w, b.ln1_b, b.ln2_w, b.ln2_b, b.q_w, b.q_b, b.k_w, b.k_b, b.v_w, b.v_b,
                b.out_w, b.out_b, b.up_w, b.up_b, b.down_w, b.down_b,
            ] {
                total += ts.bytes as u64;
            }
        }
        total + (self.mm0.bytes + self.mm1.bytes + self.mm2.bytes) as u64
    }

    /// Upload all vision tower weights once onto `gpu` so every image encodes without PCIe streaming.
    /// On allocation failure, releases any partial buffers and leaves the streaming path active.
    pub fn preload_on(&mut self, gpu: &mut Backend) -> Result<(), String> {
        if self.resident.is_some() {
            return Ok(());
        }
        let mut allocated: Vec<Buffer> = Vec::new();
        let up_bytes = |gpu: &mut Backend, allocated: &mut Vec<Buffer>, data: &[u8]| -> Result<Buffer, String> {
            let b = gpu.upload_bytes(data)?;
            allocated.push(b);
            Ok(b)
        };
        let up_f32 = |gpu: &mut Backend, allocated: &mut Vec<Buffer>, vals: &[f32]| -> Result<Buffer, String> {
            // SAFETY: &[f32] viewed as contiguous raw bytes for upload.
            let bytes = unsafe { std::slice::from_raw_parts(vals.as_ptr().cast::<u8>(), vals.len() * 4) };
            up_bytes(gpu, allocated, bytes)
        };
        let built = (|| -> Result<ResidentWeights, String> {
            let patch_weight = up_f32(gpu, &mut allocated, &self.patch_weight)?;
            let pre_ln_w = up_f32(gpu, &mut allocated, &self.pre_ln_w)?;
            let pre_ln_b = up_f32(gpu, &mut allocated, &self.pre_ln_b)?;
            let post_ln_w = up_f32(gpu, &mut allocated, &self.post_ln_w)?;
            let post_ln_b = up_f32(gpu, &mut allocated, &self.post_ln_b)?;
            let mut blocks = Vec::with_capacity(self.blocks.len());
            for blk in &self.blocks {
                blocks.push(ResidentBlock {
                    ln1_w: up_bytes(gpu, &mut allocated, &self.slice_bytes(blk.ln1_w)?)?,
                    ln1_b: up_bytes(gpu, &mut allocated, &self.slice_bytes(blk.ln1_b)?)?,
                    ln2_w: up_bytes(gpu, &mut allocated, &self.slice_bytes(blk.ln2_w)?)?,
                    ln2_b: up_bytes(gpu, &mut allocated, &self.slice_bytes(blk.ln2_b)?)?,
                    q_w: up_bytes(gpu, &mut allocated, &self.slice_bytes(blk.q_w)?)?,
                    q_b: up_bytes(gpu, &mut allocated, &self.slice_bytes(blk.q_b)?)?,
                    k_w: up_bytes(gpu, &mut allocated, &self.slice_bytes(blk.k_w)?)?,
                    k_b: up_bytes(gpu, &mut allocated, &self.slice_bytes(blk.k_b)?)?,
                    v_w: up_bytes(gpu, &mut allocated, &self.slice_bytes(blk.v_w)?)?,
                    v_b: up_bytes(gpu, &mut allocated, &self.slice_bytes(blk.v_b)?)?,
                    out_w: up_bytes(gpu, &mut allocated, &self.slice_bytes(blk.out_w)?)?,
                    out_b: up_bytes(gpu, &mut allocated, &self.slice_bytes(blk.out_b)?)?,
                    up_w: up_bytes(gpu, &mut allocated, &self.slice_bytes(blk.up_w)?)?,
                    up_b: up_bytes(gpu, &mut allocated, &self.slice_bytes(blk.up_b)?)?,
                    down_w: up_bytes(gpu, &mut allocated, &self.slice_bytes(blk.down_w)?)?,
                    down_b: up_bytes(gpu, &mut allocated, &self.slice_bytes(blk.down_b)?)?,
                });
            }
            let mm0 = up_bytes(gpu, &mut allocated, &self.slice_bytes(self.mm0)?)?;
            let mm1 = up_bytes(gpu, &mut allocated, &self.slice_bytes(self.mm1)?)?;
            let mm2 = up_bytes(gpu, &mut allocated, &self.slice_bytes(self.mm2)?)?;
            Ok(ResidentWeights {
                patch_weight,
                pre_ln_w,
                pre_ln_b,
                post_ln_w,
                post_ln_b,
                blocks,
                mm0,
                mm1,
                mm2,
            })
        })();
        match built {
            Ok(res) => {
                self.resident = Some(res);
                Ok(())
            }
            Err(err) => {
                for b in allocated {
                    let _ = gpu.release_buffer(b);
                }
                Err(err)
            }
        }
    }

    fn slice_bytes(&self, s: TensorSlice) -> Result<Cow<'_, [u8]>, String> {
        self.backing.read_range(s.offset, s.bytes)
    }

    /// Build `[n_tok, PATCH_VALUES]` normalized pixels and `[n_tok, WIDTH]` interpolated position
    /// embeddings directly in `sp_perm` (window-grouped) order.
    fn build_inputs(&self, img: &Prepared, layout: &ImageLayout) -> (Vec<f32>, Vec<f32>) {
        let patch_h = img.patch_h();
        let patch_w = img.patch_w();
        let img_w = img.rgb.width;
        let mut pixels = vec![0.0f32; layout.n_tok * PATCH_VALUES];
        let mut pos_out = vec![0.0f32; layout.n_tok * WIDTH];

        // Precompute bilinear position table in raster order (matching muse-glimmer.cpp).
        let (pos_w_out, pos_h_out) = if self.swap_pos_wh { (patch_h, patch_w) } else { (patch_w, patch_h) };
        let mut pos_raster = vec![0.0f32; layout.n_tok * WIDTH];
        for py in 0..pos_h_out {
            let ytaps = bilinear_taps(py, pos_h_out, self.pgrid);
            for px in 0..pos_w_out {
                let xtaps = bilinear_taps(px, pos_w_out, self.pgrid);
                let dst = &mut pos_raster[(py * pos_w_out + px) * WIDTH..][..WIDTH];
                for (yi, yw) in ytaps {
                    for (xi, xw) in xtaps {
                        let w = yw * xw;
                        let src = &self.pos_embd[(yi * self.pgrid + xi) * WIDTH..][..WIDTH];
                        for (d, &s) in dst.iter_mut().zip(src) {
                            *d += s * w;
                        }
                    }
                }
            }
        }

        for (i, &orig) in layout.sp_perm.iter().enumerate() {
            let gy = orig / patch_w;
            let gx = orig % patch_w;
            let y0 = gy * PATCH;
            let x0 = gx * PATCH;
            let dst_p = &mut pixels[i * PATCH_VALUES..(i + 1) * PATCH_VALUES];
            for py in 0..PATCH {
                let row_base = (y0 + py) * img_w;
                for px in 0..PATCH {
                    let pix = (row_base + x0 + px) * 3;
                    let out_off = (py * PATCH + px) * 3;
                    for c in 0..3 {
                        dst_p[out_off + c] = (f32::from(img.rgb.pixels[pix + c]) - 127.5) / 127.5;
                    }
                }
            }
            pos_out[i * WIDTH..(i + 1) * WIDTH].copy_from_slice(&pos_raster[orig * WIDTH..(orig + 1) * WIDTH]);
        }
        (pixels, pos_out)
    }

    /// Encode one or more prepared images on GPU 0 using temporary buffers (0 permanent VRAM).
    pub fn encode_all_on(&self, gpu: &mut Backend, images: &[&Prepared], half_gemm: bool) -> Result<Vec<Vec<f32>>, String> {
        if images.is_empty() {
            return Ok(Vec::new());
        }
        self.backing.check_unchanged()?;
        let started = Instant::now();
        let mut results = Vec::with_capacity(images.len());
        let mut total_tokens = 0usize;
        for &img in images {
            total_tokens += img.tokens();
            results.push(self.encode_one(gpu, img, half_gemm)?);
        }
        if results.iter().any(|r| !r.iter().all(|v| v.is_finite())) {
            return Err("Muse-Glimmer vision encoder produced non-finite values".into());
        }
        eprintln!(
            "Straydog vision: {} image(s) of {} tokens on the GPU in {:.2} s",
            images.len(),
            total_tokens,
            started.elapsed().as_secs_f64()
        );
        Ok(results)
    }

    fn encode_one(&self, gpu: &mut Backend, img: &Prepared, half_gemm: bool) -> Result<Vec<f32>, String> {
        let layout = build_layout(img.patch_h(), img.patch_w(), self.pgrid);
        let n_tok = layout.n_tok;
        let n_out = layout.n_out;
        let (pixels, pos_emb) = self.build_inputs(img, &layout);

        if let Some(res) = &self.resident {
            return self.encode_one_resident(gpu, res, &layout, &pixels, &pos_emb, half_gemm);
        }

        // Allocate temporary device buffers (released before returning so permanent VRAM stays 0).
        let max_w_bytes = self
            .blocks
            .iter()
            .flat_map(|b| [b.q_w.bytes, b.k_w.bytes, b.v_w.bytes, b.out_w.bytes, b.up_w.bytes, b.down_w.bytes])
            .chain([self.mm0.bytes, self.mm1.bytes, self.mm2.bytes, self.patch_weight.len() * 4])
            .max()
            .unwrap_or(0) as u64;

        let chunk = n_tok.min(FFN_CHUNK);
        let mid_elems = (chunk * FFN).max(n_tok * WIDTH).max(n_out * MERGED).max(n_out * ROW);

        let mut bufs: Vec<Buffer> = Vec::new();
        let alloc = |gpu: &mut Backend, bufs: &mut Vec<Buffer>, bytes: u64| -> Result<Buffer, String> {
            let b = gpu.buffer(bytes)?;
            bufs.push(b);
            Ok(b)
        };
        let run_res = (|| -> Result<Vec<f32>, String> {
            let b_x = alloc(gpu, &mut bufs, (n_tok * WIDTH * 4) as u64)?;
            let b_norm = alloc(gpu, &mut bufs, (n_tok * WIDTH * 4) as u64)?;
            let b_q = alloc(gpu, &mut bufs, (n_tok * WIDTH * 4) as u64)?;
            let b_k = alloc(gpu, &mut bufs, (n_tok * WIDTH * 4) as u64)?;
            let b_v = alloc(gpu, &mut bufs, (n_tok * WIDTH * 4) as u64)?;
            let b_qh = alloc(gpu, &mut bufs, (n_tok * WIDTH * 2) as u64)?;
            let b_kh = alloc(gpu, &mut bufs, (n_tok * WIDTH * 2) as u64)?;
            let b_vh = alloc(gpu, &mut bufs, (n_tok * WIDTH * 2) as u64)?;
            let b_mid = alloc(gpu, &mut bufs, (mid_elems * 4) as u64)?;
            let b_pos_w = alloc(gpu, &mut bufs, (n_tok * 4) as u64)?;
            let b_pos_h = alloc(gpu, &mut bufs, (n_tok * 4) as u64)?;
            let b_w = alloc(gpu, &mut bufs, max_w_bytes.max(256))?;
            let b_w2 = alloc(gpu, &mut bufs, max_w_bytes.max(256))?;
            let b_vec0 = alloc(gpu, &mut bufs, (FFN * 4) as u64)?;
            let b_vec1 = alloc(gpu, &mut bufs, (FFN * 4) as u64)?;
            let b_vec2 = alloc(gpu, &mut bufs, (WIDTH * 4) as u64)?;
            let b_scratch = alloc(gpu, &mut bufs, SCRATCH_BYTES)?;
            let b_pixels = alloc(gpu, &mut bufs, (n_tok * PATCH_VALUES * 4) as u64)?;

            let res = (|| -> Result<Vec<f32>, String> {
                gpu.write_buffer(&b_pos_w, 0, &layout.pos_w)?;
                gpu.write_buffer(&b_pos_h, 0, &layout.pos_h)?;
                gpu.write_buffer(&b_pixels, 0, &pixels)?;
                gpu.write_buffer(&b_w, 0, &self.patch_weight)?;
                gpu.write_buffer(&b_x, 0, &pos_emb)?;

                // 1. Patch projection: b_norm = pixels @ patch_weight^T, then x = pos_emb + b_norm
                gpu.linear_gemm(
                    &b_w,
                    0, // F32
                    WIDTH as u64,
                    PATCH_VALUES as u64,
                    0,
                    b_pixels.base(),
                    PATCH_VALUES as u64,
                    n_tok as u64,
                    b_norm.base(),
                    WIDTH as u64,
                    &b_scratch,
                    half_gemm,
                )?;
                gpu.muse_vision_res_add_bias(b_x.base(), b_norm.base() as P, None, n_tok as u64, WIDTH as u64)?;

                // 2. Pre-LayerNorm
                gpu.write_buffer(&b_vec0, 0, &self.pre_ln_w)?;
                gpu.write_buffer(&b_vec1, 0, &self.pre_ln_b)?;
                gpu.muse_vision_layer_norm(
                    b_x.base() as P,
                    b_vec0.base() as P,
                    b_vec1.base() as P,
                    n_tok as u64,
                    WIDTH as u64,
                    LAYER_NORM_EPS,
                    b_x.base(),
                )?;

                // 3. 50 ViT layers (stream each weight matrix on demand from mmap)
                let global_off = [0u64];
                let global_len = [n_tok as u64];
                for (l, blk) in self.blocks.iter().enumerate() {
                    // ln1(x) -> b_norm
                    gpu.write_buffer(&b_vec0, 0, &*self.slice_bytes(blk.ln1_w)?)?;
                    gpu.write_buffer(&b_vec1, 0, &*self.slice_bytes(blk.ln1_b)?)?;
                    gpu.muse_vision_layer_norm(
                        b_x.base() as P,
                        b_vec0.base() as P,
                        b_vec1.base() as P,
                        n_tok as u64,
                        WIDTH as u64,
                        LAYER_NORM_EPS,
                        b_norm.base(),
                    )?;

                    // Q, K, V projections
                    for (ts, dst) in [(blk.q_w, b_q.base()), (blk.k_w, b_k.base()), (blk.v_w, b_v.base())] {
                        gpu.write_buffer(&b_w, 0, &*self.slice_bytes(ts)?)?;
                        gpu.linear_gemm(
                            &b_w,
                            ts.kind,
                            ts.rows as u64,
                            ts.cols as u64,
                            0,
                            b_norm.base(),
                            WIDTH as u64,
                            n_tok as u64,
                            dst,
                            WIDTH as u64,
                            &b_scratch,
                            half_gemm,
                        )?;
                    }
                    gpu.write_buffer(&b_vec0, 0, &*self.slice_bytes(blk.q_b)?)?;
                    gpu.write_buffer(&b_vec1, 0, &*self.slice_bytes(blk.k_b)?)?;
                    gpu.write_buffer(&b_vec2, 0, &*self.slice_bytes(blk.v_b)?)?;
                    gpu.muse_vision_bias_rope_qkv(
                        b_q.base() as P,
                        b_k.base() as P,
                        b_v.base() as P,
                        b_vec0.base() as P,
                        b_vec1.base() as P,
                        b_vec2.base() as P,
                        b_pos_w.base() as P,
                        b_pos_h.base() as P,
                        n_tok as u64,
                        HEADS as u64,
                        HEAD_DIM as u64,
                        ROPE_THETA,
                        b_qh.base(),
                        b_kh.base(),
                        b_vh.base(),
                    )?;

                    // Global attention every 4th layer and on final layer; else sparse 32x32 windows.
                    let is_global = (l + 1) % SPARSE_FACTOR == 0 || l == DEPTH - 1;
                    let (w_off, w_len): (&[u64], &[u64]) = if is_global {
                        (&global_off, &global_len)
                    } else {
                        (&layout.win_offsets, &layout.win_lens)
                    };
                    gpu.muse_vision_attn(
                        b_qh.base() as P,
                        b_kh.base() as P,
                        b_vh.base() as P,
                        w_off,
                        w_len,
                        n_tok as u64,
                        HEADS as u64,
                        HEAD_DIM as u64,
                        &b_scratch,
                        b_norm.base(),
                    )?;

                    // attn_out + residual
                    gpu.write_buffer(&b_w, 0, &*self.slice_bytes(blk.out_w)?)?;
                    gpu.linear_gemm(
                        &b_w,
                        blk.out_w.kind,
                        blk.out_w.rows as u64,
                        blk.out_w.cols as u64,
                        0,
                        b_norm.base(),
                        WIDTH as u64,
                        n_tok as u64,
                        b_q.base(),
                        WIDTH as u64,
                        &b_scratch,
                        half_gemm,
                    )?;
                    gpu.write_buffer(&b_vec0, 0, &*self.slice_bytes(blk.out_b)?)?;
                    gpu.muse_vision_res_add_bias(
                        b_x.base(),
                        b_q.base() as P,
                        Some(b_vec0.base() as P),
                        n_tok as u64,
                        WIDTH as u64,
                    )?;

                    // ln2(x) -> b_norm
                    gpu.write_buffer(&b_vec0, 0, &*self.slice_bytes(blk.ln2_w)?)?;
                    gpu.write_buffer(&b_vec1, 0, &*self.slice_bytes(blk.ln2_b)?)?;
                    gpu.muse_vision_layer_norm(
                        b_x.base() as P,
                        b_vec0.base() as P,
                        b_vec1.base() as P,
                        n_tok as u64,
                        WIDTH as u64,
                        LAYER_NORM_EPS,
                        b_norm.base(),
                    )?;

                    // FFN in chunks of FFN_CHUNK rows to cap temporary VRAM: up -> bias+gelu -> down -> res+bias
                    gpu.write_buffer(&b_w, 0, &*self.slice_bytes(blk.up_w)?)?;
                    gpu.write_buffer(&b_w2, 0, &*self.slice_bytes(blk.down_w)?)?;
                    gpu.write_buffer(&b_vec0, 0, &*self.slice_bytes(blk.up_b)?)?;
                    gpu.write_buffer(&b_vec1, 0, &*self.slice_bytes(blk.down_b)?)?;
                    for off in (0..n_tok).step_by(FFN_CHUNK) {
                        let c = (n_tok - off).min(FFN_CHUNK);
                        gpu.linear_gemm(
                            &b_w,
                            blk.up_w.kind,
                            blk.up_w.rows as u64,
                            blk.up_w.cols as u64,
                            0,
                            b_norm.at(off * WIDTH),
                            WIDTH as u64,
                            c as u64,
                            b_mid.base(),
                            FFN as u64,
                            &b_scratch,
                            half_gemm,
                        )?;
                        gpu.muse_vision_bias_gelu(
                            b_mid.base() as P,
                            Some(b_vec0.base() as P),
                            c as u64,
                            FFN as u64,
                            b_mid.base(),
                        )?;
                        gpu.linear_gemm(
                            &b_w2,
                            blk.down_w.kind,
                            blk.down_w.rows as u64,
                            blk.down_w.cols as u64,
                            0,
                            b_mid.base(),
                            FFN as u64,
                            c as u64,
                            b_q.at(off * WIDTH),
                            WIDTH as u64,
                            &b_scratch,
                            half_gemm,
                        )?;
                    }
                    gpu.muse_vision_res_add_bias(
                        b_x.base(),
                        b_q.base() as P,
                        Some(b_vec1.base() as P),
                        n_tok as u64,
                        WIDTH as u64,
                    )?;
                }

                // 4. Post-LayerNorm
                gpu.write_buffer(&b_vec0, 0, &self.post_ln_w)?;
                gpu.write_buffer(&b_vec1, 0, &self.post_ln_b)?;
                gpu.muse_vision_layer_norm(
                    b_x.base() as P,
                    b_vec0.base() as P,
                    b_vec1.base() as P,
                    n_tok as u64,
                    WIDTH as u64,
                    LAYER_NORM_EPS,
                    b_x.base(),
                )?;

                // 5. Un-permute + 2x2 channel-outer pixel shuffle -> b_mid [n_out, 6144]
                gpu.write_buffer(&b_pos_w, 0, &layout.gather)?;
                gpu.muse_vision_pixel_shuffle(
                    b_x.base() as P,
                    b_pos_w.base() as P,
                    n_out as u64,
                    WIDTH as u64,
                    b_mid.base(),
                )?;

                // 6. 3-layer Adapter + LLM projection: mm.0 (6144->4096) -> GELU -> mm.1 (4096->4096) -> GELU -> mm.2 (4096->6656)
                // b_q has capacity n_tok * 1536 = 4 * n_out * 1536 = n_out * 6144 >= n_out * 4096!
                gpu.write_buffer(&b_w, 0, &*self.slice_bytes(self.mm0)?)?;
                gpu.linear_gemm(
                    &b_w,
                    self.mm0.kind,
                    ADAPTER as u64,
                    MERGED as u64,
                    0,
                    b_mid.base(),
                    MERGED as u64,
                    n_out as u64,
                    b_q.base(),
                    ADAPTER as u64,
                    &b_scratch,
                    half_gemm,
                )?;
                gpu.muse_vision_bias_gelu(b_q.base() as P, None, n_out as u64, ADAPTER as u64, b_q.base())?;

                gpu.write_buffer(&b_w, 0, &*self.slice_bytes(self.mm1)?)?;
                gpu.linear_gemm(
                    &b_w,
                    self.mm1.kind,
                    ADAPTER as u64,
                    ADAPTER as u64,
                    0,
                    b_q.base(),
                    ADAPTER as u64,
                    n_out as u64,
                    b_k.base(),
                    ADAPTER as u64,
                    &b_scratch,
                    half_gemm,
                )?;
                gpu.muse_vision_bias_gelu(b_k.base() as P, None, n_out as u64, ADAPTER as u64, b_k.base())?;

                gpu.write_buffer(&b_w, 0, &*self.slice_bytes(self.mm2)?)?;
                gpu.linear_gemm(
                    &b_w,
                    self.mm2.kind,
                    ROW as u64,
                    ADAPTER as u64,
                    0,
                    b_k.base(),
                    ADAPTER as u64,
                    n_out as u64,
                    b_mid.base(),
                    ROW as u64,
                    &b_scratch,
                    half_gemm,
                )?;

                let mut out = vec![0.0f32; n_out * ROW];
                gpu.read_buffer(&b_mid, 0, &mut out)?;
                Ok(out)
            })();

            res
        })();

        for buf in bufs {
            let _ = gpu.release_buffer(buf);
        }
        run_res
    }

    fn encode_one_resident(
        &self,
        gpu: &mut Backend,
        res: &ResidentWeights,
        layout: &ImageLayout,
        pixels: &[f32],
        pos_emb: &[f32],
        half_gemm: bool,
    ) -> Result<Vec<f32>, String> {
        let n_tok = layout.n_tok;
        let n_out = layout.n_out;
        let chunk = n_tok.min(FFN_CHUNK);
        let mid_elems = (chunk * FFN).max(n_tok * WIDTH).max(n_out * MERGED).max(n_out * ROW);

        let mut bufs: Vec<Buffer> = Vec::new();
        let alloc = |gpu: &mut Backend, bufs: &mut Vec<Buffer>, bytes: u64| -> Result<Buffer, String> {
            let b = gpu.buffer(bytes)?;
            bufs.push(b);
            Ok(b)
        };
        let run_res = (|| -> Result<Vec<f32>, String> {
            let b_x = alloc(gpu, &mut bufs, (n_tok * WIDTH * 4) as u64)?;
            let b_norm = alloc(gpu, &mut bufs, (n_tok * WIDTH * 4) as u64)?;
            let b_q = alloc(gpu, &mut bufs, (n_tok * WIDTH * 4) as u64)?;
            let b_k = alloc(gpu, &mut bufs, (n_tok * WIDTH * 4) as u64)?;
            let b_v = alloc(gpu, &mut bufs, (n_tok * WIDTH * 4) as u64)?;
            let b_qh = alloc(gpu, &mut bufs, (n_tok * WIDTH * 2) as u64)?;
            let b_kh = alloc(gpu, &mut bufs, (n_tok * WIDTH * 2) as u64)?;
            let b_vh = alloc(gpu, &mut bufs, (n_tok * WIDTH * 2) as u64)?;
            let b_mid = alloc(gpu, &mut bufs, (mid_elems * 4) as u64)?;
            let b_pos_w = alloc(gpu, &mut bufs, (n_tok * 4) as u64)?;
            let b_pos_h = alloc(gpu, &mut bufs, (n_tok * 4) as u64)?;
            let b_scratch = alloc(gpu, &mut bufs, SCRATCH_BYTES)?;
            let b_pixels = alloc(gpu, &mut bufs, (n_tok * PATCH_VALUES * 4) as u64)?;

            let out = (|| -> Result<Vec<f32>, String> {
                gpu.write_buffer(&b_pos_w, 0, &layout.pos_w)?;
                gpu.write_buffer(&b_pos_h, 0, &layout.pos_h)?;
                gpu.write_buffer(&b_pixels, 0, pixels)?;
                gpu.write_buffer(&b_x, 0, pos_emb)?;

                gpu.linear_gemm(
                    &res.patch_weight,
                    0,
                    WIDTH as u64,
                    PATCH_VALUES as u64,
                    0,
                    b_pixels.base(),
                    PATCH_VALUES as u64,
                    n_tok as u64,
                    b_norm.base(),
                    WIDTH as u64,
                    &b_scratch,
                    half_gemm,
                )?;
                gpu.muse_vision_res_add_bias(b_x.base(), b_norm.base() as P, None, n_tok as u64, WIDTH as u64)?;
                gpu.muse_vision_layer_norm(
                    b_x.base() as P,
                    res.pre_ln_w.base() as P,
                    res.pre_ln_b.base() as P,
                    n_tok as u64,
                    WIDTH as u64,
                    LAYER_NORM_EPS,
                    b_x.base(),
                )?;

                let global_off = [0u64];
                let global_len = [n_tok as u64];
                for (l, (blk, rblk)) in self.blocks.iter().zip(&res.blocks).enumerate() {
                    gpu.muse_vision_layer_norm(
                        b_x.base() as P,
                        rblk.ln1_w.base() as P,
                        rblk.ln1_b.base() as P,
                        n_tok as u64,
                        WIDTH as u64,
                        LAYER_NORM_EPS,
                        b_norm.base(),
                    )?;
                    let qkv = [
                        crate::ops::Linear { weights: rblk.q_w, kind: blk.q_w.kind, rows: blk.q_w.rows as u64, cols: blk.q_w.cols as u64, first_row: 0, input: b_norm.base(), output: b_q.base() },
                        crate::ops::Linear { weights: rblk.k_w, kind: blk.k_w.kind, rows: blk.k_w.rows as u64, cols: blk.k_w.cols as u64, first_row: 0, input: b_norm.base(), output: b_k.base() },
                        crate::ops::Linear { weights: rblk.v_w, kind: blk.v_w.kind, rows: blk.v_w.rows as u64, cols: blk.v_w.cols as u64, first_row: 0, input: b_norm.base(), output: b_v.base() },
                    ];
                    gpu.linears(&qkv, n_tok as u64, WIDTH as u64, WIDTH as u64, &b_scratch)?;
                    gpu.muse_vision_bias_rope_qkv(
                        b_q.base() as P,
                        b_k.base() as P,
                        b_v.base() as P,
                        rblk.q_b.base() as P,
                        rblk.k_b.base() as P,
                        rblk.v_b.base() as P,
                        b_pos_w.base() as P,
                        b_pos_h.base() as P,
                        n_tok as u64,
                        HEADS as u64,
                        HEAD_DIM as u64,
                        ROPE_THETA,
                        b_qh.base(),
                        b_kh.base(),
                        b_vh.base(),
                    )?;
                    let is_global = (l + 1) % SPARSE_FACTOR == 0 || l == DEPTH - 1;
                    let (w_off, w_len): (&[u64], &[u64]) = if is_global {
                        (&global_off, &global_len)
                    } else {
                        (&layout.win_offsets, &layout.win_lens)
                    };
                    gpu.muse_vision_attn(
                        b_qh.base() as P,
                        b_kh.base() as P,
                        b_vh.base() as P,
                        w_off,
                        w_len,
                        n_tok as u64,
                        HEADS as u64,
                        HEAD_DIM as u64,
                        &b_scratch,
                        b_norm.base(),
                    )?;
                    gpu.linear_gemm(
                        &rblk.out_w,
                        blk.out_w.kind,
                        blk.out_w.rows as u64,
                        blk.out_w.cols as u64,
                        0,
                        b_norm.base(),
                        WIDTH as u64,
                        n_tok as u64,
                        b_q.base(),
                        WIDTH as u64,
                        &b_scratch,
                        half_gemm,
                    )?;
                    gpu.muse_vision_res_add_bias(
                        b_x.base(),
                        b_q.base() as P,
                        Some(rblk.out_b.base() as P),
                        n_tok as u64,
                        WIDTH as u64,
                    )?;
                    gpu.muse_vision_layer_norm(
                        b_x.base() as P,
                        rblk.ln2_w.base() as P,
                        rblk.ln2_b.base() as P,
                        n_tok as u64,
                        WIDTH as u64,
                        LAYER_NORM_EPS,
                        b_norm.base(),
                    )?;
                    for off in (0..n_tok).step_by(FFN_CHUNK) {
                        let c = (n_tok - off).min(FFN_CHUNK);
                        gpu.linear_gemm(
                            &rblk.up_w,
                            blk.up_w.kind,
                            blk.up_w.rows as u64,
                            blk.up_w.cols as u64,
                            0,
                            b_norm.at(off * WIDTH),
                            WIDTH as u64,
                            c as u64,
                            b_mid.base(),
                            FFN as u64,
                            &b_scratch,
                            half_gemm,
                        )?;
                        gpu.muse_vision_bias_gelu(
                            b_mid.base() as P,
                            Some(rblk.up_b.base() as P),
                            c as u64,
                            FFN as u64,
                            b_mid.base(),
                        )?;
                        gpu.linear_gemm(
                            &rblk.down_w,
                            blk.down_w.kind,
                            blk.down_w.rows as u64,
                            blk.down_w.cols as u64,
                            0,
                            b_mid.base(),
                            FFN as u64,
                            c as u64,
                            b_q.at(off * WIDTH),
                            WIDTH as u64,
                            &b_scratch,
                            half_gemm,
                        )?;
                    }
                    gpu.muse_vision_res_add_bias(
                        b_x.base(),
                        b_q.base() as P,
                        Some(rblk.down_b.base() as P),
                        n_tok as u64,
                        WIDTH as u64,
                    )?;
                }

                gpu.muse_vision_layer_norm(
                    b_x.base() as P,
                    res.post_ln_w.base() as P,
                    res.post_ln_b.base() as P,
                    n_tok as u64,
                    WIDTH as u64,
                    LAYER_NORM_EPS,
                    b_x.base(),
                )?;
                gpu.write_buffer(&b_pos_w, 0, &layout.gather)?;
                gpu.muse_vision_pixel_shuffle(
                    b_x.base() as P,
                    b_pos_w.base() as P,
                    n_out as u64,
                    WIDTH as u64,
                    b_mid.base(),
                )?;
                gpu.linear_gemm(
                    &res.mm0,
                    self.mm0.kind,
                    ADAPTER as u64,
                    MERGED as u64,
                    0,
                    b_mid.base(),
                    MERGED as u64,
                    n_out as u64,
                    b_q.base(),
                    ADAPTER as u64,
                    &b_scratch,
                    half_gemm,
                )?;
                gpu.muse_vision_bias_gelu(b_q.base() as P, None, n_out as u64, ADAPTER as u64, b_q.base())?;
                gpu.linear_gemm(
                    &res.mm1,
                    self.mm1.kind,
                    ADAPTER as u64,
                    ADAPTER as u64,
                    0,
                    b_q.base(),
                    ADAPTER as u64,
                    n_out as u64,
                    b_k.base(),
                    ADAPTER as u64,
                    &b_scratch,
                    half_gemm,
                )?;
                gpu.muse_vision_bias_gelu(b_k.base() as P, None, n_out as u64, ADAPTER as u64, b_k.base())?;
                gpu.linear_gemm(
                    &res.mm2,
                    self.mm2.kind,
                    ROW as u64,
                    ADAPTER as u64,
                    0,
                    b_k.base(),
                    ADAPTER as u64,
                    n_out as u64,
                    b_mid.base(),
                    ROW as u64,
                    &b_scratch,
                    half_gemm,
                )?;

                let mut out = vec![0.0f32; n_out * ROW];
                gpu.read_buffer(&b_mid, 0, &mut out)?;
                Ok(out)
            })();

            out
        })();

        for buf in bufs {
            let _ = gpu.release_buffer(buf);
        }
        run_res
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn grid_size_preserves_aspect_and_respects_1024_cap() {
        // 896x896 -> 32x32 = 1024
        assert_eq!(grid_size(896, 896).unwrap(), (32, 32));
        // 1920x1080 (16:9) -> capped <= 1024, preserves ~16:9
        let (r, c) = grid_size(1920, 1080).unwrap();
        assert!(r * c <= MAX_TOKENS);
        assert!((c as f64 / r as f64 - 16.0 / 9.0).abs() < 0.15, "got {r}x{c}");
        // Small 28x28 -> 1x1
        assert_eq!(grid_size(28, 28).unwrap(), (1, 1));
    }

    #[test]
    fn layout_permutations_and_pixel_shuffle_are_bijections() {
        let layout = build_layout(36, 40, 32);
        assert_eq!(layout.n_tok, 36 * 40);
        assert_eq!(layout.n_out, 18 * 20);
        assert_eq!(layout.win_lens.iter().sum::<u64>() as usize, layout.n_tok);
        let mut seen = vec![false; layout.n_tok];
        for &g in &layout.gather {
            let idx = g as usize;
            assert!(!seen[idx], "duplicate gather index {idx}");
            seen[idx] = true;
        }
        assert!(seen.into_iter().all(|v| v));
    }
}
