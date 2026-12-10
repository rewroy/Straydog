//! Inkling-2-Mini's images, as transformers' `Inkling2ImageProcessor` and `Inkling2VisionModel` read them (5.27.0).
//!
//! An image is not resized: it is padded (right and bottom, with -1 before the scaling) to a multiple of 40 pixels both ways and each
//! 40x40 square is one of the model's tokens, read as four 20x20 patches. A transparent image is laid over a checkerboard of 8-pixel
//! squares (204 and 153) first. Values are `(x - 127.5) / 127.5` in F32, as the processor's fused rescale and normalize gives them.
//! The tower: a class token and the patches (each a linear map of its 1,200 values plus a position embedding interpolated
//! bilinearly from a 32x32 table to the image's patch grid), LayerNorm, 23 pre-norm blocks of full attention (16 heads of 64, an axial
//! rope over pairs of values: 16 pairs by the patch's column, 16 by its row, the class token unturned) and a GELU MLP, each branch
//! scaled per value; then each 2x2 block of patches, one row of 4096, through two linear maps with a GELU between to the text model's
//! 2304. The prompt holds `<|content_image|>` and then one `<|unused_200054|>` a token, whose embeddings these rows replace.
//!
//! The weights are Unsloth's `mmproj-F16.gguf`, the checkpoint's BF16 values as F16 (each the same value; the patch map stored as a
//! convolution's, [out][channel][row][column], which [`Encoder`] turns to the processor's (row, column, channel) order).

use crate::gpu::Backend;
use crate::pinned::Pinned;
use crate::vision::Rgb;

/// A patch's side, and a token's (2x2 patches), in pixels.
pub const PATCH: usize = 20;
pub const TILE: usize = 40;
const MERGE: usize = 2;
const WIDTH: usize = 1024;
const FFN: usize = 4096;
const DEPTH: usize = 23;
const GRID: usize = 32;
const MIDDLE: usize = 4096;
/// The text model's width: an image token's row.
pub const ROW: usize = 2304;
const PAIRS: usize = 32;
const PATCH_VALUES: usize = PATCH * PATCH * 3;
const THETA: f32 = 10_000.0;

/// The most tokens an image takes (an image of more is scaled down to fit): 4,096 is a 2560x2560 image's, 2,560 a 2560x1600 one's.
pub const MAX_TOKENS: usize = 4096;

/// `<|unused_200054|>`: the token whose embedding an image's row replaces, one a token.
pub const IMAGE_TOKEN: u32 = 200_054;

/// What opens an image's part of a message, where a text part has `<|content_text|>`.
pub const CONTENT_IMAGE: &str = "<|content_image|>";
pub const CONTENT_TEXT: &str = "<|content_text|>";

/// An image ready for the tower: its token grid and its pixels (laid over the checkerboard where it had transparency, scaled down
/// where it had more than [`MAX_TOKENS`] tokens).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Prepared {
    /// Its tokens' grid: rows and columns of 40x40 squares.
    pub rows: usize,
    pub columns: usize,
    rgb: Rgb,
}

impl Prepared {
    /// The tokens its span takes.
    pub fn tokens(&self) -> usize {
        self.rows * self.columns
    }

    fn patches(&self) -> usize {
        self.tokens() * MERGE * MERGE
    }

    /// The processor's value of pixel (`y`, `x`) channel `c`, the padding's included.
    fn value(&self, y: usize, x: usize, c: usize) -> f32 {
        let raw = if y < self.rgb.height && x < self.rgb.width { f32::from(self.rgb.pixels[(y * self.rgb.width + x) * 3 + c]) } else { -1.0 };
        (raw - 127.5) / 127.5
    }

    /// Each patch's 1,200 values (row, column, channel) as F16 bits, the patches in the tower's order: the tokens in reading order, a
    /// token's four patches by row then column.
    fn pixels(&self) -> Vec<u16> {
        let mut values = Vec::with_capacity(self.patches() * PATCH_VALUES);
        for (y0, x0) in self.patch_origins() {
            for py in 0..PATCH {
                for px in 0..PATCH {
                    for c in 0..3 {
                        values.push(crate::formats::f32_to_f16(self.value(y0 + py, x0 + px, c)));
                    }
                }
            }
        }
        values
    }

    /// Each patch's (row, column) in the patch grid, in the tower's order.
    fn patch_cells(&self) -> Vec<(usize, usize)> {
        let mut cells = Vec::with_capacity(self.patches());
        for ty in 0..self.rows {
            for tx in 0..self.columns {
                for my in 0..MERGE {
                    for mx in 0..MERGE {
                        cells.push((ty * MERGE + my, tx * MERGE + mx));
                    }
                }
            }
        }
        cells
    }

    fn patch_origins(&self) -> impl Iterator<Item = (usize, usize)> + '_ {
        self.patch_cells().into_iter().map(|(row, column)| (row * PATCH, column * PATCH))
    }
}

/// The token grid an image of `width` x `height` pixels takes, as it is.
pub fn grid(width: usize, height: usize) -> (usize, usize) {
    (height.div_ceil(TILE), width.div_ceil(TILE))
}

/// An image ready for the tower ([`crate::vision::decode_composited`] gives `image`). One of more than [`MAX_TOKENS`] tokens is scaled
/// down (bicubic, keeping its shape) until it fits.
pub fn prepare(image: Rgb) -> Result<Prepared, String> {
    if image.width == 0 || image.height == 0 {
        return Err("an empty image".into());
    }
    let (mut rows, mut columns) = grid(image.width, image.height);
    let image = if rows * columns > MAX_TOKENS {
        let mut scale = (MAX_TOKENS as f64 / (rows * columns) as f64).sqrt();
        loop {
            let width = ((image.width as f64 * scale).floor() as usize).max(1);
            let height = ((image.height as f64 * scale).floor() as usize).max(1);
            let (r, c) = grid(width, height);
            if r * c <= MAX_TOKENS {
                (rows, columns) = (r, c);
                break crate::vision::resize(&image, width, height);
            }
            scale *= 0.99;
        }
    } else {
        image
    };
    Ok(Prepared { rows, columns, rgb: image })
}

/// Bilinear taps (align_corners false, the border repeated) of target `index` on an axis of `size` into the table's `GRID`.
fn taps(index: usize, size: usize) -> [(usize, f32); 2] {
    let src = (index as f32 + 0.5) * GRID as f32 / size as f32 - 0.5;
    let floor = src.floor();
    [0.0f32, 1.0].map(|offset| {
        let tap = floor + offset;
        let weight = (1.0 - (src - tap).abs()).max(0.0);
        ((tap as i64).clamp(0, GRID as i64 - 1) as usize, weight)
    })
}

/// The rope's frequencies: `1 / theta^(2j / 32)`, j < 16.
fn frequencies() -> [f32; PAIRS / 2] {
    std::array::from_fn(|j| 1.0 / THETA.powf((2 * j) as f32 / PAIRS as f32))
}

/// One block's weights, read and checked: its products FP16 ([out][in]; q, k and v one after another), its vectors F32.
struct Block {
    qkv: Vec<u16>,
    out: Vec<u16>,
    up: Vec<u16>,
    down: Vec<u16>,
    /// norm1, norm1 bias, qkv bias, out bias, scale1, norm2, norm2 bias, up bias, down bias, scale2.
    vectors: [Vec<f32>; 10],
}

/// The vision tower, its weights checked against the file's tree and held in host memory (about 640 MB), run on a GPU.
pub struct Encoder {
    /// The patch map in the processor's (row, column, channel) order, FP16 [1024][1200].
    patch: Vec<u16>,
    /// The 32x32 position table, F32 [1024][1024].
    positions: Vec<f32>,
    /// The class token's row: its embedding plus its position embedding.
    class: Vec<f32>,
    pre_norm: [Vec<f32>; 2],
    blocks: Vec<Block>,
    merge_up: Vec<u16>,
    merge_down: Vec<u16>,
}

fn halves(bytes: Vec<u8>) -> Vec<u16> {
    bytes.chunks_exact(2).map(|pair| u16::from_le_bytes([pair[0], pair[1]])).collect()
}

fn floats(bytes: Vec<u8>) -> Vec<f32> {
    bytes.chunks_exact(4).map(|four| f32::from_le_bytes([four[0], four[1], four[2], four[3]])).collect()
}

const F32_KIND: u32 = 0;
const F16_KIND: u32 = 1;

impl Encoder {
    /// The tower from its pinned file, opened ([`Pinned::open`]) from the directory it lies in: each tensor's shape and kind checked
    /// against the tower's, each copied out and checked against the file's tree.
    pub fn open(file: &Pinned) -> Result<Encoder, String> {
        let header = &file.header;
        let text = |key: &str| header.metadata.get(key).and_then(|value| value.text());
        let number = |key: &str| header.metadata.get(key).and_then(|value| value.integer());
        if header.architecture != "clip" || text("clip.vision.projector_type") != Some("inkling2v") {
            return Err("it is not Inkling-2-Mini's vision projector".into());
        }
        for (key, value) in [("clip.vision.patch_size", PATCH), ("clip.vision.embedding_length", WIDTH), ("clip.vision.block_count", DEPTH),
                             ("clip.vision.attention.head_count", 16), ("clip.vision.feed_forward_length", FFN),
                             ("clip.vision.spatial_merge_size", MERGE), ("clip.vision.projection_dim", ROW)] {
            if number(key) != Some(value as i64) {
                return Err(format!("its {key} is not {value}"));
            }
        }
        let read = |name: &str, dims: &[usize], kind: u32| -> Result<Vec<u8>, String> {
            let (found, shape) = file.tensor_shape(name)?;
            if found != kind || shape != dims {
                return Err(format!("its tensor {name} is {shape:?} of kind {found}, not {dims:?} of kind {kind}"));
            }
            file.tensor_copy(name)
        };
        let vector = |name: &str, length: usize| read(name, &[length], F32_KIND).map(floats);
        let matrix = |name: &str, inputs: usize, outputs: usize| read(name, &[inputs, outputs], F16_KIND).map(halves);
        // (a convolution's [out][channel][row][column], dims listed innermost first)
        let conv = halves(read("v.patch_embd.weight", &[PATCH, PATCH, 3, WIDTH], F16_KIND)?);
        let mut patch = vec![0u16; WIDTH * PATCH_VALUES];
        for out in 0..WIDTH {
            for c in 0..3 {
                for py in 0..PATCH {
                    for px in 0..PATCH {
                        patch[out * PATCH_VALUES + (py * PATCH + px) * 3 + c] = conv[((out * 3 + c) * PATCH + py) * PATCH + px];
                    }
                }
            }
        }
        let positions = read("v.position_embd.weight", &[WIDTH, GRID * GRID], F32_KIND).map(floats)?;
        let class_embedding = vector("v.class_embd", WIDTH)?;
        let class_position = vector("v.class_position_embd.weight", WIDTH)?;
        let class = class_embedding.iter().zip(&class_position).map(|(a, b)| a + b).collect();
        let pre_norm = [vector("v.pre_ln.weight", WIDTH)?, vector("v.pre_ln.bias", WIDTH)?];
        let mut blocks = Vec::with_capacity(DEPTH);
        for block in 0..DEPTH {
            let name = |part: &str| format!("v.blk.{block}.{part}");
            let mut qkv = Vec::with_capacity(3 * WIDTH * WIDTH);
            let mut qkv_bias = Vec::with_capacity(3 * WIDTH);
            for part in ["attn_q", "attn_k", "attn_v"] {
                qkv.extend(matrix(&name(&format!("{part}.weight")), WIDTH, WIDTH)?);
                qkv_bias.extend(vector(&name(&format!("{part}.bias")), WIDTH)?);
            }
            blocks.push(Block {
                qkv,
                out: matrix(&name("attn_out.weight"), WIDTH, WIDTH)?,
                up: matrix(&name("ffn_up.weight"), WIDTH, FFN)?,
                down: matrix(&name("ffn_down.weight"), FFN, WIDTH)?,
                vectors: [vector(&name("ln1.weight"), WIDTH)?, vector(&name("ln1.bias"), WIDTH)?, qkv_bias, vector(&name("attn_out.bias"), WIDTH)?,
                          vector(&name("ls1.weight"), WIDTH)?, vector(&name("ln2.weight"), WIDTH)?, vector(&name("ln2.bias"), WIDTH)?,
                          vector(&name("ffn_up.bias"), FFN)?, vector(&name("ffn_down.bias"), WIDTH)?, vector(&name("ls2.weight"), WIDTH)?],
            });
        }
        Ok(Encoder {
            patch,
            positions,
            class,
            pre_norm,
            blocks,
            merge_up: matrix("mm.1.weight", WIDTH * MERGE * MERGE, MIDDLE)?,
            merge_down: matrix("mm.2.weight", MIDDLE, ROW)?,
        })
    }

    /// The rows before the first block of an image: the class token's, then each patch's interpolated position embedding (the patch
    /// map's product is added on the device).
    fn start_rows(&self, image: &Prepared) -> Vec<f32> {
        let (height, width) = (image.rows * MERGE, image.columns * MERGE);
        let mut rows = Vec::with_capacity((image.patches() + 1) * WIDTH);
        rows.extend_from_slice(&self.class);
        for (row, column) in image.patch_cells() {
            let (h, w) = (taps(row, height), taps(column, width));
            let mut sum = vec![0.0f32; WIDTH];
            for (ht, hw) in h {
                for (wt, ww) in w {
                    let weight = hw * ww;
                    let table = &self.positions[(ht * GRID + wt) * WIDTH..][..WIDTH];
                    for (value, entry) in sum.iter_mut().zip(table) {
                        *value += entry * weight;
                    }
                }
            }
            rows.extend(sum);
        }
        rows
    }

    /// Each row's 32 rope angles' cosines and sines: 16 by its column, then 16 by its row (1-based for the patches, 0 for the class).
    fn angles(image: &Prepared) -> (Vec<f32>, Vec<f32>) {
        let frequencies = frequencies();
        let cells = std::iter::once(None).chain(image.patch_cells().into_iter().map(Some));
        let (mut cosines, mut sines) = (Vec::new(), Vec::new());
        for cell in cells {
            let (row, column) = cell.map_or((0.0, 0.0), |(row, column)| ((row + 1) as f32, (column + 1) as f32));
            for pair in 0..PAIRS {
                let angle = if pair < PAIRS / 2 { column * frequencies[pair] } else { row * frequencies[pair - PAIRS / 2] };
                cosines.push(angle.cos());
                sines.push(angle.sin());
            }
        }
        (cosines, sines)
    }

    /// The device bytes the largest image ([`MAX_TOKENS`]) takes while it is encoded: what an engine keeps free in its budget to
    /// read images.
    pub fn device_bytes() -> Result<u64, String> {
        Ok(DevicePlaces::new(&[MAX_TOKENS * MERGE * MERGE])?.total)
    }

    /// Each image's rows ([`ROW`] values a token, its tokens in reading order), on `gpu`, chunked into batches that stay within
    /// [`Encoder::device_bytes`] so multi-image requests never exceed the VRAM reserved on GPU 0.
    pub fn encode_all_on(&self, gpu: &mut Backend, images: &[&Prepared]) -> Result<Vec<Vec<f32>>, String> {
        if images.is_empty() {
            return Ok(Vec::new());
        }
        let counts: Vec<usize> = images.iter().map(|image| image.patches()).collect();
        let limit = Self::device_bytes()?;
        let ranges = batch_ranges(&counts, limit)?;
        let started = std::time::Instant::now();
        let mut all = Vec::with_capacity(images.len());
        for range in ranges {
            let batch_counts = &counts[range.clone()];
            let batch_images = &images[range];
            let places = DevicePlaces::new(batch_counts)?;
            let let_go = gpu.make_room(places.total)?;
            let ran = gpu.buffer_unset(places.total).and_then(|buffer| {
                let ran = self.run(gpu, &buffer, &places, batch_images);
                gpu.release_buffer(buffer).and(ran)
            });
            let back = gpu.room_back(let_go);
            let rows = ran?;
            back?;
            all.extend(rows);
        }
        if all.iter().any(|rows| !rows.iter().all(|value| value.is_finite())) {
            return Err("the vision encoder's rows are not finite".into());
        }
        eprintln!("Straydog vision: {} image(s) of {} tokens on the GPU in {:.2} s", images.len(), counts.iter().sum::<usize>() / 4,
                  started.elapsed().as_secs_f64());
        Ok(all)
    }

    fn run(&self, gpu: &mut Backend, buffer: &crate::ops::Buffer, places: &DevicePlaces, images: &[&Prepared]) -> Result<Vec<Vec<f32>>, String> {
        let base = buffer.base();
        let address = |offset: u64| base.wrapping_byte_add(offset as usize);
        // Each image's rows, angles and pixels; its embedding and pre-norm.
        gpu.write_buffer(buffer, places.weights, &self.patch)?;
        gpu.write_buffer(buffer, places.vectors, &self.pre_norm[0])?;
        gpu.write_buffer(buffer, places.vectors + (WIDTH * 4) as u64, &self.pre_norm[1])?;
        for (image, at) in images.iter().zip(&places.images) {
            let (cosines, sines) = Self::angles(image);
            gpu.write_buffer(buffer, at.rows, &self.start_rows(image))?;
            gpu.write_buffer(buffer, at.cosines, &cosines)?;
            gpu.write_buffer(buffer, at.sines, &sines)?;
            gpu.write_buffer(buffer, places.scratch, &image.pixels())?;
            // SAFETY: every address lies in the buffer at the places DevicePlaces gave; the library checks each range against its allocations.
            straydog_gpu::check(unsafe {
                straydog_gpu::ffi::sd_ink_vision_embed(gpu.handle(), address(places.weights).cast_const(), address(places.scratch).cast_const(),
                                                       at.patches as u64, address(places.vectors).cast_const().cast(),
                                                       address(places.vectors + (WIDTH * 4) as u64).cast_const().cast(), address(at.rows).cast())
            }).map_err(|error| error.to_string())?;
        }
        for block in &self.blocks {
            let mut offset = places.weights;
            let mut matrix = |values: &[u16]| -> Result<*const std::ffi::c_void, String> {
                gpu.write_buffer(buffer, offset, values)?;
                let at = address(offset).cast_const();
                offset += (values.len() * 2).next_multiple_of(256) as u64;
                Ok(at)
            };
            let (qkv, out, up, down) = (matrix(&block.qkv)?, matrix(&block.out)?, matrix(&block.up)?, matrix(&block.down)?);
            let mut vectors = Vec::with_capacity(block.vectors.len());
            let mut at = places.vectors;
            for values in &block.vectors {
                gpu.write_buffer(buffer, at, values)?;
                vectors.push(address(at).cast_const());
                at += (values.len() * 4).next_multiple_of(256) as u64;
            }
            let layer = straydog_gpu::ffi::sd_ink_vision_layer {
                norm1: vectors[0], norm1_bias: vectors[1], qkv, qkv_bias: vectors[2], out, out_bias: vectors[3], scale1: vectors[4],
                norm2: vectors[5], norm2_bias: vectors[6], up, up_bias: vectors[7], down, down_bias: vectors[8], scale2: vectors[9],
            };
            for image in &places.images {
                // SAFETY: as above.
                straydog_gpu::check(unsafe {
                    straydog_gpu::ffi::sd_ink_vision_block(gpu.handle(), &layer, address(image.rows).cast(), address(image.cosines).cast_const().cast(),
                                                           address(image.sines).cast_const().cast(), (image.patches + 1) as u64,
                                                           address(places.scratch), places.scratch_bytes)
                }).map_err(|error| error.to_string())?;
            }
        }
        gpu.write_buffer(buffer, places.weights, &self.merge_up)?;
        let down_at = places.weights + (self.merge_up.len() * 2).next_multiple_of(256) as u64;
        gpu.write_buffer(buffer, down_at, &self.merge_down)?;
        let mut all = Vec::with_capacity(images.len());
        for image in &places.images {
            // SAFETY: as above.
            straydog_gpu::check(unsafe {
                straydog_gpu::ffi::sd_ink_vision_merge(gpu.handle(), address(image.rows).cast_const().cast(), address(places.weights).cast_const(),
                                                       address(down_at).cast_const(), image.patches as u64, address(places.scratch),
                                                       places.scratch_bytes, address(places.out).cast())
            }).map_err(|error| error.to_string())?;
            let mut rows = vec![0.0f32; image.patches / 4 * ROW];
            gpu.read_buffer(buffer, (places.out / 4) as usize, &mut rows)?;
            all.push(rows);
        }
        Ok(all)
    }
}

/// Where each thing lies in the one device buffer a request's images take: each image's rows (F32) and angles, then what they share:
/// the weights a block (or the merger, or the patch map) takes, its vectors, one image's rows out, the native scratch (which holds an
/// image's pixels before its embedding).
struct DevicePlaces {
    images: Vec<ImagePlaces>,
    weights: u64,
    vectors: u64,
    out: u64,
    scratch: u64,
    scratch_bytes: u64,
    total: u64,
}

struct ImagePlaces {
    patches: usize,
    rows: u64,
    cosines: u64,
    sines: u64,
}

impl DevicePlaces {
    fn new(counts: &[usize]) -> Result<DevicePlaces, String> {
        let align = |bytes: usize| bytes.next_multiple_of(256) as u64;
        let mut total = 0u64;
        let mut take = |bytes: u64| {
            let at = total;
            total += bytes;
            at
        };
        let images = counts
            .iter()
            .map(|&patches| ImagePlaces {
                patches,
                rows: take(align((patches + 1) * WIDTH * 4)),
                cosines: take(align((patches + 1) * PAIRS * 4)),
                sines: take(align((patches + 1) * PAIRS * 4)),
            })
            .collect();
        let block = align(3 * WIDTH * WIDTH * 2) + align(WIDTH * WIDTH * 2) + align(FFN * WIDTH * 2) + align(WIDTH * FFN * 2);
        let merger = align(WIDTH * 4 * MIDDLE * 2) + align(MIDDLE * ROW * 2);
        let weights = take(block.max(merger).max(align(WIDTH * PATCH_VALUES * 2)));
        let vectors = take(align(3 * WIDTH * 4) + align(FFN * 4) + 8 * align(WIDTH * 4));
        let largest = counts.iter().copied().max().unwrap_or(4);
        let out = take(align(largest / 4 * ROW * 4));
        let mut scratch_bytes = 0u64;
        // SAFETY: a plain query of sizes.
        straydog_gpu::check(unsafe { straydog_gpu::ffi::sd_ink_vision_scratch_bytes(largest as u64, &mut scratch_bytes) })
            .map_err(|error| error.to_string())?;
        let scratch_bytes = scratch_bytes.max(align(largest * PATCH_VALUES * 2));
        let scratch = take(scratch_bytes);
        Ok(DevicePlaces { images, weights, vectors, out, scratch, scratch_bytes, total })
    }
}

/// Partition image patch counts into consecutive batches whose [`DevicePlaces::total`] fits within `limit` (at least one image per
/// batch, since every [`Prepared`] image is capped at [`MAX_TOKENS`]).
fn batch_ranges(counts: &[usize], limit: u64) -> Result<Vec<std::ops::Range<usize>>, String> {
    let mut ranges = Vec::new();
    let mut start = 0;
    while start < counts.len() {
        let mut end = start + 1;
        while end < counts.len() && DevicePlaces::new(&counts[start..=end])?.total <= limit {
            end += 1;
        }
        ranges.push(start..end);
        start = end;
    }
    Ok(ranges)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rgb(width: usize, height: usize, value: impl Fn(usize, usize, usize) -> u8) -> Rgb {
        let mut pixels = Vec::with_capacity(width * height * 3);
        for y in 0..height {
            for x in 0..width {
                for c in 0..3 {
                    pixels.push(value(x, y, c));
                }
            }
        }
        Rgb { width, height, pixels }
    }

    /// Decides: an image keeps its size and takes one token a 40x40 square, padded (with -1 before the scaling) to whole squares; the
    /// values are the processor's (x - 127.5) / 127.5.
    #[test]
    fn an_image_is_padded_to_whole_squares_and_scaled_as_the_processor_does() {
        let image = prepare(rgb(333, 217, |x, y, c| ((x * 7 + y * 3 + c) % 256) as u8)).unwrap();
        assert_eq!((image.rows, image.columns, image.tokens()), (6, 9, 54));
        assert_eq!(image.value(0, 0, 0), (0.0 - 127.5) / 127.5);
        assert_eq!(image.value(216, 332, 2), (((332 * 7 + 216 * 3 + 2) % 256) as f32 - 127.5) / 127.5);
        assert_eq!(image.value(217, 0, 0), (-1.0 - 127.5) / 127.5);
        assert_eq!(image.value(0, 333, 1), (-1.0 - 127.5) / 127.5);
        // the tower's order: a token's four patches by row, then column
        let cells = image.patch_cells();
        assert_eq!(&cells[..6], &[(0, 0), (0, 1), (1, 0), (1, 1), (0, 2), (0, 3)]);
        assert_eq!(cells.len(), 54 * 4);
    }

    /// Decides: an image of more than MAX_TOKENS tokens is scaled down, keeping its shape, to at most that many.
    #[test]
    fn a_large_image_is_scaled_down_to_the_token_cap() {
        let image = prepare(rgb(4096, 3072, |_, _, _| 9)).unwrap();
        assert!(image.tokens() <= MAX_TOKENS && image.tokens() > MAX_TOKENS * 9 / 10, "{}", image.tokens());
        assert!((image.columns as f64 / image.rows as f64 - 4.0 / 3.0).abs() < 0.05);
        assert_eq!(prepare(rgb(2560, 2560, |_, _, _| 9)).unwrap().tokens(), 4096);
    }

    /// Decides: the position taps are F.interpolate's bilinear ones without corner alignment (a grid the table's size takes its
    /// entries; a smaller one's edge repeats the border).
    #[test]
    fn position_taps_are_bilinear_without_corner_alignment() {
        assert_eq!(taps(5, 32), [(5, 1.0), (6, 0.0)]);
        let [(a, wa), (b, wb)] = taps(0, 8);
        assert_eq!((a, b), (1, 2));
        assert!((wa - 0.5).abs() < 1e-6 && (wb - 0.5).abs() < 1e-6);
        let [(a, wa), (b, wb)] = taps(0, 64);
        assert_eq!((a, b), (0, 0));
        assert!((wa + wb - 1.0).abs() < 1e-6);
    }

    #[test]
    fn encode_batches_stay_within_device_bytes_cap() {
        let limit = Encoder::device_bytes().unwrap();
        assert!(batch_ranges(&[], limit).unwrap().is_empty());

        // Multiple 1280x800 screenshots (640 tokens = 2,560 patches each) pack into a single batch within the 338 MiB reserve.
        let screenshots = vec![640 * 4; 4];
        let packed = batch_ranges(&screenshots, limit).unwrap();
        assert_eq!(packed, vec![0..4]);
        assert!(DevicePlaces::new(&screenshots).unwrap().total <= limit);

        // Two max-size 2560x2560 images (4,096 tokens = 16,384 patches each) exceed `device_bytes()` together and must split.
        let max_pair = [MAX_TOKENS * 4, MAX_TOKENS * 4];
        assert!(DevicePlaces::new(&max_pair).unwrap().total > limit);
        let split = batch_ranges(&max_pair, limit).unwrap();
        assert_eq!(split, vec![0..1, 1..2]);
        for range in split {
            assert!(DevicePlaces::new(&max_pair[range]).unwrap().total <= limit);
        }
    }
}
