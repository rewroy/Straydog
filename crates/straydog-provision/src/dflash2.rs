//! DFlash2 block-diffusion drafter provisioning (Qwen3.8-Flash-Next's and Qwen4-35B-A3B's) and
//! deterministic BF16 safetensors -> Q8_0 GGUF conversion.
//!
//! Fetches the drafter's source (`straydog_engine::dflash2::Drafter`) pinned by commit revision
//! and SHA-256, quantizes all linear weights (5 layers + `fc` + `kernel_projection` +
//! `hidden_projection`) to Q8_0 using `straydog_engine::formats::quantize_q8_0`, widens
//! Qwen3 RMSNorm weights (no `+1` offset) and `base_kernel` to F32, and preserves the two
//! `candidate_selector` codebooks as BF16 for zero-VRAM host evaluation.

use std::borrow::Cow;
use std::fs::{self, File};
use std::io;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use memmap2::Mmap;
use straydog_engine::bundle::Asset;
use straydog_engine::dflash2::{self, Drafter, TensorRole, DRAFTER_KIND, GGML_BF16, GGML_F32, GGML_Q8_0, SOURCE_WEIGHTS_FILE};
use straydog_engine::formats;

use crate::mtp::{source_tensors, write_gguf, Entry};
use crate::{assets, at, http, invalid, Progress};

/// Quantize a BF16 tensor buffer (a multiple of 32 elements) to Q8_0 deterministically
/// across CPU threads. Each 32-element block is independent, so parallel chunking yields
/// bit-identical bytes to single-threaded quantization.
fn quantize_bf16_to_q8_0(data: &[u8], done: &AtomicU64, total: u64, progress: &(dyn Fn(u64, u64) + Sync)) -> io::Result<Vec<u8>> {
    if !data.len().is_multiple_of(64) {
        return Err(invalid("DFlash2 linear tensor element count is not a multiple of 32"));
    }
    let elements = data.len() / 2;
    let blocks = elements / 32;
    let out_bytes = blocks * 34;
    let mut output = vec![0u8; out_bytes];
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get()).min(16).max(1);
    // Work in chunks of 4096 blocks (131,072 elements) so progress updates smoothly.
    let chunk_blocks = (blocks / (threads * 4)).clamp(1024, 16384);
    let chunks_in: Vec<(usize, usize)> = (0..blocks)
        .step_by(chunk_blocks)
        .map(|start| (start, (start + chunk_blocks).min(blocks)))
        .collect();
    let out_slices: Vec<&mut [u8]> = {
        let mut rest = output.as_mut_slice();
        let mut slices = Vec::with_capacity(chunks_in.len());
        for &(start, end) in &chunks_in {
            let len = (end - start) * 34;
            let (head, tail) = rest.split_at_mut(len);
            slices.push(head);
            rest = tail;
        }
        slices
    };
    let tasks: Vec<((usize, usize), &mut [u8])> = chunks_in.into_iter().zip(out_slices).collect();
    // Partition `tasks` round-robin into `threads` disjoint buckets for deterministic parallel quantization.
    let worker_count = threads.min(tasks.len()).max(1);
    let mut buckets: Vec<Vec<((usize, usize), &mut [u8])>> = (0..worker_count).map(|_| Vec::new()).collect();
    for (idx, item) in tasks.into_iter().enumerate() {
        buckets[idx % worker_count].push(item);
    }
    std::thread::scope(|scope| {
        for bucket in buckets {
            scope.spawn(move || {
                let mut f32_buf = Vec::new();
                for ((start, end), dst) in bucket {
                    let count = (end - start) * 32;
                    f32_buf.clear();
                    f32_buf.reserve(count);
                    let byte_start = start * 64;
                    let byte_end = end * 64;
                    for pair in data[byte_start..byte_end].chunks_exact(2) {
                        let bits = u16::from_le_bytes([pair[0], pair[1]]);
                        f32_buf.push(f32::from_bits(u32::from(bits) << 16));
                    }
                    let q8 = formats::quantize_q8_0(&f32_buf);
                    dst.copy_from_slice(&q8);
                    let updated = done.fetch_add(count as u64, Ordering::Relaxed) + count as u64;
                    progress(updated, total);
                }
            });
        }
    });
    Ok(output)
}

/// Widen BF16 (or copy F32) to little-endian F32 without any offset.
fn widen_to_f32(data: &[u8], is_f32: bool) -> Vec<u8> {
    if is_f32 {
        return data.to_vec();
    }
    let mut out = Vec::with_capacity(data.len() * 2);
    for pair in data.chunks_exact(2) {
        let bits = u16::from_le_bytes([pair[0], pair[1]]);
        let value = f32::from_bits(u32::from(bits) << 16);
        out.extend_from_slice(&value.to_le_bytes());
    }
    out
}

/// Convert an authenticated DFlash2 BF16 `model.safetensors` of `drafter` into a deterministic Q8_0 GGUF.
pub fn convert(drafter: &Drafter, source: &Path, target: &Path, progress: &(dyn Fn(u64, u64) + Sync)) -> io::Result<()> {
    let file = File::open(source).map_err(at(source))?;
    // SAFETY: mapped read-only for the duration of conversion.
    let map = unsafe { Mmap::map(&file) }.map_err(at(source))?;
    let tensors = source_tensors(&map, true)?;
    let specs = dflash2::tensor_specs(drafter);
    let mut total_quant_elements = 0u64;
    for spec in &specs {
        let tensor = tensors.get(&spec.source_name)
            .ok_or_else(|| invalid(format!("DFlash2 source tensor missing: {}", spec.source_name)))?;
        let expected_src_shape: Vec<usize> = spec.gguf_dims.iter().rev().map(|&d| d as usize).collect();
        if tensor.shape != expected_src_shape {
            return Err(invalid(format!(
                "DFlash2 source tensor {} shape mismatch: got {:?}, expected {:?}",
                spec.source_name, tensor.shape, expected_src_shape
            )));
        }
        if spec.role == TensorRole::Linear {
            total_quant_elements += spec.gguf_dims.iter().product::<u64>();
        }
    }
    progress(0, total_quant_elements);
    let done = AtomicU64::new(0);
    let mut owned_data: Vec<Vec<u8>> = Vec::with_capacity(specs.len());
    let mut kinds: Vec<u32> = Vec::with_capacity(specs.len());
    for spec in &specs {
        let tensor = &tensors[&spec.source_name];
        match spec.role {
            TensorRole::Linear => {
                if tensor.float {
                    return Err(invalid(format!("DFlash2 linear tensor {} must be BF16", spec.source_name)));
                }
                let q8 = quantize_bf16_to_q8_0(tensor.data, &done, total_quant_elements, progress)?;
                owned_data.push(q8);
                kinds.push(GGML_Q8_0);
            }
            TensorRole::Float32 => {
                owned_data.push(widen_to_f32(tensor.data, tensor.float));
                kinds.push(GGML_F32);
            }
            TensorRole::CodebookBf16 => {
                if tensor.float {
                    return Err(invalid(format!("DFlash2 codebook {} must be BF16", spec.source_name)));
                }
                owned_data.push(Vec::new());
                kinds.push(GGML_BF16);
            }
        }
    }
    let mut entries = Vec::with_capacity(specs.len());
    for ((spec, owned), kind) in specs.iter().zip(&owned_data).zip(kinds) {
        let dims: Vec<usize> = spec.gguf_dims.iter().map(|&d| d as usize).collect();
        let data = match spec.role {
            TensorRole::CodebookBf16 => Cow::Borrowed(tensors[&spec.source_name].data),
            _ => Cow::Borrowed(owned.as_slice()),
        };
        entries.push(Entry { name: &spec.gguf_name, dims, kind, data });
    }
    let metadata = [
        ("general.architecture", drafter.architecture),
        ("straydog.drafter", DRAFTER_KIND),
        ("straydog.drafter.source_revision", drafter.source_revision),
    ];
    write_gguf(target, &metadata, &entries)
}

/// Download (resuming) and authenticate `drafter`'s source into `root`, convert it to its
/// `file_name`, and verify the result.
pub fn fetch(drafter: &Drafter, root: &Path, keep_source: bool, progress: Progress) -> io::Result<PathBuf> {
    fs::create_dir_all(root).map_err(at(root))?;
    let file_name = drafter.file_name;
    let target = root.join(file_name);
    if target.is_file() {
        if let (Some(bytes), Some(sha256)) = (drafter.pinned_gguf_bytes, drafter.pinned_gguf_sha256) {
            let asset = Asset { name: file_name.into(), bytes, sha256: sha256.into() };
            let label = format!("authenticating {file_name}");
            match assets::verify_file(&target, &asset, &label, progress) {
                Ok(()) => return Ok(target),
                Err(error) if error.kind() == io::ErrorKind::InvalidData => {
                    fs::remove_file(&target).map_err(at(&target))?;
                }
                Err(error) => return Err(error),
            }
        }
    }
    let source = root.join(SOURCE_WEIGHTS_FILE);
    let source_asset = Asset {
        name: SOURCE_WEIGHTS_FILE.into(),
        bytes: drafter.source_weights_bytes,
        sha256: drafter.source_weights_sha256.into(),
    };
    let url = format!("https://huggingface.co/{}/resolve/{}/{SOURCE_WEIGHTS_FILE}", drafter.source_repo, drafter.source_revision);
    let agent = http::agent(assets::TIMEOUT);
    assets::fetch_with(&agent, root, &[(source_asset, url)], false, true, progress)?;

    let stage = "building DFlash2 drafter (Q8_0)";
    convert(drafter, &source, &target, &|done, total| progress(stage, done, total))?;

    if let (Some(bytes), Some(sha256)) = (drafter.pinned_gguf_bytes, drafter.pinned_gguf_sha256) {
        let asset = Asset { name: file_name.into(), bytes, sha256: sha256.into() };
        let label = format!("authenticating {file_name}");
        assets::verify_file(&target, &asset, &label, progress)?;
    }
    if !keep_source {
        fs::remove_file(&source).map_err(at(&source))?;
    }
    Ok(target)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quantize_bf16_to_q8_0_matches_single_threaded_reference() {
        let count = 65_536usize;
        let mut bf16 = Vec::with_capacity(count * 2);
        let mut f32s = Vec::with_capacity(count);
        let mut state = 0x1234_5678_9abc_def0u64;
        for _ in 0..count {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let value = (state >> 40) as f32 / (1u64 << 24) as f32 - 0.5;
            let bits = (value.to_bits() >> 16) as u16;
            bf16.extend_from_slice(&bits.to_le_bytes());
            f32s.push(f32::from_bits(u32::from(bits) << 16));
        }
        let expected = formats::quantize_q8_0(&f32s);
        let done = AtomicU64::new(0);
        let actual = quantize_bf16_to_q8_0(&bf16, &done, count as u64, &|_, _| {}).unwrap();
        assert_eq!(actual, expected);
        assert_eq!(done.load(Ordering::Relaxed), count as u64);
    }

    #[test]
    fn widen_to_f32_preserves_exact_bf16_without_plus_one() {
        let vals = [1.0f32, 0.5, -0.25, 3.5];
        let bf16: Vec<u8> = vals.iter().flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes()).collect();
        let widened = widen_to_f32(&bf16, false);
        let decoded: Vec<f32> = widened.chunks_exact(4)
            .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
            .collect();
        assert_eq!(decoded, vals);
    }
}
