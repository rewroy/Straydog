//! Output-head (`output.weight`) LoRA adapters for `qwen4exp` (`Qwen4-35B-A3B` / `Qwen3.8-Flash-Next`).
//!
//! Reuses the GGUF adapter parser in [`crate::arch::muse_glimmer::lora`] and strictly restricts
//! modified tensors to `output.weight` (fail-closed: any adapter touching another tensor is refused).
//! Multiple adapters (`--lora` / `--lora-scaled`) are merged along the rank dimension:
//! - `a_scaled`: `[total_rank, hidden]` F32 (pre-multiplied by each adapter's `scale = strength * alpha / rank`)
//! - `b_t`: `[total_rank, vocab]` transposed so vocabulary elements are contiguous; stored as F16 when
//!   every adapter's `output.weight.lora_b` is F16 (zero conversion loss, half VRAM/bandwidth), else F32.

use std::path::PathBuf;

use crate::arch::muse_glimmer::lora::{self, Adapter};
use crate::formats;

pub const ARCHITECTURE: &str = "qwen4exp";
pub const SITE: &str = "output.weight";
pub const MAX_RANK: usize = 64;
pub const MAX_DEVICE_BYTES: u64 = 64 << 20;
const VERIFY_MAX: u64 = crate::gpu::QWEN_VERIFY_MAX as u64;
const ALLOC_PAD: u64 = 512;

type Result<T> = std::result::Result<T, String>;

#[derive(Debug, Clone)]
pub struct HeadLoraEntry {
    pub file: String,
    pub sha256: String,
    pub rank: usize,
    pub weights: usize,
    pub strength: f32,
}

#[derive(Debug, Clone)]
pub enum HeadLoraB {
    F16(Vec<u16>),
    F32(Vec<f32>),
}

impl HeadLoraB {
    pub fn is_f16(&self) -> bool {
        matches!(self, HeadLoraB::F16(_))
    }

    pub fn elem_bytes(&self) -> usize {
        if self.is_f16() { 2 } else { 4 }
    }
}

/// Merged output-head LoRA factors ready to upload to head-evaluating GPUs.
#[derive(Debug, Clone)]
pub struct HeadLora {
    pub entries: Vec<HeadLoraEntry>,
    pub rank: usize,
    pub hidden: usize,
    pub vocab: usize,
    /// `[rank, hidden]` F32 with per-adapter `scale` already applied.
    pub a_scaled: Vec<f32>,
    /// `[rank, vocab]` F16 or F32 (vocab contiguous for coalesced GPU loads).
    pub b_t: HeadLoraB,
}

impl HeadLora {
    /// Read, validate, and merge one or more GGUF `output.weight` LoRA adapters for `model_name`.
    pub fn load(specs: &[(PathBuf, f32)], model_name: &str, hidden: usize, vocab: usize) -> Result<Self> {
        if specs.is_empty() {
            return Err("no LoRA adapters given".into());
        }
        let mut adapters = Vec::with_capacity(specs.len());
        for (path, strength) in specs {
            adapters.push(lora::read(path, ARCHITECTURE, *strength)?);
        }
        Self::from_adapters(&adapters, model_name, hidden, vocab)
    }

    /// Parse, validate, and merge already-read adapters.
    pub fn from_adapters(adapters: &[Adapter], model_name: &str, hidden: usize, vocab: usize) -> Result<Self> {
        if adapters.is_empty() {
            return Err("no LoRA adapters given".into());
        }
        let mut total_rank = 0usize;
        let mut all_b_f16 = true;
        let mut entries = Vec::with_capacity(adapters.len());
        for adapter in adapters {
            if adapter.pairs.len() != 1 || !adapter.pairs.contains_key(SITE) {
                let extra: Vec<&str> = adapter.pairs.keys().filter(|k| k.as_str() != SITE).map(String::as_str).collect();
                return Err(format!(
                    "LoRA adapter {} changes {:?}: for {model_name} ({ARCHITECTURE}), Straydog applies LoRA adapters to {SITE} only",
                    adapter.name, extra
                ));
            }
            let pair = &adapter.pairs[SITE];
            if pair.a_dims[0] != hidden {
                return Err(format!(
                    "LoRA adapter {} expects hidden width {}, but {model_name} has hidden width {hidden}",
                    adapter.name, pair.a_dims[0]
                ));
            }
            if pair.b_dims[1] != vocab {
                return Err(format!(
                    "LoRA adapter {} expects vocabulary {}, but {model_name} has vocabulary {vocab}",
                    adapter.name, pair.b_dims[1]
                ));
            }
            total_rank = total_rank.checked_add(pair.rank).ok_or("LoRA total rank overflow")?;
            if total_rank > MAX_RANK {
                return Err(format!(
                    "combined LoRA rank {total_rank} exceeds Straydog's {SITE} limit of {MAX_RANK}"
                ));
            }
            if pair.b_quant_type != 1 {
                all_b_f16 = false;
            }
            entries.push(HeadLoraEntry {
                file: adapter.name.clone(),
                sha256: adapter.sha256.clone(),
                rank: pair.rank,
                weights: adapter.pairs.len(),
                strength: adapter.strength,
            });
        }

        let mut a_scaled = Vec::with_capacity(total_rank * hidden);
        let mut b_f16 = if all_b_f16 { Vec::with_capacity(total_rank * vocab) } else { Vec::new() };
        let mut b_f32 = if !all_b_f16 { Vec::with_capacity(total_rank * vocab) } else { Vec::new() };

        for adapter in adapters {
            let pair = &adapter.pairs[SITE];
            let scale = pair.scale;
            if !scale.is_finite() {
                return Err(format!("LoRA adapter {}: computed scale is not finite", adapter.name));
            }
            // GGUF lora_a has dims [hidden, rank] -> `pair.a` is already [rank, hidden] row-major.
            for &val in &pair.a {
                let scaled = val * scale;
                if !scaled.is_finite() {
                    return Err(format!(
                        "LoRA adapter {}: scaled {SITE}.lora_a overflowed to a non-finite value",
                        adapter.name
                    ));
                }
                a_scaled.push(scaled);
            }
            // GGUF lora_b has dims [rank, vocab] -> `pair.b` is [vocab, rank]; transpose to [rank, vocab].
            let r_local = pair.rank;
            if all_b_f16 {
                let base = b_f16.len();
                b_f16.resize(base + r_local * vocab, 0);
                for tok in 0..vocab {
                    let src = &pair.b[tok * r_local..(tok + 1) * r_local];
                    for (k, &v) in src.iter().enumerate() {
                        b_f16[base + k * vocab + tok] = formats::f32_to_f16(v);
                    }
                }
            } else {
                let base = b_f32.len();
                b_f32.resize(base + r_local * vocab, 0.0);
                for tok in 0..vocab {
                    let src = &pair.b[tok * r_local..(tok + 1) * r_local];
                    for (k, &v) in src.iter().enumerate() {
                        b_f32[base + k * vocab + tok] = v;
                    }
                }
            }
        }

        let b_t = if all_b_f16 { HeadLoraB::F16(b_f16) } else { HeadLoraB::F32(b_f32) };
        let merged = HeadLora { entries, rank: total_rank, hidden, vocab, a_scaled, b_t };
        let dev_bytes = merged.owner_device_bytes();
        if dev_bytes > MAX_DEVICE_BYTES {
            return Err(format!(
                "combined {SITE} LoRA requires {:.1} MiB per GPU, exceeding the {:.0} MiB limit",
                dev_bytes as f64 / (1u64 << 20) as f64,
                MAX_DEVICE_BYTES as f64 / (1u64 << 20) as f64,
            ));
        }
        Ok(merged)
    }

    /// Bytes for `A` + dedicated scratch `t` (duplicated on owner and split-head peer).
    pub fn at_device_bytes(&self) -> u64 {
        let a = (self.rank * self.hidden) as u64 * 4 + ALLOC_PAD;
        let t = VERIFY_MAX * self.rank as u64 * 4 + ALLOC_PAD;
        a + t
    }

    /// Bytes for full `B_T` on the head owner (`b_stride == vocab`).
    pub fn b_owner_device_bytes(&self) -> u64 {
        (self.rank * self.vocab) as u64 * self.b_t.elem_bytes() as u64 + ALLOC_PAD
    }

    /// Total device bytes on the head owner GPU.
    pub fn owner_device_bytes(&self) -> u64 {
        self.at_device_bytes() + self.b_owner_device_bytes()
    }

    /// Exact VRAM placement requirement entries (`@head_lora:at` duplicated on peer, `@head_lora:b` halved on peer).
    pub fn vram_requirements(&self) -> Vec<(String, u64)> {
        vec![
            ("@head_lora:at".into(), self.at_device_bytes()),
            ("@head_lora:b".into(), self.b_owner_device_bytes()),
        ]
    }

    /// Raw bytes of `[rank, b_stride]` (`0..b_stride` of every rank row) for GPU upload.
    pub fn b_slice_bytes(&self, b_stride: usize) -> Result<Vec<u8>> {
        if b_stride == 0 || b_stride > self.vocab {
            return Err(format!("invalid head LoRA b_stride {b_stride} (vocab {})", self.vocab));
        }
        let elem = self.b_t.elem_bytes();
        let mut out = Vec::with_capacity(self.rank * b_stride * elem);
        match &self.b_t {
            HeadLoraB::F16(vals) => {
                for r in 0..self.rank {
                    let row = &vals[r * self.vocab..r * self.vocab + b_stride];
                    for &h in row {
                        out.extend_from_slice(&h.to_le_bytes());
                    }
                }
            }
            HeadLoraB::F32(vals) => {
                for r in 0..self.rank {
                    let row = &vals[r * self.vocab..r * self.vocab + b_stride];
                    for &f in row {
                        out.extend_from_slice(&f.to_le_bytes());
                    }
                }
            }
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::arch::muse_glimmer::lora::{parse, Pair};
    use std::collections::BTreeMap;

    fn make_adapter(name: &str, site: &str, hidden: usize, vocab: usize, rank: usize, alpha: f32, strength: f32, b_f16: bool) -> Adapter {
        let mut pairs = BTreeMap::new();
        let scale = if alpha != 0.0 { strength * alpha / rank as f32 } else { strength };
        pairs.insert(
            site.to_string(),
            Pair {
                rank,
                a: (0..rank * hidden).map(|i| ((i % 7) as f32 - 3.0) * 0.25).collect(),
                a_dims: [hidden, rank],
                b: (0..vocab * rank).map(|i| ((i % 5) as f32 - 2.0) * 0.5).collect(),
                b_dims: [rank, vocab],
                b_quant_type: if b_f16 { 1 } else { 0 },
                scale,
            },
        );
        Adapter { name: name.into(), sha256: "deadbeef".into(), alpha, strength, pairs }
    }

    fn gguf_with_b_type(b_f16: bool, a_vals: &[f32], b_vals: &[f32], hidden: u64, rank: u64, vocab: u64) -> Vec<u8> {
        let mut out = Vec::new();
        let write_str = |buf: &mut Vec<u8>, s: &str| {
            buf.extend((s.len() as u64).to_le_bytes());
            buf.extend(s.as_bytes());
        };
        let meta = [("general.type", "adapter"), ("adapter.type", "lora"), ("general.architecture", ARCHITECTURE)];
        out.extend(b"GGUF");
        out.extend(3u32.to_le_bytes());
        out.extend(2u64.to_le_bytes());
        out.extend(((meta.len() + 1) as u64).to_le_bytes());
        for (k, v) in meta {
            write_str(&mut out, k);
            out.extend(8u32.to_le_bytes());
            write_str(&mut out, v);
        }
        write_str(&mut out, "adapter.lora.alpha");
        out.extend(6u32.to_le_bytes());
        out.extend((rank as f32 * 2.0).to_le_bytes());
        let a_bytes = (a_vals.len() as u64 * 4).div_ceil(32) * 32;
        write_str(&mut out, "output.weight.lora_a");
        out.extend(2u32.to_le_bytes());
        out.extend(hidden.to_le_bytes());
        out.extend(rank.to_le_bytes());
        out.extend(0u32.to_le_bytes());
        out.extend(0u64.to_le_bytes());
        write_str(&mut out, "output.weight.lora_b");
        out.extend(2u32.to_le_bytes());
        out.extend(rank.to_le_bytes());
        out.extend(vocab.to_le_bytes());
        out.extend(u32::from(b_f16).to_le_bytes());
        out.extend(a_bytes.to_le_bytes());
        while out.len() % 32 != 0 {
            out.push(0);
        }
        let start_a = out.len();
        for &v in a_vals {
            out.extend(v.to_le_bytes());
        }
        while (out.len() - start_a) % 32 != 0 {
            out.push(0);
        }
        let start_b = out.len();
        if b_f16 {
            for &v in b_vals {
                out.extend(formats::f32_to_f16(v).to_le_bytes());
            }
        } else {
            for &v in b_vals {
                out.extend(v.to_le_bytes());
            }
        }
        while (out.len() - start_b) % 32 != 0 {
            out.push(0);
        }
        out
    }

    #[test]
    fn merges_multiple_adapters_and_verifies_exact_transpose_scale_and_slices() {
        let (h, v) = (4usize, 6usize);
        // Adapter 1: rank=2, alpha=4.0, strength=0.75 => scale = 0.75 * 4 / 2 = 1.5, F16 B
        let a1_vals = vec![1.0, -2.0, 0.5, 4.0, -1.5, 2.5, 0.25, -3.0];
        let b1_vals = vec![
            0.25, -0.5, // tok 0, r=0..2
            1.0, 2.0,   // tok 1
            -1.5, 0.75, // tok 2
            3.0, -2.5,  // tok 3
            0.5, 0.125, // tok 4
            -0.25, 1.5, // tok 5
        ];
        // Adapter 2: rank=1, alpha=3.0, strength=-0.5 => scale = -1.5, F16 B
        let a2_vals = vec![2.0, 0.5, -1.0, 1.5];
        let b2_vals = vec![0.5, -1.0, 2.0, -0.25, 1.25, -0.75];
        let mk = |name: &str, rank: usize, alpha: f32, strength: f32, b_f16: bool, a: Vec<f32>, b: Vec<f32>| {
            let mut pairs = BTreeMap::new();
            let scale = strength * alpha / rank as f32;
            pairs.insert(SITE.to_string(), Pair { rank, a, a_dims: [h, rank], b, b_dims: [rank, v], b_quant_type: u32::from(b_f16), scale });
            Adapter { name: name.into(), sha256: "deadbeef".into(), alpha, strength, pairs }
        };
        let a1 = mk("a.gguf", 2, 4.0, 0.75, true, a1_vals.clone(), b1_vals.clone());
        let a2 = mk("b.gguf", 1, 3.0, -0.5, true, a2_vals.clone(), b2_vals.clone());
        let merged = HeadLora::from_adapters(&[a1.clone(), a2.clone()], "Qwen4-35B-A3B", h, v).unwrap();
        assert_eq!(merged.rank, 3);
        assert!(merged.b_t.is_f16());

        // Check exact `a_scaled` entries (row-major [rank, hidden]).
        let expected_a: Vec<f32> = a1_vals.iter().map(|&x| x * 1.5).chain(a2_vals.iter().map(|&x| x * -1.5)).collect();
        assert_eq!(merged.a_scaled, expected_a);

        // Check exact `B_T` layout [rank, b_stride] for BOTH full vocab and half split (b_stride = 3).
        for b_stride in [v, v / 2] {
            let bytes = merged.b_slice_bytes(b_stride).unwrap();
            assert_eq!(bytes.len(), 3 * b_stride * 2);
            let mut decoded = Vec::with_capacity(3 * b_stride);
            for chunk in bytes.chunks_exact(2) {
                decoded.push(formats::f16_to_f32(u16::from_le_bytes([chunk[0], chunk[1]])));
            }
            for tok in 0..b_stride {
                assert_eq!(decoded[0 * b_stride + tok], b1_vals[tok * 2]);
                assert_eq!(decoded[1 * b_stride + tok], b1_vals[tok * 2 + 1]);
                assert_eq!(decoded[2 * b_stride + tok], b2_vals[tok]);
            }
        }

        // Verify end-to-end linear algebra: (x @ A_scaled^T) @ B_T == sum_i scale_i * ((x @ A_i^T) @ B_i^T).
        let x = [0.5f32, -1.25, 2.0, 0.75];
        let mut t = [0.0f32; 3];
        for r in 0..3 {
            t[r] = (0..h).map(|k| x[k] * merged.a_scaled[r * h + k]).sum();
        }
        let full_bytes = merged.b_slice_bytes(v).unwrap();
        let b_t_vals: Vec<f32> = full_bytes.chunks_exact(2).map(|c| formats::f16_to_f32(u16::from_le_bytes([c[0], c[1]]))).collect();
        for tok in 0..v {
            let got: f32 = (0..3).map(|r| t[r] * b_t_vals[r * v + tok]).sum();
            let ref1: f32 = 1.5 * ((0..2).map(|r| {
                let d: f32 = (0..h).map(|k| x[k] * a1_vals[r * h + k]).sum();
                d * b1_vals[tok * 2 + r]
            }).sum::<f32>());
            let ref2: f32 = -1.5 * (0..h).map(|k| x[k] * a2_vals[k]).sum::<f32>() * b2_vals[tok];
            assert!((got - (ref1 + ref2)).abs() < 1e-5, "tok={tok}: got={got} ref={}", ref1 + ref2);
        }

        // Mixed F16 + F32 adapters promote B_T to F32 and preserve exact F32 values.
        let a3 = mk("c.gguf", 1, 1.0, 2.0, false, vec![0.1, 0.2, 0.3, 0.4], vec![0.11, -0.22, 0.33, -0.44, 0.55, -0.66]);
        let mixed = HeadLora::from_adapters(&[a1, a3], "Qwen4-35B-A3B", h, v).unwrap();
        assert!(!mixed.b_t.is_f16());
        let f32_bytes = mixed.b_slice_bytes(v).unwrap();
        assert_eq!(f32_bytes.len(), 3 * v * 4);
        let f32_vals: Vec<f32> = f32_bytes.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        assert_eq!(&f32_vals[2 * v..3 * v], &[0.11f32, -0.22, 0.33, -0.44, 0.55, -0.66]);
    }

    #[test]
    fn rejects_unsupported_sites_hidden_mismatch_and_rank_overflow() {
        let bad_site = make_adapter("bad.gguf", "blk.0.ffn_down.weight", 8, 16, 1, 1.0, 1.0, false);
        assert!(HeadLora::from_adapters(&[bad_site], "Qwen4-35B-A3B", 8, 16).unwrap_err().contains("output.weight only"));

        let bad_hidden = make_adapter("q38.gguf", SITE, 2560, 16, 1, 1.0, 1.0, false);
        let err = HeadLora::from_adapters(&[bad_hidden], "Qwen4-35B-A3B", 2048, 16).unwrap_err();
        assert!(err.contains("2560") && err.contains("2048"), "{err}");

        let huge_rank = make_adapter("big.gguf", SITE, 8, 16, MAX_RANK + 1, 1.0, 1.0, true);
        assert!(HeadLora::from_adapters(&[huge_rank], "Qwen4-35B-A3B", 8, 16).unwrap_err().contains("exceeds"));

        let overflow = make_adapter("ovf.gguf", SITE, 8, 16, 1, 1.0, f32::MAX, false);
        let mut ovf = overflow;
        ovf.pairs.get_mut(SITE).unwrap().a[0] = 2.0;
        assert!(HeadLora::from_adapters(&[ovf], "Qwen4-35B-A3B", 8, 16).unwrap_err().contains("non-finite"));
    }

    #[test]
    fn parse_preserves_b_quant_type_for_f32_and_f16() {
        let a_vals = vec![1.0f32, 2.0, 3.0, 4.0];
        let b_vals = vec![0.5f32, -1.0, 0.25, 1.5, -0.75, 2.0, 0.125, -0.5];

        let bytes_f32 = gguf_with_b_type(false, &a_vals, &b_vals, 4, 1, 8);
        let adapter_f32 = parse(&bytes_f32, "f32.gguf", ARCHITECTURE, 1.0).unwrap();
        assert_eq!(adapter_f32.pairs[SITE].b_quant_type, 0);
        let hl_f32 = HeadLora::from_adapters(&[adapter_f32], "Qwen4-35B-A3B", 4, 8).unwrap();
        assert!(!hl_f32.b_t.is_f16());

        let bytes_f16 = gguf_with_b_type(true, &a_vals, &b_vals, 4, 1, 8);
        let adapter_f16 = parse(&bytes_f16, "f16.gguf", ARCHITECTURE, 1.0).unwrap();
        assert_eq!(adapter_f16.pairs[SITE].b_quant_type, 1);
        let hl_f16 = HeadLora::from_adapters(&[adapter_f16], "Qwen4-35B-A3B", 4, 8).unwrap();
        assert!(hl_f16.b_t.is_f16());
        let decoded_b: Vec<f32> = hl_f16
            .b_slice_bytes(8)
            .unwrap()
            .chunks_exact(2)
            .map(|c| formats::f16_to_f32(u16::from_le_bytes([c[0], c[1]])))
            .collect();
        assert_eq!(decoded_b, b_vals);
    }
}
