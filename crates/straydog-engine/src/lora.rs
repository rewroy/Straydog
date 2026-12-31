//! Architecture-neutral GGUF LoRA adapter parser (`general.type = adapter`, `adapter.type = lora`,
//! `general.architecture`, optional `adapter.lora.alpha`, and `<weight>.lora_a` / `<weight>.lora_b` pairs).
//!
//! Model-specific crates decide which base weight sites they accept (`output.weight` in [`crate::head_lora`],
//! `attn_output.weight` / `ffn_down.weight` / `token_embd.weight` in [`crate::arch::muse_glimmer::lora`])
//! and how to upload/apply them on host or GPU.

use std::collections::BTreeMap;
use std::io::Cursor;
use std::path::Path;

use sha2::{Digest, Sha256};

use crate::formats;

type Result<T> = std::result::Result<T, String>;

/// Token embedding weight name whose `lora_a` uses transposed GGUF rank layout (`[rank, vocabulary]`).
pub const EMBEDDING: &str = "token_embd.weight";

/// One weight's pair, decoded to F32 as the file stores it (GGUF order: `dims[0]` is the contiguous one).
#[derive(Debug, Clone)]
pub struct Pair {
    pub rank: usize,
    /// `lora_a`: for a projection `rank` rows of its input width (`[in, rank]` in GGUF order); for the embedding one row of `rank`
    /// for each token (`[rank, vocabulary]`).
    pub a: Vec<f32>,
    pub a_dims: [usize; 2],
    /// `lora_b`: one row of `rank` for each output (`[rank, out]`).
    pub b: Vec<f32>,
    pub b_dims: [usize; 2],
    /// GGML quantization type of `lora_b` in the source GGUF (0 = F32, 1 = F16, ...).
    pub b_quant_type: u32,
    /// `strength * alpha / rank`, or `strength` where alpha is 0.
    pub scale: f32,
}

/// An adapter read from its file.
#[derive(Debug, Clone)]
pub struct Adapter {
    /// The file's name, for what the server reports.
    pub name: String,
    /// SHA-256 of the file's bytes, lowercase hex.
    pub sha256: String,
    /// `adapter.lora.alpha` (0 where the file has none).
    pub alpha: f32,
    /// The strength asked for (`--lora-scaled`; 1 for `--lora`).
    pub strength: f32,
    /// Base weight name (`blk.3.ffn_down.weight`, `token_embd.weight`, `output.weight`) to its pair.
    pub pairs: BTreeMap<String, Pair>,
}

impl Adapter {
    /// The largest rank among its pairs.
    pub fn rank(&self) -> usize {
        self.pairs.values().map(|pair| pair.rank).max().unwrap_or(0)
    }
}

fn dims2(dims: &[u64], name: &str) -> Result<[usize; 2]> {
    match dims {
        [a, b] => Ok([
            usize::try_from(*a).map_err(|_| format!("{name}: too large"))?,
            usize::try_from(*b).map_err(|_| format!("{name}: too large"))?,
        ]),
        [a] => Ok([usize::try_from(*a).map_err(|_| format!("{name}: too large"))?, 1]),
        _ => Err(format!("LoRA tensor {name} is not two-dimensional")),
    }
}

/// Read an adapter for an architecture `architecture` from `path`, at `strength`.
pub fn read(path: &Path, architecture: &str, strength: f32) -> Result<Adapter> {
    let bytes = std::fs::read(path).map_err(|exc| format!("LoRA adapter {}: {exc}", path.display()))?;
    let name = path.file_name().and_then(|name| name.to_str()).unwrap_or("adapter.gguf").to_string();
    parse(&bytes, &name, architecture, strength)
}

/// Parse an adapter's bytes (see [`read`]).
pub fn parse(bytes: &[u8], name: &str, architecture: &str, strength: f32) -> Result<Adapter> {
    if !strength.is_finite() {
        return Err(format!("LoRA adapter {name}: the strength must be a finite number"));
    }
    let sha256: String = Sha256::digest(bytes).iter().map(|byte| format!("{byte:02x}")).collect();
    let header = straydog_gguf::inspect(&mut Cursor::new(bytes)).map_err(|exc| format!("LoRA adapter {name}: {exc}"))?;
    let text = |key: &str| header.metadata.get(key).and_then(|value| value.text()).unwrap_or("").to_string();
    if text("general.type") != "adapter" {
        return Err(format!("{name} is not an adapter (general.type is {:?}, not \"adapter\")", text("general.type")));
    }
    if text("adapter.type") != "lora" {
        return Err(format!("{name} is not a LoRA adapter (adapter.type is {:?})", text("adapter.type")));
    }
    if header.architecture != architecture {
        return Err(format!("LoRA adapter {name} is for {}, not {architecture}", header.architecture));
    }
    if header.metadata.contains_key("adapter.alora.invocation_tokens") {
        return Err(format!("LoRA adapter {name} is an activated LoRA (invocation tokens), which Straydog does not apply"));
    }
    let alpha = match header.metadata.get("adapter.lora.alpha") {
        Some(value) => value.float().ok_or_else(|| format!("LoRA adapter {name}: adapter.lora.alpha is not a number"))? as f32,
        None => 0.0,
    };
    if !alpha.is_finite() {
        return Err(format!("LoRA adapter {name}: adapter.lora.alpha must be a finite number"));
    }
    // (each weight's lora_a and lora_b as they are found: values, GGUF dimensions, and source quant type)
    type Half = Option<(Vec<f32>, [usize; 2], u32)>;
    let mut halves: BTreeMap<String, (Half, Half)> = BTreeMap::new();
    for tensor in &header.tensors {
        let (base, half) = if let Some(base) = tensor.name.strip_suffix(".lora_a") {
            (base, 0)
        } else if let Some(base) = tensor.name.strip_suffix(".lora_b") {
            (base, 1)
        } else {
            return Err(format!("LoRA adapter {name}: tensor {} is neither a lora_a nor a lora_b", tensor.name));
        };
        let dims = dims2(&tensor.dimensions, &tensor.name)?;
        let start = usize::try_from(tensor.offset).map_err(|_| format!("{}: offset too large", tensor.name))?;
        let end = start
            .checked_add(usize::try_from(tensor.bytes).map_err(|_| format!("{}: too large", tensor.name))?)
            .ok_or("LoRA tensor range overflow")?;
        let data = bytes.get(start..end).ok_or_else(|| format!("LoRA tensor {} lies outside its file", tensor.name))?;
        let count = dims[0].checked_mul(dims[1]).ok_or("LoRA tensor too large")?;
        let mut values = vec![0.0f32; count];
        formats::decode_slice(tensor.quant_type, data, &mut values).map_err(|exc| format!("LoRA tensor {}: {exc}", tensor.name))?;
        if values.iter().any(|value| !value.is_finite()) {
            return Err(format!("LoRA tensor {} holds a value that is not finite", tensor.name));
        }
        let entry = halves.entry(base.to_string()).or_default();
        let slot = if half == 0 { &mut entry.0 } else { &mut entry.1 };
        if slot.is_some() {
            return Err(format!("LoRA adapter {name}: {} appears twice", tensor.name));
        }
        *slot = Some((values, dims, tensor.quant_type));
    }
    let mut pairs = BTreeMap::new();
    for (base, (a, b)) in halves {
        let ((a, a_dims, _), (b, b_dims, b_quant_type)) = match (a, b) {
            (Some(a), Some(b)) => (a, b),
            _ => return Err(format!("LoRA adapter {name}: the pair for {base} is missing one of lora_a and lora_b")),
        };
        // (the rank is lora_b's first dimension; for a projection lora_a is [in, rank], for the embedding [rank, vocabulary])
        let rank = b_dims[0];
        let embedding = base == EMBEDDING;
        let a_rank = if embedding { a_dims[0] } else { a_dims[1] };
        if rank == 0 || a_rank != rank {
            return Err(format!("LoRA adapter {name}: {base}'s lora_a {a_dims:?} and lora_b {b_dims:?} do not share a rank"));
        }
        let scale = if alpha != 0.0 { strength * alpha / rank as f32 } else { strength };
        pairs.insert(base, Pair { rank, a, a_dims, b, b_dims, b_quant_type, scale });
    }
    if pairs.is_empty() {
        return Err(format!("LoRA adapter {name} changes no weight"));
    }
    Ok(Adapter { name: name.to_string(), sha256, alpha, strength, pairs })
}

/// GGUF adapter files for tests.
#[cfg(test)]
pub(crate) mod testing {
    /// A GGUF adapter's bytes: text metadata, `adapter.lora.alpha` where given, F32 tensors.
    pub(crate) fn gguf(metadata: &[(&str, &str)], alpha: Option<f32>, tensors: &[(&str, [u64; 2], Vec<f32>)]) -> Vec<u8> {
        let mut out = Vec::new();
        let string = |out: &mut Vec<u8>, s: &str| {
            out.extend((s.len() as u64).to_le_bytes());
            out.extend(s.as_bytes());
        };
        out.extend(b"GGUF");
        out.extend(3u32.to_le_bytes());
        out.extend((tensors.len() as u64).to_le_bytes());
        out.extend(((metadata.len() + usize::from(alpha.is_some())) as u64).to_le_bytes());
        for (key, value) in metadata {
            string(&mut out, key);
            out.extend(8u32.to_le_bytes());
            string(&mut out, value);
        }
        if let Some(alpha) = alpha {
            string(&mut out, "adapter.lora.alpha");
            out.extend(6u32.to_le_bytes());
            out.extend(alpha.to_le_bytes());
        }
        let mut offset = 0u64;
        for (name, dims, values) in tensors {
            string(&mut out, name);
            out.extend(2u32.to_le_bytes());
            out.extend(dims[0].to_le_bytes());
            out.extend(dims[1].to_le_bytes());
            out.extend(0u32.to_le_bytes());
            out.extend(offset.to_le_bytes());
            offset += (values.len() as u64 * 4).div_ceil(32) * 32;
        }
        while out.len() % 32 != 0 {
            out.push(0);
        }
        for (_, _, values) in tensors {
            let start = out.len();
            for value in values {
                out.extend(value.to_le_bytes());
            }
            while (out.len() - start) % 32 != 0 {
                out.push(0);
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::testing::gguf;
    use super::*;

    #[test]
    fn neutral_parser_supports_any_architecture_and_enforces_invariants() {
        let meta = [
            ("general.architecture", "qwen4exp"),
            ("general.type", "adapter"),
            ("adapter.type", "lora"),
        ];
        let bytes = gguf(
            &meta,
            Some(4.0),
            &[
                ("output.weight.lora_a", [8, 2], vec![0.5; 16]),
                ("output.weight.lora_b", [2, 6], vec![0.25; 12]),
            ],
        );
        let adapter = parse(&bytes, "head.gguf", "qwen4exp", 0.5).unwrap();
        assert_eq!(adapter.rank(), 2);
        assert_eq!(adapter.pairs["output.weight"].scale, 1.0);
        assert!(parse(&bytes, "head.gguf", "deepseek41", 1.0).unwrap_err().contains("is for qwen4exp"));

        let alora = gguf(
            &[
                ("general.architecture", "qwen4exp"),
                ("general.type", "adapter"),
                ("adapter.type", "lora"),
                ("adapter.alora.invocation_tokens", "1"),
            ],
            None,
            &[
                ("output.weight.lora_a", [8, 1], vec![0.5; 8]),
                ("output.weight.lora_b", [1, 6], vec![0.25; 6]),
            ],
        );
        assert!(parse(&alora, "alora.gguf", "qwen4exp", 1.0).unwrap_err().contains("activated LoRA"));
    }
}
