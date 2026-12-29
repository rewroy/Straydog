//! LoRA adapters for Muse-Glimmer, in the GGUF adapter format: `general.type = adapter`, `adapter.type = lora`,
//! `general.architecture` the model's, `adapter.lora.alpha`, and for each weight it changes a pair `<weight>.lora_a`, `<weight>.lora_b`.
//!
//! The engine adds the adapter's term to a projection's output, `W x + scale * B (A x)`, and to a token's embedding,
//! `E[token] + scale * B A[token]`; the weights themselves are never changed. `scale` is the strength asked for times `alpha / rank`, or
//! the strength alone where the file gives no alpha (`adapter.lora.alpha` absent or 0).
//!
//! The file is read whole once: its SHA-256 is of the bytes the tensors are taken from.

use std::collections::BTreeMap;
use std::io::Cursor;
use std::path::Path;

use sha2::{Digest, Sha256};

use crate::formats;

type Result<T> = std::result::Result<T, String>;

/// The weights Straydog adds an adapter's term to: every attention output and FFN down projection, and the token embedding. An
/// adapter that changes any other weight is refused, never applied in part.
pub const SITES: [&str; 2] = ["attn_output.weight", "ffn_down.weight"];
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
    /// Base weight name (`blk.3.ffn_down.weight`, `token_embd.weight`) to its pair.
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
        [a, b] => Ok([usize::try_from(*a).map_err(|_| format!("{name}: too large"))?, usize::try_from(*b).map_err(|_| format!("{name}: too large"))?]),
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
        let end = start.checked_add(usize::try_from(tensor.bytes).map_err(|_| format!("{}: too large", tensor.name))?).ok_or("LoRA tensor range overflow")?;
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

/// What a model's shapes must be for an adapter's pairs, and which pairs are where: refuses any pair at a weight Straydog does not
/// apply adapters to, or of the wrong shape.
pub fn check(adapter: &Adapter, layers: usize, width: usize, attn_in: usize, ffn: usize, vocabulary: usize) -> Result<()> {
    for (base, pair) in &adapter.pairs {
        let (input, rows) = if base == EMBEDDING {
            (vocabulary, pair.a_dims[1])
        } else {
            let site = base
                .strip_prefix("blk.")
                .and_then(|rest| rest.split_once('.'))
                .filter(|(layer, site)| layer.parse::<usize>().is_ok_and(|layer| layer < layers) && SITES.contains(site));
            let Some((_, site)) = site else {
                return Err(format!(
                    "LoRA adapter {} changes {base}: Straydog applies adapters to attn_output, ffn_down and token_embd only",
                    adapter.name
                ));
            };
            (if site == SITES[0] { attn_in } else { ffn }, pair.a_dims[0])
        };
        if rows != input || pair.b_dims[1] != width {
            return Err(format!(
                "LoRA adapter {} does not fit this model: {base}'s lora_a {:?} and lora_b {:?} (the model's input {input}, width {width})",
                adapter.name, pair.a_dims, pair.b_dims
            ));
        }
    }
    Ok(())
}

/// The device bytes an adapter's projection terms take on each of `parts` devices (its `lora_a` split by columns, its `lora_b`
/// whole); the embedding's terms stay in host memory.
pub fn device_bytes(adapter: &Adapter, parts: usize) -> u64 {
    adapter
        .pairs
        .iter()
        .filter(|(base, _)| base.as_str() != EMBEDDING)
        .map(|(_, pair)| ((pair.a.len() / parts.max(1)) + pair.b.len()) as u64 * 4 + 512)
        .sum()
}

/// Pre-transposed, pre-scaled embedding LoRA pair (`b_scaled_t` is `[rank, width]` F32) for vectorized CPU updates.
#[derive(Debug, Clone)]
pub struct EmbeddingLora {
    pub rank: usize,
    pub width: usize,
    pub a: Vec<f32>,
    pub b_scaled_t: Vec<f32>,
}

impl EmbeddingLora {
    pub fn from_pair(pair: &Pair) -> Self {
        Self {
            rank: pair.rank,
            width: pair.b_dims[1],
            a: pair.a.clone(),
            b_scaled_t: b_transposed_scaled(pair),
        }
    }

    /// Add this adapter's term for `token` to `row` (`[width]`): `row += B_scaled_t^T A[token]`.
    #[inline]
    pub fn add_row(&self, token: u32, row: &mut [f32]) {
        let rank = self.rank;
        let at = token as usize * rank;
        let Some(a) = self.a.get(at..at + rank) else { return };
        let width = self.width.min(row.len());
        let dst = &mut row[..width];
        for (k, &ak) in a.iter().enumerate() {
            if ak == 0.0 {
                continue;
            }
            let bk = &self.b_scaled_t[k * self.width..k * self.width + width];
            for (d, &b) in dst.iter_mut().zip(bk) {
                *d += ak * b;
            }
        }
    }
}

/// An adapter's term on one token's embedding row, added to `row`: `scale * B A[token]`.
pub fn add_embedding(pair: &Pair, token: u32, row: &mut [f32]) {
    let rank = pair.rank;
    let at = token as usize * rank;
    let Some(a) = pair.a.get(at..at + rank) else { return };
    for (e, value) in row.iter_mut().enumerate() {
        let b = &pair.b[e * rank..(e + 1) * rank];
        let sum: f32 = b.iter().zip(a).map(|(b, a)| b * a).sum();
        *value += pair.scale * sum;
    }
}

/// `lora_a`'s columns `first..first + count` of each of its rows: one device's share of the projection's input.
pub fn a_columns(pair: &Pair, first: usize, count: usize) -> Vec<f32> {
    let cols = pair.a_dims[0];
    (0..pair.rank).flat_map(|k| pair.a[k * cols + first..k * cols + first + count].iter().copied()).collect()
}

/// `lora_b` transposed from `[width, rank]` to `[rank, width]` with `pair.scale` pre-multiplied
/// so GPU kernels read `B` with coalesced stride-1 accesses across output elements for any rank.
pub fn b_transposed_scaled(pair: &Pair) -> Vec<f32> {
    let rank = pair.rank;
    let width = pair.b_dims[1];
    let mut out = vec![0.0f32; rank * width];
    for e in 0..width {
        let src = &pair.b[e * rank..(e + 1) * rank];
        for k in 0..rank {
            out[k * width + e] = src[k] * pair.scale;
        }
    }
    out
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

    const META: [(&str, &str); 3] = [("general.architecture", "muse-glimmer"), ("general.type", "adapter"), ("adapter.type", "lora")];

    fn rank1(alpha: Option<f32>) -> Vec<u8> {
        gguf(&META, alpha, &[
            ("blk.0.attn_output.weight.lora_a", [4, 1], vec![1.0, 2.0, 3.0, 4.0]),
            ("blk.0.attn_output.weight.lora_b", [1, 3], vec![0.5, -1.0, 2.0]),
            ("token_embd.weight.lora_a", [1, 5], vec![0.0, 1.0, 2.0, 3.0, 4.0]),
            ("token_embd.weight.lora_b", [1, 3], vec![1.0, 10.0, 100.0]),
        ])
    }

    #[test]
    fn reads_pairs_shapes_and_the_formats_scale() {
        let adapter = parse(&rank1(None), "a.gguf", "muse-glimmer", 1.5).unwrap();
        assert_eq!(adapter.pairs.len(), 2);
        let pair = &adapter.pairs["blk.0.attn_output.weight"];
        assert_eq!((pair.rank, pair.a_dims, pair.b_dims), (1, [4, 1], [1, 3]));
        // (no alpha: the strength alone; with alpha 2 and rank 1: strength * 2)
        assert_eq!(pair.scale, 1.5);
        assert_eq!(parse(&rank1(Some(2.0)), "a.gguf", "muse-glimmer", 1.5).unwrap().pairs["token_embd.weight"].scale, 3.0);
        check(&adapter, 1, 3, 4, 8, 5).unwrap();
        assert_eq!(adapter.sha256.len(), 64);
    }

    #[test]
    fn refuses_other_architectures_files_sites_and_shapes() {
        assert!(parse(&rank1(None), "a.gguf", "nemochonk", 1.0).unwrap_err().contains("is for muse-glimmer"));
        let model = gguf(&[("general.architecture", "muse-glimmer"), ("general.type", "model")], None, &[]);
        assert!(parse(&model, "m.gguf", "muse-glimmer", 1.0).unwrap_err().contains("not an adapter"));
        let other = gguf(&META, None, &[
            ("blk.0.attn_q.weight.lora_a", [4, 1], vec![0.0; 4]),
            ("blk.0.attn_q.weight.lora_b", [1, 3], vec![0.0; 3]),
        ]);
        let adapter = parse(&other, "q.gguf", "muse-glimmer", 1.0).unwrap();
        assert!(check(&adapter, 1, 3, 4, 8, 5).unwrap_err().contains("changes blk.0.attn_q.weight"));
        let adapter = parse(&rank1(None), "a.gguf", "muse-glimmer", 1.0).unwrap();
        assert!(check(&adapter, 1, 3, 6, 8, 5).unwrap_err().contains("does not fit"));
        assert!(check(&adapter, 0, 3, 4, 8, 5).unwrap_err().contains("changes blk.0.attn_output.weight"));
        let lonely = gguf(&META, None, &[("blk.0.ffn_down.weight.lora_a", [8, 1], vec![0.0; 8])]);
        assert!(parse(&lonely, "l.gguf", "muse-glimmer", 1.0).unwrap_err().contains("missing one"));
        assert!(parse(&rank1(None), "a.gguf", "muse-glimmer", f32::NAN).is_err());
        assert!(parse(&rank1(Some(f32::NAN)), "a.gguf", "muse-glimmer", 1.0).is_err());
        assert!(parse(&rank1(Some(f32::INFINITY)), "a.gguf", "muse-glimmer", 1.0).is_err());
    }

    #[test]
    fn embedding_term_and_column_slices_follow_the_format() {
        let adapter = parse(&rank1(None), "a.gguf", "muse-glimmer", 2.0).unwrap();
        // E[token] + scale * B A[token]: token 3's A is 3.0, B is (1, 10, 100), scale 2
        let mut row = vec![1.0f32, 1.0, 1.0];
        add_embedding(&adapter.pairs["token_embd.weight"], 3, &mut row);
        assert_eq!(row, vec![7.0, 61.0, 601.0]);
        let mut fast_row = vec![1.0f32, 1.0, 1.0];
        EmbeddingLora::from_pair(&adapter.pairs["token_embd.weight"]).add_row(3, &mut fast_row);
        assert_eq!(fast_row, row);
        let rank2 = gguf(&META, None, &[
            ("blk.0.ffn_down.weight.lora_a", [4, 2], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]),
            ("blk.0.ffn_down.weight.lora_b", [2, 3], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]),
        ]);
        let adapter = parse(&rank2, "r.gguf", "muse-glimmer", 0.5).unwrap();
        assert_eq!(a_columns(&adapter.pairs["blk.0.ffn_down.weight"], 2, 2), vec![3.0, 4.0, 7.0, 8.0]);
        assert_eq!(
            b_transposed_scaled(&adapter.pairs["blk.0.ffn_down.weight"]),
            vec![0.5, 1.5, 2.5, 1.0, 2.0, 3.0],
        );
    }
}
