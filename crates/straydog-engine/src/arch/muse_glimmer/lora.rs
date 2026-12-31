//! Muse-Glimmer LoRA adapter validation and layout helpers.
//!
//! Uses the architecture-neutral GGUF adapter parser in [`crate::lora`] and restricts modified tensors
//! to `attn_output.weight`, `ffn_down.weight`, and `token_embd.weight`.

pub use crate::lora::{parse, read, Adapter, Pair, EMBEDDING};
#[cfg(test)]
pub(crate) use crate::lora::testing;

type Result<T> = std::result::Result<T, String>;

/// The weights Straydog adds an adapter's term to: every attention output and FFN down projection, and the token embedding. An
/// adapter that changes any other weight is refused, never applied in part.
pub const SITES: [&str; 2] = ["attn_output.weight", "ffn_down.weight"];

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
