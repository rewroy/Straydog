//! The sizes of the `qwen4exp` models the engine runs: Qwen3.8-Flash-Next's and Qwen4-35B-A3B's.
//!
//! The two are one architecture at two sizes: the same layer pattern (three DeltaNet layers, then a sparse attention
//! layer), the same heads of 128 and 256 values, HyperConnection's four streams, one PLE layer and one MTP layer; they
//! differ in their widths and counts alone. The GPU library is built for each of these shapes, so a header of any other
//! size is refused when the model is opened ([`Shape::of`]).

use straydog_gguf::ModelHeader;

/// DeltaNet's query and key heads, of [`DELTA_HEAD`] values each.
pub const DELTA_KEY_HEADS: usize = 16;
/// A DeltaNet head's values (its state is this square).
pub const DELTA_HEAD: usize = 128;
/// An attention head's values.
pub const ATTENTION_HEAD: usize = 256;
/// Attention's key and value heads.
pub const KV_HEADS: usize = 2;
/// HyperConnection's streams of the hidden width.
pub const STREAMS: usize = 4;
/// Every this many layers, the last is an attention layer (and the rest DeltaNet layers).
pub const ATTENTION_EVERY: usize = 4;
/// The most context the GPU library addresses: its sparse attention numbers a sequence's blocks of four tokens in 16 bits
/// (65,536 blocks), and its decoder, prefill and K/V checks stop there. A model that declares more is served this far.
pub const CONTEXT_LIMIT: usize = 262_144;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Shape {
    /// The model's name, as [`crate::bundle::MODELS`] has it.
    pub model: &'static str,
    /// Decoder layers. The MTP layer, where there is one, comes after them: `blk.{layers}`.
    pub layers: usize,
    pub hidden: usize,
    /// Attention's query heads.
    pub heads: usize,
    /// DeltaNet's value heads.
    pub delta_value_heads: usize,
    pub experts: usize,
    /// Experts a token is routed to.
    pub routes: usize,
    /// A routed expert's intermediate width, and the shared expert's.
    pub expert_width: usize,
    /// HyperConnection's low rank.
    pub hc_rank: usize,
    /// A PLE table row's values.
    pub ple_width: usize,
    /// The context the GGUF declares.
    pub declared: usize,
    /// The most the model is served with: what it declares, held to [`CONTEXT_LIMIT`].
    pub context: usize,
}

pub const QWEN38: Shape = Shape {
    model: crate::bundle::MODEL,
    layers: 48,
    hidden: 2560,
    heads: 24,
    delta_value_heads: 48,
    experts: 512,
    routes: 10,
    expert_width: 640,
    hc_rank: 320,
    ple_width: 160,
    declared: 262_144,
    context: 262_144,
};

pub const QWEN4: Shape = Shape {
    model: crate::bundle::QWEN4,
    layers: 40,
    hidden: 2048,
    heads: 16,
    delta_value_heads: 32,
    experts: 256,
    routes: 8,
    expert_width: 512,
    hc_rank: 256,
    ple_width: 128,
    declared: 1_048_576,
    context: CONTEXT_LIMIT,
};

/// Every shape the engine runs.
pub const SHAPES: [Shape; 2] = [QWEN38, QWEN4];

/// The shape of the model `name` ([`crate::bundle::MODELS`]), when it is one of [`SHAPES`].
pub fn of_model(name: &str) -> Option<Shape> {
    SHAPES.into_iter().find(|shape| shape.model == name)
}

/// A header's unsigned integer `qwen4exp.{key}`.
fn number(header: &ModelHeader, key: &str) -> Result<usize, String> {
    header.metadata.get(&format!("qwen4exp.{key}"))
        .and_then(|value| value.integer())
        .and_then(|value| usize::try_from(value).ok())
        .ok_or_else(|| format!("Straydog model header without qwen4exp.{key}"))
}

impl Shape {
    /// The shape a `qwen4exp` model's first GGUF declares, when it is one of [`SHAPES`]. Its MTP layer, when the file has one
    /// (Qwen4's), is counted in `block_count` and named by `nextn_predict_layers`.
    pub fn of(header: &ModelHeader) -> Result<Shape, String> {
        if header.architecture != "qwen4exp" {
            return Err("Straydog architecture mismatch".into());
        }
        let nextn = header.metadata.get("qwen4exp.nextn_predict_layers").map_or(Some(0), |value| value.integer());
        let nextn = nextn.and_then(|value| usize::try_from(value).ok()).filter(|layers| *layers <= 1)
            .ok_or("Straydog model header with more than one MTP layer")?;
        let declared = Shape {
            model: "",
            layers: number(header, "block_count")?.checked_sub(nextn).ok_or("Straydog model header without layers")?,
            hidden: number(header, "embedding_length")?,
            heads: number(header, "attention.head_count")?,
            delta_value_heads: number(header, "ssm.time_step_rank")?,
            experts: number(header, "expert_count")?,
            routes: number(header, "expert_used_count")?,
            expert_width: number(header, "expert_feed_forward_length")?,
            hc_rank: number(header, "hyper_connection.low_rank")?,
            ple_width: number(header, "embedding_length_per_layer_input")?,
            declared: number(header, "context_length")?,
            context: number(header, "context_length")?.min(CONTEXT_LIMIT),
        };
        // (what both shapes share: a header that differs there is not one of them either)
        let shared = [
            ("attention.head_count_kv", KV_HEADS),
            ("attention.key_length", ATTENTION_HEAD),
            ("ssm.state_size", DELTA_HEAD),
            ("ssm.group_count", DELTA_KEY_HEADS),
            ("ssm.inner_size", declared.delta_value_heads * DELTA_HEAD),
            ("hyper_connection.count", STREAMS),
            ("full_attention_interval", ATTENTION_EVERY),
            ("expert_shared_feed_forward_length", declared.expert_width),
        ];
        for (key, value) in shared {
            if number(header, key)? != value {
                return Err(format!("Straydog does not run a qwen4exp model with {key} {}", number(header, key)?));
            }
        }
        SHAPES.into_iter().find(|shape| Shape { model: "", ..*shape } == declared).ok_or_else(|| {
            format!("Straydog does not run a qwen4exp model of this size: {} layers of {}, {} experts ({} routed) of {}",
                    declared.layers, declared.hidden, declared.experts, declared.routes, declared.expert_width)
        })
    }

    /// Maximum total rows in one speculative/E2 verification pass (`QWEN_VERIFY_MAX = 64`; per-slot
    /// cap remains strictly `<= 14` to preserve the 16-row `qsa_history` rolling window).
    pub const fn verify_max_rows(self) -> usize {
        crate::gpu::QWEN_VERIFY_MAX
    }

    /// The MTP layer's index.
    pub const fn mtp_layer(self) -> usize {
        self.layers
    }

    /// Whether `layer` is an attention layer (the MTP layer is one), not a DeltaNet layer.
    pub const fn is_attention(self, layer: usize) -> bool {
        layer % ATTENTION_EVERY == ATTENTION_EVERY - 1 || layer >= self.layers
    }

    /// The decoder's attention layers (the MTP layer not counted).
    pub const fn attention_layers(self) -> usize {
        self.layers / ATTENTION_EVERY
    }

    /// The decoder's DeltaNet layers.
    pub const fn delta_layers(self) -> usize {
        self.layers - self.attention_layers()
    }

    /// HyperConnection's width: its streams of the hidden width side by side.
    pub const fn hc_width(self) -> usize {
        STREAMS * self.hidden
    }

    /// A DeltaNet layer's value width (and its output gate's).
    pub const fn delta_values(self) -> usize {
        self.delta_value_heads * DELTA_HEAD
    }

    /// A DeltaNet layer's convolved columns: queries, keys and values.
    pub const fn delta_channels(self) -> usize {
        2 * DELTA_KEY_HEADS * DELTA_HEAD + self.delta_values()
    }

    /// An attention layer's query width (its output projection's input).
    pub const fn attention_width(self) -> usize {
        self.heads * ATTENTION_HEAD
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use straydog_gguf::{Metadata, ModelHeader};

    use super::*;

    fn header(shape: Shape, nextn: bool) -> ModelHeader {
        let mut metadata = BTreeMap::new();
        let mut set = |key: &str, value: usize| {
            metadata.insert(format!("qwen4exp.{key}"), Metadata::Unsigned(value as u64));
        };
        set("block_count", shape.layers + usize::from(nextn));
        set("embedding_length", shape.hidden);
        set("attention.head_count", shape.heads);
        set("ssm.time_step_rank", shape.delta_value_heads);
        set("expert_count", shape.experts);
        set("expert_used_count", shape.routes);
        set("expert_feed_forward_length", shape.expert_width);
        set("expert_shared_feed_forward_length", shape.expert_width);
        set("hyper_connection.low_rank", shape.hc_rank);
        set("embedding_length_per_layer_input", shape.ple_width);
        set("context_length", shape.declared);
        set("attention.head_count_kv", KV_HEADS);
        set("attention.key_length", ATTENTION_HEAD);
        set("ssm.state_size", DELTA_HEAD);
        set("ssm.group_count", DELTA_KEY_HEADS);
        set("ssm.inner_size", shape.delta_value_heads * DELTA_HEAD);
        set("hyper_connection.count", STREAMS);
        set("full_attention_interval", ATTENTION_EVERY);
        if nextn {
            set("nextn_predict_layers", 1);
        }
        ModelHeader {
            architecture: "qwen4exp".into(),
            declared_context: Some(shape.declared as u64),
            alignment: 32,
            data_offset: 0,
            file_bytes: 0,
            shard_index: 0,
            shard_count: 1,
            tensors: Vec::new(),
            integer_arrays: BTreeMap::new(),
            metadata,
        }
    }

    /// Qwen3.8's GGUFs hold no MTP layer, Qwen4's hold one in `block_count`: each comes out as its shape. Qwen4 declares 1048576
    /// tokens and is served the GPU library's 262144.
    #[test]
    fn each_models_header_is_its_shape() {
        assert_eq!(Shape::of(&header(QWEN38, false)).unwrap(), QWEN38);
        assert_eq!(Shape::of(&header(QWEN4, true)).unwrap(), QWEN4);
        assert_eq!((QWEN4.declared, QWEN4.context, QWEN38.context), (1_048_576, 262_144, 262_144));
        // Qwen4's 41 blocks without the MTP layer named are 41 decoder layers: no shape has them.
        let mut unnamed = header(QWEN4, true);
        unnamed.metadata.remove("qwen4exp.nextn_predict_layers");
        assert!(Shape::of(&unnamed).is_err());
    }

    /// A size neither model has is refused by what it declares.
    #[test]
    fn another_size_is_refused() {
        let other = Shape { experts: 128, ..QWEN4 };
        let message = Shape::of(&header(other, true)).unwrap_err();
        assert!(message.contains("128 experts"), "{message}");
        let mut header = header(QWEN4, true);
        header.metadata.insert("qwen4exp.attention.head_count_kv".into(), Metadata::Unsigned(4));
        assert!(Shape::of(&header).unwrap_err().contains("head_count_kv 4"));
    }

    /// The derived widths are the tensors' sizes in each model's GGUF.
    #[test]
    fn derived_widths_are_the_tensors() {
        assert_eq!((QWEN38.hc_width(), QWEN38.delta_channels(), QWEN38.delta_values(), QWEN38.attention_width()), (10240, 10240, 6144, 6144));
        assert_eq!((QWEN4.hc_width(), QWEN4.delta_channels(), QWEN4.delta_values(), QWEN4.attention_width()), (8192, 8192, 4096, 4096));
        assert_eq!((QWEN38.attention_layers(), QWEN38.delta_layers()), (12, 36));
        assert_eq!((QWEN4.attention_layers(), QWEN4.delta_layers()), (10, 30));
        assert!(QWEN4.is_attention(3) && QWEN4.is_attention(40) && !QWEN4.is_attention(38));
    }
}
