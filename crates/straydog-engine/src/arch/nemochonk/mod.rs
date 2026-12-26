//! NemoChonk (`nemochonk`): 40-layer hybrid architecture with 3-stream scalar hyper-connections,
//! Gated DeltaProduct (Householder r=3) linear attention, MQA + NoPE + Lightning Indexer full
//! attention, and Shortcut Latent MoE (MXFP4 2-matrix Clamped Squared-ReLU).

use straydog_gguf::{Metadata, ModelHeader};

use super::Keys;

pub mod engine;
pub mod mtp;
pub mod serve;

/// GGUF architecture name.
pub const ARCHITECTURE: &str = "nemochonk";
/// Maximum context declared by NemoChonk GGUFs (1,048,576 tokens).
pub const CONTEXT_LIMIT: usize = 1_048_576;
/// Default serving context baseline (262,144 tokens; configurable up to [`CONTEXT_LIMIT`]).
pub const DEFAULT_CONTEXT: usize = 262_144;

/// Control token IDs in Mistral Tekken v15 (`tekken-num3`).
pub const BOS: u32 = 1;
pub const EOS: u32 = 2;
pub const INST_OPEN: u32 = 3;
pub const INST_CLOSE: u32 = 4;
pub const TOOL_CALLS: u32 = 9;
pub const IMG: u32 = 10;
pub const IMG_BREAK: u32 = 12;
pub const IMG_END: u32 = 13;
pub const ARGS: u32 = 32;
pub const CALL_ID: u32 = 33;
pub const THINK_OPEN: u32 = 34;
pub const THINK_CLOSE: u32 = 35;

/// Sequence mixer kind of a NemoChonk layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AttentionKind {
    /// Gated DeltaProduct linear attention (Householder `r = 3`, conv1d kernel 4).
    Gdp,
    /// Multi-query full attention (NoPE, 1 KV head) with Lightning Indexer top-k selection.
    Mqa,
}

/// Feed-forward block kind of a NemoChonk layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FfnKind {
    /// No FFN sub-layer (attention-only block).
    None,
    /// Dense 2-matrix Clamped Squared-ReLU FFN (`up`, `down`).
    Dense { ff: usize },
    /// Shortcut Latent MoE (512 routed experts in latent space + 1 shared expert, 2-matrix Clamped Squared-ReLU).
    Moe { expert_ff: usize },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Layer {
    pub attention: AttentionKind,
    pub ffn: FfnKind,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Hparams {
    pub vocabulary: usize,
    pub width: usize,
    pub context_length: usize,
    pub streams: usize,
    pub rms_eps: f32,
    pub norm_eps: f32,
    pub heads: usize,
    pub head_dim: usize,
    pub index_heads: usize,
    pub index_dim: usize,
    pub index_top_k: usize,
    pub ssm_conv_kernel: usize,
    pub ssm_groups: usize,
    pub ssm_state_size: usize,
    pub ssm_inner_size: usize,
    pub ssm_value_dim: usize,
    pub ssm_householder: usize,
    pub ssm_decay_min: f32,
    pub experts: usize,
    pub experts_used: usize,
    pub shared_experts: usize,
    pub latent_size: usize,
    pub route_scale: f32,
    pub route_normalize: bool,
    pub router_bias_on_logits: bool,
    pub relu_clamp: f32,
    pub layers: Vec<Layer>,
}

fn per_layer_usize(keys: &Keys<'_>, name: &str, count: usize) -> Result<Vec<usize>, String> {
    let raw = keys.integers(name)?;
    if raw.len() < count {
        return Err(format!("nemochonk {name} has {} entries, fewer than {count} layers", raw.len()));
    }
    raw.into_iter()
        .take(count)
        .map(|v| usize::try_from(v).map_err(|_| format!("nemochonk {name} contains negative value {v}")))
        .collect()
}

impl Hparams {
    pub fn from_header(header: &ModelHeader) -> Result<Hparams, String> {
        if header.architecture != ARCHITECTURE {
            return Err(format!("expected {ARCHITECTURE} GGUF, got {}", header.architecture));
        }
        let keys = Keys::new(header);
        let raw_blocks = keys.count("block_count")?;
        let nextn = keys.count("nextn_predict_layers").unwrap_or(0);
        let layer_count = raw_blocks.saturating_sub(nextn);
        if layer_count == 0 {
            return Err("nemochonk block_count is zero".into());
        }
        let vocabulary = keys
            .count("vocab_size")
            .or_else(|_| {
                keys.raw("tokenizer.ggml.tokens")
                    .and_then(Metadata::array)
                    .map(<[_]>::len)
                    .ok_or_else(|| "nemochonk vocab_size is missing".to_string())
            })?;
        let width = keys.count("embedding_length")?;
        let context_length = keys.count("context_length")?;
        let streams = keys.count("hyper_connection.count")?;
        if streams != 3 {
            return Err(format!("nemochonk hyper_connection.count={streams} is unsupported (expected 3)"));
        }
        let rms_eps = keys.float("attention.layer_norm_rms_epsilon")? as f32;
        let norm_eps = keys.float("attention.layer_norm_epsilon")? as f32;
        let heads = keys.count("attention.head_count")?;
        let head_dim = keys.count("attention.key_length")?;
        let value_dim = keys.count("attention.value_length")?;
        if head_dim != value_dim || head_dim == 0 {
            return Err(format!("nemochonk key_length={head_dim} != value_length={value_dim}"));
        }
        let index_heads = keys.count("attention.indexer.head_count")?;
        let index_dim = keys.count("attention.indexer.key_length")?;
        let index_top_k = keys.count("attention.indexer.top_k")?;
        if index_heads == 0 || index_dim == 0 || index_top_k == 0 {
            return Err("nemochonk indexer dimensions must be positive".into());
        }

        let ssm_conv_kernel = keys.count("ssm.conv_kernel")?;
        let ssm_groups = keys.count("ssm.group_count")?;
        let ssm_state_size = keys.count("ssm.state_size")?;
        let ssm_inner_size = keys.count("ssm.inner_size")?;
        let ssm_dt_rank = keys.count("ssm.time_step_rank")?;
        let ssm_decay_min = keys.float("ssm.decay_min").unwrap_or(0.0) as f32;
        let ssm_householder = 3usize;
        if ssm_conv_kernel != 4
            || ssm_state_size != 128
            || ssm_groups == 0
            || ssm_dt_rank != ssm_groups
            || ssm_inner_size != 64 * ssm_groups
        {
            return Err(format!(
                "unsupported nemochonk SSM geometry (conv={ssm_conv_kernel}, state={ssm_state_size}, groups={ssm_groups}, inner={ssm_inner_size}, dt_rank={ssm_dt_rank})"
            ));
        }
        let ssm_value_dim = ssm_inner_size / ssm_groups;

        let experts = keys.count("expert_count")?;
        let experts_used = keys.count("expert_used_count")?;
        let shared_experts = keys.count("expert_shared_count")?;
        let latent_size = keys.count("moe_latent_size")?;
        let gating_func = keys.integer("expert_gating_func")?;
        if gating_func != 2 || shared_experts != 1 || experts_used == 0 || experts_used > experts {
            return Err(format!(
                "unsupported nemochonk MoE config (gating={gating_func}, shared={shared_experts}, used={experts_used}/{experts})"
            ));
        }
        let route_scale = keys.float("expert_weights_scale")? as f32;
        let route_normalize = keys.flag("expert_weights_norm")?;
        let router_bias_space = header
            .metadata
            .get("nemochonk.router_bias_space")
            .and_then(Metadata::text)
            .ok_or("nemochonk.router_bias_space is missing")?;
        let router_bias_on_logits = match router_bias_space {
            "score" => false,
            "logit" => true,
            other => return Err(format!("unsupported nemochonk router_bias_space: {other}")),
        };

        let kv_heads = per_layer_usize(&keys, "attention.head_count_kv", layer_count)?;
        let dense_ffs = per_layer_usize(&keys, "feed_forward_length", layer_count)?;
        let expert_ffs = per_layer_usize(&keys, "expert_feed_forward_length", layer_count)?;
        let mut layers = Vec::with_capacity(layer_count);
        for i in 0..layer_count {
            let attention = match kv_heads[i] {
                0 => AttentionKind::Gdp,
                1 => AttentionKind::Mqa,
                other => return Err(format!("nemochonk layer {i} has unsupported head_count_kv={other}")),
            };
            let ffn = match (dense_ffs[i], expert_ffs[i]) {
                (0, 0) => FfnKind::None,
                (ff, 0) => FfnKind::Dense { ff },
                (0, expert_ff) => FfnKind::Moe { expert_ff },
                (ff, expert_ff) => {
                    return Err(format!("nemochonk layer {i} has both dense ff={ff} and expert_ff={expert_ff}"));
                }
            };
            layers.push(Layer { attention, ffn });
        }

        Ok(Hparams {
            vocabulary,
            width,
            context_length,
            streams,
            rms_eps,
            norm_eps,
            heads,
            head_dim,
            index_heads,
            index_dim,
            index_top_k,
            ssm_conv_kernel,
            ssm_groups,
            ssm_state_size,
            ssm_inner_size,
            ssm_value_dim,
            ssm_householder,
            ssm_decay_min,
            experts,
            experts_used,
            shared_experts,
            latent_size,
            route_scale,
            route_normalize,
            router_bias_on_logits,
            relu_clamp: 16.0,
            layers,
        })
    }

    /// Number of full-attention MQA layers.
    pub fn mqa_layers(&self) -> usize {
        self.layers.iter().filter(|l| l.attention == AttentionKind::Mqa).count()
    }

    /// Number of Gated DeltaProduct linear-attention layers.
    pub fn gdp_layers(&self) -> usize {
        self.layers.iter().filter(|l| l.attention == AttentionKind::Gdp).count()
    }

    /// Number of Shortcut Latent MoE layers.
    pub fn moe_layers(&self) -> usize {
        self.layers.iter().filter(|l| matches!(l.ffn, FfnKind::Moe { .. })).count()
    }

    /// Total conv1d input channels for a GDP layer: `h * (d + r * (d + v))` = 16,896.
    pub fn gdp_channels(&self) -> usize {
        self.ssm_groups * (self.ssm_state_size + self.ssm_householder * (self.ssm_state_size + self.ssm_value_dim))
    }

    /// FP16 KV + indexer K bytes per token across all MQA layers (`8 * (2*256 + 128) * 2 = 10 KiB/tok`).
    pub fn kv_bytes_per_token(&self) -> u64 {
        let per_layer = (2 * self.head_dim + self.index_dim) as u64 * 2;
        self.mqa_layers() as u64 * per_layer
    }

    /// Recurrent state bytes across all GDP layers (native `[h, d, v]` F32 state + `[conv_kernel, channels]` F32 conv history).
    pub fn recurrent_state_bytes(&self) -> u64 {
        let state = (self.ssm_groups * self.ssm_state_size * self.ssm_value_dim) as u64 * 4;
        let conv = (self.ssm_conv_kernel * self.gdp_channels()) as u64 * 4;
        self.gdp_layers() as u64 * (state + conv)
    }
}

#[cfg(all(test, any(feature = "cuda", feature = "hip")))]
mod ops_tests;

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;

    #[test]
    fn parses_real_nemochonk_gguf_header_when_present() {
        let Ok(dir) = std::env::var("STRAYDOG_NEMOCHONK_DIR") else { return };
        let dir = Path::new(&dir);
        if !dir.is_dir() {
            return;
        }
        let mut files: Vec<_> = std::fs::read_dir(dir)
            .unwrap()
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.extension().and_then(|e| e.to_str()) == Some("gguf"))
            .collect();
        files.sort();
        assert!(!files.is_empty());
        let mut file = std::fs::File::open(&files[0]).unwrap();
        let header = straydog_gguf::inspect(&mut file).unwrap();
        let hp = Hparams::from_header(&header).unwrap();
        assert_eq!(hp.layers.len(), 40);
        assert_eq!(hp.width, 3072);
        assert_eq!(hp.vocabulary, 262_144);
        assert_eq!(hp.context_length, 1_048_576);
        assert_eq!(hp.gdp_layers(), 32);
        assert_eq!(hp.mqa_layers(), 8);
        assert_eq!(hp.moe_layers(), 28);
        assert_eq!(hp.gdp_channels(), 16_896);
        assert_eq!(hp.kv_bytes_per_token(), 10_240);

        // Verify tekken-num3 tokenizer builds cleanly from the real GGUF header.
        let text = crate::text::Text::from_gguf(&header).unwrap();
        assert_eq!(text.added_token("<s>"), Some(BOS));
        assert_eq!(text.added_token("</s>"), Some(EOS));
        assert_eq!(text.added_token("[THINK]"), Some(THINK_OPEN));
        assert_eq!(text.added_token("[/THINK]"), Some(THINK_CLOSE));
        assert_eq!(text.added_token("[TOOL_CALLS]"), Some(TOOL_CALLS));
        assert_eq!(text.added_token("[ARGS]"), Some(ARGS));
        assert_eq!(text.added_token("[CALL_ID]"), Some(CALL_ID));
        let ids = text.encode("<s>[INST]Hello 1234567 日本語[/INST]").unwrap();
        assert_eq!(ids[0], BOS);
        assert_eq!(ids[1], INST_OPEN);
        assert_eq!(*ids.last().unwrap(), INST_CLOSE);

        // Verify the embedded Jinja chat template renders with bos_token/eos_token/reasoning_effort.
        let tpl_src = header
            .metadata
            .get("tokenizer.chat_template")
            .and_then(Metadata::text)
            .expect("tokenizer.chat_template");
        let tpl = crate::chat::ChatTemplate::new(tpl_src).unwrap();
        let msgs = crate::pyjson::parse(r#"[{"role":"user","content":"Hi"}]"#).unwrap();
        let empty = crate::pyjson::Value::Array(Vec::new());
        for effort in ["low", "high", "max"] {
            let rendered = tpl
                .render_with(
                    &msgs,
                    &empty,
                    &[
                        ("bos_token", crate::pyjson::Value::Str("<s>".into())),
                        ("eos_token", crate::pyjson::Value::Str("</s>".into())),
                        ("reasoning_effort", crate::pyjson::Value::Str(effort.into())),
                    ],
                )
                .unwrap_or_else(|e| panic!("chat template failed for effort={effort}: {e}"));
            assert!(rendered.starts_with("<s>"), "effort={effort}: {rendered}");
            assert!(rendered.contains(&format!(r#""reasoning_effort": "{effort}""#)), "effort={effort}: {rendered}");
            assert!(rendered.ends_with("[INST]Hi[/INST]"), "effort={effort}: {rendered}");
        }

        // Verify companion MTP discovery and VRAM estimation when mtp-*.gguf sits beside the model.
        if let Some(mtp_path) = mtp::find_mtp_gguf(dir, &hp) {
            let tp2_vram = mtp::estimate_mtp_vram_bytes(&mtp_path, &hp, DEFAULT_CONTEXT, 1024, 2, false, false, None).unwrap();
            let tp2_host_kv = mtp::estimate_mtp_vram_bytes(&mtp_path, &hp, DEFAULT_CONTEXT, 1024, 2, true, false, None).unwrap();
            let s1_host_exp = mtp::estimate_mtp_vram_bytes(&mtp_path, &hp, DEFAULT_CONTEXT, 256, 1, true, true, None).unwrap();
            assert!(tp2_vram > (1u64 << 30) && tp2_vram < (2u64 << 30), "tp2_vram={tp2_vram}");
            assert!(tp2_host_kv < tp2_vram, "tp2_host_kv={tp2_host_kv} >= tp2_vram={tp2_vram}");
            assert!(s1_host_exp < (512u64 << 20), "s1_host_exp={s1_host_exp}");
        }
    }
}
