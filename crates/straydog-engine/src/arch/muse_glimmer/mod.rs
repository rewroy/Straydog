//! Muse-Glimmer-1.5-30B (GGUF architecture `muse-glimmer`): 52-layer dense SwiGLU Transformer
//! with 3:1 hybrid Sliding-Window Attention (39 SWA layers, window 2048, NeoX RoPE theta=500000)
//! and Full NoPE Attention (13 layers, `blk.{3,7,...,51}`), unweighted embedding RMSNorm, QK-norm,
//! sigmoid attention output gating, pre-norm (`1e-5`) + post-norm (`1e-8`), `logit_scale`, and
//! `final_logit_softcapping`.
//!
//! Also supports the companion 5-layer DFlash2 block-diffusion speculative drafter
//! (`general.architecture = "dflash"`, `block_size = 16`, `target_layers = [2, 14, 26, 38, 50]`).

use straydog_gguf::{Metadata, ModelHeader};

use crate::arch::Keys;

pub mod dflash;
pub mod engine;
pub mod lora;
pub mod paged_kv;
pub mod serve;

#[cfg(test)]
mod ops_tests;

/// GGUF `general.architecture` for Muse-Glimmer.
pub const ARCHITECTURE: &str = "muse-glimmer";
/// GGUF `general.architecture` for Muse-Glimmer's companion DFlash2 drafter.
pub const DFLASH_ARCHITECTURE: &str = "dflash";

/// Maximum supported context window (1,048,576 tokens, as declared by the GGUF).
pub const CONTEXT_LIMIT: usize = 1_048_576;
/// Default served context length (262,144 tokens, matching Straydog defaults; configurable up to 1M).
pub const DEFAULT_CONTEXT: usize = 262_144;

/// Fixed RMSNorm epsilon used by `post_attention_norm` and `post_ffw_norm`.
pub const POST_NORM_EPS: f32 = 1e-8;

// Special / control token IDs for Muse-Glimmer (`inkling2` / o200k vocabulary).
pub const BOS: u32 = 200_000;
pub const EOS: u32 = 200_001;
pub const EOM: u32 = 200_007;
pub const EOT: u32 = 200_008;
pub const PAD: u32 = 200_018;
pub const START: u32 = 200_022;
pub const MESSAGE: u32 = 200_023;
pub const DEFAULT_DFLASH_MASK: u32 = 201_818;

/// Model hyperparameters parsed strictly from GGUF metadata.
#[derive(Debug, Clone, PartialEq)]
pub struct Hparams {
    pub layers: usize,
    pub context_length: usize,
    pub width: usize,
    pub ffn: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub vocabulary: usize,
    pub rope_base: f32,
    pub rms_eps: f32,
    pub post_norm_eps: f32,
    pub logit_scale: f32,
    pub final_logit_softcap: f32,
    pub sliding_window: usize,
    /// `swa[l] == true` means layer `l` uses Sliding-Window Attention + NeoX RoPE;
    /// `swa[l] == false` means layer `l` uses Full Causal Attention with NoPE.
    pub swa: Vec<bool>,
}

impl Hparams {
    pub fn from_header(header: &ModelHeader) -> Result<Self, String> {
        let arch = header
            .metadata
            .get("general.architecture")
            .and_then(Metadata::text)
            .ok_or("GGUF has no general.architecture")?;
        if arch != ARCHITECTURE {
            return Err(format!("expected GGUF architecture '{ARCHITECTURE}', got '{arch}'"));
        }
        let keys = Keys::new(header);
        let layers = keys.count("block_count")?;
        let context_length = keys.count("context_length")?;
        let width = keys.count("embedding_length")?;
        let ffn = keys.count("feed_forward_length")?;
        let heads = keys.count("attention.head_count")?;
        let kv_heads = keys.count("attention.head_count_kv")?;
        let head_dim = keys.count("attention.key_length")?;
        let value_dim = keys.count("attention.value_length").unwrap_or(head_dim);
        if value_dim != head_dim {
            return Err(format!("muse-glimmer expects key_length == value_length ({head_dim} != {value_dim})"));
        }
        if heads == 0 || kv_heads == 0 || heads % kv_heads != 0 {
            return Err(format!("invalid GQA head counts: {heads} / {kv_heads}"));
        }
        let rope_base = keys.float("rope.freq_base_swa").or_else(|_| keys.float("rope.freq_base"))? as f32;
        let rms_eps = keys.float("attention.layer_norm_rms_epsilon")? as f32;
        let logit_scale = keys.float("logit_scale").unwrap_or(1.0) as f32;
        let final_logit_softcap = keys.float("final_logit_softcapping").unwrap_or(0.0) as f32;
        let sliding_window = keys.count("attention.sliding_window")?;

        let swa: Vec<bool> = match header.metadata.get(&format!("{ARCHITECTURE}.attention.sliding_window_pattern")) {
            Some(Metadata::Array(items)) => {
                if items.len() != layers {
                    return Err(format!(
                        "sliding_window_pattern length {} does not match block_count {layers}",
                        items.len()
                    ));
                }
                items.iter().map(|v| matches!(v, Metadata::Bool(true))).collect()
            }
            _ => (0..layers).map(|l| (l + 1) % 4 != 0).collect(),
        };

        let vocabulary = header
            .metadata
            .get("tokenizer.ggml.tokens")
            .and_then(Metadata::array)
            .map(<[Metadata]>::len)
            .or_else(|| {
                header
                    .tensors
                    .iter()
                    .find(|t| t.name == "output.weight" || t.name == "token_embd.weight")
                    .and_then(|t| t.dimensions.get(1).copied())
                    .and_then(|v| usize::try_from(v).ok())
            })
            .ok_or("muse-glimmer GGUF has no vocabulary size")?;

        Ok(Self {
            layers,
            context_length,
            width,
            ffn,
            heads,
            kv_heads,
            head_dim,
            vocabulary,
            rope_base,
            rms_eps,
            post_norm_eps: POST_NORM_EPS,
            logit_scale,
            final_logit_softcap,
            sliding_window,
            swa,
        })
    }

    pub fn full_layers(&self) -> usize {
        self.swa.iter().filter(|&&is_swa| !is_swa).count()
    }

    pub fn swa_layers(&self) -> usize {
        self.swa.iter().filter(|&&is_swa| is_swa).count()
    }

    /// Bytes of FP16 K/V state per context position across all Full-attention layers (total across TP shards).
    pub fn full_kv_bytes_per_position(&self) -> u64 {
        (self.full_layers() * 2 * self.kv_heads * self.head_dim * 2) as u64
    }
}

/// Companion DFlash2 drafter hyperparameters parsed from its GGUF header.
#[derive(Debug, Clone, PartialEq)]
pub struct DFlashHparams {
    pub layers: usize,
    pub width: usize,
    pub ffn: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub sliding_window: usize,
    pub rope_base: f32,
    pub rms_eps: f32,
    pub causal: bool,
    pub block_size: usize,
    pub conv_kernel: usize,
    pub conv_group: usize,
    pub selector_rank: usize,
    pub selector_top_k: usize,
    pub target_layers: Vec<usize>,
    pub mask_token_id: u32,
    pub embedding_scale: f32,
    pub logit_scale: f32,
    pub final_logit_softcap: f32,
}

impl DFlashHparams {
    pub fn from_header(header: &ModelHeader) -> Result<Self, String> {
        let arch = header
            .metadata
            .get("general.architecture")
            .and_then(Metadata::text)
            .ok_or("DFlash GGUF has no general.architecture")?;
        if arch != DFLASH_ARCHITECTURE {
            return Err(format!("expected DFlash architecture '{DFLASH_ARCHITECTURE}', got '{arch}'"));
        }
        let keys = Keys::new(header);
        let layers = keys.count("block_count")?;
        let width = keys.count("embedding_length")?;
        let ffn = keys.count("feed_forward_length")?;
        let heads = keys.count("attention.head_count")?;
        let kv_heads = keys.count("attention.head_count_kv")?;
        let head_dim = keys.count("attention.key_length")?;
        let sliding_window = keys.count("attention.sliding_window")?;
        let rope_base = keys.float("rope.freq_base")? as f32;
        let rms_eps = keys.float("attention.layer_norm_rms_epsilon")? as f32;
        let causal = matches!(
            header.metadata.get(&format!("{DFLASH_ARCHITECTURE}.attention.causal")),
            Some(Metadata::Bool(true))
        );
        let block_size = keys.count("block_size")?;
        let conv_kernel = keys.count("conv_kernel_size")?;
        let conv_group = keys.count("conv_group_size")?;
        let selector_rank = keys.count("selector_rank")?;
        let selector_top_k = keys.count("selector_top_k")?;
        let target_layers: Vec<usize> = header
            .metadata
            .get(&format!("{DFLASH_ARCHITECTURE}.target_layers"))
            .and_then(Metadata::array)
            .ok_or("DFlash GGUF has no dflash.target_layers")?
            .iter()
            .map(|v| v.integer().and_then(|n| usize::try_from(n).ok()).ok_or("invalid dflash.target_layers entry"))
            .collect::<Result<_, _>>()?;
        let mask_token_id = header
            .metadata
            .get("tokenizer.ggml.mask_token_id")
            .and_then(Metadata::integer)
            .and_then(|v| u32::try_from(v).ok())
            .unwrap_or(DEFAULT_DFLASH_MASK);
        let embedding_scale = keys.float("embedding_scale").unwrap_or(1.0) as f32;
        let logit_scale = keys.float("logit_scale").unwrap_or(1.0) as f32;
        let final_logit_softcap = keys.float("final_logit_softcapping").unwrap_or(0.0) as f32;

        Ok(Self {
            layers,
            width,
            ffn,
            heads,
            kv_heads,
            head_dim,
            sliding_window,
            rope_base,
            rms_eps,
            causal,
            block_size,
            conv_kernel,
            conv_group,
            selector_rank,
            selector_top_k,
            target_layers,
            mask_token_id,
            embedding_scale,
            logit_scale,
            final_logit_softcap,
        })
    }

    pub fn conv_groups(&self) -> usize {
        self.width / self.conv_group
    }

    pub fn conv_proj_dim(&self) -> usize {
        2 * self.conv_kernel * self.conv_groups()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_real_muse_glimmer_and_dflash_gguf_headers_when_present() {
        let Ok(dir) = std::env::var("STRAYDOG_MUSE_GLIMMER_DIR") else {
            return;
        };
        let root = std::path::Path::new(&dir);
        let mut main_path = None;
        let mut dflash_path = None;
        for entry in std::fs::read_dir(root).expect("read STRAYDOG_MUSE_GLIMMER_DIR") {
            let p = entry.unwrap().path();
            if p.is_dir() {
                for sub in std::fs::read_dir(&p).unwrap() {
                    let sp = sub.unwrap().path();
                    let name = sp.file_name().and_then(|n| n.to_str()).unwrap_or("");
                    if name.ends_with(".gguf") && name.starts_with("Muse-Glimmer") {
                        main_path = Some(sp);
                    } else if name.ends_with(".gguf") && name.starts_with("dflash-") {
                        dflash_path = Some(sp);
                    }
                }
            } else {
                let name = p.file_name().and_then(|n| n.to_str()).unwrap_or("");
                if name.ends_with(".gguf") && name.starts_with("Muse-Glimmer") {
                    main_path = Some(p);
                } else if name.ends_with(".gguf") && name.starts_with("dflash-") {
                    dflash_path = Some(p);
                }
            }
        }
        if let Some(p) = main_path {
            let mut file = std::fs::File::open(&p).unwrap();
            let header = straydog_gguf::inspect(&mut file).unwrap();
            let hp = Hparams::from_header(&header).unwrap();
            assert_eq!(hp.layers, 52);
            assert_eq!(hp.width, 6656);
            assert_eq!(hp.ffn, 19968);
            assert_eq!((hp.heads, hp.kv_heads, hp.head_dim), (32, 2, 128));
            assert_eq!((hp.swa_layers(), hp.full_layers()), (39, 13));
            assert_eq!(hp.sliding_window, 2048);
            assert_eq!(hp.vocabulary, 202_048);
            assert!((hp.final_logit_softcap - 20.0).abs() < 1e-4);
            assert!((hp.logit_scale - 0.19611613).abs() < 1e-5);

            // Verify inkling2 tokenizer & control token IDs.
            let text = crate::text::Text::from_gguf(&header).unwrap();
            assert_eq!(text.added_token("<|begin_of_text|>"), Some(BOS));
            assert_eq!(text.added_token("<|end_of_text|>"), Some(EOS));
            assert_eq!(text.added_token("<|eom|>"), Some(EOM));
            assert_eq!(text.added_token("<|eot|>"), Some(EOT));
            assert_eq!(text.added_token("<|start|>"), Some(START));
            assert_eq!(text.added_token("<|message|>"), Some(MESSAGE));

            // Verify embedded Jinja chat template renders for low/medium/high/xhigh.
            let tpl_src = header
                .metadata
                .get("tokenizer.chat_template")
                .and_then(Metadata::text)
                .expect("tokenizer.chat_template");
            let tpl = crate::chat::ChatTemplate::new(tpl_src).unwrap();
            let msgs = crate::pyjson::parse(r#"[{"role":"user","content":"Hi"}]"#).unwrap();
            let empty = crate::pyjson::Value::Array(Vec::new());
            for (effort, strength) in [("low", "8"), ("medium", "32"), ("high", "256"), ("xhigh", "512")] {
                let rendered = tpl
                    .render_with(
                        &msgs,
                        &empty,
                        &[
                            ("bos_token", crate::pyjson::Value::Str("<|begin_of_text|>".into())),
                            ("reasoning_effort", crate::pyjson::Value::Str(effort.into())),
                        ],
                    )
                    .unwrap_or_else(|e| panic!("Muse-Glimmer chat template failed for {effort}: {e}"));
                assert!(rendered.starts_with("<|begin_of_text|>"));
                assert!(rendered.contains(&format!("Reasoning strength: {strength}.")));
                assert!(rendered.ends_with("<|start|>assistant"));
            }
        }
        if let Some(p) = dflash_path {
            let mut file = std::fs::File::open(&p).unwrap();
            let header = straydog_gguf::inspect(&mut file).unwrap();
            let df = DFlashHparams::from_header(&header).unwrap();
            assert_eq!(df.layers, 5);
            assert_eq!(df.width, 6656);
            assert_eq!(df.ffn, 19968);
            assert_eq!((df.heads, df.kv_heads, df.head_dim), (32, 8, 128));
            assert_eq!(df.block_size, 16);
            assert_eq!(df.target_layers, vec![2, 14, 26, 38, 50]);
            assert_eq!(df.mask_token_id, 201_818);
            assert_eq!(df.conv_proj_dim(), 1664);
        }
    }
}
