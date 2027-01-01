//! DFlash2 block-diffusion speculative drafters (Qwen3.8-Flash-Next's and Qwen4-35B-A3B's): their
//! metadata, header validation, and host-side [`CandidateSelector`].
//!
//! Each is five dense Qwen3 layers with 2-tap grouped dynamic causal convolutions, sliding-window
//! attention (`sliding_window = 2048`; Qwen3.8's non-causal, Qwen4's causal), and a rank-256 bilinear
//! candidate selector over the top-16 logits from the target model's shared `lm_head`; its input is
//! the target's layer outputs at five layers, each the mean of the four HyperConnection streams.
//!
//! Keeping the two 248,320 x 256 BF16 codebooks (254 MB) in host memory avoids consuming
//! VRAM for rows where a single draft pass touches at most `7 * 17` rows (~60 KB).

use std::collections::HashMap;

use crate::model::Rng;
use crate::sampling::{self, Generated, Sampling};

pub const DRAFTER_KIND: &str = "dflash2";

/// One DFlash2 drafter: the target model it drafts for, where its weights come from, and its shape.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Drafter {
    /// The target bundle's model ([`crate::bundle::MODEL`], [`crate::bundle::QWEN4`]).
    pub model: &'static str,
    /// The converted GGUF's `general.architecture`.
    pub architecture: &'static str,
    pub file_name: &'static str,
    pub source_repo: &'static str,
    pub source_revision: &'static str,
    /// The source repository's license, where it names one.
    pub source_license: Option<&'static str>,
    pub source_weights_bytes: u64,
    pub source_weights_sha256: &'static str,
    pub source_config_bytes: u64,
    pub source_config_sha256: &'static str,
    pub hidden: usize,
    pub intermediate: usize,
    pub q_heads: usize,
    pub kv_heads: usize,
    /// The target layers tapped for the drafter's features, in their order ([`Drafter::next_input`] says what of each is taken).
    pub target_layers: [usize; 5],
    pub rope_theta: f32,
    /// Whether a block's positions attend only to those before them (Qwen4's) or to the whole block (Qwen3.8's).
    pub causal: bool,
    /// Whether a tapped layer's feature is the next layer's attention input (its hyperconnection's mix of the normed streams: what
    /// Qwen4's drafter was trained on) rather than the mean of the layer's output streams.
    pub next_input: bool,
    /// Size and SHA-256 of the deterministic Q8_0 GGUF `straydog_provision::dflash2::convert` builds from `source_revision`.
    pub pinned_gguf_bytes: Option<u64>,
    pub pinned_gguf_sha256: Option<&'static str>,
}

impl Drafter {
    pub const fn q_dim(&self) -> usize {
        self.q_heads * HEAD_DIM
    }

    pub const fn kv_dim(&self) -> usize {
        self.kv_heads * HEAD_DIM
    }

    pub const fn target_feature_dim(&self) -> usize {
        self.target_layers.len() * self.hidden
    }

    pub const fn conv_groups(&self) -> usize {
        self.hidden / CONV_GROUP
    }

    pub const fn conv_proj_dim(&self) -> usize {
        2 * CONV_KERNEL * self.conv_groups()
    }

    /// Pinned [`crate::bundle::Asset`] metadata for the converted Q8_0 GGUF.
    pub fn asset(&self) -> crate::bundle::Asset {
        crate::bundle::Asset {
            name: self.file_name.to_string(),
            bytes: self.pinned_gguf_bytes.unwrap_or(0),
            sha256: self.pinned_gguf_sha256.unwrap_or("").to_string(),
        }
    }
}

/// Qwen3.8-Flash-Next's: `incoai/Qwen3.8-Flash-Next-DFlash2` (`Apache-2.0`).
pub const QWEN38: Drafter = Drafter {
    model: crate::bundle::MODEL,
    architecture: "qwen38_dflash2",
    file_name: "Qwen3.8-Flash-Next-DFlash2-Q8_0.gguf",
    source_repo: "incoai/Qwen3.8-Flash-Next-DFlash2",
    source_revision: "a22a1744e85c17364dcc54a6a420af7135d4c7f6",
    source_license: Some("Apache-2.0"),
    source_weights_bytes: 1_206_140_008,
    source_weights_sha256: "d6723f2a359eaf33ec0c95f22ae8edda896774020c552296a85e1913b4d3186f",
    source_config_bytes: 1_236,
    source_config_sha256: "2409575986f9ea24d455343eb469c0e6940def5edab1d1be503bb8eb4cc3b1b9",
    hidden: 2560,
    intermediate: 7680,
    q_heads: 32,
    kv_heads: 8,
    target_layers: [5, 15, 25, 35, 45],
    rope_theta: 10_000.0,
    causal: false,
    next_input: false,
    pinned_gguf_bytes: Some(760_351_456),
    pinned_gguf_sha256: Some("4b1e8b371b47703ee9b6a92ef4c308b17b3ff1d1106573bff3ce1c6c07b73b22"),
};

/// Qwen4-35B-A3B's: `RadixArk/Qwen4-35B-A3B-Dflash2` (its card names no license).
pub const QWEN4: Drafter = Drafter {
    model: crate::bundle::QWEN4,
    architecture: "qwen4_dflash2",
    file_name: "Qwen4-35B-A3B-DFlash2-Q8_0.gguf",
    source_repo: "RadixArk/Qwen4-35B-A3B-Dflash2",
    source_revision: "cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7",
    source_license: None,
    source_weights_bytes: 790_326_352,
    source_weights_sha256: "50dd263ecee4e8e8ec26c1a7c3d3b9630450305483c35cad2f4b60cb7ad3dc9d",
    source_config_bytes: 2_072,
    source_config_sha256: "62812584d0cb5a1824a8141d7996cd546a97df952fe785a8e6e0c07e96a0801f",
    hidden: 2048,
    intermediate: 6144,
    q_heads: 16,
    kv_heads: 2,
    target_layers: [19, 23, 27, 31, 35],
    rope_theta: 10_000_000.0,
    causal: true,
    next_input: true,
    pinned_gguf_bytes: Some(539_372_256),
    pinned_gguf_sha256: Some("391ee123790cfa7b7fd474211e1c4a8968855afdfed98b5c051ceb4a9af329c6"),
};

/// Every drafter Straydog runs.
pub const DRAFTERS: [&Drafter; 2] = [&QWEN38, &QWEN4];

/// The drafter of the target bundle's `model`.
pub fn for_model(model: &str) -> Option<&'static Drafter> {
    DRAFTERS.into_iter().find(|drafter| drafter.model == model)
}

/// The drafter whose converted GGUF has this `general.architecture`.
pub fn by_architecture(architecture: &str) -> Option<&'static Drafter> {
    DRAFTERS.into_iter().find(|drafter| drafter.architecture == architecture)
}

/// The drafter whose converted GGUF has this file name.
pub fn by_file_name(name: &str) -> Option<&'static Drafter> {
    DRAFTERS.into_iter().find(|drafter| drafter.file_name == name)
}

// Qwen3.8's drafter by its old names.
pub const ARCHITECTURE: &str = QWEN38.architecture;
pub const FILE_NAME: &str = QWEN38.file_name;
pub const SOURCE_REPO: &str = QWEN38.source_repo;
pub const SOURCE_REVISION: &str = QWEN38.source_revision;
pub const SOURCE_WEIGHTS_FILE: &str = "model.safetensors";
pub const SOURCE_WEIGHTS_BYTES: u64 = QWEN38.source_weights_bytes;
pub const SOURCE_WEIGHTS_SHA256: &str = QWEN38.source_weights_sha256;
pub const SOURCE_CONFIG_BYTES: u64 = QWEN38.source_config_bytes;
pub const SOURCE_CONFIG_SHA256: &str = QWEN38.source_config_sha256;

pub const LAYERS: usize = 5;
pub const HIDDEN: usize = QWEN38.hidden;
pub const INTERMEDIATE: usize = QWEN38.intermediate;
pub const Q_HEADS: usize = QWEN38.q_heads;
pub const KV_HEADS: usize = QWEN38.kv_heads;
pub const HEAD_DIM: usize = 128;
pub const Q_DIM: usize = QWEN38.q_dim(); // 4096
pub const KV_DIM: usize = QWEN38.kv_dim(); // 1024
pub const SLIDING_WINDOW: usize = 2048;
pub const BLOCK_SIZE: usize = 8;
pub const MAX_DRAFTS: usize = BLOCK_SIZE - 1;
/// Phase 5: Qwen4-35B-A3B extended copy-draft cap (`<= 14` rows, `<= 13` copied drafts) for
/// verbatim n-gram long matches (`QWEN_LONG_MATCH`), while DFlash2 remains locked at its
/// empirically optimal trained `BLOCK_SIZE = 8` (`7` drafts).
pub const QWEN4_COPY_BLOCK_SIZE: usize = 14;
pub const QWEN4_COPY_MAX_DRAFTS: usize = QWEN4_COPY_BLOCK_SIZE - 1;
pub const TARGET_LAYERS: [usize; 5] = QWEN38.target_layers;
pub const TARGET_FEATURE_DIM: usize = QWEN38.target_feature_dim(); // 12800
pub const CONV_KERNEL: usize = 2;
pub const CONV_GROUP: usize = 16;
pub const CONV_GROUPS: usize = QWEN38.conv_groups(); // 160
pub const CONV_PROJ_DIM: usize = QWEN38.conv_proj_dim(); // 640
pub const MASK_TOKEN_ID: u32 = 248_077;
pub const SELECTOR_RANK: usize = 256;
pub const SELECTOR_TOP_K: usize = 16;

/// Runtime CandidateSelector top-K width (defaults to [`SELECTOR_TOP_K`], overrideable via
/// `STRAYDOG_DFLASH_TOPK` within `8..=64` for live A/B verification).
#[inline]
pub fn selector_top_k() -> usize {
    static TOP_K: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *TOP_K.get_or_init(|| {
        std::env::var("STRAYDOG_DFLASH_TOPK")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
            .map(|k| k.clamp(8, 64))
            .unwrap_or(SELECTOR_TOP_K)
    })
}

/// Shared resident thread pool for parallel multi-seat DFlash2 [`CandidateSelector`] scoring
/// across engines (Qwen3.8 / Qwen4 E2 batched selection and Muse-Glimmer batched draft-tree
/// selection; capped at 8 worker threads).
pub(crate) fn selector_pool() -> Option<&'static rayon::ThreadPool> {
    static POOL: std::sync::OnceLock<Option<rayon::ThreadPool>> = std::sync::OnceLock::new();
    POOL.get_or_init(|| {
        let count = std::thread::available_parallelism()
            .map_or(1, usize::from)
            .min(8);
        if count < 2 {
            return None;
        }
        rayon::ThreadPoolBuilder::new()
            .num_threads(count)
            .thread_name(|i| format!("dflash2-sel-{i}"))
            .build()
            .ok()
    })
    .as_ref()
}
pub const ROPE_THETA: f32 = QWEN38.rope_theta;
pub const RMS_EPS: f32 = 1e-6;
pub const VOCABULARY: usize = 248_320;
pub const TENSOR_COUNT: usize = 6 + LAYERS * 15; // 81

pub const GGML_F32: u32 = 0;
pub const GGML_F16: u32 = 1;
pub const GGML_Q8_0: u32 = 8;
pub const GGML_BF16: u32 = 30;

/// Expected tensor role in the DFlash2 GGUF file.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TensorRole {
    /// Linear weight matrix (quantized to Q8_0 by `fetch-dflash`; BF16/F16/F32 also accepted).
    Linear,
    /// RMSNorm vector or dynamic conv `base_kernel` stored as F32 (no +1 offset).
    Float32,
    /// Host-resident BF16 candidate selector codebook `[256, 248320]` (GGUF order).
    CodebookBf16,
}

/// Specification of one tensor in a DFlash2 GGUF file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorSpec {
    pub gguf_name: String,
    pub source_name: String,
    /// Dimensions in GGUF order (innermost / input dimension first).
    pub gguf_dims: Vec<u64>,
    pub role: TensorRole,
}

/// Exact deterministic list of all 81 tensors in a DFlash2 GGUF file of `drafter`'s shape.
pub fn tensor_specs(drafter: &Drafter) -> Vec<TensorSpec> {
    let (hidden, intermediate) = (drafter.hidden as u64, drafter.intermediate as u64);
    let (q_dim, kv_dim) = (drafter.q_dim() as u64, drafter.kv_dim() as u64);
    let (features, conv_proj) = (drafter.target_feature_dim() as u64, drafter.conv_proj_dim() as u64);
    let mut specs = Vec::with_capacity(TENSOR_COUNT);
    specs.push(TensorSpec {
        gguf_name: "dflash.fc.weight".into(),
        source_name: "fc.weight".into(),
        gguf_dims: vec![features, hidden],
        role: TensorRole::Linear,
    });
    specs.push(TensorSpec {
        gguf_name: "dflash.hidden_norm.weight".into(),
        source_name: "hidden_norm.weight".into(),
        gguf_dims: vec![hidden],
        role: TensorRole::Float32,
    });
    specs.push(TensorSpec {
        gguf_name: "dflash.norm.weight".into(),
        source_name: "norm.weight".into(),
        gguf_dims: vec![hidden],
        role: TensorRole::Float32,
    });
    specs.push(TensorSpec {
        gguf_name: "dflash.selector.hidden_proj.weight".into(),
        source_name: "candidate_selector.hidden_projection.weight".into(),
        gguf_dims: vec![hidden, SELECTOR_RANK as u64],
        role: TensorRole::Linear,
    });
    specs.push(TensorSpec {
        gguf_name: "dflash.selector.predecessor_codebook".into(),
        source_name: "candidate_selector.predecessor_codebook".into(),
        gguf_dims: vec![SELECTOR_RANK as u64, VOCABULARY as u64],
        role: TensorRole::CodebookBf16,
    });
    specs.push(TensorSpec {
        gguf_name: "dflash.selector.successor_codebook".into(),
        source_name: "candidate_selector.successor_codebook".into(),
        gguf_dims: vec![SELECTOR_RANK as u64, VOCABULARY as u64],
        role: TensorRole::CodebookBf16,
    });
    for layer in 0..LAYERS {
        let g = |suffix: &str| format!("dflash.blk.{layer}.{suffix}");
        let s = |suffix: &str| format!("layers.{layer}.{suffix}");
        let layer_specs = [
            (g("attn_norm.weight"), s("input_layernorm.weight"), vec![hidden], TensorRole::Float32),
            (g("attn_conv.base_kernel"), s("attention_conv.base_kernel"), vec![hidden, CONV_KERNEL as u64, 2], TensorRole::Float32),
            (g("attn_conv.kernel_proj.weight"), s("attention_conv.kernel_projection.weight"), vec![hidden, conv_proj], TensorRole::Linear),
            (g("attn_q.weight"), s("self_attn.q_proj.weight"), vec![hidden, q_dim], TensorRole::Linear),
            (g("attn_k.weight"), s("self_attn.k_proj.weight"), vec![hidden, kv_dim], TensorRole::Linear),
            (g("attn_v.weight"), s("self_attn.v_proj.weight"), vec![hidden, kv_dim], TensorRole::Linear),
            (g("attn_output.weight"), s("self_attn.o_proj.weight"), vec![q_dim, hidden], TensorRole::Linear),
            (g("attn_q_norm.weight"), s("self_attn.q_norm.weight"), vec![HEAD_DIM as u64], TensorRole::Float32),
            (g("attn_k_norm.weight"), s("self_attn.k_norm.weight"), vec![HEAD_DIM as u64], TensorRole::Float32),
            (g("ffn_norm.weight"), s("post_attention_layernorm.weight"), vec![hidden], TensorRole::Float32),
            (g("ffn_conv.base_kernel"), s("mlp_conv.base_kernel"), vec![hidden, CONV_KERNEL as u64, 2], TensorRole::Float32),
            (g("ffn_conv.kernel_proj.weight"), s("mlp_conv.kernel_projection.weight"), vec![hidden, conv_proj], TensorRole::Linear),
            (g("ffn_gate.weight"), s("mlp.gate_proj.weight"), vec![hidden, intermediate], TensorRole::Linear),
            (g("ffn_up.weight"), s("mlp.up_proj.weight"), vec![hidden, intermediate], TensorRole::Linear),
            (g("ffn_down.weight"), s("mlp.down_proj.weight"), vec![intermediate, hidden], TensorRole::Linear),
        ];
        for (gguf_name, source_name, gguf_dims, role) in layer_specs {
            specs.push(TensorSpec { gguf_name, source_name, gguf_dims, role });
        }
    }
    specs
}

/// Validate a parsed GGUF header as a DFlash2 drafter, returning which one it is.
pub fn validate_header(header: &straydog_gguf::ModelHeader) -> Result<&'static Drafter, String> {
    let drafter = by_architecture(&header.architecture).filter(|_| header.shard_count == 1).ok_or_else(|| format!(
        "Straydog DFlash2 header mismatch: architecture={:?}, shards={}",
        header.architecture, header.shard_count
    ))?;
    let specs = tensor_specs(drafter);
    if header.tensors.len() != specs.len() {
        return Err(format!(
            "Straydog DFlash2 tensor count mismatch: got {}, expected {}",
            header.tensors.len(), specs.len()
        ));
    }
    let by_name: HashMap<&str, &straydog_gguf::TensorInfo> =
        header.tensors.iter().map(|t| (t.name.as_str(), t)).collect();
    for spec in &specs {
        let info = by_name.get(spec.gguf_name.as_str())
            .ok_or_else(|| format!("Straydog DFlash2 missing tensor: {}", spec.gguf_name))?;
        if info.dimensions != spec.gguf_dims {
            return Err(format!(
                "Straydog DFlash2 tensor {} shape mismatch: got {:?}, expected {:?}",
                spec.gguf_name, info.dimensions, spec.gguf_dims
            ));
        }
        let kind_ok = match spec.role {
            TensorRole::Linear => matches!(info.quant_type, GGML_Q8_0 | GGML_BF16 | GGML_F16 | GGML_F32),
            TensorRole::Float32 => info.quant_type == GGML_F32,
            TensorRole::CodebookBf16 => info.quant_type == GGML_BF16,
        };
        if !kind_ok {
            return Err(format!(
                "Straydog DFlash2 tensor {} has unsupported quant type {}",
                spec.gguf_name, info.quant_type
            ));
        }
    }
    Ok(drafter)
}

/// Qwen3.8's converted GGUF, pinned (see [`Drafter::pinned_gguf_bytes`]).
pub const PINNED_GGUF_BYTES: Option<u64> = QWEN38.pinned_gguf_bytes;
pub const PINNED_GGUF_SHA256: Option<&str> = QWEN38.pinned_gguf_sha256;

/// Pinned [`crate::bundle::Asset`] metadata for Qwen3.8's converted Q8_0 DFlash2 GGUF.
pub fn asset() -> crate::bundle::Asset {
    QWEN38.asset()
}

/// The DFlash2 GGUF inside `dir`, of any drafter, and which drafter's it is.
pub fn find_in(dir: &std::path::Path) -> Option<(std::path::PathBuf, &'static Drafter)> {
    DRAFTERS.into_iter().map(|drafter| (dir.join(drafter.file_name), drafter)).find(|(path, _)| path.is_file())
}

/// Returns the DFlash2 GGUF path inside `dir` when present (of any drafter).
pub fn file_in(dir: &std::path::Path) -> Option<std::path::PathBuf> {
    find_in(dir).map(|(path, _)| path)
}

/// Softmax probability of the top-1 candidate over the scored top-K list.
#[inline]
pub fn top1_prob(scored: &[(f32, u32)]) -> f32 {
    let Some(&(max, _)) = scored.first() else { return 0.0 };
    if !max.is_finite() {
        return 0.0;
    }
    let sum: f64 = scored
        .iter()
        .filter(|&&(s, _)| s.is_finite())
        .map(|&(s, _)| ((s - max) as f64).exp())
        .sum();
    if sum > 0.0 { (1.0 / sum) as f32 } else { 0.0 }
}

/// Lossless pre-draw confidence computed strictly BEFORE drawing token `pos` from `rng`:
/// - Combines filtered proposal top-1 probability with the unread-vocabulary tail coverage
///   `c_cov = S_in / (S_in + M_tail * exp(raw_floor - l_0))` (when `raw_floor` comes from a full
///   top-K list of the 248K vocabulary) so multimodal high-certainty steps (`l_0 - raw_floor >> 1`)
///   are distinguished cleanly from flat-tail uncertainty (`l_0 - raw_floor ~ 1`) from pass 1.
/// - For speculative sampling (`drawn == true`, `T > 0`), applies smooth temperature exponent
///   `beta(T) = (1.0 - 0.5 * T).clamp(0.5, 1.0)` (continuous at `T -> 0+`: `beta(0) = 1.0`),
///   reflecting that rejection sampling over multiple valid modes accepts far above single-mode `top_prob`.
#[inline]
pub fn pre_draw_confidence(
    scored: &[(f32, u32)],
    raw_floor: Option<f32>,
    drawn: bool,
    sampling: &crate::sampling::Sampling,
) -> f32 {
    let Some(&(max_l, _)) = scored.first() else {
        return 0.0;
    };
    if !max_l.is_finite() {
        return 0.0;
    }
    let c_cov = if let Some(floor_l) = raw_floor.filter(|f| f.is_finite()) {
        let s_in: f64 = scored
            .iter()
            .filter(|&&(s, _)| s.is_finite())
            .map(|&(s, _)| f64::from(s - max_l).exp())
            .sum();
        let t_tail = 4.0 * f64::from((floor_l - max_l).min(0.0)).exp();
        let denom = s_in + t_tail;
        if denom > 0.0 { (s_in / denom).clamp(0.0, 1.0) } else { 1.0 }
    } else {
        1.0
    };
    if !drawn {
        let p = f64::from(top1_prob(scored)).clamp(0.0, 1.0);
        (p * c_cov).clamp(0.0, 1.0) as f32
    } else {
        let p = f64::from(crate::sampling::top_prob(scored, sampling)).clamp(0.0, 1.0);
        let t = f64::from(sampling.temperature.max(0.0));
        let beta = (1.0 - 0.5 * t).clamp(0.5, 1.0);
        (p.powf(beta) * c_cov).clamp(0.0, 1.0) as f32
    }
}

/// Online expectation-optimal speculative width policy for full-residency DFlash2.
///
/// Tracks per-width EMA pass latency `T(k)` (`k` drafts = `k + 1` verify rows) while
/// ignoring each width's first cold CUDA/HIP graph-capture pass and enforcing monotonicity
/// `T(k) < T(k + 1)` so a single outlier can never lock width selection. Calibrates the
/// CandidateSelector top-16 probabilities via power scaling `q_j = p_j^gamma` updated online
/// with Wald's stopping-time identity (`E[accepted] == E[sum_{j < tested} p_j^gamma]`).
#[derive(Debug, Clone)]
pub struct Policy {
    ema_ms: [f64; BLOCK_SIZE],
    counts: [u32; BLOCK_SIZE],
    warmed: [bool; BLOCK_SIZE],
    draft_ema_ms: f64,
    draft_counts: u32,
    draft_warmed: bool,
    gamma: f64,
    last_probs: [f32; MAX_DRAFTS],
    last_len: usize,
    /// Running mean of net milliseconds saved per drafted round (`(1 + accepted) * T(0) - pass_ms`).
    net_saved_ema: f64,
    /// Decayed sum of pure pass ms and emitted tokens on DFlash2 rounds (`ms_sum / tok_sum` avoids
    /// Jensen's inequality bias from averaging per-pass ratios `ms / (1 + accepted)`).
    dflash_ms_sum: f64,
    dflash_tok_sum: f64,
    dflash_mpt_samples: u32,
    drafted_rounds: u32,
    unprofitable_streak: u32,
    pause_left: u32,
    pause_len: u32,
}

impl Default for Policy {
    fn default() -> Self {
        Self::new()
    }
}

impl Policy {
    const INITIAL_PAUSE: u32 = 6;
    const MAX_PAUSE: u32 = 24;
    const PROBE_PERIOD: u32 = 32;

    pub fn new() -> Self {
        Self {
            ema_ms: [0.0; BLOCK_SIZE],
            counts: [0; BLOCK_SIZE],
            warmed: [false; BLOCK_SIZE],
            draft_ema_ms: 0.0,
            draft_counts: 0,
            draft_warmed: false,
            gamma: 1.0,
            last_probs: [0.0; MAX_DRAFTS],
            last_len: 0,
            net_saved_ema: 0.0,
            dflash_ms_sum: 0.0,
            dflash_tok_sum: 0.0,
            dflash_mpt_samples: 0,
            drafted_rounds: 0,
            unprofitable_streak: 0,
            pause_left: 0,
            pause_len: Self::INITIAL_PAUSE,
        }
    }

    /// Clear transient domain/pause calibration at the start of a new request while preserving learned hardware timings.
    pub fn begin_request(&mut self) {
        self.pause_left = 0;
        self.unprofitable_streak = 0;
        self.pause_len = Self::INITIAL_PAUSE;
        self.net_saved_ema = 0.0;
        self.drafted_rounds = 0;
        self.gamma = 1.0;
    }

    /// Whether to run the 5-layer denoiser on this decode step (false while paused after sustained
    /// unprofitable drafting, automatically probing once the pause elapses).
    pub fn should_draft(&mut self) -> bool {
        if self.pause_left > 0 {
            self.pause_left -= 1;
            return false;
        }
        true
    }

    /// Current power-scaling exponent `gamma in [0.45, 4.0]`.
    #[inline]
    pub fn gamma(&self) -> f64 {
        self.gamma
    }

    /// Effective calibrated step-`pos` acceptance estimate for pre-draw probability `raw_prob`.
    #[inline]
    pub fn effective_prob(&self, _pos: usize, raw_prob: f32) -> f64 {
        let p = f64::from(raw_prob).clamp(0.0, 1.0);
        if p <= 0.0 {
            return 0.0;
        }
        p.powf(self.gamma).clamp(0.0, 0.985)
    }

    /// Learned pure `ms / token` (`E[ms] / E[tok]`) of DFlash2 rounds once warmed (>= 2 samples), for medium-match gating.
    #[inline]
    pub fn dflash_ms_per_tok(&self) -> Option<f64> {
        (self.dflash_mpt_samples >= 2 && self.dflash_tok_sum > 0.0).then_some(self.dflash_ms_sum / self.dflash_tok_sum)
    }

    /// Periodic full-width probe trigger while fewer than 3 distinct multi-row widths are warmed.
    #[inline]
    pub fn probe_due(&self) -> bool {
        self.drafted_rounds > 0 && self.drafted_rounds % Self::PROBE_PERIOD == 0
    }

    /// Apply Andrew's lower convex hull to `curve[0..n]` and linearly interpolate between hull
    /// vertices so marginal step costs `curve[k] - curve[k - 1]` are strictly non-decreasing.
    /// Eliminates non-convex step jumps (EMA noise or 8->9 chunk boundaries) from draft width selection.
    fn convexify_lower_hull(curve: &mut [f64]) {
        let n = curve.len();
        if n <= 2 {
            return;
        }
        let mut hull: Vec<usize> = Vec::with_capacity(n);
        for i in 0..n {
            while hull.len() >= 2 {
                let a = hull[hull.len() - 2];
                let b = hull[hull.len() - 1];
                // Keep strictly convex lower turns: slope(a->b) <= slope(b->i)
                let lhs = (curve[b] - curve[a]) * (i - b) as f64;
                let rhs = (curve[i] - curve[b]) * (b - a) as f64;
                if lhs > rhs {
                    hull.pop();
                } else {
                    break;
                }
            }
            hull.push(i);
        }
        let orig: Vec<f64> = curve.to_vec();
        for win in hull.windows(2) {
            let (a, b) = (win[0], win[1]);
            let span = (b - a) as f64;
            for k in (a + 1)..b {
                let t = (k - a) as f64 / span;
                curve[k] = orig[a] + t * (orig[b] - orig[a]);
            }
        }
    }

    /// Build a strictly monotone, lower-convex predicted latency curve `T(0..=MAX_DRAFTS)` in ms.
    /// Fits the multi-row slope `b` exclusively on `k in 1..=MAX_DRAFTS` (`V = 2..8`) when warmed
    /// so the one-time `V=1 -> V>=2` kernel-transition jump (`T(1) - T(0)`) never inflates `b`
    /// and locks out wider draft widths `k = 4..7`.
    fn latency_curve(&self) -> [f64; BLOCK_SIZE] {
        let mut sw = 0.0f64;
        let (mut sx, mut sy, mut sxx, mut sxy) = (0.0, 0.0, 0.0, 0.0);
        let mut distinct_multi = 0usize;
        let mut only_multi: Option<(f64, f64)> = None;
        for i in 1..BLOCK_SIZE {
            let c = self.counts[i];
            if c > 0 {
                let w = c.min(16) as f64;
                let x = i as f64;
                let y = self.ema_ms[i];
                sw += w;
                sx += w * x;
                sy += w * y;
                sxx += w * x * x;
                sxy += w * x * y;
                distinct_multi += 1;
                only_multi = Some((x, y));
            }
        }
        let (a, b) = if distinct_multi >= 2 {
            let denom = sw * sxx - sx * sx;
            if denom > 1e-9 {
                let b = ((sw * sxy - sx * sy) / denom).clamp(0.12, 10.0);
                let a = ((sy - b * sx) / sw).max(2.0);
                (a, b)
            } else {
                (7.0, 0.55)
            }
        } else if let Some((x1, y1)) = only_multi {
            if self.counts[0] > 0 && x1 >= 2.0 {
                let y0 = self.ema_ms[0];
                let b = ((y1 - y0) / (x1 + 0.8)).clamp(0.12, 3.0);
                let a = (y1 - b * x1).max(y0.max(2.0));
                (a, b)
            } else {
                let b = (0.08 * y1).clamp(0.18, 1.5);
                let a = (y1 - b * x1).max(2.0);
                (a, b)
            }
        } else if self.counts[0] > 0 {
            let y0 = self.ema_ms[0];
            let b = (0.08 * y0).clamp(0.18, 1.5);
            let a = (y0 + b).max(2.0);
            (a, b)
        } else {
            (7.0, 0.55)
        };

        let mut curve = [0.0f64; BLOCK_SIZE];
        let min_step = (0.25 * b).max(0.12);
        for (i, slot) in curve.iter_mut().enumerate().skip(1) {
            let lin = a + b * i as f64;
            *slot = if self.counts[i] >= 2 {
                self.ema_ms[i].clamp((lin - 2.0).max(2.0), lin + 2.5)
            } else {
                lin
            };
        }
        curve[0] = if self.counts[0] >= 1 {
            self.ema_ms[0].clamp(1.5, (curve[1] - min_step).max(1.5))
        } else {
            (a - 0.5 * b).max(2.0).min((curve[1] - min_step).max(1.5))
        };
        for i in 1..BLOCK_SIZE {
            if curve[i] < curve[i - 1] + min_step {
                curve[i] = curve[i - 1] + min_step;
            }
        }
        // Apply lower convex hull strictly to the multi-row regime `curve[1..]` (`V = 2..8`) so the
        // one-time `V=1 -> V>=2` kernel-transition step `curve[1] - curve[0]` is NEVER smeared across
        // `k = 1..7` (which would artificially inflate marginal multi-row slope `b` by +25-30%).
        Self::convexify_lower_hull(&mut curve[1..]);
        curve
    }

    /// Create a lossless sequential pre-draw stopper using the lower-convex latency curve.
    /// Calling `should_continue(pre_draw_prob)` BEFORE drawing token `k` guarantees that keeping
    /// drafts `0..k` never depends on the realized value of draft `k` or later tokens.
    pub fn step_stopper(&self) -> StepStopper {
        StepStopper {
            curve: self.latency_curve(),
            draft_sunk: self.draft_ema_ms,
            gamma: self.gamma,
            k: 0,
            chain: 1.0,
            expected_acc: 0.0,
            force_first: false,
            force_all: false,
        }
    }

    /// Pre-draw sequential stopper for a pass where the 5-layer GPU denoiser has ALREADY run:
    /// keeps the `k == 0` draft when `pre_draw_prob >= 0.12` (preventing 0-draft `gamma` lock-in
    /// on prose while remaining strictly pre-draw lossless) and otherwise evaluates
    /// `(curve[k] + draft_sunk) / (1 + E[acc])`; wires `probe_due()` every 32 rounds while fewer
    /// than 3 distinct multi-row widths are warmed.
    pub fn step_stopper_for_drafted_pass(&self) -> StepStopper {
        let mut st = self.step_stopper();
        st.force_first = true;
        if self.probe_due() && self.counts[1..].iter().filter(|&&c| c >= 2).count() < 3 {
            st.force_all = true;
        }
        st
    }

    /// Record the pre-draw probabilities of the drafts actually kept by sequential stopping.
    pub fn record_kept_probs(&mut self, step_probs: &[f32]) {
        let len = step_probs.len().min(MAX_DRAFTS);
        self.last_len = len;
        for (dst, &src) in self.last_probs[..len].iter_mut().zip(&step_probs[..len]) {
            *dst = src;
        }
    }

    /// Predicted pass time in milliseconds for verifying `k` drafts (`k + 1` rows).
    pub fn predict_ms(&self, k: usize) -> f64 {
        self.latency_curve()[k.min(MAX_DRAFTS)]
    }

    /// Read-only check for E2 batched drafting: whether the policy currently allows drafting
    /// without mutating `pause_left` (preserves `N == 1` policy purity).
    pub fn should_draft_readonly(&self) -> bool {
        self.pause_left == 0
    }

    /// Read-only variant of [`Policy::choose_drafts`] for E2 batched passes: computes the
    /// optimal draft width from the learned pure-verify latency curve plus the already-spent
    /// drafter sunk cost (`draft_ema_ms`), without mutating `last_len`/`last_probs`.
    pub fn choose_drafts_readonly(&self, step_probs: &[f32]) -> usize {
        let max_k = step_probs.len().min(MAX_DRAFTS);
        let curve = self.latency_curve();
        let draft_sunk = self.draft_ema_ms;
        let gamma = self.gamma;
        let mut best_k = 0usize;
        let mut best_ms_per_tok = curve[0] + draft_sunk;
        let mut chain = 1.0f64;
        let mut expected_acc = 0.0f64;
        for k in 1..=max_k {
            let p = f64::from(step_probs[k - 1]).clamp(0.0, 1.0);
            let q = if p > 0.0 { p.powf(gamma).clamp(0.0, 0.985) } else { 0.0 };
            chain *= q;
            expected_acc += chain;
            let ms_per_tok = (curve[k] + draft_sunk) / (1.0 + expected_acc);
            if ms_per_tok < best_ms_per_tok {
                best_ms_per_tok = ms_per_tok;
                best_k = k;
            }
        }
        best_k
    }

    /// Choose the draft count `k in 0..=step_probs.len()` minimizing expected `ms / token`,
    /// using power-calibrated per-step probabilities `q_j = p_j^gamma`.
    pub fn choose_drafts(&mut self, step_probs: &[f32]) -> usize {
        let best_k = self.choose_drafts_readonly(step_probs);
        self.last_len = best_k;
        for (dst, &src) in self.last_probs[..best_k].iter_mut().zip(&step_probs[..best_k]) {
            *dst = src;
        }
        best_k
    }

    /// Record the actual duration and accepted draft count of a completed verify pass.
    pub fn record(&mut self, drafts: usize, accepted: usize, pass_seconds: f64) {
        self.record_pass(drafts, accepted, pass_seconds, 0.0);
    }

    /// Record a completed pass with the drafter's own duration separated out.
    pub fn record_pass(&mut self, drafts: usize, accepted: usize, pass_seconds: f64, draft_seconds: f64) {
        self.record_pass_ex(drafts, accepted, pass_seconds, draft_seconds, 0.0);
    }

    /// Record a completed pass separating out both `draft_seconds` and transient host `ple_wait_seconds`:
    /// - Isolates cold host PLE shard page-fault stalls from both `ema_ms[k]` and `net_saved_ema`.
    /// - Uses faster downward EMA recovery (`alpha = 0.35`) when current latency is lower than EMA.
    /// - Calibrates `gamma in [0.45, 4.0]` via Wald's identity on the exact pre-draw confidences.
    pub fn record_pass_ex(
        &mut self,
        drafts: usize,
        accepted: usize,
        pass_seconds: f64,
        draft_seconds: f64,
        ple_wait_seconds: f64,
    ) {
        let k = drafts.min(MAX_DRAFTS);
        let baseline_ms = self.latency_curve()[0];
        let ple_s = if ple_wait_seconds.is_finite() && ple_wait_seconds > 0.0 {
            ple_wait_seconds
        } else {
            0.0
        };
        let pure_pass_s = (pass_seconds - ple_s).max(0.0);
        let total_ms = pure_pass_s * 1e3;
        let draft_ms = draft_seconds * 1e3;
        if draft_ms.is_finite() && draft_ms > 0.05 && draft_ms < 100.0 {
            if !self.draft_warmed {
                // Skip the first drafted pass because it includes cold CUDA/HIP graph capture.
                self.draft_warmed = true;
            } else {
                let c = self.draft_counts;
                if c == 0 {
                    self.draft_ema_ms = draft_ms;
                } else {
                    let capped = draft_ms.min(1.6 * self.draft_ema_ms);
                    let alpha = if draft_ms < self.draft_ema_ms {
                        0.35
                    } else if c < 4 {
                        1.0 / (c + 1) as f64
                    } else {
                        0.15
                    };
                    self.draft_ema_ms += alpha * (capped - self.draft_ema_ms);
                }
                self.draft_counts = c.saturating_add(1);
            }
        }
        let curve_ms = if draft_seconds > 0.0 {
            (pure_pass_s - draft_seconds).max(0.0) * 1e3
        } else {
            total_ms
        };
        if curve_ms.is_finite() && curve_ms > 0.5 && curve_ms < 500.0 {
            if !self.warmed[k] {
                // Skip each width's first pass because it includes cold CUDA/HIP graph capture.
                self.warmed[k] = true;
            } else {
                let c = self.counts[k];
                if c == 0 {
                    self.ema_ms[k] = curve_ms;
                } else {
                    let capped = curve_ms.min(1.45 * self.ema_ms[k]);
                    let alpha = if curve_ms < self.ema_ms[k] {
                        0.35
                    } else if c < 4 {
                        1.0 / (c + 1) as f64
                    } else {
                        0.15
                    };
                    self.ema_ms[k] += alpha * (capped - self.ema_ms[k]);
                }
                self.counts[k] = c.saturating_add(1);
            }
        }
        if drafts > 0 && drafts == self.last_len {
            // Wald-unbiased online Newton update on gamma in [0.45, 4.0]:
            let tested = (accepted + 1).min(drafts);
            let mut pred_sum = 0.0f64;
            let mut neg_deriv = 0.0f64;
            for &raw in &self.last_probs[..tested] {
                let p = f64::from(raw).clamp(1e-4, 1.0);
                let q = p.powf(self.gamma).min(0.985);
                pred_sum += q;
                if q < 0.985 {
                    neg_deriv += q * (-p.ln());
                }
            }
            if neg_deriv > 1e-3 {
                let step = (0.12 * (pred_sum - accepted as f64) / neg_deriv.max(0.20)).clamp(-0.25, 0.25);
                self.gamma = (self.gamma + step).clamp(0.45, 4.0);
            }
        }
        if draft_seconds > 0.0 && total_ms.is_finite() && total_ms > 0.5 && total_ms < 500.0 {
            const DECAY: f64 = 0.85;
            self.dflash_ms_sum = self.dflash_ms_sum * DECAY + total_ms;
            self.dflash_tok_sum = self.dflash_tok_sum * DECAY + (1 + accepted) as f64;
            self.dflash_mpt_samples = self.dflash_mpt_samples.saturating_add(1);

            let saved = (1 + accepted) as f64 * baseline_ms - total_ms;
            self.drafted_rounds = self.drafted_rounds.saturating_add(1);
            let alpha = if self.drafted_rounds <= 4 { 1.0 / self.drafted_rounds as f64 } else { 0.25 };
            self.net_saved_ema += alpha * (saved - self.net_saved_ema);
            let pause_threshold = if self.draft_counts > 0 {
                -(0.5 * self.draft_ema_ms).clamp(0.35, 1.2)
            } else {
                -0.5
            };
            if saved >= 0.0 {
                if self.net_saved_ema > 0.0 {
                    self.unprofitable_streak = 0;
                    self.pause_len = Self::INITIAL_PAUSE;
                } else {
                    self.unprofitable_streak = self.unprofitable_streak.saturating_sub(1);
                }
            } else if self.drafted_rounds >= 4 && self.net_saved_ema < pause_threshold {
                self.unprofitable_streak = self.unprofitable_streak.saturating_add(1);
                if self.unprofitable_streak >= 4 {
                    self.pause_left = self.pause_len;
                    self.pause_len = (self.pause_len * 2).min(Self::MAX_PAUSE);
                    self.unprofitable_streak = 0;
                }
            }
        }
        self.last_len = 0;
    }
}

/// Lossless sequential pre-draw draft stopper backed by the convexified latency curve.
/// Decisions at position `k` depend strictly on pre-draw quantities and never retroactively
/// discard already-committed drafts `0..k`.
#[derive(Debug, Clone)]
pub struct StepStopper {
    curve: [f64; BLOCK_SIZE],
    draft_sunk: f64,
    gamma: f64,
    k: usize,
    chain: f64,
    expected_acc: f64,
    force_first: bool,
    force_all: bool,
}

impl StepStopper {
    /// Deterministically advance internal `(k, chain, expected_acc)` using `pre_draw_prob`
    /// without checking marginal latency (used for `k == 0` when DFlash2 cost is already sunk
    /// and on periodic full-width probe passes).
    #[inline]
    pub fn force_advance(&mut self, pre_draw_prob: f32) -> bool {
        if self.k >= MAX_DRAFTS {
            return false;
        }
        let p = f64::from(pre_draw_prob).clamp(0.0, 1.0);
        let q = if p > 0.0 { p.powf(self.gamma).clamp(0.0, 0.985) } else { 0.0 };
        self.chain *= q;
        self.expected_acc += self.chain;
        self.k += 1;
        true
    }

    /// Returns `true` iff proposing draft at position `self.k` improves expected `ms/token`
    /// under the convexified latency curve (or is deterministically forced pre-draw), advancing
    /// internal state when accepted.
    pub fn should_continue(&mut self, pre_draw_prob: f32) -> bool {
        if self.k >= MAX_DRAFTS {
            return false;
        }
        if self.force_all || (self.k == 0 && self.force_first && pre_draw_prob >= 0.12) {
            return self.force_advance(pre_draw_prob);
        }
        let cur_mpt = (self.curve[self.k] + self.draft_sunk) / (1.0 + self.expected_acc);
        let p = f64::from(pre_draw_prob).clamp(0.0, 1.0);
        let q = if p > 0.0 { p.powf(self.gamma).clamp(0.0, 0.985) } else { 0.0 };
        let next_chain = self.chain * q;
        let next_acc = self.expected_acc + next_chain;
        let next_mpt = (self.curve[self.k + 1] + self.draft_sunk) / (1.0 + next_acc);
        if next_mpt < cur_mpt {
            self.k += 1;
            self.chain = next_chain;
            self.expected_acc = next_acc;
            true
        } else {
            false
        }
    }
}

/// Unbiased online whole-batch E2 DFlash2 width policy (`T_E2(V) = a_E2 + b_E2 * V`).
///
/// Regresses whole-batch pure verify duration directly against total batch rows `V in [2..=64]`
/// so fixed batch overhead `(a_E2 + T_draft_E2) / A` is amortized across the `A` participating
/// seats while marginal row slope `b_E2` is never diluted by `1 / A`.
#[derive(Debug, Clone)]
pub struct E2DFlash2Policy {
    sw: f64,
    sx: f64,
    sy: f64,
    sxx: f64,
    sxy: f64,
    samples: u32,
    outlier_streak: u32,
    /// Per-fixed-grid-bucket (`B_pad in {8, 16, 24, 32, 48, 64}`) cold HIP/CUDA graph-capture warmup bitmap.
    warmed_mask: u8,
    /// Per-`num_slots` (`1..=8`) cold batched-DFlash2 warmup bitmap.
    draft_warmed_mask: u8,
    draft_ema_ms: f64,
    draft_samples: u32,
    gamma: f64,
    seat_ms_sum: f64,
    seat_tok_sum: f64,
    seat_mpt_samples: u32,
    batches: u32,
}

impl Default for E2DFlash2Policy {
    fn default() -> Self {
        Self::new()
    }
}

impl E2DFlash2Policy {
    const PROBE_PERIOD: u32 = 32;

    pub fn new() -> Self {
        Self {
            sw: 0.0,
            sx: 0.0,
            sy: 0.0,
            sxx: 0.0,
            sxy: 0.0,
            samples: 0,
            outlier_streak: 0,
            warmed_mask: 0,
            draft_warmed_mask: 0,
            draft_ema_ms: 2.2,
            draft_samples: 0,
            gamma: 1.0,
            seat_ms_sum: 0.0,
            seat_tok_sum: 0.0,
            seat_mpt_samples: 0,
            batches: 0,
        }
    }

    #[inline]
    pub fn gamma(&self) -> f64 {
        self.gamma
    }

    /// Learned per-seat `ms / token` (`E[seat_ms] / E[seat_tok]`) on E2 DFlash2 batches (for medium-match copy comparison).
    #[inline]
    pub fn dflash_ms_per_tok_per_seat(&self) -> Option<f64> {
        (self.seat_mpt_samples >= 2 && self.seat_tok_sum > 0.0).then_some(self.seat_ms_sum / self.seat_tok_sum)
    }

    /// Fitted `(a_E2, b_E2)` in ms for whole-batch verify latency `T_E2(V) = a_E2 + b_E2 * V`.
    pub fn fitted_line(&self) -> (f64, f64) {
        if self.samples >= 3 {
            let denom = self.sw * self.sxx - self.sx * self.sx;
            if denom > 1e-6 {
                let b = ((self.sw * self.sxy - self.sx * self.sy) / denom).clamp(0.10, 4.0);
                let a = ((self.sy - b * self.sx) / self.sw).clamp(3.0, 60.0);
                return (a, b);
            }
        }
        // Conservative initial RDNA4 E2 prior: ~10.5 ms fixed + ~0.22 ms/row.
        (10.5, 0.22)
    }

    /// Construct a lossless pre-draw `StepStopper` for one of `active_seats` (`A >= 1`) seats:
    /// `mpt(k) = ((a_E2 + T_draft_E2) / A + b_E2 * (1 + k)) / (1 + E[acc_k])`.
    pub fn step_stopper(&self, active_seats: usize) -> StepStopper {
        let a_seats = active_seats.max(1) as f64;
        let (a_e2, b_e2) = self.fitted_line();
        let mut curve = [0.0f64; BLOCK_SIZE];
        for (k, slot) in curve.iter_mut().enumerate() {
            *slot = (a_e2 / a_seats) + b_e2 * (1 + k) as f64;
        }
        StepStopper {
            curve,
            draft_sunk: self.draft_ema_ms / a_seats,
            gamma: self.gamma,
            k: 0,
            chain: 1.0,
            expected_acc: 0.0,
            force_first: true,
            force_all: self.batches > 0 && self.batches % Self::PROBE_PERIOD == 0,
        }
    }

    /// Record a completed E2 batch verify pass and per-seat DFlash2 acceptance observations.
    #[allow(clippy::too_many_arguments)]
    pub fn record_batch(
        &mut self,
        total_rows: usize,
        num_slots: usize,
        dflash_slots_executed: usize,
        batch_seconds: f64,
        dflash_seconds: f64,
        ple_wait_seconds: f64,
        seat_observations: &[(&[f32], usize)],
        dflash_tokens_emitted: usize,
    ) {
        let ple_s = if ple_wait_seconds.is_finite() && ple_wait_seconds > 0.0 {
            ple_wait_seconds
        } else {
            0.0
        };
        let pure_batch_s = (batch_seconds - ple_s).max(0.0);
        let dflash_s = dflash_seconds.clamp(0.0, pure_batch_s);
        let verify_ms = (pure_batch_s - dflash_s).max(0.0) * 1e3;
        let draft_ms = dflash_s * 1e3;

        let bucket_idx = match total_rows {
            0..=8 => 0u8,
            9..=16 => 1,
            17..=24 => 2,
            25..=32 => 3,
            33..=48 => 4,
            _ => 5,
        };
        let row_bit = 1u8 << bucket_idx;
        let shape_warmed = (self.warmed_mask & row_bit) != 0;
        self.warmed_mask |= row_bit;

        if dflash_slots_executed > 0 && draft_ms.is_finite() && draft_ms > 0.05 && draft_ms < 100.0 {
            let draft_bit = 1u8 << (dflash_slots_executed.clamp(1, 8) - 1);
            let draft_shape_warmed = (self.draft_warmed_mask & draft_bit) != 0;
            self.draft_warmed_mask |= draft_bit;
            if draft_shape_warmed {
                if self.draft_samples == 0 {
                    self.draft_ema_ms = draft_ms.min(15.0);
                } else {
                    let alpha = if draft_ms < self.draft_ema_ms { 0.30 } else { 0.15 };
                    self.draft_ema_ms += alpha * (draft_ms.min(1.5 * self.draft_ema_ms) - self.draft_ema_ms);
                }
                self.draft_samples = self.draft_samples.saturating_add(1);
            }
        }
        if shape_warmed && total_rows >= 2 && verify_ms.is_finite() && verify_ms > 1.0 && verify_ms < 500.0 {
            let x = total_rows as f64;
            let (a_cur, b_cur) = self.fitted_line();
            let pred = (a_cur + b_cur * x).max(8.0);
            // Exclude transient OS/driver stall outliers (> 1.60x predicted) for up to 2 consecutive batches;
            // if 3+ consecutive slow batches occur (e.g., sustained long-context shift), fold in clamped at 1.45x.
            let sample_y = if self.samples >= 3 {
                if verify_ms > 1.60 * pred {
                    self.outlier_streak = self.outlier_streak.saturating_add(1);
                    if self.outlier_streak >= 3 {
                        self.outlier_streak = 0;
                        Some(verify_ms.min(1.45 * pred))
                    } else {
                        None
                    }
                } else {
                    self.outlier_streak = 0;
                    Some(verify_ms.min(1.20 * pred))
                }
            } else if verify_ms <= 60.0 {
                Some(verify_ms)
            } else {
                None
            };
            if let Some(y) = sample_y {
                let decay = 0.94;
                self.sw = self.sw * decay + 1.0;
                self.sx = self.sx * decay + x;
                self.sy = self.sy * decay + y;
                self.sxx = self.sxx * decay + x * x;
                self.sxy = self.sxy * decay + x * y;
                self.samples = self.samples.saturating_add(1);
            }
        }
        // Per-DFlash2-seat ms/token (works cleanly on both pure-DFlash2 and mixed copy/Plain batches):
        // seat verify share (`verify_ms / num_slots`) + seat draft share (`draft_ms / dflash_slots_executed`)
        // divided by mean tokens emitted per DFlash2 seat (`dflash_tokens_emitted / dflash_slots_executed`).
        if shape_warmed
            && num_slots > 0
            && dflash_slots_executed > 0
            && dflash_tokens_emitted > 0
            && verify_ms > 0.0
        {
            let dflash_seat_ms =
                (verify_ms / num_slots as f64) + (draft_ms / dflash_slots_executed as f64);
            let avg_dflash_toks = (dflash_tokens_emitted as f64 / dflash_slots_executed as f64).max(1.0);
            const DECAY: f64 = 0.85;
            self.seat_ms_sum = self.seat_ms_sum * DECAY + dflash_seat_ms;
            self.seat_tok_sum = self.seat_tok_sum * DECAY + avg_dflash_toks;
            self.seat_mpt_samples = self.seat_mpt_samples.saturating_add(1);
        }

        let mut pred_sum = 0.0f64;
        let mut neg_deriv = 0.0f64;
        let mut acc_sum = 0.0f64;
        for &(probs, accepted) in seat_observations {
            if probs.is_empty() {
                continue;
            }
            let tested = (accepted + 1).min(probs.len());
            acc_sum += accepted as f64;
            for &raw in &probs[..tested] {
                let p = f64::from(raw).clamp(1e-4, 1.0);
                let q = p.powf(self.gamma).min(0.985);
                pred_sum += q;
                if q < 0.985 {
                    neg_deriv += q * (-p.ln());
                }
            }
        }
        if neg_deriv > 1e-3 {
            let floor_denom = (0.20 * seat_observations.len().max(1) as f64).max(0.20);
            let step = (0.12 * (pred_sum - acc_sum) / neg_deriv.max(floor_denom)).clamp(-0.20, 0.20);
            self.gamma = (self.gamma + step).clamp(0.45, 4.0);
        }
        if !seat_observations.is_empty() {
            self.batches = self.batches.saturating_add(1);
        }
    }
}

/// Host-side rank-256 bilinear candidate selector over the predecessor/successor
/// codebooks (`[VOCABULARY, SELECTOR_RANK]`, BF16 or quantized e.g. Q8_0).
pub struct CandidateSelector<'a> {
    predecessor: &'a [u8],
    pred_kind: u32,
    pred_row_bytes: usize,
    successor: &'a [u8],
    succ_kind: u32,
    succ_row_bytes: usize,
    vocab: usize,
    rank: usize,
}

impl<'a> CandidateSelector<'a> {
    pub fn new(predecessor: &'a [u8], successor: &'a [u8]) -> Result<Self, String> {
        Self::with_dims(predecessor, successor, VOCABULARY, SELECTOR_RANK)
    }

    pub fn with_dims(predecessor: &'a [u8], successor: &'a [u8], vocab: usize, rank: usize) -> Result<Self, String> {
        Self::with_kinds(predecessor, 30, successor, 30, vocab, rank)
    }

    pub fn with_kinds(
        predecessor: &'a [u8],
        pred_kind: u32,
        successor: &'a [u8],
        succ_kind: u32,
        vocab: usize,
        rank: usize,
    ) -> Result<Self, String> {
        let pred_row_bytes = crate::formats::matrix_bytes(pred_kind, 1, rank)
            .ok_or_else(|| format!("unsupported DFlash2 predecessor codebook format {pred_kind} for rank {rank}"))?;
        let succ_row_bytes = crate::formats::matrix_bytes(succ_kind, 1, rank)
            .ok_or_else(|| format!("unsupported DFlash2 successor codebook format {succ_kind} for rank {rank}"))?;
        let exp_pred = vocab.checked_mul(pred_row_bytes)
            .ok_or_else(|| "DFlash2 predecessor codebook dimensions overflow".to_string())?;
        let exp_succ = vocab.checked_mul(succ_row_bytes)
            .ok_or_else(|| "DFlash2 successor codebook dimensions overflow".to_string())?;
        if predecessor.len() != exp_pred || successor.len() != exp_succ {
            return Err(format!(
                "DFlash2 codebook size mismatch: predecessor={} (expected {exp_pred}, kind {pred_kind}) successor={} (expected {exp_succ}, kind {succ_kind})",
                predecessor.len(), successor.len()
            ));
        }
        Ok(Self {
            predecessor,
            pred_kind,
            pred_row_bytes,
            successor,
            succ_kind,
            succ_row_bytes,
            vocab,
            rank,
        })
    }

    #[inline]
    fn decode_row(bytes: &[u8], kind: u32, row_bytes: usize, row: usize, out: &mut [f32]) {
        if kind == 30 {
            let start = row * out.len() * 2;
            let src = &bytes[start..start + out.len() * 2];
            for (dst, chunk) in out.iter_mut().zip(src.chunks_exact(2)) {
                let bits = u16::from_le_bytes([chunk[0], chunk[1]]);
                *dst = f32::from_bits(u32::from(bits) << 16);
            }
        } else {
            let start = row * row_bytes;
            let _ = crate::formats::decode_slice(kind, &bytes[start..start + row_bytes], out);
        }
    }

    #[inline]
    fn dot_bf16_row(weighted: &[f32], bytes: &[u8], row: usize) -> f32 {
        let rank = weighted.len();
        let start = row * rank * 2;
        let src = &bytes[start..start + rank * 2];
        let mut acc0 = 0.0f32;
        let mut acc1 = 0.0f32;
        let mut acc2 = 0.0f32;
        let mut acc3 = 0.0f32;
        let w_chunks = weighted.chunks_exact(4);
        let b_chunks = src.chunks_exact(8);
        let w_rem = w_chunks.remainder();
        let b_rem = b_chunks.remainder();
        for (w, b) in w_chunks.zip(b_chunks) {
            let s0 = f32::from_bits(u32::from(u16::from_le_bytes([b[0], b[1]])) << 16);
            let s1 = f32::from_bits(u32::from(u16::from_le_bytes([b[2], b[3]])) << 16);
            let s2 = f32::from_bits(u32::from(u16::from_le_bytes([b[4], b[5]])) << 16);
            let s3 = f32::from_bits(u32::from(u16::from_le_bytes([b[6], b[7]])) << 16);
            // Avoid `f32::mul_add` without `+fma`: standard x86-64 builds lower it to libm `fmaf` calls.
            acc0 += w[0] * s0;
            acc1 += w[1] * s1;
            acc2 += w[2] * s2;
            acc3 += w[3] * s3;
        }
        let mut acc = (acc0 + acc1) + (acc2 + acc3);
        for (&w, b) in w_rem.iter().zip(b_rem.chunks_exact(2)) {
            let s = f32::from_bits(u32::from(u16::from_le_bytes([b[0], b[1]])) << 16);
            acc += w * s;
        }
        acc
    }

    #[inline]
    fn dot_f32_slice(a: &[f32], b: &[f32]) -> f32 {
        let mut acc0 = 0.0f32;
        let mut acc1 = 0.0f32;
        let mut acc2 = 0.0f32;
        let mut acc3 = 0.0f32;
        let ac = a.chunks_exact(4);
        let bc = b.chunks_exact(4);
        let ar = ac.remainder();
        let br = bc.remainder();
        for (x, y) in ac.zip(bc) {
            acc0 += x[0] * y[0];
            acc1 += x[1] * y[1];
            acc2 += x[2] * y[2];
            acc3 += x[3] * y[3];
        }
        let mut acc = (acc0 + acc1) + (acc2 + acc3);
        for (&x, &y) in ar.iter().zip(br) {
            acc += x * y;
        }
        acc
    }

    /// Score `candidates` `(unary_logit, token_id)` for one block position given the
    /// previously chosen `pred_token` and the position's projected hidden vector
    /// `h_proj` (`len == rank`). Returns `(score, token_id)` sorted descending by score
    /// (ties broken by lower token id, matching `sampling`).
    pub fn score_candidates(&self, pred_token: u32, h_proj: &[f32], candidates: &[(f32, u32)]) -> Vec<(f32, u32)> {
        debug_assert_eq!(h_proj.len(), self.rank);
        let pred_row = (pred_token as usize).min(self.vocab.saturating_sub(1));
        let mut stack_weighted = [0.0f32; SELECTOR_RANK];
        let mut heap_weighted;
        let weighted: &mut [f32] = if self.rank <= SELECTOR_RANK {
            &mut stack_weighted[..self.rank]
        } else {
            heap_weighted = vec![0.0f32; self.rank];
            &mut heap_weighted
        };
        Self::decode_row(self.predecessor, self.pred_kind, self.pred_row_bytes, pred_row, weighted);
        for (w, &h) in weighted.iter_mut().zip(h_proj) {
            *w *= h;
        }
        let mut stack_succ = [0.0f32; SELECTOR_RANK];
        let mut heap_succ;
        let succ_buf: &mut [f32] = if self.succ_kind == 30 {
            &mut []
        } else if self.rank <= SELECTOR_RANK {
            &mut stack_succ[..self.rank]
        } else {
            heap_succ = vec![0.0f32; self.rank];
            &mut heap_succ
        };
        let mut scored = Vec::with_capacity(candidates.len());
        for &(unary, token) in candidates {
            let dot = if (token as usize) < self.vocab {
                if self.succ_kind == 30 {
                    Self::dot_bf16_row(weighted, self.successor, token as usize)
                } else {
                    Self::decode_row(self.successor, self.succ_kind, self.succ_row_bytes, token as usize, succ_buf);
                    Self::dot_f32_slice(weighted, succ_buf)
                }
            } else {
                0.0
            };
            scored.push((unary + dot, token));
        }
        scored.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        scored
    }

    /// Greedy path selection matching `CandidateSelector.select(..., temperature=0)`.
    pub fn select_greedy(&self, anchor: u32, h_proj: &[f32], top_k: &[Vec<(f32, u32)>]) -> Result<Vec<u32>, String> {
        if h_proj.len() != top_k.len() * self.rank {
            return Err("DFlash2 CandidateSelector hidden_projection length mismatch".into());
        }
        let mut pred = anchor;
        let mut path = Vec::with_capacity(top_k.len());
        for (pos, candidates) in top_k.iter().enumerate() {
            if candidates.is_empty() {
                return Err("DFlash2 CandidateSelector received empty candidates".into());
            }
            let scored = self.score_candidates(pred, &h_proj[pos * self.rank..(pos + 1) * self.rank], candidates);
            pred = scored[0].1;
            path.push(pred);
        }
        Ok(path)
    }

    /// Sampling path selection using Straydog's `sampling::draw_top`, returning `(drafts, proposed)`
    /// ready for lossless rejection sampling via `sampling::accept_top_drawn`.
    pub fn select_sampling(
        &self,
        anchor: u32,
        h_proj: &[f32],
        top_k: &[Vec<(f32, u32)>],
        sampling: &Sampling,
        rng: &mut Rng,
    ) -> Result<(Vec<u32>, Vec<Vec<(f32, u32)>>), String> {
        if h_proj.len() != top_k.len() * self.rank {
            return Err("DFlash2 CandidateSelector hidden_projection length mismatch".into());
        }
        let mut pred = anchor;
        let mut path = Vec::with_capacity(top_k.len());
        let mut proposed = Vec::with_capacity(top_k.len());
        for (pos, candidates) in top_k.iter().enumerate() {
            if candidates.is_empty() {
                return Err("DFlash2 CandidateSelector received empty candidates".into());
            }
            let scored = self.score_candidates(pred, &h_proj[pos * self.rank..(pos + 1) * self.rank], candidates);
            let (chosen, _) = sampling::draw_top(&scored, sampling, rng);
            pred = chosen;
            path.push(chosen);
            proposed.push(scored);
        }
        Ok((path, proposed))
    }

    /// Keyed/penalized point-draft selection using `sampling::guess_keyed`.
    pub fn select_keyed(
        &self,
        anchor: u32,
        h_proj: &[f32],
        top_k: &[Vec<(f32, u32)>],
        sampling: &Sampling,
        generated: &Generated,
        seed: u64,
        position: u64,
    ) -> Result<Vec<u32>, String> {
        if h_proj.len() != top_k.len() * self.rank {
            return Err("DFlash2 CandidateSelector hidden_projection length mismatch".into());
        }
        let mut pred = anchor;
        let mut path = Vec::with_capacity(top_k.len());
        let mut seen = generated.clone();
        for (pos, candidates) in top_k.iter().enumerate() {
            if candidates.is_empty() {
                return Err("DFlash2 CandidateSelector received empty candidates".into());
            }
            let scored = self.score_candidates(pred, &h_proj[pos * self.rank..(pos + 1) * self.rank], candidates);
            let mut rng = Rng::keyed(seed, position + pos as u64);
            let (chosen, _) = sampling::guess_keyed(&scored, sampling, &seen, &mut rng)
                .ok_or_else(|| "DFlash2 CandidateSelector failed keyed guess".to_string())?;
            seen.insert(chosen);
            pred = chosen;
            path.push(chosen);
        }
        Ok(path)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn f32_to_bf16_bytes(values: &[f32]) -> Vec<u8> {
        values
            .iter()
            .flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes())
            .collect()
    }

    #[test]
    fn tensor_spec_count_and_uniqueness() {
        for drafter in DRAFTERS {
            let specs = tensor_specs(drafter);
            assert_eq!(specs.len(), TENSOR_COUNT);
            assert_eq!(specs.len(), 81);
            let unique_gguf: std::collections::HashSet<&str> = specs.iter().map(|s| s.gguf_name.as_str()).collect();
            let unique_src: std::collections::HashSet<&str> = specs.iter().map(|s| s.source_name.as_str()).collect();
            assert_eq!(unique_gguf.len(), 81);
            assert_eq!(unique_src.len(), 81);
        }
    }

    /// Qwen4's drafter (`RadixArk/Qwen4-35B-A3B-Dflash2`): its tensors at the shapes its safetensors header gives (in source
    /// order, the outer dimension first), and the drafters found by model, architecture and file name.
    #[test]
    fn qwen4_drafter_shapes_and_lookups() {
        let specs = tensor_specs(&QWEN4);
        let shape = |name: &str| -> Vec<u64> {
            specs.iter().find(|s| s.source_name == name).unwrap().gguf_dims.iter().rev().copied().collect()
        };
        assert_eq!(shape("fc.weight"), vec![2048, 10240]);
        assert_eq!(shape("candidate_selector.hidden_projection.weight"), vec![256, 2048]);
        assert_eq!(shape("layers.0.attention_conv.kernel_projection.weight"), vec![512, 2048]);
        assert_eq!(shape("layers.0.attention_conv.base_kernel"), vec![2, 2, 2048]);
        assert_eq!(shape("layers.0.self_attn.q_proj.weight"), vec![2048, 2048]);
        assert_eq!(shape("layers.0.self_attn.k_proj.weight"), vec![256, 2048]);
        assert_eq!(shape("layers.0.self_attn.o_proj.weight"), vec![2048, 2048]);
        assert_eq!(shape("layers.4.mlp.gate_proj.weight"), vec![6144, 2048]);
        assert_eq!(shape("layers.4.mlp.down_proj.weight"), vec![2048, 6144]);
        assert_eq!(for_model(crate::bundle::QWEN4), Some(&QWEN4));
        assert_eq!(for_model(crate::bundle::MODEL), Some(&QWEN38));
        assert_eq!(by_architecture("qwen4_dflash2"), Some(&QWEN4));
        assert_eq!(by_file_name(QWEN38.file_name), Some(&QWEN38));
        assert!(QWEN4.causal && !QWEN38.causal);
    }

    #[test]
    fn real_converted_gguf_header_validates_when_present() {
        let path = std::path::Path::new(r"C:\Development\gguf-models\Qwen3.8-Flash-Next\dflash2")
            .join(FILE_NAME);
        if !path.is_file() {
            return;
        }
        let mut file = std::fs::File::open(&path).unwrap();
        let header = straydog_gguf::inspect(&mut file).unwrap();
        validate_header(&header).unwrap();
    }

    #[test]
    fn candidate_selector_matches_bilinear_reference() {
        // 4 tokens, rank 2:
        // pred_codebook = [[1, 2], [3, -1], [0.5, 0.5], [-2, 1]]
        // succ_codebook = [[2, -1], [1, 3], [-1, 2], [0.5, 0.5]]
        let pred = f32_to_bf16_bytes(&[1.0, 2.0, 3.0, -1.0, 0.5, 0.5, -2.0, 1.0]);
        let succ = f32_to_bf16_bytes(&[2.0, -1.0, 1.0, 3.0, -1.0, 2.0, 0.5, 0.5]);
        let selector = CandidateSelector::with_dims(&pred, &succ, 4, 2).unwrap();

        // Position 0: anchor=0 -> pred=[1, 2], h_proj=[2, 0.5] -> weighted=[2, 1]
        //   cand 0 (unary 0.0): dot = 2*2 + 1*(-1) = 3.0 -> 3.0
        //   cand 1 (unary 0.0): dot = 2*1 + 1*3    = 5.0 -> 5.0  <-- winner = 1
        //   cand 2 (unary 4.5): dot = 2*(-1) + 1*2 = 0.0 -> 4.5
        // Position 1: pred=1 -> pred=[3, -1], h_proj=[-1, 2] -> weighted=[-3, -2]
        //   cand 0 (unary 1.0): dot = -3*2 + -2*(-1) = -4.0 -> -3.0
        //   cand 2 (unary 0.0): dot = -3*(-1) + -2*2 = -1.0 -> -1.0 <-- winner = 2
        //   cand 3 (unary 1.0): dot = -3*0.5 + -2*0.5 = -2.5 -> -1.5
        let h_proj = vec![2.0, 0.5, -1.0, 2.0];
        let top_k = vec![
            vec![(4.5, 2), (0.0, 0), (0.0, 1)],
            vec![(1.0, 0), (1.0, 3), (0.0, 2)],
        ];
        let path = selector.select_greedy(0, &h_proj, &top_k).unwrap();
        assert_eq!(path, vec![1, 2]);

        // Also check sampling path produces valid candidates and sorted proposed scores.
        let sampling = Sampling { temperature: 0.7, top_p: 0.9, top_k: 16, min_p: 0.0, presence_penalty: 0.0 };
        let mut rng = Rng::new(42);
        let (sampled, proposed) = selector.select_sampling(0, &h_proj, &top_k, &sampling, &mut rng).unwrap();
        assert_eq!(sampled.len(), 2);
        assert_eq!(proposed.len(), 2);
        for (pos, row) in proposed.iter().enumerate() {
            assert_eq!(row.len(), top_k[pos].len());
            assert!(row.windows(2).all(|w| w[0].0 >= w[1].0));
            assert!(row.iter().any(|&(_, t)| t == sampled[pos]));
        }
    }

    #[test]
    fn expectation_policy_picks_width_by_marginal_cost_and_confidence() {
        let mut policy = Policy::new();
        // First pass of width 5 has a huge cold graph-capture spike (45 ms): must be ignored!
        policy.record(5, 3, 45.0 / 1e3);
        // Feed steady-state R9700-like pass durations (ms): ~12 + 2.2 * k (warm + 2 steady samples).
        for _ in 0..3 {
            for (k, ms) in [(0, 12.0), (1, 14.0), (3, 18.2), (5, 23.0), (7, 27.8)] {
                policy.record(k, k.min(3), ms / 1e3);
            }
        }
        // Latency curve must remain strictly monotone despite the cold graph-capture spike.
        for k in 1..BLOCK_SIZE {
            assert!(policy.predict_ms(k) > policy.predict_ms(k - 1), "non-monotone at k={k}");
        }
        // Very low first-token confidence -> skip drafting (0 drafts).
        assert_eq!(policy.choose_drafts(&[0.10, 0.90, 0.90, 0.90, 0.90, 0.90, 0.90]), 0);
        // Moderate first-token confidence (0.45) -> still drafts 1 token (beats fixed 0.55 cutoff!).
        assert_eq!(policy.choose_drafts(&[0.45, 0.15, 0.15, 0.15, 0.15, 0.15, 0.15]), 1);
        // High confidence across all 7 positions (code/boilerplate) -> drafts all 7 tokens.
        assert_eq!(policy.choose_drafts(&[0.98, 0.97, 0.96, 0.96, 0.95, 0.95, 0.95]), 7);
    }

    #[test]
    fn policy_excludes_discarded_draft_time_from_t0_and_pauses_when_unprofitable() {
        let mut policy = Policy::new();
        // Warm T(0) = 10 ms, T(2) = 16 ms.
        for _ in 0..4 {
            policy.record_pass(0, 0, 10.0 / 1e3, 0.0);
            policy.record_pass(2, 1, 16.0 / 1e3, 3.0 / 1e3);
        }
        let t0_before = policy.predict_ms(0);
        assert!((t0_before - 10.0).abs() < 0.5, "t0_before={t0_before}");
        // Repeated discarded drafts (drafts=0, total=15ms including 5ms draft -> target 1-row=10ms)
        // must NOT inflate T(0) above 10ms, and must trigger a pause!
        let mut paused = false;
        for _ in 0..10 {
            if !policy.should_draft() {
                paused = true;
                break;
            }
            policy.record_pass(0, 0, 15.0 / 1e3, 5.0 / 1e3);
        }
        assert!((policy.predict_ms(0) - 10.0).abs() < 0.5, "T(0) polluted: {}", policy.predict_ms(0));
        assert!(paused, "unprofitable drafting must enter pause");
        // Drain remaining pause steps until probe fires (1 already consumed by the break above).
        let mut skipped = 1;
        while !policy.should_draft() {
            skipped += 1;
            assert!(skipped <= Policy::MAX_PAUSE + 1);
        }
        assert_eq!(skipped, Policy::INITIAL_PAUSE);
        // Profitable probe (2 accepted tokens in 15ms vs 30ms without drafting) resumes immediately.
        policy.record_pass(2, 2, 15.0 / 1e3, 3.0 / 1e3);
        assert!(policy.should_draft());
    }

    #[test]
    fn policy_tracks_pure_verify_slope_and_sunk_draft_cost() {
        let mut policy = Policy::new();
        // R9700 Qwen4-like timings: pure verify = 6.6 + 0.8 * k ms, fixed draft cost = 1.2 ms.
        for _ in 0..4 {
            policy.record_pass(0, 0, 6.6 / 1e3, 0.0);
            policy.record_pass(1, 1, (7.4 + 1.2) / 1e3, 1.2 / 1e3);
            policy.record_pass(3, 2, (9.0 + 1.2) / 1e3, 1.2 / 1e3);
            policy.record_pass(7, 4, (12.2 + 1.2) / 1e3, 1.2 / 1e3);
        }
        // Pure verify curve must NOT include the 1.2 ms draft cost at k >= 1.
        assert!((policy.predict_ms(0) - 6.6).abs() < 0.3, "T(0)={}", policy.predict_ms(0));
        assert!((policy.predict_ms(1) - 7.4).abs() < 0.3, "T(1)={}", policy.predict_ms(1));
        assert!((policy.predict_ms(7) - 12.2).abs() < 0.4, "T(7)={}", policy.predict_ms(7));
        // Marginal 1-draft with p=0.40 (q = 0.40^1.6 = 0.231):
        //   sunk cost: (1.2 + 7.4) / 1.231 = 6.99 ms/tok < (1.2 + 6.6) / 1.0 = 7.80 ms/tok -> MUST keep 1 draft!
        //   (old buggy policy compared 8.6 / 1.231 = 6.99 vs 6.60 -> discarded the already-computed draft!)
        assert_eq!(policy.choose_drafts(&[0.40, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05]), 1);
    }

    #[test]
    fn policy_ignores_cold_first_draft_spike_and_pauses_at_sub_millisecond_draft_cost() {
        // 1) A 45 ms cold first draft pass (graph capture) must NOT pollute `draft_ema_ms`.
        let mut policy = Policy::new();
        policy.record_pass(1, 1, (7.4 + 45.0) / 1e3, 45.0 / 1e3);
        assert_eq!(policy.draft_counts, 0, "first cold draft pass must be skipped");
        for _ in 0..4 {
            policy.record_pass(0, 0, 6.6 / 1e3, 0.0);
            policy.record_pass(1, 1, (7.4 + 0.9) / 1e3, 0.9 / 1e3);
        }
        assert!((policy.draft_ema_ms - 0.9).abs() < 0.05, "draft_ema_ms polluted: {}", policy.draft_ema_ms);

        // 2) Even when `draft_ms = 0.9 ms` (< 1.2 ms), 100% discarded drafts must still trigger pause!
        let mut paused = false;
        for _ in 0..16 {
            if !policy.should_draft() {
                paused = true;
                break;
            }
            policy.record_pass(0, 0, (6.6 + 0.9) / 1e3, 0.9 / 1e3);
        }
        assert!(paused, "sub-millisecond unprofitable drafting must still enter pause");
    }

    #[test]
    fn q8_0_codebook_selector_matches_bf16() {
        let vocab = 8usize;
        let rank = 64usize; // 2 Q8_0 blocks of 32
        let mut pred_q8 = Vec::new();
        let mut succ_q8 = Vec::new();
        let mut pred_bf16 = Vec::new();
        let mut succ_bf16 = Vec::new();
        let f16_one: [u8; 2] = 0x3C00u16.to_le_bytes(); // 1.0f16
        for v in 0..vocab {
            for b in 0..(rank / 32) {
                pred_q8.extend_from_slice(&f16_one);
                succ_q8.extend_from_slice(&f16_one);
                for j in 0..32 {
                    let pv = (((v * 7 + b * 3 + j) % 11) as i8) - 5;
                    let sv = (((v * 5 + b * 11 + j) % 9) as i8) - 4;
                    pred_q8.push(pv as u8);
                    succ_q8.push(sv as u8);
                    let pbits = ((pv as f32).to_bits() >> 16) as u16;
                    let sbits = ((sv as f32).to_bits() >> 16) as u16;
                    pred_bf16.extend_from_slice(&pbits.to_le_bytes());
                    succ_bf16.extend_from_slice(&sbits.to_le_bytes());
                }
            }
        }
        let h_proj: Vec<f32> = (0..rank).map(|i| ((i % 7) as f32 - 3.0) * 0.25).collect();
        let cands: Vec<(f32, u32)> = (0..vocab).map(|v| (v as f32 * 0.5, v as u32)).collect();
        let sel_bf16 = CandidateSelector::with_dims(&pred_bf16, &succ_bf16, vocab, rank).unwrap();
        let sel_q8 = CandidateSelector::with_kinds(&pred_q8, 8, &succ_q8, 8, vocab, rank).unwrap();
        for pred in 0..vocab as u32 {
            assert_eq!(sel_q8.score_candidates(pred, &h_proj, &cands), sel_bf16.score_candidates(pred, &h_proj, &cands));
        }
    }

    #[test]
    fn candidate_selector_rank256_unrolled_matches_f64_reference() {
        let vocab = 24usize;
        let rank = SELECTOR_RANK;
        let mut pred_vals = Vec::with_capacity(vocab * rank);
        let mut succ_vals = Vec::with_capacity(vocab * rank);
        for i in 0..(vocab * rank) {
            pred_vals.push((((i * 37 + 13) % 101) as f32 - 50.0) * 0.031);
            succ_vals.push((((i * 53 + 7) % 97) as f32 - 48.0) * 0.029);
        }
        let pred_bytes = f32_to_bf16_bytes(&pred_vals);
        let succ_bytes = f32_to_bf16_bytes(&succ_vals);
        let h_proj: Vec<f32> = (0..rank).map(|r| (((r * 19 + 5) % 89) as f32 - 44.0) * 0.025).collect();
        let cands: Vec<(f32, u32)> = (0..16).map(|k| (1.5 - k as f32 * 0.17, (k + 3) as u32)).collect();
        let selector = CandidateSelector::with_dims(&pred_bytes, &succ_bytes, vocab, rank).unwrap();
        let got = selector.score_candidates(5, &h_proj, &cands);
        let decode_bf16 = |bytes: &[u8], idx: usize| -> f64 {
            let bits = u16::from_le_bytes([bytes[idx * 2], bytes[idx * 2 + 1]]);
            f64::from(f32::from_bits(u32::from(bits) << 16))
        };
        let mut expected: Vec<(f32, u32)> = cands
            .iter()
            .map(|&(unary, tok)| {
                let mut acc = 0.0f64;
                for r in 0..rank {
                    let p = decode_bf16(&pred_bytes, 5 * rank + r);
                    let s = decode_bf16(&succ_bytes, tok as usize * rank + r);
                    acc += p * f64::from(h_proj[r]) * s;
                }
                ((f64::from(unary) + acc) as f32, tok)
            })
            .collect();
        expected.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        assert_eq!(got.len(), expected.len());
        for (g, e) in got.iter().zip(&expected) {
            assert_eq!(g.1, e.1);
            let denom = e.0.abs().max(1.0);
            assert!((g.0 - e.0).abs() / denom < 1e-5, "got={} expected={}", g.0, e.0);
        }
    }

    #[test]
    fn lower_convex_hull_enforces_non_decreasing_marginal_costs() {
        // Intentional non-convex step jump at k = 4 (e.g. HC split or EMA dip/spike).
        let mut curve = [10.0, 12.0, 13.0, 17.0, 18.0, 20.0, 21.0, 26.0];
        Policy::convexify_lower_hull(&mut curve);
        for k in 1..curve.len() - 1 {
            let d_prev = curve[k] - curve[k - 1];
            let d_next = curve[k + 1] - curve[k];
            assert!(
                d_next + 1e-9 >= d_prev,
                "marginal cost decreased at k={k}: prev={d_prev}, next={d_next}, curve={curve:?}"
            );
        }
    }

    #[test]
    fn sequential_pre_draw_stopping_is_lossless_under_non_convex_latency_curve() {
        use crate::model::Rng;
        // Small-vocabulary V = 8 exact distribution test (fixed seed, N = 100,000 draws).
        // Target distribution P(t) and draft distribution Q(t) over 8 tokens, with an intentional
        // non-convex step-jump latency curve and a token-dependent next-step confidence `next_p[tok]`.
        // Retroactive post-draw truncation biases the marginal distribution of step 0; pre-draw
        // `StepStopper` must recover the exact target distribution with TVD < 0.005.
        const V: usize = 8;
        const DRAWS: usize = 100_000;
        let target_p: [f64; V] = [0.30, 0.22, 0.16, 0.11, 0.08, 0.06, 0.04, 0.03];
        let draft_q: [f64; V] = [0.18, 0.26, 0.14, 0.15, 0.10, 0.07, 0.06, 0.04];
        // Token-dependent subsequent confidence (adversarial: low-index tokens have high next confidence).
        let next_conf: [f32; V] = [0.98, 0.96, 0.95, 0.10, 0.08, 0.05, 0.04, 0.02];

        let mut policy = Policy::new();
        // Inject a deliberately non-convex step-jump curve (huge jump at k=1, flat k=2..3).
        for _ in 0..4 {
            policy.record_pass(0, 0, 10.0 / 1e3, 0.0);
            policy.record_pass(1, 0, 16.0 / 1e3, 1.0 / 1e3);
            policy.record_pass(2, 1, 16.8 / 1e3, 1.0 / 1e3);
            policy.record_pass(3, 2, 17.6 / 1e3, 1.0 / 1e3);
        }

        let draw_cat = |probs: &[f64; V], u: f64| -> usize {
            let mut acc = 0.0;
            for (i, &p) in probs.iter().enumerate() {
                acc += p;
                if u < acc {
                    return i;
                }
            }
            V - 1
        };

        let mut rng = Rng::new(0x5EED_CAFE_1234_5678);
        let mut counts = [0u64; V];
        // Pre-draw confidence of Q at step 0 (depends only on Q, never on the drawn token).
        let q0_top = draft_q.iter().copied().fold(0.0f64, f64::max) as f32;
        for _ in 0..DRAWS {
            let mut stopper = policy.step_stopper();
            let tok = if stopper.should_continue(q0_top) {
                // Step 0 is committed BEFORE drawing x0; step 1 decision uses next_conf[x0] but
                // NEVER drops x0 retroactively.
                let x0 = draw_cat(&draft_q, rng.random());
                let _keep_step1 = stopper.should_continue(next_conf[x0]);
                // Standard exact speculative rejection sampling for step 0:
                let accept_prob = (target_p[x0] / draft_q[x0]).min(1.0);
                if rng.random() < accept_prob {
                    x0
                } else {
                    // Residual distribution: norm(max(0, P - Q))
                    let mut res = [0.0f64; V];
                    let mut s = 0.0;
                    for i in 0..V {
                        res[i] = (target_p[i] - draft_q[i]).max(0.0);
                        s += res[i];
                    }
                    for r in &mut res {
                        *r /= s;
                    }
                    draw_cat(&res, rng.random())
                }
            } else {
                draw_cat(&target_p, rng.random())
            };
            counts[tok] += 1;
        }
        let tvd: f64 = 0.5
            * (0..V)
                .map(|i| ((counts[i] as f64 / DRAWS as f64) - target_p[i]).abs())
                .sum::<f64>();
        assert!(tvd < 0.005, "lossless sequential stopping TVD too large: {tvd:.6}");
    }

    #[test]
    fn sequential_pre_draw_stopping_is_lossless_across_two_step_joint_distribution() {
        use crate::model::Rng;
        // Design §2.2 & §Phase E: Fixed-seed 250,000-sample statistical proof checking BOTH:
        //   1. Single-step 8-outcome marginal TVD < 0.004
        //   2. Two-step 8x8 = 64-outcome joint distribution TVD < 0.008
        // under `step_stopper_for_drafted_pass()` with state-dependent
        // conditional distributions P_1(. | t0), Q_1(. | t0) and adversarial pre-draw confidences.
        const V: usize = 8;
        const SAMPLES: usize = 250_000;
        let p0: [f64; V] = [0.28, 0.21, 0.16, 0.12, 0.09, 0.06, 0.05, 0.03];
        let q0: [f64; V] = [0.19, 0.25, 0.14, 0.15, 0.10, 0.07, 0.06, 0.04];

        let mut p1 = [[0.0f64; V]; V];
        let mut q1 = [[0.0f64; V]; V];
        for prev in 0..V {
            let mut sp = 0.0;
            let mut sq = 0.0;
            for j in 0..V {
                p1[prev][j] = 1.0 / (1.0 + ((j + prev * 3) % V) as f64);
                q1[prev][j] = 1.0 / (1.2 + ((j * 5 + prev) % V) as f64);
                sp += p1[prev][j];
                sq += q1[prev][j];
            }
            for j in 0..V {
                p1[prev][j] /= sp;
                q1[prev][j] /= sq;
            }
        }
        // Adversarial pre-draw confidence at step 1 (depends ONLY on committed prev token x0, never x1):
        let conf1: [f32; V] = [0.95, 0.88, 0.55, 0.35, 0.18, 0.08, 0.04, 0.01];

        let mut policy = Policy::new();
        for _ in 0..4 {
            policy.record_pass(0, 0, 7.2 / 1e3, 0.0);
            policy.record_pass(1, 1, 9.0 / 1e3, 1.5 / 1e3);
            policy.record_pass(2, 1, 9.3 / 1e3, 1.5 / 1e3);
            policy.record_pass(4, 2, 9.8 / 1e3, 1.5 / 1e3);
        }

        let draw_cat = |probs: &[f64; V], u: f64| -> usize {
            let mut acc = 0.0;
            for (i, &p) in probs.iter().enumerate() {
                acc += p;
                if u < acc {
                    return i;
                }
            }
            V - 1
        };
        let reject_or_accept = |p: &[f64; V], q: &[f64; V], x: usize, rng: &mut Rng| -> (bool, usize) {
            let acc_p = (p[x] / q[x]).min(1.0);
            if rng.random() < acc_p {
                (true, x)
            } else {
                let mut res = [0.0f64; V];
                let mut s = 0.0;
                for i in 0..V {
                    res[i] = (p[i] - q[i]).max(0.0);
                    s += res[i];
                }
                for r in &mut res {
                    *r /= s;
                }
                (false, draw_cat(&res, rng.random()))
            }
        };

        let mut rng = Rng::new(0xA11C_E55E_D025_0000);
        let mut counts_1d = [0u64; V];
        let mut counts_2d = [[0u64; V]; V];
        let c0 = q0.iter().copied().fold(0.0f64, f64::max) as f32;

        for iter in 0..SAMPLES {
            let mut stopper = policy.step_stopper_for_drafted_pass();
            // Alternate pre-draw step-0 confidence between profitable (`c0`) and unprofitable (`0.01`)
            // regimes (deterministic pre-draw state independent of drawn tokens) so both the 0-draft
            // fallback and 1..2-draft rejection branches are proven jointly lossless across all 64 outcomes!
            let pre0 = if iter % 5 == 0 { 0.01f32 } else { c0 };
            let (t0, t1) = if stopper.should_continue(pre0) {
                let x0 = draw_cat(&q0, rng.random());
                let proposed_second = stopper.should_continue(conf1[x0]);
                let x1_opt = proposed_second.then(|| draw_cat(&q1[x0], rng.random()));

                let (acc0, t0) = reject_or_accept(&p0, &q0, x0, &mut rng);
                let t1 = if acc0 {
                    if let Some(x1) = x1_opt {
                        reject_or_accept(&p1[t0], &q1[t0], x1, &mut rng).1
                    } else {
                        draw_cat(&p1[t0], rng.random())
                    }
                } else {
                    draw_cat(&p1[t0], rng.random())
                };
                (t0, t1)
            } else {
                let t0 = draw_cat(&p0, rng.random());
                let t1 = draw_cat(&p1[t0], rng.random());
                (t0, t1)
            };
            counts_1d[t0] += 1;
            counts_2d[t0][t1] += 1;
        }

        let tvd_1d: f64 = 0.5
            * (0..V)
                .map(|i| ((counts_1d[i] as f64 / SAMPLES as f64) - p0[i]).abs())
                .sum::<f64>();
        let mut tvd_2d = 0.0f64;
        for i in 0..V {
            for j in 0..V {
                let emp = counts_2d[i][j] as f64 / SAMPLES as f64;
                let exact = p0[i] * p1[i][j];
                tvd_2d += 0.5 * (emp - exact).abs();
            }
        }
        assert!(tvd_1d < 0.004, "1-step marginal TVD exceeded 0.004: {tvd_1d:.6}");
        assert!(tvd_2d < 0.008, "2-step 64-outcome joint TVD exceeded 0.008: {tvd_2d:.6}");
    }

    #[test]
    fn multimodal_gamma_unlock_and_ple_wait_isolation_keep_wide_drafts() {
        let mut policy = Policy::new();
        // Warm realistic 2xR9700 curve (~7.3 ms + 0.25 ms/draft, draft = 1.5 ms) WITH a huge 25 ms
        // host PLE page-fault stall on k=6 that previously froze ema_ms[6] forever.
        for round in 0..12 {
            let ple_spike = if round <= 2 { 0.025 } else { 0.0 };
            policy.record_kept_probs(&[0.36, 0.34, 0.33, 0.32, 0.30, 0.28]);
            policy.record_pass_ex(
                6,
                4,
                (7.3 + 6.0 * 0.25 + 1.5) / 1e3 + ple_spike,
                1.5 / 1e3,
                ple_spike,
            );
            policy.record_pass_ex(1, 1, (7.3 + 0.25 + 1.5) / 1e3, 1.5 / 1e3, 0.0);
        }
        assert!(
            policy.gamma() < 0.95 && policy.effective_prob(0, 0.36) > 0.58,
            "multimodal calibration must lift accepted positions above raw top-1 while keeping low-p tails bounded, gamma={} eff0={}",
            policy.gamma(),
            policy.effective_prob(0, 0.36)
        );
        assert!(
            policy.effective_prob(5, 0.015) < 0.16,
            "low-confidence tail token p=0.015 must remain strongly damped, got {}",
            policy.effective_prob(5, 0.015)
        );
        assert!(
            policy.predict_ms(6) < 11.0,
            "host PLE wait must not poison predict_ms(6), got {}",
            policy.predict_ms(6)
        );
        let mut st = policy.step_stopper_for_drafted_pass();
        let mut kept = 0usize;
        for &p in &[0.36f32, 0.34, 0.33, 0.32, 0.30, 0.28, 0.26] {
            if st.should_continue(p) {
                kept += 1;
            } else {
                break;
            }
        }
        assert!(kept >= 4, "expected >= 4 drafts kept on multimodal T=0.7, got {kept}");
    }

    #[test]
    fn step_stopper_for_drafted_pass_keeps_first_above_threshold_on_steep_step() {
        let mut policy = Policy::new();
        // Warm V=1 (5.77 ms) and V=2 (7.48 ms) with draft = 1.5 ms, gamma = 1.0 -> break-even q ~ 0.235.
        for _ in 0..4 {
            policy.record_pass_ex(0, 0, 5.77e-3, 0.0, 0.0);
            policy.record_pass_ex(1, 0, (7.48 + 1.5) * 1e-3, 1.5e-3, 0.0);
        }
        // Without force_first, p=0.15 < break-even (~0.235) is rejected by the cost model.
        assert!(!policy.step_stopper().should_continue(0.15));
        // With force_first on a drafted pass, p=0.15 >= 0.12 keeps k == 0 pre-draw, while p=0.05 < 0.12
        // delegates to the cost model and is rejected.
        assert!(policy.step_stopper_for_drafted_pass().should_continue(0.15));
        assert!(!policy.step_stopper_for_drafted_pass().should_continue(0.05));
    }

    #[test]
    fn e2_policy_amortizes_fixed_cost_without_diluting_row_slope() {
        let mut e2 = E2DFlash2Policy::new();
        // True batch verify latency T_E2(V) = 12.0 + 0.25 * V ms, draft = 2.0 ms.
        for _ in 0..10 {
            let probs = [0.75f32, 0.65, 0.55, 0.45];
            let obs = [(probs.as_slice(), 3usize); 8];
            e2.record_batch(16, 8, 8, (12.0 + 0.25 * 16.0 + 2.0) / 1e3, 2.0 / 1e3, 0.0, &obs, 32);
            e2.record_batch(40, 8, 8, (12.0 + 0.25 * 40.0 + 2.0) / 1e3, 2.0 / 1e3, 0.0, &obs, 32);
        }
        let (a, b) = e2.fitted_line();
        assert!((a - 12.0).abs() < 0.5, "a_E2 mismatch: {a}");
        assert!((b - 0.25).abs() < 0.05, "b_E2 must stay undiluted (~0.25), got {b}");
    }

    #[test]
    fn e2_policy_ignores_per_shape_graph_capture_outliers() {
        let mut e2 = E2DFlash2Policy::new();
        let probs = [0.75f32, 0.65, 0.55, 0.45];
        let obs = [(probs.as_slice(), 3usize); 8];
        // First time each fixed-grid B_pad bucket ({8, 16, 24, 32, 48, 64}) appears, inject a 120 ms cold graph capture:
        for &(slots, rows) in &[(4usize, 8usize), (8, 16), (8, 24), (8, 32), (8, 40), (8, 64)] {
            e2.record_batch(rows, slots, slots, 0.120, 0.015, 0.0, &obs[..slots], slots * 4);
        }
        // Subsequent warm passes follow T_E2(V) = 12.0 + 0.25 * V ms, plus one 92 ms stall and one +13 ms jitter:
        for round in 0..8 {
            let jitter16 = if round == 5 { 0.013 } else { 0.0 };
            e2.record_batch(16, 8, 8, (12.0 + 0.25 * 16.0 + 2.0) / 1e3 + jitter16, 2.0 / 1e3, 0.0, &obs, 32);
            let extra = if round == 3 { 0.070 } else { 0.0 };
            e2.record_batch(40, 8, 8, (12.0 + 0.25 * 40.0 + 2.0) / 1e3 + extra, 2.0 / 1e3, 0.0, &obs, 32);
        }
        let (a, b) = e2.fitted_line();
        assert!((a - 12.0).abs() < 0.8, "cold graph captures must not poison a_E2: {a}");
        assert!((b - 0.25).abs() < 0.05, "cold graph captures must not poison b_E2: {b}");
        // Also verify sustained regime shift (3+ consecutive slow long-context batches) recovers instead of freezing:
        let before_a = a;
        for _ in 0..5 {
            e2.record_batch(16, 8, 8, 0.048, 0.002, 0.0, &obs, 32);
            e2.record_batch(40, 8, 8, 0.060, 0.002, 0.0, &obs, 32);
        }
        let (after_a, _) = e2.fitted_line();
        assert!(after_a > before_a + 1.5, "sustained regime shift must adapt upward: {before_a} -> {after_a}");
    }

    #[test]
    fn pre_draw_confidence_separates_multimodal_certainty_from_flat_tail() {
        let sampling = crate::sampling::Sampling {
            temperature: 0.7,
            top_p: 0.95,
            top_k: 20,
            ..crate::sampling::Sampling::recommended(false)
        };
        // Case 1: 4 strong valid synonyms well above 16th candidate (floor = 4.5).
        let mut multimodal = vec![(18.5f32, 10u32), (18.3, 11), (18.1, 12), (17.9, 13)];
        for i in 4..16 {
            multimodal.push((6.0 - 0.1 * i as f32, 100 + i as u32));
        }
        let c_multi = pre_draw_confidence(&multimodal, Some(4.5), true, &sampling);
        // Case 2: Flat uncertain position-5 tail across top-16 (floor = 5.9).
        let flat: Vec<(f32, u32)> = (0..16).map(|i| (7.2 - 0.085 * i as f32, 200 + i as u32)).collect();
        let c_flat = pre_draw_confidence(&flat, Some(5.9), true, &sampling);
        assert!(
            c_multi > 0.42 && c_flat < 0.32,
            "multimodal high-certainty ({c_multi:.4}) must strongly separate from flat tail ({c_flat:.4})"
        );
    }

    #[test]
    fn latency_curve_isolates_v1_transition_jump_from_multi_row_slope() {
        let mut policy = Policy::new();
        // Realistic 2xR9700 V=1 -> V=2 transition jump (+1.71 ms) while multi-row slope is ~0.60 ms/row:
        // Only k=0 and k=1 observed initially — convexifying `curve[1..]` must keep T(1) exact AND
        // prevent the V=1->V=2 jump from smearing into k=1..7!
        for _ in 0..4 {
            policy.record_pass(0, 0, 5.77 / 1e3, 0.0);
            policy.record_pass(1, 1, (7.48 + 1.50) / 1e3, 1.50 / 1e3);
        }
        let t0 = policy.predict_ms(0);
        let t1 = policy.predict_ms(1);
        let t7 = policy.predict_ms(7);
        let multi_slope = (t7 - t1) / 6.0;
        assert!((t0 - 5.77).abs() < 0.05, "T(0) drifted: {t0}");
        assert!((t1 - 7.48).abs() < 0.05, "T(1) must not be smeared down by convex hull over k=0: {t1}");
        assert!(
            multi_slope < 0.65 && t7 < 11.5,
            "V=1->V=2 jump must not inflate multi-row slope (got slope={multi_slope:.3}, T(7)={t7:.2})"
        );
    }
}
