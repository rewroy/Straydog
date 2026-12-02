//! Qwen3.8-Flash-Next DFlash2 block-diffusion speculative drafter metadata, header
//! validation, and host-side [`CandidateSelector`].
//!
//! Official weights: `incoai/Qwen3.8-Flash-Next-DFlash2` (`Apache-2.0`), five dense Qwen3
//! layers with 2-tap grouped dynamic causal convolutions, non-causal sliding-window
//! attention (`sliding_window = 2048`), and a rank-256 bilinear candidate selector over the
//! top-16 logits from the target model's shared `lm_head`.
//!
//! Keeping the two 248,320 x 256 BF16 codebooks (254 MB) in host memory avoids consuming
//! VRAM for rows where a single draft pass touches at most `7 * 17` rows (~60 KB).

use std::collections::HashMap;

use crate::model::Rng;
use crate::sampling::{self, Generated, Sampling};

pub const ARCHITECTURE: &str = "qwen38_dflash2";
pub const DRAFTER_KIND: &str = "dflash2";
pub const FILE_NAME: &str = "Qwen3.8-Flash-Next-DFlash2-Q8_0.gguf";

pub const SOURCE_REPO: &str = "incoai/Qwen3.8-Flash-Next-DFlash2";
pub const SOURCE_REVISION: &str = "a22a1744e85c17364dcc54a6a420af7135d4c7f6";
pub const SOURCE_WEIGHTS_FILE: &str = "model.safetensors";
pub const SOURCE_WEIGHTS_BYTES: u64 = 1_206_140_008;
pub const SOURCE_WEIGHTS_SHA256: &str =
    "d6723f2a359eaf33ec0c95f22ae8edda896774020c552296a85e1913b4d3186f";
pub const SOURCE_CONFIG_BYTES: u64 = 1_236;
pub const SOURCE_CONFIG_SHA256: &str =
    "2409575986f9ea24d455343eb469c0e6940def5edab1d1be503bb8eb4cc3b1b9";

pub const LAYERS: usize = 5;
pub const HIDDEN: usize = 2560;
pub const INTERMEDIATE: usize = 7680;
pub const Q_HEADS: usize = 32;
pub const KV_HEADS: usize = 8;
pub const HEAD_DIM: usize = 128;
pub const Q_DIM: usize = Q_HEADS * HEAD_DIM; // 4096
pub const KV_DIM: usize = KV_HEADS * HEAD_DIM; // 1024
pub const SLIDING_WINDOW: usize = 2048;
pub const BLOCK_SIZE: usize = 8;
pub const MAX_DRAFTS: usize = BLOCK_SIZE - 1;
pub const TARGET_LAYERS: [usize; 5] = [5, 15, 25, 35, 45];
pub const TARGET_FEATURE_DIM: usize = TARGET_LAYERS.len() * HIDDEN; // 12800
pub const CONV_KERNEL: usize = 2;
pub const CONV_GROUP: usize = 16;
pub const CONV_GROUPS: usize = HIDDEN / CONV_GROUP; // 160
pub const CONV_PROJ_DIM: usize = 2 * CONV_KERNEL * CONV_GROUPS; // 640
pub const MASK_TOKEN_ID: u32 = 248_077;
pub const SELECTOR_RANK: usize = 256;
pub const SELECTOR_TOP_K: usize = 16;
pub const ROPE_THETA: f32 = 10_000.0;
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

/// Exact deterministic list of all 81 tensors in a Qwen3.8 DFlash2 GGUF file.
pub fn tensor_specs() -> Vec<TensorSpec> {
    let mut specs = Vec::with_capacity(TENSOR_COUNT);
    specs.push(TensorSpec {
        gguf_name: "dflash.fc.weight".into(),
        source_name: "fc.weight".into(),
        gguf_dims: vec![TARGET_FEATURE_DIM as u64, HIDDEN as u64],
        role: TensorRole::Linear,
    });
    specs.push(TensorSpec {
        gguf_name: "dflash.hidden_norm.weight".into(),
        source_name: "hidden_norm.weight".into(),
        gguf_dims: vec![HIDDEN as u64],
        role: TensorRole::Float32,
    });
    specs.push(TensorSpec {
        gguf_name: "dflash.norm.weight".into(),
        source_name: "norm.weight".into(),
        gguf_dims: vec![HIDDEN as u64],
        role: TensorRole::Float32,
    });
    specs.push(TensorSpec {
        gguf_name: "dflash.selector.hidden_proj.weight".into(),
        source_name: "candidate_selector.hidden_projection.weight".into(),
        gguf_dims: vec![HIDDEN as u64, SELECTOR_RANK as u64],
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
            (g("attn_norm.weight"), s("input_layernorm.weight"), vec![HIDDEN as u64], TensorRole::Float32),
            (g("attn_conv.base_kernel"), s("attention_conv.base_kernel"), vec![HIDDEN as u64, CONV_KERNEL as u64, 2], TensorRole::Float32),
            (g("attn_conv.kernel_proj.weight"), s("attention_conv.kernel_projection.weight"), vec![HIDDEN as u64, CONV_PROJ_DIM as u64], TensorRole::Linear),
            (g("attn_q.weight"), s("self_attn.q_proj.weight"), vec![HIDDEN as u64, Q_DIM as u64], TensorRole::Linear),
            (g("attn_k.weight"), s("self_attn.k_proj.weight"), vec![HIDDEN as u64, KV_DIM as u64], TensorRole::Linear),
            (g("attn_v.weight"), s("self_attn.v_proj.weight"), vec![HIDDEN as u64, KV_DIM as u64], TensorRole::Linear),
            (g("attn_output.weight"), s("self_attn.o_proj.weight"), vec![Q_DIM as u64, HIDDEN as u64], TensorRole::Linear),
            (g("attn_q_norm.weight"), s("self_attn.q_norm.weight"), vec![HEAD_DIM as u64], TensorRole::Float32),
            (g("attn_k_norm.weight"), s("self_attn.k_norm.weight"), vec![HEAD_DIM as u64], TensorRole::Float32),
            (g("ffn_norm.weight"), s("post_attention_layernorm.weight"), vec![HIDDEN as u64], TensorRole::Float32),
            (g("ffn_conv.base_kernel"), s("mlp_conv.base_kernel"), vec![HIDDEN as u64, CONV_KERNEL as u64, 2], TensorRole::Float32),
            (g("ffn_conv.kernel_proj.weight"), s("mlp_conv.kernel_projection.weight"), vec![HIDDEN as u64, CONV_PROJ_DIM as u64], TensorRole::Linear),
            (g("ffn_gate.weight"), s("mlp.gate_proj.weight"), vec![HIDDEN as u64, INTERMEDIATE as u64], TensorRole::Linear),
            (g("ffn_up.weight"), s("mlp.up_proj.weight"), vec![HIDDEN as u64, INTERMEDIATE as u64], TensorRole::Linear),
            (g("ffn_down.weight"), s("mlp.down_proj.weight"), vec![INTERMEDIATE as u64, HIDDEN as u64], TensorRole::Linear),
        ];
        for (gguf_name, source_name, gguf_dims, role) in layer_specs {
            specs.push(TensorSpec { gguf_name, source_name, gguf_dims, role });
        }
    }
    specs
}

/// Validate a parsed GGUF header as a Qwen3.8 DFlash2 drafter.
pub fn validate_header(header: &straydog_gguf::ModelHeader) -> Result<(), String> {
    if header.shard_count != 1 || header.architecture != ARCHITECTURE {
        return Err(format!(
            "Straydog DFlash2 header mismatch: architecture={:?}, shards={}",
            header.architecture, header.shard_count
        ));
    }
    let specs = tensor_specs();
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
    Ok(())
}

/// Exact pinned artifact size and SHA-256 of the deterministic Q8_0 GGUF built by
/// `straydog_provision::dflash2::convert` from `SOURCE_REVISION` (`model.safetensors`).
pub const PINNED_GGUF_BYTES: Option<u64> = Some(760_351_456);
pub const PINNED_GGUF_SHA256: Option<&str> =
    Some("4b1e8b371b47703ee9b6a92ef4c308b17b3ff1d1106573bff3ce1c6c07b73b22");

/// Pinned [`crate::bundle::Asset`] metadata for the converted Q8_0 DFlash2 GGUF.
pub fn asset() -> crate::bundle::Asset {
    crate::bundle::Asset {
        name: FILE_NAME.to_string(),
        bytes: PINNED_GGUF_BYTES.unwrap_or(0),
        sha256: PINNED_GGUF_SHA256.unwrap_or("").to_string(),
    }
}

/// Returns the DFlash2 GGUF path inside `dir` when present.
pub fn file_in(dir: &std::path::Path) -> Option<std::path::PathBuf> {
    let path = dir.join(FILE_NAME);
    path.is_file().then_some(path)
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
    gamma: f64,
    last_probs: [f32; MAX_DRAFTS],
    last_len: usize,
}

impl Default for Policy {
    fn default() -> Self {
        Self::new()
    }
}

impl Policy {
    pub fn new() -> Self {
        Self {
            ema_ms: [0.0; BLOCK_SIZE],
            counts: [0; BLOCK_SIZE],
            warmed: [false; BLOCK_SIZE],
            // Mild initial power calibration: p=0.98 -> 0.968, p=0.85 -> 0.771, p=0.60 -> 0.442.
            gamma: 1.6,
            last_probs: [0.0; MAX_DRAFTS],
            last_len: 0,
        }
    }

    /// Current power-scaling exponent `gamma in [1.0, 4.0]`.
    #[inline]
    pub fn gamma(&self) -> f64 {
        self.gamma
    }

    /// Build a strictly monotone predicted latency curve `T(0..=MAX_DRAFTS)` in milliseconds.
    fn latency_curve(&self) -> [f64; BLOCK_SIZE] {
        // Fit a weighted linear baseline `a + b * x` across all warmed widths.
        let mut sw = 0.0f64;
        let (mut sx, mut sy, mut sxx, mut sxy) = (0.0, 0.0, 0.0, 0.0);
        let mut distinct = 0usize;
        let mut only = None;
        for (i, &c) in self.counts.iter().enumerate() {
            if c > 0 {
                let w = c.min(16) as f64;
                let x = i as f64;
                let y = self.ema_ms[i];
                sw += w;
                sx += w * x;
                sy += w * y;
                sxx += w * x * x;
                sxy += w * x * y;
                distinct += 1;
                only = Some((x, y));
            }
        }
        let (a, b) = if distinct >= 2 {
            let denom = sw * sxx - sx * sx;
            if denom > 1e-9 {
                let b = ((sw * sxy - sx * sy) / denom).clamp(0.5, 10.0);
                let a = ((sy - b * sx) / sw).max(2.0);
                (a, b)
            } else {
                (11.0, 2.0)
            }
        } else if let Some((x0, y0)) = only {
            let a = (y0 / (1.0 + 0.18 * x0)).max(2.0);
            let b = (0.18 * a).max(0.5);
            (a, b)
        } else {
            (11.0, 2.0)
        };

        let mut curve = [0.0f64; BLOCK_SIZE];
        for (i, slot) in curve.iter_mut().enumerate() {
            let lin = a + b * i as f64;
            *slot = if self.counts[i] >= 2 {
                // Allow real non-linear steps (e.g. HC 4->5 row split) while guarding against outliers.
                self.ema_ms[i].clamp((lin - 2.0).max(2.0), lin + 3.0)
            } else {
                lin
            };
        }
        let min_step = (0.45 * b).max(0.5);
        for i in 1..BLOCK_SIZE {
            if curve[i] < curve[i - 1] + min_step {
                curve[i] = curve[i - 1] + min_step;
            }
        }
        curve
    }

    /// Predicted pass time in milliseconds for verifying `k` drafts (`k + 1` rows).
    pub fn predict_ms(&self, k: usize) -> f64 {
        self.latency_curve()[k.min(MAX_DRAFTS)]
    }

    /// Choose the draft count `k in 0..=step_probs.len()` minimizing expected `ms / token`,
    /// using power-calibrated per-step probabilities `q_j = p_j^gamma`.
    pub fn choose_drafts(&mut self, step_probs: &[f32]) -> usize {
        let max_k = step_probs.len().min(MAX_DRAFTS);
        let curve = self.latency_curve();
        let gamma = self.gamma;
        let mut best_k = 0usize;
        let mut best_ms_per_tok = curve[0];
        let mut chain = 1.0f64;
        let mut expected_acc = 0.0f64;
        for k in 1..=max_k {
            let p = f64::from(step_probs[k - 1]).clamp(0.0, 1.0);
            let q = if p > 0.0 { p.powf(gamma) } else { 0.0 };
            chain *= q;
            expected_acc += chain;
            let ms_per_tok = curve[k] / (1.0 + expected_acc);
            if ms_per_tok < best_ms_per_tok {
                best_ms_per_tok = ms_per_tok;
                best_k = k;
            }
        }
        self.last_len = best_k;
        for (dst, &src) in self.last_probs[..best_k].iter_mut().zip(&step_probs[..best_k]) {
            *dst = src;
        }
        best_k
    }

    /// Record the actual duration and accepted draft count of a completed verify pass.
    pub fn record(&mut self, drafts: usize, accepted: usize, pass_seconds: f64) {
        let k = drafts.min(MAX_DRAFTS);
        let ms = pass_seconds * 1e3;
        if ms.is_finite() && ms > 0.5 && ms < 500.0 {
            if !self.warmed[k] {
                // Skip each width's first pass because it includes cold CUDA/HIP graph capture.
                self.warmed[k] = true;
            } else {
                let c = self.counts[k];
                if c == 0 {
                    self.ema_ms[k] = ms;
                } else {
                    let capped = ms.min(1.6 * self.ema_ms[k]);
                    let alpha = if c < 4 { 1.0 / (c + 1) as f64 } else { 0.15 };
                    self.ema_ms[k] += alpha * (capped - self.ema_ms[k]);
                }
                self.counts[k] = c.saturating_add(1);
            }
        }
        if drafts > 0 && drafts == self.last_len {
            // Wald-unbiased online Newton update on gamma:
            // f(gamma) = sum_{j < tested} p_j^gamma - accepted, f'(gamma) = sum_{j < tested} p_j^gamma * ln(p_j) <= 0.
            let tested = (accepted + 1).min(drafts);
            let mut pred_sum = 0.0f64;
            let mut neg_deriv = 0.0f64;
            for &raw in &self.last_probs[..tested] {
                let p = f64::from(raw).clamp(1e-4, 1.0);
                let q = p.powf(self.gamma);
                pred_sum += q;
                neg_deriv += q * (-p.ln());
            }
            if neg_deriv > 1e-3 {
                let step = (0.08 * (pred_sum - accepted as f64) / neg_deriv.max(0.25)).clamp(-0.25, 0.25);
                self.gamma = (self.gamma + step).clamp(1.0, 4.0);
            }
        }
        self.last_len = 0;
    }
}

/// Host-side rank-256 bilinear candidate selector over the BF16 predecessor/successor
/// codebooks (`[VOCABULARY, SELECTOR_RANK]`, little-endian BF16).
pub struct CandidateSelector<'a> {
    predecessor: &'a [u8],
    successor: &'a [u8],
    vocab: usize,
    rank: usize,
}

impl<'a> CandidateSelector<'a> {
    pub fn new(predecessor: &'a [u8], successor: &'a [u8]) -> Result<Self, String> {
        Self::with_dims(predecessor, successor, VOCABULARY, SELECTOR_RANK)
    }

    pub fn with_dims(predecessor: &'a [u8], successor: &'a [u8], vocab: usize, rank: usize) -> Result<Self, String> {
        let expected = vocab.checked_mul(rank).and_then(|n| n.checked_mul(2))
            .ok_or_else(|| "DFlash2 codebook dimensions overflow".to_string())?;
        if predecessor.len() != expected || successor.len() != expected {
            return Err(format!(
                "DFlash2 codebook size mismatch: predecessor={} successor={} expected={expected}",
                predecessor.len(), successor.len()
            ));
        }
        Ok(Self { predecessor, successor, vocab, rank })
    }

    #[inline]
    fn bf16_at(bytes: &[u8], index: usize) -> f32 {
        let bits = u16::from_le_bytes([bytes[index * 2], bytes[index * 2 + 1]]);
        f32::from_bits(u32::from(bits) << 16)
    }

    /// Score `candidates` `(unary_logit, token_id)` for one block position given the
    /// previously chosen `pred_token` and the position's projected hidden vector
    /// `h_proj` (`len == rank`). Returns `(score, token_id)` sorted descending by score
    /// (ties broken by lower token id, matching `sampling`).
    pub fn score_candidates(&self, pred_token: u32, h_proj: &[f32], candidates: &[(f32, u32)]) -> Vec<(f32, u32)> {
        debug_assert_eq!(h_proj.len(), self.rank);
        let pred_row = (pred_token as usize).min(self.vocab.saturating_sub(1)) * self.rank;
        let mut weighted = vec![0.0f32; self.rank];
        for r in 0..self.rank {
            weighted[r] = Self::bf16_at(self.predecessor, pred_row + r) * h_proj[r];
        }
        let mut scored = Vec::with_capacity(candidates.len());
        for &(unary, token) in candidates {
            let dot = if (token as usize) < self.vocab {
                let succ_row = (token as usize) * self.rank;
                let mut acc = 0.0f32;
                for r in 0..self.rank {
                    acc += weighted[r] * Self::bf16_at(self.successor, succ_row + r);
                }
                acc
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
        let specs = tensor_specs();
        assert_eq!(specs.len(), TENSOR_COUNT);
        assert_eq!(specs.len(), 81);
        let unique_gguf: std::collections::HashSet<&str> = specs.iter().map(|s| s.gguf_name.as_str()).collect();
        let unique_src: std::collections::HashSet<&str> = specs.iter().map(|s| s.source_name.as_str()).collect();
        assert_eq!(unique_gguf.len(), 81);
        assert_eq!(unique_src.len(), 81);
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
}
