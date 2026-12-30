//! GPU numerical verification of `gpu/dflash2.hpp` against an exact pure-Rust F32
//! translation of the official `z-lab/dflash/model.py` (`DFlash2DraftModel`).

use std::collections::HashMap;
use std::fs::File;
use std::time::Instant;

use memmap2::Mmap;
use straydog_engine::dflash2::{
    self, CandidateSelector, TensorRole, BLOCK_SIZE, CONV_GROUP, CONV_GROUPS, CONV_PROJ_DIM,
    FILE_NAME, GGML_F32, GGML_Q8_0, HEAD_DIM, HIDDEN, INTERMEDIATE, KV_DIM, KV_HEADS, LAYERS, Q_DIM, Q_HEADS,
    RMS_EPS, ROPE_THETA, SELECTOR_RANK, SELECTOR_TOP_K, SLIDING_WINDOW, TARGET_FEATURE_DIM,
};
use straydog_engine::formats;
use straydog_engine::gpu::{Backend, DFlash2BatchSlot, Operand, DFLASH2_GPU_OPERANDS};

// ---- Pure-Rust F32 reference of z-lab/dflash/model.py ----

fn rms_norm_f32(x: &[f32], w: &[f32], rows: usize, width: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; rows * width];
    for r in 0..rows {
        let row = &x[r * width..(r + 1) * width];
        let mean_sq = row.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>() / width as f64;
        let inv = (1.0 / (mean_sq + f64::from(RMS_EPS)).sqrt()) as f32;
        for c in 0..width {
            out[r * width + c] = row[c] * inv * w[c];
        }
    }
    out
}

fn matmul_f32(w: &[f32], x: &[f32], rows: usize, out_dim: usize, in_dim: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; rows * out_dim];
    for r in 0..rows {
        let xr = &x[r * in_dim..(r + 1) * in_dim];
        for o in 0..out_dim {
            let wr = &w[o * in_dim..(o + 1) * in_dim];
            let mut acc = 0.0f64;
            for c in 0..in_dim {
                acc += f64::from(wr[c]) * f64::from(xr[c]);
            }
            out[r * out_dim + o] = acc as f32;
        }
    }
    out
}

fn grouped_dynamic_conv_f32(x: &[f32], dyn_all: &[f32], base: &[f32], steps: usize, stage: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; steps * HIDDEN];
    let base_stage = stage * 2 * HIDDEN;
    for t in 0..steps {
        let dyn_stage = (t * 2 + stage) * 2 * CONV_GROUPS;
        for c in 0..HIDDEN {
            let g = c / CONV_GROUP;
            let w0 = base[base_stage + c] + dyn_all[dyn_stage + g];
            let mut v = w0 * x[t * HIDDEN + c];
            if t > 0 {
                let w1 = base[base_stage + HIDDEN + c] + dyn_all[dyn_stage + CONV_GROUPS + g];
                v += w1 * x[(t - 1) * HIDDEN + c];
            }
            out[t * HIDDEN + c] = v;
        }
    }
    out
}

fn head_norm_rope_f32(x: &mut [f32], norm_w: &[f32], heads: usize, steps: usize, base_pos: usize) {
    let row_dim = heads * HEAD_DIM;
    for r in 0..steps {
        let pos = base_pos + r;
        for h in 0..heads {
            let off = r * row_dim + h * HEAD_DIM;
            let slice = &mut x[off..off + HEAD_DIM];
            let mean_sq = slice.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>() / HEAD_DIM as f64;
            let inv = (1.0 / (mean_sq + f64::from(RMS_EPS)).sqrt()) as f32;
            let mut normed = [0.0f32; HEAD_DIM];
            for d in 0..HEAD_DIM {
                normed[d] = slice[d] * inv * norm_w[d];
            }
            for j in 0..(HEAD_DIM / 2) {
                let inv_freq = f64::from(ROPE_THETA).powf(-(2.0 * j as f64) / HEAD_DIM as f64);
                let angle = pos as f64 * inv_freq;
                let (sn, cs) = angle.sin_cos();
                let (cs, sn) = (cs as f32, sn as f32);
                slice[j] = normed[j] * cs - normed[j + 64] * sn;
                slice[j + 64] = normed[j + 64] * cs + normed[j] * sn;
            }
        }
    }
}

struct RefLayer {
    attn_norm: Vec<f32>,
    attn_base: Vec<f32>,
    attn_kproj: Vec<f32>,
    q_proj: Vec<f32>,
    k_proj: Vec<f32>,
    v_proj: Vec<f32>,
    o_proj: Vec<f32>,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    ffn_norm: Vec<f32>,
    ffn_base: Vec<f32>,
    ffn_kproj: Vec<f32>,
    gate_proj: Vec<f32>,
    up_proj: Vec<f32>,
    down_proj: Vec<f32>,
}

struct RefModel {
    fc: Vec<f32>,
    hidden_norm: Vec<f32>,
    norm: Vec<f32>,
    hidden_proj: Vec<f32>,
    layers: Vec<RefLayer>,
}

impl RefModel {
    /// Exact reference forward matching `DFlash2DraftModel.forward` + `hidden_projection`.
    /// `ctx_tap`: `[ctx_len, 12800]` at positions `[ctx_base .. ctx_base + ctx_len)`.
    /// `noise`: `[block_size, 2560]` at positions `[start_pos .. start_pos + block_size)`.
    fn forward(
        &self,
        ctx_tap: &[f32],
        ctx_base: usize,
        ctx_len: usize,
        noise: &[f32],
        start_pos: usize,
        block_size: usize,
    ) -> (Vec<f32>, Vec<f32>) {
        let th = if ctx_len > 0 {
            let projected = matmul_f32(&self.fc, ctx_tap, ctx_len, HIDDEN, TARGET_FEATURE_DIM);
            rms_norm_f32(&projected, &self.hidden_norm, ctx_len, HIDDEN)
        } else {
            Vec::new()
        };
        let mut h = noise.to_vec();
        let scale = (HEAD_DIM as f32).sqrt().recip();
        for ly in &self.layers {
            // Attention block
            let normed = rms_norm_f32(&h, &ly.attn_norm, block_size, HIDDEN);
            let dyn_a = matmul_f32(&ly.attn_kproj, &normed, block_size, CONV_PROJ_DIM, HIDDEN);
            let pre = grouped_dynamic_conv_f32(&normed, &dyn_a, &ly.attn_base, block_size, 0);

            let mut q = matmul_f32(&ly.q_proj, &pre, block_size, Q_DIM, HIDDEN);
            let mut k_ctx = if ctx_len > 0 { matmul_f32(&ly.k_proj, &th, ctx_len, KV_DIM, HIDDEN) } else { Vec::new() };
            let v_ctx = if ctx_len > 0 { matmul_f32(&ly.v_proj, &th, ctx_len, KV_DIM, HIDDEN) } else { Vec::new() };
            let mut k_noise = matmul_f32(&ly.k_proj, &pre, block_size, KV_DIM, HIDDEN);
            let v_noise = matmul_f32(&ly.v_proj, &pre, block_size, KV_DIM, HIDDEN);

            head_norm_rope_f32(&mut q, &ly.q_norm, Q_HEADS, block_size, start_pos);
            if ctx_len > 0 {
                head_norm_rope_f32(&mut k_ctx, &ly.k_norm, KV_HEADS, ctx_len, ctx_base);
            }
            head_norm_rope_f32(&mut k_noise, &ly.k_norm, KV_HEADS, block_size, start_pos);

            let mut attn = vec![0.0f32; block_size * Q_DIM];
            let total_keys = ctx_len + block_size;
            for qr in 0..block_size {
                let q_pos = start_pos + qr;
                for qh in 0..Q_HEADS {
                    let kvh = qh / 4;
                    let qv = &q[(qr * Q_HEADS + qh) * HEAD_DIM..(qr * Q_HEADS + qh + 1) * HEAD_DIM];
                    let mut scores = Vec::with_capacity(total_keys);
                    let mut max_s = f32::NEG_INFINITY;
                    for ki in 0..total_keys {
                        let (k_pos, kv) = if ki < ctx_len {
                            let p = ctx_base + ki;
                            if q_pos >= p + SLIDING_WINDOW || p >= q_pos + SLIDING_WINDOW {
                                scores.push(f32::NEG_INFINITY);
                                continue;
                            }
                            (p, &k_ctx[(ki * KV_HEADS + kvh) * HEAD_DIM..(ki * KV_HEADS + kvh + 1) * HEAD_DIM])
                        } else {
                            let ni = ki - ctx_len;
                            (start_pos + ni, &k_noise[(ni * KV_HEADS + kvh) * HEAD_DIM..(ni * KV_HEADS + kvh + 1) * HEAD_DIM])
                        };
                        let _ = k_pos;
                        let dot: f64 = qv.iter().zip(kv).map(|(&a, &b)| f64::from(a) * f64::from(b)).sum();
                        let s = (dot as f32) * scale;
                        if s > max_s { max_s = s; }
                        scores.push(s);
                    }
                    let mut denom = 0.0f64;
                    let mut out_v = [0.0f64; HEAD_DIM];
                    for (ki, &s) in scores.iter().enumerate() {
                        if s == f32::NEG_INFINITY { continue; }
                        let w = f64::from((s - max_s).exp());
                        denom += w;
                        let vv = if ki < ctx_len {
                            &v_ctx[(ki * KV_HEADS + kvh) * HEAD_DIM..(ki * KV_HEADS + kvh + 1) * HEAD_DIM]
                        } else {
                            let ni = ki - ctx_len;
                            &v_noise[(ni * KV_HEADS + kvh) * HEAD_DIM..(ni * KV_HEADS + kvh + 1) * HEAD_DIM]
                        };
                        for d in 0..HEAD_DIM {
                            out_v[d] += w * f64::from(vv[d]);
                        }
                    }
                    let dst = &mut attn[(qr * Q_HEADS + qh) * HEAD_DIM..(qr * Q_HEADS + qh + 1) * HEAD_DIM];
                    for d in 0..HEAD_DIM {
                        dst[d] = (out_v[d] / denom) as f32;
                    }
                }
            }
            let o = matmul_f32(&ly.o_proj, &attn, block_size, HIDDEN, Q_DIM);
            let post = grouped_dynamic_conv_f32(&o, &dyn_a, &ly.attn_base, block_size, 1);
            for i in 0..h.len() { h[i] += post[i]; }

            // MLP block
            let normed = rms_norm_f32(&h, &ly.ffn_norm, block_size, HIDDEN);
            let dyn_m = matmul_f32(&ly.ffn_kproj, &normed, block_size, CONV_PROJ_DIM, HIDDEN);
            let pre = grouped_dynamic_conv_f32(&normed, &dyn_m, &ly.ffn_base, block_size, 0);
            let gate = matmul_f32(&ly.gate_proj, &pre, block_size, INTERMEDIATE, HIDDEN);
            let up = matmul_f32(&ly.up_proj, &pre, block_size, INTERMEDIATE, HIDDEN);
            let prod: Vec<f32> = gate.iter().zip(&up).map(|(&g, &u)| (g / (1.0 + (-g).exp())) * u).collect();
            let down = matmul_f32(&ly.down_proj, &prod, block_size, HIDDEN, INTERMEDIATE);
            let post = grouped_dynamic_conv_f32(&down, &dyn_m, &ly.ffn_base, block_size, 1);
            for i in 0..h.len() { h[i] += post[i]; }
        }
        let normed = rms_norm_f32(&h, &self.norm, block_size, HIDDEN);
        let tail = normed[HIDDEN..].to_vec();
        let h_proj = matmul_f32(&self.hidden_proj, &tail, block_size - 1, SELECTOR_RANK, HIDDEN);
        (h_proj, tail)
    }
}

fn prng_vec(seed: &mut u64, len: usize, scale: f32) -> Vec<f32> {
    (0..len)
        .map(|_| {
            *seed ^= *seed << 13;
            *seed ^= *seed >> 7;
            *seed ^= *seed << 17;
            let u = (*seed >> 40) as f32 / (1u64 << 24) as f32 - 0.5;
            u * scale
        })
        .collect()
}

fn rel_l2(a: &[f32], b: &[f32]) -> (f32, f32) {
    assert_eq!(a.len(), b.len());
    let mut num = 0.0f64;
    let mut den = 0.0f64;
    let mut max_abs = 0.0f32;
    for (&x, &y) in a.iter().zip(b) {
        let diff = (x - y).abs();
        if diff > max_abs { max_abs = diff; }
        num += f64::from(diff) * f64::from(diff);
        den += f64::from(y) * f64::from(y);
    }
    ((num / den.max(1e-12)).sqrt() as f32, max_abs)
}

fn f32_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

#[test]
fn dflash2_gpu_matches_exact_reference_synthetic() {
    let mut backend = Backend::new(0, 3u64 << 30).expect("GPU device 0");
    let mut seed = 0x51a7_d06_df1a542u64;
    let s = 0.04f32;
    let mut ref_layers = Vec::with_capacity(LAYERS);
    for _ in 0..LAYERS {
        ref_layers.push(RefLayer {
            attn_norm: prng_vec(&mut seed, HIDDEN, 0.4).into_iter().map(|v| v + 1.0).collect(),
            attn_base: prng_vec(&mut seed, 2 * 2 * HIDDEN, 0.5),
            attn_kproj: prng_vec(&mut seed, CONV_PROJ_DIM * HIDDEN, s),
            q_proj: prng_vec(&mut seed, Q_DIM * HIDDEN, s),
            k_proj: prng_vec(&mut seed, KV_DIM * HIDDEN, s),
            v_proj: prng_vec(&mut seed, KV_DIM * HIDDEN, s),
            o_proj: prng_vec(&mut seed, HIDDEN * Q_DIM, s),
            q_norm: prng_vec(&mut seed, HEAD_DIM, 0.4).into_iter().map(|v| v + 1.0).collect(),
            k_norm: prng_vec(&mut seed, HEAD_DIM, 0.4).into_iter().map(|v| v + 1.0).collect(),
            ffn_norm: prng_vec(&mut seed, HIDDEN, 0.4).into_iter().map(|v| v + 1.0).collect(),
            ffn_base: prng_vec(&mut seed, 2 * 2 * HIDDEN, 0.5),
            ffn_kproj: prng_vec(&mut seed, CONV_PROJ_DIM * HIDDEN, s),
            gate_proj: prng_vec(&mut seed, INTERMEDIATE * HIDDEN, s),
            up_proj: prng_vec(&mut seed, INTERMEDIATE * HIDDEN, s),
            down_proj: prng_vec(&mut seed, HIDDEN * INTERMEDIATE, s),
        });
    }
    let model = RefModel {
        fc: prng_vec(&mut seed, HIDDEN * TARGET_FEATURE_DIM, s),
        hidden_norm: prng_vec(&mut seed, HIDDEN, 0.4).into_iter().map(|v| v + 1.0).collect(),
        norm: prng_vec(&mut seed, HIDDEN, 0.4).into_iter().map(|v| v + 1.0).collect(),
        hidden_proj: prng_vec(&mut seed, SELECTOR_RANK * HIDDEN, s),
        layers: ref_layers,
    };

    // Build GPU operands (F32 matrices so we test exact kernel arithmetic independent of Q8_0 noise).
    let mut blobs: Vec<(String, Vec<u8>, u64, u64)> = Vec::with_capacity(DFLASH2_GPU_OPERANDS);
    blobs.push(("fc".into(), f32_bytes(&model.fc), HIDDEN as u64, TARGET_FEATURE_DIM as u64));
    blobs.push(("hnorm".into(), f32_bytes(&model.hidden_norm), 1, HIDDEN as u64));
    blobs.push(("norm".into(), f32_bytes(&model.norm), 1, HIDDEN as u64));
    blobs.push(("hproj".into(), f32_bytes(&model.hidden_proj), SELECTOR_RANK as u64, HIDDEN as u64));
    for (l, ly) in model.layers.iter().enumerate() {
        let p = |n: &str| format!("l{l}.{n}");
        blobs.push((p("an"), f32_bytes(&ly.attn_norm), 1, HIDDEN as u64));
        blobs.push((p("ab"), f32_bytes(&ly.attn_base), 1, (4 * HIDDEN) as u64));
        blobs.push((p("ak"), f32_bytes(&ly.attn_kproj), CONV_PROJ_DIM as u64, HIDDEN as u64));
        blobs.push((p("q"), f32_bytes(&ly.q_proj), Q_DIM as u64, HIDDEN as u64));
        blobs.push((p("k"), f32_bytes(&ly.k_proj), KV_DIM as u64, HIDDEN as u64));
        blobs.push((p("v"), f32_bytes(&ly.v_proj), KV_DIM as u64, HIDDEN as u64));
        blobs.push((p("o"), f32_bytes(&ly.o_proj), HIDDEN as u64, Q_DIM as u64));
        blobs.push((p("qn"), f32_bytes(&ly.q_norm), 1, HEAD_DIM as u64));
        blobs.push((p("kn"), f32_bytes(&ly.k_norm), 1, HEAD_DIM as u64));
        blobs.push((p("fn"), f32_bytes(&ly.ffn_norm), 1, HIDDEN as u64));
        blobs.push((p("fb"), f32_bytes(&ly.ffn_base), 1, (4 * HIDDEN) as u64));
        blobs.push((p("fk"), f32_bytes(&ly.ffn_kproj), CONV_PROJ_DIM as u64, HIDDEN as u64));
        blobs.push((p("g"), f32_bytes(&ly.gate_proj), INTERMEDIATE as u64, HIDDEN as u64));
        blobs.push((p("u"), f32_bytes(&ly.up_proj), INTERMEDIATE as u64, HIDDEN as u64));
        blobs.push((p("d"), f32_bytes(&ly.down_proj), HIDDEN as u64, INTERMEDIATE as u64));
    }
    let operands: Vec<Operand> = blobs
        .iter()
        .map(|(k, b, r, c)| Operand::bytes(k.clone(), b.as_slice(), GGML_F32, *r, *c))
        .collect();
    backend.dflash2_create(&operands).expect("dflash2_create");

    // 1. Test multi-call ingest (10 rows > 8 chunk path + 3 rows <= 8 gemv path = 13 context rows)
    //    and full block_size = 8 draft pass.
    let ctx_len = 13usize;
    let ctx_tap = prng_vec(&mut seed, ctx_len * TARGET_FEATURE_DIM, 0.5);
    let noise = prng_vec(&mut seed, BLOCK_SIZE * HIDDEN, 0.5);

    backend.dflash2_ingest_host(&ctx_tap[..10 * TARGET_FEATURE_DIM], 0, 10).unwrap();
    backend.dflash2_ingest_host(&ctx_tap[10 * TARGET_FEATURE_DIM..], 10, 3).unwrap();
    let (gpu_hproj, gpu_hidden) = backend.dflash2_draft(ctx_len as u64, BLOCK_SIZE, &noise, true).unwrap();
    let gpu_hidden = gpu_hidden.unwrap();

    let (ref_hproj, ref_hidden) = model.forward(&ctx_tap, 0, ctx_len, &noise, ctx_len, BLOCK_SIZE);
    let (rel_h, max_h) = rel_l2(&gpu_hidden, &ref_hidden);
    let (rel_p, max_p) = rel_l2(&gpu_hproj, &ref_hproj);
    eprintln!("synthetic F32: hidden rel_l2={rel_h:.3e} max_abs={max_h:.3e} | h_proj rel_l2={rel_p:.3e} max_abs={max_p:.3e}");
    assert!(rel_h < 2e-3, "hidden rel_l2 too high: {rel_h}");
    assert!(rel_p < 2e-3, "h_proj rel_l2 too high: {rel_p}");

    // 2. Test dflash2_head top-16 against exact CPU matmul.
    let small_vocab = 256usize;
    let lm_head = prng_vec(&mut seed, small_vocab * HIDDEN, 0.1);
    let lm_bytes = f32_bytes(&lm_head);
    let head_op = Operand::bytes("lm_head", lm_bytes.as_slice(), GGML_F32, small_vocab as u64, HIDDEN as u64);
    let gpu_top = backend.dflash2_head(&head_op, BLOCK_SIZE - 1, SELECTOR_TOP_K, None).unwrap();
    let ref_logits = matmul_f32(&lm_head, &gpu_hidden, BLOCK_SIZE - 1, small_vocab, HIDDEN);
    for r in 0..(BLOCK_SIZE - 1) {
        let mut expected: Vec<(f32, u32)> = ref_logits[r * small_vocab..(r + 1) * small_vocab]
            .iter()
            .enumerate()
            .map(|(tok, &val)| (val, tok as u32))
            .collect();
        expected.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        expected.truncate(SELECTOR_TOP_K);
        assert_eq!(gpu_top[r].len(), SELECTOR_TOP_K);
        for k in 0..SELECTOR_TOP_K {
            assert_eq!(gpu_top[r][k].1, expected[k].1, "row {r} rank {k} token mismatch");
            assert!((gpu_top[r][k].0 - expected[k].0).abs() < 1e-3);
        }
    }

    // 3. Test sliding window wrap-around across 2048 boundary (reset + ingest at pos=2045..2052, draft at 2052).
    backend.dflash2_reset(2045).unwrap();
    let wrap_len = 7usize;
    let wrap_tap = prng_vec(&mut seed, wrap_len * TARGET_FEATURE_DIM, 0.5);
    backend.dflash2_ingest_host(&wrap_tap, 2045, wrap_len).unwrap();
    let (gpu_hproj2, gpu_hidden2) = backend.dflash2_draft(2052, BLOCK_SIZE, &noise, true).unwrap();
    let (ref_hproj2, ref_hidden2) = model.forward(&wrap_tap, 2045, wrap_len, &noise, 2052, BLOCK_SIZE);
    let (rel_h2, _) = rel_l2(&gpu_hidden2.unwrap(), &ref_hidden2);
    let (rel_p2, _) = rel_l2(&gpu_hproj2, &ref_hproj2);
    eprintln!("wrap-around pos=2052: hidden rel_l2={rel_h2:.3e} | h_proj rel_l2={rel_p2:.3e}");
    assert!(rel_h2 < 2e-3, "wrap hidden rel_l2 too high: {rel_h2}");
    assert!(rel_p2 < 2e-3, "wrap h_proj rel_l2 too high: {rel_p2}");
}

#[test]
fn dflash2_gpu_batch_matches_serial_and_replays_graph() {
    let mut backend = Backend::new(0, 3u64 << 30).expect("GPU device 0");
    let mut seed = 0xba7c_4051_df1a542u64;
    let s = 0.04f32;
    let mut blobs: Vec<(String, Vec<u8>, u64, u64)> = Vec::with_capacity(DFLASH2_GPU_OPERANDS);
    blobs.push(("fc".into(), f32_bytes(&prng_vec(&mut seed, HIDDEN * TARGET_FEATURE_DIM, s)), HIDDEN as u64, TARGET_FEATURE_DIM as u64));
    blobs.push(("hnorm".into(), f32_bytes(&prng_vec(&mut seed, HIDDEN, 0.4).into_iter().map(|v| v + 1.0).collect::<Vec<_>>()), 1, HIDDEN as u64));
    blobs.push(("norm".into(), f32_bytes(&prng_vec(&mut seed, HIDDEN, 0.4).into_iter().map(|v| v + 1.0).collect::<Vec<_>>()), 1, HIDDEN as u64));
    blobs.push(("hproj".into(), f32_bytes(&prng_vec(&mut seed, SELECTOR_RANK * HIDDEN, s)), SELECTOR_RANK as u64, HIDDEN as u64));
    for l in 0..LAYERS {
        let p = |n: &str| format!("l{l}.{n}");
        blobs.push((p("an"), f32_bytes(&prng_vec(&mut seed, HIDDEN, 0.4).into_iter().map(|v| v + 1.0).collect::<Vec<_>>()), 1, HIDDEN as u64));
        blobs.push((p("ab"), f32_bytes(&prng_vec(&mut seed, 4 * HIDDEN, 0.5)), 1, (4 * HIDDEN) as u64));
        blobs.push((p("ak"), f32_bytes(&prng_vec(&mut seed, CONV_PROJ_DIM * HIDDEN, s)), CONV_PROJ_DIM as u64, HIDDEN as u64));
        blobs.push((p("q"), f32_bytes(&prng_vec(&mut seed, Q_DIM * HIDDEN, s)), Q_DIM as u64, HIDDEN as u64));
        blobs.push((p("k"), f32_bytes(&prng_vec(&mut seed, KV_DIM * HIDDEN, s)), KV_DIM as u64, HIDDEN as u64));
        blobs.push((p("v"), f32_bytes(&prng_vec(&mut seed, KV_DIM * HIDDEN, s)), KV_DIM as u64, HIDDEN as u64));
        blobs.push((p("o"), f32_bytes(&prng_vec(&mut seed, HIDDEN * Q_DIM, s)), HIDDEN as u64, Q_DIM as u64));
        blobs.push((p("qn"), f32_bytes(&prng_vec(&mut seed, HEAD_DIM, 0.4).into_iter().map(|v| v + 1.0).collect::<Vec<_>>()), 1, HEAD_DIM as u64));
        blobs.push((p("kn"), f32_bytes(&prng_vec(&mut seed, HEAD_DIM, 0.4).into_iter().map(|v| v + 1.0).collect::<Vec<_>>()), 1, HEAD_DIM as u64));
        blobs.push((p("fn"), f32_bytes(&prng_vec(&mut seed, HIDDEN, 0.4).into_iter().map(|v| v + 1.0).collect::<Vec<_>>()), 1, HIDDEN as u64));
        blobs.push((p("fb"), f32_bytes(&prng_vec(&mut seed, 4 * HIDDEN, 0.5)), 1, (4 * HIDDEN) as u64));
        blobs.push((p("fk"), f32_bytes(&prng_vec(&mut seed, CONV_PROJ_DIM * HIDDEN, s)), CONV_PROJ_DIM as u64, HIDDEN as u64));
        blobs.push((p("g"), f32_bytes(&prng_vec(&mut seed, INTERMEDIATE * HIDDEN, s)), INTERMEDIATE as u64, HIDDEN as u64));
        blobs.push((p("u"), f32_bytes(&prng_vec(&mut seed, INTERMEDIATE * HIDDEN, s)), INTERMEDIATE as u64, HIDDEN as u64));
        blobs.push((p("d"), f32_bytes(&prng_vec(&mut seed, HIDDEN * INTERMEDIATE, s)), HIDDEN as u64, INTERMEDIATE as u64));
    }
    let operands: Vec<Operand> = blobs
        .iter()
        .map(|(k, b, r, c)| Operand::bytes(k.clone(), b.as_slice(), GGML_F32, *r, *c))
        .collect();
    backend.dflash2_create(&operands).expect("dflash2_create");

    // Validation must fail before VRAM slots are configured.
    let dummy_slots = [
        DFlash2BatchSlot { slot: 0, start_pos: 0, block_size: 4 },
        DFlash2BatchSlot { slot: 1, start_pos: 0, block_size: 4 },
    ];
    assert!(backend.dflash2_validate_batch(&dummy_slots).is_err());

    backend.configure_vram_slots(4).expect("configure_vram_slots(4)");

    // Populate 4 distinct slots:
    //   slot 0: 9 rows at pos 0..9
    //   slot 1: 5 rows at pos 0..5 (left active & unsynced after extra ingest!)
    //   slot 2: empty ring at pos 0 (no committed context)
    //   slot 3: 7 rows wrapping across 2048 at pos 2045..2052
    let tap0 = prng_vec(&mut seed, 9 * TARGET_FEATURE_DIM, 0.5);
    let tap1a = prng_vec(&mut seed, 3 * TARGET_FEATURE_DIM, 0.5);
    let tap1b = prng_vec(&mut seed, 2 * TARGET_FEATURE_DIM, 0.5);
    let tap3 = prng_vec(&mut seed, 7 * TARGET_FEATURE_DIM, 0.5);

    backend.select_vram_slot(0).unwrap();
    backend.dflash2_ingest_host(&tap0, 0, 9).unwrap();

    backend.select_vram_slot(2).unwrap();
    backend.dflash2_reset(0).unwrap();

    backend.select_vram_slot(3).unwrap();
    backend.dflash2_reset(2045).unwrap();
    backend.dflash2_ingest_host(&tap3, 2045, 7).unwrap();

    // Leave slot 1 active and ingest into it WITHOUT switching away before calling dflash2_draft_batch!
    backend.select_vram_slot(1).unwrap();
    backend.dflash2_ingest_host(&tap1a, 0, 3).unwrap();
    backend.dflash2_ingest_host(&tap1b, 3, 2).unwrap();

    let small_vocab = 256usize;
    let lm_head = prng_vec(&mut seed, small_vocab * HIDDEN, 0.1);
    let lm_bytes = f32_bytes(&lm_head);
    let head_op = Operand::bytes("batch_lm_head", lm_bytes.as_slice(), GGML_F32, small_vocab as u64, HIDDEN as u64);

    // Invalid batch shapes must be rejected cleanly.
    assert!(backend.dflash2_validate_batch(&[DFlash2BatchSlot { slot: 0, start_pos: 9, block_size: 4 }]).is_err());
    assert!(backend.dflash2_validate_batch(&[
        DFlash2BatchSlot { slot: 0, start_pos: 9, block_size: 5 },
        DFlash2BatchSlot { slot: 1, start_pos: 5, block_size: 4 },
    ]).is_err());
    assert!(backend.dflash2_validate_batch(&[
        DFlash2BatchSlot { slot: 0, start_pos: 9, block_size: 4 },
        DFlash2BatchSlot { slot: 4, start_pos: 5, block_size: 4 },
    ]).is_err());
    assert!(backend.dflash2_validate_batch(&[
        DFlash2BatchSlot { slot: 0, start_pos: 9, block_size: 1 },
        DFlash2BatchSlot { slot: 1, start_pos: 5, block_size: 4 },
    ]).is_err());

    let cases: &[(&str, &[(u64, u64, u64)])] = &[
        ("4+4_unsynced_active", &[(0, 9, 4), (1, 5, 4)]),
        ("3+3+2_five_pairs", &[(0, 9, 3), (1, 5, 3), (2, 0, 2)]),
        ("5+3_wrap_five_pairs", &[(3, 2052, 5), (0, 9, 3)]),
        ("2+2+2+2_four_slots", &[(0, 9, 2), (1, 5, 2), (2, 0, 2), (3, 2052, 2)]),
    ];

    for &(label, spec) in cases {
        let slots: Vec<DFlash2BatchSlot> = spec
            .iter()
            .map(|&(slot, start_pos, block_size)| DFlash2BatchSlot { slot, start_pos, block_size })
            .collect();
        let total_rows: usize = spec.iter().map(|&(_, _, bs)| bs as usize).sum();
        let total_gamma = total_rows - spec.len();
        let noise = prng_vec(&mut seed, total_rows * HIDDEN, 0.5);

        // Run batched draft + head first (with slot 1 still active/unsynced on case 0!).
        let (batch_hproj_direct, batch_hidden) = backend.dflash2_draft_batch(&slots, &noise, true).unwrap();
        let batch_hidden = batch_hidden.unwrap();
        backend.dflash2_draft_batch_async(&slots, &noise).unwrap();
        let (batch_top_k, batch_hproj) = backend.dflash2_head_with_proj(&head_op, total_gamma, SELECTOR_TOP_K, None).unwrap();
        assert_eq!(batch_hproj_direct, batch_hproj, "{label}: sync vs async h_proj mismatch");

        // Compare each slot against fresh serial N=1 execution.
        let mut row_off = 0usize;
        let mut gamma_off = 0usize;
        for &(slot, start_pos, bs) in spec {
            let bs = bs as usize;
            let gamma = bs - 1;
            let slot_noise = &noise[row_off * HIDDEN..(row_off + bs) * HIDDEN];
            backend.select_vram_slot(slot as usize).unwrap();
            let (ser_hproj, ser_hidden) = backend.dflash2_draft(start_pos, bs, slot_noise, true).unwrap();
            let ser_hidden = ser_hidden.unwrap();
            let ser_top = backend.dflash2_head(&head_op, gamma, SELECTOR_TOP_K, None).unwrap();

            let b_hidden = &batch_hidden[gamma_off * HIDDEN..(gamma_off + gamma) * HIDDEN];
            let b_hproj = &batch_hproj[gamma_off * SELECTOR_RANK..(gamma_off + gamma) * SELECTOR_RANK];
            let (rel_h, max_h) = rel_l2(b_hidden, &ser_hidden);
            let (rel_p, max_p) = rel_l2(b_hproj, &ser_hproj);
            eprintln!("batch parity {label} slot={slot} bs={bs}: hidden rel_l2={rel_h:.3e} max={max_h:.3e} | h_proj rel_l2={rel_p:.3e} max={max_p:.3e}");
            assert!(rel_h < 1e-5, "{label} slot={slot} hidden rel_l2={rel_h}");
            assert!(rel_p < 1e-5, "{label} slot={slot} h_proj rel_l2={rel_p}");
            for g in 0..gamma {
                assert_eq!(batch_top_k[gamma_off + g].len(), SELECTOR_TOP_K);
                for k in 0..SELECTOR_TOP_K {
                    assert_eq!(
                        batch_top_k[gamma_off + g][k].1, ser_top[g][k].1,
                        "{label} slot={slot} row={g} rank={k} token mismatch"
                    );
                    assert!(
                        (batch_top_k[gamma_off + g][k].0 - ser_top[g][k].0).abs() < 1e-4,
                        "{label} slot={slot} row={g} rank={k} logit diff"
                    );
                }
            }
            row_off += bs;
            gamma_off += gamma;
        }
    }

    // Graph-replay verification: replay the EXACT same (4, 4) partition 4 times with rotated slots
    // and different start_pos, proving cached_graphs stays bounded, graph_replays increments, and
    // no stale ring pointers or positions leak across replays.
    let info_before = backend.info().unwrap();
    let graphs_before = info_before["cached_graphs"].as_u64().unwrap();
    let replays_before = info_before["graph_replays"].as_u64().unwrap();
    let replay_specs: [&[(u64, u64, u64)]; 4] = [
        &[(1, 5, 4), (3, 2052, 4)],
        &[(3, 2050, 4), (2, 0, 4)],
        &[(2, 3, 4), (0, 8, 4)],
        &[(0, 9, 4), (3, 2052, 4)],
    ];
    let mut replay_results = Vec::new();
    for spec in replay_specs {
        let slots: Vec<DFlash2BatchSlot> = spec
            .iter()
            .map(|&(slot, start_pos, block_size)| DFlash2BatchSlot { slot, start_pos, block_size })
            .collect();
        let noise = prng_vec(&mut seed, 8 * HIDDEN, 0.5);
        backend.dflash2_draft_batch_async(&slots, &noise).unwrap();
        let (top_k, h_proj) = backend.dflash2_head_with_proj(&head_op, 6, SELECTOR_TOP_K, None).unwrap();
        replay_results.push((spec, noise, top_k, h_proj));
    }
    let info_after = backend.info().unwrap();
    let graphs_after = info_after["cached_graphs"].as_u64().unwrap();
    let replays_after = info_after["graph_replays"].as_u64().unwrap();
    eprintln!(
        "batch graph replay check: cached_graphs {graphs_before}->{graphs_after}, graph_replays {replays_before}->{replays_after}"
    );
    if graphs_after > 0 {
        assert_eq!(graphs_after, graphs_before, "same (4,4) partition with rotated slots must not grow graph cache");
        assert!(
            replays_after >= replays_before + 4,
            "expected >= 4 graph replays for rotated (4,4) batches, got {}",
            replays_after - replays_before
        );
    }
    for (idx, (spec, noise, batch_top, batch_hproj)) in replay_results.into_iter().enumerate() {
        let mut row_off = 0usize;
        let mut gamma_off = 0usize;
        for &(slot, start_pos, bs) in spec {
            let bs = bs as usize;
            let gamma = bs - 1;
            backend.select_vram_slot(slot as usize).unwrap();
            let (ser_hproj, _) = backend.dflash2_draft(start_pos, bs, &noise[row_off * HIDDEN..(row_off + bs) * HIDDEN], false).unwrap();
            let ser_top = backend.dflash2_head(&head_op, gamma, SELECTOR_TOP_K, None).unwrap();
            let (rel_p, _) = rel_l2(&batch_hproj[gamma_off * SELECTOR_RANK..(gamma_off + gamma) * SELECTOR_RANK], &ser_hproj);
            assert!(rel_p < 1e-5, "replay #{idx} slot={slot} h_proj rel_l2={rel_p}");
            for g in 0..gamma {
                for k in 0..SELECTOR_TOP_K {
                    assert_eq!(batch_top[gamma_off + g][k].1, ser_top[g][k].1, "replay #{idx} slot={slot} token mismatch");
                }
            }
            row_off += bs;
            gamma_off += gamma;
        }
    }
}

#[test]
fn dflash2_real_q8_gguf_matches_dequantized_reference_and_benchmarks() {
    let Some(path) = [
        std::path::Path::new(r"C:\Development\gguf-models\Qwen3.8-Flash-Next\dflash2").join(FILE_NAME),
        std::path::Path::new("/server/gguf-models/Qwen3.8-Flash-Next-DFlash2").join(FILE_NAME),
    ]
    .into_iter()
    .find(|p| p.is_file()) else {
        eprintln!("skipping real DFlash2 GGUF test ({FILE_NAME} not present)");
        return;
    };
    let mut file = File::open(&path).unwrap();
    let header = straydog_gguf::inspect(&mut file).unwrap();
    dflash2::validate_header(&header).unwrap();
    let map = unsafe { Mmap::map(&file) }.unwrap();
    let by_name: HashMap<&str, &straydog_gguf::TensorInfo> =
        header.tensors.iter().map(|t| (t.name.as_str(), t)).collect();

    let mut backend = Backend::new(0, 2u64 << 30).expect("GPU device 0");
    backend.configure_gemm(8, true).expect("configure_gemm");
    let specs = dflash2::tensor_specs(&dflash2::QWEN38);
    let mut gpu_operands = Vec::with_capacity(DFLASH2_GPU_OPERANDS);
    for spec in &specs {
        if spec.role == TensorRole::CodebookBf16 {
            continue;
        }
        let info = by_name[spec.gguf_name.as_str()];
        let raw = &map[info.offset as usize..(info.offset + info.bytes) as usize];
        let (rows, cols) = match info.dimensions.as_slice() {
            [c] => (1, *c),
            [c, r] => (*r, *c),
            [c, k, s] => (1, c * k * s),
            other => panic!("unexpected dims {other:?}"),
        };
        gpu_operands.push(Operand::bytes(spec.gguf_name.clone(), raw, info.quant_type, rows, cols));
    }
    assert_eq!(gpu_operands.len(), DFLASH2_GPU_OPERANDS);
    backend.dflash2_create(&gpu_operands).expect("dflash2_create real Q8_0");
    let (used, _) = backend.memory().unwrap();
    eprintln!("real DFlash2 Q8_0 VRAM used: {:.2} MiB", used as f64 / (1024.0 * 1024.0));

    // Verify exact match against CPU reference decoded from the exact same Q8_0 GGUF tensors.
    let decode = |name: &str| -> Vec<f32> {
        let info = by_name[name];
        let raw = &map[info.offset as usize..(info.offset + info.bytes) as usize];
        let elems: usize = info.dimensions.iter().map(|&d| d as usize).product();
        let mut out = Vec::with_capacity(elems);
        formats::decode_into(info.quant_type, raw, &mut out).unwrap();
        out
    };
    let mut ref_layers = Vec::with_capacity(LAYERS);
    for l in 0..LAYERS {
        let n = |s: &str| format!("dflash.blk.{l}.{s}");
        ref_layers.push(RefLayer {
            attn_norm: decode(&n("attn_norm.weight")),
            attn_base: decode(&n("attn_conv.base_kernel")),
            attn_kproj: decode(&n("attn_conv.kernel_proj.weight")),
            q_proj: decode(&n("attn_q.weight")),
            k_proj: decode(&n("attn_k.weight")),
            v_proj: decode(&n("attn_v.weight")),
            o_proj: decode(&n("attn_output.weight")),
            q_norm: decode(&n("attn_q_norm.weight")),
            k_norm: decode(&n("attn_k_norm.weight")),
            ffn_norm: decode(&n("ffn_norm.weight")),
            ffn_base: decode(&n("ffn_conv.base_kernel")),
            ffn_kproj: decode(&n("ffn_conv.kernel_proj.weight")),
            gate_proj: decode(&n("ffn_gate.weight")),
            up_proj: decode(&n("ffn_up.weight")),
            down_proj: decode(&n("ffn_down.weight")),
        });
    }
    let ref_model = RefModel {
        fc: decode("dflash.fc.weight"),
        hidden_norm: decode("dflash.hidden_norm.weight"),
        norm: decode("dflash.norm.weight"),
        hidden_proj: decode("dflash.selector.hidden_proj.weight"),
        layers: ref_layers,
    };

    let mut seed = 0xfeed_face_cafe_beefu64;
    let ctx_len = 6usize;
    let ctx_tap = prng_vec(&mut seed, ctx_len * TARGET_FEATURE_DIM, 0.5);
    let noise = prng_vec(&mut seed, BLOCK_SIZE * HIDDEN, 0.5);

    backend.dflash2_ingest_host(&ctx_tap, 0, ctx_len).unwrap();
    let (gpu_hproj, gpu_hidden) = backend.dflash2_draft(ctx_len as u64, BLOCK_SIZE, &noise, true).unwrap();
    let gpu_hidden = gpu_hidden.unwrap();
    assert!(gpu_hidden.iter().all(|v| v.is_finite()));
    assert!(gpu_hproj.iter().all(|v| v.is_finite()));

    let (ref_hproj, ref_hidden) = ref_model.forward(&ctx_tap, 0, ctx_len, &noise, ctx_len, BLOCK_SIZE);
    let (rel_h, max_h) = rel_l2(&gpu_hidden, &ref_hidden);
    let (rel_p, max_p) = rel_l2(&gpu_hproj, &ref_hproj);
    eprintln!("real Q8_0 vs CPU dequant ref: hidden rel_l2={rel_h:.3e} max_abs={max_h:.3e} | h_proj rel_l2={rel_p:.3e} max_abs={max_p:.3e}");
    assert!(rel_h < 5e-3, "real Q8_0 hidden rel_l2 too high: {rel_h}");
    assert!(rel_p < 5e-3, "real Q8_0 h_proj rel_l2 too high: {rel_p}");

    // Verify real host-mapped BF16 CandidateSelector works with zero VRAM!
    let pred_info = by_name["dflash.selector.predecessor_codebook"];
    let succ_info = by_name["dflash.selector.successor_codebook"];
    let selector = CandidateSelector::new(
        &map[pred_info.offset as usize..(pred_info.offset + pred_info.bytes) as usize],
        &map[succ_info.offset as usize..(succ_info.offset + succ_info.bytes) as usize],
    ).unwrap();
    let dummy_top: Vec<Vec<(f32, u32)>> = (0..(BLOCK_SIZE - 1))
        .map(|p| (0..SELECTOR_TOP_K).map(|k| (10.0 - k as f32 * 0.2, (p * 100 + k + 10) as u32)).collect())
        .collect();
    let t_sel = Instant::now();
    let drafts = selector.select_greedy(100, &gpu_hproj, &dummy_top).unwrap();
    eprintln!("real host CandidateSelector (7x16): {:?} -> drafts={drafts:?}", t_sel.elapsed());
    assert_eq!(drafts.len(), BLOCK_SIZE - 1);

    // Quick latency measurement at 512 context rows (prefill ingest + draft forward).
    backend.dflash2_reset(0).unwrap();
    let prefill_tap = prng_vec(&mut seed, 512 * TARGET_FEATURE_DIM, 0.5);
    let t_ing = Instant::now();
    backend.dflash2_ingest_host(&prefill_tap, 0, 512).unwrap();
    eprintln!("real DFlash2 ingest 512 rows: {:.2} ms", t_ing.elapsed().as_secs_f64() * 1e3);
    // Warmup + 20 draft passes
    for _ in 0..3 {
        backend.dflash2_draft(512, BLOCK_SIZE, &noise, false).unwrap();
    }
    let t_draft = Instant::now();
    for _ in 0..20 {
        backend.dflash2_draft(512, BLOCK_SIZE, &noise, false).unwrap();
    }
    eprintln!(
        "real DFlash2 draft (block_size=8, ctx=512, 5 layers + hidden_proj): {:.3} ms/pass",
        t_draft.elapsed().as_secs_f64() * 1e3 / 20.0
    );

    // Also measure with wide_q8_decode (what Qwen3.8 Model::new enables on CUDA & RDNA4):
    backend.wide_q8_decode().expect("wide_q8_decode");
    backend.dflash2_reset(0).unwrap();
    backend.dflash2_ingest_host(&ctx_tap, 0, ctx_len).unwrap();
    let (q8_hproj, q8_hidden) = backend.dflash2_draft(ctx_len as u64, BLOCK_SIZE, &noise, true).unwrap();
    let (q8_rel_h, q8_max_h) = rel_l2(&q8_hidden.unwrap(), &ref_hidden);
    let (q8_rel_p, q8_max_p) = rel_l2(&q8_hproj, &ref_hproj);
    eprintln!("real Q8_0 + wide_q8_decode vs CPU ref: hidden rel_l2={q8_rel_h:.3e} max_abs={q8_max_h:.3e} | h_proj rel_l2={q8_rel_p:.3e} max_abs={q8_max_p:.3e}");
    assert!(q8_rel_h < 1.2e-1, "real Q8_0 + wide_q8_decode hidden rel_l2 too high: {q8_rel_h}");
    assert!(q8_rel_p < 1.2e-1, "real Q8_0 + wide_q8_decode h_proj rel_l2 too high: {q8_rel_p}");
    backend.dflash2_reset(0).unwrap();
    backend.dflash2_ingest_host(&prefill_tap, 0, 512).unwrap();
    for _ in 0..3 {
        backend.dflash2_draft(512, BLOCK_SIZE, &noise, false).unwrap();
    }
    let t_q8 = Instant::now();
    for _ in 0..20 {
        backend.dflash2_draft(512, BLOCK_SIZE, &noise, false).unwrap();
    }
    eprintln!(
        "real DFlash2 draft WITH wide_q8_decode (block_size=8, ctx=512): {:.3} ms/pass",
        t_q8.elapsed().as_secs_f64() * 1e3 / 20.0
    );

    // M5-A A/B benchmark & parity on real Q8_0 weights with wide_q8_decode (N=2, 3, 4):
    backend.configure_vram_slots(4).expect("configure_vram_slots(4) real Q8_0");
    for slot in 0..4 {
        backend.select_vram_slot(slot).unwrap();
        backend.dflash2_reset(0).unwrap();
        backend.dflash2_ingest_host(&prefill_tap, 0, 512).unwrap();
    }
    let ab_cases: &[(&str, &[(u64, u64, u64)])] = &[
        ("N=2 (4+4)", &[(0, 512, 4), (1, 512, 4)]),
        ("N=3 (3+3+2)", &[(0, 512, 3), (1, 512, 3), (2, 512, 2)]),
        ("N=4 (2+2+2+2)", &[(0, 512, 2), (1, 512, 2), (2, 512, 2), (3, 512, 2)]),
    ];
    for &(label, spec) in ab_cases {
        let slots: Vec<DFlash2BatchSlot> = spec
            .iter()
            .map(|&(slot, start_pos, block_size)| DFlash2BatchSlot { slot, start_pos, block_size })
            .collect();
        let total_rows: usize = spec.iter().map(|&(_, _, bs)| bs as usize).sum();
        let batch_noise = prng_vec(&mut seed, total_rows * HIDDEN, 0.5);

        // Parity check against serial on real Q8_0 weights.
        let (b_hproj, _) = backend.dflash2_draft_batch(&slots, &batch_noise, false).unwrap();
        let mut row_off = 0usize;
        let mut gamma_off = 0usize;
        for &(slot, start_pos, bs) in spec {
            let bs = bs as usize;
            let gamma = bs - 1;
            backend.select_vram_slot(slot as usize).unwrap();
            let (s_hproj, _) = backend.dflash2_draft(start_pos, bs, &batch_noise[row_off * HIDDEN..(row_off + bs) * HIDDEN], false).unwrap();
            let (rel_p, _) = rel_l2(&b_hproj[gamma_off * SELECTOR_RANK..(gamma_off + gamma) * SELECTOR_RANK], &s_hproj);
            assert!(rel_p < 1e-4, "real Q8_0 {label} slot={slot} h_proj rel_l2={rel_p}");
            row_off += bs;
            gamma_off += gamma;
        }

        // Warmup + timed serial vs batched (20 rounds each).
        for _ in 0..3 {
            let mut off = 0usize;
            for &(slot, start_pos, bs) in spec {
                let bs = bs as usize;
                backend.select_vram_slot(slot as usize).unwrap();
                backend.dflash2_draft(start_pos, bs, &batch_noise[off * HIDDEN..(off + bs) * HIDDEN], false).unwrap();
                off += bs;
            }
            backend.dflash2_draft_batch(&slots, &batch_noise, false).unwrap();
        }
        let t_ser = Instant::now();
        for _ in 0..20 {
            let mut off = 0usize;
            for &(slot, start_pos, bs) in spec {
                let bs = bs as usize;
                backend.select_vram_slot(slot as usize).unwrap();
                backend.dflash2_draft(start_pos, bs, &batch_noise[off * HIDDEN..(off + bs) * HIDDEN], false).unwrap();
                off += bs;
            }
        }
        let ser_ms = t_ser.elapsed().as_secs_f64() * 1e3 / 20.0;
        let t_bat = Instant::now();
        for _ in 0..20 {
            backend.dflash2_draft_batch(&slots, &batch_noise, false).unwrap();
        }
        let bat_ms = t_bat.elapsed().as_secs_f64() * 1e3 / 20.0;
        eprintln!(
            "real Q8_0 A/B {label} (ctx=512): serial={ser_ms:.3} ms vs batch={bat_ms:.3} ms ({:.2}x speedup)",
            ser_ms / bat_ms
        );
    }
}

fn f32_to_f16_bits(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let mant = bits & 0x007f_ffff;
    if exp == 0xff {
        return sign | 0x7c00 | if mant != 0 { 0x0200 } else { 0 };
    }
    let e = exp - 127 + 15;
    if e >= 31 {
        return sign | 0x7c00;
    }
    if e <= 0 {
        return sign;
    }
    sign | ((e as u16) << 10) | ((mant >> 13) as u16)
}

fn quantize_q8_0_bytes(w: &[f32]) -> Vec<u8> {
    assert_eq!(w.len() % 32, 0);
    let blocks = w.len() / 32;
    let mut out = Vec::with_capacity(blocks * 34);
    for blk in w.chunks_exact(32) {
        let mut amax = 0.0f32;
        for &v in blk {
            amax = amax.max(v.abs());
        }
        let d = amax / 127.0;
        let inv = if amax > 0.0 { 127.0 / amax } else { 0.0 };
        out.extend_from_slice(&f32_to_f16_bits(d).to_le_bytes());
        for &v in blk {
            let q = (v * inv).round().clamp(-127.0, 127.0) as i8;
            out.push(q as u8);
        }
    }
    out
}

#[test]
fn dflash2_q8_soa16_wide_parity_and_expand() {
    let mut backend = Backend::new(0, 3u64 << 30).expect("GPU device 0");
    backend.set_shape(straydog_engine::shape::QWEN4).expect("set_shape QWEN4");
    backend.wide_q8_decode().expect("wide_q8_decode");
    let dr = &dflash2::QWEN4;
    let hidden = dr.hidden;
    let inter = dr.intermediate;
    let q_dim = dr.q_dim();
    let kv_dim = dr.kv_dim();
    let conv_proj = dr.conv_proj_dim();
    let feat_dim = dr.target_feature_dim();
    let mut seed = 0x50a1_6c80_df1a542u64;
    let s = 0.04f32;
    let mut blobs: Vec<(String, Vec<u8>, u32, u64, u64)> = Vec::with_capacity(DFLASH2_GPU_OPERANDS);
    blobs.push(("fc".into(), quantize_q8_0_bytes(&prng_vec(&mut seed, hidden * feat_dim, s)), GGML_Q8_0, hidden as u64, feat_dim as u64));
    blobs.push(("hnorm".into(), f32_bytes(&prng_vec(&mut seed, hidden, 0.4).into_iter().map(|v| v + 1.0).collect::<Vec<_>>()), GGML_F32, 1, hidden as u64));
    blobs.push(("norm".into(), f32_bytes(&prng_vec(&mut seed, hidden, 0.4).into_iter().map(|v| v + 1.0).collect::<Vec<_>>()), GGML_F32, 1, hidden as u64));
    blobs.push(("hproj".into(), quantize_q8_0_bytes(&prng_vec(&mut seed, SELECTOR_RANK * hidden, s)), GGML_Q8_0, SELECTOR_RANK as u64, hidden as u64));
    for l in 0..LAYERS {
        let p = |n: &str| format!("l{l}.{n}");
        blobs.push((p("an"), f32_bytes(&prng_vec(&mut seed, hidden, 0.4).into_iter().map(|v| v + 1.0).collect::<Vec<_>>()), GGML_F32, 1, hidden as u64));
        blobs.push((p("ab"), f32_bytes(&prng_vec(&mut seed, 4 * hidden, 0.5)), GGML_F32, 1, (4 * hidden) as u64));
        blobs.push((p("ak"), quantize_q8_0_bytes(&prng_vec(&mut seed, conv_proj * hidden, s)), GGML_Q8_0, conv_proj as u64, hidden as u64));
        blobs.push((p("q"), quantize_q8_0_bytes(&prng_vec(&mut seed, q_dim * hidden, s)), GGML_Q8_0, q_dim as u64, hidden as u64));
        blobs.push((p("k"), quantize_q8_0_bytes(&prng_vec(&mut seed, kv_dim * hidden, s)), GGML_Q8_0, kv_dim as u64, hidden as u64));
        blobs.push((p("v"), quantize_q8_0_bytes(&prng_vec(&mut seed, kv_dim * hidden, s)), GGML_Q8_0, kv_dim as u64, hidden as u64));
        blobs.push((p("o"), quantize_q8_0_bytes(&prng_vec(&mut seed, hidden * q_dim, s)), GGML_Q8_0, hidden as u64, q_dim as u64));
        blobs.push((p("qn"), f32_bytes(&prng_vec(&mut seed, HEAD_DIM, 0.4).into_iter().map(|v| v + 1.0).collect::<Vec<_>>()), GGML_F32, 1, HEAD_DIM as u64));
        blobs.push((p("kn"), f32_bytes(&prng_vec(&mut seed, HEAD_DIM, 0.4).into_iter().map(|v| v + 1.0).collect::<Vec<_>>()), GGML_F32, 1, HEAD_DIM as u64));
        blobs.push((p("fn"), f32_bytes(&prng_vec(&mut seed, hidden, 0.4).into_iter().map(|v| v + 1.0).collect::<Vec<_>>()), GGML_F32, 1, hidden as u64));
        blobs.push((p("fb"), f32_bytes(&prng_vec(&mut seed, 4 * hidden, 0.5)), GGML_F32, 1, (4 * hidden) as u64));
        blobs.push((p("fk"), quantize_q8_0_bytes(&prng_vec(&mut seed, conv_proj * hidden, s)), GGML_Q8_0, conv_proj as u64, hidden as u64));
        blobs.push((p("g"), quantize_q8_0_bytes(&prng_vec(&mut seed, inter * hidden, s)), GGML_Q8_0, inter as u64, hidden as u64));
        blobs.push((p("u"), quantize_q8_0_bytes(&prng_vec(&mut seed, inter * hidden, s)), GGML_Q8_0, inter as u64, hidden as u64));
        blobs.push((p("d"), quantize_q8_0_bytes(&prng_vec(&mut seed, hidden * inter, s)), GGML_Q8_0, hidden as u64, inter as u64));
    }
    let operands: Vec<Operand> = blobs
        .iter()
        .map(|(k, b, kind, r, c)| Operand::bytes(k.clone(), b.as_slice(), *kind, *r, *c))
        .collect();
    backend.dflash2_create(&operands).expect("dflash2_create Q8_0");
    backend.configure_vram_slots(8).expect("configure_vram_slots(8)");

    // 1. Verify layout=2 prefill expand (hipblasGemmEx >= gemm_min_batch) agrees with chunked WMMA/sdot4 ingest
    // directly on the resulting KV ring (pre-softmax) as well as end-to-end draft output.
    let prefill_rows = 128usize;
    let prefill_tap = prng_vec(&mut seed, prefill_rows * feat_dim, 0.5);
    backend.select_vram_slot(0).unwrap();
    backend.dflash2_reset(0).unwrap();
    backend.dflash2_ingest_host(&prefill_tap, 0, prefill_rows).unwrap();
    let ring0 = backend.dflash2_save_ring().unwrap();
    backend.select_vram_slot(1).unwrap();
    backend.dflash2_reset(0).unwrap();
    for chunk_start in (0..prefill_rows).step_by(16) {
        let slice = &prefill_tap[chunk_start * feat_dim..(chunk_start + 16) * feat_dim];
        backend.dflash2_ingest_host(slice, chunk_start as u64, 16).unwrap();
    }
    let ring1 = backend.dflash2_save_ring().unwrap();
    assert_eq!(ring0.data.len(), ring1.data.len());
    let f16_to_f32 = |b: &[u8]| -> Vec<f32> {
        b.chunks_exact(2)
            .map(|c| {
                let bits = u16::from_le_bytes([c[0], c[1]]);
                let sign = ((bits & 0x8000) as u32) << 16;
                let exp = ((bits >> 10) & 0x1f) as i32;
                let mant = (bits & 0x03ff) as u32;
                let fbits = if exp == 0 {
                    sign
                } else if exp == 31 {
                    sign | 0x7f80_0000 | (mant << 13)
                } else {
                    sign | (((exp - 15 + 127) as u32) << 23) | (mant << 13)
                };
                f32::from_bits(fbits)
            })
            .collect()
    };
    let (ring_rel, ring_max) = rel_l2(&f16_to_f32(&ring0.data), &f16_to_f32(&ring1.data));
    eprintln!("Q8_0 layout=2 prefill expand vs chunked ingest KV ring: rel_l2={ring_rel:.3e} max_abs={ring_max:.3e}");
    assert!(ring_rel < 1.5e-2, "expand KV ring rel_l2 too high: {ring_rel}");
    let probe_noise = prng_vec(&mut seed, BLOCK_SIZE * hidden, 0.5);
    backend.select_vram_slot(0).unwrap();
    let (h0, hid0) = backend.dflash2_draft(prefill_rows as u64, BLOCK_SIZE, &probe_noise, true).unwrap();
    backend.select_vram_slot(1).unwrap();
    let (h1, hid1) = backend.dflash2_draft(prefill_rows as u64, BLOCK_SIZE, &probe_noise, true).unwrap();
    let (exp_rel_p, _) = rel_l2(&h0, &h1);
    let (exp_rel_h, _) = rel_l2(&hid0.unwrap(), &hid1.unwrap());
    eprintln!("Q8_0 layout=2 prefill expand vs chunked ingest draft: hidden rel_l2={exp_rel_h:.3e}, h_proj rel_l2={exp_rel_p:.3e}");
    assert!(exp_rel_h < 1e-1, "expand hidden rel_l2 too high: {exp_rel_h}");
    assert!(exp_rel_p < 1e-1, "expand h_proj rel_l2 too high: {exp_rel_p}");

    // Populate slots 2..8 with distinct small contexts.
    let mut slot_pos = [prefill_rows as u64; 8];
    for slot in 2..8usize {
        let rows = 4 + slot;
        let tap = prng_vec(&mut seed, rows * feat_dim, 0.5);
        backend.select_vram_slot(slot).unwrap();
        backend.dflash2_reset(0).unwrap();
        backend.dflash2_ingest_host(&tap, 0, rows).unwrap();
        slot_pos[slot] = rows as u64;
    }

    // 2. Verify wide batched WMMA (V = 9, 16, 17, 24, 33, 64 across all B_pad buckets including partial M-tile 24)
    // matches serial V <= 8 sdot4 bit-for-bit (0-ULP on HIP RDNA4).
    let wide_cases: &[(&str, &[(usize, usize)])] = &[
        ("V9_bpad16", &[(0, 5), (2, 4)]),
        ("V16_bpad16", &[(0, 8), (3, 8)]),
        ("V17_bpad24_partial_mtile", &[(0, 6), (2, 6), (4, 5)]),
        ("V24_bpad24_partial_mtile", &[(0, 8), (2, 8), (5, 8)]),
        ("V33_bpad48", &[(0, 7), (2, 7), (3, 7), (4, 6), (6, 6)]),
        ("V64_bpad64_full", &[(0, 8), (1, 8), (2, 8), (3, 8), (4, 8), (5, 8), (6, 8), (7, 8)]),
    ];
    for &(label, spec) in wide_cases {
        let slots: Vec<DFlash2BatchSlot> = spec
            .iter()
            .map(|&(slot, bs)| DFlash2BatchSlot {
                slot: slot as u64,
                start_pos: slot_pos[slot],
                block_size: bs as u64,
            })
            .collect();
        let total_rows: usize = spec.iter().map(|&(_, bs)| bs).sum();
        let noise = prng_vec(&mut seed, total_rows * hidden, 0.5);
        let (b_hproj, b_hidden) = backend.dflash2_draft_batch(&slots, &noise, true).unwrap();
        let b_hidden = b_hidden.unwrap();
        let mut row_off = 0usize;
        let mut gamma_off = 0usize;
        for &(slot, bs) in spec {
            let gamma = bs - 1;
            backend.select_vram_slot(slot).unwrap();
            let (s_hproj, s_hidden) = backend
                .dflash2_draft(slot_pos[slot], bs, &noise[row_off * hidden..(row_off + bs) * hidden], true)
                .unwrap();
            let s_hidden = s_hidden.unwrap();
            let bh = &b_hidden[gamma_off * hidden..(gamma_off + gamma) * hidden];
            let bp = &b_hproj[gamma_off * SELECTOR_RANK..(gamma_off + gamma) * SELECTOR_RANK];
            let h_diff = bh.iter().zip(s_hidden.iter()).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
            let p_diff = bp.iter().zip(s_hproj.iter()).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
            let (rel_h, _) = rel_l2(bh, &s_hidden);
            let (rel_p, _) = rel_l2(bp, &s_hproj);
            assert!(
                rel_h < 1e-5 && rel_p < 1e-5,
                "{label} slot={slot} mismatch: h_diff={h_diff} rel_h={rel_h:.3e}, p_diff={p_diff} rel_p={rel_p:.3e}"
            );
            #[cfg(feature = "hip")]
            assert_eq!(
                (h_diff, p_diff),
                (0, 0),
                "{label} slot={slot} expected 0-ULP parity between V<=8 sdot4 and V>8 WMMA"
            );
            row_off += bs;
            gamma_off += gamma;
        }
        eprintln!("PASS Q8_0 SoA16 wide parity {label} (total_rows={total_rows})");
    }
}
