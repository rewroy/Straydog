//! GPU vs exact F32 CPU reference tests for all NemoChonk GPU kernels (`gpu/nemochonk.cu`).

use std::ffi::c_void;

use crate::gpu::Backend;
use crate::ops::Buffer;

fn det_vec(seed: u64, n: usize, scale: f32) -> Vec<f32> {
    let mut s = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    (0..n)
        .map(|_| {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let u = ((s >> 33) as u32) as f32 / (u32::MAX as f32 * 0.5) - 1.0;
            u * scale
        })
        .collect()
}

fn max_rel_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(x, y)| (x - y).abs() / y.abs().max(1.0)).fold(0.0f32, f32::max)
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max)
}

fn upload_f32(gpu: &mut Backend, data: &[f32]) -> Buffer {
    let buf = gpu.buffer((data.len() * 4) as u64).unwrap();
    gpu.write_buffer(&buf, 0, data).unwrap();
    buf
}

fn upload_i32(gpu: &mut Backend, data: &[i32]) -> Buffer {
    let buf = gpu.buffer((data.len() * 4) as u64).unwrap();
    gpu.write_buffer(&buf, 0, data).unwrap();
    buf
}

fn read_f32(gpu: &mut Backend, buf: &Buffer, n: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; n];
    gpu.read_buffer(buf, 0, &mut out).unwrap();
    out
}

fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

fn softplus(x: f32) -> f32 {
    x.max(0.0) + (-x.abs()).exp().ln_1p()
}

fn clamped_relu2(x: f32, clamp: f32) -> f32 {
    if x <= 0.0 {
        return 0.0;
    }
    let v = if clamp > 0.0 { clamp * (x / clamp).tanh() } else { x };
    v * v
}

fn decode_mxfp4_row(row_bytes: &[u8], cols: usize) -> Vec<f32> {
    const TABLE: [f32; 16] = [
        0.0, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 0.0, -1.0, -2.0, -3.0, -4.0, -6.0, -8.0, -12.0,
    ];
    let mut out = vec![0.0f32; cols];
    for blk in 0..(cols / 32) {
        let b = &row_bytes[blk * 17..(blk + 1) * 17];
        let e = b[0] as u32;
        let scale = f32::from_bits(if e < 2 { 0x0020_0000u32 << e } else { (e - 1) << 23 });
        for i in 0..16 {
            let byte = b[1 + i];
            out[blk * 32 + i] = TABLE[(byte & 15) as usize] * scale;
            out[blk * 32 + i + 16] = TABLE[(byte >> 4) as usize] * scale;
        }
    }
    out
}

fn make_mxfp4_matrix(seed: u64, rows: usize, cols: usize) -> (Vec<u8>, Vec<f32>) {
    assert_eq!(cols % 32, 0);
    let rb = (cols / 32) * 17;
    let mut raw = vec![0u8; rows * rb];
    let mut s = seed.wrapping_mul(2862933555777941757).wrapping_add(3037000493);
    for r in 0..rows {
        for blk in 0..(cols / 32) {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
            let off = r * rb + blk * 17;
            // Reasonable exponent around 2^-5..2^-2 (e = 123..126) so sums stay well-scaled.
            raw[off] = 123 + ((s >> 40) % 4) as u8;
            for i in 0..16 {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
                raw[off + 1 + i] = (s >> 32) as u8;
            }
        }
    }
    let mut decoded = Vec::with_capacity(rows * cols);
    for r in 0..rows {
        decoded.extend(decode_mxfp4_row(&raw[r * rb..(r + 1) * rb], cols));
    }
    (raw, decoded)
}

#[test]
fn nemo_hc_layernorm_and_relu2_match_cpu() {
    let mut gpu = Backend::new(0, 256 << 20).expect("GPU device 0 required");
    let rows = 5usize;
    let width = 3072usize;
    let eps = 1e-5f32;

    let streams = det_vec(1, rows * 3 * width, 1.0);
    let w0 = vec![0.4f32, -0.3, 0.9];
    let norm0 = det_vec(2, width, 1.2);
    let w1 = vec![-0.2f32, 0.7, 0.5];
    let norm1 = det_vec(3, width, 1.1);
    let mix = vec![0.8f32, 0.1, -0.05, 0.02, 0.9, 0.08, -0.03, 0.04, 0.95];
    let ww = vec![0.5f32, -0.25, 0.75];
    let update = det_vec(4, rows * width, 0.8);

    // CPU reference for hc_read
    let mut ref0 = vec![0.0f32; rows * width];
    let mut ref1 = vec![0.0f32; rows * width];
    for r in 0..rows {
        for (w, norm, out) in [(&w0, &norm0, &mut ref0), (&w1, &norm1, &mut ref1)] {
            let mut ss = 0.0f32;
            for c in 0..width {
                let u = w[0] * streams[(r * 3 + 0) * width + c]
                    + w[1] * streams[(r * 3 + 1) * width + c]
                    + w[2] * streams[(r * 3 + 2) * width + c];
                out[r * width + c] = u;
                ss += u * u;
            }
            let inv = 1.0 / (ss / width as f32 + eps).sqrt();
            for c in 0..width {
                out[r * width + c] *= inv * norm[c];
            }
        }
    }

    let d_streams = upload_f32(&mut gpu, &streams);
    let d_w0 = upload_f32(&mut gpu, &w0);
    let d_norm0 = upload_f32(&mut gpu, &norm0);
    let d_w1 = upload_f32(&mut gpu, &w1);
    let d_norm1 = upload_f32(&mut gpu, &norm1);
    let d_out0 = gpu.buffer((rows * width * 4) as u64).unwrap();
    let d_out1 = gpu.buffer((rows * width * 4) as u64).unwrap();

    gpu.nemo_hc_read(
        d_streams.base(),
        rows as u64,
        width as u64,
        d_w0.base(),
        d_norm0.base(),
        d_out0.base(),
        Some((d_w1.base(), d_norm1.base(), d_out1.base())),
        eps,
    )
    .unwrap();

    let got0 = read_f32(&mut gpu, &d_out0, rows * width);
    let got1 = read_f32(&mut gpu, &d_out1, rows * width);
    assert!(max_abs_diff(&got0, &ref0) < 1e-5, "hc_read out0 err={}", max_abs_diff(&got0, &ref0));
    assert!(max_abs_diff(&got1, &ref1) < 1e-5, "hc_read out1 err={}", max_abs_diff(&got1, &ref1));

    // hc_write
    let mut ref_streams = streams.clone();
    for r in 0..rows {
        for c in 0..width {
            let x0 = streams[(r * 3 + 0) * width + c];
            let x1 = streams[(r * 3 + 1) * width + c];
            let x2 = streams[(r * 3 + 2) * width + c];
            let u = update[r * width + c];
            for o in 0..3 {
                ref_streams[(r * 3 + o) * width + c] =
                    mix[o * 3] * x0 + mix[o * 3 + 1] * x1 + mix[o * 3 + 2] * x2 + ww[o] * u;
            }
        }
    }
    let d_mix = upload_f32(&mut gpu, &mix);
    let d_ww = upload_f32(&mut gpu, &ww);
    let d_upd = upload_f32(&mut gpu, &update);
    gpu.nemo_hc_write(d_streams.base(), rows as u64, width as u64, d_mix.base(), d_ww.base(), d_upd.base())
        .unwrap();
    let got_streams = read_f32(&mut gpu, &d_streams, rows * 3 * width);
    assert!(max_abs_diff(&got_streams, &ref_streams) < 1e-5);

    // LayerNorm with mean + weight + bias (eps = 1e-6)
    let ln_w = det_vec(5, width, 1.0);
    let ln_b = det_vec(6, width, 0.5);
    let mut ref_ln = vec![0.0f32; rows * width];
    for r in 0..rows {
        let slice = &update[r * width..(r + 1) * width];
        let mean = slice.iter().sum::<f32>() / width as f32;
        let var = slice.iter().map(|x| (x - mean) * (x - mean)).sum::<f32>() / width as f32;
        let inv = 1.0 / (var + 1e-6f32).sqrt();
        for c in 0..width {
            ref_ln[r * width + c] = (slice[c] - mean) * inv * ln_w[c] + ln_b[c];
        }
    }
    let d_ln_w = upload_f32(&mut gpu, &ln_w);
    let d_ln_b = upload_f32(&mut gpu, &ln_b);
    let d_ln_out = gpu.buffer((rows * width * 4) as u64).unwrap();
    gpu.nemo_layernorm(
        d_upd.base(),
        Some(d_ln_w.base()),
        Some(d_ln_b.base()),
        rows as u64,
        width as u64,
        1e-6,
        d_ln_out.base(),
    )
    .unwrap();
    let got_ln = read_f32(&mut gpu, &d_ln_out, rows * width);
    assert!(max_abs_diff(&got_ln, &ref_ln) < 1e-5);

    // Clamped squared-ReLU
    let relu_in: Vec<f32> = (-40..=40).map(|i| i as f32 * 0.75).collect();
    let relu_ref: Vec<f32> = relu_in.iter().map(|&x| clamped_relu2(x, 16.0)).collect();
    let d_ri = upload_f32(&mut gpu, &relu_in);
    let d_ro = gpu.buffer((relu_in.len() * 4) as u64).unwrap();
    gpu.nemo_clamped_relu2(d_ri.base(), relu_in.len() as u64, 16.0, d_ro.base()).unwrap();
    let got_ro = read_f32(&mut gpu, &d_ro, relu_in.len());
    assert!(max_abs_diff(&got_ro, &relu_ref) < 1e-4);
}

#[test]
fn nemo_gdp_decode_and_chunked_prefill_match_cpu() {
    let mut gpu = Backend::new(0, 512 << 20).expect("GPU device 0 required");
    let heads = 6usize;
    let steps = 25usize; // 75 virtual substeps = 5 chunks of 16!
    let d = 128usize;
    let v = 64usize;
    let r = 3usize;
    let channels = heads * (d + r * (d + v));
    let decay_min = -10.0f32;
    let l2_eps = 1e-6f32;
    let rms_eps = 1e-5f32;

    let qkv_raw = det_vec(10, steps * channels, 0.4);
    let init_hist = det_vec(11, 3 * channels, 0.3);
    let taps = det_vec(12, channels * 4, 0.35);
    let gate = det_vec(13, steps * heads * v, 0.8);
    let alpha = det_vec(14, steps * heads, 0.6);
    let beta = det_vec(15, steps * r * heads, 0.7);
    let dt_bias = det_vec(16, heads, 0.5);
    let ssm_a: Vec<f32> = det_vec(17, heads, 0.5).into_iter().map(|x| -x.abs() - 0.1).collect();
    let ssm_norm = det_vec(18, heads * v, 1.0);
    let init_state = det_vec(19, heads * d * v, 0.2);

    // Exact F32 CPU reference
    let mut cpu_hist = init_hist.clone();
    let mut cpu_state = init_state.clone();
    let mut cpu_out = vec![0.0f32; steps * heads * v];
    for step in 0..steps {
        let mut mixed = vec![0.0f32; channels];
        for c in 0..channels {
            let x = qkv_raw[step * channels + c];
            let sum = cpu_hist[0 * channels + c] * taps[c * 4]
                + cpu_hist[1 * channels + c] * taps[c * 4 + 1]
                + cpu_hist[2 * channels + c] * taps[c * 4 + 2]
                + x * taps[c * 4 + 3];
            cpu_hist[0 * channels + c] = cpu_hist[1 * channels + c];
            cpu_hist[1 * channels + c] = cpu_hist[2 * channels + c];
            cpu_hist[2 * channels + c] = x;
            mixed[c] = silu(sum);
        }
        let k_off = heads * d;
        let v_off = heads * d * (1 + r);
        for h in 0..heads {
            let q_slice = &mixed[h * d..(h + 1) * d];
            let q_ss: f32 = q_slice.iter().map(|x| x * x).sum();
            let q_inv = 1.0 / (q_ss + l2_eps).sqrt() / (d as f32).sqrt();
            let q_norm: Vec<f32> = q_slice.iter().map(|&x| x * q_inv).collect();

            let mut g_val = softplus(alpha[step * heads + h] + dt_bias[h]) * ssm_a[h];
            if decay_min < 0.0 {
                g_val = g_val.clamp(decay_min, 0.0);
            }
            let decay0 = g_val.exp();

            let st = &mut cpu_state[h * d * v..(h + 1) * d * v];
            for sub in 0..r {
                let k_slice = &mixed[k_off + (sub * heads + h) * d..k_off + (sub * heads + h + 1) * d];
                let k_ss: f32 = k_slice.iter().map(|x| x * x).sum();
                let k_inv = 1.0 / (k_ss + l2_eps).sqrt();
                let k_norm: Vec<f32> = k_slice.iter().map(|&x| x * k_inv).collect();
                let v_slice = &mixed[v_off + (sub * heads + h) * v..v_off + (sub * heads + h + 1) * v];
                let b_val = sigmoid(beta[(step * r + sub) * heads + h]);
                let dec = if sub == 0 { decay0 } else { 1.0 };

                for col in 0..v {
                    let mut pred = 0.0f32;
                    for i in 0..d {
                        st[i * v + col] *= dec;
                        pred += st[i * v + col] * k_norm[i];
                    }
                    let corr = (v_slice[col] - pred) * b_val;
                    for i in 0..d {
                        st[i * v + col] += k_norm[i] * corr;
                    }
                }
            }
            let mut gated = vec![0.0f32; v];
            let mut ss = 0.0f32;
            for col in 0..v {
                let mut raw = 0.0f32;
                for i in 0..d {
                    raw += st[i * v + col] * q_norm[i];
                }
                let g_out = raw * silu(gate[(step * heads + h) * v + col]);
                gated[col] = g_out;
                ss += g_out * g_out;
            }
            let inv = 1.0 / (ss / v as f32 + rms_eps).sqrt();
            for col in 0..v {
                cpu_out[(step * heads + h) * v + col] = gated[col] * inv * ssm_norm[h * v + col];
            }
        }
    }

    let d_taps = upload_f32(&mut gpu, &taps);
    let d_dt = upload_f32(&mut gpu, &dt_bias);
    let d_a = upload_f32(&mut gpu, &ssm_a);
    let d_norm = upload_f32(&mut gpu, &ssm_norm);

    // Path A: chunked prefill (all 25 steps at once)
    let d_qkv_p = upload_f32(&mut gpu, &qkv_raw);
    let d_hist_p = upload_f32(&mut gpu, &init_hist);
    let d_gate_p = upload_f32(&mut gpu, &gate);
    let d_alpha_p = upload_f32(&mut gpu, &alpha);
    let d_beta_p = upload_f32(&mut gpu, &beta);
    let d_state_p = upload_f32(&mut gpu, &init_state);
    let d_out_p = gpu.buffer((steps * heads * v * 4) as u64).unwrap();
    let scratch_bytes = Backend::nemo_gdp_scratch_bytes(heads as u64, steps as u64);
    let d_scratch = gpu.buffer(scratch_bytes).unwrap();
    gpu.nemo_gdp(
        d_qkv_p.base(),
        d_hist_p.base(),
        d_taps.base(),
        d_gate_p.base(),
        d_alpha_p.base(),
        d_beta_p.base(),
        d_dt.base(),
        d_a.base(),
        d_norm.base(),
        d_state_p.base(),
        heads as u64,
        steps as u64,
        decay_min,
        l2_eps,
        rms_eps,
        Some(&d_scratch),
        d_out_p.base(),
    )
    .unwrap();
    let got_out_p = read_f32(&mut gpu, &d_out_p, steps * heads * v);
    let got_state_p = read_f32(&mut gpu, &d_state_p, heads * d * v);
    let got_hist_p = read_f32(&mut gpu, &d_hist_p, 3 * channels);
    let err_p_out = max_abs_diff(&got_out_p, &cpu_out);
    let err_p_st = max_abs_diff(&got_state_p, &cpu_state);
    let err_p_h = max_abs_diff(&got_hist_p, &cpu_hist);
    assert!(err_p_out < 1e-4, "prefill gdp out err={err_p_out}");
    assert!(err_p_st < 1e-4, "prefill gdp state err={err_p_st}");
    assert!(err_p_h < 1e-6, "prefill gdp hist err={err_p_h}");

    // Path B: decode 5 tokens at a time (5 calls x 5 steps)
    let d_hist_d = upload_f32(&mut gpu, &init_hist);
    let d_state_d = upload_f32(&mut gpu, &init_state);
    let mut got_out_d = Vec::with_capacity(steps * heads * v);
    for chunk in 0..5 {
        let s0 = chunk * 5;
        let dq = upload_f32(&mut gpu, &qkv_raw[s0 * channels..(s0 + 5) * channels]);
        let dg = upload_f32(&mut gpu, &gate[s0 * heads * v..(s0 + 5) * heads * v]);
        let da = upload_f32(&mut gpu, &alpha[s0 * heads..(s0 + 5) * heads]);
        let db = upload_f32(&mut gpu, &beta[s0 * r * heads..(s0 + 5) * r * heads]);
        let dout = gpu.buffer((5 * heads * v * 4) as u64).unwrap();
        gpu.nemo_gdp(
            dq.base(),
            d_hist_d.base(),
            d_taps.base(),
            dg.base(),
            da.base(),
            db.base(),
            d_dt.base(),
            d_a.base(),
            d_norm.base(),
            d_state_d.base(),
            heads as u64,
            5,
            decay_min,
            l2_eps,
            rms_eps,
            None,
            dout.base(),
        )
        .unwrap();
        got_out_d.extend(read_f32(&mut gpu, &dout, 5 * heads * v));
    }
    let got_state_d = read_f32(&mut gpu, &d_state_d, heads * d * v);
    let got_hist_d = read_f32(&mut gpu, &d_hist_d, 3 * channels);
    assert!(max_abs_diff(&got_out_d, &cpu_out) < 1e-4, "decode gdp out err={}", max_abs_diff(&got_out_d, &cpu_out));
    assert!(max_abs_diff(&got_state_d, &cpu_state) < 1e-4, "decode gdp state err={}", max_abs_diff(&got_state_d, &cpu_state));
    assert!(max_abs_diff(&got_hist_d, &cpu_hist) < 1e-6);
}

#[test]
fn nemo_mqa_dense_and_sparse_match_cpu() {
    let mut gpu = Backend::new(0, 512 << 20).expect("GPU device 0 required");
    let heads = 16usize;
    let dim = 256usize;
    let idx_dim = 128usize;
    let idx_heads = 4usize;
    let scale = 1.0f32 / (dim as f32).sqrt();
    let seq = 2200usize;
    let top_k = 2048usize;

    let all_k = det_vec(20, seq * dim, 0.5);
    let all_v = det_vec(21, seq * dim, 0.5);
    let all_ik = det_vec(22, seq * idx_dim, 0.5);
    let all_pos: Vec<i32> = (0..seq as i32).collect();

    let d_k_cache = gpu.buffer((seq * dim * 2) as u64).unwrap();
    let d_v_cache = gpu.buffer((seq * dim * 2) as u64).unwrap();
    let d_ik_cache = gpu.buffer((seq * idx_dim * 2) as u64).unwrap();
    let d_all_k = upload_f32(&mut gpu, &all_k);
    let d_all_v = upload_f32(&mut gpu, &all_v);
    let d_all_ik = upload_f32(&mut gpu, &all_ik);
    let d_all_pos = upload_i32(&mut gpu, &all_pos);

    gpu.nemo_kv_append(
        d_all_k.base(),
        d_all_v.base(),
        Some(d_all_ik.base()),
        d_all_pos.base(),
        seq as u64,
        dim as u64,
        idx_dim as u64,
        d_k_cache.base(),
        d_v_cache.base(),
        Some(d_ik_cache.base()),
        seq as u64,
    )
    .unwrap();

    // Test 1: dense causal MQA on 1 row at pos = 63 with split-K scratch
    let q1 = det_vec(23, heads * dim, 0.5);
    let d_q1 = upload_f32(&mut gpu, &q1);
    let d_p1 = upload_i32(&mut gpu, &[63]);
    let d_scratch = gpu.buffer((heads * 16 * (dim + 2) * 4) as u64).unwrap();
    let d_o1 = gpu.buffer((heads * dim * 4) as u64).unwrap();
    gpu.nemo_mqa_attention(
        d_q1.base(),
        d_k_cache.base(),
        d_v_cache.base(),
        seq as u64,
        d_p1.base(),
        None,
        1,
        heads as u64,
        dim as u64,
        scale,
        Some(&d_scratch),
        d_o1.base(),
    )
    .unwrap();
    let got_o1 = read_f32(&mut gpu, &d_o1, heads * dim);

    let mut ref_o1 = vec![0.0f32; heads * dim];
    for h in 0..heads {
        let mut scores = vec![0.0f32; 64];
        let mut m = f32::NEG_INFINITY;
        for t in 0..64 {
            let mut dot = 0.0f32;
            for c in 0..dim {
                dot += q1[h * dim + c] * all_k[t * dim + c];
            }
            scores[t] = dot * scale;
            m = m.max(scores[t]);
        }
        let mut denom = 0.0f32;
        for s in &mut scores {
            *s = (*s - m).exp();
            denom += *s;
        }
        for c in 0..dim {
            let mut acc = 0.0f32;
            for t in 0..64 {
                acc += scores[t] * all_v[t * dim + c];
            }
            ref_o1[h * dim + c] = acc / denom;
        }
    }
    assert!(max_abs_diff(&got_o1, &ref_o1) < 3e-3, "dense MQA err={}", max_abs_diff(&got_o1, &ref_o1));

    // Test 2: Lightning Indexer (BF16 tagged keys via index_select) + sparse top-2048 MQA at pos = 2199!
    let iq = det_vec(24, idx_heads * idx_dim, 0.5);
    let iw = det_vec(25, idx_heads, 0.5);
    let d_iq = upload_f32(&mut gpu, &iq);
    let d_iw = upload_f32(&mut gpu, &iw);
    let d_vis = upload_i32(&mut gpu, &[seq as i32]);
    let d_scores = gpu.buffer((seq * 4) as u64).unwrap();
    let d_sel = gpu.buffer((top_k * 4) as u64).unwrap();
    let d_dummy = gpu.buffer(64).unwrap();
    let tagged_ik = (d_ik_cache.base() as usize | 1) as *const c_void;
    let idx_scale = 1.0f32 / ((idx_heads * idx_dim) as f32).sqrt();
    gpu.index_select(
        d_iq.base(),
        tagged_ik,
        d_iw.base(),
        d_vis.base(),
        1,
        seq as u64,
        idx_heads as u64,
        idx_dim as u64,
        idx_scale,
        (0, &d_dummy, &d_dummy),
        d_scores.base(),
        top_k as u64,
        d_sel.base(),
        None,
    )
    .unwrap();
    let mut sel_host = vec![0i32; top_k];
    gpu.read_buffer(&d_sel, 0, &mut sel_host).unwrap();
    assert!(sel_host.iter().all(|&i| i >= 0 && (i as usize) < seq));

    let d_p2 = upload_i32(&mut gpu, &[(seq - 1) as i32]);
    let d_o2 = gpu.buffer((heads * dim * 4) as u64).unwrap();
    gpu.nemo_mqa_attention(
        d_q1.base(),
        d_k_cache.base(),
        d_v_cache.base(),
        seq as u64,
        d_p2.base(),
        Some((d_sel.base(), top_k as u64)),
        1,
        heads as u64,
        dim as u64,
        scale,
        Some(&d_scratch),
        d_o2.base(),
    )
    .unwrap();
    let got_o2 = read_f32(&mut gpu, &d_o2, heads * dim);

    let mut ref_o2 = vec![0.0f32; heads * dim];
    for h in 0..heads {
        let mut scores = vec![0.0f32; top_k];
        let mut m = f32::NEG_INFINITY;
        for (idx, &pos) in sel_host.iter().enumerate() {
            let t = pos as usize;
            let mut dot = 0.0f32;
            for c in 0..dim {
                dot += q1[h * dim + c] * all_k[t * dim + c];
            }
            scores[idx] = dot * scale;
            m = m.max(scores[idx]);
        }
        let mut denom = 0.0f32;
        for s in &mut scores {
            *s = (*s - m).exp();
            denom += *s;
        }
        for c in 0..dim {
            let mut acc = 0.0f32;
            for (idx, &pos) in sel_host.iter().enumerate() {
                acc += scores[idx] * all_v[pos as usize * dim + c];
            }
            ref_o2[h * dim + c] = acc / denom;
        }
    }
    assert!(max_abs_diff(&got_o2, &ref_o2) < 3e-3, "sparse MQA err={}", max_abs_diff(&got_o2, &ref_o2));

    // Test 3: Mapped pinned host K/V cache (`sd_host_state`) + VRAM indexer keys (the 1M-context host-KV path).
    let kv_bytes = (seq * dim * 2) as u64;
    let h_k_cache = gpu.host_buffer(kv_bytes).expect("host_buffer K");
    let h_v_cache = gpu.host_buffer(kv_bytes).expect("host_buffer V");
    let d_ik_vram = gpu.buffer((seq * idx_dim * 2) as u64).unwrap();
    gpu.nemo_kv_append(
        d_all_k.base(),
        d_all_v.base(),
        Some(d_all_ik.base()),
        d_all_pos.base(),
        seq as u64,
        dim as u64,
        idx_dim as u64,
        h_k_cache.base(),
        h_v_cache.base(),
        Some(d_ik_vram.base()),
        seq as u64,
    )
    .unwrap();
    let tagged_ik_vram = (d_ik_vram.base() as usize | 1) as *const c_void;
    gpu.index_select(
        d_iq.base(),
        tagged_ik_vram,
        d_iw.base(),
        d_vis.base(),
        1,
        seq as u64,
        idx_heads as u64,
        idx_dim as u64,
        idx_scale,
        (0, &d_dummy, &d_dummy),
        d_scores.base(),
        top_k as u64,
        d_sel.base(),
        None,
    )
    .unwrap();
    let d_o3 = gpu.buffer((heads * dim * 4) as u64).unwrap();
    gpu.nemo_mqa_attention(
        d_q1.base(),
        h_k_cache.base(),
        h_v_cache.base(),
        seq as u64,
        d_p2.base(),
        Some((d_sel.base(), top_k as u64)),
        1,
        heads as u64,
        dim as u64,
        scale,
        Some(&d_scratch),
        d_o3.base(),
    )
    .unwrap();
    let got_o3 = read_f32(&mut gpu, &d_o3, heads * dim);
    assert!(
        max_abs_diff(&got_o3, &got_o2) < 1e-6,
        "host-KV sparse MQA mismatch vs VRAM: {}",
        max_abs_diff(&got_o3, &got_o2)
    );
}

#[test]
fn nemo_experts_2role_and_grouped_mxfp4_match_cpu() {
    let mut gpu = Backend::new(0, 512 << 20).expect("GPU device 0 required");
    let hidden = 768usize;
    let ffn = 512usize;
    let n_experts = 6usize;
    let top_k = 3usize;
    let rows = 4usize;
    let clamp = 16.0f32;

    let up_bytes = ffn * (hidden / 32) * 17;
    let down_bytes = hidden * (ffn / 32) * 17;
    let slot_bytes = ((up_bytes + down_bytes + 255) & !255) as u64;

    let mut up_dec = Vec::new();
    let mut down_dec = Vec::new();
    let mut slot_bufs = Vec::new();
    for e in 0..n_experts {
        let (up_raw, u_f) = make_mxfp4_matrix(100 + e as u64, ffn, hidden);
        let (dn_raw, d_f) = make_mxfp4_matrix(200 + e as u64, hidden, ffn);
        let mut slot = vec![0u8; slot_bytes as usize];
        slot[..up_bytes].copy_from_slice(&up_raw);
        slot[up_bytes..up_bytes + down_bytes].copy_from_slice(&dn_raw);
        let buf = gpu.upload_bytes(&slot).unwrap();
        slot_bufs.push(buf);
        up_dec.push(u_f);
        down_dec.push(d_f);
    }

    let input = det_vec(30, rows * hidden, 0.05);
    let route_ids: Vec<i32> = vec![0, 2, 5, 1, 2, 4, 0, 3, 5, 1, 4, 0];
    let route_w = det_vec(31, rows * top_k, 0.8);

    // CPU reference
    let mut cpu_out = vec![0.0f32; rows * hidden];
    for t in 0..rows {
        for k in 0..top_k {
            let e = route_ids[t * top_k + k] as usize;
            let w = route_w[t * top_k + k];
            let mut h = vec![0.0f32; ffn];
            for r in 0..ffn {
                let mut dot = 0.0f32;
                for c in 0..hidden {
                    dot += up_dec[e][r * hidden + c] * input[t * hidden + c];
                }
                h[r] = clamped_relu2(dot, clamp);
            }
            for r in 0..hidden {
                let mut dot = 0.0f32;
                for c in 0..ffn {
                    dot += down_dec[e][r * ffn + c] * h[c];
                }
                cpu_out[t * hidden + r] += dot * w;
            }
        }
    }

    let d_in = upload_f32(&mut gpu, &input);
    let d_w = upload_f32(&mut gpu, &route_w);
    let d_prod = gpu.buffer((rows * top_k * ffn * 4) as u64).unwrap();
    let d_out = gpu.buffer((rows * hidden * 4) as u64).unwrap();
    let bases: Vec<u64> = route_ids.iter().map(|&e| slot_bufs[e as usize].base() as u64).collect();
    let offsets = [0u64, up_bytes as u64];
    let kinds = [39u32, 39u32];

    // Path A: inline bases decode mode
    gpu.nemo_experts_2role(
        Some(&bases),
        None,
        slot_bytes,
        offsets,
        kinds,
        hidden as u64,
        ffn as u64,
        rows as u64,
        top_k as u64,
        d_in.base(),
        hidden as u64,
        Some(d_w.base()),
        clamp,
        false,
        d_prod.base(),
        d_out.base(),
        hidden as u64,
        None,
    )
    .unwrap();
    let l2_rel = |a: &[f32], b: &[f32]| -> f32 {
        (a.iter().zip(b).map(|(x, y)| (x - y) * (x - y)).sum::<f32>()
            / b.iter().map(|y| y * y).sum::<f32>().max(1e-12))
            .sqrt()
    };
    let got_a = read_f32(&mut gpu, &d_out, rows * hidden);
    assert!(l2_rel(&got_a, &cpu_out) < 1.5e-2, "2role bases l2_err={}", l2_rel(&got_a, &cpu_out));

    // Path B: resident table + ids mode
    let table_host: Vec<u64> = slot_bufs.iter().map(|b| b.base() as u64).collect();
    let d_table = gpu.buffer((n_experts * 8) as u64).unwrap();
    gpu.write_buffer(&d_table, 0, &table_host).unwrap();
    let d_ids = upload_i32(&mut gpu, &route_ids);
    let d_out_b = gpu.buffer((rows * hidden * 4) as u64).unwrap();
    gpu.nemo_experts_2role(
        None,
        Some((d_table.base(), n_experts as u64, d_ids.base())),
        slot_bytes,
        offsets,
        kinds,
        hidden as u64,
        ffn as u64,
        rows as u64,
        top_k as u64,
        d_in.base(),
        hidden as u64,
        Some(d_w.base()),
        clamp,
        false,
        d_prod.base(),
        d_out_b.base(),
        hidden as u64,
        None,
    )
    .unwrap();
    let got_b = read_f32(&mut gpu, &d_out_b, rows * hidden);
    assert!(max_abs_diff(&got_b, &got_a) == 0.0, "2role table vs bases diff={}", max_abs_diff(&got_b, &got_a));

    // Path C: grouped prefill mode
    let mut g_bases = Vec::new();
    let mut g_firsts = Vec::new();
    let mut g_counts = Vec::new();
    let mut g_tokens = Vec::new();
    let mut g_weights = Vec::new();
    for e in 0..n_experts {
        let first = g_tokens.len() as u32;
        for t in 0..rows {
            for k in 0..top_k {
                if route_ids[t * top_k + k] as usize == e {
                    g_tokens.push(t as i32);
                    g_weights.push(route_w[t * top_k + k]);
                }
            }
        }
        let count = g_tokens.len() as u32 - first;
        if count > 0 {
            g_bases.push(slot_bufs[e].base() as u64);
            g_firsts.push(first);
            g_counts.push(count);
        }
    }
    let d_gtok = upload_i32(&mut gpu, &g_tokens);
    let d_gw = upload_f32(&mut gpu, &g_weights);
    let d_tables = gpu.buffer(4096).unwrap();
    let d_out_c = gpu.buffer((rows * hidden * 4) as u64).unwrap();
    gpu.zero(&d_out_c).unwrap();
    gpu.nemo_experts_grouped(
        &g_bases,
        &g_firsts,
        &g_counts,
        slot_bytes,
        offsets,
        kinds,
        hidden as u64,
        ffn as u64,
        g_tokens.len() as u64,
        d_gtok.base(),
        Some(d_gw.base()),
        d_in.base(),
        hidden as u64,
        clamp,
        d_prod.base(),
        d_out_c.base(),
        hidden as u64,
        &d_tables,
        None,
    )
    .unwrap();
    let got_c = read_f32(&mut gpu, &d_out_c, rows * hidden);
    assert!(l2_rel(&got_c, &cpu_out) < 1.5e-2, "grouped l2_err={}", l2_rel(&got_c, &cpu_out));
    // On RDNA4, grouped prefill uses FP16 WMMA (more accurate than Q8_1 DP4A decode); on CUDA both use Q8_1.
    if cfg!(feature = "hip") {
        assert!(l2_rel(&got_c, &cpu_out) < 3e-3, "grouped wmma l2_err={}", l2_rel(&got_c, &cpu_out));
    } else {
        assert!(max_rel_diff(&got_c, &got_a) < 1e-4, "grouped vs decode rel_err={}", max_rel_diff(&got_c, &got_a));
    }
}
