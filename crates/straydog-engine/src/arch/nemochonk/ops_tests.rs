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
    let mut gpu = Backend::new(0, 512 << 20).expect("GPU device 0 required");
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

    // Fused hc_write_read must match separate hc_write + hc_read (both streams and dual outputs)!
    let d_streams_f = upload_f32(&mut gpu, &streams);
    let d_out0_ref = gpu.buffer((rows * width * 4) as u64).unwrap();
    let d_out1_ref = gpu.buffer((rows * width * 4) as u64).unwrap();
    gpu.nemo_hc_read(
        d_streams.base(),
        rows as u64,
        width as u64,
        d_w0.base(),
        d_norm0.base(),
        d_out0_ref.base(),
        Some((d_w1.base(), d_norm1.base(), d_out1_ref.base())),
        eps,
    )
    .unwrap();
    let ref_post0 = read_f32(&mut gpu, &d_out0_ref, rows * width);
    let ref_post1 = read_f32(&mut gpu, &d_out1_ref, rows * width);
    gpu.nemo_hc_write_read(
        d_streams_f.base(),
        rows as u64,
        width as u64,
        d_mix.base(),
        d_ww.base(),
        d_upd.base(),
        d_w0.base(),
        d_norm0.base(),
        d_out0.base(),
        Some((d_w1.base(), d_norm1.base(), d_out1.base())),
        eps,
    )
    .unwrap();
    let fused_streams = read_f32(&mut gpu, &d_streams_f, rows * 3 * width);
    let fused_o0 = read_f32(&mut gpu, &d_out0, rows * width);
    let fused_o1 = read_f32(&mut gpu, &d_out1, rows * width);
    assert!(max_abs_diff(&fused_streams, &got_streams) < 1e-6, "hc_write_read streams err");
    assert!(max_abs_diff(&fused_o0, &ref_post0) < 1e-6, "hc_write_read out0 err");
    assert!(max_abs_diff(&fused_o1, &ref_post1) < 1e-6, "hc_write_read out1 err");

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
    gpu.configure_gemm(2, true).unwrap();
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

    // Path C: multi-tile conv_prefill_2d + chunked WMMA scan (`steps = 150 > 2 * 64` halo tiles) vs decode
    let steps_long = 150usize;
    let qkv_l = det_vec(110, steps_long * channels, 0.35);
    let gate_l = det_vec(113, steps_long * heads * v, 0.7);
    let alpha_l = det_vec(114, steps_long * heads, 0.5);
    let beta_l = det_vec(115, steps_long * r * heads, 0.6);
    let d_qkv_l = upload_f32(&mut gpu, &qkv_l);
    let d_hist_l = upload_f32(&mut gpu, &init_hist);
    let d_gate_l = upload_f32(&mut gpu, &gate_l);
    let d_alpha_l = upload_f32(&mut gpu, &alpha_l);
    let d_beta_l = upload_f32(&mut gpu, &beta_l);
    let d_state_l = upload_f32(&mut gpu, &init_state);
    let d_out_l = gpu.buffer((steps_long * heads * v * 4) as u64).unwrap();
    let d_scratch_l = gpu.buffer(Backend::nemo_gdp_scratch_bytes(heads as u64, steps_long as u64)).unwrap();
    gpu.nemo_gdp(
        d_qkv_l.base(), d_hist_l.base(), d_taps.base(),
        d_gate_l.base(), d_alpha_l.base(), d_beta_l.base(),
        d_dt.base(), d_a.base(), d_norm.base(), d_state_l.base(),
        heads as u64, steps_long as u64, decay_min, l2_eps, rms_eps,
        Some(&d_scratch_l), d_out_l.base(),
    ).unwrap();
    let got_out_l = read_f32(&mut gpu, &d_out_l, steps_long * heads * v);
    let got_state_l = read_f32(&mut gpu, &d_state_l, heads * d * v);
    let got_hist_l = read_f32(&mut gpu, &d_hist_l, 3 * channels);

    let d_hist_ld = upload_f32(&mut gpu, &init_hist);
    let d_state_ld = upload_f32(&mut gpu, &init_state);
    let mut ref_out_l = Vec::with_capacity(steps_long * heads * v);
    for chunk in 0..(steps_long / 5) {
        let s0 = chunk * 5;
        let dq = upload_f32(&mut gpu, &qkv_l[s0 * channels..(s0 + 5) * channels]);
        let dg = upload_f32(&mut gpu, &gate_l[s0 * heads * v..(s0 + 5) * heads * v]);
        let da = upload_f32(&mut gpu, &alpha_l[s0 * heads..(s0 + 5) * heads]);
        let db = upload_f32(&mut gpu, &beta_l[s0 * r * heads..(s0 + 5) * r * heads]);
        let dout = gpu.buffer((5 * heads * v * 4) as u64).unwrap();
        gpu.nemo_gdp(
            dq.base(), d_hist_ld.base(), d_taps.base(),
            dg.base(), da.base(), db.base(),
            d_dt.base(), d_a.base(), d_norm.base(), d_state_ld.base(),
            heads as u64, 5, decay_min, l2_eps, rms_eps, None, dout.base(),
        ).unwrap();
        ref_out_l.extend(read_f32(&mut gpu, &dout, 5 * heads * v));
    }
    let ref_state_l = read_f32(&mut gpu, &d_state_ld, heads * d * v);
    let ref_hist_l = read_f32(&mut gpu, &d_hist_ld, 3 * channels);
    assert!(max_abs_diff(&got_out_l, &ref_out_l) < 1e-4, "long gdp out err={}", max_abs_diff(&got_out_l, &ref_out_l));
    assert!(max_abs_diff(&got_state_l, &ref_state_l) < 1e-4, "long gdp state err={}", max_abs_diff(&got_state_l, &ref_state_l));
    assert!(max_abs_diff(&got_hist_l, &ref_hist_l) < 1e-6, "long gdp hist err={}", max_abs_diff(&got_hist_l, &ref_hist_l));
}

#[test]
fn nemo_mqa_dense_and_sparse_match_cpu() {
    let mut gpu = Backend::new(0, 512 << 20).expect("GPU device 0 required");
    gpu.configure_gemm(2, true).unwrap();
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

    // Test 3b: Multi-row prefill MQA (`rows > 1, scratch = None`) exercising BOTH dense causal
    // and sparse top-k (including `-1` pads, `kpos > pos` causal masking, and non-multiple-of-16
    // totals) on the RDNA4 WMMA and CUDA sm_80+ mma.sync prefill kernels against CPU F32 reference!
    {
        let pf_rows = 4usize;
        let pf_q = det_vec(29, pf_rows * heads * dim, 0.45);
        // Non-multiple-of-16 causal lengths: 19, 37, 75, 130 (exercises partial 16-key tiles & multi-warp merge).
        let pf_pos: [i32; 4] = [18, 36, 74, 129];
        let d_pf_q = upload_f32(&mut gpu, &pf_q);
        let d_pf_pos = upload_i32(&mut gpu, &pf_pos);
        let d_pf_out = gpu.buffer((pf_rows * heads * dim * 4) as u64).unwrap();
        gpu.nemo_mqa_attention(
            d_pf_q.base(),
            d_k_cache.base(),
            d_v_cache.base(),
            seq as u64,
            d_pf_pos.base(),
            None,
            pf_rows as u64,
            heads as u64,
            dim as u64,
            scale,
            None,
            d_pf_out.base(),
        )
        .unwrap();
        let got_pf_dense = read_f32(&mut gpu, &d_pf_out, pf_rows * heads * dim);
        for r in 0..pf_rows {
            let pos = pf_pos[r] as usize;
            let q_row = &pf_q[r * heads * dim..(r + 1) * heads * dim];
            let mut cpu_r = vec![0.0f32; heads * dim];
            for h in 0..heads {
                let qh = &q_row[h * dim..(h + 1) * dim];
                let mut scores = Vec::with_capacity(pos + 1);
                let mut m = f32::NEG_INFINITY;
                for t in 0..=pos {
                    let mut s = 0.0f32;
                    for c in 0..dim {
                        s += qh[c] * all_k[t * dim + c];
                    }
                    s *= scale;
                    if s > m { m = s; }
                    scores.push(s);
                }
                let mut l = 0.0f32;
                let mut o = vec![0.0f32; dim];
                for (t, &s) in scores.iter().enumerate() {
                    let w = (s - m).exp();
                    l += w;
                    for c in 0..dim {
                        o[c] += w * all_v[t * dim + c];
                    }
                }
                for c in 0..dim {
                    cpu_r[h * dim + c] = o[c] / l;
                }
            }
            let got_r = &got_pf_dense[r * heads * dim..(r + 1) * heads * dim];
            let err = max_abs_diff(got_r, &cpu_r);
            assert!(err < 3e-3, "prefill dense MQA row {r} (pos={pos}) max_abs_err={err}");
        }

        // Sparse prefill MQA with non-multiple-of-16 `pf_top_k = 37`, `-1` entries, and `kpos > pos` entries.
        let pf_top_k = 37usize;
        let mut pf_sel = vec![-1i32; pf_rows * pf_top_k];
        for r in 0..pf_rows {
            for j in 0..pf_top_k {
                pf_sel[r * pf_top_k + j] = if j % 7 == 0 {
                    -1 // invalid pad
                } else if j % 11 == 0 {
                    pf_pos[r] + 5 // future position (> pos), must be masked!
                } else {
                    ((j * 5 + r * 3) as i32) % (pf_pos[r] + 1)
                };
            }
        }
        let d_pf_sel = upload_i32(&mut gpu, &pf_sel);
        gpu.nemo_mqa_attention(
            d_pf_q.base(),
            d_k_cache.base(),
            d_v_cache.base(),
            seq as u64,
            d_pf_pos.base(),
            Some((d_pf_sel.base(), pf_top_k as u64)),
            pf_rows as u64,
            heads as u64,
            dim as u64,
            scale,
            None,
            d_pf_out.base(),
        )
        .unwrap();
        let got_pf_sparse = read_f32(&mut gpu, &d_pf_out, pf_rows * heads * dim);
        for r in 0..pf_rows {
            let pos = pf_pos[r];
            let q_row = &pf_q[r * heads * dim..(r + 1) * heads * dim];
            let sel_r = &pf_sel[r * pf_top_k..(r + 1) * pf_top_k];
            let mut cpu_r = vec![0.0f32; heads * dim];
            for h in 0..heads {
                let qh = &q_row[h * dim..(h + 1) * dim];
                let mut valid_scores = Vec::new();
                let mut m = f32::NEG_INFINITY;
                for &kpos in sel_r {
                    if kpos >= 0 && kpos <= pos {
                        let t = kpos as usize;
                        let mut s = 0.0f32;
                        for c in 0..dim {
                            s += qh[c] * all_k[t * dim + c];
                        }
                        s *= scale;
                        if s > m { m = s; }
                        valid_scores.push((t, s));
                    }
                }
                let mut l = 0.0f32;
                let mut o = vec![0.0f32; dim];
                for &(t, s) in &valid_scores {
                    let w = (s - m).exp();
                    l += w;
                    for c in 0..dim {
                        o[c] += w * all_v[t * dim + c];
                    }
                }
                for c in 0..dim {
                    cpu_r[h * dim + c] = if l > 0.0 { o[c] / l } else { 0.0 };
                }
            }
            let got_r = &got_pf_sparse[r * heads * dim..(r + 1) * heads * dim];
            let err = max_abs_diff(got_r, &cpu_r);
            assert!(err < 3e-3, "prefill sparse MQA row {r} (pos={pos}) max_abs_err={err}");
        }
    }

    // Test 4: Multi-row (prefill) 4-head Lightning Indexer (exercises RDNA4 WMMA h4 path on HIP).
    gpu.configure_gemm(2, true).unwrap();
    let p_rows = 73usize; // crosses 64-row block boundary & non-multiple-of-16 tail
    let p_iq = det_vec(26, p_rows * idx_heads * idx_dim, 0.5);
    let p_iw = det_vec(27, p_rows * idx_heads, 0.5);
    let p_vis: Vec<i32> = (0..p_rows).map(|r| (seq - p_rows + r + 1) as i32).collect();
    let d_p_iq = upload_f32(&mut gpu, &p_iq);
    let d_p_iw = upload_f32(&mut gpu, &p_iw);
    let d_p_vis = upload_i32(&mut gpu, &p_vis);
    let d_p_scores = gpu.buffer((p_rows * seq * 4) as u64).unwrap();
    let d_p_sel = gpu.buffer((p_rows * top_k * 4) as u64).unwrap();
    gpu.index_select(
        d_p_iq.base(),
        tagged_ik,
        d_p_iw.base(),
        d_p_vis.base(),
        p_rows as u64,
        seq as u64,
        idx_heads as u64,
        idx_dim as u64,
        idx_scale,
        (0, &d_p_vis, &d_dummy),
        d_p_scores.base(),
        top_k as u64,
        d_p_sel.base(),
        None,
    )
    .unwrap();
    let got_scores = read_f32(&mut gpu, &d_p_scores, p_rows * seq);
    let mut got_sel = vec![0i32; p_rows * top_k];
    gpu.read_buffer(&d_p_sel, 0, &mut got_sel).unwrap();
    // Compare against CPU reference (rounded to BF16 keys as stored in d_ik_cache)
    let to_bf16 = |x: f32| -> f32 {
        let mut u = x.to_bits();
        u = u.wrapping_add(0x7fff + ((u >> 16) & 1));
        f32::from_bits(u & 0xffff_0000)
    };
    let bf_ik: Vec<f32> = all_ik.iter().copied().map(to_bf16).collect();
    let mut max_score_err = 0.0f32;
    for r in 0..p_rows {
        let vis = p_vis[r] as usize;
        for g in 0..seq {
            let got = got_scores[r * seq + g];
            if g >= vis {
                assert!(got.is_infinite() && got.is_sign_negative(), "row {r} g {g} expected -inf got {got}");
                continue;
            }
            let mut sum = 0.0f32;
            for h in 0..idx_heads {
                let mut dot = 0.0f32;
                for d in 0..idx_dim {
                    dot += p_iq[(r * idx_heads + h) * idx_dim + d] * bf_ik[g * idx_dim + d];
                }
                sum += dot.max(0.0) * p_iw[r * idx_heads + h];
            }
            max_score_err = max_score_err.max((got - sum * idx_scale).abs());
        }
        for &idx in &got_sel[r * top_k..(r + 1) * top_k] {
            assert!(idx >= 0 && (idx as usize) < vis, "row {r} selected out-of-range idx {idx} >= {vis}");
        }
    }
    assert!(max_score_err < 5e-3, "multi-row h4 indexer score err={max_score_err}");
}

#[test]
fn nemo_experts_2role_and_grouped_mxfp4_match_cpu() {
    let mut gpu = Backend::new(0, 512 << 20).expect("GPU device 0 required");
    gpu.configure_gemm(2, true).unwrap();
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
    // On RDNA4 or CUDA sm_80+ (`mma_f16`), grouped prefill uses FP16 Tensor Cores (more accurate than
    // Q8_1 DP4A decode) unless explicitly disabled on CUDA via `STRAYDOG_NEMO_MMA=0`; on sm_75 both use Q8_1.
    let mma_enabled = gpu.muse_supports_batched_attn()
        && (cfg!(feature = "hip") || std::env::var("STRAYDOG_NEMO_MMA").as_deref() != Ok("0"));
    if mma_enabled {
        assert!(l2_rel(&got_c, &cpu_out) < 3e-3, "grouped wmma/mma l2_err={}", l2_rel(&got_c, &cpu_out));
    } else {
        assert!(max_rel_diff(&got_c, &got_a) < 1e-4, "grouped vs decode rel_err={}", max_rel_diff(&got_c, &got_a));
    }

    // Path D: device-grouped resident prefill at real TP=2 geometry (hidden=768, ffn=2048, TM=64, BN=256,
    // FP16 product + zero-atomicAdd deterministic reduction): verifies accuracy AND bitwise determinism!
    let d_ffn = 2048usize;
    let d_experts = 16usize;
    let d_top_k = 10usize;
    let d_rows = 96usize; // avg 60 routes/expert -> crosses TM=64 boundary on some experts
    let d_up_bytes = d_ffn * (hidden / 32) * 17;
    let d_dn_bytes = hidden * (d_ffn / 32) * 17;
    let d_slot_bytes = ((d_up_bytes + d_dn_bytes + 255) & !255) as u64;
    let mut d_slot_bufs = Vec::with_capacity(d_experts);
    let mut d_up_dec = Vec::with_capacity(d_experts);
    let mut d_dn_dec = Vec::with_capacity(d_experts);
    for e in 0..d_experts {
        let (u_raw, u_f) = make_mxfp4_matrix(300 + e as u64, d_ffn, hidden);
        let (dn_raw, dn_f) = make_mxfp4_matrix(400 + e as u64, hidden, d_ffn);
        let mut slot = vec![0u8; d_slot_bytes as usize];
        slot[..d_up_bytes].copy_from_slice(&u_raw);
        slot[d_up_bytes..d_up_bytes + d_dn_bytes].copy_from_slice(&dn_raw);
        d_slot_bufs.push(gpu.upload_bytes(&slot).unwrap());
        d_up_dec.push(u_f);
        d_dn_dec.push(dn_f);
    }
    let d_in_vec = det_vec(32, d_rows * hidden, 0.04);
    let mut d_rids = Vec::with_capacity(d_rows * d_top_k);
    for r in 0..d_rows {
        for k in 0..d_top_k {
            d_rids.push(((r * 5 + k * 3) % d_experts) as i32);
        }
    }
    let d_rw = det_vec(33, d_rows * d_top_k, 0.6);
    // CPU reference on 4 sample rows (0, 31, 64, 95)
    let sample_rows = [0usize, 31, 64, 95];
    let mut ref_samples = vec![0.0f32; sample_rows.len() * hidden];
    for (si, &t) in sample_rows.iter().enumerate() {
        for k in 0..d_top_k {
            let e = d_rids[t * d_top_k + k] as usize;
            let w = d_rw[t * d_top_k + k];
            let mut h = vec![0.0f32; d_ffn];
            for row in 0..d_ffn {
                let mut dot = 0.0f32;
                for c in 0..hidden {
                    dot += d_up_dec[e][row * hidden + c] * d_in_vec[t * hidden + c];
                }
                h[row] = clamped_relu2(dot, clamp);
            }
            for row in 0..hidden {
                let mut dot = 0.0f32;
                for c in 0..d_ffn {
                    dot += d_dn_dec[e][row * d_ffn + c] * h[c];
                }
                ref_samples[si * hidden + row] += dot * w;
            }
        }
    }
    let d_tbl_host: Vec<u64> = d_slot_bufs.iter().map(|b| b.base() as u64).collect();
    let d_tbl = gpu.buffer((d_experts * 8) as u64).unwrap();
    gpu.write_buffer(&d_tbl, 0, &d_tbl_host).unwrap();
    let d_rids_buf = upload_i32(&mut gpu, &d_rids);
    let d_rw_buf = upload_f32(&mut gpu, &d_rw);
    let d_in_buf = upload_f32(&mut gpu, &d_in_vec);
    let d_prod_buf = gpu.buffer((d_rows * d_top_k * d_ffn * 4) as u64).unwrap();
    let d_out1 = gpu.buffer((d_rows * hidden * 4) as u64).unwrap();
    let d_out2 = gpu.buffer((d_rows * hidden * 4) as u64).unwrap();
    let d_meta = gpu.buffer((d_experts * 16).max(4096) as u64).unwrap();
    let d_gtok_slot = gpu.buffer((d_rows * d_top_k * 2 * 4) as u64).unwrap();
    let d_gw_buf = gpu.buffer((d_rows * d_top_k * 4) as u64).unwrap();
    for out_buf in [&d_out1, &d_out2] {
        gpu.nemo_experts_grouped_device(
            d_tbl.base(), d_experts as u64, d_slot_bytes,
            [0, d_up_bytes as u64], [39, 39],
            hidden as u64, d_ffn as u64, d_rows as u64, d_top_k as u64,
            d_rids_buf.base(), Some(d_rw_buf.base()),
            d_in_buf.base(), hidden as u64, clamp,
            d_prod_buf.base(), out_buf.base(), hidden as u64,
            &d_meta, d_gtok_slot.base(), d_gw_buf.base(),
        ).unwrap();
    }
    let got_d1 = read_f32(&mut gpu, &d_out1, d_rows * hidden);
    let got_d2 = read_f32(&mut gpu, &d_out2, d_rows * hidden);
    if mma_enabled {
        assert_eq!(got_d1, got_d2, "device-grouped deterministic reduction must be bit-identical across runs");
    }
    let mut got_samples = Vec::with_capacity(sample_rows.len() * hidden);
    for &t in &sample_rows {
        got_samples.extend_from_slice(&got_d1[t * hidden..(t + 1) * hidden]);
    }
    assert!(l2_rel(&got_samples, &ref_samples) < 1.5e-2, "device-grouped l2_err={}", l2_rel(&got_samples, &ref_samples));
    if mma_enabled {
        assert!(l2_rel(&got_samples, &ref_samples) < 3e-3, "device-grouped wmma/mma l2_err={}", l2_rel(&got_samples, &ref_samples));
    }
}

#[test]
fn wide_q8_gemv_multi_row_matches_single_row_bitwise() {
    let mut gpu = Backend::new(0, 512 << 20).expect("GPU device 0 required");
    let rows = 64usize;
    let cols = 12_288usize;
    let steps = 4usize;
    let x = det_vec(701, steps * cols, 0.5);
    let d_x = upload_f32(&mut gpu, &x);
    let d_scratch = gpu.buffer(16 << 20).unwrap();

    for (kind, block_elems, block_bytes) in [(12u32, 256usize, 144usize), (8u32, 32usize, 34usize)] {
        let rb = (cols / block_elems) * block_bytes;
        let mut raw = vec![0u8; rows * rb];
        let mut s = 0x1234_5678_9abc_def0u64 ^ u64::from(kind);
        for blk in raw.chunks_exact_mut(block_bytes) {
            blk[0] = 0x00;
            blk[1] = 0x2c;
            if kind == 12 {
                blk[2] = 0x00;
                blk[3] = 0x28;
            }
            let start = if kind == 12 { 4 } else { 2 };
            for b in &mut blk[start..] {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                *b = (s >> 56) as u8;
            }
        }
        let d_w = gpu.upload_bytes(&raw).unwrap();
        let d_out4 = gpu.buffer((steps * rows * 4) as u64).unwrap();
        let d_out1 = gpu.buffer((rows * 4) as u64).unwrap();

        gpu.linear(&d_w, kind, rows as u64, cols as u64, 0, d_x.base(), cols as u64, steps as u64, d_out4.base(), rows as u64, &d_scratch)
            .unwrap();
        let got4 = read_f32(&mut gpu, &d_out4, steps * rows);

        for t in 0..steps {
            gpu.linear(&d_w, kind, rows as u64, cols as u64, 0, d_x.at(t * cols), cols as u64, 1, d_out1.base(), rows as u64, &d_scratch)
                .unwrap();
            let got1 = read_f32(&mut gpu, &d_out1, rows);
            let row4 = &got4[t * rows..(t + 1) * rows];
            assert_eq!(
                row4.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                got1.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "kind {kind} row {t} diverged between V=4 and V=1 (max_abs={})",
                max_abs_diff(row4, &got1)
            );
        }
    }
}

#[test]
fn nemo_gdp_backup_matches_step_by_step_bitwise() {
    let mut gpu = Backend::new(0, 512 << 20).expect("GPU device 0 required");
    let heads = 4usize;
    let steps = 4usize;
    let channels = heads * (128 + 3 * (128 + 64));
    let state_len = heads * 128 * 64;
    let conv_len = 3 * channels;

    let qkv = det_vec(401, steps * channels, 0.3);
    let conv0 = det_vec(402, conv_len, 0.2);
    let taps = det_vec(403, channels * 4, 0.25);
    let gate = det_vec(404, steps * heads * 64, 0.4);
    let alpha = det_vec(405, steps * heads, 0.3);
    let beta = det_vec(406, steps * 3 * heads, 0.3);
    let dt_bias = det_vec(407, heads, 0.1);
    let ssm_a = vec![-0.5f32; heads];
    let ssm_norm = det_vec(408, heads * 64, 0.5);
    let state0 = det_vec(409, state_len, 0.15);

    let d_qkv = upload_f32(&mut gpu, &qkv);
    let d_taps = upload_f32(&mut gpu, &taps);
    let d_gate = upload_f32(&mut gpu, &gate);
    let d_alpha = upload_f32(&mut gpu, &alpha);
    let d_beta = upload_f32(&mut gpu, &beta);
    let d_dt = upload_f32(&mut gpu, &dt_bias);
    let d_a = upload_f32(&mut gpu, &ssm_a);
    let d_norm = upload_f32(&mut gpu, &ssm_norm);

    let d_ref_state = upload_f32(&mut gpu, &state0);
    let d_ref_conv = upload_f32(&mut gpu, &conv0);
    let d_ref_out = gpu.buffer((steps * heads * 64 * 4) as u64).unwrap();
    let mut ref_b_states = Vec::with_capacity(steps - 1);
    let mut ref_b_convs = Vec::with_capacity(steps - 1);
    for r in 0..steps {
        gpu.nemo_gdp(
            d_qkv.at(r * channels),
            d_ref_conv.base(),
            d_taps.base(),
            d_gate.at(r * heads * 64),
            d_alpha.at(r * heads),
            d_beta.at(r * 3 * heads),
            d_dt.base(),
            d_a.base(),
            d_norm.base(),
            d_ref_state.base(),
            heads as u64,
            1,
            -8.0,
            1e-6,
            1e-6,
            None,
            d_ref_out.at(r * heads * 64),
        )
        .unwrap();
        if r + 1 < steps {
            ref_b_states.push(read_f32(&mut gpu, &d_ref_state, state_len));
            ref_b_convs.push(read_f32(&mut gpu, &d_ref_conv, conv_len));
        }
    }
    let ref_out = read_f32(&mut gpu, &d_ref_out, steps * heads * 64);
    let ref_final_state = read_f32(&mut gpu, &d_ref_state, state_len);
    let ref_final_conv = read_f32(&mut gpu, &d_ref_conv, conv_len);

    let d_fus_state = upload_f32(&mut gpu, &state0);
    let d_fus_conv = upload_f32(&mut gpu, &conv0);
    let d_fus_out = gpu.buffer((steps * heads * 64 * 4) as u64).unwrap();
    let mut b_state_bufs = Vec::with_capacity(steps - 1);
    let mut b_conv_bufs = Vec::with_capacity(steps - 1);
    for _ in 0..(steps - 1) {
        b_state_bufs.push(gpu.buffer((state_len * 4) as u64).unwrap());
        b_conv_bufs.push(gpu.buffer((conv_len * 4) as u64).unwrap());
    }
    let b_state_ptrs: Vec<_> = b_state_bufs.iter().map(|b| b.base()).collect();
    let b_conv_ptrs: Vec<_> = b_conv_bufs.iter().map(|b| b.base()).collect();

    gpu.nemo_gdp_backup(
        d_qkv.base(),
        d_fus_conv.base(),
        d_taps.base(),
        d_gate.base(),
        d_alpha.base(),
        d_beta.base(),
        d_dt.base(),
        d_a.base(),
        d_norm.base(),
        d_fus_state.base(),
        heads as u64,
        steps as u64,
        -8.0,
        1e-6,
        1e-6,
        &b_state_ptrs,
        &b_conv_ptrs,
        d_fus_out.base(),
    )
    .unwrap();

    let fus_out = read_f32(&mut gpu, &d_fus_out, steps * heads * 64);
    let fus_final_state = read_f32(&mut gpu, &d_fus_state, state_len);
    let fus_final_conv = read_f32(&mut gpu, &d_fus_conv, conv_len);

    assert_eq!(
        fus_out.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        ref_out.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        "fused GDP output diverged from step-by-step"
    );
    assert_eq!(
        fus_final_state.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        ref_final_state.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        "fused GDP final state diverged from step-by-step"
    );
    assert_eq!(
        fus_final_conv.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        ref_final_conv.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        "fused GDP final conv diverged from step-by-step"
    );
    for r in 0..(steps - 1) {
        let got_st = read_f32(&mut gpu, &b_state_bufs[r], state_len);
        let got_cv = read_f32(&mut gpu, &b_conv_bufs[r], conv_len);
        assert_eq!(
            got_st.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            ref_b_states[r].iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "fused GDP backup state[{r}] diverged from step-by-step"
        );
        assert_eq!(
            got_cv.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            ref_b_convs[r].iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "fused GDP backup conv[{r}] diverged from step-by-step"
        );
    }
}

/// Encode F32 matrix `[rows, cols]` (`cols % 32 == 0`) as raw GGML Q8_0 (34 B/block).
fn encode_q8_0(src: &[f32], rows: usize, cols: usize) -> Vec<u8> {
    assert_eq!(src.len(), rows * cols);
    assert_eq!(cols % 32, 0);
    let blocks = cols / 32;
    let mut out = Vec::with_capacity(rows * blocks * 34);
    for r in 0..rows {
        for b in 0..blocks {
            let slice = &src[r * cols + b * 32..r * cols + (b + 1) * 32];
            let amax = slice.iter().fold(0.0f32, |m, &x| m.max(x.abs()));
            let d = amax / 127.0f32;
            let inv = if d > 0.0 { 1.0 / d } else { 0.0 };
            let d_bits = crate::formats::f32_to_f16(d);
            out.extend_from_slice(&d_bits.to_le_bytes());
            for &x in slice {
                let q = (x * inv).round().clamp(-127.0, 127.0) as i8;
                out.push(q as u8);
            }
        }
    }
    out
}

#[test]
fn q8_soa_linear_relu2_matches_unfused() {
    let mut gpu = Backend::new(0, 512 << 20).expect("GPU device 0 required");
    gpu.wide_q8_decode().unwrap();
    let scratch = gpu.buffer(16 << 20).unwrap();
    let clamp = 16.0f32;
    // Exercise both kwave8 (rows=512 -> 32 tiles <= 256) and mtile (rows=4608 -> 288 tiles > 256)
    // across single-token (steps=1) and multi-row verify (steps=3), with zero-mean inputs spanning
    // negative (ReLU-zeroed), mid-range (soft tanh != hard clamp), and large pre-activations.
    for &(rows, cols) in &[(512usize, 512usize), (4608usize, 512usize)] {
        let w_f32: Vec<f32> = det_vec(71 + rows as u64, rows * cols, 2.0)
            .into_iter()
            .map(|v| v + 1.0)
            .collect();
        let w_q8 = encode_q8_0(&w_f32, rows, cols);
        let w_buf = gpu.upload_bytes(&w_q8).unwrap();
        let repacked = gpu.repack_q8_soa(&w_buf, rows as u64, cols as u64).unwrap();

        for &steps in &[1usize, 3usize] {
            let x: Vec<f32> = det_vec(93 + steps as u64, steps * cols, 3.0)
                .into_iter()
                .map(|v| v + 1.5)
                .collect();
            let d_x = upload_f32(&mut gpu, &x);
            let d_ref = gpu.buffer((steps * rows * 4) as u64).unwrap();
            let d_fus = gpu.buffer((steps * rows * 4) as u64).unwrap();

            gpu.linear(
                &w_buf,
                8,
                rows as u64,
                cols as u64,
                0,
                d_x.base(),
                cols as u64,
                steps as u64,
                d_ref.base(),
                rows as u64,
                &scratch,
            )
            .unwrap();
            gpu.nemo_clamped_relu2(d_ref.base(), (steps * rows) as u64, clamp, d_ref.base())
                .unwrap();

            let handled = gpu
                .linear_relu2(
                    &w_buf,
                    8,
                    rows as u64,
                    cols as u64,
                    d_x.base(),
                    cols as u64,
                    steps as u64,
                    d_fus.base(),
                    rows as u64,
                    clamp,
                )
                .unwrap();
            if repacked {
                assert!(handled, "expected repacked Q8_0 SoA matrix to run fused linear_relu2");
                let got_ref = read_f32(&mut gpu, &d_ref, steps * rows);
                let got_fus = read_f32(&mut gpu, &d_fus, steps * rows);
                assert!(
                    got_ref.iter().any(|&v| v > 100.0 && v < 250.0),
                    "expected large pre-activations in soft-tanh regime for ({rows}x{cols}, steps={steps})"
                );
                let diff = max_abs_diff(&got_fus, &got_ref);
                assert!(
                    diff < 1e-4,
                    "fused linear_relu2 diverged from linear + nemo_clamped_relu2 for ({rows}x{cols}, steps={steps}): max_abs_diff={diff}"
                );
            }
        }
    }
}

#[test]
fn nemo_vision_rope_pack_attn_and_gelu_match_cpu() {
    let mut gpu = Backend::new(0, 512 << 20).expect("GPU device 0 required");
    let patch_h = 4usize;
    let patch_w = 6usize;
    let total_rows = patch_h * patch_w;
    let heads = 4usize;
    let head_dim = 128usize;
    let width = heads * head_dim;
    let theta = 10_000.0f32;

    let q_src: Vec<f32> = det_vec(101, total_rows * width, 2.0).into_iter().map(|v| v + 1.0).collect();
    let k_src: Vec<f32> = det_vec(103, total_rows * width, 2.0).into_iter().map(|v| v + 1.0).collect();
    let v_src: Vec<f32> = det_vec(107, total_rows * width, 2.0).into_iter().map(|v| v + 1.0).collect();

    // CPU reference: 2D interleaved-frequency RoPE + head-major FP16 pack.
    let rope_cpu = |src: &[f32], mode: i32| -> Vec<f32> {
        let pairs = head_dim / 2;
        let half_pairs = pairs / 2;
        let scale = if mode == 0 { (head_dim as f32).sqrt().recip() } else { 1.0 };
        let mut out = vec![0.0f32; heads * total_rows * head_dim];
        for row in 0..total_rows {
            let ph = row / patch_w;
            let pw = row % patch_w;
            for h in 0..heads {
                for pair in 0..pairs {
                    let in_at = row * width + h * head_dim + 2 * pair;
                    let out_at = (h * total_rows + row) * head_dim + 2 * pair;
                    let a = src[in_at];
                    let b = src[in_at + 1];
                    let (ra, rb) = if mode == 2 {
                        (a, b)
                    } else {
                        let is_w = pair >= half_pairs;
                        let p_idx = if is_w { pair - half_pairs } else { pair };
                        let pos = if is_w { pw } else { ph } as f64;
                        let inv_freq = (theta as f64).powf(-(2.0 * (2 * p_idx + usize::from(is_w)) as f64) / head_dim as f64);
                        let (s, c) = (pos * inv_freq).sin_cos();
                        let (s, c) = (s as f32, c as f32);
                        ((a * c - b * s) * scale, (b * c + a * s) * scale)
                    };
                    out[out_at] = crate::formats::f16_to_f32(crate::formats::f32_to_f16(ra));
                    out[out_at + 1] = crate::formats::f16_to_f32(crate::formats::f32_to_f16(rb));
                }
            }
        }
        out
    };

    let q_ref = rope_cpu(&q_src, 0);
    let k_ref = rope_cpu(&k_src, 1);
    let v_ref = rope_cpu(&v_src, 2);

    // Pack in two chunks to test non-zero row_offset slicing.
    let d_qh = gpu.buffer((heads * total_rows * head_dim * 2) as u64).unwrap();
    let d_kh = gpu.buffer((heads * total_rows * head_dim * 2) as u64).unwrap();
    let d_vh = gpu.buffer((heads * total_rows * head_dim * 2) as u64).unwrap();
    let chunk = 10usize;
    let d_tmp = gpu.buffer((chunk * width * 4) as u64).unwrap();
    for off in (0..total_rows).step_by(chunk) {
        let c = (total_rows - off).min(chunk);
        for (src, mode, dst) in [(&q_src, 0, &d_qh), (&k_src, 1, &d_kh), (&v_src, 2, &d_vh)] {
            gpu.write_buffer(&d_tmp, 0, &src[off * width..(off + c) * width]).unwrap();
            gpu.nemo_vision_rope_pack(
                d_tmp.base() as *const c_void,
                c as u64,
                off as u64,
                total_rows as u64,
                patch_w as u64,
                heads as u64,
                head_dim as u64,
                theta,
                mode,
                dst.base(),
            )
            .unwrap();
        }
    }

    // Verify chunked bidirectional attention output against exact CPU reference.
    let scratch = gpu.buffer(4 << 20).unwrap();
    let mut got_attn = vec![0.0f32; total_rows * width];
    for off in (0..total_rows).step_by(chunk) {
        let c = (total_rows - off).min(chunk);
        gpu.nemo_vision_attn_slice(
            d_qh.base() as *const c_void,
            d_kh.base() as *const c_void,
            d_vh.base() as *const c_void,
            off as u64,
            c as u64,
            total_rows as u64,
            heads as u64,
            head_dim as u64,
            &scratch,
            d_tmp.base(),
        )
        .unwrap();
        gpu.read_buffer(&d_tmp, 0, &mut got_attn[off * width..(off + c) * width]).unwrap();
    }

    let mut ref_attn = vec![0.0f32; total_rows * width];
    for h in 0..heads {
        for q in 0..total_rows {
            let mut scores = vec![0.0f32; total_rows];
            let mut max_s = f32::NEG_INFINITY;
            for k in 0..total_rows {
                let mut dot = 0.0f32;
                for d in 0..head_dim {
                    dot += q_ref[(h * total_rows + q) * head_dim + d] * k_ref[(h * total_rows + k) * head_dim + d];
                }
                scores[k] = dot;
                max_s = max_s.max(dot);
            }
            let mut sum = 0.0f32;
            for s in &mut scores {
                *s = (*s - max_s).exp();
                sum += *s;
            }
            for s in &mut scores {
                *s /= sum;
            }
            for d in 0..head_dim {
                let mut acc = 0.0f32;
                for k in 0..total_rows {
                    acc += scores[k] * v_ref[(h * total_rows + k) * head_dim + d];
                }
                ref_attn[(q * heads + h) * head_dim + d] = acc;
            }
        }
    }
    let attn_diff = max_abs_diff(&got_attn, &ref_attn);
    assert!(attn_diff < 5e-3, "nemo_vision_attn_slice diverged: max_abs_diff={attn_diff}");

    // Verify tanh-approximation GELU matches CPU.
    let g_in: Vec<f32> = det_vec(109, 2048, 8.0).into_iter().map(|v| v + 4.0).collect();
    let d_g = upload_f32(&mut gpu, &g_in);
    gpu.nemo_vision_gelu(d_g.base() as *const c_void, g_in.len() as u64, d_g.base()).unwrap();
    let got_g = read_f32(&mut gpu, &d_g, g_in.len());
    let ref_g: Vec<f32> = g_in
        .iter()
        .map(|&v| 0.5 * v * (1.0 + (0.7978845608028654f32 * (v + 0.044715 * v * v * v)).tanh()))
        .collect();
    let g_diff = max_abs_diff(&got_g, &ref_g);
    assert!(g_diff < 1e-5, "nemo_vision_gelu diverged: max_abs_diff={g_diff}");

    // Regression: F32 linear_gemm with SwiGLU-scale inputs exceeding FP16 max (65,504)
    // must remain exact and finite (FP16 GEMM overflows these to Inf/NaN).
    {
        let rows = 64usize;
        let cols = 128usize;
        let steps = 32usize;
        let mut w_f16 = Vec::with_capacity(rows * cols * 2);
        let mut w_f32 = Vec::with_capacity(rows * cols);
        for (i, v) in det_vec(211, rows * cols, 0.25).into_iter().enumerate() {
            let val = if i % 17 == 0 { 0.0 } else { v };
            let h = crate::formats::f32_to_f16(val);
            w_f16.extend_from_slice(&h.to_le_bytes());
            w_f32.push(crate::formats::f16_to_f32(h));
        }
        let mut x = det_vec(223, steps * cols, 2.0);
        // Inject >65,504 spikes matching late-block Pixtral SwiGLU activations.
        x[0] = 100_000.0;
        x[cols + 7] = -85_000.0;
        let d_w = gpu.upload_bytes(&w_f16).unwrap();
        let d_x = upload_f32(&mut gpu, &x);
        let d_out = gpu.buffer((steps * rows * 4) as u64).unwrap();
        gpu.linear_gemm(&d_w, 1, rows as u64, cols as u64, 0, d_x.base(), cols as u64, steps as u64, d_out.base(), rows as u64, &scratch, false)
            .unwrap();
        let got = read_f32(&mut gpu, &d_out, steps * rows);
        assert!(got.iter().all(|v| v.is_finite()), "F32 linear_gemm produced non-finite output on >65504 inputs");
        let mut max_rel = 0.0f32;
        for s in 0..steps {
            for r in 0..rows {
                let mut acc = 0.0f64;
                for c in 0..cols {
                    acc += f64::from(w_f32[r * cols + c]) * f64::from(x[s * cols + c]);
                }
                let expected = acc as f32;
                let err = (got[s * rows + r] - expected).abs();
                let denom = expected.abs().max(1.0);
                max_rel = max_rel.max(err / denom);
            }
        }
        assert!(max_rel < 1e-4, "F32 linear_gemm accuracy regressed on large inputs: max_rel={max_rel}");
    }

    // Regression: nemo_vision_rope_pack saturates extreme inputs to finite FP16 so
    // attention softmax never encounters Inf - Inf = NaN.
    {
        let mut q_ext = q_src.clone();
        q_ext[0] = 200_000.0;
        let mut v_ext = v_src.clone();
        v_ext[0] = -200_000.0;
        for off in (0..total_rows).step_by(chunk) {
            let c = (total_rows - off).min(chunk);
            for (src, mode, dst) in [(&q_ext, 0, &d_qh), (&k_src, 1, &d_kh), (&v_ext, 2, &d_vh)] {
                gpu.write_buffer(&d_tmp, 0, &src[off * width..(off + c) * width]).unwrap();
                gpu.nemo_vision_rope_pack(
                    d_tmp.base() as *const c_void,
                    c as u64,
                    off as u64,
                    total_rows as u64,
                    patch_w as u64,
                    heads as u64,
                    head_dim as u64,
                    theta,
                    mode,
                    dst.base(),
                )
                .unwrap();
            }
        }
        for off in (0..total_rows).step_by(chunk) {
            let c = (total_rows - off).min(chunk);
            gpu.nemo_vision_attn_slice(
                d_qh.base() as *const c_void,
                d_kh.base() as *const c_void,
                d_vh.base() as *const c_void,
                off as u64,
                c as u64,
                total_rows as u64,
                heads as u64,
                head_dim as u64,
                &scratch,
                d_tmp.base(),
            )
            .unwrap();
            let got = read_f32(&mut gpu, &d_tmp, c * width);
            assert!(got.iter().all(|v| v.is_finite()), "nemo_vision_attn_slice produced NaN/Inf on saturated Q/V");
        }
    }
}

#[test]
#[ignore = "empirical A/B timing benchmark for Stage M4 CUDA mma.sync vs scalar/Q8 fallback"]
fn bench_nemo_m4_prefill_ab() {
    use std::time::Instant;
    let mut gpu = Backend::new(0, 2 << 30).expect("GPU device 0 required");
    gpu.configure_gemm(2, true).unwrap();
    let mode = std::env::var("STRAYDOG_NEMO_MMA").unwrap_or_else(|_| "1".into());
    let iters = 20usize;

    // 1. GDP chunked prefill (heads=32, steps=512)
    {
        let heads = 32usize;
        let steps = 512usize;
        let d = 128usize;
        let v = 64usize;
        let r = 3usize;
        let channels = heads * (d + r * (d + v));
        let d_qkv = upload_f32(&mut gpu, &det_vec(1, steps * channels, 0.2));
        let d_hist = upload_f32(&mut gpu, &vec![0.0f32; 3 * channels]);
        let d_taps = upload_f32(&mut gpu, &det_vec(2, channels * 4, 0.2));
        let d_gate = upload_f32(&mut gpu, &det_vec(3, steps * heads * v, 0.5));
        let d_alpha = upload_f32(&mut gpu, &det_vec(4, steps * heads, 0.3));
        let d_beta = upload_f32(&mut gpu, &det_vec(5, steps * r * heads, 0.3));
        let d_dt = upload_f32(&mut gpu, &vec![0.0f32; heads]);
        let d_a = upload_f32(&mut gpu, &vec![-0.5f32; heads]);
        let d_norm = upload_f32(&mut gpu, &vec![1.0f32; heads * v]);
        let d_state = upload_f32(&mut gpu, &vec![0.0f32; heads * d * v]);
        let d_out = gpu.buffer((steps * heads * v * 4) as u64).unwrap();
        let d_scratch = gpu.buffer(Backend::nemo_gdp_scratch_bytes(heads as u64, steps as u64)).unwrap();
        for _ in 0..3 {
            gpu.nemo_gdp(
                d_qkv.base(), d_hist.base(), d_taps.base(), d_gate.base(), d_alpha.base(), d_beta.base(),
                d_dt.base(), d_a.base(), d_norm.base(), d_state.base(),
                heads as u64, steps as u64, -5.0, 1e-6, 1e-6, Some(&d_scratch), d_out.base(),
            ).unwrap();
        }
        let _ = read_f32(&mut gpu, &d_out, 1);
        let t0 = Instant::now();
        for _ in 0..iters {
            gpu.nemo_gdp(
                d_qkv.base(), d_hist.base(), d_taps.base(), d_gate.base(), d_alpha.base(), d_beta.base(),
                d_dt.base(), d_a.base(), d_norm.base(), d_state.base(),
                heads as u64, steps as u64, -5.0, 1e-6, 1e-6, Some(&d_scratch), d_out.base(),
            ).unwrap();
        }
        let _ = read_f32(&mut gpu, &d_out, 1);
        let us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
        eprintln!("M4_BENCH mode={mode} gdp_prefill(h=32,s=512): {us:.1} us");
    }

    // 2. MQA dense prefill (rows=256, seq=2048, heads=16, dim=256)
    {
        let heads = 16usize;
        let dim = 256usize;
        let seq = 2048usize;
        let rows = 256usize;
        let d_k = gpu.buffer((seq * dim * 2) as u64).unwrap();
        let d_v = gpu.buffer((seq * dim * 2) as u64).unwrap();
        let d_q = upload_f32(&mut gpu, &det_vec(10, rows * heads * dim, 0.3));
        let pos: Vec<i32> = (seq - rows..seq).map(|p| p as i32).collect();
        let d_pos = upload_i32(&mut gpu, &pos);
        let d_out = gpu.buffer((rows * heads * dim * 4) as u64).unwrap();
        gpu.zero(&d_k).unwrap();
        gpu.zero(&d_v).unwrap();
        let scale = 1.0f32 / (dim as f32).sqrt();
        for _ in 0..3 {
            gpu.nemo_mqa_attention(
                d_q.base(), d_k.base(), d_v.base(), seq as u64, d_pos.base(),
                None, rows as u64, heads as u64, dim as u64, scale, None, d_out.base(),
            ).unwrap();
        }
        let _ = read_f32(&mut gpu, &d_out, 1);
        let t0 = Instant::now();
        for _ in 0..iters {
            gpu.nemo_mqa_attention(
                d_q.base(), d_k.base(), d_v.base(), seq as u64, d_pos.base(),
                None, rows as u64, heads as u64, dim as u64, scale, None, d_out.base(),
            ).unwrap();
        }
        let _ = read_f32(&mut gpu, &d_out, 1);
        let us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
        eprintln!("M4_BENCH mode={mode} mqa_prefill(r=256,seq=2048,h=16): {us:.1} us");
    }

    // 3. Device-grouped MXFP4 MoE at real NemoChonk geometry (rows=256, hidden=768, ffn=2048, experts=16, top_k=10)
    {
        let hidden = 768usize;
        let ffn = 2048usize;
        let experts = 16usize;
        let top_k = 10usize;
        let rows = 256usize;
        let up_bytes = ffn * (hidden / 32) * 17;
        let dn_bytes = hidden * (ffn / 32) * 17;
        let slot_bytes = ((up_bytes + dn_bytes + 255) & !255) as u64;
        let mut slot_bufs = Vec::with_capacity(experts);
        for _ in 0..experts {
            let buf = gpu.buffer(slot_bytes).unwrap();
            gpu.zero(&buf).unwrap();
            slot_bufs.push(buf);
        }
        let tbl_host: Vec<u64> = slot_bufs.iter().map(|b| b.base() as u64).collect();
        let d_tbl = gpu.buffer((experts * 8) as u64).unwrap();
        gpu.write_buffer(&d_tbl, 0, &tbl_host).unwrap();
        let rids: Vec<i32> = (0..rows * top_k).map(|i| (i % experts) as i32).collect();
        let d_rids = upload_i32(&mut gpu, &rids);
        let d_rw = upload_f32(&mut gpu, &vec![0.125f32; rows * top_k]);
        let d_in = upload_f32(&mut gpu, &det_vec(20, rows * hidden, 0.1));
        let d_prod = gpu.buffer((rows * top_k * ffn * 4) as u64).unwrap();
        let d_out = gpu.buffer((rows * hidden * 4) as u64).unwrap();
        let d_meta = gpu.buffer(65536).unwrap();
        let d_gtok = gpu.buffer((rows * top_k * 2 * 4) as u64).unwrap();
        let d_gw = gpu.buffer((rows * top_k * 4) as u64).unwrap();
        for _ in 0..3 {
            gpu.nemo_experts_grouped_device(
                d_tbl.base(), experts as u64, slot_bytes,
                [0, up_bytes as u64], [39, 39],
                hidden as u64, ffn as u64, rows as u64, top_k as u64,
                d_rids.base(), Some(d_rw.base()),
                d_in.base(), hidden as u64, 10.0,
                d_prod.base(), d_out.base(), hidden as u64,
                &d_meta, d_gtok.base(), d_gw.base(),
            ).unwrap();
        }
        let _ = read_f32(&mut gpu, &d_out, 1);
        let t0 = Instant::now();
        for _ in 0..iters {
            gpu.nemo_experts_grouped_device(
                d_tbl.base(), experts as u64, slot_bytes,
                [0, up_bytes as u64], [39, 39],
                hidden as u64, ffn as u64, rows as u64, top_k as u64,
                d_rids.base(), Some(d_rw.base()),
                d_in.base(), hidden as u64, 10.0,
                d_prod.base(), d_out.base(), hidden as u64,
                &d_meta, d_gtok.base(), d_gw.base(),
            ).unwrap();
        }
        let _ = read_f32(&mut gpu, &d_out, 1);
        let us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
        eprintln!("M4_BENCH mode={mode} moe_grouped(r=256,h=768,f=2048,e=16,k=10): {us:.1} us");
    }
}
